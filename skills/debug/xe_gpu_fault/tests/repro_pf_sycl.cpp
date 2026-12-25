// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// i270 experiment: several USM allocations, then one kernel writes past the end of buf B (and optionally a freed ptr / wild VA)
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
int main(int argc, char** argv) {
  const char* mode = argc > 1 ? argv[1] : "oob";   // oob | oobread | uaf | uafbig | wild | null | under | many | alt | skew | spin | ok
  sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
  const size_t N = 1 << 20;                        // 4 MiB each
  float* a = sycl::malloc_device<float>(N, q);
  float* b = sycl::malloc_device<float>(N, q);
  float* c = sycl::malloc_device<float>(N, q);
  std::printf("PTR a=%p b=%p c=%p size=%zu\n", (void*)a, (void*)b, (void*)c, N * sizeof(float));
  std::fflush(stdout);
  q.fill(a, 1.0f, N).wait(); q.fill(b, 2.0f, N).wait(); q.fill(c, 3.0f, N).wait();
  float* target = b; size_t off = N;               // oob: one element past end of b
  if (!strcmp(mode, "oob")) { off = (size_t)64 << 20; target = c; } // 256 MiB past c -> likely unmapped
  if (!strcmp(mode, "uaf")) { sycl::free(b, q); target = b; off = 16; }
  if (!strcmp(mode, "wild")) { target = (float*)0xdead0000ull; off = 0; }
  if (!strcmp(mode, "under")) { target = c; off = (size_t)-(((size_t)1<<20)); }  // 4 MiB below c (c is the lowest buffer)
  if (!strcmp(mode, "ok")) { target = a; off = 0; }
  bool rd = !strcmp(mode, "oobread");                // read fault instead of write
  if (rd) { off = (size_t)64 << 20; target = c; }
  if (!strcmp(mode, "null")) { target = nullptr; off = 0; }
  if (!strcmp(mode, "uafbig")) {                     // 1 GiB buffer actually freed: its page tables are torn down
    float* big = sycl::malloc_device<float>((size_t)256 << 20, q);
    q.fill(big, 1.0f, (size_t)256 << 20).wait();
    sycl::free(big, q); target = big; off = (size_t)100 << 20;
  }
  if (!strcmp(mode, "many") || !strcmp(mode, "alt") || !strcmp(mode, "skew") || !strcmp(mode, "spin")) {
    // many: 20000 tiny launches first (a trace limited by ZE_FAULT_TRACE_MAX_MB must rotate), then one write far past c.
    // alt: the same kernel alternates between two scratch buffers (like a decode loop), then gets a corrupt pointer.
    const bool alt = !strcmp(mode, "alt"), skew = !strcmp(mode, "skew"), spin = !strcmp(mode, "spin");  // skew: b gets 1 launch in 6; spin: 20000 launches, no fault
    // one launch site, so every launch is the same kernel; the last iteration (i == n) gets the corrupt pointer.
    target = c; off = (size_t)64 << 20;
    const int n = (alt || skew) ? 240 : (getenv("PF_N") ? atoi(getenv("PF_N")) : 20000);  // PF_N: launches of many/spin
    for (int i = 0; i <= n; i++) {
      float* t = (i == n && !spin) ? target + off : (alt && (i & 1)) ? b : (skew && i % 6 == 0) ? b : a;
      q.parallel_for(sycl::range<1>(64), [=](sycl::id<1> j) { t[j] = 1.0f; });
    }
    q.wait();
  }
  std::printf("TARGET %p + %zu elems  mode=%s\n", (void*)target, off, mode); std::fflush(stdout);
  try {
    if (strcmp(mode, "many") && strcmp(mode, "alt") && strcmp(mode, "skew") && strcmp(mode, "spin")) q.parallel_for(sycl::range<1>(256), [=](sycl::id<1> i) { if (rd) c[i] = target[off + i]; else target[off + i] = 42.0f; }).wait();
    std::printf("kernel completed\n");
  } catch (sycl::exception& e) { std::printf("SYCL EXC: %s\n", e.what()); }
  return 0;
}
