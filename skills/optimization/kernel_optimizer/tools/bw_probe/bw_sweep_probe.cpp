// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Memory-hierarchy bandwidth sweep: read / write / copy / triad at a sweep
// of footprints, so one run shows the L1/SLM-local, L3 and DRAM tiers and the
// sustained DRAM rate a bandwidth-bound kernel can plan against.
//
// Kernel: plain SYCL, each work-item moves VEC x uint4 (16 B) per pass with a
// grid stride, so every sub-group access is fully coalesced. The read kernel
// folds what it reads into one value that is only stored when it equals an
// impossible sentinel, which keeps the loads alive without write traffic.
//
// Footprint sweep: for a footprint F the kernel touches exactly F bytes per
// launch (read: F, write: F, copy: F read + F written, triad: 2F read + F
// written). Small F repeats the same bytes many times inside one launch
// (REPS) so the launch is long enough to time; large F is one pass. Numbers
// are median of 9 event-profiled launches after 3 warm-ups.
//
// Build:  icpx -fsycl -O3 -fsycl-targets=<target> bw_sweep_probe.cpp -o bw_sweep_probe
// Run:    ./bw_sweep_probe [mode|all] [wg_per_xecore] [min_footprint_bytes]   (modes: read write copy triad)
// Output: "RESULT <mode> F=<bytes> <GB/s>" per footprint, and a DRAM summary
//         line "DRAM <mode> <GB/s>" taken at the largest footprint (4 GiB).

#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace sycl;
using V = sycl::vec<uint32_t, 4>;

static double run_ms(queue& q, const std::function<event()>& f) {
  for (int i = 0; i < 3; i++) f().wait();
  std::vector<double> t;
  for (int i = 0; i < 9; i++) {
    auto e = f(); e.wait();
    t.push_back((e.template get_profiling_info<sycl::info::event_profiling::command_end>() -
                 e.template get_profiling_info<sycl::info::event_profiling::command_start>()) / 1e6);
  }
  std::sort(t.begin(), t.end());
  return t[4];
}

int main(int argc, char** argv) {
  std::string which = argc > 1 ? argv[1] : "all";
  int wg_per_core = argc > 2 ? atoi(argv[2]) : 32;
  queue q(gpu_selector_v, property::queue::enable_profiling());
  auto d = q.get_device();
  int eus = d.get_info<sycl::info::device::max_compute_units>();
  const size_t WG = 512;
  // Enough work-items to cover every hardware thread several times over.
  size_t nwg = (size_t)(eus / 8) * wg_per_core;            // eus/8 = Xe cores
  size_t gsz = nwg * WG;
  printf("device: %s  compute_units=%d  wg=%zu x %zu\n",
         d.get_info<sycl::info::device::name>().c_str(), eus, nwg, WG);

  const size_t MAXB = 4ull << 30;                         // 4 GiB per buffer
  V* a = malloc_device<V>(MAXB / 16, q);
  V* b = malloc_device<V>(MAXB / 16, q);
  V* c = malloc_device<V>(MAXB / 16, q);
  uint32_t* sink = malloc_device<uint32_t>(1, q);
  q.memset(a, 1, MAXB).wait(); q.memset(b, 2, MAXB).wait(); q.memset(c, 0, MAXB).wait();

  size_t fmin = argc > 3 ? strtoull(argv[3], nullptr, 0) : (256 << 10);
  std::vector<size_t> foot;
  for (size_t f = fmin; f <= MAXB; f *= 2) foot.push_back(f);

  auto want = [&](const char* m) { return which == "all" || which == m; };
  for (const char* mode : {"read", "write", "copy", "triad"}) {
    if (!want(mode)) continue;
    double last = 0;
    for (size_t F : foot) {
      size_t n = F / 16;                                  // uint4 elements per buffer
      size_t pass_items = std::min(n, gsz);
      // repeat small footprints so one launch moves >= 4 GiB
      int reps = (int)std::max<size_t>(1, MAXB / F);
      size_t bytes_per_rep = !strcmp(mode, "triad") ? 3 * F : !strcmp(mode, "copy") ? 2 * F : F;
      auto f = [&]() -> event {
        int m = !strcmp(mode, "read") ? 0 : !strcmp(mode, "write") ? 1 : !strcmp(mode, "copy") ? 2 : 3;
        return q.parallel_for(nd_range<1>(((pass_items + WG - 1) / WG) * WG, WG), [=](nd_item<1> it) {
          size_t g = it.get_global_id(0), G = it.get_global_range(0);
          V acc(0u);
          for (int r = 0; r < reps; r++) {
            // Shift the element -> thread mapping every rep by a stride that is
            // not a multiple of the grid, so a re-read lands on another thread
            // (usually another Xe core). Without it each thread re-reads its
            // own few lines and small footprints measure L1, not L3.
            size_t shift = ((size_t)r * 40961u) % n;
            for (size_t j = g; j < n; j += G) {
              size_t i = j + shift; if (i >= n) i -= n;
              if (m == 0) acc ^= a[i];
              else if (m == 1) c[i] = V((uint32_t)(i + r));
              else if (m == 2) c[i] = a[i];
              else c[i] = a[i] + b[i] * V(3u);
            }
          }
          if (m == 0 && acc[0] == 0xDEADBEEF && acc[1] == 0x1234567) *sink = acc[2];
        });
      };
      double ms = run_ms(q, f);
      double gbs = (double)bytes_per_rep * reps / (ms * 1e-3) / 1e9;
      printf("RESULT %-5s F=%-11zu %9.1f GB/s  (%.3f ms, reps=%d)\n", mode, F, gbs, ms, reps);
      fflush(stdout);
      last = gbs;
    }
    printf("DRAM %-5s %9.1f GB/s\n", mode, last);
  }
  free(a, q); free(b, q); free(c, q); free(sink, q);
  return 0;
}
