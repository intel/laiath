// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// DRAM bandwidth of random row gathers: what a sparse-attention decode that reads selected token rows
// (K / V rows of 512 B = hd256 bf16) can reach, vs streaming reads of the same bytes.
// Pool: 2 GiB (> 60x the 32 MB L3), rows picked uniformly at random (no reuse within a call); each sub-group of 16
// lanes reads NR rows per step (lane L reads 32 B of each row), all loads before the reduction. Variants: row size 512 B / 1 KB,
// and readers (sub-groups) 256 .. 4096, total bytes per call ~64 MB. Plain in-order queue, wall
// time per call (back to back).
// Build: icpx -fsycl -O3 -fsycl-targets=spir64_gen -Xs "-device cri" bw_gather_probe.cpp
#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

template <int ROWB>
static double run(sycl::queue& q, const uint32_t* pool, size_t pool_rows, const uint32_t* idx, size_t nrows, int readers,
                  uint32_t* sink) {
  constexpr int DW = ROWB / 4 / 16;  // dwords per lane per row
  const size_t per = (nrows + readers - 1) / readers;
  auto launch = [&]() {
    return q.parallel_for(sycl::nd_range<1>((size_t)readers * 16, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int lane = (int)it.get_sub_group().get_local_linear_id();
      const size_t r = it.get_global_id(0) / 16;
      uint32_t acc = 0;
      for (size_t i = r * per; i < (r + 1) * per && i < nrows; i += 4) {
        sycl::vec<uint32_t, DW> v[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const size_t row = (i + u < nrows) ? idx[i + u] : idx[i];
          v[u] = *reinterpret_cast<const sycl::vec<uint32_t, DW>*>(pool + row * (ROWB / 4) + lane * DW);
        }
#pragma unroll
        for (int u = 0; u < 4; u++)
#pragma unroll
          for (int d = 0; d < DW; d++) acc ^= v[u][d];
      }
      if (acc == 0x9e3779b9u) sink[r & 1023] = acc;
    });
  };
  for (int i = 0; i < 5; i++) launch();
  q.wait();
  const int IT = 50;
  auto t0 = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < IT; i++) launch();
  q.wait();
  const double us = std::chrono::duration<double, std::micro>(std::chrono::high_resolution_clock::now() - t0).count() / IT;
  return nrows * (double)ROWB / us * 1e-3;  // GB/s
}

int main() {
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
  const size_t pool_bytes = 2ull << 30;
  auto* pool = sycl::malloc_device<uint32_t>(pool_bytes / 4, q);
  auto* sink = sycl::malloc_device<uint32_t>(1024, q);
  q.memset(pool, 1, pool_bytes).wait();
  std::mt19937_64 rng(5);
  for (int rowb : {512, 1024}) {
    const size_t pool_rows = pool_bytes / rowb, nrows = (64ull << 20) / rowb;
    std::vector<uint32_t> hi(nrows), hs(nrows);
    for (auto& x : hi) x = (uint32_t)(rng() % pool_rows);
    for (size_t i = 0; i < nrows; i++) hs[i] = (uint32_t)(i + (rng() % 8) * nrows) % pool_rows;  // ~contiguous control
    std::sort(hs.begin(), hs.end());
    auto* di = sycl::malloc_device<uint32_t>(nrows, q);
    auto* ds = sycl::malloc_device<uint32_t>(nrows, q);
    q.memcpy(di, hi.data(), nrows * 4); q.memcpy(ds, hs.data(), nrows * 4); q.wait();
    for (int readers : {256, 512, 1024, 2048, 4096}) {
      double g = 0, s = 0;
      if (rowb == 512) { g = run<512>(q, pool, pool_rows, di, nrows, readers, sink); s = run<512>(q, pool, pool_rows, ds, nrows, readers, sink); }
      if (rowb == 1024) { g = run<1024>(q, pool, pool_rows, di, nrows, readers, sink); s = run<1024>(q, pool, pool_rows, ds, nrows, readers, sink); }
      std::printf("RESULT gather row %d B readers %d: random %.1f GB/s | sorted (near-sequential) %.1f GB/s (64 MB per call)\n",
                  rowb, readers, g, s);
    }
    sycl::free(di, q); sycl::free(ds, q);
  }
  return 0;
}
