// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// DRAM read+write (copy) bandwidth vs bytes per launch: the size-dependent ceiling of in-place state updates
// such as GDN / GLA decode (read the fp32 state, write it back), as bw_size_sweep_probe.cpp is for pure reads.
// Each launch copies a different slice of a 2 GiB pool (rotating, > 60x the L3) in place (dst = src + 1, same
// addresses) or to a second pool; one sub-group handles 16 KB (lane L 64 B per 1 KB row, all loads first).
// Reported: median event time per launch as GB/s of (read + write) bytes.
// Build: icpx -fsycl -O3 -fsycl-targets=spir64_gen -Xs "-device cri" bw_copy_size_probe.cpp
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdio>
#include <vector>

constexpr int ROWS = 16;  // 1 KB rows per sub-group
static sycl::event launch(sycl::queue& q, const uint32_t* src, uint32_t* dst, size_t bytes) {
  const size_t nsg = bytes / (ROWS * 1024);
  return q.parallel_for(sycl::nd_range<1>(nsg * 16, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int lane = (int)it.get_sub_group().get_local_linear_id();
    const size_t s = it.get_global_id(0) / 16;
    const size_t base = s * ROWS * 256 + lane * 16;
    sycl::vec<uint32_t, 16> v[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; r++) v[r] = *reinterpret_cast<const sycl::vec<uint32_t, 16>*>(src + base + r * 256);
#pragma unroll
    for (int r = 0; r < ROWS; r++) *reinterpret_cast<sycl::vec<uint32_t, 16>*>(dst + base + r * 256) = v[r] + 1u;
  });
}

int main() {
  sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order(),
                                                          sycl::property::queue::enable_profiling()});
  const size_t pool = 2ull << 30;
  auto* A = sycl::malloc_device<uint32_t>(pool / 4, q);
  auto* B = sycl::malloc_device<uint32_t>(pool / 4, q);
  q.memset(A, 1, pool); q.memset(B, 1, pool); q.wait();
  for (double mb : {4.2, 8.4, 16.8, 33.6, 67.1, 134.2, 268.5}) {
    const size_t bytes = (size_t)(mb * 1e6) / (ROWS * 1024 * 8) * (ROWS * 1024 * 8), nslice = pool / bytes;
    for (int inplace = 1; inplace >= 0; inplace--) {
      std::vector<double> ev;
      for (int i = 0; i < 45; i++) {
        uint32_t* s = A + (i % nslice) * (bytes / 4);
        sycl::event e = launch(q, s, inplace ? s : B + (i % nslice) * (bytes / 4), bytes);
        e.wait();
        if (i >= 5) ev.push_back((e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                                  e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3);
      }
      std::sort(ev.begin(), ev.end());
      const double t = ev[ev.size() / 2];
      std::printf("RESULT copy %.1f MB (%s): %.2f us, %.1f GB/s read+write\n", bytes / 1e6, inplace ? "in place" : "to 2nd pool",
                  t, 2 * bytes / t * 1e-3);
    }
  }
  return 0;
}
