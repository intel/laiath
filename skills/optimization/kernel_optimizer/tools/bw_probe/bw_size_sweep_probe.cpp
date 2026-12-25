// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// DRAM read bandwidth vs bytes per launch (ESIMD): what a pure streaming read reaches for the
// 8-270 MB per-call footprints of decode / qk-gemm kernels, i.e. the size-dependent ceiling that
// launch latency, ramp-up and the tail wave impose before any kernel-specific cost.
// Each launch reads a different slice of a 2 GiB pool (rotating offsets, > 3x the 32 MB L3), one
// 16-row x 256 B block per thread with all loads issued before the reduction (as m0 of
// bw_two_stream_probe.cpp). Reported: median event time (command start -> end) and the median of
// back-to-back wall time per launch (includes launch overhead), each as GB/s.
// Build: icpx -fsycl -O3 -fsycl-targets=spir64_gen -Xs "-device cri -options -doubleGRF" bw_size_sweep_probe.cpp
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
using namespace sycl::ext::intel::esimd;

constexpr int ROWS = 16, RD = 64;  // 16 rows x 256 B per thread

sycl::event launch(sycl::queue& q, const uint32_t* base, uint32_t* sink, size_t bytes) {
  const size_t nthreads = bytes / (ROWS * 256);
  return q.parallel_for(sycl::nd_range<1>((nthreads + 15) / 16 * 16, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t t = it.get_global_id(0);
    if (t >= nthreads) return;
    const uint32_t* p = base + t * ROWS * RD;
    simd<uint32_t, ROWS * RD> v;
#pragma unroll
    for (int r = 0; r < ROWS; r++) v.template select<RD, 1>(r * RD) = block_load<uint32_t, RD>(p + r * RD);
    simd<uint32_t, RD> acc = v.template select<RD, 1>(0);
#pragma unroll
    for (int r = 1; r < ROWS; r++) acc ^= v.template select<RD, 1>(r * RD);
    if (acc[0] == 0x12345678u) sink[t & 1023] = acc[1];
  });
}

int main() {
  sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order(),
                                                          sycl::property::queue::enable_profiling()});
  const size_t pool = 2ull << 30;
  // second queue on the same context / device without profiling: back-to-back submission cost differs
  sycl::queue qn(q.get_context(), q.get_device(), sycl::property_list{sycl::property::queue::in_order()});
  auto* A = sycl::malloc_device<uint32_t>(pool / 4, q);
  auto* s = sycl::malloc_device<uint32_t>(1024, q);
  q.memset(A, 1, pool).wait();
  for (double mb : {4.0, 8.4, 16.8, 33.6, 67.1, 134.2, 268.5}) {
    const size_t bytes = (size_t)(mb * 1e6) / (ROWS * 256) * (ROWS * 256);
    const size_t nslice = pool / bytes;
    std::vector<double> ev;
    for (int i = 0; i < 40; i++) {
      sycl::event e = launch(q, A + (i % nslice) * (bytes / 4), s, bytes);
      e.wait();
      if (i >= 5) ev.push_back((e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                                e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3);
    }
    std::sort(ev.begin(), ev.end());
    const int IT = 100;
    auto w0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < IT; i++) launch(q, A + (i % nslice) * (bytes / 4), s, bytes);
    q.wait();
    const double wall = std::chrono::duration<double, std::micro>(std::chrono::high_resolution_clock::now() - w0).count() / IT;
    for (int i = 0; i < 10; i++) launch(qn, A + (i % nslice) * (bytes / 4), s, bytes);
    qn.wait();
    auto w1 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < IT; i++) launch(qn, A + (i % nslice) * (bytes / 4), s, bytes);
    qn.wait();
    const double walln = std::chrono::duration<double, std::micro>(std::chrono::high_resolution_clock::now() - w1).count() / IT;
    const double t = ev[ev.size() / 2];
    std::printf("RESULT read %.1f MB: event %.2f us %.1f GB/s | wall (profiling queue) %.2f us %.1f GB/s | wall (plain "
                "in-order queue) %.2f us %.1f GB/s\n", bytes / 1e6, t, bytes / t * 1e-3, wall, bytes / wall * 1e-3, walln,
                bytes / walln * 1e-3);
  }
  return 0;
}
