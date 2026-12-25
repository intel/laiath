// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Two-stream DRAM read probe (ESIMD): is "read K and V together" slower than one stream?
// Each thread reads ROWS rows of 256 B with 1D block loads, all loads issued before the reduction.
//   m0: one array, the thread's rows contiguous                       (single-stream reference)
//   m1: two arrays (A, B), ROWS/2 contiguous rows from each            (decode K + V, one KV head)
//   m2: two arrays with 512 B rows; thread reads one 256 B half, the neighbouring thread the other
//       half (GQA 2 KV heads interleaved per token, as [kv_len, 2, 128] fp16)
// Arrays 2 x 1 GiB (>> 32 MB L3), each launch streams every byte once.
// Build: icpx -fsycl -O3 -fsycl-targets=spir64_gen -Xs "-device cri -options -doubleGRF" bw_two_stream_probe.cpp
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <algorithm>
#include <cstdio>
#include <vector>
using namespace sycl::ext::intel::esimd;

template <int MODE, int ROWS>
double run(sycl::queue& q, const uint32_t* A, const uint32_t* B, uint32_t* sink, size_t bytes_each) {
  constexpr int RD = 64;                      // dwords per 256 B row
  const size_t rows_each = bytes_each / 256;  // rows per array
  const size_t nthreads = (MODE == 0 ? 2 * rows_each : 2 * rows_each) / ROWS;
  auto e = q.parallel_for(sycl::nd_range<1>(nthreads, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t t = it.get_global_id(0);
    simd<uint32_t, ROWS * RD> v;
    if constexpr (MODE == 0) {  // single array of 2*bytes_each viewed as one
      const uint32_t* p = (t * ROWS < rows_each ? A + t * ROWS * RD : B + (t * ROWS - rows_each) * RD);
#pragma unroll
      for (int r = 0; r < ROWS; r++) v.template select<RD, 1>(r * RD) = block_load<uint32_t, RD>(p + r * RD);
    } else if constexpr (MODE == 1) {
      const uint32_t* pa = A + t * (ROWS / 2) * RD;
      const uint32_t* pb = B + t * (ROWS / 2) * RD;
#pragma unroll
      for (int r = 0; r < ROWS / 2; r++) {
        v.template select<RD, 1>(r * RD) = block_load<uint32_t, RD>(pa + r * RD);
        v.template select<RD, 1>((ROWS / 2 + r) * RD) = block_load<uint32_t, RD>(pb + r * RD);
      }
    } else {  // 512 B rows, half = t & 1; thread pair covers ROWS/2 full rows of A and of B
      const size_t pair = t >> 1; const int half = (int)(t & 1);
      const uint32_t* pa = A + pair * (ROWS / 2) * 2 * RD + half * RD;
      const uint32_t* pb = B + pair * (ROWS / 2) * 2 * RD + half * RD;
#pragma unroll
      for (int r = 0; r < ROWS / 2; r++) {
        v.template select<RD, 1>(r * RD) = block_load<uint32_t, RD>(pa + r * 2 * RD);
        v.template select<RD, 1>((ROWS / 2 + r) * RD) = block_load<uint32_t, RD>(pb + r * 2 * RD);
      }
    }
    simd<uint32_t, RD> acc = v.template select<RD, 1>(0);
#pragma unroll
    for (int r = 1; r < ROWS; r++) acc ^= v.template select<RD, 1>(r * RD);
    if (acc[0] == 0x12345678u) sink[t & 1023] = acc[1];  // keeps the loads alive
  });
  e.wait();
  return (e.template get_profiling_info<sycl::info::event_profiling::command_end>() -
          e.template get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-9;
}

template <int MODE, int ROWS>
void bench(sycl::queue& q, const uint32_t* A, const uint32_t* B, uint32_t* s, size_t be) {
  std::vector<double> t;
  for (int i = 0; i < 12; i++) t.push_back(run<MODE, ROWS>(q, A, B, s, be));
  std::sort(t.begin(), t.end());
  std::printf("RESULT m%d rows%d %.1f GB/s\n", MODE, ROWS, 2.0 * be / t[t.size() / 2] * 1e-9);
}

int main() {
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::enable_profiling());
  const size_t be = 1ull << 30;
  auto* A = sycl::malloc_device<uint32_t>(be / 4, q);
  auto* B = sycl::malloc_device<uint32_t>(be / 4, q);
  auto* s = sycl::malloc_device<uint32_t>(1024, q);
  q.memset(A, 1, be); q.memset(B, 2, be); q.wait();
  bench<0, 16>(q, A, B, s, be); bench<0, 32>(q, A, B, s, be); bench<0, 64>(q, A, B, s, be);
  bench<1, 16>(q, A, B, s, be); bench<1, 32>(q, A, B, s, be); bench<1, 64>(q, A, B, s, be);
  bench<2, 16>(q, A, B, s, be); bench<2, 32>(q, A, B, s, be); bench<2, 64>(q, A, B, s, be);
  return 0;
}
