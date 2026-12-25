// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ALU throughput probe (B70): 8 independent SIMD16 chains per thread, full occupancy.
// PROBE_OP 0: u32 xor/shl mix  1: u32 bfn-able (a ^ (b & c))  2: fp32 mad  3: fp16 SIMD32 mad
// PROBE_OP 4: u32 mul (x * 0x8001)  5: u32 cbit  6: u16 SIMD32 xor/shl
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdio>
#include <vector>
using namespace sycl;
using namespace sycl::ext::intel::esimd;
#ifndef PROBE_OP
#define PROBE_OP 0
#endif
constexpr int ITER = 4096, WG = 8, NWG = 32 * 8 * 8 / WG * 2;
int main() {
  queue q(gpu_selector_v, property::queue::enable_profiling{});
  uint32_t* out = malloc_device<uint32_t>(NWG * WG * 16, q);
  auto run = [&] {
    return q.parallel_for(nd_range<1>(NWG * WG, WG), [=](nd_item<1> it) SYCL_ESIMD_KERNEL {
      uint32_t g = it.get_global_id(0);
#if PROBE_OP == 3 || PROBE_OP == 6
      using T = std::conditional_t<PROBE_OP == 3, sycl::half, uint16_t>;
      simd<T, 32> a[8];
      for (int j = 0; j < 8; j++) a[j] = simd<T, 32>(g + j, 1);
#elif PROBE_OP == 2
      simd<float, 16> a[8];
      for (int j = 0; j < 8; j++) a[j] = simd<float, 16>(g + j, 1);
#else
      simd<uint32_t, 16> a[8];
      for (int j = 0; j < 8; j++) a[j] = simd<uint32_t, 16>(g + j, 1);
#endif
#pragma unroll 4
      for (int i = 0; i < ITER; i++) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
#if PROBE_OP == 0 || PROBE_OP == 6
          a[j] = (a[j] << 3) ^ a[(j + 1) & 7];
#elif PROBE_OP == 1
          a[j] = a[j] ^ (a[(j + 1) & 7] & 0x80008000u);
#elif PROBE_OP == 2
          a[j] = a[j] * 1.0001f + a[(j + 1) & 7];
#elif PROBE_OP == 3
          a[j] = a[j] * sycl::half(1.0001f) + a[(j + 1) & 7];
#elif PROBE_OP == 4
          a[j] = a[j] * 0x8001u;
#elif PROBE_OP == 5
          a[j] = cbit(a[j]) + a[(j + 1) & 7];
#endif
        }
      }
      simd<uint32_t, 16> r = 0;
#if PROBE_OP == 3 || PROBE_OP == 6
      for (int j = 0; j < 8; j++) r ^= a[j].template bit_cast_view<uint32_t>();
#else
      for (int j = 0; j < 8; j++) r ^= a[j].template bit_cast_view<uint32_t>();
#endif
      block_store<uint32_t, 16>(out + g * 16, r);
    });
  };
  run().wait();
  std::vector<double> ts;
  for (int r = 0; r < 10; r++) {
    auto e = run();
    e.wait();
    ts.push_back((e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                  e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3);
  }
  std::sort(ts.begin(), ts.end());
  // instructions counted = ITER*8 per thread (SIMD16 for 32-bit ops, SIMD32 for 16-bit ops)
  double instr = (double)NWG * WG * ITER * 8;
  int ops_per = (PROBE_OP == 0 || PROBE_OP == 6 || PROBE_OP == 5) ? 2 : 1;
  printf("PROBE_OP %d: %.1f us, %.3f SIMD-instr/clk/EU (x%d ops each) @2.4GHz\n", PROBE_OP, ts[5],
         instr * ops_per / (ts[5] * 1e-6) / (32 * 8) / 2.4e9, ops_per);
}
