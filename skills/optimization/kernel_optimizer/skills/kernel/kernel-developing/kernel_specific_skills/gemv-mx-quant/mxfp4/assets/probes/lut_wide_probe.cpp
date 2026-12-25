// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Lookup-throughput probe on B70 (copy of iq2-xxs/assets/probes/lut_probe.cpp + MODE 10/11:
// SIMD32 / SIMD64 VS=1 slm_gather). Lock the clock first; unlocked reads ~half the real rate.
// MODE 0: slm_gather VS=1 u32   1: slm_gather VS=2   2: slm_gather VS=4
// MODE 3: global (L1) gather VS=2   4: GRF table, simd::iselect u32 (indirect)
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>
#include <cstdio>
#include <vector>
#include <algorithm>
using namespace sycl;
using namespace sycl::ext::intel::esimd;
#ifndef MODE
#define MODE 1
#endif
constexpr int ITER = 512, WG = 8, NWG = 32 * 8 * 8 / WG * 4;
int main() {
  queue q(gpu_selector_v, property::queue::enable_profiling{});
  uint32_t* tab = malloc_device<uint32_t>(1024, q);
  std::vector<uint32_t> h(1024);
  for (int i = 0; i < 1024; i++) h[i] = i * 2654435761u;
  q.memcpy(tab, h.data(), 4096).wait();
  uint32_t* out = malloc_device<uint32_t>(NWG * WG * 16, q);
  auto run = [&] {
    return q.parallel_for(nd_range<1>(NWG * WG, WG), [=](nd_item<1> it) SYCL_ESIMD_KERNEL {
      slm_init<4096>();
      int t = it.get_local_id(0);
      simd<uint32_t, 128> v = block_load<uint32_t, 128>(tab + t * 128);
      slm_block_store<uint32_t, 128>(t * 512, v);
      barrier();
      simd<uint32_t, 16> idx(it.get_global_id(0) * 16, 1);
      simd<uint32_t, 16> acc = 0;
#if MODE == 4
      simd<uint32_t, 256> g = block_load<uint32_t, 256>(tab);
#endif
#pragma unroll 8
      for (int i = 0; i < ITER; i++) {
        idx = (idx * 1103515245u + 12345u);
        simd<uint32_t, 16> o = (idx >> 8) & 255;
#if MODE == 0
        acc ^= slm_gather<uint32_t, 16>(o << 2);
#elif MODE == 10
        simd<uint32_t, 32> o2; o2.select<16,1>(0)=o; o2.select<16,1>(16)=o^0x55;
        simd<uint32_t, 32> r = slm_gather<uint32_t, 32>(o2 << 2);
        acc ^= r.select<16, 1>(0) ^ r.select<16, 1>(16);
#elif MODE == 11
        simd<uint32_t, 64> o2; o2.select<16,1>(0)=o; o2.select<16,1>(16)=o^0x55; o2.select<16,1>(32)=o^0xAA; o2.select<16,1>(48)=o^0x33;
        simd<uint32_t, 64> r = slm_gather<uint32_t, 64>(o2 << 2);
        acc ^= r.select<16, 1>(0) ^ r.select<16, 1>(16) ^ r.select<16, 1>(32) ^ r.select<16, 1>(48);
#elif MODE == 1
        simd<uint32_t, 32> r = slm_gather<uint32_t, 32, 2>(o << 3);
        acc ^= r.select<16, 1>(0) ^ r.select<16, 1>(16);
#elif MODE == 2
        simd<uint32_t, 64> r = slm_gather<uint32_t, 64, 4>((o & 127) << 4);
        acc ^= r.select<16, 1>(0) ^ r.select<16, 1>(16) ^ r.select<16, 1>(32) ^ r.select<16, 1>(48);
#elif MODE == 3
        simd<uint32_t, 32> r = gather<uint32_t, 32, 2>(tab, o << 3);
        acc ^= r.select<16, 1>(0) ^ r.select<16, 1>(16);
#elif MODE >= 7  // C interleaved copies: entry e of copy c at (e*C + c)*16, lane i -> copy i%C
        constexpr int C = MODE == 7 ? 4 : (MODE == 8 ? 8 : 2);
        simd<uint32_t, 16> ln(0, 1);
        simd<uint32_t, 64> r = slm_gather<uint32_t, 64, 4>((((o & (255 / C)) * C) + (ln % C)) << 4);
        acc ^= r.select<16, 1>(0) ^ r.select<16, 1>(16) ^ r.select<16, 1>(32) ^ r.select<16, 1>(48);
#elif MODE == 4
        simd<uint16_t, 16> o16 = o;
        acc ^= g.iselect(o16);
#endif
      }
      block_store<uint32_t, 16>(out + it.get_global_id(0) * 16, acc);
    });
  };
  run().wait();
  std::vector<double> ts;
  for (int r = 0; r < 20; r++) {
    auto e = run();
    e.wait();
    ts.push_back((e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                  e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3);
  }
  std::sort(ts.begin(), ts.end());
  double lanes = (double)NWG * WG * ITER * 16;
  printf("MODE %d: %.1f us, %.2f G lane-lookups/s, %.2f lane-lookups/clk/core @2.4GHz\n", MODE,
         ts[10], lanes / ts[10] * 1e-3, lanes / (ts[10] * 1e-6) / 32 / 2.4e9);
}
