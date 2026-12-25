// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// DPAS latency/throughput probe (B70): NCH independent accumulator chains of dpas<8,RC> fp16.
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdio>
#include <vector>
using namespace sycl;
using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
#ifndef NCH
#define NCH 1
#endif
#ifndef RCP
#define RCP 8
#endif
#ifndef TPE  // threads per EU (launch size)
#define TPE 4
#endif
constexpr int ITER = 2048;
int main() {
  queue q(gpu_selector_v, property::queue::enable_profiling{});
  const int nthr = 32 * 8 * TPE;
  float* out = malloc_device<float>(nthr * 16, q);
  auto run = [&] {
    return q.parallel_for(nd_range<1>(nthr, 8), [=](nd_item<1> it) SYCL_ESIMD_KERNEL {
      simd<sycl::half, 256> B(it.get_global_id(0) & 7, 1);
      simd<sycl::half, RCP * 16> A(1, 0);
      simd<float, RCP * 16> c[NCH];
      for (int j = 0; j < NCH; j++) c[j] = 0;
      for (int i = 0; i < ITER / NCH; i++)
#pragma unroll
        for (int j = 0; j < NCH; j++) c[j] = xmx::dpas<8, RCP, float>(c[j], B, A);
      simd<float, 16> r = 0;
      for (int j = 0; j < NCH; j++) r += c[j].select<16, 1>(0);
      block_store<float, 16>(out + it.get_global_id(0) * 16, r);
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
  double t = ts[5];
  double clk_per_dpas_per_thread = t * 1e-6 * 2.6e9 / ITER;
  double flops = (double)nthr * ITER * RCP * 16 * 16 * 2;
  printf("RC=%d chains=%d thr/EU=%d: %.1f us  %.1f clk per dpas per thread  %.1f TFLOPS\n", RCP, NCH,
         TPE, t, clk_per_dpas_per_thread, flops / (t * 1e-6) / 1e12);
}
