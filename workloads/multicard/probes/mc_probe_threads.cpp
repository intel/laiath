// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// WP0 thread probe (plan 2.6 (i)): two std::threads, one in-order SYCL queue each on its own device in one shared
// sycl::context, each with its own oneDNN engine/stream running an f32 GEMM 2048^3 plus a plain SYCL kernel loop.
// 10 s alone per card, then 10 s concurrent. PASS iff both ran and each concurrent throughput >= 0.8 x alone.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <level_zero/ze_api.h>
#include "oneapi/dnnl/dnnl.hpp"
#include "oneapi/dnnl/dnnl_sycl.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <thread>
#include <vector>

using clk = std::chrono::steady_clock;
static constexpr auto ZB = sycl::backend::ext_oneapi_level_zero;
static constexpr int M = 2048;
static constexpr double PHASE_S = 10.0;

struct Worker {
  sycl::device dev; std::unique_ptr<sycl::queue> q; dnnl::engine eng; dnnl::stream st;
  float *A = nullptr, *B = nullptr, *Cm = nullptr, *X = nullptr, *Y = nullptr; size_t nx = 16u << 20;
  dnnl::matmul mm; long long iters = 0;
};

static void init(Worker& w, sycl::context& ctx) {
  w.q.reset(new sycl::queue(ctx, w.dev, sycl::property_list{sycl::property::queue::in_order{}}));
  w.eng = dnnl::sycl_interop::make_engine(w.dev, ctx);
  w.st = dnnl::sycl_interop::make_stream(w.eng, *w.q);
  size_t e = (size_t)M * M;
  w.A = sycl::malloc_device<float>(e, *w.q); w.B = sycl::malloc_device<float>(e, *w.q); w.Cm = sycl::malloc_device<float>(e, *w.q);
  w.X = sycl::malloc_device<float>(w.nx, *w.q); w.Y = sycl::malloc_device<float>(w.nx, *w.q);
  w.q->fill(w.A, 0.5f, e); w.q->fill(w.B, 0.25f, e); w.q->fill(w.X, 1.0f, w.nx); w.q->fill(w.Y, 2.0f, w.nx); w.q->wait();
  dnnl::memory::desc ad({M, M}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::ab);
  dnnl::matmul::primitive_desc pd(w.eng, ad, ad, ad);
  w.mm = dnnl::matmul(pd);
}
static void step(Worker& w) {
  dnnl::memory::desc ad({M, M}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::ab);
  dnnl::memory a(ad, w.eng, w.A), b(ad, w.eng, w.B), c(ad, w.eng, w.Cm);
  w.mm.execute(w.st, {{DNNL_ARG_SRC, a}, {DNNL_ARG_WEIGHTS, b}, {DNNL_ARG_DST, c}});
  float *x = w.X, *y = w.Y;
  w.q->parallel_for(sycl::range<1>(w.nx), [=](sycl::id<1> i) { y[i] = y[i] * 0.999f + x[i]; });
  w.st.wait(); w.q->wait();
}
// run the given workers concurrently for PHASE_S seconds; returns iterations/s per worker
static std::vector<double> phase(std::vector<Worker*> ws) {
  std::atomic<bool> go{false}; std::vector<double> rate(ws.size(), 0.0); std::vector<std::thread> th;
  for (size_t k = 0; k < ws.size(); k++) th.emplace_back([&, k]() {
    Worker& w = *ws[k]; for (int i = 0; i < 3; i++) step(w);  // warm-up (JIT)
    while (!go.load()) std::this_thread::yield();
    long long n = 0; auto t0 = clk::now();
    while (std::chrono::duration<double>(clk::now() - t0).count() < PHASE_S) { step(w); n++; }
    rate[k] = n / std::chrono::duration<double>(clk::now() - t0).count();
  });
  std::this_thread::sleep_for(std::chrono::seconds(2)); go = true;  // bounded: warm-ups finish well inside 2 s typically; a late thread just starts later
  for (auto& t : th) t.join();
  return rate;
}

int main() {
  try {
    std::vector<sycl::device> found;
    for (auto& p : sycl::platform::get_platforms()) {
      if (p.get_backend() != ZB) continue;
      for (auto& d : p.get_devices(sycl::info::device_type::gpu)) {
        ze_device_properties_t pr = {ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES};
        zeDeviceGetProperties(sycl::get_native<ZB>(d), &pr);
        if (pr.deviceId == 0xe223) found.push_back(d);
      }
    }
    if (found.size() < 2) { std::printf("MC-PROBE threads FAIL ratio_min=0 reason=need-2-devices-found-%zu\n", found.size()); return 1; }
    sycl::context ctx(std::vector<sycl::device>{found[0], found[1]});
    Worker w[2]; for (int i = 0; i < 2; i++) { w[i].dev = found[i]; init(w[i], ctx); }
    double alone[2];
    for (int i = 0; i < 2; i++) { auto r = phase({&w[i]}); alone[i] = r[0]; std::printf("threads alone card=%d iters_per_s=%.2f\n", i, alone[i]); }
    auto both = phase({&w[0], &w[1]});
    double ratio_min = 1e30; bool ran = true;
    for (int i = 0; i < 2; i++) {
      std::printf("threads concurrent card=%d iters_per_s=%.2f\n", i, both[i]);
      if (alone[i] <= 0 || both[i] <= 0) { ran = false; continue; }
      double r = both[i] / alone[i]; if (r < ratio_min) ratio_min = r;
    }
    bool pass = ran && ratio_min >= 0.8;
    std::printf("MC-PROBE threads %s ratio_min=%.3f\n", pass ? "PASS" : "FAIL", ran ? ratio_min : 0.0);
    return pass ? 0 : 1;
  } catch (const std::exception& e) {
    std::printf("MC-PROBE threads FAIL ratio_min=0 error=%s\n", e.what()); return 1;
  }
}
