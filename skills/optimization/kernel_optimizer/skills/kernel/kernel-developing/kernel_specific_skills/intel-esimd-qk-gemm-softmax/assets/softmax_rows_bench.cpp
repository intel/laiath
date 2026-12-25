// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Row softmax for long rows (bf16 in/out, fp32 math), the softmax half of intel-esimd-qk-gemm-softmax.
//   y[r, :] = softmax(x[r, :]) over S columns; rows = heads x queries.
// One work-item per row; the row stays in registers as raw bf16 (S*2 bytes) across the three passes
// (max, exp-sum, scale), so DRAM traffic is one read + one write.  exp is recomputed in pass 3.
// Build: icpx -fsycl -O3 -fsycl-targets=spir64_gen -Xs "-device cri -options -doubleGRF" -DKO_S=4096 -DKO_WG=16
#include "bench_common.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <cstring>
#include <random>

#ifndef KO_S
#define KO_S 4096
#endif
#ifndef KO_WG
#define KO_WG 16
#endif
#ifndef KO_CH
#define KO_CH 128  // elements per chunk
#endif

using namespace sycl::ext::intel::esimd;
template <int N>
inline simd<float, N> bf_to_f(simd<uint16_t, N> u) SYCL_ESIMD_FUNCTION {
  simd<uint32_t, N> w = u;
  w <<= 16;
  return w.template bit_cast_view<float>().read();
}
#define TOF(...) bf_to_f<KO_CH>(__VA_ARGS__)
static const char* SKILL = "softmax-rows-esimd";

template <int S>
sycl::event softmax_rows(sycl::queue& q, const uint16_t* X, uint16_t* Y, int rows) {
  const size_t glob = ((size_t)rows + KO_WG - 1) / KO_WG * KO_WG;
  return q.parallel_for(sycl::nd_range<1>(glob, KO_WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t r = it.get_global_id(0);
    if (r >= (size_t)rows) return;
    constexpr int CH = KO_CH, NC = S / CH;
    const uint16_t* xp = X + r * S;
    simd<uint16_t, S> raw;
#pragma unroll
    for (int c = 0; c < NC; c++) raw.template select<CH, 1>(c * CH) = block_load<uint16_t, CH>(xp + c * CH);
    simd<float, CH> m = -INFINITY;
#pragma unroll
    for (int c = 0; c < NC; c++) m = max(m, TOF(raw.template select<CH, 1>(c * CH)));
    float mx = hmax<float>(m);
    constexpr float LOG2E = 1.4426950408889634f;
    const float mb = mx * LOG2E;
    simd<float, CH> sacc = 0.f;
#pragma unroll
    for (int c = 0; c < NC; c++) sacc += exp2(TOF(raw.template select<CH, 1>(c * CH)) * LOG2E - mb);
    const float inv = 1.f / reduce<float>(sacc, std::plus<>());
    uint16_t* yp = Y + r * S;
#pragma unroll
    for (int c = 0; c < NC; c++) {
      simd<float, CH> e = exp2(TOF(raw.template select<CH, 1>(c * CH)) * LOG2E - mb) * inv;
      simd<uint32_t, CH> b = e.template bit_cast_view<uint32_t>().read();
      b = (b + 0x7FFFu + ((b >> 16) & 1u)) >> 16;  // RNE to bf16
      block_store<uint16_t, CH>(yp + c * CH, simd<uint16_t, CH>(b));
    }
  });
}

static float bf2f(uint16_t h) { uint32_t w = (uint32_t)h << 16; float f; std::memcpy(&f, &w, 4); return f; }
static uint16_t f2bf(float f) { uint32_t b; std::memcpy(&b, &f, 4); return (uint16_t)((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16); }

int main() {
  sycl::queue q = bench::make_queue();
  constexpr int S = KO_S;
  // check
  {
    const int rows = 64;
    std::vector<uint16_t> hx((size_t)rows * S), hy((size_t)rows * S);
    std::mt19937 rng(7); std::uniform_real_distribution<float> d(-8.f, 8.f);
    for (auto& v : hx) v = f2bf(d(rng));
    uint16_t *X = sycl::malloc_device<uint16_t>(hx.size(), q), *Y = sycl::malloc_device<uint16_t>(hx.size(), q);
    q.memcpy(X, hx.data(), hx.size() * 2).wait();
    softmax_rows<S>(q, X, Y, rows).wait();
    q.memcpy(hy.data(), Y, hy.size() * 2).wait();
    double me = 0; bool ok = true;
    for (int r = 0; r < rows; r++) {
      double mx = -1e30, sum = 0;
      for (int j = 0; j < S; j++) mx = std::max(mx, (double)bf2f(hx[(size_t)r * S + j]));
      for (int j = 0; j < S; j++) sum += std::exp(bf2f(hx[(size_t)r * S + j]) - mx);
      for (int j = 0; j < S; j++) {
        double ref = std::exp(bf2f(hx[(size_t)r * S + j]) - mx) / sum, got = bf2f(hy[(size_t)r * S + j]);
        double e = std::fabs(got - ref); me = std::max(me, e);
        if (e > 1e-3 + 0.01 * ref) ok = false;
      }
    }
    char w[64]; std::snprintf(w, sizeof w, "S%d_rows%d", S, rows);
    bench::print_check(SKILL, w, ok, me);
    sycl::free(X, q); sycl::free(Y, q);
  }
  for (int rows : {32 * 1024, 32 * S}) {
    size_t n = (size_t)rows * S;
    double bytes = 2.0 * n * 2;
    int nc = bench::num_copies((size_t)bytes);
    std::vector<uint16_t> hx(n);
    for (size_t i = 0; i < n; i++) hx[i] = f2bf((float)((i * 2654435761u) % 1000) * 0.01f - 5.f);
    auto Xc = bench::alloc_copies(q, n, nc, &hx);
    auto Yc = bench::alloc_copies<uint16_t>(q, n, nc, nullptr);
    double us = bench::time_us(q, [&](int i) {
      sycl::event e = softmax_rows<S>(q, Xc[i % nc], Yc[i % nc], rows);
      return std::make_pair(e, e);
    });
    char shape[96]; std::snprintf(shape, sizeof shape, "S%d_rows%d_WG%d_CH%d_copies%d", S, rows, KO_WG, KO_CH, nc);
    bench::print_result(SKILL, shape, us, bytes, 0.0, false);
    bench::free_copies(q, Xc); bench::free_copies(q, Yc);
  }
  return 0;
}
