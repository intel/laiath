// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Row softmax for long rows (bf16 in/out, fp32 math), plain-SYCL counterpart of softmax_rows_bench.cpp (ESIMD).
//   y[r, :] = softmax(x[r, :]) over S columns; rows = heads x queries.
// One sub-group (16 lanes) per row: chunk c of 128 elements is one coalesced 256 B message (lane L owns elements
// c*128 + 8L .. +7), the same messages the ESIMD kernel issues as block_load<uint16_t, 128>. The row stays in
// registers as raw bf16 across the three passes (max, exp-sum, scale); one sub-group max and one sum per row.
// Build: icpx -fsycl -O3 -fsycl-targets=spir64_gen -Xs "-device cri -options -doubleGRF" -DKO_S=4096 -DKO_WG=16
#include "bench_common.hpp"
#include <cstring>
#include <random>

#ifndef KO_S
#define KO_S 4096
#endif
#ifndef KO_WG
#define KO_WG 16  // sub-groups (rows) per work-group
#endif
static const char* SKILL = "softmax-rows-sycl";

template <int S>
sycl::event softmax_rows(sycl::queue& q, const uint16_t* X, uint16_t* Y, int rows) {
  const size_t glob = ((size_t)rows + KO_WG - 1) / KO_WG * KO_WG;
  return q.parallel_for(sycl::nd_range<1>(glob * 16, KO_WG * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    using U8 = sycl::vec<uint16_t, 8>;
    auto sg = it.get_sub_group();
    const int lane = (int)sg.get_local_linear_id();
    const size_t r = it.get_global_id(0) / 16;
    if (r >= (size_t)rows) return;
    constexpr int NC = S / 128;
    const uint16_t* xp = X + r * S + lane * 8;
    U8 raw[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) raw[c] = *reinterpret_cast<const U8*>(xp + c * 128);
    auto tof = [](uint16_t u) { return sycl::bit_cast<float>((uint32_t)u << 16); };
    float m = -INFINITY;
#pragma unroll
    for (int c = 0; c < NC; c++)
#pragma unroll
      for (int j = 0; j < 8; j++) m = sycl::fmax(m, tof(raw[c][j]));
    const float mx = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
    constexpr float LOG2E = 1.4426950408889634f;
    const float mb = mx * LOG2E;
    float s = 0.f;
#pragma unroll
    for (int c = 0; c < NC; c++)
#pragma unroll
      for (int j = 0; j < 8; j++) s += sycl::exp2(tof(raw[c][j]) * LOG2E - mb);
    const float inv = 1.f / sycl::reduce_over_group(sg, s, sycl::plus<float>());
    uint16_t* yp = Y + r * S + lane * 8;
#pragma unroll
    for (int c = 0; c < NC; c++) {
      U8 o;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint32_t b = sycl::bit_cast<uint32_t>(sycl::exp2(tof(raw[c][j]) * LOG2E - mb) * inv);
        o[j] = (uint16_t)((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);  // RNE to bf16
      }
      *reinterpret_cast<U8*>(yp + c * 128) = o;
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
    char shape[96]; std::snprintf(shape, sizeof shape, "S%d_rows%d_WG%d_copies%d", S, rows, KO_WG, nc);
    bench::print_result(SKILL, shape, us, bytes, 0.0, false);
    bench::free_copies(q, Xc); bench::free_copies(q, Yc);
  }
  return 0;
}
