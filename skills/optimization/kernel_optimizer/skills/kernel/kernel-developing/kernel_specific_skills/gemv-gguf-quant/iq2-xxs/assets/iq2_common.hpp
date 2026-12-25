// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Shared host side for the IQ2_XXS GEMV/small-M GEMM probes (ESIMD + sycl-tla).
//
// Format = GGUF IQ2_XXS (llama.cpp block_iq2_xxs): per 256-weight super-block
//   ggml_half d; uint16_t qs[32];          // 66 B -> 2.0625 bpw
// qs viewed as 8 x (u32 lo, u32 hi), one pair per 32-weight group:
//   lo bytes l=0..3 : grid index (iq2xxs_grid[256], 8 weights each, values {8,25,43})
//   hi bits 7l..7l+6: sign index (ksigns_iq2xs: 7 bits + even-parity bit 7)
//   hi bits 28..31  : 4-bit group scale, db = d * (0.5 + s) * 0.25
// Device layout = SoA split of the same bytes (zero extra bytes):
//   qs [N][K/32][2] u32   (original byte order, d stripped out)
//   d  [N][K/256]   fp16
// so every row's qs is a contiguous, 1024 B (K=4096) aligned stream.
#pragma once
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>
#include "iq2_tables.h"

constexpr double ROOF_GBPS = 587.4;  // B70 Linux sustained READ (skills/HW/bmg-b70)

inline int env_int(const char* n, int def) {
  const char* v = getenv(n);
  return v ? atoi(v) : def;
}

struct HostIQ2 {
  int N, K;
  std::vector<uint32_t> qs;  // N*K/32*2
  std::vector<sycl::half> d; // N*K/256
  size_t qs_bytes() const { return qs.size() * 4; }
  size_t d_bytes() const { return d.size() * 2; }
};

inline uint8_t ksign(uint32_t s7) {
  return (uint8_t)(s7 | ((__builtin_popcount(s7) & 1) << 7));
}

inline HostIQ2 make_iq2(int N, int K, uint32_t seed) {
  HostIQ2 w{N, K, {}, {}};
  w.qs.resize((size_t)N * K / 32 * 2);
  w.d.resize((size_t)N * K / 256);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dd(0.5e-3f, 2e-3f);
  for (auto& v : w.d) v = sycl::half(dd(rng));
  for (size_t g = 0; g < w.qs.size() / 2; g++) {
    uint32_t lo = rng(), hi = 0;
    for (int l = 0; l < 4; l++) hi |= (rng() & 127u) << (7 * l);
    hi |= (rng() & 15u) << 28;
    w.qs[2 * g] = lo;
    w.qs[2 * g + 1] = hi;
  }
  return w;
}

// y[m][n] = sum_k x[m][k] * W[n][k], double accumulation.
inline void ref_gemm(const HostIQ2& w, const std::vector<sycl::half>& x, int M,
                     std::vector<double>& y) {
  int N = w.N, K = w.K;
  y.assign((size_t)M * N, 0.0);
  std::vector<float> wr(K);
  for (int n = 0; n < N; n++) {
    for (int g = 0; g < K / 32; g++) {
      uint32_t lo = w.qs[((size_t)n * (K / 32) + g) * 2];
      uint32_t hi = w.qs[((size_t)n * (K / 32) + g) * 2 + 1];
      float d = (float)w.d[(size_t)n * (K / 256) + g / 8];
      float db = d * (0.5f + (hi >> 28)) * 0.25f;
      for (int l = 0; l < 4; l++) {
        const uint8_t* gr = (const uint8_t*)(iq2xxs_grid + ((lo >> (8 * l)) & 255));
        uint8_t s = ksign((hi >> (7 * l)) & 127);
        for (int j = 0; j < 8; j++)
          wr[g * 32 + l * 8 + j] = db * gr[j] * ((s >> j) & 1 ? -1.f : 1.f);
      }
    }
    for (int m = 0; m < M; m++) {
      double acc = 0;
      for (int k = 0; k < K; k++) acc += (double)wr[k] * (double)(float)x[(size_t)m * K + k];
      y[(size_t)m * N + n] = acc;
    }
  }
}

// Rotating device copies so the 4.3 MB weight never sits in the ~26 MB L2.
struct DevIQ2 {
  int copies;
  std::vector<uint32_t*> qs;
  std::vector<sycl::half*> d;
};

// d16 layout (same bytes, reordered): d16[(n/16)*(K/256) + sb][n%16] -- the 16 rows of a
// DPAS row block share one contiguous 32 B line per super-block (one block load, not a
// 16-lane strided gather). qs keeps the original IQ2_XXS byte order.
inline std::vector<sycl::half> repack_d16(const HostIQ2& w) {
  std::vector<sycl::half> r(w.d.size());
  const int SB = w.K / 256;
  for (int n = 0; n < w.N; n++)
    for (int sb = 0; sb < SB; sb++)
      r[((size_t)(n / 16) * SB + sb) * 16 + n % 16] = w.d[(size_t)n * SB + sb];
  return r;
}

inline DevIQ2 upload(sycl::queue& q, const HostIQ2& w, int copies, bool d16 = false) {
  DevIQ2 dv{copies, {}, {}};
  std::vector<sycl::half> dr = d16 ? repack_d16(w) : w.d;
  for (int c = 0; c < copies; c++) {
    auto* a = sycl::malloc_device<uint32_t>(w.qs.size(), q);
    auto* b = sycl::malloc_device<sycl::half>(w.d.size(), q);
    q.memcpy(a, w.qs.data(), w.qs_bytes());
    q.memcpy(b, dr.data(), w.d_bytes());
    dv.qs.push_back(a);
    dv.d.push_back(b);
  }
  q.wait();
  return dv;
}

inline double elapsed_us(const sycl::event& e) {
  auto s = e.get_profiling_info<sycl::info::event_profiling::command_start>();
  auto t = e.get_profiling_info<sycl::info::event_profiling::command_end>();
  return (t - s) * 1e-3;
}

// Runs launch(copy) back-to-back over rotating copies; returns median device us.
inline double time_kernel(sycl::queue& q, int copies,
                          const std::function<sycl::event(int)>& launch,
                          int iters = 0) {
  if (!iters) iters = env_int("ITERS", 400);
  for (int i = 0; i < 50; i++) launch(i % copies);
  q.wait();
  std::vector<sycl::event> ev;
  ev.reserve(iters);
  for (int i = 0; i < iters; i++) ev.push_back(launch(i % copies));
  q.wait();
  std::vector<double> t;
  for (auto& e : ev) t.push_back(elapsed_us(e));
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

inline double traffic_bytes(const HostIQ2& w, int M) {
  return (double)w.qs_bytes() + w.d_bytes() + 2.0 * M * w.K + 2.0 * M * w.N;
}

// max |err| / rms(ref); also counts elements outside abs+rel tolerance.
inline bool check(const std::vector<sycl::half>& y, const std::vector<double>& ref,
                  const char* tag, double tol = 2e-3) {
  double rms = 0, maxe = 0;
  for (size_t i = 0; i < ref.size(); i++) rms += ref[i] * ref[i];
  rms = std::sqrt(rms / ref.size());
  size_t bad = 0;
  for (size_t i = 0; i < ref.size(); i++) {
    double e = std::fabs((double)(float)y[i] - ref[i]);
    maxe = std::max(maxe, e);
    if (e > tol * rms + 1e-3 * std::fabs(ref[i])) bad++;
  }
  if (getenv("DUMP"))
    for (int i = 0; i < 6; i++) printf("  y[%d]=%.4f ref=%.4f | y[%d]=%.4f ref=%.4f\n", i, (float)y[i], ref[i], 4096 + i,
                                       (float)y[4096 + i], ref[4096 + i]);
  printf("[%s] check: rms(ref)=%.4f max_abs_err=%.3e (%.2e rms) bad=%zu/%zu -> %s\n",
         tag, rms, maxe, maxe / rms, bad, ref.size(), bad ? "FAIL" : "PASS");
  return bad == 0;
}

inline void report(const char* tag, const HostIQ2& w, int M, double us) {
  double gbps = traffic_bytes(w, M) / (us * 1e-6) / 1e9;
  printf("[%s] M=%d N=%d K=%d  median %.2f us  %.1f GB/s  %.1f%% of %.1f GB/s\n", tag, M,
         w.N, w.K, us, gbps, 100 * gbps / ROOF_GBPS, ROOF_GBPS);
}

// TSC instrumentation analysis: tb[thread*16 + k], k = 0 entry, 1 after barrier, 2+rb end of
// block rb, 10 after the block loop, 11 end. Prints means relative to the kernel's first entry.
inline void tsc_report(const uint32_t* tb, int nthr, int RBn) {
  uint32_t t0 = 0xffffffffu;
  for (int i = 0; i < nthr; i++) t0 = std::min(t0, tb[i * 16]);
  const int K[] = {0, 14, 1, 12, 2, 13, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  printf("TSC mean (min/max) rel. to first entry:\n");
  for (int k : K) {
    if (k >= 2 + RBn && k < 10) continue;
    if (k == 14 && tb[14] == 0) continue;
    double s = 0; uint32_t mn = 0xffffffffu, mx = 0;
    for (int i = 0; i < nthr; i++) { uint32_t v = tb[i * 16 + k] - t0; s += v; mn = std::min(mn, v); mx = std::max(mx, v); }
    printf("  pt%2d: %8.0f (%u / %u)\n", k, s / nthr, mn, mx);
  }
}
