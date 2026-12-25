// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Shared host side for MXFP4 GEMV / small-M GEMM (B70), weights MXFP4, x / y BF16.
//
// Format = GGUF MXFP4 (llama.cpp block_mxfp4): per 32-weight block
//   uint8_t e;  uint8_t qs[16];             // 17 B -> 4.25 bpw
//   w[j]    = kvalues_mxfp4[qs[j] & 15]  * 2^(e-128)   j = 0..15
//   w[j+16] = kvalues_mxfp4[qs[j] >> 4]  * 2^(e-128)
//   kvalues_mxfp4 = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12} (= 2 x FP4 E2M1)
// Device layout = SoA split of the same bytes (zero extra bytes):
//   qs [N][K/32][16] u8       (original byte order; each row a contiguous K/2 B stream)
//   e  [N/16][K/32][16] u8    (16 rows of a DPAS row block share one 16 B line per block)
#pragma once
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>

using bf16 = sycl::ext::oneapi::bfloat16;
constexpr double ROOF_GBPS = 587.4;  // B70 Linux sustained READ (skills/HW/bmg-b70)
static const int8_t kv_mxfp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

inline int env_int(const char* n, int def) {
  const char* v = getenv(n);
  return v ? atoi(v) : def;
}

struct HostMX {
  int N, K;
  std::vector<uint8_t> qs;  // N*K/2
  std::vector<uint8_t> e;   // N*K/32 (row-major [N][K/32])
};

inline HostMX make_mx(int N, int K, uint32_t seed) {
  HostMX w{N, K, {}, {}};
  w.qs.resize((size_t)N * K / 2);
  w.e.resize((size_t)N * K / 32);
  std::mt19937 rng(seed);
  for (auto& v : w.qs) v = rng() & 255;
  for (auto& v : w.e) v = 118 + rng() % 8;  // scales 2^-10 .. 2^-3
  return w;
}

inline float e8m0_half(uint8_t e) { return std::ldexp(1.0f, (int)e - 128); }

// y[m][n] = sum_k x[m][k] * W[n][k], double accumulation.
inline void ref_gemm(const HostMX& w, const std::vector<bf16>& x, int M, std::vector<double>& y) {
  int N = w.N, K = w.K;
  y.assign((size_t)M * N, 0.0);
  std::vector<float> wr(K);
  for (int n = 0; n < N; n++) {
    for (int g = 0; g < K / 32; g++) {
      float s = e8m0_half(w.e[(size_t)n * (K / 32) + g]);
      const uint8_t* q = &w.qs[((size_t)n * (K / 32) + g) * 16];
      for (int j = 0; j < 16; j++) {
        wr[g * 32 + j] = kv_mxfp4[q[j] & 15] * s;
        wr[g * 32 + j + 16] = kv_mxfp4[q[j] >> 4] * s;
      }
    }
    for (int m = 0; m < M; m++) {
      double acc = 0;
      for (int k = 0; k < K; k++) acc += (double)wr[k] * (double)(float)x[(size_t)m * K + k];
      y[(size_t)m * N + n] = acc;
    }
  }
}

inline std::vector<uint8_t> repack_e16(const HostMX& w) {
  std::vector<uint8_t> r(w.e.size());
  const int G = w.K / 32;
  for (int n = 0; n < w.N; n++)
    for (int g = 0; g < G; g++) r[((size_t)(n / 16) * G + g) * 16 + n % 16] = w.e[(size_t)n * G + g];
  return r;
}

// Rotating device copies so the 8.9 MB weight never sits in the ~26 MB L2.
struct DevMX {
  int copies;
  std::vector<uint8_t*> qs, e;
};

inline DevMX upload(sycl::queue& q, const HostMX& w, int copies) {
  DevMX dv{copies, {}, {}};
  std::vector<uint8_t> er = repack_e16(w);
  for (int c = 0; c < copies; c++) {
    auto* a = sycl::malloc_device<uint8_t>(w.qs.size(), q);
    auto* b = sycl::malloc_device<uint8_t>(w.e.size(), q);
    q.memcpy(a, w.qs.data(), w.qs.size());
    q.memcpy(b, er.data(), er.size());
    dv.qs.push_back(a);
    dv.e.push_back(b);
  }
  q.wait();
  return dv;
}

inline double elapsed_us(const sycl::event& e) {
  auto s = e.get_profiling_info<sycl::info::event_profiling::command_start>();
  auto t = e.get_profiling_info<sycl::info::event_profiling::command_end>();
  return (t - s) * 1e-3;
}

inline double time_kernel(sycl::queue& q, int copies, const std::function<sycl::event(int)>& launch) {
  int iters = env_int("ITERS", 400);
  for (int i = 0; i < 50; i++) launch(i % copies);
  q.wait();
  std::vector<sycl::event> ev;
  for (int i = 0; i < iters; i++) ev.push_back(launch(i % copies));
  q.wait();
  std::vector<double> t;
  for (auto& e : ev) t.push_back(elapsed_us(e));
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

inline double traffic_bytes(const HostMX& w, int M) {
  return (double)w.qs.size() + w.e.size() + 2.0 * M * w.K + 2.0 * M * w.N;
}

inline bool check(const std::vector<bf16>& y, const std::vector<double>& ref, const char* tag,
                  double tol = 8e-3) {
  double rms = 0, maxe = 0;
  for (double r : ref) rms += r * r;
  rms = std::sqrt(rms / ref.size());
  size_t bad = 0;
  for (size_t i = 0; i < ref.size(); i++) {
    double e = std::fabs((double)(float)y[i] - ref[i]);
    maxe = std::max(maxe, e);
    if (e > tol * rms + 8e-3 * std::fabs(ref[i])) bad++;  // bf16 output: 2^-8 rel rounding
  }
  if (getenv("DUMP"))
    for (int i = 0; i < 6; i++) printf("  y[%d]=%.5f ref=%.5f\n", i, (float)y[i], ref[i]);
  printf("[%s] check: rms(ref)=%.4f max_abs_err=%.3e (%.2e rms) bad=%zu/%zu -> %s\n", tag, rms, maxe,
         maxe / rms, bad, ref.size(), bad ? "FAIL" : "PASS");
  return bad == 0;
}

inline void report(const char* tag, const HostMX& w, int M, double us) {
  double gbps = traffic_bytes(w, M) / (us * 1e-6) / 1e9;
  printf("[%s] M=%d N=%d K=%d  median %.2f us  %.1f GB/s  %.1f%% of %.1f GB/s\n", tag, M, w.N, w.K, us,
         gbps, 100 * gbps / ROOF_GBPS, ROOF_GBPS);
}
