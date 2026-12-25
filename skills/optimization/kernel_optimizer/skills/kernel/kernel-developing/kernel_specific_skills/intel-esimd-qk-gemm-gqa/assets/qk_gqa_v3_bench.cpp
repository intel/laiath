// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qk-gemm-gqa v3: scores[b, kvh*G+g, 0, n] = scale * dot(Q[b, kvh*G+g, 0, :], K[b, kvh, n, :]) on XMX.
//   S^T [16 keys][16 cols] = K Q^T: K tiles are DPAS A operands read with plain 2D block loads (16 keys x
//   64 B rows, 4 messages per 16 keys, one tile ahead), Q^T is a constant B tile per 16 d (cols >= G zero).
//   One work-item = R consecutive keys of one (b, kv head). seq (q_len) = 1 only.
// Build: icpx -fsycl -O3 -fsycl-targets=spir64_gen -Xs "-device cri -options \"-ze-exp-register-file-size 512\"" \
//          -DKO_R=128 -DKO_WG=8 qk_gqa_v3_bench.cpp
#include "bench_common.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>

#ifndef KO_R
#define KO_R 128
#endif
#ifndef KO_WG
#define KO_WG 8
#endif

using bench::h2f;
using sycl::half;
static const char* SKILL = "intel-esimd-qk-gemm-gqa-v3";
constexpr int HD = 128, NH = 32, NKV = 8, G = NH / NKV;

template <int HD_, int G_, int R>
sycl::event qk_gqa_v3(sycl::queue& q, const half* Q, const half* K, half* S, int bsz, int nkv, int seq, int nb,
                      float scale) {
  static_assert(HD_ == 128 && G_ <= 16 && R % 16 == 0, "HD 128, G <= 16, R multiple of 16");
  const int nchunk = (nb + R - 1) / R;
  const size_t total = (size_t)bsz * nkv * nchunk;
  const size_t glob = (total + KO_WG - 1) / KO_WG * KO_WG;
  return q.parallel_for(sycl::nd_range<1>(glob, KO_WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    using namespace sycl::ext::intel::esimd;
    namespace xesimd = sycl::ext::intel::experimental::esimd;
    const size_t t = it.get_global_id(0);
    if (t >= total) return;
    const int c = (int)(t % nchunk);
    const size_t bk = t / nchunk;  // b*nkv + kvh
    const size_t hbase = bk * G_;
    // Q^T B tiles (VNNI): dword [kk][d pair][col]
    simd<half, G_ * HD_> qh;
#pragma unroll
    for (int g = 0; g < G_; g++) qh.template select<HD_, 1>(g * HD_) = block_load<half, HD_>(Q + (hbase + g) * HD_);
    qh = simd<half, G_ * HD_>(simd<float, G_ * HD_>(qh) * scale);
    simd<uint32_t, 8 * 128> qb = 0;
    {
      auto qd = qh.template bit_cast_view<uint32_t>();
#pragma unroll
      for (int kk = 0; kk < 8; kk++)
#pragma unroll
        for (int g = 0; g < G_; g++) qb.template select<8, 16>(kk * 128 + g) = qd.template select<8, 1>(g * 64 + kk * 8);
    }
    const half* kb0 = K + bk * (size_t)nb * HD_;
    const int n0 = c * R;
    xesimd::config_2d_mem_access<half, 16, 16, 2> pk(kb0, HD_ * 2 - 1, (uint32_t)nb - 1, HD_ * 2 - 1, 0u, (uint32_t)n0);
    simd<half, 2048> kbuf[2];
#define KO_QK_LOAD(BUF, TOK) do { \
      pk.set_y((uint32_t)(TOK)); \
      _Pragma("unroll") for (int m2 = 0; m2 < 4; m2++) { \
        pk.set_x((uint32_t)m2 * 32); \
        kbuf[BUF].template select<512, 1>(m2 * 512) = xesimd::lsc_load_2d<half, 16, 16, 2, false, false, \
            xesimd::cache_hint::cached, xesimd::cache_hint::cached>(pk); \
      } } while (0)
    KO_QK_LOAD(0, n0);
    simd<uint32_t, 16> offs(0u, (uint32_t)sizeof(half));
#pragma unroll
    for (int i = 0; i < R / 16; i++) {
      const int cur = i & 1;
      const int t0 = n0 + i * 16;
      if (t0 >= nb) break;
      if (i + 1 < R / 16 && t0 + 16 < nb) KO_QK_LOAD(cur ^ 1, t0 + 16);
      simd<float, 256> st;
#pragma unroll
      for (int rb = 0; rb < 2; rb++) {
        simd<float, 128> acc = 0;
#pragma unroll
        for (int kk = 0; kk < 8; kk++)
          acc = sycl::ext::intel::esimd::xmx::dpas<8, 8, float, float, half, half>(
              acc, simd<half, 256>(qb.template bit_cast_view<half>().template select<256, 1>(kk * 256)),
              simd<half, 128>(kbuf[cur].template select<128, 1>((kk >> 1) * 512 + (kk & 1) * 256 + rb * 128)));
        st.template select<128, 1>(rb * 128) = acc;
      }
      simd_mask<16> m = (simd<int, 16>(t0, 1) < nb);
#pragma unroll
      for (int g = 0; g < G_; g++) {
        simd<half, 16> o = st.template select<16, 16>(g);
        scatter<half, 16>(S + (hbase + g) * nb + t0, offs, o, m);
      }
    }
#undef KO_QK_LOAD
  });
}

static void check(sycl::queue& q, int bsz, int seq, int nb) {
  size_t nq = (size_t)bsz * NH * seq * HD, nk = (size_t)bsz * NKV * nb * HD, ns = (size_t)bsz * NH * seq * nb;
  float scale = 1.f / std::sqrt((float)HD);
  std::vector<half> hq(nq), hk(nk), hs(ns);
  bench::fill_uniform(hq, -1.f, 1.f, 21);
  bench::fill_uniform(hk, -1.f, 1.f, 22);
  half *Q = sycl::malloc_device<half>(nq, q), *K = sycl::malloc_device<half>(nk, q), *S = sycl::malloc_device<half>(ns, q);
  q.memcpy(Q, hq.data(), nq * 2); q.memcpy(K, hk.data(), nk * 2); q.memset(S, 0, ns * 2); q.wait();
  qk_gqa_v3<HD, G, KO_R>(q, Q, K, S, bsz, NKV, seq, nb, scale).wait();
  q.memcpy(hs.data(), S, ns * 2).wait();
  double max_err = 0; bool ok = true;
  for (int bb = 0; bb < bsz; bb++)
    for (int h = 0; h < NH; h++)
      for (int s = 0; s < seq; s++)
        for (int n = 0; n < nb; n++) {
          const half* qv = &hq[(((size_t)bb * NH + h) * seq + s) * HD];
          const half* kv = &hk[(((size_t)bb * NKV + h / G) * nb + n) * HD];
          float acc = 0;
          for (int d = 0; d < HD; d++) acc += h2f(qv[d]) * h2f(kv[d]);
          acc *= scale;
          double e = std::fabs(h2f(hs[(((size_t)bb * NH + h) * seq + s) * nb + n]) - acc);
          max_err = std::max(max_err, e);
          if (!(e <= 0.02 + 0.01 * std::fabs(acc))) ok = false;
        }
  char what[128];
  std::snprintf(what, sizeof what, "v3_R%d_WG%d_b%d_h%d_kvh%d_s%d_nb%d_d%d", KO_R, KO_WG, bsz, NH, NKV, seq, nb, HD);
  bench::print_check(SKILL, what, ok, max_err, "");
  sycl::free(Q, q); sycl::free(K, q); sycl::free(S, q);
}

static void perf(sycl::queue& q, int bsz, int seq, int nb) {
  size_t nq = (size_t)bsz * NH * seq * HD, nk = (size_t)bsz * NKV * nb * HD, ns = (size_t)bsz * NH * seq * nb;
  double bytes = (double)(nq + nk + ns) * 2;
  double flops = 2.0 * bsz * NH * seq * (double)nb * HD;
  float scale = 1.f / std::sqrt((float)HD);
  int nc = bench::num_copies((size_t)bytes);
  std::vector<half> hk(nk);
  bench::fill_uniform(hk, -1.f, 1.f, 23);
  std::vector<half> hq(nq, half(0.5f));
  auto Qc = bench::alloc_copies(q, nq, nc, &hq);
  auto Kc = bench::alloc_copies(q, nk, nc, &hk);
  auto Sc = bench::alloc_copies<half>(q, ns, nc, nullptr);
  double us = bench::time_us(q, [&](int i) {
    int c = i % nc;
    sycl::event e = qk_gqa_v3<HD, G, KO_R>(q, Qc[c], Kc[c], Sc[c], bsz, NKV, seq, nb, scale);
    return std::make_pair(e, e);
  });
  char shape[128];
  std::snprintf(shape, sizeof shape, "v3_R%d_WG%d_b%d_h%d_kvh%d_s%d_kv%d_d%d_copies%d", KO_R, KO_WG, bsz, NH, NKV, seq,
                nb, HD, nc);
  bench::print_result(SKILL, shape, us, bytes, flops, false);
  bench::free_copies(q, Qc); bench::free_copies(q, Kc); bench::free_copies(q, Sc);
}

int main() {
  sycl::queue q = bench::make_queue();
  check(q, 1, 1, 256);
  check(q, 2, 1, 100);  // tail chunk
  perf(q, 1, 1, 8192);
  perf(q, 1, 1, 32768);
  perf(q, 4, 1, 8192);
  perf(q, 4, 1, 32768);
  perf(q, 1, 1, 512);
  return 0;
}
