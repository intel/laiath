// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qk-gemm-gqa v3, sycl-tla counterpart: the same S^T [16 keys][16 cols] = K Q^T as qk_gqa_v3_bench.cpp, written in
// plain SYCL on sycl-tla's Xe atoms so that both compile to the same messages:
//   K: XE_2D_U16x16x32_LD_N (plain 2D load, 16 keys x 32 d, 2 blocks) = 4 messages per 16 keys, one tile ahead; at
//      SIMD16 lane = d column and the 16 values per block = keys, i.e. directly the DPAS A layout (row = key);
//   Q^T: constant VNNI B tile per 16 d, lane = q head of the group (lanes >= G zero);
//   DPAS: XE_8x16x16_F32F16F16F32_TT (__spirv_SubgroupMatrixMultiplyAccumulateINTEL); result lane g = head g, 8 keys
//      per row block -> each active lane stores 16 contiguous halves.
// One sub-group = R consecutive keys of one (b, kv head); KO_WG sub-groups per work-group. seq (q_len) = 1 only.
// Build: icpx -fsycl -O3 -fsycl-targets=spir64_gen -Xs "-device cri -options \"-ze-exp-register-file-size 512\"" \
//          -I<sycl-tla>/include -DCUTLASS_ENABLE_SYCL -DSYCL_INTEL_TARGET -Xspirv-translator \
//          -spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate \
//          -DKO_R=128 -DKO_WG=8 qk_gqa_v3_tla_bench.cpp
#include "bench_common.hpp"
#include <cute/tensor.hpp>
#ifdef printf
#undef printf  // cute maps printf to the SYCL device printf
#endif

#ifndef KO_R
#define KO_R 128
#endif
#ifndef KO_WG
#define KO_WG 8
#endif

using bench::h2f;
using sycl::half;
static const char* SKILL = "intel-esimd-qk-gemm-gqa-v3-tla";
constexpr int HD = 128, NH = 32, NKV = 8, G = NH / NKV;

namespace ko_tla {
using F8 = float __attribute__((ext_vector_type(8)));
using S8 = short __attribute__((ext_vector_type(8)));
using I8 = int __attribute__((ext_vector_type(8)));
using U32 = unsigned short __attribute__((ext_vector_type(32)));   // one K message: 2 blocks x 16 keys
template <int O>  // 8 consecutive values of a K message = one A tile (keys O%16 .. +8 of block O/16)
inline S8 ext8(U32 m) {
  return sycl::bit_cast<S8>(__builtin_shufflevector(m, m, O, O + 1, O + 2, O + 3, O + 4, O + 5, O + 6, O + 7));
}
inline F8 dpas8(F8 acc, S8 a, I8 b) {
  using A = cute::XE_8x16x16_F32F16F16F32_TT;
  using D = std::remove_extent_t<typename A::DRegisters>;
  D d, c = sycl::bit_cast<D>(acc);
  A::fma(d, sycl::bit_cast<std::remove_extent_t<typename A::ARegisters>>(a),
         sycl::bit_cast<std::remove_extent_t<typename A::BRegisters>>(b), c);
  return sycl::bit_cast<F8>(d);
}
}  // namespace ko_tla

template <int HD_, int G_, int R>
sycl::event qk_gqa_v3(sycl::queue& q, const half* Q, const half* K, half* S, int bsz, int nkv, int seq, int nb,
                      float scale) {
  static_assert(HD_ == 128 && G_ <= 16 && R % 16 == 0, "HD 128, G <= 16, R multiple of 16");
  using namespace ko_tla;
  const int nchunk = (nb + R - 1) / R;
  const size_t total = (size_t)bsz * nkv * nchunk;
  const size_t glob = (total + KO_WG - 1) / KO_WG * KO_WG;
  return q.parallel_for(sycl::nd_range<1>(glob * 16, KO_WG * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int lane = (int)it.get_sub_group().get_local_linear_id();
    const size_t t = it.get_global_id(0) / 16;
    if (t >= total) return;
    const int c = (int)(t % nchunk);
    const size_t bk = t / nchunk;  // b*nkv + kvh
    const size_t hbase = bk * G_;
    // Q^T B tiles: qb[kk][j] (lane = head) = half2(Q[head][kk*16 + 2j], Q[head][kk*16 + 2j + 1]) * scale
    I8 qb[8];
#pragma unroll
    for (int kk = 0; kk < 8; kk++)
#pragma unroll
      for (int j = 0; j < 8; j++) {
        int v = 0;
        if (lane < G_) {
          const half* qp = Q + (hbase + lane) * HD_ + kk * 16 + 2 * j;
          const half lo = (half)((float)qp[0] * scale), hi = (half)((float)qp[1] * scale);
          v = (int)sycl::bit_cast<unsigned short>(lo) | ((int)sycl::bit_cast<unsigned short>(hi) << 16);
        }
        qb[kk][j] = v;
      }
    const half* kb0 = K + bk * (size_t)nb * HD_;
    const int n0 = c * R;
    U32 ka[4], kn[4];
    auto load = [&](U32 (&kb)[4], int tok) {
#pragma unroll
      for (int m2 = 0; m2 < 4; m2++)
        cute::XE_2D_U16x16x32_LD_N::copy(kb0, HD_ * 2, nb, HD_ * 2, cute::intel::coord_t{m2 * 32, tok},
                                         reinterpret_cast<uint16_t*>(&kb[m2]));
    };
    auto tile = [&](const U32 (&kb)[4], int t0) {
      F8 st[2];
#pragma unroll
      for (int rb = 0; rb < 2; rb++) {
        F8 acc = 0.f;
#pragma unroll
        for (int kk = 0; kk < 8; kk++) {
          const U32& m = kb[kk >> 1];   // A tile: block (kk & 1), keys rb*8 .. rb*8+7
          const S8 a = (kk & 1) ? (rb ? ext8<24>(m) : ext8<16>(m)) : (rb ? ext8<8>(m) : ext8<0>(m));
          acc = dpas8(acc, a, qb[kk]);
        }
        st[rb] = acc;
      }
      if (lane < G_) {
        half* sp = S + (hbase + lane) * nb + t0;
        if (t0 + 16 <= nb) {
          sycl::vec<half, 8> o0, o1;
#pragma unroll
          for (int r = 0; r < 8; r++) { o0[r] = (half)st[0][r]; o1[r] = (half)st[1][r]; }
          *reinterpret_cast<sycl::vec<half, 8>*>(sp) = o0;
          *reinterpret_cast<sycl::vec<half, 8>*>(sp + 8) = o1;
        } else {
#pragma unroll
          for (int r = 0; r < 16; r++)
            if (t0 + r < nb) sp[r] = (half)st[r >> 3][r & 7];
        }
      }
    };
    // ping-pong over statically named buffers; loads unconditional (2D loads are bounds-checked, rows >= nb read 0)
    load(ka, n0);
#pragma unroll
    for (int i = 0; i < R / 16; i += 2) {
      const int ta = n0 + i * 16, tb = ta + 16;
      if (i + 1 < R / 16) load(kn, tb);
      if (ta < nb) tile(ka, ta);
      if (i + 1 < R / 16) {
        if (i + 2 < R / 16) load(ka, tb + 16);
        if (tb < nb) tile(kn, tb);
      }
    }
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
  std::snprintf(what, sizeof what, "v3tla_R%d_WG%d_b%d_h%d_kvh%d_s%d_nb%d_d%d", KO_R, KO_WG, bsz, NH, NKV, seq, nb, HD);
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
  std::snprintf(shape, sizeof shape, "v3tla_R%d_WG%d_b%d_h%d_kvh%d_s%d_kv%d_d%d_copies%d", KO_R, KO_WG, bsz, NH, NKV, seq,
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
