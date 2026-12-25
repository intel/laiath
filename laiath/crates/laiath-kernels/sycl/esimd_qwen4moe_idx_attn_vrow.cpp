// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// laiath_qwen4moe_idx_attn_vrow (df2-idx-opt; new symbol, Qwen4Moe only, behind LAIATH_Q4M_VERIFY_IDXV): the m-row
// verify indexer group + sparse FA for m = 1..8 rows in ONE call, with a POSITIONAL sparse FA for short rows.
// L1 (projections + tails), L2 (scores) and L3 (selection) are the per-row code of laiath_qwen4moe_idx_attn_mrow2
// (copied below, rows up to 8): row t's indexer outputs, index-pool writes and selected set are the AR ones.
// (VROW_L1T=1: the L1 tails run as a separate launch k1tv, one work-group per (row, q head) and per row key, instead
// of serially in the last-arriving work-group of each class; same arithmetic per output, cold m5 46.15 -> 43.6 us;
// with it the projections run as k1v: same y bits, fma chains on exact products, cold m5 43.6 -> 42.15 us)
// The sparse FA of a row with pos_t < VPOS_MAX (short row) is restructured: work-group (kv head, 64-position
// chunk = one KV page) loads the chunk's K / V tiles ONCE for all m rows and runs QK and PV on XMX:
//   S = Q K^T: A = the row's 8 q heads (f32 q split into three bf16 parts hi + mid + lo, so the q.k products keep
//       ~24 bits; K exact bf16), B = K^T (transposed 32-bit 2D loads), f32 accumulate (VROW_SACC=1: the hi part in its
//       own accumulator, mid + lo in a second, added once at the end: real-weight worst error 4.4x -> 2.15x AR, free), * 1/16; positions not selected
//       for the row (group not in its top-k, or after pos_t) get -inf by select (never arithmetic);
//   P = exp(S - max) per (row, head, chunk) in f32; PV: A = P split into bf16 hi + lo + lo2 (the f32 P exactly;
//       VROW_PLO2=0 drops lo2: 16-bit P, ~7x the AR error vs the f64 oracle, 0.9 us faster at m = 5),
//       B = V (VNNI 2D loads, exact bf16), f32 accumulate;
//   partials (o[256], max, sum) per (row, head, chunk) combined in fixed chunk order by a separate launch.
// Every operation of row t uses only row t's q, its selection and the KV: the result of a row is bitwise independent
// of m and of the other rows' contents, and run-to-run deterministic (no float atomics, fixed orders). It is NOT
// bit-equal to the AR m=1 kernel (different summation order / XMX accumulation): tolerance contract.
// Rows with pos_t >= VPOS_MAX (long context: the selected 2048 cells are a small part of the visible positions)
// take the rank-chunk FA of mrow2 (same per-row code), chosen per row from pos_t only (m-invariant).
// -1/-2/-3 SYCL / std / foreign exception.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <exception>
#include <functional>
#include <limits>
#include <type_traits>
#include "ffi.h"

extern sycl::queue& get_queue();

namespace {
namespace q4iv {
using namespace sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;

// ---- model constants (checked by the entry) ---------------------------------
constexpr int PAGE = 64, NKV = 2, KVSTRIDE = 512, NROT = 64, NHEADS = 16, TOP_G_MAX = 512;
constexpr float FA_SCALE = 0.0625f, FREQ = 1e7f, EPS = 1e-6f;
constexpr int KDIM = 2048, IDX_D = 128, IDX_H = 4, ROW = 256, HD = 256;
constexpr int MAX_POS = 1 << 20;
constexpr int Q4I_GPW = 2;
constexpr int Q4I_WG2 = 8;
constexpr int MMAX = 8;               // rows per call
constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
constexpr auto UNC = sycl::ext::oneapi::experimental::properties{
    cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::write_back>};
constexpr auto UNCL = sycl::ext::oneapi::experimental::properties{
    cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>};

template <int N>
ESIMD_INLINE simd<float, N> bf2f(simd<uint16_t, N> raw) {
  simd<uint32_t, N> u = convert<uint32_t>(raw);
  u = u << 16;
  return simd<float, N>(u.template bit_cast_view<float>());
}
template <int N>
ESIMD_INLINE simd<float, N> bf_round(simd<float, N> v) {   // RNE f32 -> bf16 -> f32
  simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
  simd<uint32_t, N> lsb = (u >> 16) & 1;
  u = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
  return u.template bit_cast_view<float>();
}
template <int N>
ESIMD_INLINE simd<uint16_t, N> f2bf(simd<float, N> v) {    // RNE f32 -> bf16 bits
  simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
  u = u + 0x7FFFu + ((u >> 16) & 1u);
  return convert<uint16_t>(u >> 16);
}
ESIMD_INLINE simd<float, 128> ld128(const float* p) {
  simd<float, 128> r;
  r.template select<64, 1>(0) = block_load<float, 64>(p, UNCL);
  r.template select<64, 1>(64) = block_load<float, 64>(p + 64, UNCL);
  return r;
}
ESIMD_INLINE simd<float, 128> ld128n(const float* p) {
  simd<float, 128> r;
  r.template select<64, 1>(0) = block_load<float, 64>(p);
  r.template select<64, 1>(64) = block_load<float, 64>(p + 64);
  return r;
}
ESIMD_INLINE uint32_t row_of(const int32_t* bt, int fr, int nb, int pos) {
  return (uint32_t)((fr * nb + bt[pos >> 6]) * PAGE + (pos & (PAGE - 1)));
}

// ---- rope: theta_j = pos * inv_j (f32 product as the chain). INV[j] is bit-identical to the inv_j of the chain's
// q_prep / kwrite_pool (esimd_attention_qwen4exp_indexer.cpp q4x_rope_lane, sycl::pow(1e7f, -2.0f * j / 64.0f);
// these also rope the prefill pooled keys), read back on the B70 from laiath_qwen4exp_idx_q_prep_m at pos 2^k
// (theta exact), twice. 20 of 32 differ by 1-2 ulp from the correctly rounded value; any mismatch puts pos * d_inv
// into the q.k angle (4.7e-3 score error at pos 131072). The long-context score check of
// gpu_qwen4moe_idx_attn_decode_test catches a toolchain drift.
// cos/sin by an FMA Cody-Waite reduction (pi/2 = C1 + C2 + C3, three f32 parts, one
// rounding per step: |r error| <= 3.1e-8 for every theta = pos * INV[j] with pos < 2^20; the former 8-bit split
// was exact only while k < 2^16, i.e. theta < ~1.03e5, and erred by up to 3e-2 rad above) + cephes sinf/cosf
// polynomials. Thread t handles dims {2t,2t+1} and {32+2t,33+2t} (rotated) and 64+4t..+3 (copied).
// The normed row and the INV table go to a per-thread SLM region and each thread gathers only its own elements.
constexpr float INV[32] = {1.0f, 0.604296386f, 0.365174174f, 0.220673397f, 0.133352146f, 0.080584228f, 0.0486967564f, 0.0294272713f, 0.0177827924f, 0.0107460795f, 0.00649381615f, 0.0039241896f, 0.00237137382f, 0.00143301277f, 0.000865964277f, 0.000523299095f, 0.000316227786f, 0.000191095314f, 0.000115478193f, 6.97830546e-05f, 4.21696532e-05f, 2.54829665e-05f, 1.5399266e-05f, 9.3057206e-06f, 5.62341393e-06f, 3.39820804e-06f, 2.0535249e-06f, 1.24093788e-06f, 7.49894241e-07f, 4.5315835e-07f, 2.73841948e-07f, 1.65481708e-07f};
constexpr uint32_t S1_Y = 5120;   // + t * 768 : yv (512 B) | INV (128 B)
ESIMD_INLINE void sincos2(simd<float, 2> th, simd<float, 2>& cs, simd<float, 2>& sn) {
  const simd<float, 2> kf = esx::rndd<float, 2>(th * 0.63661977236758134f + 0.5f);
  const simd<float, 2> nk = -kf;
  simd<float, 2> r = xesimd::fma(nk, simd<float, 2>(1.57079637e+00f), th);    // C1 = f32(pi/2) 0x3fc90fdb
  r = xesimd::fma(nk, simd<float, 2>(-4.37113883e-08f), r);                    // C2 0xb33bbd2e
  r = xesimd::fma(nk, simd<float, 2>(-1.71512451e-15f), r);                    // C3 0xa6f72ced
  const simd<float, 2> z = r * r;
  simd<float, 2> sp = r + r * z * (-1.6666654611e-1f + z * (8.3321608736e-3f + z * -1.9515295891e-4f));
  simd<float, 2> cp = 1.0f - 0.5f * z + z * z * (4.166664568298827e-2f + z * (-1.388731625493765e-3f + z * 2.443315711809948e-5f));
  const simd<int32_t, 2> q = convert<int32_t>(kf) & 3;
  const simd_mask<2> q1 = q == 1, q2 = q == 2, q3 = q == 3;
  // sin(th): q0 sp, q1 cp, q2 -sp, q3 -cp ; cos(th): q0 cp, q1 -sp, q2 -cp, q3 sp
  simd<float, 2> sv = sp, cv = cp;
  sv = merge(cp, sv, q1); sv = merge(-sp, sv, q2); sv = merge(-cp, sv, q3);
  cv = merge(-sp, cv, q1); cv = merge(-cp, cv, q2); cv = merge(sp, cv, q3);
  cs = cv; sn = sv;
}
ESIMD_INLINE void rope8(simd<float, 128> yv, float posf, int t, simd<float, 8>& vals,
                        simd<uint32_t, 8>& offs) {
  const uint32_t base = S1_Y + (uint32_t)t * 768u;
  slm_block_store<float, 64>(base, yv.template select<64, 1>(0));
  slm_block_store<float, 64>(base + 256, yv.template select<64, 1>(64));
  simd<float, 32> invv;
#pragma unroll
  for (int i = 0; i < 32; ++i) invv[i] = INV[i];
  slm_block_store<float, 32>(base + 512, invv);
  barrier();   // WG-uniform call sites; orders the SLM stores before the gathers
  const uint32_t t2 = (uint32_t)(2 * t);
  simd<uint32_t, 8> ie;      // element indices of yv
  ie[0] = t2; ie[1] = t2 + 1; ie[2] = t2 + 32; ie[3] = t2 + 33;
  ie[4] = 64u + 4u * (uint32_t)t; ie[5] = ie[4] + 1; ie[6] = ie[4] + 2; ie[7] = ie[4] + 3;
  simd<float, 8> ys = slm_gather<float, 8>(ie * 4u + base);
  simd<uint32_t, 2> ii;
  ii[0] = t2; ii[1] = t2 + 1;
  simd<float, 2> iv = slm_gather<float, 2>(ii * 4u + (base + 512));
  simd<float, 2> cc, ss2;
  sincos2(iv * posf, cc, ss2);
  const float a0 = ys[0], a1 = ys[1], b0 = ys[2], b1 = ys[3];
  const float c0 = cc[0], c1 = cc[1], s0 = ss2[0], s1 = ss2[1];
  vals[0] = a0 * c0 - b0 * s0; vals[1] = a0 * s0 + b0 * c0;
  vals[2] = a1 * c1 - b1 * s1; vals[3] = a1 * s1 + b1 * c1;
  offs[0] = ie[0] * 4u; offs[1] = ie[2] * 4u; offs[2] = ie[1] * 4u; offs[3] = ie[3] * 4u;
  vals[4] = ys[4]; vals[5] = ys[5]; vals[6] = ys[6]; vals[7] = ys[7];
  offs[4] = ie[4] * 4u; offs[5] = ie[5] * 4u; offs[6] = ie[6] * 4u; offs[7] = ie[7] * 4u;
}
ESIMD_INLINE float rsqrt_norm(float ss) {
  simd<float, 1> v(ss / (float)IDX_D + EPS);
  return 1.0f / esx::sqrt_ieee(v)[0];
}


// ============================ L1: projections + tails ==========================
struct A1 {
  const float* x; const uint16_t* wq; const uint16_t* wk; const float* qn; const float* kn;
  uint16_t* pool; const int32_t* bt; float* y; float* qp; uint32_t* tk; int pos, m, fr, nb;
};
constexpr int SL = 1;                 // split-K slices (of 8, 256 elements each) handled per thread
constexpr int TPR = 8 / SL;           // threads per row
constexpr int YROW = 640, QROW = 512; // per-row floats of y / qp
// mrow2: RPT (rows per thread sharing one register-resident x slice) is a template parameter (the mrow / AR
// kernels use 8). Per output row the arithmetic does not depend on RPT: the same TPR threads own the same split-K
// slices with the same per-thread code, and lane 0 sums the TPR partials of the row in the same p order. RPT only
// sets how many rows one thread / work-group serves (more work-groups at a smaller RPT; RPT 2 -> 160 work-groups).
// The per-thread partial vector is padded to PWP >= 4 floats (16 B SLM block access); only the first PW are used.
template <int RPT>
struct L1C {
  static constexpr int RPW = RPT * 16 / TPR;   // rows per work-group of 16 threads
  static constexpr int PW = RPT * SL;          // partial floats per thread
  static constexpr int PWP = PW < 4 ? 4 : PW;  // padded partial floats per thread
  static constexpr int L1_WG = 640 / RPW;
  static constexpr int WGC = 128 / RPW;        // work-groups per 128-row class (4 q heads + k)
  static_assert(PW <= 16 && (PW & (PW - 1)) == 0, "PW");
  static_assert((RPW == 4 || RPW == 8 || RPW == 16) && 128 % RPW == 0 && 640 % RPW == 0, "RPW");
};
// SLM: partials of m rows [MMAX][16 threads][PWP] | ticket | pooled-key staging | per-thread rope regions
constexpr uint32_t S1_P = 0, S1_T = 4096, S1_R = 4608, S1_TOTAL = 5120 + 16 * 768;   // vrow: 8-row partials
static_assert(MMAX * 16 * 8 * 4 <= (int)S1_T && S1_T + 16 <= S1_R && S1_R + 512 <= S1_Y, "S1 layout");

// L1 tails, shared by k1 (last-arriving work-group of a class) and the _sess tail launch k1t (one work-group per
// (row, q head) and per session). WG-uniform call sites (rope8 has a barrier); SLM S1_R / S1_Y as laid out above.
// q_prep of one indexer head of one row: yq = the row's y + head * 128, at position posf, into qd (qp row + head*128).
ESIMD_INLINE void tail_q(const float* yq, const float* qn, float posf, int lid, float* qd) {
  simd<float, 128> x = ld128(yq);
  const float ss = reduce<float>(x * x, std::plus<>());
  const float rinv = rsqrt_norm(ss);
  simd<float, 128> yv = x * rinv * ld128n(qn);
  simd<float, 8> vals; simd<uint32_t, 8> offs;
  rope8(yv, posf, lid, vals, offs);
  scatter<float, 8>(qd, offs, vals);
}
// Raw key of every row t < m (y rows y0 + t * YROW, positions pos + t) in row order (+ pooled key when (pos + t) % 4
// == 3), written through block table bt; m <= MMAX consecutive positions of ONE pool / block table.
ESIMD_INLINE void tail_k(const float* y0, int m, int pos, uint16_t* pool, const int32_t* bt, int fr, int nb,
                         const float* kn, int lid) {
  simd<uint16_t, 128> bh[MMAX];   // bf16 raw keys of rows 0..t (the bits stored to the pool)
#pragma unroll
  for (int t = 0; t < MMAX; ++t) {
    if (t < m) {                              // WG-uniform
      const int p = pos + t;
      simd<float, 128> kr = ld128(y0 + (size_t)t * YROW + 512);
      bh[t] = f2bf<128>(kr);
      const uint32_t r3 = row_of(bt, fr, nb, p);
      if (lid == 0) block_store<uint16_t, 128>(pool + (size_t)r3 * ROW, bh[t]);
      if ((p & 3) == 3) {
        // group cells p-3 .. p: rows 4g..4g+3 are consecutive physical rows of one page. Cell p-3+d with
        // t-3+d >= 0 was written by this launch (row t-3+d): take its register bits; older cells: the pool.
        simd<float, 64> xl, xh;
#pragma unroll
        for (int d = 0; d < 3; ++d) {
          const int j = t - 3 + d;              // compile-time after unrolling
          simd<uint16_t, 64> lo, hi;
          if (j >= 0) {
            lo = bh[j >= 0 ? j : 0].template select<64, 1>(0);
            hi = bh[j >= 0 ? j : 0].template select<64, 1>(64);
          } else {
            const uint16_t* pr = pool + (size_t)(r3 - 3 + d) * ROW;
            lo = block_load<uint16_t, 64>(pr);
            hi = block_load<uint16_t, 64>(pr + 64);
          }
          if (d == 0) { xl = bf2f<64>(lo); xh = bf2f<64>(hi); }
          else { xl += bf2f<64>(lo); xh += bf2f<64>(hi); }
        }
        xl += bf2f<64>(bh[t].template select<64, 1>(0));
        xh += bf2f<64>(bh[t].template select<64, 1>(64));
        xl *= 0.25f; xh *= 0.25f;
        const float ss = reduce<float>(xl * xl, std::plus<>()) + reduce<float>(xh * xh, std::plus<>());
        const float rinv = rsqrt_norm(ss);
        simd<float, 128> yv;
        yv.template select<64, 1>(0) = xl * rinv * block_load<float, 64>(kn);
        yv.template select<64, 1>(64) = xh * rinv * block_load<float, 64>(kn + 64);
        simd<float, 8> vals; simd<uint32_t, 8> offs;
        rope8(yv, (float)(p - 3), lid, vals, offs);
        slm_scatter<float, 8>(offs + S1_R, vals);
        barrier();                              // WG-uniform branch
        if (lid == 0) {
          simd<float, 64> o0 = slm_block_load<float, 64>(S1_R);
          simd<float, 64> o1 = slm_block_load<float, 64>(S1_R + 256);
          block_store<uint16_t, 64>(pool + (size_t)r3 * ROW + 128, f2bf<64>(o0));
          block_store<uint16_t, 64>(pool + (size_t)r3 * ROW + 192, f2bf<64>(o1));
        }
        barrier();                              // S1_R is reused by the next pooled row
      }
    }
  }
}

#ifndef VROW_L1T
#define VROW_L1T 1
#endif
template <int RPT, bool TAILS = true>
ESIMD_INLINE void k1(const A1& a, sycl::nd_item<1> it) {
  using C = L1C<RPT>;
  constexpr int RPW = C::RPW, PW = C::PW, PWP = C::PWP, WGC = C::WGC;
  static_assert(MMAX * 16 * PWP * 4 <= (int)S1_T, "S1 partials");
  slm_init<S1_TOTAL>();
  const int wg = (int)it.get_group(0);
  const int lid = (int)it.get_local_id(0);
  const int pq = lid & (TPR - 1), rg = lid / TPR;
  const int row0 = wg * RPW + rg * RPT;
  simd<uint16_t, 64> wr[RPT * SL * 4];
#pragma unroll
  for (int r = 0; r < RPT; ++r) {
    const int row = row0 + r;
    const uint16_t* wp = (row < 512 ? a.wq + (size_t)row * KDIM : a.wk + (size_t)(row - 512) * KDIM) + pq * (SL * 256);
#pragma unroll
    for (int c = 0; c < SL * 4; ++c) wr[r * SL * 4 + c] = block_load<uint16_t, 64>(wp + c * 64);
  }
#pragma unroll 1
  for (int t = 0; t < a.m; ++t) {             // the weight slice stays in registers across the rows
    const float* xp = a.x + (size_t)t * KDIM + pq * (SL * 256);
    simd<float, 64> xv[SL * 4];
#pragma unroll
    for (int c = 0; c < SL * 4; ++c) xv[c] = block_load<float, 64>(xp + c * 64);
#pragma unroll
    for (int c = 0; c < SL * 4; ++c) xv[c] = bf_round<64>(xv[c]);
    simd<float, PWP> pv = 0.f;
#pragma unroll
    for (int r = 0; r < RPT; ++r) {
#pragma unroll
      for (int kk = 0; kk < SL; ++kk) {        // split-K slice g = SL*pq + kk
        simd<float, 16> acc = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          simd<float, 64> p = bf2f<64>(wr[r * SL * 4 + kk * 4 + c]) * xv[kk * 4 + c];
          acc += p.template select<16, 1>(0) + p.template select<16, 1>(16) + p.template select<16, 1>(32) +
                 p.template select<16, 1>(48);
        }
        pv[r * SL + kk] = reduce<float>(acc, std::plus<>());
      }
    }
    slm_block_store<float, PWP>(S1_P + (uint32_t)(t * 16 + lid) * (PWP * 4), pv);
  }
  barrier();
  if (lid == 0) {
#pragma unroll 1
    for (int t = 0; t < a.m; ++t) {
      const uint32_t pb = S1_P + (uint32_t)(t * 16) * (PWP * 4);
      simd<float, RPW> o;
#pragma unroll
      for (int r = 0; r < RPW; ++r) {
        float s = 0.f;
#pragma unroll
        for (int p = 0; p < TPR; ++p) {
          simd<float, PWP> v = slm_block_load<float, PWP>(pb + ((r / RPT) * TPR + p) * (PWP * 4));
#pragma unroll
          for (int kk = 0; kk < SL; ++kk) { if (p == 0 && kk == 0) s = v[(r % RPT) * SL]; else s += v[(r % RPT) * SL + kk]; }
        }
        o[r] = s;
      }
      scatter<float, RPW>(a.y + (size_t)t * YROW, simd<uint32_t, RPW>((uint32_t)(wg * RPW * 4), 4), o, UNC);
    }
  }
  if constexpr (!TAILS) return;                               // tails in the separate launch k1tv
  fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
  barrier();
  const int cls = wg < 4 * WGC ? (wg / WGC) : 4;
  if (lid == 0) {
    simd<uint32_t, 1> off((uint32_t)(cls * 16));
    simd<uint32_t, 1> old = atomic_update<atomic_op::inc, uint32_t, 1>(a.tk, off, simd_mask<1>(1));
    slm_block_store<uint32_t, 4>(S1_T, simd<uint32_t, 4>(old[0]));
  }
  barrier();
  const uint32_t old = slm_block_load<uint32_t, 4>(S1_T)[0];
  if (old != (uint32_t)(WGC - 1)) return;                      // WG-uniform
  if (lid == 0) {
    simd<uint32_t, 1> off((uint32_t)(cls * 16));
    atomic_update<atomic_op::store, uint32_t, 1>(a.tk, off, simd<uint32_t, 1>(0u), simd_mask<1>(1));
  }
  if (cls < 4) {
    // ---- q_prep of indexer head cls, row by row (rope8's SLM region is per thread: no cross-row hazard)
#pragma unroll 1
    for (int t = 0; t < a.m; ++t)
      tail_q(a.y + (size_t)t * YROW + cls * 128, a.qn, (float)(a.pos + t), lid, a.qp + (size_t)t * QROW + cls * 128);
  } else {
    tail_k(a.y, a.m, a.pos, a.pool, a.bt, a.fr, a.nb, a.kn, lid);
  }
}

// k1v (VROW_K1V=1, default; used with the k1tv tails launch): k1<4>'s L1 projections with the same per-(output row,
// split-K slice) arithmetic, cheaper per row (cold bench m5 -1.45, m8 -2.4, m3 -0.6, m1 0 us; y bitwise k1's):
//  - bf16 x bf16 products are exact in f32, so fma(w, x, s) = RN(w * x + s) = RN(p + s): the chain
//    ((p0 + p1) + p2) + p3 is one mul + three fma (k1: four mul + three add), then acc += it as in k1;
//  - x rounded to bf16 by the hardware RNE conversion and the next row's x slice is in flight while the current
//    row computes. Exhaustive check over all 2^32 f32 inputs (tests/idx_vrow_bench/bfconv_check.cpp, B70, same fp
//    flags): bits == bf_round for every zero / denormal (no flush) / normal / Inf input; they differ ONLY for NaN x
//    (12.6 M of 16.8 M NaN patterns): hardware gives a NaN, bf_round gives a NaN with another payload, +-Inf
//    (0x7f800001..0x7f807fff) or -0 / +0 (0x7fff8000.., 0xffff8000..). The conversion is elementwise and
//    deterministic, so R2R and row m-invariance hold for any x; only AR-equality on NaN x is not bitwise.
//  - the four 16-lane reduce<float> trees of a row's outputs run as one 4-row tree (same pairs: a[i] + a[i+8],
//    then +4, +2, +1), and the TPR partials of an output are summed in p order by one thread per output.
#ifndef VROW_K1V
#define VROW_K1V 1
#endif
template <int RPT>
ESIMD_INLINE void k1v(const A1& a, sycl::nd_item<1> it) {
  constexpr int WGS = 16, RPW = RPT * WGS / TPR, PWP = RPT < 4 ? 4 : RPT;
  static_assert(SL == 1 && 640 % RPW == 0 && MMAX * WGS * PWP * 4 <= (int)S1_T, "k1v");
  slm_init<MMAX * WGS * PWP * 4>();
  const int wg = (int)it.get_group(0);
  const int lid = (int)it.get_local_id(0);
  const int pq = lid & (TPR - 1), rg = lid / TPR;
  const int row0 = wg * RPW + rg * RPT;
  const int m = a.m;
  simd<uint16_t, 64> wr[RPT * 4];
#pragma unroll
  for (int r = 0; r < RPT; ++r) {
    const int row = row0 + r;
    const uint16_t* wp = (row < 512 ? a.wq + (size_t)row * KDIM : a.wk + (size_t)(row - 512) * KDIM) + pq * 256;
#pragma unroll
    for (int c = 0; c < 4; ++c) wr[r * 4 + c] = block_load<uint16_t, 64>(wp + c * 64);
  }
  const float* xb = a.x + pq * 256;
  simd<float, 64> xn[4];                      // x slice of the next row (in flight during the current row)
#pragma unroll
  for (int c = 0; c < 4; ++c) xn[c] = block_load<float, 64>(xb + c * 64);
#pragma unroll 1
  for (int t = 0; t < m; ++t) {               // the weight slice stays in registers across the rows
    simd<float, 64> xv[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) xv[c] = xn[c];
    if (t + 1 < m) {
#pragma unroll
      for (int c = 0; c < 4; ++c) xn[c] = block_load<float, 64>(xb + (size_t)(t + 1) * KDIM + c * 64);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) xv[c] = simd<float, 64>(simd<sycl::ext::oneapi::bfloat16, 64>(xv[c]));
    simd<float, 16 * RPT> accs;
#pragma unroll
    for (int r = 0; r < RPT; ++r) {
      simd<float, 16> acc = 0.f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        simd<float, 64> wf = bf2f<64>(wr[r * 4 + c]);
        simd<float, 16> q = wf.template select<16, 1>(16) * xv[c].template select<16, 1>(16);
        q = xesimd::fma(simd<float, 16>(wf.template select<16, 1>(0)), simd<float, 16>(xv[c].template select<16, 1>(0)), q);
        q = xesimd::fma(simd<float, 16>(wf.template select<16, 1>(32)), simd<float, 16>(xv[c].template select<16, 1>(32)), q);
        q = xesimd::fma(simd<float, 16>(wf.template select<16, 1>(48)), simd<float, 16>(xv[c].template select<16, 1>(48)), q);
        acc += q;
      }
      accs.template select<16, 1>(16 * r) = acc;
    }
    simd<float, PWP> pv = 0.f;
    {   // reduce<float, 16> of the RPT rows at once (the same tree: h8 = a[i] + a[i + 8], h4, h2, h1)
      auto a2 = accs.template bit_cast_view<float, RPT, 16>();
      simd<float, 8 * RPT> h8 = a2.template select<RPT, 1, 8, 1>(0, 0) + a2.template select<RPT, 1, 8, 1>(0, 8);
      auto b2 = h8.template bit_cast_view<float, RPT, 8>();
      simd<float, 4 * RPT> h4 = b2.template select<RPT, 1, 4, 1>(0, 0) + b2.template select<RPT, 1, 4, 1>(0, 4);
      auto c2 = h4.template bit_cast_view<float, RPT, 4>();
      simd<float, 2 * RPT> h2 = c2.template select<RPT, 1, 2, 1>(0, 0) + c2.template select<RPT, 1, 2, 1>(0, 2);
      auto d2 = h2.template bit_cast_view<float, RPT, 2>();
      pv.template select<RPT, 1>(0) = d2.template select<RPT, 1, 1, 1>(0, 0) + d2.template select<RPT, 1, 1, 1>(0, 1);
    }
    slm_block_store<float, PWP>(S1_P + (uint32_t)(t * WGS + lid) * (PWP * 4), pv);
  }
  barrier();
  if (lid < RPW) {                            // output row lid of the work-group: TPR partials in p order
    simd<uint32_t, TPR> off;
#pragma unroll
    for (int p = 0; p < TPR; ++p) off[p] = (uint32_t)((((lid / RPT) * TPR + p) * PWP + lid % RPT) * 4);
#pragma unroll 1
    for (int t = 0; t < m; ++t) {
      simd<float, TPR> v = slm_gather<float, TPR>(off + (uint32_t)(S1_P + t * WGS * PWP * 4));
      float s = v[0];
#pragma unroll
      for (int p = 1; p < TPR; ++p) s += v[p];
      scatter<float, 1>(a.y + (size_t)t * YROW + wg * RPW + lid, simd<uint32_t, 1>(0u), simd<float, 1>(s), UNC);
    }
  }
}

// VROW_L1T: tails as a separate launch, one work-group per (row, q head) and per row for the key: the arithmetic
// of every output is tail_q / tail_k's (bitwise). tail_k1 = tail_k's work for row t alone: the raw-key bits of the
// rows of this launch that its pooled key needs are recomputed from y (f2bf of the same y = the same bits as the
// registers bh[] of tail_k), never read back from the pool (written by other work-groups of this launch).
ESIMD_INLINE void tail_k1(const float* y0, int t, int pos, uint16_t* pool, const int32_t* bt, int fr, int nb,
                          const float* kn, int lid) {
  const int p = pos + t;
  simd<uint16_t, 128> bt0 = f2bf<128>(ld128(y0 + (size_t)t * YROW + 512));
  const uint32_t r3 = row_of(bt, fr, nb, p);
  if (lid == 0) block_store<uint16_t, 128>(pool + (size_t)r3 * ROW, bt0);
  if ((p & 3) != 3) return;                                   // WG-uniform
  simd<float, 64> xl, xh;
#pragma unroll
  for (int d = 0; d < 3; ++d) {
    const int j = t - 3 + d;
    simd<uint16_t, 64> lo, hi;
    if (j >= 0) {
      simd<uint16_t, 128> bj = f2bf<128>(ld128(y0 + (size_t)j * YROW + 512));
      lo = bj.template select<64, 1>(0);
      hi = bj.template select<64, 1>(64);
    } else {
      const uint16_t* pr = pool + (size_t)(r3 - 3 + d) * ROW;
      lo = block_load<uint16_t, 64>(pr);
      hi = block_load<uint16_t, 64>(pr + 64);
    }
    if (d == 0) { xl = bf2f<64>(lo); xh = bf2f<64>(hi); }
    else { xl += bf2f<64>(lo); xh += bf2f<64>(hi); }
  }
  xl += bf2f<64>(bt0.template select<64, 1>(0));
  xh += bf2f<64>(bt0.template select<64, 1>(64));
  xl *= 0.25f; xh *= 0.25f;
  const float ss = reduce<float>(xl * xl, std::plus<>()) + reduce<float>(xh * xh, std::plus<>());
  const float rinv = rsqrt_norm(ss);
  simd<float, 128> yv;
  yv.template select<64, 1>(0) = xl * rinv * block_load<float, 64>(kn);
  yv.template select<64, 1>(64) = xh * rinv * block_load<float, 64>(kn + 64);
  simd<float, 8> vals; simd<uint32_t, 8> offs;
  rope8(yv, (float)(p - 3), lid, vals, offs);
  slm_scatter<float, 8>(offs + S1_R, vals);
  barrier();
  if (lid == 0) {
    simd<float, 64> o0 = slm_block_load<float, 64>(S1_R);
    simd<float, 64> o1 = slm_block_load<float, 64>(S1_R + 256);
    block_store<uint16_t, 64>(pool + (size_t)r3 * ROW + 128, f2bf<64>(o0));
    block_store<uint16_t, 64>(pool + (size_t)r3 * ROW + 192, f2bf<64>(o1));
  }
}
ESIMD_INLINE void k1tv(const A1& a, sycl::nd_item<1> it) {
  slm_init<S1_TOTAL>();
  const int w = (int)it.get_group(0);
  const int lid = (int)it.get_local_id(0);
  if (w < 4 * a.m) {
    const int t = w >> 2, cls = w & 3;
    tail_q(a.y + (size_t)t * YROW + cls * 128, a.qn, (float)(a.pos + t), lid, a.qp + (size_t)t * QROW + cls * 128);
  } else {
    tail_k1(a.y, w - 4 * a.m, a.pos, a.pool, a.bt, a.fr, a.nb, a.kn, lid);
  }
}

// ================================ L2: scores ====================================
// scores of row t at scores + t * ld_s (the AR expression per score).
struct A2 { const float* qp; const uint16_t* pool; const int32_t* bt; float* scores; int ld_s, pos, m, fr, nb; float sc; };
ESIMD_INLINE void k2(const A2& a, sycl::nd_item<1> it) {
  const int idx = (int)it.get_global_id(0);
  const int g0 = idx * Q4I_GPW;
  const int nv_last = (a.pos + a.m) >> 2;
  if (g0 >= nv_last) return;
  simd<uint16_t, 128> kr[Q4I_GPW];
#pragma unroll
  for (int i = 0; i < Q4I_GPW; ++i) {
    const int g = (g0 + i) < nv_last ? g0 + i : g0;
    kr[i] = block_load<uint16_t, 128>(a.pool + (size_t)row_of(a.bt, a.fr, a.nb, g * 4 + 3) * ROW + 128);
  }
#pragma unroll 1
  for (int t = 0; t < a.m; ++t) {
    const int n_vis = (a.pos + t + 1) >> 2;
    if (g0 >= n_vis) continue;
    simd<float, 512> Q;
#pragma unroll
    for (int i = 0; i < 8; ++i) Q.template select<64, 1>(64 * i) = block_load<float, 64>(a.qp + (size_t)t * QROW + 64 * i);
#pragma unroll
    for (int i = 0; i < Q4I_GPW; ++i) {
      if (g0 + i < n_vis) {
        simd<float, 128> k = bf2f<128>(kr[i]);
        float s = 0.f;
#pragma unroll
        for (int h = 0; h < IDX_H; ++h) {
          simd<float, 128> pr = Q.template select<128, 1>(h * 128) * k;
          const float d = reduce<float>(pr, std::plus<>());
          s += d > 0.0f ? d : 0.0f;
        }
        a.scores[(size_t)t * a.ld_s + g0 + i] = s * a.sc;
      }
    }
  }
}

// ============================ L3: exact rank + list ============================
// Work-group (t, wg) = AR k3 work-group wg of row t (sel of row t at sel + t * SELS).
constexpr int SELS = 4096;            // i32 per row of the sel region (>= 4 * TOP_G_MAX + 3)
constexpr int LONG_NV = 4096;         // as the AR entry
struct A3 { const float* sc; int32_t* sel; const int32_t* bt; int ld_s, pos, m, fr, nb, top_g, n_wg_row; uint8_t* fl; };
constexpr int FLROW = 2048;          // vrow: selection flag bytes per row (groups < VPOS_MAX / 4)
constexpr uint32_t S3_C = 0, S3_TOTAL = 1024;
constexpr int TB = 16;   // target groups per work-group
ESIMD_INLINE bool long_row(int n_vis, int top_g) { return n_vis > top_g && n_vis > LONG_NV; }

// One row of L3 (shared by k3 / k3l and the _sess launches): its scores row, sel row, block table, n_vis, position.
struct K3R { const float* sc; int32_t* sel; const int32_t* bt; int n_vis, pos, fr, nb, top_g; uint8_t* fl; };
ESIMD_INLINE void k3_body(const K3R& a, int wg, int t);
ESIMD_INLINE void k3l_body(const K3R& a, int t);

ESIMD_INLINE void k3(const A3& a0, sycl::nd_item<1> it) {
  slm_init<S3_TOTAL>();
  const int gid = (int)it.get_group(0);
  const int row = gid / a0.n_wg_row, wg = gid % a0.n_wg_row;
  const int pos = a0.pos + row;
  const int n_vis_r = (pos + 1) >> 2;
  const K3R a{a0.sc + (size_t)row * a0.ld_s, a0.sel + (size_t)row * SELS, a0.bt, n_vis_r, pos, a0.fr, a0.nb,
              a0.top_g, n_vis_r <= FLROW ? a0.fl + (size_t)row * FLROW : nullptr};
  k3_body(a, wg, (int)it.get_local_id(0));
}

ESIMD_INLINE void k3_body(const K3R& a, int wg, int t) {
  if (long_row(a.n_vis, a.top_g)) return;     // WG-uniform: the radix launch serves this row
  const int n_wg3 = a.n_vis > 0 ? (a.n_vis + TB - 1) / TB : 1;
  if (wg >= n_wg3) return;                     // WG-uniform
  const int g0 = wg * TB;
  simd<uint32_t, TB> gv = simd<uint32_t, TB>(0, 1) + (uint32_t)g0;
  simd_mask<TB> valid = gv < (uint32_t)a.n_vis;
  simd<int32_t, TB> pgv = gather<int32_t, TB>(a.bt, ((gv * 4u) >> 6) << 2, valid, simd<int32_t, TB>(0));
  simd<int32_t, TB> rowg = (pgv + a.fr * a.nb) * PAGE + simd<int32_t, TB>((gv * 4u) & (PAGE - 1));
  const int ntail = (a.pos + 1) & 3;
  if (wg == 0 && t == 0 && ntail > 0) {        // tail cells 4*n_vis + i at sel[4*ng + i] (physical rows)
    const int ng = a.n_vis < a.top_g ? a.n_vis : a.top_g;
    simd<uint32_t, 4> io = simd<uint32_t, 4>(0, 1);
    const uint32_t trow = row_of(a.bt, a.fr, a.nb, 4 * a.n_vis);
    simd<int32_t, 4> v = simd<int32_t, 4>((int32_t)trow) + simd<int32_t, 4>(0, 1);
    scatter<int32_t, 4>(a.sel, (io + (uint32_t)(4 * ng)) * 4u, v, io < (uint32_t)ntail);
  }
  if (a.n_vis <= a.top_g) {                    // WG-uniform: identity list
    if (t == 0 && a.fl) block_store<uint8_t, TB>(a.fl + g0, merge(simd<uint8_t, TB>(1), simd<uint8_t, TB>(0), valid));
    if (t == 0) {
      simd<uint32_t, TB> pos16 = gv;           // rank == g
#pragma unroll
      for (int i = 0; i < 4; ++i)
        scatter<int32_t, TB>(a.sel, pos16 * 16u + (uint32_t)(i * 4), rowg + i, valid);
    }
    return;
  }
  simd<float, TB> st = block_load<float, TB>(a.sc + g0);
  simd<uint32_t, TB> cnt0 = 0, cnt1 = 0;
#pragma unroll 1
  for (int c = t; c * TB < a.n_vis; c += 16) {
    simd<float, TB> v = block_load<float, TB>(a.sc + c * TB);
    simd<uint32_t, TB> jv = simd<uint32_t, TB>(0, 1) + (uint32_t)(c * TB);
    v = merge(simd<float, TB>(NEG_INF), v, jv >= (uint32_t)a.n_vis);
#pragma unroll
    for (int k = 0; k < TB; k += 2) {
      const float x0 = v[k], x1 = v[k + 1];
      simd_mask<TB> m0 = (st < x0) | ((st == x0) & (gv > (uint32_t)(c * TB + k)));
      simd_mask<TB> m1 = (st < x1) | ((st == x1) & (gv > (uint32_t)(c * TB + k + 1)));
      cnt0 = merge(cnt0 + 1u, cnt0, m0);
      cnt1 = merge(cnt1 + 1u, cnt1, m1);
    }
  }
  slm_block_store<uint32_t, TB>(S3_C + t * 64, cnt0 + cnt1);
  barrier();
  if (t == 0) {
    simd<uint32_t, TB> rk = slm_block_load<uint32_t, TB>(S3_C);
#pragma unroll
    for (int i = 1; i < 16; ++i) rk += slm_block_load<uint32_t, TB>(S3_C + i * 64);
    simd_mask<TB> f = (rk < (uint32_t)a.top_g) & valid;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      scatter<int32_t, TB>(a.sel, rk * 16u + (uint32_t)(i * 4), rowg + i, f);
    if (a.fl) block_store<uint8_t, TB>(a.fl + g0, merge(simd<uint8_t, TB>(1), simd<uint8_t, TB>(0), f));
  }
}

// ---- L3 long path: work-group t = AR k3l of row t (rows with n_vis_t <= LONG_NV or <= top_g return at once).
constexpr int LT = 32;
constexpr uint32_t S3L_H = 0, S3L_HS = LT * 1024, S3L_ST = S3L_HS + 1024, S3L_C = S3L_ST + 64,
                   S3L_TOTAL = S3L_C + LT * 16;
static_assert(S3L_TOTAL <= 65536, "S3L SLM");
ESIMD_INLINE simd<uint32_t, 32> okey(simd<float, 32> v) {
  simd<uint32_t, 32> u = v.template bit_cast_view<uint32_t>();
  u = merge(simd<uint32_t, 32>(0u), u, u == 0x80000000u);
  return merge(~u, u | 0x80000000u, (u & 0x80000000u) != 0u);
}
ESIMD_INLINE simd<uint32_t, 32> scan32(simd<uint32_t, 32> v) {   // inclusive prefix sum over the 32 lanes
  simd<uint32_t, 32> s = v;
  s.template select<31, 1>(1) = v.template select<31, 1>(1) + v.template select<31, 1>(0); v = s;
  s.template select<30, 1>(2) = v.template select<30, 1>(2) + v.template select<30, 1>(0); v = s;
  s.template select<28, 1>(4) = v.template select<28, 1>(4) + v.template select<28, 1>(0); v = s;
  s.template select<24, 1>(8) = v.template select<24, 1>(8) + v.template select<24, 1>(0); v = s;
  s.template select<16, 1>(16) = v.template select<16, 1>(16) + v.template select<16, 1>(0);
  return s;
}

ESIMD_INLINE void k3l(const A3& a0, sycl::nd_item<1> it) {
  slm_init<S3L_TOTAL>();
  const int row = (int)it.get_group(0);
  const int pos = a0.pos + row;
  const int nv_r = (pos + 1) >> 2;
  const K3R a{a0.sc + (size_t)row * a0.ld_s, a0.sel + (size_t)row * SELS, a0.bt, nv_r, pos, a0.fr, a0.nb, a0.top_g,
              nullptr};
  k3l_body(a, (int)it.get_local_id(0));
}

ESIMD_INLINE void k3l_body(const K3R& a, int t) {
  if (!long_row(a.n_vis, a.top_g)) return;    // WG-uniform
  const int nv = a.n_vis;
  const int span = ((nv + LT - 1) / LT + 31) / 32 * 32;
  const int b0 = t * span;
  const int b1 = (b0 + span) < nv ? (b0 + span) : nv;   // b0 >= b1: no groups for this thread
  const simd<uint32_t, 32> lane(0, 1);
  const uint32_t hb = S3L_H + (uint32_t)t * 1024u;
  uint32_t prefix = 0, need = (uint32_t)a.top_g;
#pragma unroll 1
  for (int p = 0; p < 4; ++p) {
    const uint32_t sh = (uint32_t)(24 - 8 * p);
#pragma unroll
    for (int i = 0; i < 4; ++i) slm_block_store<uint32_t, 64>(hb + i * 256, simd<uint32_t, 64>(0u));
#pragma unroll 1
    for (int i0 = b0; i0 < b1; i0 += 32) {   // own histogram only: no barrier needed before the counts
      const simd<uint32_t, 32> k = okey(block_load<float, 32>(a.sc + i0));
      simd_mask<32> m = (lane + (uint32_t)i0) < (uint32_t)b1;
      if (p > 0) m = m & ((k >> (sh + 8u)) == prefix);
      slm_atomic_update<atomic_op::inc, uint32_t, 32>(((k >> sh) & 255u) * 4u + hb, m);
    }
    barrier();
    {   // bins 8t..8t+7 summed over the LT histograms (fixed order; integers anyway)
      simd<uint32_t, 8> s = 0u;
#pragma unroll 1
      for (int j = 0; j < LT; ++j) s += slm_block_load<uint32_t, 8>(S3L_H + (uint32_t)j * 1024u + (uint32_t)t * 32u);
      slm_block_store<uint32_t, 8>(S3L_HS + (uint32_t)t * 32u, s);
    }
    barrier();
    if (t == 0) {
      simd<uint32_t, 256> h;
#pragma unroll
      for (int i = 0; i < 4; ++i) h.template select<64, 1>(64 * i) = slm_block_load<uint32_t, 64>(S3L_HS + i * 256);
      uint32_t cum = 0, bin = 0;
#pragma unroll 1
      for (int j = 15; j >= 0; --j) {
        simd<uint32_t, 16> c = h.template select<16, 1>(16 * j);
        const uint32_t s = reduce<uint32_t>(c, std::plus<>());
        if (cum + s >= need) {
#pragma unroll 1
          for (int b = 15; b >= 0; --b) {
            const uint32_t hv = c[b];
            if (cum + hv >= need) { bin = (uint32_t)(16 * j + b); break; }
            cum += hv;
          }
          break;
        }
        cum += s;
      }
      simd<uint32_t, 4> st = 0u;
      st[0] = (prefix << 8) | bin;
      st[1] = need - cum;
      slm_block_store<uint32_t, 4>(S3L_ST, st);
    }
    barrier();
    const simd<uint32_t, 4> st = slm_block_load<uint32_t, 4>(S3L_ST);
    prefix = st[0];
    need = st[1];
  }
  const uint32_t T = prefix;   // the top_g-th largest key; take `need` keys == T, lowest g first
  simd<uint32_t, 32> cg = 0u, ce = 0u;
#pragma unroll 1
  for (int i0 = b0; i0 < b1; i0 += 32) {
    const simd<uint32_t, 32> k = okey(block_load<float, 32>(a.sc + i0));
    const simd_mask<32> m = (lane + (uint32_t)i0) < (uint32_t)b1;
    cg = merge(cg + 1u, cg, m & (k > T));
    ce = merge(ce + 1u, ce, m & (k == T));
  }
  {
    simd<uint32_t, 4> c4 = 0u;
    c4[0] = reduce<uint32_t>(cg, std::plus<>());
    c4[1] = reduce<uint32_t>(ce, std::plus<>());
    slm_block_store<uint32_t, 4>(S3L_C + (uint32_t)t * 16u, c4);
  }
  barrier();
  simd<uint32_t, 4 * LT> cc = slm_block_load<uint32_t, 4 * LT>(S3L_C);
  const simd<uint32_t, LT> tl(0, 1);
  const simd<uint32_t, LT> gts = cc.template select<LT, 4>(0), eqs = cc.template select<LT, 4>(1);
  const uint32_t base_gt = reduce<uint32_t>(merge(gts, simd<uint32_t, LT>(0u), tl < (uint32_t)t), std::plus<>());
  const uint32_t base_eq = reduce<uint32_t>(merge(eqs, simd<uint32_t, LT>(0u), tl < (uint32_t)t), std::plus<>());
  uint32_t run_sel = base_gt + (base_eq < need ? base_eq : need);   // selected groups before this thread's range
  uint32_t run_eq = base_eq;
#pragma unroll 1
  for (int i0 = b0; i0 < b1; i0 += 32) {
    const simd<uint32_t, 32> k = okey(block_load<float, 32>(a.sc + i0));
    const simd<uint32_t, 32> gv = lane + (uint32_t)i0;
    const simd_mask<32> m = gv < (uint32_t)b1;
    const simd<uint32_t, 32> meq = merge(simd<uint32_t, 32>(1u), simd<uint32_t, 32>(0u), m & (k == T));
    const simd<uint32_t, 32> peq = scan32(meq);
    const simd_mask<32> tk = (m & (k > T)) | ((meq == 1u) & ((peq - meq + run_eq) < need));
    const simd<uint32_t, 32> tv = merge(simd<uint32_t, 32>(1u), simd<uint32_t, 32>(0u), tk);
    const simd<uint32_t, 32> ps = scan32(tv);
    const simd<uint32_t, 32> r = ps - tv + run_sel;            // output rank (ascending g)
    simd<int32_t, 32> pg = gather<int32_t, 32>(a.bt, ((gv * 4u) >> 6) << 2, tk, simd<int32_t, 32>(0));
    simd<int32_t, 32> rowg = (pg + a.fr * a.nb) * PAGE + simd<int32_t, 32>((gv * 4u) & (PAGE - 1));
#pragma unroll
    for (int i = 0; i < 4; ++i) scatter<int32_t, 32>(a.sel, r * 16u + (uint32_t)(i * 4), rowg + i, tk);
    run_sel += ps[31];
    run_eq += peq[31];
  }
  const int ntail = (a.pos + 1) & 3;
  if (t == 0 && ntail > 0) {                   // tail cells 4*n_vis + i at sel[4*top_g + i] (n_vis > top_g here)
    simd<uint32_t, 4> io = simd<uint32_t, 4>(0, 1);
    const uint32_t trow = row_of(a.bt, a.fr, a.nb, 4 * a.n_vis);
    simd<int32_t, 4> v = simd<int32_t, 4>((int32_t)trow) + simd<int32_t, 4>(0, 1);
    scatter<int32_t, 4>(a.sel, (io + (uint32_t)(4 * a.top_g)) * 4u, v, io < (uint32_t)ntail);
  }
}

// ============================ L4: sparse FA GQA8 + combine ========================
constexpr int CH = 64, NT = 16, GQA = 8, MAXC = 33;
constexpr uint32_t SLM_Q = 0, SLM_S = 8192, SLM_T = 8192 + 2048, SLM_TOTAL = 8192 + 2048 + 64;
struct A4 {
  const float* q; const uint16_t* kp; const uint16_t* vp; const int32_t* sel;
  float* out; float* pacc; float* pml; uint32_t* ctr; int pos, top_g; uint32_t kh;
};
struct A4m {
  const float* q; const uint16_t* kp; const uint16_t* vp; const int32_t* sel;
  float* out; float* pacc; float* pml; uint32_t* ctr; int pos, m, top_g; uint32_t kh;
};
constexpr size_t PACC_ROW = (size_t)NHEADS * MAXC * HD;   // f32 per row
constexpr size_t PML_ROW = (size_t)NHEADS * 128;          // f32 per row
struct CombBuf { simd<float, 16> pv[MAXC]; simd<float, CH> m, l; };
ESIMD_INLINE void comb_load(const A4& a, int hg, int nch, int t, CombBuf& b) {
#pragma unroll
  for (int cc = 0; cc < MAXC; ++cc) {
    const int cq = cc < nch ? cc : nch - 1;
    // Explicit pred + zero pass_thru: the props-only overload feeds an undefined pass_thru.
    b.pv[cc] = block_load<float, 16>(a.pacc + ((size_t)hg * MAXC + cq) * HD + 16 * t,
                                     simd_mask<1>(1), simd<float, 16>(0.0f), UNCL);
  }
  b.m = block_load<float, CH>(a.pml + hg * 128, UNCL);
  b.l = block_load<float, CH>(a.pml + hg * 128 + 64, UNCL);
}
ESIMD_INLINE void comb_reduce(const A4& a, int hg, int t, simd_mask<CH> cv, CombBuf& b) {
  simd<float, CH> m = merge(b.m, simd<float, CH>(NEG_INF), cv);
  simd<float, CH> l = merge(b.l, simd<float, CH>(0.f), cv);
  const float M = hmax<float>(m);
  simd<float, CH> w = esx::exp(m - M);
  const float L = reduce<float>(w * l, std::plus<>());
  simd<float, 16> o = 0.f;
#pragma unroll
  for (int cc = 0; cc < MAXC; ++cc) { const float wc = w[cc]; o += wc * b.pv[cc]; }
  o = o * (1.0f / L);
  block_store<float, 16>(a.out + (size_t)hg * HD + 16 * t, o);
}

template <bool SPLIT> ESIMD_INLINE void k4_body(const A4& a, int g, int t);

template <bool SPLIT>
ESIMD_INLINE void k4(const A4m& a0, sycl::nd_item<1> it) {
  slm_init<SLM_TOTAL>();
  const int gid = (int)it.get_group(0);
  const int row = gid / (NKV * MAXC);
  const int g = gid % (NKV * MAXC);
  // Row `row` as the AR call at pos + row: its own q / sel / out / partials and its own (row, kvh) tickets.
  const A4 a{a0.q + (size_t)row * NHEADS * HD, a0.kp, a0.vp, a0.sel + (size_t)row * SELS,
             a0.out + (size_t)row * NHEADS * HD, a0.pacc + (size_t)row * PACC_ROW, a0.pml + (size_t)row * PML_ROW,
             a0.ctr + (size_t)row * NKV * 4, a0.pos + row, a0.top_g, a0.kh};
  k4_body<SPLIT>(a, g, (int)it.get_local_id(0));
}

// One (row, kvh, chunk) work-group of L4 (shared by k4 and the _sess launch); g = kvh + NKV * chunk.
template <bool SPLIT>
ESIMD_INLINE void k4_body(const A4& a, int g, int t) {
  const int kvh = g % NKV, c = g / NKV;
  const int n_vis = (a.pos + 1) >> 2;
  const int ng = n_vis < a.top_g ? n_vis : a.top_g;
  const int n_sel = 4 * ng + ((a.pos + 1) & 3);
  const int nch = (n_sel + CH - 1) / CH;
  if (c >= nch) return;                       // WG-uniform, before any barrier
  const int jb = c * CH;
  const int ncell = (n_sel - jb) < CH ? (n_sel - jb) : CH;
  const int h0 = kvh * GQA;
  const size_t kvoff = (size_t)kvh * HD;
  {
    // q of head h, 32-dim chunk i at SLM_Q + h * 1024 + i * 128: [16 even dims | 16 odd dims] (the order K's
    // packed bf16 pairs widen to). Thread t holds head t / 2, chunks 4 * (t % 2) .. + 3 = bytes t * 512.
    const float* qp = a.q + (size_t)h0 * HD + t * 128;
    simd<float, 128> qv;
    qv.template select<64, 1>(0) = block_load<float, 64>(qp);
    qv.template select<64, 1>(64) = block_load<float, 64>(qp + 64);
    simd<float, 128> qd;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      qd.template select<16, 1>(32 * c) = qv.template select<16, 2>(32 * c);
      qd.template select<16, 1>(32 * c + 16) = qv.template select<16, 2>(32 * c + 1);
    }
    slm_block_store<float, 64>(SLM_Q + t * 512, qd.template select<64, 1>(0));
    slm_block_store<float, 64>(SLM_Q + t * 512 + 256, qd.template select<64, 1>(64));
  }
  simd<uint32_t, 16> roff = simd<uint32_t, 16>(0, 16);
  simd<int32_t, 16> jr = jb + simd<int32_t, 16>(0, 4);
  simd_mask<16> rok = jr < n_sel;
  // sel already holds the physical KV row of each selected cell: no block_table hop.
  simd<uint32_t, 16> rowv = simd<uint32_t, 16>(gather<int32_t, 16>(a.sel + jb, roff, rok, simd<int32_t, 16>(0)));
  uint32_t rv[16];
#pragma unroll
  for (int r = 0; r < 16; ++r) rv[r] = rowv[r];
  const int jk = jb + 4 * t;
  const uint32_t rk = rowv[t];
  // K rows stay packed: k32[r] lane j = bf16 dims (2j, 2j + 1) of cell jk + r (low half = even dim).
  simd<uint32_t, 128> k32[4];
#pragma unroll
  for (int b = 0; b < 8; ++b) {   // 2D block load: 32 dims x 4 rows (64 B wide)
    simd<uint16_t, 128> kr2 = esx::load_2d<uint16_t, 32, 4, 1>(a.kp, KVSTRIDE * 2 - 1, a.kh, KVSTRIDE * 2 - 1,
                                                            (int)(kvoff + 32 * b), (int)rk);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      simd<uint16_t, 32> rw = kr2.template select<32, 1>(i * 32);
      k32[i].template select<16, 1>(16 * b) = rw.template bit_cast_view<uint32_t>();
    }
  }
  // V tiles issued right after the K tiles (before the barrier and the QK math): K and V round trips overlap.
  // V: 2D block loads of 16 dims x the 4 consecutive rows of cell group r (128 B, two full GRFs), so the 64
  // cells x 16 dims take 32 GRF. (Per-cell 32 B loads land one per GRF: 64 GRF live, which spilled at 128 GRF.)
  simd<uint16_t, 16 * CH> vraw;
#pragma unroll
  for (int r = 0; r < 16; ++r)
    vraw.template select<64, 1>(64 * r) = esx::load_2d<uint16_t, 16, 4, 1>(
        a.vp, KVSTRIDE * 2 - 1, a.kh, KVSTRIDE * 2 - 1, (int)(kvoff + 16 * t), (int)rv[r]);
  barrier();
  // QK: 32-dim chunk i outer (not unrolled, so the widening is done once per chunk and cannot be hoisted into a
  // 64-GRF f32 copy of K), the 8 heads inner; qk[h * 4 + r] = 16-lane partial dot of head h with cell jk + r.
  simd<float, 16> qk[GQA * 4];
#pragma unroll
  for (int j = 0; j < GQA * 4; ++j) qk[j] = 0.f;
#pragma unroll 1
  for (int i = 0; i < 8; ++i) {
    simd<float, 16> ke[4], ko[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      simd<uint32_t, 16> u = k32[r].template select<16, 1>(16 * i);
      simd<uint32_t, 16> ue = u << 16;
      simd<uint32_t, 16> uo = u & 0xFFFF0000u;
      ke[r] = ue.template bit_cast_view<float>();
      ko[r] = uo.template bit_cast_view<float>();
    }
#pragma unroll
    for (int h = 0; h < GQA; ++h) {
      simd<float, 32> qv = slm_block_load<float, 32>(SLM_Q + h * 1024 + i * 128);
#pragma unroll
      for (int r = 0; r < 4; ++r)
        qk[h * 4 + r] += qv.template select<16, 1>(0) * ke[r] + qv.template select<16, 1>(16) * ko[r];
    }
  }
  simd<float, 32> sc;
#pragma unroll
  for (int h = 0; h < GQA; ++h)
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const float d = reduce<float>(qk[h * 4 + r], std::plus<>());
      sc[h * 4 + r] = (jk + r < n_sel) ? d * FA_SCALE : NEG_INF;
    }
#pragma unroll
  for (int h = 0; h < GQA; ++h)
    slm_block_store<float, 4>(SLM_S + (h * 64 + 4 * t) * 4, sc.template select<4, 1>(h * 4));
  barrier();
  simd<float, GQA * CH> p;
  simd<float, GQA> mh, lh;
#pragma unroll
  for (int h = 0; h < GQA; ++h) {
    simd<float, CH> s = slm_block_load<float, CH>(SLM_S + h * CH * 4);
    const float m = hmax<float>(s);
    simd<float, CH> e = esx::exp(s - m);
    mh[h] = m; lh[h] = reduce<float>(e, std::plus<>());
    p.template select<CH, 1>(h * CH) = e;
  }
  simd<float, GQA * 16> acc = 0.f;
#pragma unroll
  for (int cc = 0; cc < CH; ++cc) {
    if (cc < ncell) {
      simd<float, 16> v = bf2f<16>(vraw.template select<16, 1>(16 * cc));
#pragma unroll
      for (int h = 0; h < GQA; ++h) { const float pj = p[h * CH + cc]; acc.template select<16, 1>(h * 16) += pj * v; }
    }
  }
#pragma unroll
  for (int h = 0; h < GQA; ++h)
    block_store<float, 16>(a.pacc + ((size_t)(h0 + h) * MAXC + c) * HD + 16 * t, acc.template select<16, 1>(h * 16), UNC);
  if (t == 0) {
    simd<uint32_t, 16> off;
    simd<float, 16> val;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
      off[2 * h] = (uint32_t)(((h0 + h) * 128 + c) * 4);
      off[2 * h + 1] = (uint32_t)(((h0 + h) * 128 + 64 + c) * 4);
      val[2 * h] = mh[h]; val[2 * h + 1] = lh[h];
    }
    scatter<float, 16>(a.pml, off, val, UNC);
  }
  if constexpr (SPLIT) return;                // WG-uniform: the combine is the k5 launch (kernel boundary orders it)
  fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
  barrier();
  if (t == 0) {
    simd<uint32_t, 1> off((uint32_t)(kvh * 16));
    simd<uint32_t, 1> old = atomic_update<atomic_op::inc, uint32_t, 1>(a.ctr, off, simd_mask<1>(1));
    slm_block_store<uint32_t, 4>(SLM_T, simd<uint32_t, 4>(old[0]));
  }
  barrier();
  const uint32_t old = slm_block_load<uint32_t, 4>(SLM_T)[0];
  if (old != (uint32_t)(nch - 1)) return;
  if (t == 0) {
    simd<uint32_t, 1> off((uint32_t)(kvh * 16));
    atomic_update<atomic_op::store, uint32_t, 1>(a.ctr, off, simd<uint32_t, 1>(0u), simd_mask<1>(1));
  }
  simd<int, CH> ci = simd<int, CH>(0, 1);
  simd_mask<CH> cv = ci < nch;
  // Software-pipelined combine: head hb+1's partial/m/l loads are in flight while head hb reduces.
  CombBuf bufA, bufB;
  comb_load(a, h0 + 0, nch, t, bufA);
#pragma unroll
  for (int hb = 0; hb < GQA; hb += 2) {
    comb_load(a, h0 + hb + 1, nch, t, bufB);
    comb_reduce(a, h0 + hb, t, cv, bufA);
    if (hb + 2 < GQA) comb_load(a, h0 + hb + 2, nch, t, bufA);
    comb_reduce(a, h0 + hb + 1, t, cv, bufB);
  }
}

// ---- L5 (split combine): work-group (row, head hg) = the per-head combine the last-arriving L4 work-group of
// (row, hg / GQA) runs (comb_load + comb_reduce of head hg, same thread -> 16-dim mapping, same chunk count nch).
ESIMD_INLINE void k5_body(const A4& a, int hg, int t);
ESIMD_INLINE void k5(const A4m& a0, sycl::nd_item<1> it) {
  const int gid = (int)it.get_group(0);
  const int row = gid / NHEADS;
  const int hg = gid % NHEADS;
  const A4 a{a0.q + (size_t)row * NHEADS * HD, a0.kp, a0.vp, a0.sel + (size_t)row * SELS,
             a0.out + (size_t)row * NHEADS * HD, a0.pacc + (size_t)row * PACC_ROW, a0.pml + (size_t)row * PML_ROW,
             a0.ctr + (size_t)row * NKV * 4, a0.pos + row, a0.top_g, a0.kh};
  k5_body(a, hg, (int)it.get_local_id(0));
}
ESIMD_INLINE void k5_body(const A4& a, int hg, int t) {
  const int n_vis = (a.pos + 1) >> 2;
  const int ng = n_vis < a.top_g ? n_vis : a.top_g;
  const int n_sel = 4 * ng + ((a.pos + 1) & 3);
  const int nch = (n_sel + CH - 1) / CH;
  simd<int, CH> ci = simd<int, CH>(0, 1);
  simd_mask<CH> cv = ci < nch;
  CombBuf b;
  comb_load(a, hg, nch, t, b);
  comb_reduce(a, hg, t, cv, b);
}

// ============================ vrow: positional XMX sparse FA ============================
using bf16 = sycl::ext::oneapi::bfloat16;
constexpr int VPOS_MAX = 4 * FLROW;          // short rows: pos_t < VPOS_MAX (8192)
constexpr int VCH_MAX = VPOS_MAX / CH;       // positional chunks per row (128)
constexpr int QA_TILE = 128;                 // bf16 per A tile (8 heads x 16 dims)
constexpr size_t QA_RK = (size_t)16 * 3 * QA_TILE;   // bf16 per (row, kv head): 16 k-steps x 3 parts
constexpr int VT = 16;                       // threads per k4v work-group (4 WGs / Xe core: one wave to 128 WGs)
constexpr int QA_SURF_H = (int)(8 * 2 * QA_RK * 2 / 64);   // qa as a 64 B-pitch 2D surface (MMAX rows x NKV)
static_assert(VPOS_MAX <= 4 * LONG_NV, "short rows never take the radix select");

// Q split (extra work-items of the L2 launch): item (t, kvh, ks) writes the three bf16 parts of q[t][kvh*8+h][ks*16+k]
// as A tiles [h*16+k]: hi = RNE(q), mid = RNE(q - hi), lo = RNE(q - hi - mid) (both differences exact in f32).
ESIMD_INLINE void qsplit(const float* q, uint16_t* qa, int item) {
  const int ks = item & 15, kvh = (item >> 4) & 1, t = item >> 5;
  simd<float, 128> v;
#pragma unroll
  for (int h = 0; h < GQA; ++h)
    v.template select<16, 1>(16 * h) = block_load<float, 16>(q + ((size_t)t * NHEADS + kvh * GQA + h) * HD + ks * 16);
  simd<float, 128> hi = bf_round<128>(v);
  simd<float, 128> r1 = v - hi;
  simd<float, 128> mid = bf_round<128>(r1);
  simd<float, 128> r2 = r1 - mid;
  uint16_t* d = qa + ((size_t)t * NKV + kvh) * QA_RK + (size_t)ks * 3 * QA_TILE;
  block_store<uint16_t, 128>(d, f2bf<128>(hi));
  block_store<uint16_t, 128>(d + QA_TILE, f2bf<128>(mid));
  block_store<uint16_t, 128>(d + 2 * QA_TILE, f2bf<128>(r2));
}
struct A2v { A2 a2; const float* q; uint16_t* qa; int n_score_items, m; };
ESIMD_INLINE void k2v(const A2v& a, sycl::nd_item<1> it) {
  const int idx = (int)it.get_global_id(0);
  if (idx < a.n_score_items) { k2(a.a2, it); return; }
  const int qi = idx - a.n_score_items;
  if (qi < a.m * NKV * 16) qsplit(a.q, a.qa, qi);
}

// L4v: work-group (kvh, chunk c = positions [64c, 64c + 64) = page c, 64 consecutive physical rows). Rows t in
// [t_lo, t_hi): t_lo = first row with pos_t >= 64c, t_hi = first long row (pos_t >= VPOS_MAX) or m.
struct A4v {
  const uint16_t* qa; const uint16_t* kp; const uint16_t* vp; const uint8_t* fl; const int32_t* bt;
  float* pacc; float* pml; int pos, m, fr, nb; uint32_t kh; int nch, gw;   // gw: WGs per kv head
};
constexpr uint32_t V_SS = 0;                               // S f32 [8 rows][4 tiles j][8 heads][16]  16 KB
// VROW_PLO2 (default 1): P = hi + lo + lo2. `0` (P = hi + lo) fails the real-weight Rust test at 10x AR (r7: worst
// 21.3x, layer 39 pos 0 m 2; synthetic ib 3.9..19x) for m5 -0.6 / pos 5000 -1.7 us cold -> kept on.
#ifndef VROW_PLO2
#define VROW_PLO2 1
#endif
#ifndef VROW_SACC
#define VROW_SACC 1
#endif
#ifndef VROW_PSACC
#define VROW_PSACC 0
#endif
constexpr uint32_t V_PA = V_SS + 8 * 8 * 64 * 4;           // P A tiles bf16 [8][4 ks][2][128] (hi, lo)  16 KB
constexpr uint32_t V_L = V_PA + 8 * 4 * 2 * 256;           // l partial f32 [8][4 j][16] (8 used)  2 KB
constexpr uint32_t V_M = V_L + 8 * 4 * 16 * 4;             // max f32 [8][16] (8 used)           512 B
constexpr uint32_t V_MX = V_M + 8 * 16 * 4;                // per-half max f32 [8 rows][2 jh][8 heads]  512 B
constexpr uint32_t V_TOTAL = V_MX + 8 * 2 * 8 * 4;         // 35.5 KB (4 WGs / core need <= 40 KB)
constexpr size_t PV_ROW = (size_t)NHEADS * VCH_MAX * HD;   // f32 partial o per row: [16 heads][128 chunks][256]
constexpr size_t PMV_ROW = (size_t)NHEADS * 2 * VCH_MAX;   // f32 per row: [16 heads][max | sum][128 chunks]

// VROW_K4CAP (default 64, `0` = one WG per chunk): at most K4CAP WGs per kv head (2 x 64 = one wave of 128 WG
// slots at 4 WGs / core); WG g of head kvh does chunks g, g + gw, .. in order (a second chunk only when nch > 64,
// pos >= 4096). Per-chunk arithmetic and the pacc / pml partials are unchanged and k5v reduces chunks in the same
// order, so the output bits are the same (checked). Cold bench m5 pos 5000 -5.6 us, m8 -8.3, m3 +0.1, m1 -0.3.
// The capped loop is its own kernel k4vp (launched only when nch > K4CAP): the same loop inside k4v cost +0.7..0.9 us
// at pos 2600 (one chunk per WG) even behind a uniform gw == nch branch.
// Tried (r7): an L3 / L1 prefetch of the next chunk's K and V (after the QK or before / after the V loads): only
// -0.3 at m5 and +1.3 at m1; fewer WGs (2 or 3 chunks per WG at any pos): m5 pos 2600 +6..+8 us (warm-L3 k4v is
// already 13.4 us of the 20 us cold at m5, so halving the WGs serialises compute). Caps 48 / 56 / 80 worse.
#ifndef VROW_K4CAP
#define VROW_K4CAP 64
#endif
ESIMD_INLINE void k4v_chunk(const A4v& a, int kvh, int c, int i) {
  const int p0 = c * CH;
  const int t_lo = p0 > a.pos ? p0 - a.pos : 0;
  const int t_hi = (VPOS_MAX - a.pos) < a.m ? (VPOS_MAX - a.pos) : a.m;
  if (t_lo >= t_hi) return;                                  // WG-uniform
  const int na = t_hi - t_lo;
  const int prow0 = (a.fr * a.nb + a.bt[c]) * PAGE;
  const int nvalid = a.pos + a.m - p0;                        // positions of this chunk written (K/V valid)
  // V B tiles (VNNI, 16 positions x 16 dims each) of dims 16n.. for the 4 k-steps, issued first.
  const int n = i;
  // Zero-initialized: vt is written only through the loadv lambda below (and, with VROW_K4VL, only on a
  // thread-dependent branch), so the PV reads would otherwise not be provably preceded by a write. Every element
  // is fully overwritten by load_2d before it is read, so the stores are dead and the result bits are unchanged.
  simd<uint16_t, 256> vt[4] = {simd<uint16_t, 256>(uint16_t(0)), simd<uint16_t, 256>(uint16_t(0)),
                               simd<uint16_t, 256>(uint16_t(0)), simd<uint16_t, 256>(uint16_t(0))};
  // VROW_K4VL (default 0): the QK threads issue their V tiles after the QK (K first in the DRAM queue). Same bits.
  // Cold bench (with K5B 16): m5 -1.4, m8 -2.4, m3 +0.6, m1 +0.6 us. Serving A/B (r7, idx_attn per call): df2w5 -0.6,
  // df2w3 +1.3, df2ad (m2 44% / m3 27% / m4 10% / m5 16%) +1.9 us -> off.
#ifndef VROW_K4VL
#define VROW_K4VL 0
#endif
  auto loadv = [&]() {
#pragma unroll
  for (int ks = 0; ks < 4; ++ks)
    vt[ks] = esx::load_2d<uint16_t, 16, 16, 1, false, true>(a.vp, KVSTRIDE * 2 - 1, a.kh, KVSTRIDE * 2 - 1,
                                                           kvh * HD + 16 * n, prow0 + 16 * ks);
  if (nvalid < CH) {                                          // WG-uniform: zero unwritten positions (never 0 * NaN)
#pragma unroll
    for (int ks = 0; ks < 4; ++ks)
#pragma unroll
      for (int tau = 0; tau < 16; ++tau)
        if (16 * ks + tau >= nvalid) vt[ks].template select<16, 2>((tau >> 1) * 32 + (tau & 1)) = 0;
  }
  };
#if VROW_K4VL
  const bool vlate = i < 2 * na;
  if (!vlate) loadv();
#else
  loadv();
#endif
  // ---- QK: thread (row t_lo + (i >> 1), positions 32 jh .. 32 jh + 31 = tiles 2 jh, 2 jh + 1). Per k-step: two K^T
  // tiles + the row's q parts as ONE 768 B 2D message (qa read as a 64 B-pitch surface). The (row, tile) mapping
  // with a 3-message q block_load per tile was LSC-message bound (send stalls; 1280 messages per WG at m = 5 vs 480).
  {
    const int qtr = i >> 1, jh = i & 1;
    const int qt = t_lo + qtr;
    if (qtr < na) {
      const int pos_q = a.pos + qt;
      simd<float, 128> acc0 = 0.f, acc1 = 0.f;
#if VROW_SACC != 0
      simd<float, 128> acc0h = 0.f, acc1h = 0.f;
#endif
      const uint32_t* kp32 = (const uint32_t*)a.kp;
      const uint32_t* qa32 = (const uint32_t*)a.qa;
      const int qrow0 = (qt * NKV + kvh) * (int)(QA_RK * 2 / 64);
#pragma unroll 2
      for (int ks = 0; ks < 16; ++ks) {
        const int kx = (kvh * HD + 16 * ks) / 2;
        simd<uint32_t, 128> k0 = esx::load_2d<uint32_t, 8, 16, 1, true, false>(kp32, KVSTRIDE * 2 - 1, a.kh,
                                                                              KVSTRIDE * 2 - 1, kx, prow0 + 32 * jh);
        simd<uint32_t, 128> k1 = esx::load_2d<uint32_t, 8, 16, 1, true, false>(kp32, KVSTRIDE * 2 - 1, a.kh,
                                                                              KVSTRIDE * 2 - 1, kx, prow0 + 32 * jh + 16);
        simd<uint32_t, 192> av = esx::load_2d<uint32_t, 16, 12, 1, false, false>(qa32, 63, QA_SURF_H - 1, 63, 0,
                                                                               qrow0 + 12 * ks);
        simd<bf16, 128> q0 = av.template select<64, 1>(0).template bit_cast_view<bf16>();
        simd<bf16, 128> q1 = av.template select<64, 1>(64).template bit_cast_view<bf16>();
        simd<bf16, 128> q2 = av.template select<64, 1>(128).template bit_cast_view<bf16>();
        simd<bf16, 256> b0 = k0.template bit_cast_view<bf16>(), b1 = k1.template bit_cast_view<bf16>();
#if VROW_SACC == 0
        acc0 = xmx::dpas<8, 8, float, float, bf16, bf16>(acc0, b0, q0);
        acc1 = xmx::dpas<8, 8, float, float, bf16, bf16>(acc1, b1, q0);
#elif VROW_SACC == 1
        acc0h = xmx::dpas<8, 8, float, float, bf16, bf16>(acc0h, b0, q0);
        acc1h = xmx::dpas<8, 8, float, float, bf16, bf16>(acc1h, b1, q0);
#else
        { simd<float, 128> z = 0.f;
          simd<float, 128> d0 = xmx::dpas<8, 8, float, float, bf16, bf16>(z, b0, q0);
          simd<float, 128> d1 = xmx::dpas<8, 8, float, float, bf16, bf16>(z, b1, q0);
          acc0h += d0; acc1h += d1; }
#endif
        acc0 = xmx::dpas<8, 8, float, float, bf16, bf16>(acc0, b0, q1);
        acc1 = xmx::dpas<8, 8, float, float, bf16, bf16>(acc1, b1, q1);
        acc0 = xmx::dpas<8, 8, float, float, bf16, bf16>(acc0, b0, q2);
        acc1 = xmx::dpas<8, 8, float, float, bf16, bf16>(acc1, b1, q2);
      }
#if VROW_SACC != 0
      acc0 = acc0h + acc0; acc1 = acc1h + acc1;             // hi-part sum + (mid + lo)-part sum
#endif
      const int nv_t = (pos_q + 1) >> 2;
      simd<float, GQA> hm = NEG_INF;                           // every lane set at jj = 0 before it is read
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        const int jt = 2 * jh + jj;
        const simd<int32_t, 16> pv = simd<int32_t, 16>(0, 1) + (p0 + 16 * jt);
        simd<uint32_t, 16> goff = simd<uint32_t, 16>(pv >> 2);
        const simd_mask<16> vis = pv <= pos_q;
        simd<uint8_t, 16> fv = gather<uint8_t, 16>(a.fl + (size_t)qt * FLROW, merge(goff, simd<uint32_t, 16>(0), vis),
                                                  vis, simd<uint8_t, 16>(0));
        const simd_mask<16> sel = vis & ((pv >= 4 * nv_t) | (fv != 0));
        simd<float, 128> acc = jj ? acc1 : acc0;
#pragma unroll
        for (int h = 0; h < GQA; ++h) {
          simd<float, 16> sv = acc.template select<16, 1>(16 * h) * FA_SCALE;
          sv.merge(simd<float, 16>(NEG_INF), !sel);
          slm_block_store<float, 16>(V_SS + (uint32_t)((((qtr * 4 + jt) * 8 + h) * 16) * 4), sv);
          const float tm = hmax<float>(sv);                  // max is exact: same row max as a 64-wide hmax
          hm[h] = jj ? (tm > hm[h] ? tm : hm[h]) : tm;
        }
      }
      slm_block_store<float, GQA>(V_MX + (uint32_t)((qtr * 2 + jh) * GQA * 4), hm);
    }
  }
#if VROW_K4VL
  if (vlate) loadv();
#endif
  // softmax: thread (row t_lo + (i >> 1), position tiles j = 2 (i & 1), 2 (i & 1) + 1)
  const int tr = i >> 1, jh = i & 1;
  barrier();
  if (tr < na) {
    // row max per head from the two QK halves' maxima: this thread then reads only its own half of S, so it may
    // overwrite each S tile it has consumed (P lo2 parts below).
    const simd<float, GQA> mx0 = slm_block_load<float, GQA>(V_MX + (uint32_t)((tr * 2 + 0) * GQA * 4));
    const simd<float, GQA> mx1 = slm_block_load<float, GQA>(V_MX + (uint32_t)((tr * 2 + 1) * GQA * 4));
    simd<float, GQA> mh = mx0;
    mh.merge(mx1, mx1 > mx0);
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
      const int j = 2 * jh + jj;
      simd<float, 128> p = 0.f;                               // all GQA * 16 = 128 lanes written below
      simd<float, 16> lj = 0.f;
#pragma unroll
      for (int h = 0; h < GQA; ++h) {
        simd<float, 16> sv = slm_block_load<float, 16>(V_SS + (uint32_t)((((tr * 4 + j) * 8 + h) * 16) * 4));
        // No scalar-condition vector select here: IGC 2.22.2 (VC) lowered `if (mm == NEG_INF) e = 0.f;` to a SIMD1
        // cmp writing only flag bit 0 + a SIMD16 (~f) sel reading bits 1..15 stale from the vis / sel mask compares
        // above -> e = 0 on lanes 1..15 for the heads whose flag was reused (1, 2, 5). A fully masked tile
        // (mm = -inf, all s = -inf) gives exp(-inf - 0) = 0 exactly; finite mm is unchanged (bitwise).
        const float mm = mh[h];
        const float msub = mm == NEG_INF ? 0.f : mm;
        simd<float, 16> e = esx::exp(sv - msub);
        p.template select<16, 1>(16 * h) = e;
        { simd<float, 8> t8 = e.template select<8, 1>(0) + e.template select<8, 1>(8);
          simd<float, 4> t4 = t8.template select<4, 1>(0) + t8.template select<4, 1>(4);
          lj[h] = (t4[0] + t4[2]) + (t4[1] + t4[3]); }
      }
      simd<float, 128> phi = bf_round<128>(p);
      simd<float, 128> plo = p - phi;
      const uint32_t pa = V_PA + (uint32_t)((tr * 4 + j) * 2 * 256);
      slm_block_store<uint16_t, 128>(pa, f2bf<128>(phi));
#if VROW_PLO2
      // P = hi + lo + lo2 (three RNE bf16 parts, both differences exact in f32): the lo2 A tile of (row, tile j)
      // goes into the first 256 B of S tile (row, j) (512 B, all 8 heads), which this thread has just read (it reads
      // only its own half of S, see mh above). Keeps SLM at 35.5 KB (4 WGs / core).
      simd<float, 128> plo1 = bf_round<128>(plo);
      slm_block_store<uint16_t, 128>(pa + 256, f2bf<128>(plo1));
      slm_block_store<uint16_t, 128>(V_SS + (uint32_t)((tr * 4 + j) * 512), f2bf<128>(plo - plo1));
#else
      slm_block_store<uint16_t, 128>(pa + 256, f2bf<128>(plo));
#endif
      slm_block_store<float, 16>(V_L + (uint32_t)((tr * 4 + j) * 64), lj);
    }
    if (jh == 0) {
      simd<float, 16> m16 = 0.f;
      m16.template select<GQA, 1>(0) = mh;
      slm_block_store<float, 16>(V_M + (uint32_t)(tr * 64), m16);
    }
  }
  barrier();
  // ---- PV: thread (dims 16n.., n = i), every row in order
#pragma unroll 1
  for (int r = 0; r < na; ++r) {
    simd<float, 128> o = 0.f;
#if VROW_PSACC
    simd<float, 128> oh = 0.f;
#endif
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t pao = V_PA + (uint32_t)((r * 4 + ks) * 2 * 256);
      simd<uint16_t, 256> pa = slm_block_load<uint16_t, 256>(pao);
      simd<bf16, 256> vb = vt[ks].template bit_cast_view<bf16>();
      simd<uint16_t, 128> ph = pa.template select<128, 1>(0), pl = pa.template select<128, 1>(128);
      simd<bf16, 128> qh = ph.template bit_cast_view<bf16>(), ql = pl.template bit_cast_view<bf16>();
#if VROW_PSACC
      oh = xmx::dpas<8, 8, float, float, bf16, bf16>(oh, vb, qh);
#else
      o = xmx::dpas<8, 8, float, float, bf16, bf16>(o, vb, qh);
#endif
      o = xmx::dpas<8, 8, float, float, bf16, bf16>(o, vb, ql);
#if VROW_PLO2
      simd<uint16_t, 128> pl2 = slm_block_load<uint16_t, 128>(V_SS + (uint32_t)((r * 4 + ks) * 512));
      simd<bf16, 128> ql2 = pl2.template bit_cast_view<bf16>();
      o = xmx::dpas<8, 8, float, float, bf16, bf16>(o, vb, ql2);
#endif
    }
#if VROW_PSACC
    o = oh + o;
#endif
    const int tt = t_lo + r;
    float* pr = a.pacc + (size_t)tt * PV_ROW;
#pragma unroll
    for (int h = 0; h < GQA; ++h)
      block_store<float, 16>(pr + ((size_t)(kvh * GQA + h) * VCH_MAX + c) * HD + 16 * n, o.template select<16, 1>(16 * h));
    if (n == 0) {
      simd<float, 16> l = slm_block_load<float, 16>(V_L + (uint32_t)((r * 4 + 0) * 64));
#pragma unroll
      for (int jj = 1; jj < 4; ++jj) l += slm_block_load<float, 16>(V_L + (uint32_t)((r * 4 + jj) * 64));
      simd<float, 16> mm = slm_block_load<float, 16>(V_M + (uint32_t)(r * 64));
      // lane 2h: max of head kvh*8+h, lane 2h+1: its sum ([head][max | sum][chunk] layout)
      const simd<uint32_t, 16> ln(0, 1);
      const simd<uint32_t, 16> off = ((((ln >> 1) + (uint32_t)(kvh * GQA)) * 2u + (ln & 1u)) * (uint32_t)VCH_MAX + (uint32_t)c) * 4u;
      simd<float, 16> val = 0.f;                              // 2 * GQA = 16 lanes written below
      val.template select<GQA, 2>(0) = mm.template select<GQA, 1>(0);
      val.template select<GQA, 2>(1) = l.template select<GQA, 1>(0);
      scatter<float, 16>(a.pml + (size_t)tt * PMV_ROW, off, val);
    }
  }
}

ESIMD_INLINE void k4v(const A4v& a, sycl::nd_item<1> it) {
  slm_init<V_TOTAL>();
  const int gid = (int)it.get_group(0);
  const int kvh = gid % NKV, g = gid / NKV;
  const int i = (int)it.get_local_id(0);
  k4v_chunk(a, kvh, g, i);
}
// k4vp: the capped launch (nch > VROW_K4CAP, i.e. pos >= 4096), a separate kernel so that k4v keeps its code.
ESIMD_INLINE void k4vp(const A4v& a, sycl::nd_item<1> it) {
  slm_init<V_TOTAL>();
  const int gid = (int)it.get_group(0);
  const int kvh = gid % NKV, g = gid / NKV;
  const int i = (int)it.get_local_id(0);
#pragma unroll 1
  for (int c = g; c < a.nch; c += a.gw) {
    k4v_chunk(a, kvh, c, i);
    if (c + a.gw < a.nch) barrier();                          // WG-uniform; SLM (S / P / l / m) reused by the next chunk
  }
}

// L5v: work-group (row t of the short rows, head hg); thread t16 = dims 16 t16 ..; chunks 0 .. pos_t / 64 in order.
struct A5v { const float* pacc; const float* pml; float* out; int pos, m; };
ESIMD_INLINE void k5v(const A5v& a, sycl::nd_item<1> it) {
  const int gid = (int)it.get_group(0);
  const int t = gid / NHEADS, hg = gid % NHEADS;
  const int pos_t = a.pos + t;
  if (pos_t >= VPOS_MAX) return;                              // WG-uniform: long row (rank-chunk path)
  const int l16 = (int)it.get_local_id(0);
  const int nch = pos_t / CH + 1;
  const float* pm = a.pml + (size_t)t * PMV_ROW + (size_t)hg * 2 * VCH_MAX;
#ifndef VROW_K5B
#define VROW_K5B 16
#endif
#if VROW_K5B
  // VROW_K5B (default 16, `0` = old 8-chunk loop): same arithmetic and chunk order, so the same bits; the first
  // batch's pacc loads are issued before the max pass and the weights are one 16-lane exp (elementwise, same bits as
  // the per-chunk exp). Cold bench m5 -0.1, m3 -0.2 us (32-chunk batches: +0.8).
  const float* pa = a.pacc + (size_t)t * PV_ROW + (size_t)hg * VCH_MAX * HD + 16 * l16;
  constexpr int KB = VROW_K5B;
  simd<float, 16> pv[KB];
#pragma unroll
  for (int k = 0; k < KB; ++k) pv[k] = block_load<float, 16>(pa + (size_t)(k < nch ? k : nch - 1) * HD);
  float M = NEG_INF;
#pragma unroll 1
  for (int c0 = 0; c0 < nch; c0 += 16) {
    simd<float, 16> v = block_load<float, 16>(pm + c0);
    simd<int32_t, 16> ci = simd<int32_t, 16>(0, 1) + c0;
    v.merge(simd<float, 16>(NEG_INF), ci >= nch);
    const float mv = hmax<float>(v);
    M = mv > M ? mv : M;
  }
  simd<float, 16> o = 0.f;
  float L = 0.f;
#pragma unroll 1
  for (int c0 = 0; c0 < nch; c0 += KB) {
    if (c0) {
#pragma unroll
      for (int k = 0; k < KB; ++k) {
        const int cc = (c0 + k) < nch ? c0 + k : nch - 1;
        pv[k] = block_load<float, 16>(pa + (size_t)cc * HD);
      }
    }
#pragma unroll
    for (int kb = 0; kb < KB; kb += 16) {
      simd<float, 16> mv = block_load<float, 16>(pm + c0 + kb), lv = block_load<float, 16>(pm + VCH_MAX + c0 + kb);
      simd<float, 16> wv = esx::exp(mv - M);
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        if (c0 + kb + k < nch) {
          const float w = wv[k];
          L += w * (float)lv[k];
          o += w * pv[kb + k];
        }
      }
    }
  }
#else
  float M = NEG_INF;
#pragma unroll 1
  for (int c0 = 0; c0 < nch; c0 += 16) {
    simd<float, 16> v = block_load<float, 16>(pm + c0);
    simd<int32_t, 16> ci = simd<int32_t, 16>(0, 1) + c0;
    v.merge(simd<float, 16>(NEG_INF), ci >= nch);
    const float mv = hmax<float>(v);
    M = mv > M ? mv : M;
  }
  const float* pa = a.pacc + (size_t)t * PV_ROW + (size_t)hg * VCH_MAX * HD + 16 * l16;
  simd<float, 16> o = 0.f;
  float L = 0.f;
#pragma unroll 1
  for (int c0 = 0; c0 < nch; c0 += 8) {
    simd<float, 16> pv[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int cc = (c0 + k) < nch ? c0 + k : nch - 1;
      pv[k] = block_load<float, 16>(pa + (size_t)cc * HD);
    }
    simd<float, 8> mv = block_load<float, 8>(pm + c0), lv = block_load<float, 8>(pm + VCH_MAX + c0);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (c0 + k < nch) {
        const float w = esx::exp(simd<float, 1>(mv[k] - M))[0];
        L += w * (float)lv[k];
        o += w * pv[k];
      }
    }
  }
#endif
  o = o * (1.0f / L);
  block_store<float, 16>(a.out + ((size_t)t * NHEADS + hg) * HD + 16 * l16, o);
}

// rank-chunk FA of the long rows (k4 / k5 of mrow2, short rows skipped)
ESIMD_INLINE void k4L(const A4m& a0, sycl::nd_item<1> it) {
  slm_init<SLM_TOTAL>();
  const int gid = (int)it.get_group(0);
  const int row = gid / (NKV * MAXC);
  if (a0.pos + row < VPOS_MAX) return;                       // WG-uniform
  const int g = gid % (NKV * MAXC);
  const A4 a{a0.q + (size_t)row * NHEADS * HD, a0.kp, a0.vp, a0.sel + (size_t)row * SELS,
             a0.out + (size_t)row * NHEADS * HD, a0.pacc + (size_t)row * PACC_ROW, a0.pml + (size_t)row * PML_ROW,
             a0.ctr + (size_t)row * NKV * 4, a0.pos + row, a0.top_g, a0.kh};
  k4_body<true>(a, g, (int)it.get_local_id(0));
}
ESIMD_INLINE void k5L(const A4m& a0, sycl::nd_item<1> it) {
  const int gid = (int)it.get_group(0);
  const int row = gid / NHEADS;
  if (a0.pos + row < VPOS_MAX) return;
  const int hg = gid % NHEADS;
  const A4 a{a0.q + (size_t)row * NHEADS * HD, a0.kp, a0.vp, a0.sel + (size_t)row * SELS,
             a0.out + (size_t)row * NHEADS * HD, a0.pacc + (size_t)row * PACC_ROW, a0.pml + (size_t)row * PML_ROW,
             a0.ctr + (size_t)row * NKV * 4, a0.pos + row, a0.top_g, a0.kh};
  k5_body(a, hg, (int)it.get_local_id(0));
}

// ----------------------------- vrow scratch layout (bytes, 8 rows) -----------------------------
// y f32 [8][640] | qp f32 [8][512] | sel i32 [8][4096] | pacc f32 [8][16*33*256] | pml f32 [8][16*128]
// | qa bf16 [8][2][16*3*128] | fl u8 [8][2048] | pv f32 [8][16*128*256] | pmv f32 [8][16*2*128] | scores f32 [8][ld_s]
constexpr size_t W_Y = 0, W_QP = W_Y + (size_t)MMAX * YROW * 4, W_SEL = W_QP + (size_t)MMAX * QROW * 4,
                 W_PACC = W_SEL + (size_t)MMAX * SELS * 4, W_PML = W_PACC + (size_t)MMAX * PACC_ROW * 4,
                 W_QA = W_PML + (size_t)MMAX * PML_ROW * 4, W_FL = W_QA + (size_t)MMAX * NKV * QA_RK * 2,
                 W_PV = W_FL + (size_t)MMAX * FLROW, W_PMV = W_PV + (size_t)MMAX * PV_ROW * 4,
                 W_SC = W_PMV + (size_t)MMAX * PMV_ROW * 4;
constexpr size_t VROW_SCRATCH_FIXED_F32 = W_SC / 4;
static_assert(W_SC % 64 == 0 && W_FL % 64 == 0 && W_PV % 64 == 0 && W_QA % 64 == 0, "vrow scratch alignment");
static_assert(VROW_SCRATCH_FIXED_F32 == 5420032, "must match the Rust constant IDX_ATTN_VROW_SCRATCH_FIXED_F32");
static_assert(W_SEL == 36864 && W_FL == 4755456 && FLROW == 2048 && VPOS_MAX == 8192,
              "must match the Rust constants IDX_ATTN_VROW_{SEL_BYTE, FL_BYTE, FLROW, VPOS_MAX} (selection read-back in tests)");
constexpr int VTK_FA = 64;            // ctr u32: L1 class tickets at byte cls * 16; long-row L4 tickets at 64 + 8 row
static_assert(VTK_FA + MMAX * NKV * 4 <= 128, "tickets");
inline int vrow_ld_s(int max_ctx) { return (max_ctx / 4 + 63) / 64 * 64 + 64; }
}  // namespace q4iv

inline bool q4iv_al(const void* p, uintptr_t a) { return p && (((uintptr_t)p) & (a - 1)) == 0; }
}  // namespace

// m = 1..8 rows at pos .. pos + m - 1 (same layouts / pools / model limits as laiath_qwen4moe_idx_attn_mrow2); scratch
// f32 [IDX_ATTN_VROW_SCRATCH_FIXED_F32 + 8 * ld_s(max_ctx)] (ld_s = roundup(max_ctx / 4, 64) + 64), ctr u32 [128]
// zeroed once; pos + m <= max_ctx. -4 without launching on any other value; -1/-2/-3 SYCL / std / foreign exception.
extern "C" LAIATH_API
int laiath_qwen4moe_idx_attn_vrow(
    int m, const float* x, const uint16_t* iq_w, const uint16_t* ik_w, const float* q_norm, const float* k_norm,
    uint16_t* idx_pool, const int32_t* block_table, int fa_rank, int n_blocks, int page_size,
    const float* fa_q, const uint16_t* k_pool, const uint16_t* v_pool, int kv_stride, int pool_rows,
    int pos, int top_g, int n_heads, int n_kv, int hidden, int n_rot, float freq_base, float eps, float scale,
    float* out, float* scratch, int max_ctx, uint32_t* ctr)
{
  using namespace q4iv;
  if (!q4iv_al(x, 16) || !q4iv_al(iq_w, 16) || !q4iv_al(ik_w, 16) || !q4iv_al(q_norm, 16) || !q4iv_al(k_norm, 16)
      || !q4iv_al(idx_pool, 16) || !q4iv_al(block_table, 16) || !q4iv_al(fa_q, 16) || !q4iv_al(k_pool, 64)
      || !q4iv_al(v_pool, 64) || !q4iv_al(out, 16) || !q4iv_al(scratch, 64) || !q4iv_al(ctr, 16)) return -4;
  if (m < 1 || m > MMAX) return -4;
  if (hidden != KDIM || n_heads != NHEADS || n_kv != NKV || kv_stride != KVSTRIDE || page_size != PAGE) return -4;
  if (n_rot != NROT || freq_base != FREQ || eps != EPS || scale != FA_SCALE) return -4;
  if (top_g <= 0 || top_g > TOP_G_MAX || fa_rank < 0 || n_blocks <= 0) return -4;
  if (max_ctx < 1 || max_ctx > MAX_POS || pos < 0 || pos > max_ctx - m || ((pos + m - 1) >> 6) >= n_blocks) return -4;
  if (pool_rows < PAGE || pool_rows > (1 << 24)) return -4;
  const int ld_s = vrow_ld_s(max_ctx);
  const int nv_last = (pos + m) >> 2;
  try {
    auto& q = get_queue();
    char* s = (char*)scratch;
    float* sc = (float*)(s + W_SC);
    int32_t* sel = (int32_t*)(s + W_SEL);
    uint16_t* qa = (uint16_t*)(s + W_QA);
    uint8_t* fl = (uint8_t*)(s + W_FL);
    A1 a1{x, iq_w, ik_w, q_norm, k_norm, idx_pool, block_table, (float*)(s + W_Y), (float*)(s + W_QP), ctr,
          pos, m, fa_rank, n_blocks};
    // LAIATH_Q4M_VROW_L1T (read once, default on; `0` = tails in k1's last-arriving work-groups): same bits either way.
    static const bool l1t = [] { const char* e = laiath_diag_getenv("LAIATH_Q4M_VROW_L1T");
                                 return e ? e[0] != '0' : (bool)VROW_L1T; }();
    if (l1t) {
      q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)L1C<4>::L1_WG * 16, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          if constexpr (VROW_K1V) k1v<4>(a1, it); else k1<4, false>(a1, it); });
      });
      q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)5 * m * 16, 16),
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k1tv(a1, it); });
      });
    } else {
      q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)L1C<4>::L1_WG * 16, 16),
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k1<4, true>(a1, it); });
      });
    }
    {
      A2 a2{(const float*)(s + W_QP), idx_pool, block_table, sc, ld_s, pos, m, fa_rank, n_blocks,
            1.0f / std::sqrt((float)IDX_D)};
      int items = (nv_last + Q4I_GPW - 1) / Q4I_GPW;
      if (items < 1) items = 1;
      items = (items + Q4I_WG2 - 1) / Q4I_WG2 * Q4I_WG2;
      const int qitems = m * NKV * 16;
      A2v a2v{a2, fa_q, qa, items, m};
      const size_t tot = (size_t)(items + qitems + Q4I_WG2 - 1) / Q4I_WG2 * Q4I_WG2;
      q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(tot, Q4I_WG2), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k2v(a2v, it); });
      });
    }
    bool any_rank = false, any_long = false, any_short = false, any_lrow = false;
    for (int t = 0; t < m; ++t) {
      if (long_row((pos + t + 1) >> 2, top_g)) any_long = true; else any_rank = true;
      if (pos + t < VPOS_MAX) any_short = true; else any_lrow = true;
    }
    const int n_wg_row = nv_last > 0 ? (nv_last + TB - 1) / TB : 1;
    A3 a3{sc, sel, block_table, ld_s, pos, m, fa_rank, n_blocks, top_g, n_wg_row, fl};
    if (any_rank) {
      q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)m * n_wg_row * 16, 16),
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k3(a3, it); });
      });
    }
    if (any_long) {
      q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)m * LT, LT),
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k3l(a3, it); });
      });
    }
    if (any_short) {
      const int last = (pos + m - 1) < (VPOS_MAX - 1) ? (pos + m - 1) : (VPOS_MAX - 1);
      const int nch = last / CH + 1;
      A4v a4v{qa, k_pool, v_pool, fl, block_table, (float*)(s + W_PV), (float*)(s + W_PMV), pos, m, fa_rank, n_blocks,
              (uint32_t)(pool_rows - 1), nch, nch};
#if VROW_K4CAP
      if (a4v.gw > VROW_K4CAP) a4v.gw = VROW_K4CAP;
#endif
      if (a4v.gw < nch) {
        q.submit([&](sycl::handler& h) {
          h.parallel_for(sycl::nd_range<1>((size_t)NKV * a4v.gw * VT, VT),
                         [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k4vp(a4v, it); });
        });
      } else {
        q.submit([&](sycl::handler& h) {
          h.parallel_for(sycl::nd_range<1>((size_t)NKV * nch * VT, VT),
                         [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k4v(a4v, it); });
        });
      }
      A5v a5v{(const float*)(s + W_PV), (const float*)(s + W_PMV), out, pos, m};
      q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)m * NHEADS * NT, NT),
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k5v(a5v, it); });
      });
    }
    if (any_lrow) {
      A4m a4{fa_q, k_pool, v_pool, sel, out, (float*)(s + W_PACC), (float*)(s + W_PML), ctr + VTK_FA,
             pos, m, top_g, (uint32_t)(pool_rows - 1)};
      q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)m * NKV * MAXC * NT, NT),
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k4L(a4, it); });
      });
      q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)m * NHEADS * NT, NT),
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k5L(a4, it); });
      });
    }
    return 0;
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe idx_attn_vrow SYCL error: %s\n", e.what());
    return -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe idx_attn_vrow error: %s\n", e.what());
    return -2;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH] qwen4moe idx_attn_vrow unknown error\n");
    return -3;
  }
}
