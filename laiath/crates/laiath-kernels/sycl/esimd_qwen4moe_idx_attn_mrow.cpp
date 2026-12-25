// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe MTP-verify FA-layer indexer group + sparse FA (GQA 8) + combine for m = 1..5 consecutive positions
// pos .. pos + m - 1 in FOUR launches (S2 perf round 3 attention track; new symbol, Qwen4Moe only).
// Row t of every output is BIT-IDENTICAL to laiath_qwen4moe_idx_attn_decode (esimd_qwen4moe_idx_attn_decode.cpp)
// called at pos + t on row t of x / fa_q, the calls made in row order on the same pools: the four launches keep that
// kernel's per-row arithmetic (same thread -> element mapping, same split-K slices and fixed reduction order, same
// rope / norm / select / chunk / combine order) and only add a row dimension:
//   L1 proj  : every thread loads its weight slice ONCE and runs the m rows of x through it (weights read once);
//              the last-arriving work-group of each 128-row class runs the tails of all m rows in row order:
//              q_prep of row t at pos + t, or the raw key of row t at row(pos + t) and, when (pos + t) % 4 == 3,
//              the pooled key of group (pos + t) / 4 from its 4 raw keys: the keys of positions >= pos come from
//              the registers of this work-group (the bf16 values it just stored, identical bits), older ones from
//              the pool (rows this launch never writes).
//   L2 score : one work-item per 2 groups loads each pooled key once and scores it for every row t that sees it
//              (g < n_vis_t = (pos + t + 1) / 4: a group completed by a later row is invisible to row t, as in AR).
//   L3 select: work-group (t, wg) runs the AR rank path of row t; rows with n_vis_t > LONG_NV run the AR radix path
//              (one work-group per row, a second launch only when such a row exists).
//   L4 fa    : work-group (t, kvh, chunk) runs the AR sparse FA of row t; the split-K combine of (t, kvh) is done by
//              the last-arriving work-group of that pair (integer ticket), in fixed chunk order.
// The selected KV rows differ per row (rank order of the per-row scores), so K/V tiles are not shared across rows
// in registers: rows reuse them through L2 only. Sharing would change the chunk partition and break bit-identity.
// Deterministic run to run: fixed reduction / selection / combine order, no float atomics.
//
// Layouts as laiath_qwen4moe_idx_attn_decode, with rows: x f32 [m, 2048]; fa_q f32 [m, 16, 256]; out f32
// [m, 16, 256]; iq_w / ik_w / q_norm / k_norm / pools / block table shared. Positions pos .. pos + m - 1 must
// already have their K / V rows in k_pool / v_pool (the sparse FA of row t reads the tail cells up to pos + t).
// Scratch (caller-owned, device): f32 [IDX_ATTN_MROW_SCRATCH_FIXED_F32 + 5 * ld_s] with ld_s (floats per row of
// the scores region) a multiple of 64 and >= roundup((pos + m) / 4, 64) + 64 (Rust idx_attn_mrow_scratch);
// ctr u32 [128] zeroed ONCE at allocation (the kernels reset their tickets). One call at a time per scratch set.
// Same model limits as the AR entry; any other value, m outside 1..=5, pos + m - 1 >= MAX_POS or
// (pos + m - 1) / 64 >= n_blocks, a bad ld_s, a null or misaligned pointer returns -4 without launching.
// -1/-2/-3 SYCL / std / foreign exception.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <exception>
#include <functional>
#include <limits>
#include "ffi.h"

extern sycl::queue& get_queue();

namespace {
namespace q4im {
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
constexpr int MMAX = 5;               // rows per call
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
constexpr uint32_t S1_Y = 3584;   // + t * 768 : yv (512 B) | INV (128 B)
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
constexpr int RPT = 8;                // rows per thread sharing one register-resident x slice
constexpr int TPR = 8 / SL;           // threads per row
constexpr int RPW = RPT * 16 / TPR;   // rows per work-group of 16 threads
constexpr int PW = RPT * SL;          // partial floats per thread
constexpr int L1_WG = 640 / RPW;
constexpr int WGC = 128 / RPW;        // work-groups per 128-row class (4 q heads + k)
constexpr int YROW = 640, QROW = 512; // per-row floats of y / qp
static_assert(PW <= 16 && (PW & (PW - 1)) == 0, "PW");
static_assert((RPW == 4 || RPW == 8 || RPW == 16) && 128 % RPW == 0 && 640 % RPW == 0, "RPW");
// SLM: partials of m rows [MMAX][16 threads][PW] | ticket | pooled-key staging | per-thread rope regions
constexpr uint32_t S1_P = 0, S1_T = 2560, S1_R = 3072, S1_TOTAL = 3584 + 16 * 768;
static_assert(MMAX * 16 * PW * 4 <= (int)S1_T && S1_T + 16 <= S1_R && S1_R + 512 <= S1_Y, "S1 layout");

ESIMD_INLINE void k1(const A1& a, sycl::nd_item<1> it) {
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
    simd<float, PW> pv = 0.f;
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
    slm_block_store<float, PW>(S1_P + (uint32_t)(t * 16 + lid) * (PW * 4), pv);
  }
  barrier();
  if (lid == 0) {
#pragma unroll 1
    for (int t = 0; t < a.m; ++t) {
      const uint32_t pb = S1_P + (uint32_t)(t * 16) * (PW * 4);
      simd<float, RPW> o;
#pragma unroll
      for (int r = 0; r < RPW; ++r) {
        float s = 0.f;
#pragma unroll
        for (int p = 0; p < TPR; ++p) {
          simd<float, PW> v = slm_block_load<float, PW>(pb + ((r / RPT) * TPR + p) * (PW * 4));
#pragma unroll
          for (int kk = 0; kk < SL; ++kk) { if (p == 0 && kk == 0) s = v[(r % RPT) * SL]; else s += v[(r % RPT) * SL + kk]; }
        }
        o[r] = s;
      }
      scatter<float, RPW>(a.y + (size_t)t * YROW, simd<uint32_t, RPW>((uint32_t)(wg * RPW * 4), 4), o, UNC);
    }
  }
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
    for (int t = 0; t < a.m; ++t) {
      simd<float, 128> x = ld128(a.y + (size_t)t * YROW + cls * 128);
      const float ss = reduce<float>(x * x, std::plus<>());
      const float rinv = rsqrt_norm(ss);
      simd<float, 128> yv = x * rinv * ld128n(a.qn);
      simd<float, 8> vals; simd<uint32_t, 8> offs;
      rope8(yv, (float)(a.pos + t), lid, vals, offs);
      scatter<float, 8>(a.qp + (size_t)t * QROW + cls * 128, offs, vals);
    }
  } else {
    // ---- raw key of every row in row order (+ pooled key when (pos + t) % 4 == 3)
    simd<uint16_t, 128> bh[MMAX];   // bf16 raw keys of rows 0..t (the bits stored to the pool)
#pragma unroll
    for (int t = 0; t < MMAX; ++t) {
      if (t < a.m) {                            // WG-uniform
        const int p = a.pos + t;
        simd<float, 128> kr = ld128(a.y + (size_t)t * YROW + 512);
        bh[t] = f2bf<128>(kr);
        const uint32_t r3 = row_of(a.bt, a.fr, a.nb, p);
        if (lid == 0) block_store<uint16_t, 128>(a.pool + (size_t)r3 * ROW, bh[t]);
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
              const uint16_t* pr = a.pool + (size_t)(r3 - 3 + d) * ROW;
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
          yv.template select<64, 1>(0) = xl * rinv * block_load<float, 64>(a.kn);
          yv.template select<64, 1>(64) = xh * rinv * block_load<float, 64>(a.kn + 64);
          simd<float, 8> vals; simd<uint32_t, 8> offs;
          rope8(yv, (float)(p - 3), lid, vals, offs);
          slm_scatter<float, 8>(offs + S1_R, vals);
          barrier();                              // WG-uniform branch
          if (lid == 0) {
            simd<float, 64> o0 = slm_block_load<float, 64>(S1_R);
            simd<float, 64> o1 = slm_block_load<float, 64>(S1_R + 256);
            block_store<uint16_t, 64>(a.pool + (size_t)r3 * ROW + 128, f2bf<64>(o0));
            block_store<uint16_t, 64>(a.pool + (size_t)r3 * ROW + 192, f2bf<64>(o1));
          }
          barrier();                              // S1_R is reused by the next pooled row
        }
      }
    }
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
struct A3 { const float* sc; int32_t* sel; const int32_t* bt; int ld_s, pos, m, fr, nb, top_g, n_wg_row; };
constexpr uint32_t S3_C = 0, S3_TOTAL = 1024;
constexpr int TB = 16;   // target groups per work-group
ESIMD_INLINE bool long_row(int n_vis, int top_g) { return n_vis > top_g && n_vis > LONG_NV; }

ESIMD_INLINE void k3(const A3& a0, sycl::nd_item<1> it) {
  slm_init<S3_TOTAL>();
  const int gid = (int)it.get_group(0);
  const int row = gid / a0.n_wg_row, wg = gid % a0.n_wg_row;
  const int pos = a0.pos + row;
  const int n_vis_r = (pos + 1) >> 2;
  if (long_row(n_vis_r, a0.top_g)) return;    // WG-uniform: the radix launch serves this row
  const int n_wg3 = n_vis_r > 0 ? (n_vis_r + TB - 1) / TB : 1;
  if (wg >= n_wg3) return;                     // WG-uniform
  struct { const float* sc; int32_t* sel; const int32_t* bt; int n_vis, pos, fr, nb, top_g; } a{
      a0.sc + (size_t)row * a0.ld_s, a0.sel + (size_t)row * SELS, a0.bt, n_vis_r, pos, a0.fr, a0.nb, a0.top_g};
  const int t = (int)it.get_local_id(0);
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
  if (!long_row(nv_r, a0.top_g)) return;      // WG-uniform
  struct { const float* sc; int32_t* sel; const int32_t* bt; int n_vis, pos, fr, nb, top_g; } a{
      a0.sc + (size_t)row * a0.ld_s, a0.sel + (size_t)row * SELS, a0.bt, nv_r, pos, a0.fr, a0.nb, a0.top_g};
  const int t = (int)it.get_local_id(0);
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

ESIMD_INLINE void k4(const A4m& a0, sycl::nd_item<1> it) {
  slm_init<SLM_TOTAL>();
  const int gid = (int)it.get_group(0);
  const int row = gid / (NKV * MAXC);
  const int g = gid % (NKV * MAXC);
  // Row `row` as the AR call at pos + row: its own q / sel / out / partials and its own (row, kvh) tickets.
  const A4 a{a0.q + (size_t)row * NHEADS * HD, a0.kp, a0.vp, a0.sel + (size_t)row * SELS,
             a0.out + (size_t)row * NHEADS * HD, a0.pacc + (size_t)row * PACC_ROW, a0.pml + (size_t)row * PML_ROW,
             a0.ctr + (size_t)row * NKV * 4, a0.pos + row, a0.top_g, a0.kh};
  const int t = (int)it.get_local_id(0);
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

// ----------------------------- scratch layout (bytes) -----------------------------
// y f32 [5][640] | qp f32 [5][512] | sel i32 [5][4096] | part_acc f32 [5][16 * 33 * 256] | part_ml f32 [5][16 * 128]
// | scores f32 [5][ld_s] (to the end)
constexpr size_t O_Y = 0, O_QP = 16384, O_SEL = 32768, O_PACC = O_SEL + (size_t)MMAX * SELS * 4,
                 O_PML = O_PACC + (size_t)MMAX * PACC_ROW * 4, O_SC = O_PML + (size_t)MMAX * PML_ROW * 4;
// tickets (u32 [128]): L1 class tickets at byte cls * 16 (cls < 5); L4 (row, kvh) tickets at u32 64 + row * 8 + kvh * 4.
constexpr size_t TK_FA = 64;
static_assert(O_Y + MMAX * YROW * 4 <= O_QP && O_QP + MMAX * QROW * 4 <= O_SEL, "scratch layout");
static_assert(SELS >= 4 * TOP_G_MAX + 3 && O_SC % 64 == 0, "scratch layout");
static_assert(O_SC == 714752 * 4, "fixed scratch size must match the Rust constant IDX_ATTN_MROW_SCRATCH_FIXED_F32");
static_assert(TK_FA + MMAX * NKV * 4 <= 128, "tickets");
}  // namespace q4im

inline bool q4im_al(const void* p, uintptr_t a) { return p && (((uintptr_t)p) & (a - 1)) == 0; }
}  // namespace

extern "C" LAIATH_API
int laiath_qwen4moe_idx_attn_mrow(
    int m, const float* x, const uint16_t* iq_w, const uint16_t* ik_w, const float* q_norm, const float* k_norm,
    uint16_t* idx_pool, const int32_t* block_table, int fa_rank, int n_blocks, int page_size,
    const float* fa_q, const uint16_t* k_pool, const uint16_t* v_pool, int kv_stride, int pool_rows,
    int pos, int top_g, int n_heads, int n_kv, int hidden, int n_rot, float freq_base, float eps, float scale,
    float* out, float* scratch, int ld_s, uint32_t* ctr)
{
  using namespace q4im;
  if (!q4im_al(x, 16) || !q4im_al(iq_w, 16) || !q4im_al(ik_w, 16) || !q4im_al(q_norm, 16) || !q4im_al(k_norm, 16)
      || !q4im_al(idx_pool, 16) || !q4im_al(block_table, 16) || !q4im_al(fa_q, 16) || !q4im_al(k_pool, 64)
      || !q4im_al(v_pool, 64) || !q4im_al(out, 16) || !q4im_al(scratch, 64) || !q4im_al(ctr, 16)) return -4;
  if (m < 1 || m > MMAX) return -4;
  if (hidden != KDIM || n_heads != NHEADS || n_kv != NKV || kv_stride != KVSTRIDE || page_size != PAGE) return -4;
  if (n_rot != NROT || freq_base != FREQ || eps != EPS || scale != FA_SCALE) return -4;
  if (top_g <= 0 || top_g > TOP_G_MAX || fa_rank < 0 || n_blocks <= 0) return -4;
  if (pos < 0 || pos > MAX_POS - m || ((pos + m - 1) >> 6) >= n_blocks) return -4;
  if (pool_rows < PAGE || pool_rows > (1 << 24)) return -4;
  const int nv_last = (pos + m) >> 2;
  if (ld_s <= 0 || ld_s % 64 != 0 || ld_s < (nv_last + 63) / 64 * 64 + 64) return -4;
  try {
    auto& q = get_queue();
    char* s = (char*)scratch;
    float* sc = (float*)(s + O_SC);
    int32_t* sel = (int32_t*)(s + O_SEL);
    A1 a1{x, iq_w, ik_w, q_norm, k_norm, idx_pool, block_table, (float*)(s + O_Y), (float*)(s + O_QP), ctr,
          pos, m, fa_rank, n_blocks};
    q.submit([&](sycl::handler& h) {
      h.parallel_for(sycl::nd_range<1>((size_t)L1_WG * 16, 16),
                     [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k1(a1, it); });
    });
    A2 a2{(const float*)(s + O_QP), idx_pool, block_table, sc, ld_s, pos, m, fa_rank, n_blocks,
          1.0f / std::sqrt((float)IDX_D)};
    {
      size_t items = (size_t)(nv_last + Q4I_GPW - 1) / Q4I_GPW;
      if (items < 1) items = 1;
      items = (items + Q4I_WG2 - 1) / Q4I_WG2 * Q4I_WG2;
      q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, Q4I_WG2),
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k2(a2, it); });
      });
    }
    bool any_rank = false, any_long = false;
    for (int t = 0; t < m; ++t) {
      if (long_row((pos + t + 1) >> 2, top_g)) any_long = true; else any_rank = true;
    }
    const int n_wg_row = nv_last > 0 ? (nv_last + TB - 1) / TB : 1;
    A3 a3{sc, sel, block_table, ld_s, pos, m, fa_rank, n_blocks, top_g, n_wg_row};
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
    A4m a4{fa_q, k_pool, v_pool, sel, out, (float*)(s + O_PACC), (float*)(s + O_PML), ctr + TK_FA,
           pos, m, top_g, (uint32_t)(pool_rows - 1)};
    q.submit([&](sycl::handler& h) {
      h.parallel_for(sycl::nd_range<1>((size_t)m * NKV * MAXC * NT, NT),
                     [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k4(a4, it); });
    });
    return 0;
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe idx_attn_mrow SYCL error: %s\n", e.what());
    return -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe idx_attn_mrow error: %s\n", e.what());
    return -2;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH] qwen4moe idx_attn_mrow unknown error\n");
    return -3;
  }
}
