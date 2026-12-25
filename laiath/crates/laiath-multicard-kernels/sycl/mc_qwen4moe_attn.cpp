// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Multi-card (2xB70 TP+EP) fork of the qwen4moe decode indexer group + sparse FA kernels at their per-card TP2 FA
// shape (KDLL-2b; plan.md 18.3 K2, 18.4 "Forked kernels", OS-R2 A; DA-31, DA-33, DA-34, DA-35).
//
// Fork-by-copy source (single-card laiath-kernels TU, lines 50-916 copied at c909df022; base sha 1f5946a53, KD3 sha
// af90a5799 KD3a, the only commit on the TU between base and c909df022):
//   laiath/crates/laiath-kernels/sycl/esimd_qwen4moe_idx_attn_decode.cpp  -> laiath_mc_qwen4moe_idx_attn_decode_tp2
// Copied unchanged: every kernel body (k1 k2 k3 k3l k4, namespace q4i), constant, scratch / ticket layout and
// static_assert, the M-row generality of q4i_run (called at m = 1 here) and the argument checks. Changed, and only
// this: (1) everything sits in namespace laiath_mc so the copied lambda kernel names differ from the single-card
// image's (DA-34); (2) the queue is laiath_get_active_queue_ptr() (the card's bound execution context, else the
// single-card global queue) instead of the single-card TU-internal queue getter; (3) the shape check keeps only the
// per-card TP2 FA arm (8 q heads / 1 kv head, kv_stride 256; fa_q / out [8, 256]; the indexer is unchanged), the
// single-card (16 / 2 / 512) arm is dropped, so that shape returns -4; (4) one entry, renamed
// laiath_mc_qwen4moe_idx_attn_decode_tp2 (the m = 1 entry), exported with LAIATH_MC_API; the single-card M-row
// entry (since removed) was not forked (no TP2 caller); (5) the host fprintf error
// texts name the fork ("[LAIATH] mc qwen4moe ... tp2" / "_ep" in place of the single-card text); message text only,
// return codes unchanged. The kernels take scratch / ctr
// as caller pointers, so no exec-ctx scratch key exists here (DA-40). Scratch and ctr sizes are the source entry's
// (Rust qwen4moe_mc::idx_attn_decode_tp2_scratch).
//
// The source header follows verbatim (its shape notes name both FA shapes; this fork compiles the same kernels and
// accepts the per-card TP2 shape only).
//
// ===================== source header: esimd_qwen4moe_idx_attn_decode.cpp (c909df022) =====================
// qwen4moe decode FA-layer indexer group + sparse FA (GQA 8) + combine in FOUR launches (kernel_optimizer run
// q4m_s1p_idx_attn_decode_r1, node 7, config L1_RPT 8 / L1_SL 1). Every kernel runs at the default 128 GRF
// (the engine's AOT image never honoured a grf_size<256> property) and none spills: L4 keeps K as packed bf16
// pairs widened once per 32-dim chunk (even / odd dims; q in SLM de-interleaved to match) and loads V with 2D
// block loads (packed GRFs). Qwen4Moe only.
// Replaces, at m = 1, forward/qwen4moe_attn.rs fa_indexer_decode steps (4)-(5): the two indexer bf16 matvecs
// (laiath_bf16w_matvec_f32io_m), laiath_qwen4exp_idx_kwrite_pool_m, _idx_q_prep_m, _idx_score_m, _idx_select_m
// and laiath_qwen4moe_sparse_fa_gqa8_decode (7 calls, 8 launches when pos % 4 == 3). Prefill keeps its chain.
//   L1 proj  : indexer q/k bf16 matvecs on RNE bf16(x), f32 accumulate (split-K 8 as the matvec), then per
//              128-row class the last-arriving work-group (integer ticket) runs the tail: q_prep of indexer head
//              h (RMSNorm * q_norm, NEOX rope over dims [0,64) at pos) or kwrite (raw RNE bf16 key row at row(pos))
//              and, when pos % 4 == 3, the pooled key of group pos/4 (mean of the 4 cached bf16 raw keys, the
//              current one after rounding, x0.25 -> RMSNorm * k_norm -> rope at 4g) into row(pos) [128, 256).
//   L2 score : scores[g] = sum_h max(q_h . pooled_g, 0) / sqrt(128), g < n_vis = (pos + 1) / 4.
//   L3 select: n_vis <= top_g: identity (all groups). top_g < n_vis <= LONG_NV: exact rank of every group score
//              (integer counts, ties -> lower g first); group g of rank r < top_g writes its 4 physical KV rows to
//              sel[4r..4r+3]. n_vis > LONG_NV (cost of the rank path grows as n_vis^2): one work-group finds the
//              top_g-th largest score by a 4-pass 8-bit radix select on order-mapped keys (integer SLM histograms),
//              then writes the same set (key > T, plus the lowest-index ties key == T) in ascending g order.
//              The (pos + 1) % 4 tail cells follow at sel[4 * min(n_vis, top_g)].
//   L4 fa    : GQA-8 sparse FA over the selected physical rows (2D block K loads, V co-issued) + split-K
//              combine by the last-arriving work-group of each kv head (integer ticket, fixed chunk order).
// Deterministic run to run: fixed reduction / selection / combine order, no float atomics.
//
// M-row form (K-M8, MTP verify): the same four launches for m <= M_MAX rows at
// positions pos0 .. pos0 + m - 1 (x, fa_q, out row-major [m, ..]); the m = 1 entry is this form at m = 1 (one code
// path, the per-row op sequence unchanged). Row r is bit-equal to the m = 1 call at pos0 + r made after the calls
// at pos0 .. pos0 + r - 1: L1 reads the indexer weights once and runs the per-row projection body for every row,
// then the tails of every row (raw keys first, a pooled key's in-batch raw keys re-derived from the same y bits
// instead of read back from idx_pool, so no row reads a pool row this launch writes); L2 reads each pooled key once
// for all rows, each row scoring only its own n_vis; L3 / L4 run one row per work-group set with per-row scratch
// and tickets. A row reads only KV / index rows of positions <= its own (the later rows' K / V written by the
// M-row glue are masked exactly as stale rows are in decode). Scratch: m row blocks of the m = 1 layout
// (stride idx_attn_decode_scratch(max_ctx)); the L1 tickets are shared, L4 tickets per (row, kv head).
//
// Layouts: x f32 [2048]; iq_w bf16 [512, 2048], ik_w bf16 [128, 2048] (GGUF BF16 rows); q_norm / k_norm f32
// [128]; idx_pool paged bf16 rows of 256 ([0,128) raw key, [128,256) pooled key in row 4g+3), written in place
// at row(pos) only; k_pool / v_pool paged bf16, row stride kv_stride (= 512) elements, kv head h at h*256,
// pool_rows rows in the buffer; row(p) = (fa_rank * n_blocks + bt[p / 64]) * 64 + p % 64; fa_q f32 [16, 256];
// out f32 [16, 256].
// Scratch (caller-owned, device): scratch f32 [SCRATCH_FIXED_F32 + roundup(max_ctx / 4, 64) + 64] for every
// pos < max_ctx (Rust idx_attn_decode_scratch(max_ctx); the scores region at its end scales with the context,
// no zeroing needed); ctr u32 [IDX_ATTN_DECODE_CTR_U32] zeroed ONCE at allocation (the kernels reset their
// tickets after each call). One call at a time per scratch set (in-order queue).
// Only hidden 2048, 16 q heads / 2 kv heads with kv_stride 512 (single card) or 8 q heads / 1 kv head with kv_stride
// 256 (per-card TP2, KD3: fa_q / out [8, 256]; the indexer is unchanged), page 64, top_g in 1..=512, n_rot 64,
// freq_base 1e7, eps 1e-6, scale 1/16, pos < MAX_POS (2^20) with pos / 64 < n_blocks, pool_rows in 64..=2^24;
// any other value, a null pointer or a misaligned pointer (64 B: k_pool, v_pool; 16 B: the rest) returns -4 without
// launching. -1/-2/-3 SYCL / std / foreign exception.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <exception>
#include <functional>
#include <limits>
#include "mc_api.h"

// laiath_kernels (gpu_runtime_int4.cpp): the queue of the bound execution context of the calling thread, else the
// single-card global queue. Resolved through laiath_kernels' import library / .so.
extern "C" void* laiath_get_active_queue_ptr(void);

namespace laiath_mc {
static inline sycl::queue& mc_queue() { return *static_cast<sycl::queue*>(laiath_get_active_queue_ptr()); }
}  // namespace laiath_mc

namespace laiath_mc {
namespace {
namespace q4i {
using namespace sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;

// ---- model constants (checked by the entry) ---------------------------------
constexpr int PAGE = 64, NKV = 2, KVSTRIDE = 512, NROT = 64, NHEADS = 16, TOP_G_MAX = 512;
constexpr float FA_SCALE = 0.0625f, FREQ = 1e7f, EPS = 1e-6f;
constexpr int KDIM = 2048, IDX_D = 128, IDX_H = 4, ROW = 256, HD = 256;
constexpr int MAX_POS = 1 << 20;   // model context_length; the scores region is sized by the caller's max_ctx
constexpr int M_MAX = 5;           // verify rows per call (MTP K <= 4 drafts + 1)
constexpr int Q4I_GPW = 2;
constexpr int Q4I_WG2 = 8;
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
constexpr uint32_t S1_Y = 3200;   // + t * 768 : yv (512 B) | INV (128 B); after S1_P / S1_T / S1_R (see k1)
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
  uint16_t* pool; const int32_t* bt; float* y; float* qp; uint32_t* tk; int pos, fr, nb;
  int m; size_t rs;   // rows, row-block stride of the scratch in floats (y / qp of row r at + r * rs)
};
constexpr int SL = 1;                 // split-K slices (of 8, 256 elements each) handled per thread
constexpr int RPT = 8;                // rows per thread sharing one register-resident x slice
constexpr int TPR = 8 / SL;           // threads per row
constexpr int RPW = RPT * 16 / TPR;   // rows per work-group of 16 threads
constexpr int PW = RPT * SL;          // partial floats per thread
constexpr int L1_WG = 640 / RPW;
constexpr int WGC = 128 / RPW;        // work-groups per 128-row class (4 q heads + k)
static_assert(PW <= 16 && (PW & (PW - 1)) == 0, "PW");
static_assert((RPW == 4 || RPW == 8 || RPW == 16) && 128 % RPW == 0 && 640 % RPW == 0, "RPW");
// SLM: partials of M_MAX rows | ticket | pooled-key rope out (128 f32) | per-thread rope regions (S1_Y)
constexpr uint32_t S1_P = 0, S1_T = M_MAX * 16 * PW * 4, S1_R = S1_T + 64, S1_TOTAL = S1_Y + 16 * 768;
static_assert(S1_R + 512 <= S1_Y && S1_Y % 64 == 0 && S1_TOTAL <= 65536, "S1 layout");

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
  // The weights stay register-resident; every activation row runs the m = 1 body on them.
#pragma unroll 1
  for (int mr = 0; mr < a.m; ++mr) {
    const float* xp = a.x + (size_t)mr * KDIM + pq * (SL * 256);
    simd<float, 64> xv[SL * 4];
#pragma unroll
    for (int c = 0; c < SL * 4; ++c) xv[c] = block_load<float, 64>(xp + c * 64);
#pragma unroll
    for (int c = 0; c < SL * 4; ++c) xv[c] = bf_round<64>(xv[c]);
    simd<float, PW> pv = 0.f;
#pragma unroll
    for (int r = 0; r < RPT; ++r) {
#pragma unroll
      for (int kk = 0; kk < SL; ++kk) {          // split-K slice g = SL*pq + kk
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
    slm_block_store<float, PW>(S1_P + (uint32_t)(mr * 16 + lid) * (PW * 4), pv);
  }
  barrier();
  if (lid == 0) {
#pragma unroll 1
    for (int mr = 0; mr < a.m; ++mr) {
      const uint32_t pb = S1_P + (uint32_t)(mr * 16) * (PW * 4);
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
      scatter<float, RPW>(a.y + (size_t)mr * a.rs, simd<uint32_t, RPW>((uint32_t)(wg * RPW * 4), 4), o, UNC);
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
    // ---- q_prep of indexer head cls, every row
#pragma unroll 1
    for (int mr = 0; mr < a.m; ++mr) {
      simd<float, 128> x = ld128(a.y + (size_t)mr * a.rs + cls * 128);
      const float ss = reduce<float>(x * x, std::plus<>());
      const float rinv = rsqrt_norm(ss);
      simd<float, 128> yv = x * rinv * ld128n(a.qn);
      simd<float, 8> vals; simd<uint32_t, 8> offs;
      rope8(yv, (float)(a.pos + mr), lid, vals, offs);
      scatter<float, 8>(a.qp + (size_t)mr * a.rs + cls * 128, offs, vals);
      barrier();                                // WG-uniform: the next row's rope8 reuses the SLM regions
    }
  } else {
    // ---- kwrite of every row (+ pooled key when pos%4 == 3)
#pragma unroll 1
    for (int mr = 0; mr < a.m; ++mr) {
      const int pos = a.pos + mr;
      simd<float, 128> kr = ld128(a.y + (size_t)mr * a.rs + 512);
      simd<uint16_t, 128> b3 = f2bf<128>(kr);
      const uint32_t r3 = row_of(a.bt, a.fr, a.nb, pos);
      if (lid == 0) block_store<uint16_t, 128>(a.pool + (size_t)r3 * ROW, b3);
      if ((pos & 3) == 3) {
        // pooled key, processed in two 64-dim halves (rows 4g..4g+3 are consecutive physical rows of one page).
        // A raw key of this batch (position >= a.pos) is f2bf of its own y row, the bits its row just wrote to
        // the pool; earlier positions are read from the pool (written by earlier calls).
        simd<uint16_t, 128> kk[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          const int pj = pos - 3 + j;
          if (pj >= a.pos) {
            kk[j] = f2bf<128>(ld128(a.y + (size_t)(pj - a.pos) * a.rs + 512));
          } else {
            const uint16_t* pp = a.pool + (size_t)(r3 - 3 + j) * ROW;
            kk[j].template select<64, 1>(0) = block_load<uint16_t, 64>(pp);
            kk[j].template select<64, 1>(64) = block_load<uint16_t, 64>(pp + 64);
          }
        }
        simd<float, 64> xl, xh;
        xl = bf2f<64>(simd<uint16_t, 64>(kk[0].template select<64, 1>(0)));
        xl += bf2f<64>(simd<uint16_t, 64>(kk[1].template select<64, 1>(0)));
        xl += bf2f<64>(simd<uint16_t, 64>(kk[2].template select<64, 1>(0)));
        xl += bf2f<64>(b3.template select<64, 1>(0));
        xh = bf2f<64>(simd<uint16_t, 64>(kk[0].template select<64, 1>(64)));
        xh += bf2f<64>(simd<uint16_t, 64>(kk[1].template select<64, 1>(64)));
        xh += bf2f<64>(simd<uint16_t, 64>(kk[2].template select<64, 1>(64)));
        xh += bf2f<64>(b3.template select<64, 1>(64));
        xl *= 0.25f; xh *= 0.25f;
        const float ss = reduce<float>(xl * xl, std::plus<>()) + reduce<float>(xh * xh, std::plus<>());
        const float rinv = rsqrt_norm(ss);
        simd<float, 128> yv;
        yv.template select<64, 1>(0) = xl * rinv * block_load<float, 64>(a.kn);
        yv.template select<64, 1>(64) = xh * rinv * block_load<float, 64>(a.kn + 64);
        simd<float, 8> vals; simd<uint32_t, 8> offs;
        rope8(yv, (float)(pos - 3), lid, vals, offs);
        slm_scatter<float, 8>(offs + S1_R, vals);
        barrier();                              // WG-uniform branch
        if (lid == 0) {
          simd<float, 64> o0 = slm_block_load<float, 64>(S1_R);
          simd<float, 64> o1 = slm_block_load<float, 64>(S1_R + 256);
          block_store<uint16_t, 64>(a.pool + (size_t)r3 * ROW + 128, f2bf<64>(o0));
          block_store<uint16_t, 64>(a.pool + (size_t)r3 * ROW + 192, f2bf<64>(o1));
        }
      }
      barrier();                                // WG-uniform: S1_R / rope regions free for the next row
    }
  }
}

// ================================ L2: scores ====================================
// n_vis = groups visible to the LAST row; each pooled key is loaded once and scored for every row r that sees it
// (g < n_vis of row r = (pos0 + r + 1) / 4), into that row's scores (scores + r * rs).
struct A2 { const float* qp; const uint16_t* pool; const int32_t* bt; float* scores; int n_vis, fr, nb; float sc;
            int pos, m; size_t rs; };
ESIMD_INLINE void k2(const A2& a, sycl::nd_item<1> it) {
  const int idx = (int)it.get_global_id(0);
  const int g0 = idx * Q4I_GPW;
  if (g0 >= a.n_vis) return;
  simd<uint16_t, 128> kr[Q4I_GPW];
#pragma unroll
  for (int i = 0; i < Q4I_GPW; ++i) {
    const int g = (g0 + i) < a.n_vis ? g0 + i : g0;
    kr[i] = block_load<uint16_t, 128>(a.pool + (size_t)row_of(a.bt, a.fr, a.nb, g * 4 + 3) * ROW + 128);
  }
#pragma unroll 1
  for (int mr = 0; mr < a.m; ++mr) {
    const int nv = (a.pos + mr + 1) >> 2;
    if (g0 >= nv) continue;
    const float* qp = a.qp + (size_t)mr * a.rs;
    float* scores = a.scores + (size_t)mr * a.rs;
    simd<float, 512> Q;
#pragma unroll
    for (int i = 0; i < 8; ++i) Q.template select<64, 1>(64 * i) = block_load<float, 64>(qp + 64 * i);
#pragma unroll
    for (int i = 0; i < Q4I_GPW; ++i) {
      if (g0 + i < nv) {
        simd<float, 128> k = bf2f<128>(kr[i]);
        float s = 0.f;
#pragma unroll
        for (int h = 0; h < IDX_H; ++h) {
          simd<float, 128> pr = Q.template select<128, 1>(h * 128) * k;
          const float d = reduce<float>(pr, std::plus<>());
          s += d > 0.0f ? d : 0.0f;
        }
        scores[g0 + i] = s * a.sc;
      }
    }
  }
}

// ============================ L3: exact rank + list ============================
// Selected groups are written in RANK order: group g with rank r < top_g writes its cells to sel[4r..4r+3]
// (ranks are a total order, so the list is unique and deterministic). n_vis <= top_g: identity list.
// Tail cells written by work-group 0.
// M rows: the launch covers m rows x nwg work-groups; a3_row gives row r its own scores / sel (+ r * rs), pos and
// n_vis, then the m = 1 body runs on that view. rs = 0 when m == 1.
struct A3 { const float* sc; int32_t* sel; const int32_t* bt; int n_vis, pos, fr, nb, top_g; int m, nwg; size_t rs; };
constexpr uint32_t S3_C = 0, S3_TOTAL = 1024;
constexpr int TB = 16;   // target groups per work-group

ESIMD_INLINE void k3_row(const A3& a, int wg, int t) {
  const int g0 = wg * TB;
  simd<uint32_t, TB> gv = simd<uint32_t, TB>(0, 1) + (uint32_t)g0;
  simd_mask<TB> valid = gv < (uint32_t)a.n_vis;
  // physical KV row of the first cell of each group (the 4 cells of a group share one page and are
  // consecutive rows), resolved once here so L4 needs no block_table hop.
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

// ---- L3 long path (n_vis > LONG_NV): ONE work-group of LT threads. Thread t owns the contiguous group range
// [t * span, min(n_vis, (t + 1) * span)), span a multiple of 32 (reads past n_vis stay inside the scores region,
// which the caller sizes as roundup(max_ctx / 4, 64) + 64 floats, and are masked).
// Keys: float bits order-mapped to u32 (-0 -> +0 first, so float equality == key equality; the scores are never
// NaN: each is a sum of max(d, 0) terms). Radix select, MSB digit first: per pass every thread counts the digit of
// its keys that match the prefix so far into its OWN 256-bin SLM histogram (SLM integer atomics; no inter-thread
// contention), the 32 histograms are summed bin-parallel, thread 0 scans from the top bin and keeps (prefix,
// need). After 4 passes T is the top_g-th largest key and need (>= 1) the number of keys == T to take (lowest g
// first). Then per-thread counts of > T / == T, an exclusive scan over threads, and the ordered write.
constexpr int LONG_NV = 4096;   // measured crossover on the B70: rank 45.1 vs radix 47.3 us at n_vis 4095, 56.0 vs 48.9 at 5119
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
ESIMD_INLINE void k3l_row(const A3& a, int t) {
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

// ---- L3 row dispatch: rows whose select takes the other path (rank vs radix) return at once (WG-uniform).
ESIMD_INLINE bool l3_long(int n_vis, int top_g) { return n_vis > top_g && n_vis > LONG_NV; }
ESIMD_INLINE A3 a3_row(const A3& a, int mr) {
  A3 r = a;
  r.pos = a.pos + mr;
  r.n_vis = (r.pos + 1) >> 2;
  r.sc = a.sc + (size_t)mr * a.rs;
  r.sel = a.sel + (size_t)mr * a.rs;
  return r;
}
ESIMD_INLINE void k3(const A3& a, sycl::nd_item<1> it) {
  slm_init<S3_TOTAL>();
  const int gid = (int)it.get_group(0);
  const int t = (int)it.get_local_id(0);
  const int mr = gid / a.nwg, wg = gid - mr * a.nwg;
  const A3 r = a3_row(a, mr);
  if (l3_long(r.n_vis, r.top_g)) return;
  const int nw = r.n_vis > 0 ? (r.n_vis + TB - 1) / TB : 1;
  if (wg >= nw) return;                         // this row needs fewer work-groups than the last row
  k3_row(r, wg, t);
}
ESIMD_INLINE void k3l(const A3& a, sycl::nd_item<1> it) {
  slm_init<S3L_TOTAL>();
  const A3 r = a3_row(a, (int)it.get_group(0));
  if (!l3_long(r.n_vis, r.top_g)) return;
  k3l_row(r, (int)it.get_local_id(0));
}

// ============================ L4: sparse FA GQA8 + combine ========================
// K: 2D block loads (32 dims x 4 rows, 8 loads); V: 2D block loads (16 dims x 4 rows, 16 loads) co-issued with K.
constexpr int CH = 64, NT = 16, GQA = 8, MAXC = 33;
constexpr uint32_t SLM_Q = 0, SLM_S = 8192, SLM_T = 8192 + 2048, SLM_TOTAL = 8192 + 2048 + 64;
struct A4 {
  const float* q; const uint16_t* kp; const uint16_t* vp; const int32_t* sel;
  float* out; float* pacc; float* pml; uint32_t* ctr; int pos, top_g; uint32_t kh;
  size_t rs;   // scratch row-block stride in floats (sel / pacc / pml of row r at + r * rs); 0 when m == 1
  int nkv, kvs;   // kv heads (n_heads = 8 nkv) and KV pool row stride in elements (KD3: 2 / 512 single card,
                  // 1 / 256 per-card TP2); index math only, the per-head arithmetic does not depend on them
};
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
ESIMD_INLINE void k4_row(const A4& a, int g, int t) {
  const int kvh = g % a.nkv, c = g / a.nkv;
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
    simd<uint16_t, 128> kr2 = esx::load_2d<uint16_t, 32, 4, 1>(a.kp, a.kvs * 2 - 1, a.kh, a.kvs * 2 - 1,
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
        a.vp, a.kvs * 2 - 1, a.kh, a.kvs * 2 - 1, (int)(kvoff + 16 * t), (int)rv[r]);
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

// Row r of an M-row launch: work-groups [r * NKV * MAXC, (r + 1) * NKV * MAXC), its own q / out rows, scratch row
// block and L4 tickets (TK_FA + r * NKV * 4 u32).
ESIMD_INLINE void k4(const A4& a, sycl::nd_item<1> it) {
  slm_init<SLM_TOTAL>();
  const int gid = (int)it.get_group(0);
  const int mr = gid / (a.nkv * MAXC);
  A4 r = a;
  r.q = a.q + (size_t)mr * GQA * a.nkv * HD;
  r.out = a.out + (size_t)mr * GQA * a.nkv * HD;
  r.sel = a.sel + (size_t)mr * a.rs;
  r.pacc = a.pacc + (size_t)mr * a.rs;
  r.pml = a.pml + (size_t)mr * a.rs;
  r.ctr = a.ctr + (size_t)mr * a.nkv * 4;
  r.pos = a.pos + mr;
  k4_row(r, gid - mr * a.nkv * MAXC, (int)it.get_local_id(0));
}

// ----------------------------- scratch layout (bytes) -----------------------------
// y f32 [640] | q (prepped) f32 [512] | sel i32 [4096] (4 * 512 + 3 used) | (gap) |
// part_acc f32 [16 * 33 * 256] | part_ml f32 [16 * 128] | scores f32 [roundup(max_ctx / 4, 64) + 64] (to the end)
constexpr size_t O_Y = 0, O_QP = 4096, O_SEL = 8192, O_PACC = 32768, O_PML = 32768 + 540672,
                 O_SC = O_PML + 8192;
// ticket layout (u32 [128], Rust IDX_ATTN_DECODE_CTR_U32): L1 class tickets at byte cls * 16 (cls < 5); L4 kv-head
// tickets at byte 256 + kvh * 16. O_SC / 4 == Rust IDX_ATTN_DECODE_SCRATCH_FIXED_F32 (145408).
constexpr size_t TK_FA = 64;   // in u32 elements (256 B)
static_assert(O_SC == 145408 * 4, "fixed scratch size must match the Rust constant");
static_assert(O_SEL + (4 * TOP_G_MAX + 3) * 4 <= O_PACC && O_SC % 64 == 0, "scratch layout");
static_assert(MAX_POS / 4 <= (1 << 30) / 4, "scores index range");
// L4 tickets of M_MAX rows (16 B each, NKV per row) after TK_FA inside the Rust IDX_ATTN_DECODE_CTR_U32 (128) u32.
static_assert(TK_FA + M_MAX * NKV * 4 <= 128, "L4 tickets of M_MAX rows exceed the ctr buffer");
static_assert(M_MAX >= 1 && M_MAX * 16 * PW * 4 + 64 + 512 <= S1_Y, "L1 SLM partials of M_MAX rows");
}  // namespace q4i

inline bool q4i_al(const void* p, uintptr_t a) { return p && (((uintptr_t)p) & (a - 1)) == 0; }

// The four launches for m rows at pos0 .. pos0 + m - 1; rs = scratch row-block stride in floats (unused at m == 1).
int q4i_run(const float* x, const uint16_t* iq_w, const uint16_t* ik_w, const float* q_norm, const float* k_norm,
            uint16_t* idx_pool, const int32_t* block_table, int fa_rank, int n_blocks, int page_size,
            const float* fa_q, const uint16_t* k_pool, const uint16_t* v_pool, int kv_stride, int pool_rows,
            int pos, int top_g, int n_heads, int n_kv, int hidden, int n_rot, float freq_base, float eps,
            float scale, float* out, float* scratch, uint32_t* ctr, int m, size_t rs)
{
  using namespace q4i;
  if (!q4i_al(x, 16) || !q4i_al(iq_w, 16) || !q4i_al(ik_w, 16) || !q4i_al(q_norm, 16) || !q4i_al(k_norm, 16)
      || !q4i_al(idx_pool, 16) || !q4i_al(block_table, 16) || !q4i_al(fa_q, 16) || !q4i_al(k_pool, 64)
      || !q4i_al(v_pool, 64) || !q4i_al(out, 16) || !q4i_al(scratch, 16) || !q4i_al(ctr, 16)) return -4;
  // Per-card TP2 FA heads only (8 q / 1 kv, kv_stride 256); the indexer (IDX_H heads, replicated) is the single-card
  // one. The single-card (16 q / 2 kv, stride 512) heads are the base entry's, never this fork's. Every other value: -4.
  const bool fa_tp2 = n_heads == NHEADS / 2 && n_kv == NKV / 2 && kv_stride == KVSTRIDE / 2;
  if (hidden != KDIM || !fa_tp2 || page_size != PAGE) return -4;
  if (n_rot != NROT || freq_base != FREQ || eps != EPS || scale != FA_SCALE) return -4;
  if (top_g <= 0 || top_g > TOP_G_MAX || fa_rank < 0 || n_blocks <= 0) return -4;
  if (m < 1 || m > M_MAX) return -4;
  const int pos_last = pos + m - 1;   // pos < MAX_POS - M_MAX checked first: no overflow
  if (pos < 0 || pos >= MAX_POS || pos_last >= MAX_POS || (pos_last >> 6) >= n_blocks) return -4;
  if (pool_rows < PAGE || pool_rows > (1 << 24)) return -4;
  try {
    auto& q = laiath_mc::mc_queue();
    char* s = (char*)scratch;
    const int n_vis_first = (pos + 1) >> 2;
    const int n_vis = (pos_last + 1) >> 2;   // the last row sees the most groups
    A1 a1{x, iq_w, ik_w, q_norm, k_norm, idx_pool, block_table, (float*)(s + O_Y), (float*)(s + O_QP), ctr,
          pos, fa_rank, n_blocks, m, rs};
    q.submit([&](sycl::handler& h) {
      h.parallel_for(sycl::nd_range<1>((size_t)L1_WG * 16, 16),
                     [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k1(a1, it); });
    });
    A2 a2{(const float*)(s + O_QP), idx_pool, block_table, (float*)(s + O_SC), n_vis, fa_rank, n_blocks,
          1.0f / std::sqrt((float)IDX_D), pos, m, rs};
    {
      size_t items = (size_t)(n_vis + Q4I_GPW - 1) / Q4I_GPW;
      if (items < 1) items = 1;
      items = (items + Q4I_WG2 - 1) / Q4I_WG2 * Q4I_WG2;
      q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, Q4I_WG2),
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k2(a2, it); });
      });
    }
    // Rows on the radix path are a suffix (n_vis grows with the row): the rank / identity launch runs when the first
    // row is not on it, the radix launch when the last row is; each row's work-groups act only on their own path.
    const int nwg = n_vis > 0 ? (n_vis + TB - 1) / TB : 1;
    A3 a3{(const float*)(s + O_SC), (int32_t*)(s + O_SEL), block_table, n_vis, pos, fa_rank, n_blocks, top_g,
          m, nwg, rs};
    if (l3_long(n_vis, top_g)) {
      q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)m * LT, LT),
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k3l(a3, it); });
      });
    }
    if (!l3_long(n_vis_first, top_g)) {
      q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)m * nwg * 16, 16),
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k3(a3, it); });
      });
    }
    A4 a4{fa_q, k_pool, v_pool, (const int32_t*)(s + O_SEL), out, (float*)(s + O_PACC), (float*)(s + O_PML),
          ctr + TK_FA, pos, top_g, (uint32_t)(pool_rows - 1), rs, n_kv, kv_stride};
    q.submit([&](sycl::handler& h) {
      h.parallel_for(sycl::nd_range<1>((size_t)m * n_kv * MAXC * NT, NT),
                     [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k4(a4, it); });
    });
    return 0;
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH] mc qwen4moe idx_attn_decode tp2 SYCL error: %s\n", e.what());
    return -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH] mc qwen4moe idx_attn_decode tp2 error: %s\n", e.what());
    return -2;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH] mc qwen4moe idx_attn_decode tp2 unknown error\n");
    return -3;
  }
}
}  // namespace
}  // namespace laiath_mc

// Reuse rejected (DA-35): the single-card entry laiath_qwen4moe_idx_attn_decode was considered; it cannot carry the
// TP2 instance because the decoupling requirement (plan 18.3 K2) forbids TP2 / EP arms in single-card TUs. Copied
// from esimd_qwen4moe_idx_attn_decode.cpp:918-929 at c909df022; same contract as that entry at the TP2 FA shape only
// (n_heads 8, n_kv 1, kv_stride 256; fa_q / out f32 [8, 256]).
extern "C" LAIATH_MC_API
int laiath_mc_qwen4moe_idx_attn_decode_tp2(
    const float* x, const uint16_t* iq_w, const uint16_t* ik_w, const float* q_norm, const float* k_norm,
    uint16_t* idx_pool, const int32_t* block_table, int fa_rank, int n_blocks, int page_size,
    const float* fa_q, const uint16_t* k_pool, const uint16_t* v_pool, int kv_stride, int pool_rows,
    int pos, int top_g, int n_heads, int n_kv, int hidden, int n_rot, float freq_base, float eps, float scale,
    float* out, float* scratch, uint32_t* ctr)
{
  return laiath_mc::q4i_run(x, iq_w, ik_w, q_norm, k_norm, idx_pool, block_table, fa_rank, n_blocks, page_size, fa_q,
                            k_pool, v_pool, kv_stride, pool_rows, pos, top_g, n_heads, n_kv, hidden, n_rot, freq_base,
                            eps, scale, out, scratch, ctr, 1, 0);
}
