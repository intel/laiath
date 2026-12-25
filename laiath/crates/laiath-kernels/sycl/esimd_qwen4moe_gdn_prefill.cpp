// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe prefill GDN mixer core (conv1d+SiLU .. RMSNorm*sigmoid(z)) in ONE launch (+ a tiny conv-history
// writeback launch), chunked delta rule (WY form) on XMX. Qwen4Moe only (n_qk 16, n_v 32, s_k = s_v 128, conv
// kernel 4); new symbol only. Replaces, at m > 1, the f32 chain of layers/gdn.rs gdn_forward after the input
// projections: esimd_transpose_seq_chfirst_f32 -> conv1d_depthwise_with_state -> esimd_silu ->
// esimd_qkv_split_expand_seq_v2 -> gdn_gate -> esimd_sigmoid(beta) -> esimd_gated_delta_net (sequential) ->
// esimd_rms_norm -> sigmoid(z) -> esimd_mul, and (out_bf16) the f32->bf16 input staging of ssm_out.
//
// Math (per v-head h, qk head h % 16, per token t; identical to the chain):
//   conv[c] = silu(sum_k w[c][k] x[t-3+k][c]) (x[<0] = conv_state history), q, k L2-normalised (+1e-12),
//   q *= 1/sqrt(128); g = ssm_a[h] * softplus(alpha + dt_bias) (x > 20: x); b = sigmoid(beta);
//   S = e^g S; S += b (v - S k) k^T; o = S q;  y = o rsqrt(mean(o^2) + 1e-6) ssm_norm sigmoid(z).
// Chunked form (C = 16 tokens, gc = in-chunk cumsum of g; all exponentials are of non-positive differences):
//   A[i][j] = b_i e^{gc_i-gc_j} k_i.k_j (j<i), (I+A) [W|U] = [b e^gc K | b V] (forward substitution, f32),
//   D = U - W S^T, O = (e^gc Q) S^T + P D with P[i][j] = e^{gc_i-gc_j} q_i.k_j (j<=i),
//   S <- e^{gc_15} S + D^T (e^{gc_15-gc} K).
// Numerics: every op outside the four state products is f32 on XVE (conv, SiLU, norms, gates, A, P, the
// triangular solve, the state decay and update accumulation). The products S W^T, S Qg^T, D^T P^T, D^T Kd run
// on XMX as 3 bf16 DPAS each (x = hi + lo with hi = RNE_bf16(x), lo = RNE_bf16(x - hi); hi*hi + hi*lo + lo*hi,
// f32 accumulate) = ~2^-16 relative per product, i.e. f32-level: state / output rel. error ~4e-6 vs an f64
// reference (the sequential f32 chain: ~2.5e-7). The recurrent state stays f32 in SLM for the whole call.
// Out: out_f32 = y (f32) and/or out_bf16 = RNE_bf16(y) (bit-identical to the GEMM's f32->bf16 staging).
// Fixed reduction orders, no atomics: deterministic run to run.
//
// v2 (q4m_gdn_pf2, default; LAIATH_GDN_PF_V2=0 -> v1 below): the same math as a chunk pipeline in 64-thread
// work-groups; see its own comment.
//
// v1 launch: 32 work-groups (one per v-head) x 32 threads, 128 GRF, 128 KB SLM (1 WG per Xe-core). Thread pairs
// (2k, 2k+1) hold one "main" (state rows 8k..8k+7: A/P rows, W/U columns, the XMX consumer) and one "helper"
// (conv of the next chunk, epilogue of the previous one, B-operand pieces), 3 barriers per chunk.
//
// Layouts: qkv f32 [T][8192] = [Q 16x128 | K 16x128 | V 32x128] (raw projection, pre-conv); alpha, beta f32
// [T][32]; z f32 [T][4096]; conv_w f32 [8192][4]; conv_state f32 [8192][3] (history t-3..t-1, in/out, or null
// = zero history, no writeback); ssm_a, dt_bias f32 [32]; ssm_norm f32 [128]; state f32 [32][128][128] (S[h][v][k],
// in place); out_bf16 u16 [T][4096] and/or out_f32 f32 [T][4096].
// Only n_qk 16, n_v 32, s_k 128, 1 <= T < 131072; other shapes, null required pointers, no output, or a
// misaligned pointer (16 B) return -4 without launching. -1/-2/-3 SYCL / std / foreign exception.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include "ffi.h"

extern sycl::queue& get_queue();

namespace q4m_gdn_pf {
using namespace sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;
using CHT = xesimd::cache_hint;
using DS = xesimd::lsc_data_size;

constexpr int NV = 32, NQK = 16, SK = 128, QKV = 8192, VD = 4096, C = 16, NT = 32;
constexpr float QSCALE = 0.08838834764831845f;  // 1/sqrt(128)

constexpr uint32_t RB = 512;               // bytes per 8-channel x 16-token block of Q/K/V/O
constexpr uint32_t OFF_S = 0;               // f32 state tiles [16 thr][8 kt][8 r][16 c]      65536
constexpr uint32_t OFF_Q = 65536;           // f32 channel-major [128 ch][16 tok]             8192
constexpr uint32_t OFF_K = OFF_Q + 16 * RB;
constexpr uint32_t OFF_V = OFF_K + 16 * RB;
constexpr uint32_t OFF_WB = OFF_V + 16 * RB;  // -W^T VNNI tiles [8 kt][hi 256 | lo 256] u16   8192
constexpr uint32_t OFF_QB = OFF_WB + 8192;  // Qg^T
constexpr uint32_t OFF_KB = OFF_QB + 8192;  // Kd  [8 nt][hi | lo]
constexpr uint32_t OFF_PB = OFF_KB + 8192;  // P^T [hi | lo]                                  1024
constexpr uint32_t OFF_A = OFF_PB + 1024;   // A f32 [16][16]
constexpr uint32_t OFF_PF = OFF_A + 1024;   // P f32 [16][16]
constexpr uint32_t OFF_NS = OFF_PF + 1024;  // sum-of-squares partials q [16 thr][16 tok], k   2048
constexpr uint32_t OFF_G = OFF_NS + 2048;   // g[16], beta[16]                                128
constexpr uint32_t OFF_O = OFF_G + 128;     // O f32 channel-major [128 dv][16 tok]           8192
constexpr uint32_t SLM_BYTES = OFF_O + 16 * RB;
static_assert(SLM_BYTES <= 131072, "SLM");

struct Params {
  const float* qkv;         // [T][8192] raw projection (pre-conv)
  const float* alpha;       // [T][32]
  const float* beta;        // [T][32]
  const float* z;           // [T][4096]
  const float* conv_w;      // [8192][4]
  const float* conv_state;  // [8192][3] history or nullptr (zeros)
  const float* ssm_a;       // [32]
  const float* dt_bias;     // [32]
  const float* ssm_norm;    // [128]
  float* state;             // [32][128][128] in/out
  uint16_t* out_bf16;       // [T][4096] or nullptr
  float* out_f32;           // [T][4096] or nullptr
  int T;
};

// RNE split x = hi + lo (+ 2^-16 |x|), both bf16 bit patterns.
template <int N>
ESIMD_INLINE void split2(simd<float, N> x, simd<uint16_t, N>& hi, simd<uint16_t, N>& lo) {
  simd<uint32_t, N> u = x.template bit_cast_view<uint32_t>();
  simd<uint32_t, N> hu = (u + ((u >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u;
  simd<float, N> l = x - hu.template bit_cast_view<float>();
  simd<uint32_t, N> lu = l.template bit_cast_view<uint32_t>();
  lu = lu + ((lu >> 16) & 1u) + 0x7FFFu;
  hi = hu.template bit_cast_view<uint16_t>().template select<N, 2>(1);
  lo = lu.template bit_cast_view<uint16_t>().template select<N, 2>(1);
}

template <int N>
ESIMD_INLINE simd<uint16_t, N> rne_bf16(simd<float, N> x) {
  simd<uint32_t, N> u = x.template bit_cast_view<uint32_t>();
  u = u + ((u >> 16) & 1u) + 0x7FFFu;
  return u.template bit_cast_view<uint16_t>().template select<N, 2>(1);
}

ESIMD_INLINE simd<float, 128> mma(simd<float, 128> acc, simd<uint16_t, 256> b, simd<uint16_t, 128> a) {
  simd<bf16, 256> bb = b.template bit_cast_view<bf16>();
  simd<bf16, 128> aa = a.template bit_cast_view<bf16>();
  return xmx::dpas<8, 8, float, float, bf16, bf16>(acc, bb, aa);
}
ESIMD_INLINE simd<float, 128> mma0(simd<uint16_t, 256> b, simd<uint16_t, 128> a) {
  simd<bf16, 256> bb = b.template bit_cast_view<bf16>();
  simd<bf16, 128> aa = a.template bit_cast_view<bf16>();
  return xmx::dpas<8, 8, float, bf16, bf16>(bb, aa);
}

ESIMD_INLINE simd<float, 128> ld128(const float* p) { return block_load<float, 128>(p); }


// B-operand piece helper: rows 2*kp+e of an [8][16] f32 block -> u16 VNNI piece [kp 4][16][2] (hi, lo)
ESIMD_INLINE void vnni_piece(simd<float, 128> m, uint32_t off) {
  simd<uint16_t, 128> hi, lo, ph, pl;
  split2<128>(m, hi, lo);
#pragma unroll
  for (int kp = 0; kp < 4; ++kp)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      ph.template select<16, 2>(kp * 32 + e) = hi.template select<16, 1>((2 * kp + e) * 16);
      pl.template select<16, 2>(kp * 32 + e) = lo.template select<16, 1>((2 * kp + e) * 16);
    }
  slm_block_store<uint16_t, 128>(off, ph);
  slm_block_store<uint16_t, 128>(off + 512, pl);
}

// Thread roles (robust to either thread->EU mapping): pair (2k, 2k+1) holds one main and one helper, index k.
SYCL_ESIMD_FUNCTION void gdn_pf_body(const Params& P, const int h, const int tid) {
  slm_init<SLM_BYTES>();
  const int T = P.T;
  const int qk = h & (NQK - 1);
  const bool main_t = ((tid ^ (tid >> 3)) & 1) == 0;
  const int p = tid >> 1;  // 0..15 within the role
  const simd<uint32_t, 16> lane(0, 1);
  const simd<float, 16> zero16 = 0.f;
  const int nch = (T + C - 1) / C;
  const float sa = P.ssm_a[h], dtb = P.dt_bias[h];

  // ---------------- helper constants: conv taps / history, gate scalars, norm weight
  const int chq = qk * SK + 8 * p, chk = 2048 + qk * SK + 8 * p, chv = 4096 + h * SK + 8 * p;
  simd<float, 16> al_n = 0.f, be_n = 0.f;
  if (!main_t) {
    if (p == 0) {
      simd<uint32_t, 16> tn = lane;
      tn.merge(simd<uint32_t, 16>((uint32_t)(T - 1)), tn >= (uint32_t)T);
      const simd<uint32_t, 16> aoff = tn * (uint32_t)(NV * 4) + (uint32_t)(h * 4);
      al_n = gather<float, 16>(P.alpha, aoff);
      be_n = gather<float, 16>(P.beta, aoff);
    }
  } else {
    // ---- state rows 8p..8p+7 -> SLM tiles (p, kt)
    const float* sh = P.state + (size_t)h * SK * SK + (size_t)(8 * p) * SK;
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      simd<float, 512> rows;  // [r 8][64 cols]
#pragma unroll
      for (int r = 0; r < 8; ++r) rows.template select<64, 1>(r * 64) = block_load<float, 64>(sh + r * SK + kh * 64);
#pragma unroll
      for (int k4 = 0; k4 < 4; ++k4) {
        simd<float, 128> t;
#pragma unroll
        for (int r = 0; r < 8; ++r) t.template select<16, 1>(r * 16) = rows.template select<16, 1>(r * 64 + k4 * 16);
        slm_block_store<float, 128>(OFF_S + (p * 8 + kh * 4 + k4) * 512, t);
      }
    }
  }

  // ---------------- P1 (helpers): conv + SiLU of chunk cc into Q/K/V/NS/G, prefetch of chunk cc+1
  auto p1 = [&](const int cc) SYCL_ESIMD_FUNCTION {
    const int t0 = cc * C;
    simd<uint32_t, 16> tk = lane + (uint32_t)t0;
    simd_mask<16> inval = tk >= (uint32_t)T;
    tk.merge(simd<uint32_t, 16>((uint32_t)(T - 1)), inval);
    const simd<uint32_t, 16> roff = tk * (uint32_t)(QKV * 4);
    // history taps t0-3..t0-1 of one channel group as SOA [ch 8][tap 4] (tap 3 unused)
    auto hist = [&](const int ch) SYCL_ESIMD_FUNCTION {
      simd<float, 32> hs = 0.f;
      if (t0 == 0) {
        if (P.conv_state) {
          simd<float, 24> cs;
          cs.template select<16, 1>(0) = block_load<float, 16>(P.conv_state + ch * 3);
          cs.template select<8, 1>(16) = block_load<float, 8>(P.conv_state + ch * 3 + 16);
#pragma unroll
          for (int e = 0; e < 8; ++e) hs.template select<3, 1>(e * 4) = cs.template select<3, 1>(e * 3);
        }
      } else {
        const simd<uint32_t, 4> hl(0, 1);
        const simd<uint32_t, 4> hoff = (hl + (uint32_t)(t0 - 3)) * (uint32_t)(QKV * 4);
        hs = xesimd::lsc_gather<float, 8, DS::u32, CHT::cached, CHT::cached, 4, uint32_t>(P.qkv + ch, hoff);
      }
      return hs;
    };
    // conv1d(4 taps) + SiLU of 8 channels x 16 tokens: [ch 8][tok 16]
    auto conv = [&](const int ch, simd<float, 128> x, simd<float, 32> hs) SYCL_ESIMD_FUNCTION {
      const simd<float, 32> w = block_load<float, 32>(P.conv_w + ch * 4);
      simd<float, 128> y;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        simd<float, 32> ex;  // cols 13..15 history, 16..31 tokens
        simd<float, 16> xe = x.template select<16, 1>(e * 16);
        xe.merge(zero16, inval);
        ex.template select<3, 1>(13) = hs.template select<3, 1>(e * 4);
        ex.template select<16, 1>(16) = xe;
        simd<float, 16> acc = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) acc += (float)w[e * 4 + k] * ex.template select<16, 1>(13 + k);
        simd<float, 16> sl = acc * inv(1.f + exp(-acc));
        sl.merge(zero16, inval);
        y.template select<16, 1>(e * 16) = sl;
      }
      return y;
    };
    simd<float, 128> xq = xesimd::lsc_gather<float, 8, DS::u32, CHT::cached, CHT::cached, 16, uint32_t>(P.qkv + chq, roff);
    simd<float, 128> xk = xesimd::lsc_gather<float, 8, DS::u32, CHT::cached, CHT::cached, 16, uint32_t>(P.qkv + chk, roff);
    simd<float, 128> xv = xesimd::lsc_gather<float, 8, DS::u32, CHT::cached, CHT::cached, 16, uint32_t>(P.qkv + chv, roff);
    const simd<float, 32> hq = hist(chq), hk = hist(chk), hv = hist(chv);
    if (cc + 1 < nch) {
      simd<uint32_t, 16> tn = lane + (uint32_t)(t0 + C);
      tn.merge(simd<uint32_t, 16>((uint32_t)(T - 1)), tn >= (uint32_t)T);
      const simd<uint32_t, 16> noff = tn * (uint32_t)(QKV * 4);
      xesimd::lsc_prefetch<float, 8, DS::u32, CHT::cached, CHT::cached, 16, uint32_t>(P.qkv + chq, noff);
      xesimd::lsc_prefetch<float, 8, DS::u32, CHT::cached, CHT::cached, 16, uint32_t>(P.qkv + chk, noff);
      xesimd::lsc_prefetch<float, 8, DS::u32, CHT::cached, CHT::cached, 16, uint32_t>(P.qkv + chv, noff);
    }
    simd<float, 128> yq = conv(chq, xq, hq);
    simd<float, 128> yk = conv(chk, xk, hk);
    slm_block_store<float, 128>(OFF_V + p * RB, conv(chv, xv, hv));
    simd<float, 16> sq = yq.template select<16, 1>(0) * yq.template select<16, 1>(0);
    simd<float, 16> sk = yk.template select<16, 1>(0) * yk.template select<16, 1>(0);
#pragma unroll
    for (int e = 1; e < 8; ++e) {
      sq += yq.template select<16, 1>(e * 16) * yq.template select<16, 1>(e * 16);
      sk += yk.template select<16, 1>(e * 16) * yk.template select<16, 1>(e * 16);
    }
    slm_block_store<float, 16>(OFF_NS + p * 64, sq);
    slm_block_store<float, 16>(OFF_NS + 1024 + p * 64, sk);
    slm_block_store<float, 128>(OFF_Q + p * RB, yq);
    slm_block_store<float, 128>(OFF_K + p * RB, yk);
    if (p == 0) {
      simd<float, 16> x = al_n + dtb;
      simd<float, 16> sp = log(1.f + exp(x));
      sp.merge(x, x > 20.f);
      simd<float, 16> gg = sa * sp;
      simd<float, 16> bb = inv(1.f + exp(-be_n));
      gg.merge(zero16, inval);
      bb.merge(zero16, inval);
      slm_block_store<float, 16>(OFF_G, gg);
      slm_block_store<float, 16>(OFF_G + 64, bb);
      if (cc + 1 < nch) {  // software-pipelined alpha / beta of the next chunk
        simd<uint32_t, 16> tn = lane + (uint32_t)(t0 + C);
        tn.merge(simd<uint32_t, 16>((uint32_t)(T - 1)), tn >= (uint32_t)T);
        const simd<uint32_t, 16> aoff = tn * (uint32_t)(NV * 4) + (uint32_t)(h * 4);
        al_n = gather<float, 16>(P.alpha, aoff);
        be_n = gather<float, 16>(P.beta, aoff);
      }
    }
    if (t0 + p < T) {  // z row of this chunk's token p -> cache (read by its epilogue one chunk later)
      const float* zr = P.z + (size_t)(t0 + p) * VD + h * SK;
      xesimd::lsc_prefetch<float, 64, DS::u32, CHT::cached, CHT::cached>(zr);
      xesimd::lsc_prefetch<float, 64, DS::u32, CHT::cached, CHT::cached>(zr + 64);
    }
  };

  // ---------------- epilogue (helpers): token p of chunk cc
  auto epi = [&](const int cc) SYCL_ESIMD_FUNCTION {
    const int tok = cc * C + p;
    if (tok < T) {
      simd<float, 128> o;
      {
        const simd<uint32_t, 32> l32(0, 1);
#pragma unroll
        for (int qd = 0; qd < 4; ++qd)
          o.template select<32, 1>(qd * 32) = slm_gather<float, 32>((l32 + (uint32_t)(qd * 32)) * 64u + (uint32_t)(OFF_O + p * 4));
      }
      simd<float, 128> o2 = o * o;
      const float sq = detail::sum<float, float, 128>(o2);
      const float ri = 1.f / sycl::sqrt(sq / 128.f + 1e-6f);
      const simd<float, 128> nw = ld128(P.ssm_norm);
      simd<float, 128> yv = o * ri * nw;
      simd<float, 128> zz = ld128(P.z + (size_t)tok * VD + h * SK);
      simd<float, 128> sg = inv(1.f + exp(-zz));
      yv = yv * sg;
      if (P.out_bf16) block_store<uint16_t, 128>(P.out_bf16 + (size_t)tok * VD + h * SK, rne_bf16<128>(yv));
      if (P.out_f32) block_store<float, 128>(P.out_f32 + (size_t)tok * VD + h * SK, yv);
    }
  };

  if (!main_t) p1(0);
  barrier();

  for (int c = 0; c < nch; ++c) {
    // ===== I2: shared prologue (g / beta / gc / q,k norm factors); mains: rows p of A and P;  helpers: epilogue c-1
    simd<float, 16> gv = slm_block_load<float, 16>(OFF_G);
    simd<float, 16> bt = slm_block_load<float, 16>(OFF_G + 64);
    simd<float, 16> gc;
    {
      float run = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) { run += (float)gv[i]; gc[i] = run; }
    }
    const float gcl = (float)gc[15];
    simd<float, 16> iq, ik;  // 1/||q_t||, 1/||k_t|| of the chunk's raw (conv+SiLU) rows
    {
      simd<float, 256> nq = slm_block_load<float, 256>(OFF_NS);
      simd<float, 256> nk = slm_block_load<float, 256>(OFF_NS + 1024);
      simd<float, 16> sq = nq.template select<16, 1>(0), sk = nk.template select<16, 1>(0);
#pragma unroll
      for (int t = 1; t < 16; ++t) {
        sq += nq.template select<16, 1>(t * 16);
        sk += nk.template select<16, 1>(t * 16);
      }
      iq = 1.f / sqrt(sq + 1e-12f);
      ik = 1.f / sqrt(sk + 1e-12f);
    }
    if (main_t) {
      simd<float, 16> rk0 = 0.f, rq0 = 0.f, rk1 = 0.f, rq1 = 0.f;  // raw k_p.k_j, q_p.k_j over j (lanes)
      const simd<uint32_t, 16> colp = lane * 64u + (uint32_t)(p * 4);
#pragma unroll 2
      for (int cb = 0; cb < 8; ++cb) {
        simd<float, 256> kb = slm_block_load<float, 256>(OFF_K + cb * 2 * RB);  // [ch 16][tok 16]
        simd<float, 16> kc = slm_gather<float, 16>(colp + (uint32_t)(OFF_K + cb * 2 * RB));
        simd<float, 16> qc = slm_gather<float, 16>(colp + (uint32_t)(OFF_Q + cb * 2 * RB));
#pragma unroll
        for (int c = 0; c < 16; c += 2) {
          rk0 += (float)kc[c] * kb.template select<16, 1>(c * 16);
          rq0 += (float)qc[c] * kb.template select<16, 1>(c * 16);
          rk1 += (float)kc[c + 1] * kb.template select<16, 1>((c + 1) * 16);
          rq1 += (float)qc[c + 1] * kb.template select<16, 1>((c + 1) * 16);
        }
      }
      simd<float, 16> rk = rk0 + rk1, rq = rq0 + rq1;
      simd<float, 16> kk = rk * ik * (float)ik[p];
      simd<float, 16> qkd = rq * ik * ((float)iq[p] * QSCALE);
      simd<float, 16> dd = (float)gc[p] - gc;
      dd.merge(zero16, lane > (uint32_t)p);
      simd<float, 16> dec = exp(dd);
      simd<float, 16> ar = ((float)bt[p] * dec) * kk;
      ar.merge(zero16, lane >= (uint32_t)p);
      slm_block_store<float, 16>(OFF_A + p * 64, ar);
      simd<float, 16> pr = dec * qkd;
      pr.merge(zero16, lane > (uint32_t)p);
      slm_block_store<float, 16>(OFF_PF + p * 64, pr);
    } else if (c > 0) {
      epi(c - 1);
    }
    barrier();
    // ===== I3: mains: W / U columns 8p.. by forward substitution, -W^T piece, U^T;  helpers: Qg / Kd pieces, P^T
    simd<float, 128> accd = 0.f;  // U^T [dv 8][c 16] of the main thread's rows
    if (main_t) {
      simd<float, 256> Am = slm_block_load<float, 256>(OFF_A);
      simd<float, 16> be = bt * exp(gc);
      simd<float, 256> X;  // [i][16]: 0..7 = W cols (dk 8p..), 8..15 = U cols (dv 8p..)
      {
        simd<float, 128> kb = slm_block_load<float, 128>(OFF_K + p * RB);  // [ch 8][tok 16]
        simd<float, 128> vb = slm_block_load<float, 128>(OFF_V + p * RB);
        simd<float, 16> bk = be * ik;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          X.template select<8, 1>(i * 16) = kb.template select<8, 16>(i) * (float)bk[i];
          X.template select<8, 1>(i * 16 + 8) = vb.template select<8, 16>(i) * (float)bt[i];
        }
      }
#pragma unroll
      for (int i = 1; i < 16; ++i) {
        simd<float, 16> xa = X.template select<16, 1>(i * 16), xb = 0.f;
#pragma unroll
        for (int j = 0; j < i; j += 2) {
          xa -= (float)Am[i * 16 + j] * X.template select<16, 1>(j * 16);
          if (j + 1 < i) xb -= (float)Am[i * 16 + j + 1] * X.template select<16, 1>((j + 1) * 16);
        }
        X.template select<16, 1>(i * 16) = xa + xb;
      }
      simd<float, 128> wt;  // [d 8][c 16]
#pragma unroll
      for (int d = 0; d < 8; ++d) wt.template select<16, 1>(d * 16) = -X.template select<16, 16>(d);
      vnni_piece(wt, OFF_WB + (p >> 1) * 1024 + (p & 1) * 256);
#pragma unroll
      for (int r = 0; r < 8; ++r) accd.template select<16, 1>(r * 16) = X.template select<16, 16>(8 + r);
    } else {
      // Qg^T piece: tile kt = p/2, kp 4(p&1)..+3
      {
        simd<float, 16> eg = exp(gc) * iq * QSCALE;
        simd<float, 128> qt = slm_block_load<float, 128>(OFF_Q + p * RB);  // [d 8][tok 16]
#pragma unroll
        for (int d = 0; d < 8; ++d) qt.template select<16, 1>(d * 16) = qt.template select<16, 1>(d * 16) * eg;
        vnni_piece(qt, OFF_QB + (p >> 1) * 1024 + (p & 1) * 256);
      }
      // Kd piece: tile nt = p/2, rows c0..c0+7 (c0 = 8(p&1)), cols 16nt..
      {
        const int nt = p >> 1, c0 = 8 * (p & 1);
        simd<float, 16> dl = exp(gcl - gc) * ik;
        // [cc 8][n 16] = K[16nt + n][c0 + cc]: one 16-lane SLM gather (lane n, 8 tokens each, SOA)
        simd<float, 128> km = xesimd::lsc_slm_gather<float, 8, DS::u32, 16>(
            lane * 64u + (uint32_t)(OFF_K + nt * 2 * RB + c0 * 4));
        simd<float, 8> dl8 = (p & 1) ? dl.template select<8, 1>(8).read() : dl.template select<8, 1>(0).read();
#pragma unroll
        for (int cc = 0; cc < 8; ++cc) km.template select<16, 1>(cc * 16) = km.template select<16, 1>(cc * 16) * (float)dl8[cc];
        vnni_piece(km, OFF_KB + nt * 1024 + (p & 1) * 256);
      }
      if (p == 15) {
        simd<float, 256> Pm = slm_block_load<float, 256>(OFF_PF);
        simd<uint16_t, 256> hi, lo, th, tl;
        split2<256>(Pm, hi, lo);
#pragma unroll
        for (int kp = 0; kp < 8; ++kp)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            th.template select<16, 2>(kp * 32 + e) = hi.template select<16, 16>(2 * kp + e);
            tl.template select<16, 2>(kp * 32 + e) = lo.template select<16, 16>(2 * kp + e);
          }
        slm_block_store<uint16_t, 256>(OFF_PB, th);
        slm_block_store<uint16_t, 256>(OFF_PB + 512, tl);
      }
    }
    barrier();
    // ===== I0: mains: consumer (rows 8p..8p+7 of S);  helpers: P1 of chunk c+1
    if (main_t) {
      simd<float, 128> d1 = accd, d2 = 0.f, o1 = 0.f, o2 = 0.f;
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        simd<float, 128> s = slm_block_load<float, 128>(OFF_S + (p * 8 + kt) * 512);
        simd<uint16_t, 128> ah, al;
        split2<128>(s, ah, al);
        {
          simd<uint16_t, 256> bwh = slm_block_load<uint16_t, 256>(OFF_WB + kt * 1024);
          simd<uint16_t, 256> bwl = slm_block_load<uint16_t, 256>(OFF_WB + kt * 1024 + 512);
          d2 = mma(d2, bwl, ah);
          d2 = mma(d2, bwh, al);
          d1 = mma(d1, bwh, ah);
        }
        {
          simd<uint16_t, 256> bqh = slm_block_load<uint16_t, 256>(OFF_QB + kt * 1024);
          simd<uint16_t, 256> bql = slm_block_load<uint16_t, 256>(OFF_QB + kt * 1024 + 512);
          o2 = mma(o2, bql, ah);
          o2 = mma(o2, bqh, al);
          o1 = mma(o1, bqh, ah);
        }
      }
      simd<float, 128> D = d1 + d2;
      simd<uint16_t, 128> dh, dlw;
      split2<128>(D, dh, dlw);
      {
        simd<uint16_t, 256> bph = slm_block_load<uint16_t, 256>(OFF_PB);
        simd<uint16_t, 256> bpl = slm_block_load<uint16_t, 256>(OFF_PB + 512);
        o2 = mma(o2, bpl, dh);
        o2 = mma(o2, bph, dlw);
        o1 = mma(o1, bph, dh);
      }
      simd<float, 128> O = o1 + o2;
      slm_block_store<float, 128>(OFF_O + p * RB, O);
      const float gl = sycl::exp(gcl);
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {  // two independent tiles in flight
        simd<uint16_t, 256> bah = slm_block_load<uint16_t, 256>(OFF_KB + nt * 1024);
        simd<uint16_t, 256> bal = slm_block_load<uint16_t, 256>(OFF_KB + nt * 1024 + 512);
        simd<uint16_t, 256> bbh = slm_block_load<uint16_t, 256>(OFF_KB + (nt + 1) * 1024);
        simd<uint16_t, 256> bbl = slm_block_load<uint16_t, 256>(OFF_KB + (nt + 1) * 1024 + 512);
        simd<float, 128> ta = mma0(bal, dh);
        simd<float, 128> tb = mma0(bbl, dh);
        ta = mma(ta, bah, dlw);
        tb = mma(tb, bbh, dlw);
        ta = mma(ta, bah, dh);
        tb = mma(tb, bbh, dh);
        simd<float, 128> sa_ = slm_block_load<float, 128>(OFF_S + (p * 8 + nt) * 512);
        simd<float, 128> sb_ = slm_block_load<float, 128>(OFF_S + (p * 8 + nt + 1) * 512);
        slm_block_store<float, 128>(OFF_S + (p * 8 + nt) * 512, sa_ * gl + ta);
        slm_block_store<float, 128>(OFF_S + (p * 8 + nt + 1) * 512, sb_ * gl + tb);
      }
    } else if (c + 1 < nch) {
      p1(c + 1);
    }
    barrier();
  }
  if (!main_t) {
    epi(nch - 1);
  } else {
    float* sh = P.state + (size_t)h * SK * SK + (size_t)(8 * p) * SK;
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      simd<float, 512> rows;
#pragma unroll
      for (int k4 = 0; k4 < 4; ++k4) {
        simd<float, 128> t = slm_block_load<float, 128>(OFF_S + (p * 8 + kh * 4 + k4) * 512);
#pragma unroll
        for (int r = 0; r < 8; ++r) rows.template select<16, 1>(r * 64 + k4 * 16) = t.template select<16, 1>(r * 16);
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) block_store<float, 64>(sh + r * SK + kh * 64, rows.template select<64, 1>(r * 64));
    }
  }
}

// conv history writeback: new[ch][i] = row (T-3+i) of qkv, or the old history (in place, ascending i).
inline sycl::event submit_conv_state(sycl::queue& q, const float* qkv, float* conv_state, int T) {
  return q.parallel_for(sycl::range<1>(QKV), [=](sycl::id<1> id) {
    const int ch = (int)id[0];
    for (int i = 0; i < 3; ++i) {
      const int src = T - 3 + i;
      conv_state[ch * 3 + i] = (src >= 0) ? qkv[(size_t)src * QKV + ch] : conv_state[ch * 3 + 3 + src];
    }
  });
}

inline sycl::event submit_gdn_pf(sycl::queue& q, const Params& prm) {
  return q.submit([&](sycl::handler& cgh) {
    const Params P = prm;
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(NV * NT), sycl::range<1>(NT)),
                     [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                       gdn_pf_body(P, (int)it.get_group(0), (int)it.get_local_id(0));
                     });
  });
}
}  // namespace q4m_gdn_pf

// v2 of the qwen4moe chunked GDN prefill core (default; LAIATH_GDN_PF_V2=0 -> v1): the math of v1, as a
// chunk-level software pipeline in 64-thread work-groups (128 GRF, one per v-head, ~120 KB SLM):
//   16 consumers: state rows 8p..8p+7 in GRF for the whole call; chunk c: E^T = (b V)^T - S Kb^T, O1 = S Qg^T,
//                 D^T = E^T T^T, O = O1 + D^T P^T, S <- e^gc15 S + D^T Kd (5 bf16x3 products on XMX);
//   48 helpers (3 x 16, by channel type v / k / q): iteration c = stage 2 of chunk c+1 (held pieces -> SLM slot,
//                 T = (I + A)^-1 by forward substitution on the identity, P^T), conv + SiLU of chunk c+2, named
//                 barrier, stage 1 of chunk c+2 (Gram rows of A and P, -Kb^T / Qg^T / Kd / (b V)^T pieces into
//                 registers), and the epilogue (RMSNorm * sigmoid(z), block-major) of chunk c-1.
// One work-group barrier + one helper named barrier per chunk; pieces / O double-buffered in SLM. Versus v1 the
// W / U substitution is replaced by T (D = T (b V - Kb S^T), the same quantity) and the 8 partial-row hi/lo
// accumulators by one per product; accuracy is unchanged (f64-reference rel. error ~5e-6 for state and out).
namespace q4m_gdn_pf2 {
using namespace sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;
using CHT = xesimd::cache_hint;
using DS = xesimd::lsc_data_size;

constexpr int NV = 32, NQK = 16, SK = 128, QKV = 8192, VD = 4096, C = 16, NT = 64;
constexpr int PFD = 2;  // qkv L3 prefetch distance (chunks)
constexpr float QSCALE = 0.08838834764831845f;  // 1/sqrt(128)

constexpr uint32_t RB = 512;                    // bytes per 8-channel x 16-token f32 block
constexpr uint32_t TR = 528;                    // token-major row stride (bytes), padded for conflict-free scatters
constexpr uint32_t PR = 68;                     // padded row stride (bytes) of the 16-wide f32 matrices / O rows
constexpr uint32_t OFF_CK = 0;                  // K conv out f32 [16 grp][8 ch][16 tok]                    8192
constexpr uint32_t OFF_KTOK = 8192;             // K conv out token-major f32 [16 tok][TR]                   8448
constexpr uint32_t OFF_QTOK = OFF_KTOK + 16 * TR;  // Q, token-major                                         8448
constexpr uint32_t OFF_NS = OFF_QTOK + 16 * TR; // sum-of-squares partials q [16 grp][16 tok], k           2048
constexpr uint32_t OFF_G = OFF_NS + 2048;       // g[16], beta[16]                                           256
constexpr uint32_t OFF_A = OFF_G + 256;         // A f32 [2 slots][16 rows][PR]                              2 x 1088
constexpr uint32_t OFF_PF = OFF_A + 2 * 16 * PR;  // P f32 [2 slots][16][PR]
constexpr uint32_t OFF_TS = OFF_PF + 2 * 16 * PR;  // T scratch f32 [16][PR]                                 1088
constexpr uint32_t OFF_PS = OFF_TS + 16 * PR;   // pieces slot 0 / 1
constexpr uint32_t PS_WB = 0;                   // -Kb^T VNNI tiles [8 kt][hi 256 | lo 256] u16      8192
constexpr uint32_t PS_QB = 8192;                // Qg^T
constexpr uint32_t PS_KB = 16384;               // Kd [8 nt][hi | lo]
constexpr uint32_t PS_PB = 24576;               // P^T [hi | lo]                                    1024
constexpr uint32_t PS_UT = 25600;               // (b V)^T f32 [16 p][8 dv][16 c]                    8192
constexpr uint32_t PS_TB = 33792;               // T^T [hi | lo], T = (I + A)^-1                     1024
constexpr uint32_t PS_SC = 34816;               // scalars: gl                                       64
constexpr uint32_t PS_SIZE = 35328;
constexpr uint32_t OFF_O = OFF_PS + 2 * PS_SIZE;  // O f32 [2 slots]: [16 p][8 dv][16 tok] + sum-of-squares [16 p][16 tok]
constexpr uint32_t O_SS = 8192;
constexpr uint32_t O_SLOT = 8192 + 1024;
constexpr uint32_t SLM_BYTES = OFF_O + 2 * O_SLOT;
static_assert(SLM_BYTES <= 131072, "SLM");

struct Params {
  const float* qkv;
  const float* alpha;
  const float* beta;
  const float* z;
  const float* conv_w;
  const float* conv_state;
  const float* ssm_a;
  const float* dt_bias;
  const float* ssm_norm;
  float* state;
  uint16_t* out_bf16;
  float* out_f32;
  int T;
#ifdef GDN2_PROF
  uint64_t* prof;
#endif
};

template <int N>
ESIMD_INLINE void split2(simd<float, N> x, simd<uint16_t, N>& hi, simd<uint16_t, N>& lo) {
  simd<uint32_t, N> u = x.template bit_cast_view<uint32_t>();
  simd<uint32_t, N> hu = (u + ((u >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u;
  simd<float, N> l = x - hu.template bit_cast_view<float>();
  simd<uint32_t, N> lu = l.template bit_cast_view<uint32_t>();
  lu = lu + ((lu >> 16) & 1u) + 0x7FFFu;
  hi = hu.template bit_cast_view<uint16_t>().template select<N, 2>(1);
  lo = lu.template bit_cast_view<uint16_t>().template select<N, 2>(1);
}
// split2 via hardware RNE conversions (identical rounding for finite x)
template <int N>
ESIMD_INLINE void split2h(simd<float, N> x, simd<uint16_t, N>& hi, simd<uint16_t, N>& lo) {
  // hardware RNE f32 -> bf16 conversions (same rounding as the integer form for finite x)
  simd<bf16, N> hb = x;
  simd<float, N> hf = hb;
  simd<bf16, N> lb = x - hf;
  hi = hb.template bit_cast_view<uint16_t>();
  lo = lb.template bit_cast_view<uint16_t>();
}
template <int N>
ESIMD_INLINE simd<uint16_t, N> rne_bf16(simd<float, N> x) {
  simd<uint32_t, N> u = x.template bit_cast_view<uint32_t>();
  u = u + ((u >> 16) & 1u) + 0x7FFFu;
  return u.template bit_cast_view<uint16_t>().template select<N, 2>(1);
}
ESIMD_INLINE simd<float, 128> mma(simd<float, 128> acc, simd<uint16_t, 256> b, simd<uint16_t, 128> a) {
  simd<bf16, 256> bb = b.template bit_cast_view<bf16>();
  simd<bf16, 128> aa = a.template bit_cast_view<bf16>();
  return xmx::dpas<8, 8, float, float, bf16, bf16>(acc, bb, aa);
}
ESIMD_INLINE simd<float, 128> mma0(simd<uint16_t, 256> b, simd<uint16_t, 128> a) {
  simd<bf16, 256> bb = b.template bit_cast_view<bf16>();
  simd<bf16, 128> aa = a.template bit_cast_view<bf16>();
  return xmx::dpas<8, 8, float, bf16, bf16>(bb, aa);
}
// rows 2*kp+e of an [8][16] f32 block -> u16 VNNI piece [kp 4][16][2] (hi, lo)
ESIMD_INLINE void vnni_piece(simd<float, 128> m, uint32_t off) {
  simd<uint16_t, 128> hi, lo, ph, pl;
  split2<128>(m, hi, lo);
#pragma unroll
  for (int kp = 0; kp < 4; ++kp)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      ph.template select<16, 2>(kp * 32 + e) = hi.template select<16, 1>((2 * kp + e) * 16);
      pl.template select<16, 2>(kp * 32 + e) = lo.template select<16, 1>((2 * kp + e) * 16);
    }
  slm_block_store<uint16_t, 128>(off, ph);
  slm_block_store<uint16_t, 128>(off + 512, pl);
}
// M [i][j] f32 16x16 in SLM at src (row stride PR) -> B piece [j pairs][i][2] (hi | lo) at dst (B[k = j][n = i] = M[i][j]);
// the transpose is done by the SLM gather (element (j, i) <- src + PR i + 4 j; rows padded: no bank conflicts)
ESIMD_INLINE void tpiece(uint32_t src, uint32_t dst) {
  simd<float, 256> mt;  // [j][i]
  const simd<uint32_t, 32> l32(0, 1);
#pragma unroll
  for (int g = 0; g < 8; ++g) {
    const simd<uint32_t, 32> idx = l32 + (uint32_t)(g * 32);
    mt.template select<32, 1>(g * 32) = slm_gather<float, 32>(src + (idx & 15u) * PR + (idx >> 4) * 4u);
  }
  simd<uint16_t, 256> hi, lo, th, tl;
  split2h<256>(mt, hi, lo);
#pragma unroll
  for (int kp = 0; kp < 8; ++kp)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      th.template select<16, 2>(kp * 32 + e) = hi.template select<16, 1>((2 * kp + e) * 16);
      tl.template select<16, 2>(kp * 32 + e) = lo.template select<16, 1>((2 * kp + e) * 16);
    }
  slm_block_store<uint16_t, 256>(dst, th);
  slm_block_store<uint16_t, 256>(dst + 512, tl);
}
ESIMD_INLINE void nb_arrive(uint8_t id, uint8_t n) {
  fence<fence_mask::local_barrier>();
  __esimd_nbarrier_arrive(id, 0, n, n);
}
ESIMD_INLINE void nb_wait(uint8_t id) { __esimd_nbarrier(0, id, 0); }

// consumer tids: 8a + b with b == a or b == (a + 4) & 7 (2 per tid / 8 group and 2 per tid % 8 class)
ESIMD_INLINE bool is_consumer(int tid) {
  const int a = tid >> 3, b = tid & 7;
  return b == a || b == ((a + 4) & 7);
}

SYCL_ESIMD_FUNCTION void gdn_pf2_body(const Params& P, const int h, const int tid) {
  slm_init<SLM_BYTES>();
  __esimd_nbarrier_init(3);
  const int T = P.T;
  const int qk = h & (NQK - 1);
  const int a8 = tid >> 3, b8 = tid & 7;
  const bool cons = is_consumer(tid);
  int role;  // consumer p, or helper index 0..47
  if (cons) role = a8 * 2 + (b8 == a8 ? 0 : 1);
  else role = tid - 2 * a8 - (b8 > a8 ? 1 : 0) - (b8 > ((a8 + 4) & 7) ? 1 : 0);
  const simd<uint32_t, 16> lane(0, 1);
  const simd<float, 16> zero16 = 0.f;
  const int nch = (T + C - 1) / C;
  const float sa = P.ssm_a[h], dtb = P.dt_bias[h];
#ifdef GDN2_PROF
  uint64_t pacc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  uint64_t ptp = rdtsc();
#define TS(k) { const uint64_t tn_ = rdtsc(); pacc[k] += tn_ - ptp; ptp = tn_; }
#else
#define TS(k)
#endif

  // ---------------- helper roles (48), gtype = role / 16, p = role % 16:
  //   gtype 0: conv of v group p -> (b V)^T block (registers); epilogue of chunk c-1; p 0: T = (I+A)^-1; p 1: P^T
  //   gtype 1: conv of k group p -> SLM (block + token-major); row p of A; -Kb^T and Kd pieces (registers)
  //   gtype 2: conv of q group p -> SLM (token-major); row p of P; Qg^T piece (registers); p 0: gates
  // Stage 1 (iteration c) works on chunk c+2, stage 2 (iteration c, before / after the conv barrier) stores the
  // held pieces of chunk c+1 into slot (c+1) & 1, which the consumers read in iteration c+1.
  const int gtype = role >> 4, gj = role & 15;
  const int conv_ch = gtype == 2 ? qk * SK + 8 * gj : (gtype == 1 ? 2048 + qk * SK + 8 * gj : 4096 + h * SK + 8 * gj);

  // chunk prologue of the stage-1 threads: gc (in-chunk cumsum of g, by the gate thread), beta, 1/||q||, 1/||k||
  auto prologue = [&](simd<float, 16>& gc, simd<float, 16>& bt, simd<float, 16>& iq, simd<float, 16>& ik) SYCL_ESIMD_FUNCTION {
    simd<float, 256> nq = slm_block_load<float, 256>(OFF_NS);
    simd<float, 256> nk = slm_block_load<float, 256>(OFF_NS + 1024);
    simd<float, 128> q1 = nq.template select<128, 1>(0) + nq.template select<128, 1>(128);
    simd<float, 128> k1 = nk.template select<128, 1>(0) + nk.template select<128, 1>(128);
    simd<float, 64> q2 = q1.template select<64, 1>(0) + q1.template select<64, 1>(64);
    simd<float, 64> k2 = k1.template select<64, 1>(0) + k1.template select<64, 1>(64);
    simd<float, 32> q3 = q2.template select<32, 1>(0) + q2.template select<32, 1>(32);
    simd<float, 32> k3 = k2.template select<32, 1>(0) + k2.template select<32, 1>(32);
    simd<float, 16> sq = q3.template select<16, 1>(0) + q3.template select<16, 1>(16);
    simd<float, 16> sk = k3.template select<16, 1>(0) + k3.template select<16, 1>(16);
    iq = 1.f / sqrt(sq + 1e-12f);
    ik = 1.f / sqrt(sk + 1e-12f);
  };

  // epilogue: dv block g (8 rows) x 16 tokens of chunk cc from O slot cc & 1
  auto epi = [&](const int cc, const int g) SYCL_ESIMD_FUNCTION {
    const int t0 = cc * C;
    const uint32_t ob = OFF_O + (cc & 1) * O_SLOT;
    simd<float, 128> o = slm_block_load<float, 128>(ob + g * RB);  // [dv 8][tok 16]
    simd<float, 256> ssp = slm_block_load<float, 256>(ob + O_SS);
    simd<float, 16> ss = ssp.template select<16, 1>(0);
#pragma unroll
    for (int q = 1; q < 16; ++q) ss += ssp.template select<16, 1>(q * 16);
    const simd<float, 16> ri = 1.f / sqrt(ss * (1.f / 128.f) + 1e-6f);
    const simd<float, 8> nw = block_load<float, 8>(P.ssm_norm + 8 * g);
    simd<uint32_t, 16> tk = lane + (uint32_t)t0;
    const simd_mask<16> ok = tk < (uint32_t)T;
    tk.merge(simd<uint32_t, 16>((uint32_t)(T - 1)), !ok);
    simd<float, 128> zz = xesimd::lsc_gather<float, 8, DS::u32, CHT::cached, CHT::cached, 16, uint32_t>(
        P.z + h * SK + 8 * g, tk * (uint32_t)(VD * 4));
    simd<float, 128> yv;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      simd<float, 16> zd = zz.template select<16, 1>(d * 16);
      yv.template select<16, 1>(d * 16) = o.template select<16, 1>(d * 16) * ri * (float)nw[d] * inv(1.f + exp(-zd));
    }
    if (P.out_bf16) {
      simd<uint16_t, 128> yb = rne_bf16<128>(yv);
      simd<uint32_t, 64> pk;  // [dv pair 4][tok 16]
#pragma unroll
      for (int i = 0; i < 4; ++i)
        pk.template select<16, 1>(i * 16) = simd<uint32_t, 16>(yb.template select<16, 1>(2 * i * 16)) |
                                             (simd<uint32_t, 16>(yb.template select<16, 1>((2 * i + 1) * 16)) << 16);
      xesimd::lsc_scatter<uint32_t, 4, DS::u32, CHT::uncached, CHT::write_back, 16, uint32_t>(
          (uint32_t*)(P.out_bf16 + h * SK + 8 * g), tk * (uint32_t)(VD * 2), pk, ok);
    }
    if (P.out_f32)
      xesimd::lsc_scatter<float, 8, DS::u32, CHT::uncached, CHT::write_back, 16, uint32_t>(
          P.out_f32 + h * SK + 8 * g, tk * (uint32_t)(VD * 4), yv, ok);
  };

  if (cons) {
    const int p = role;
    simd<float, 1024> S;  // state rows 8p..8p+7 as tiles [kt 8][r 8][c 16], in GRF for the whole call
    {
      const float* sh = P.state + (size_t)h * SK * SK + (size_t)(8 * p) * SK;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        simd<float, 128> row = block_load<float, 128>(sh + r * SK);
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) S.template select<16, 1>(kt * 128 + r * 16) = row.template select<16, 1>(kt * 16);
      }
    }
  // ---------------- consumer: chunk cc from pieces slot cc & 1 -> O slot cc & 1, S update
    auto consume = [&](const int cc) SYCL_ESIMD_FUNCTION {
      const int p = role;
      const uint32_t ps = OFF_PS + (cc & 1) * PS_SIZE;
      simd<float, 128> d1 = slm_block_load<float, 128>(ps + PS_UT + p * RB), o1 = 0.f;
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        simd<uint16_t, 128> ah, al;
        split2h<128>(S.template select<128, 1>(kt * 128).read(), ah, al);
        simd<uint16_t, 256> bwh = slm_block_load<uint16_t, 256>(ps + PS_WB + kt * 1024);
        simd<uint16_t, 256> bwl = slm_block_load<uint16_t, 256>(ps + PS_WB + kt * 1024 + 512);
        simd<uint16_t, 256> bqh = slm_block_load<uint16_t, 256>(ps + PS_QB + kt * 1024);
        simd<uint16_t, 256> bql = slm_block_load<uint16_t, 256>(ps + PS_QB + kt * 1024 + 512);
        d1 = mma(d1, bwl, ah);
        o1 = mma(o1, bql, ah);
        d1 = mma(d1, bwh, al);
        o1 = mma(o1, bqh, al);
        d1 = mma(d1, bwh, ah);
        o1 = mma(o1, bqh, ah);
      }
      simd<float, 128> d2 = 0.f, o2 = 0.f;
      simd<float, 128> D;
      {  // D^T = E^T T^T, E^T = (b V)^T - S Kb^T
        simd<uint16_t, 128> eh, el;
        split2h<128>(d1 + d2, eh, el);
        simd<uint16_t, 256> bth = slm_block_load<uint16_t, 256>(ps + PS_TB);
        simd<uint16_t, 256> btl = slm_block_load<uint16_t, 256>(ps + PS_TB + 512);
        D = mma0(btl, eh);
        D = mma(D, bth, el);
        D = mma(D, bth, eh);
      }
      simd<uint16_t, 128> dh, dlw;
      split2h<128>(D, dh, dlw);
      {
        simd<uint16_t, 256> bph = slm_block_load<uint16_t, 256>(ps + PS_PB);
        simd<uint16_t, 256> bpl = slm_block_load<uint16_t, 256>(ps + PS_PB + 512);
        o2 = mma(o2, bpl, dh);
        o2 = mma(o2, bph, dlw);
        o1 = mma(o1, bph, dh);
      }
      {
        simd<float, 128> O = o1 + o2;  // [8 dv][16 tok]; + per-token sum of squares over the 8 rows
        const uint32_t ob = OFF_O + (cc & 1) * O_SLOT;
        slm_block_store<float, 128>(ob + p * RB, O);
        simd<float, 16> ss = O.template select<16, 1>(0) * O.template select<16, 1>(0);
#pragma unroll
        for (int r = 1; r < 8; ++r) ss += O.template select<16, 1>(r * 16) * O.template select<16, 1>(r * 16);
        slm_block_store<float, 16>(ob + O_SS + p * 64, ss);
      }
      const float gl = slm_block_load<float, 16>(ps + PS_SC)[0];
  #pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        simd<uint16_t, 256> bah = slm_block_load<uint16_t, 256>(ps + PS_KB + nt * 1024);
        simd<uint16_t, 256> bal = slm_block_load<uint16_t, 256>(ps + PS_KB + nt * 1024 + 512);
        simd<uint16_t, 256> bbh = slm_block_load<uint16_t, 256>(ps + PS_KB + (nt + 1) * 1024);
        simd<uint16_t, 256> bbl = slm_block_load<uint16_t, 256>(ps + PS_KB + (nt + 1) * 1024 + 512);
        simd<float, 128> ta = mma0(bal, dh);
        simd<float, 128> tb = mma0(bbl, dh);
        ta = mma(ta, bah, dlw);
        tb = mma(tb, bbh, dlw);
        ta = mma(ta, bah, dh);
        tb = mma(tb, bbh, dh);
        S.template select<128, 1>(nt * 128) = S.template select<128, 1>(nt * 128) * gl + ta;
        S.template select<128, 1>((nt + 1) * 128) = S.template select<128, 1>((nt + 1) * 128) * gl + tb;
      }
    };
    barrier();  // iterations -2, -1: helpers prepare chunks 0, 1
    barrier();
    TS(7);
    for (int c = 0; c < nch; ++c) {
      consume(c);
      TS(6);
      barrier();
      TS(7);
    }
    float* sh = P.state + (size_t)h * SK * SK + (size_t)(8 * p) * SK;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      simd<float, 128> row;
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) row.template select<16, 1>(kt * 16) = S.template select<16, 1>(kt * 128 + r * 16);
      block_store<float, 128>(sh + r * SK, row);
    }
  } else {
    simd<float, 16> al_n = 0.f, be_n = 0.f;
    simd<float, 128> xc;        // raw qkv of the next conv chunk (loaded one iteration ahead)
    simd<float, 32> hs = 0.f;   // its history taps [ch 8][tap 4]
    const bool gate_t = gtype == 2 && gj == 0;
    if (gate_t) {
      simd<uint32_t, 16> tn = lane;
      tn.merge(simd<uint32_t, 16>((uint32_t)(T - 1)), tn >= (uint32_t)T);
      const simd<uint32_t, 16> aoff = tn * (uint32_t)(NV * 4) + (uint32_t)(h * 4);
      al_n = gather<float, 16>(P.alpha, aoff);
      be_n = gather<float, 16>(P.beta, aoff);
    }
    auto load_x = [&](const int cc) SYCL_ESIMD_FUNCTION {
      simd<uint32_t, 16> tk = lane + (uint32_t)(cc * C);
      tk.merge(simd<uint32_t, 16>((uint32_t)(T - 1)), tk >= (uint32_t)T);
      xc = xesimd::lsc_gather<float, 8, DS::u32, CHT::cached, CHT::cached, 16, uint32_t>(P.qkv + conv_ch, tk * (uint32_t)(QKV * 4));
    };
    load_x(0);
    if (P.conv_state) {
      simd<float, 24> cs;
      cs.template select<16, 1>(0) = block_load<float, 16>(P.conv_state + conv_ch * 3);
      cs.template select<8, 1>(16) = block_load<float, 8>(P.conv_state + conv_ch * 3 + 16);
#pragma unroll
      for (int e = 0; e < 8; ++e) hs.template select<3, 1>(e * 4) = cs.template select<3, 1>(e * 3);
    }
    const simd<float, 32> cw = block_load<float, 32>(P.conv_w + conv_ch * 4);
    simd<float, 128> y;               // conv out of the stage-1 chunk [ch 8][tok 16]
    // pieces held from stage 1 to the next stage 2 (one register block shared by the roles):
    //   gtype 0: (b V)^T block (f32); gtype 1: -Kb^T hi, lo, Kd hi, lo; gtype 2: Qg^T hi, lo
    simd<uint16_t, 512> hold;
    auto w_h = hold.template select<128, 1>(0);
    auto w_l = hold.template select<128, 1>(128);
    auto k_h = hold.template select<128, 1>(256);
    auto k_l = hold.template select<128, 1>(384);
    auto q_h = hold.template select<128, 1>(0);
    auto q_l = hold.template select<128, 1>(128);
    auto bv = hold.template bit_cast_view<float>().template select<128, 1>(0);
    float s_gl = 0.f;

    // stage 1 conv of chunk cc (x already in xc), next chunk's load issued
    auto conv = [&](const int cc) SYCL_ESIMD_FUNCTION {
      const int t0 = cc * C;
      simd_mask<16> inval = (lane + (uint32_t)t0) >= (uint32_t)T;
      simd<float, 128> x = xc;
      if (cc + 1 < nch) load_x(cc + 1);
      if (PFD > 0 && cc + PFD < nch) {
        simd<uint32_t, 16> tn = lane + (uint32_t)(t0 + PFD * C);
        tn.merge(simd<uint32_t, 16>((uint32_t)(T - 1)), tn >= (uint32_t)T);
        xesimd::lsc_prefetch<float, 8, DS::u32, CHT::uncached, CHT::cached, 16, uint32_t>(P.qkv + conv_ch, tn * (uint32_t)(QKV * 4));
      }
      {
        simd<float, 128> acc;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          simd<float, 32> ex;
          simd<float, 16> xe = x.template select<16, 1>(e * 16);
          xe.merge(zero16, inval);
          ex.template select<3, 1>(13) = hs.template select<3, 1>(e * 4);
          ex.template select<16, 1>(16) = xe;
          hs.template select<3, 1>(e * 4) = xe.template select<3, 1>(13);  // history of the next chunk
          simd<float, 16> a = (float)cw[e * 4] * ex.template select<16, 1>(13);
#pragma unroll
          for (int k = 1; k < 4; ++k) a += (float)cw[e * 4 + k] * ex.template select<16, 1>(13 + k);
          acc.template select<16, 1>(e * 16) = a;
        }
        y = acc * inv(1.f + exp(-acc));  // SiLU, 128 wide (the math ops pipeline across the 8 channels)
#pragma unroll
        for (int e = 0; e < 8; ++e) y.template select<16, 1>(e * 16).merge(zero16, inval);
      }
      if (gtype != 0) {
        if (gtype == 1) slm_block_store<float, 128>(OFF_CK + gj * RB, y);
        xesimd::lsc_slm_scatter<float, 8, DS::u32, 16>(lane * TR + (uint32_t)((gtype == 1 ? OFF_KTOK : OFF_QTOK) + 32 * gj), y);
        simd<float, 16> sq = y.template select<16, 1>(0) * y.template select<16, 1>(0);
#pragma unroll
        for (int e = 1; e < 8; ++e) sq += y.template select<16, 1>(e * 16) * y.template select<16, 1>(e * 16);
        // (gtype == 1 ? 1024 : 0), not (2 - gtype) * 1024: IGC folds the constant part of an SLM address into the
        // LSC immediate offset, and a negative remaining runtime base (gj * 64 - gtype * 1024) loses the access
        // (store dropped / load returns 0). Seen with IGC >= 2.35 (driver 26.x): k / q norms read 0 -> NaN.
        slm_block_store<float, 16>(OFF_NS + (gtype == 1 ? 1024u : 0u) + gj * 64, sq);
      }
      if (gate_t) {
        simd<float, 16> xg = al_n + dtb;
        simd<float, 16> sp = log(1.f + exp(xg));
        sp.merge(xg, xg > 20.f);
        simd<float, 16> gg = sa * sp;
        simd<float, 16> bb = inv(1.f + exp(-be_n));
        gg.merge(zero16, inval);
        bb.merge(zero16, inval);
        simd<float, 16> gcs;
        float run = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) { run += (float)gg[i]; gcs[i] = run; }
        slm_block_store<float, 16>(OFF_G, gcs);
        slm_block_store<float, 16>(OFF_G + 64, bb);
        if (cc + 1 < nch) {
          simd<uint32_t, 16> tn = lane + (uint32_t)(t0 + C);
          tn.merge(simd<uint32_t, 16>((uint32_t)(T - 1)), tn >= (uint32_t)T);
          const simd<uint32_t, 16> aoff = tn * (uint32_t)(NV * 4) + (uint32_t)(h * 4);
          al_n = gather<float, 16>(P.alpha, aoff);
          be_n = gather<float, 16>(P.beta, aoff);
        }
      }
      if (gtype == 0 && t0 + gj < T) {  // z row of token gj -> cache (its epilogue runs 3 iterations later)
        const float* zr = P.z + (size_t)(t0 + gj) * VD + h * SK;
        xesimd::lsc_prefetch<float, 64, DS::u32, CHT::cached, CHT::cached>(zr);
        xesimd::lsc_prefetch<float, 64, DS::u32, CHT::cached, CHT::cached>(zr + 64);
      }
    };

    // [8][16] f32 rows -> VNNI piece halves (hi, lo): rows 2kp+e -> [kp 4][16][2]
    auto vnni_regs = [&](simd<float, 128> m, const int base) SYCL_ESIMD_FUNCTION {
      auto ph = hold.template select<128, 1>(base);
      auto pl = hold.template select<128, 1>(base + 128);
      simd<uint16_t, 128> hi, lo;
      split2h<128>(m, hi, lo);
#pragma unroll
      for (int kp = 0; kp < 4; ++kp)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          ph.template select<16, 2>(kp * 32 + e) = hi.template select<16, 1>((2 * kp + e) * 16);
          pl.template select<16, 2>(kp * 32 + e) = lo.template select<16, 1>((2 * kp + e) * 16);
        }
    };

    // stage 2 of chunk cc: held pieces -> slot cc & 1
    auto stage2 = [&](const int cc) SYCL_ESIMD_FUNCTION {
      const uint32_t ps = OFF_PS + (cc & 1) * PS_SIZE;
      const int p = gj;
      if (gtype == 0) {
        slm_block_store<float, 128>(ps + PS_UT + p * RB, bv.read());
        if (p == 0) slm_block_store<float, 16>(ps + PS_SC, simd<float, 16>(s_gl));
        if (p == 1) tpiece(OFF_PF + (cc & 1) * 16 * PR, ps + PS_PB);
      } else if (gtype == 1) {
        const uint32_t wo = ps + PS_WB + (p >> 1) * 1024 + (p & 1) * 256;
        slm_block_store<uint16_t, 128>(wo, w_h.read());
        slm_block_store<uint16_t, 128>(wo + 512, w_l.read());
      } else {
        const uint32_t qo = ps + PS_QB + (p >> 1) * 1024 + (p & 1) * 256, ko = ps + PS_KB + (p >> 1) * 1024 + (p & 1) * 256;
        slm_block_store<uint16_t, 128>(qo, q_h.read());
        slm_block_store<uint16_t, 128>(qo + 512, q_l.read());
        slm_block_store<uint16_t, 128>(ko, k_h.read());
        slm_block_store<uint16_t, 128>(ko + 512, k_l.read());
      }
    };
    // T = (I + A)^-1 (unit lower triangular, forward substitution on the identity) -> T^T piece
    auto tinv = [&](const int cc) SYCL_ESIMD_FUNCTION {
      const uint32_t ps = OFF_PS + (cc & 1) * PS_SIZE;
      const uint32_t ab = OFF_A + (cc & 1) * 16 * PR;
      simd<float, 256> Am;
#pragma unroll
      for (int i = 0; i < 16; ++i) Am.template select<16, 1>(i * 16) = slm_gather<float, 16>(lane * 4u + (uint32_t)(ab + i * PR));
      simd<float, 256> Tm;
      Tm.template select<16, 1>(0) = zero16;
      Tm.template select<16, 1>(0).merge(simd<float, 16>(1.f), lane == 0u);
#pragma unroll
      for (int i = 1; i < 16; ++i) {
        simd<float, 16> xa = zero16, xb = zero16;
        xa.merge(simd<float, 16>(1.f), lane == (uint32_t)i);
#pragma unroll
        for (int j = 0; j < i; j += 2) {
          xa -= (float)Am[i * 16 + j] * Tm.template select<16, 1>(j * 16);
          if (j + 1 < i) xb -= (float)Am[i * 16 + j + 1] * Tm.template select<16, 1>((j + 1) * 16);
        }
        Tm.template select<16, 1>(i * 16) = xa + xb;
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) slm_scatter<float, 16>(lane * 4u + (uint32_t)(OFF_TS + i * PR), Tm.template select<16, 1>(i * 16));
      tpiece(OFF_TS, ps + PS_TB);
    };

    // stage 1 after the conv barrier: Gram rows / pieces of chunk cc into registers
    auto stage1b = [&](const int cc) SYCL_ESIMD_FUNCTION {
      const int p = gj;
      simd<float, 16> gc = slm_block_load<float, 16>(OFF_G), bt = slm_block_load<float, 16>(OFF_G + 64);
      if (gtype == 0) {
#pragma unroll
        for (int d = 0; d < 8; ++d) bv.template select<16, 1>(d * 16) = y.template select<16, 1>(d * 16) * bt;
        s_gl = sycl::exp((float)gc[15]);
        return;
      }
      simd<float, 16> iq, ik;
      prologue(gc, bt, iq, ik);
      TS(5);
      if (gtype == 1) {
        // rows p of A (k_p . k_j) and P (q_p . k_j): k_p, q_p token-major (registers), K blocks [ch][tok]
        simd<float, 16> rk0 = 0.f, rk1 = 0.f, rq0 = 0.f, rq1 = 0.f;
#pragma unroll 2
        for (int cb = 0; cb < 8; ++cb) {
          simd<float, 256> kb = slm_block_load<float, 256>(OFF_CK + cb * 2 * RB);
          const simd<float, 16> kp = slm_block_load<float, 16>(OFF_KTOK + p * TR + cb * 64);  // k_p, channels 16cb..
          const simd<float, 16> qp = slm_block_load<float, 16>(OFF_QTOK + p * TR + cb * 64);
#pragma unroll
          for (int c = 0; c < 16; c += 2) {
            rk0 += (float)kp[c] * kb.template select<16, 1>(c * 16);
            rq0 += (float)qp[c] * kb.template select<16, 1>(c * 16);
            rk1 += (float)kp[c + 1] * kb.template select<16, 1>((c + 1) * 16);
            rq1 += (float)qp[c + 1] * kb.template select<16, 1>((c + 1) * 16);
          }
        }
        simd<float, 16> dd = (float)gc[p] - gc;
        dd.merge(zero16, lane > (uint32_t)p);
        simd<float, 16> dec = exp(dd);
        simd<float, 16> ar = ((float)bt[p] * dec) * ((rk0 + rk1) * ik * (float)ik[p]);
        ar.merge(zero16, lane >= (uint32_t)p);
        slm_scatter<float, 16>(lane * 4u + (uint32_t)(OFF_A + (cc & 1) * 16 * PR + p * PR), ar);
        simd<float, 16> pr = dec * ((rq0 + rq1) * ik * ((float)iq[p] * QSCALE));
        pr.merge(zero16, lane > (uint32_t)p);
        slm_scatter<float, 16>(lane * 4u + (uint32_t)(OFF_PF + (cc & 1) * 16 * PR + p * PR), pr);
        // -Kb^T piece (tile kt = p/2, kp 4(p&1)..): own K block scaled by -b e^gc / ||k||
        simd<float, 16> sk = -(bt * exp(gc) * ik);
        simd<float, 128> kt_;
#pragma unroll
        for (int d = 0; d < 8; ++d) kt_.template select<16, 1>(d * 16) = y.template select<16, 1>(d * 16) * sk;
        vnni_regs(kt_, 0);
      } else {
        // Qg^T piece (tile kt = p/2, kp 4(p&1)..): own Q block scaled by e^gc / ||q|| / sqrt(128)
        simd<float, 16> eg = exp(gc) * iq * QSCALE;
        simd<float, 128> qt;
#pragma unroll
        for (int d = 0; d < 8; ++d) qt.template select<16, 1>(d * 16) = y.template select<16, 1>(d * 16) * eg;
        vnni_regs(qt, 0);
        // Kd piece (tile nt = p/2, token rows c0 = 8(p&1)..+7, k cols 16nt..): K[t][k] e^(gc15 - gc_t) / ||k_t||
        const int nt = p >> 1, c0 = 8 * (p & 1);
        simd<float, 16> dl = exp((float)gc[15] - gc) * ik;
        simd<float, 128> km;
#pragma unroll
        for (int t = 0; t < 8; ++t)
          km.template select<16, 1>(t * 16) = slm_block_load<float, 16>(OFF_KTOK + (c0 + t) * TR + nt * 64) * (float)dl[c0 + t];
        vnni_regs(km, 256);
      }
    };

    // iteration c: stage 2 of chunk c+1, stage 1 of chunk c+2, epilogue of chunk c-1
    for (int c = -2; c < nch; ++c) {
      const bool s1 = c + 2 < nch, s2 = c + 1 >= 0 && c + 1 < nch;
            if (s2) stage2(c + 1);
      TS(0);
      if (s1) {
        conv(c + 2);
        TS(1);
        nb_arrive(1, 48);
      }
      if (gtype == 0 && gj == 0 && s2) tinv(c + 1);  // after the arrive: does not delay the conv barrier
      if (gtype == 0 && c >= 1) epi(c - 1, gj);
      TS(2);
      if (s1) {
        nb_wait(1);
        TS(3);
        stage1b(c + 2);
        TS(4);
      }
      barrier();
      TS(7);
    }
    if (gtype == 0) epi(nch - 1, gj);
  }
#ifdef GDN2_PROF
  if (P.prof) {
    simd<uint64_t, 8> pv;
#pragma unroll
    for (int k = 0; k < 8; ++k) pv[k] = pacc[k];
    block_store<uint64_t, 8>(P.prof + ((size_t)h * NT + tid) * 8, pv);
  }
#endif
#undef TS
}

inline sycl::event submit_gdn_pf2(sycl::queue& q, const Params& prm) {
  return q.submit([&](sycl::handler& cgh) {
    const Params P = prm;
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(NV * NT), sycl::range<1>(NT)),
                     [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                       gdn_pf2_body(P, (int)it.get_group(0), (int)it.get_local_id(0));
                     });
  });
}
}  // namespace q4m_gdn_pf2

extern "C" LAIATH_API
int laiath_qwen4moe_gdn_prefill_chunked(
    const float* qkv, const float* alpha, const float* beta, const float* z,
    const float* conv_w, float* conv_state, const float* ssm_a, const float* dt_bias,
    const float* ssm_norm, float* state, uint16_t* out_bf16, float* out_f32,
    int T, int n_qk_heads, int n_v_heads, int s_k)
{
    using namespace q4m_gdn_pf;
    if (!qkv || !alpha || !beta || !z || !conv_w || !ssm_a || !dt_bias || !ssm_norm || !state) return -4;
    if (!out_bf16 && !out_f32) return -4;
    if (n_qk_heads != NQK || n_v_heads != NV || s_k != SK || T < 1 || T >= 131072) return -4;
    const uintptr_t a16 = (uintptr_t)qkv | (uintptr_t)z | (uintptr_t)conv_w | (uintptr_t)conv_state
                        | (uintptr_t)ssm_norm | (uintptr_t)state | (uintptr_t)out_bf16 | (uintptr_t)out_f32;
    if (a16 & 15u) return -4;
    if (((uintptr_t)alpha | (uintptr_t)beta | (uintptr_t)ssm_a | (uintptr_t)dt_bias) & 3u) return -4;
    try {
        auto& q = get_queue();
        // LAIATH_GDN_PF_V2=0 -> the v1 kernel (3 barriers per chunk, 32 threads); default: v2 (chunk pipeline)
        static const bool v2 = [] { const char* e = std::getenv("LAIATH_GDN_PF_V2"); return !(e && e[0] == '0'); }();
        if (v2) {
            q4m_gdn_pf2::Params prm{qkv, alpha, beta, z, conv_w, conv_state, ssm_a, dt_bias, ssm_norm, state, out_bf16, out_f32, T};
            q4m_gdn_pf2::submit_gdn_pf2(q, prm);
        } else {
            Params prm{qkv, alpha, beta, z, conv_w, conv_state, ssm_a, dt_bias, ssm_norm, state, out_bf16, out_f32, T};
            submit_gdn_pf(q, prm);
        }
        if (conv_state) submit_conv_state(q, qkv, conv_state, T);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe_gdn_prefill_chunked: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe_gdn_prefill_chunked: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe_gdn_prefill_chunked: unknown foreign exception\n");
        return -3;
    }
}
