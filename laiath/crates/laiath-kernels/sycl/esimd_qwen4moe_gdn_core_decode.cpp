// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe decode GDN core of one layer at m = 1 in TWO launches (kernel_optimizer run
// q4m_s1p_gdn_core_decode_r1, node 8, config K1_COAL=1 K2_DREP=0 PF_CHUNKS=1 K2_PRE=2 K2_TW=32; std GRF).
// Qwen4Moe only; new symbol only. Replaces, at m = 1, steps 5-13 of forward/qwen4moe_gdn.rs
// gdn_decode_fused_inproj (the 10-launch F32 chain after the fused input projection):
// laiath_conv1d_decode_silu -> laiath_qkv_split_expand -> laiath_gdn_gate -> laiath_esimd_sigmoid (beta)
// -> laiath_esimd_gated_delta_net (f32 state, in place) -> laiath_esimd_rms_norm -> laiath_sigmoid (gate)
// -> laiath_esimd_mul -> laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd (ssm_out).
//   K1 (128 WGs x 16 threads, 2 state rows per thread, 4 WGs per v-head): conv1d(4 taps)+SiLU of the head's q / k channels
//      (qk head h % 16, computed once per WG into SLM) and of its own v channels, conv_state_new written once
//      per element (q / k by the s == 0 WG of v-heads 0..15, v by the owning thread), q / k L2-normalized,
//      q *= 1/sqrt(128), g = exp(ssm_a * softplus(alpha + dt_bias)), b = sigmoid(beta), gated delta rule on
//      S[h][v][0..127] in place, then y_pre = o * ssm_norm * sigmoid(gate) -> o_scratch and one sum(o^2)
//      partial per thread -> part_scratch; prefetches the ssm_out rows K2 reads into L3.
//   K2 (32 WGs x 32 threads, 2 rows per thread): prologue y = y_pre * rsqrt(mean_head(o^2) + 1e-6) into SLM
//      (per-head sum over the 64 partials in fixed order), Q8_0 SOA matvec out[2048] = W . y with a rolling
//      2-chunk weight ring.
// Fixed-order reductions, no atomics: deterministic run to run. Weights and states are read in place; the
// state [32][128][128] f32 and conv state [8192][3] f32 layouts are the chain's.
//
// Layouts: qkv f32 [8192] = [Q 16x128 | K 16x128 | V 32x128]; alpha, beta f32 [32]; gate f32 [4096];
// conv_state, conv_state_new f32 [8192 * 3] (distinct buffers, ping-pong); state f32 [32 * 128 * 128] (in place);
// conv_w f32 [8192 * 4]; ssm_a, dt_bias f32 [32]; ssm_norm f32 [128]; ssm_out Q8_0 SOA (scales fp16
// [2048 * 128], values int8 [2048 * 4096]); out f32 [2048].
// Scratch (caller-owned, device): o_scratch f32 [4096], part_scratch f32 [2048]; no zeroing needed (every
// element is written by K1 before K2 reads it).
// m rows (K-M7, MTP verify; m in 1..5, the same entry): qkv [m][8192], alpha / beta [m][32], gate [m][4096],
// out [m][2048], o_scratch [m][4096], part_scratch [m][2048]; the rows run in order on one state, row t is
// bit-identical to an m = 1 call on token t at the state after rows 0..t-1; `state` / `conv_state_new` hold the
// state after row m-1. row_states (null = off; ignored at m = 1): when non-null, the state after row t < m-1 is
// written to slot t = row_states + t * 548864 floats: state f32 [32*128*128] then conv tail f32 [8192*3] (the
// gc.gdn_states[i] / gc.gdn_conv_states[i] layouts; 2,195,456 B per slot per layer, 16 B aligned).
// m = 1 runs the unchanged K1 / K2 below; m >= 2 runs K1M / K2M (two launches, weights read once for all rows).
// Only n_qk_heads 16, n_v_heads 32, s_k 128, hidden 2048; any other shape, m outside 1..5, a null pointer, a misaligned
// pointer (16 B: qkv, gate, conv_state, conv_state_new, state, conv_w, ssm_norm, o_scratch, part_scratch;
// 64 B: ssm_out scales / values; 4 B: the rest) or a written range overlapping another written or read range
// returns -4 without launching. -1/-2/-3 SYCL / std / foreign exception.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <utility>
#include <type_traits>
#include "ffi.h"

extern sycl::queue& get_queue();

namespace q4m_gdn_core {
namespace esimd = sycl::ext::intel::esimd;
namespace xmem = sycl::ext::intel::experimental::esimd;
using namespace sycl::ext::intel::esimd;

#ifndef K1_R
#define K1_R 2
#endif
#ifndef K1_T
#define K1_T 16
#endif
#ifndef K1_HOIST
#define K1_HOIST 1
#endif
#ifndef PF_CHUNKS
#define PF_CHUNKS 1
#endif
#ifndef PF_POS
#define PF_POS 0
#endif
#ifndef K2_PRE
#define K2_PRE 2
#endif
#ifndef K2_TW
#define K2_TW 32
#endif
#ifndef K2_ROWS
#define K2_ROWS 2
#endif
#ifndef K2_GRF
#define K2_GRF 0
#endif
#ifndef K2_DSC
#define K2_DSC 0
#endif
#ifndef Y_PRE
#define Y_PRE 1
#endif
#ifndef K1_GHOIST
#define K1_GHOIST 1
#endif
#ifndef K2_SRING
#define K2_SRING 1
#endif
#ifndef K1_SHINT
#define K1_SHINT 0
#endif
#ifndef K2_WHINT
#define K2_WHINT 0
#endif
// Node 8: K1_COAL (contiguous block loads/stores + compile-time strided selects instead of
// strided gathers/scatters), K2_DREP (scale expansion via one replicate region)
#ifndef K1_COAL
#define K1_COAL 1
#endif
#ifndef K2_DREP
#define K2_DREP 0
#endif

namespace {
constexpr int NV = 32, NQK = 16, SK = 128, QKV = 8192, HIDDEN = 2048, VD = NV * SK, KDIM = VD;
constexpr float QSCALE = 0.08838834764831845f;  // 1/sqrt(128)

// streaming-L1 / cached-L2 load+store helpers (K1_SHINT / K2_WHINT)
template <int N>
SYCL_ESIMD_FUNCTION inline simd<float, N> ld_state(const float* p) {
  if constexpr (K1_SHINT)
    return block_load<float, N>(p, properties{cache_hint_L1<cache_hint::streaming>,
                                              cache_hint_L2<cache_hint::cached>, alignment<16>});
  else
    return block_load<float, N>(p);
}
template <int N>
SYCL_ESIMD_FUNCTION inline void st_state(float* p, simd<float, N> v) {
  if constexpr (K1_SHINT)
    block_store<float, N>(p, v, properties{cache_hint_L1<cache_hint::streaming>,
                                           cache_hint_L2<cache_hint::write_back>, alignment<16>});
  else
    block_store<float, N>(p, v);
}
SYCL_ESIMD_FUNCTION inline simd<int8_t, 512> ld_w(const int8_t* p) {
  if constexpr (K2_WHINT)
    return block_load<int8_t, 512>(p, properties{cache_hint_L1<cache_hint::streaming>,
                                                 cache_hint_L2<cache_hint::cached>, alignment<16>});
  else
    return block_load<int8_t, 512>(p, properties{alignment<16>});
}
SYCL_ESIMD_FUNCTION inline simd<sycl::half, 16> ld_s(const sycl::half* p) {
  if constexpr (K2_WHINT)
    return block_load<sycl::half, 16>(p, properties{cache_hint_L1<cache_hint::streaming>,
                                                    cache_hint_L2<cache_hint::cached>, alignment<16>});
  else
    return block_load<sycl::half, 16>(p, properties{alignment<16>});
}
}

// ----------------------------------------------------------------------------
// K1
// ----------------------------------------------------------------------------
template <int R, int T>
static void submit_k1(sycl::queue& q, const float* qkv, const float* alpha, const float* beta,
                      const float* conv_state, const float* conv_w, const float* ssm_a,
                      const float* dt_bias, float* state, float* o, float* part,
                      const float* gate, const float* ssm_norm, float* conv_state_new,
                      const void* pf_scales, const void* pf_values) {
  constexpr int ROWS_WG = R * T;
  constexpr int S = SK / ROWS_WG;
  static_assert(S >= 1 && S * ROWS_WG == SK, "bad K1 shape");
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(NV * S * T), sycl::range<1>(T)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int wg = (int)it.get_group(0);
          const int tid = (int)it.get_local_id(0);
          const int hh = wg / S;
          const int s = wg % S;
          const int qk = hh & (NQK - 1);
          const int row0 = s * ROWS_WG + tid * R;

          // ---- 1. issue the state-row loads first
          simd<float, R * SK> st;
#pragma unroll
          for (int r = 0; r < R; r++)
            st.template select<SK, 1>(r * SK) =
                ld_state<SK>(state + (size_t)hh * SK * SK + (size_t)(row0 + r) * SK);

          // ---- 1b. hoisted v-channel conv inputs of the owned rows (same round trip)
          const int cv0 = 4096 + hh * SK + row0;  // first owned v channel
          simd<float, R> vcs0, vcs1, vcs2, vw0, vw1, vw2, vw3, vx;
          simd<uint32_t, R> voffs, voffw, voffx;
          {
            simd<uint32_t, R> lane(0, 1);
            voffs = (cv0 * 3) * 4 + lane * 12;
            voffw = (cv0 * 4) * 4 + lane * 16;
            voffx = cv0 * 4 + lane * 4;
          }
          if constexpr (K1_HOIST) {
            if constexpr (K1_COAL) {
              // cv0 is even (R=2): conv_state run is 24 B (8-B aligned), conv_w 32 B, qkv 8 B
              static_assert(R == 2, "K1_COAL owned-row loads assume R == 2");
              simd<float, 3 * R> cs = block_load<float, 3 * R>(conv_state + (size_t)cv0 * 3,
                                                               properties{alignment<8>});
              simd<float, 4 * R> cw = block_load<float, 4 * R>(conv_w + (size_t)cv0 * 4,
                                                               properties{alignment<16>});
              vcs0 = cs.template select<R, 3>(0);
              vcs1 = cs.template select<R, 3>(1);
              vcs2 = cs.template select<R, 3>(2);
              vw0 = cw.template select<R, 4>(0);
              vw1 = cw.template select<R, 4>(1);
              vw2 = cw.template select<R, 4>(2);
              vw3 = cw.template select<R, 4>(3);
              vx = block_load<float, R>(qkv + cv0, properties{alignment<8>});
            } else {
              vcs0 = gather<float, R>(conv_state, voffs);
              vcs1 = gather<float, R>(conv_state, voffs + 4);
              vcs2 = gather<float, R>(conv_state, voffs + 8);
              vw0 = gather<float, R>(conv_w, voffw);
              vw1 = gather<float, R>(conv_w, voffw + 4);
              vw2 = gather<float, R>(conv_w, voffw + 8);
              vw3 = gather<float, R>(conv_w, voffw + 12);
              vx = gather<float, R>(qkv, voffx);
            }
          }

          // ---- Y_PRE: hoisted gate / ssm_norm of the owned rows (same round trip)
          simd<float, R> gtv, nwv;
          simd<uint32_t, R> voffg;
          if constexpr (Y_PRE) {
            simd<uint32_t, R> lane(0, 1);
            voffg = (uint32_t)((hh * SK + row0) * 4) + lane * 4;
            simd<uint32_t, R> offn = (uint32_t)(row0 * 4) + lane * 4;
            if constexpr (K1_COAL) {
              gtv = block_load<float, R>(gate + hh * SK + row0, properties{alignment<8>});
              nwv = block_load<float, R>(ssm_norm + row0, properties{alignment<8>});
            } else {
              gtv = gather<float, R>(gate, voffg);
              nwv = gather<float, R>(ssm_norm, offn);
            }
          }

          // ---- ssm_out L3 prefetch (K2 row g == K1 global thread id), fire-and-forget
          auto do_prefetch = [=]() SYCL_ESIMD_FUNCTION {
            if constexpr (PF_CHUNKS > 0) {
              constexpr int NTHR = NV * S * T;
              constexpr int RPT = HIDDEN / NTHR;
#pragma unroll
              for (int rr = 0; rr < (RPT > 0 ? RPT : 1); rr++) {
                const size_t g = (size_t)it.get_global_id(0) + (size_t)rr * NTHR;
                const uint8_t* rv = (const uint8_t*)pf_values + g * KDIM;
#pragma unroll
                for (int c = 0; c < PF_CHUNKS; c++)
                  xmem::lsc_prefetch<uint64_t, 64, xmem::lsc_data_size::default_size,
                                     xmem::cache_hint::uncached, xmem::cache_hint::cached>(
                      reinterpret_cast<const uint64_t*>(rv + c * 512));
                xmem::lsc_prefetch<uint64_t, 32, xmem::lsc_data_size::default_size,
                                   xmem::cache_hint::uncached, xmem::cache_hint::cached>(
                    reinterpret_cast<const uint64_t*>((const uint8_t*)pf_scales + g * (KDIM / 32) * 2));
              }
            }
          };
          if constexpr (PF_POS == 1) do_prefetch();

          // ---- K1_GHOIST: per-head gate scalars issued with the entry batch
          float al_ = 0.f, dtb_ = 0.f, sa_ = 0.f, be_ = 0.f;
          if constexpr (K1_GHOIST) {
            al_ = alpha[hh]; dtb_ = dt_bias[hh]; sa_ = ssm_a[hh]; be_ = beta[hh];
          }

          // ---- 2. conv1d + SiLU of the q / k channels: computed once per WG, cooperatively
          constexpr int CPT = 256 / T;  // q+k channels per thread
          slm_init<256 * 4>();
          {
            const int cc = tid * CPT;                 // 0..255 index into [q128 | k128]
            const int part = cc / SK;                 // 0 = q, 1 = k
            const int c0 = part * 2048 + qk * SK + (cc % SK);
            simd<uint32_t, CPT> lane(0, 1);
            simd<uint32_t, CPT> offs = (c0 * 3) * 4 + lane * 12;
            simd<uint32_t, CPT> offw = (c0 * 4) * 4 + lane * 16;
            simd<float, CPT> cs0, cs1, cs2, w0, w1, w2, w3;
            simd<float, CPT * 3> csb;
            if constexpr (K1_COAL) {
              // c0 is a multiple of CPT (=16): runs are 16-B aligned
              csb = block_load<float, CPT * 3>(conv_state + (size_t)c0 * 3, properties{alignment<16>});
              simd<float, CPT * 4> cwb =
                  block_load<float, CPT * 4>(conv_w + (size_t)c0 * 4, properties{alignment<16>});
              cs0 = csb.template select<CPT, 3>(0);
              cs1 = csb.template select<CPT, 3>(1);
              cs2 = csb.template select<CPT, 3>(2);
              w0 = cwb.template select<CPT, 4>(0);
              w1 = cwb.template select<CPT, 4>(1);
              w2 = cwb.template select<CPT, 4>(2);
              w3 = cwb.template select<CPT, 4>(3);
            } else {
              cs0 = gather<float, CPT>(conv_state, offs);
              cs1 = gather<float, CPT>(conv_state, offs + 4);
              cs2 = gather<float, CPT>(conv_state, offs + 8);
              w0 = gather<float, CPT>(conv_w, offw);
              w1 = gather<float, CPT>(conv_w, offw + 4);
              w2 = gather<float, CPT>(conv_w, offw + 8);
              w3 = gather<float, CPT>(conv_w, offw + 12);
            }
            simd<float, CPT> x = block_load<float, CPT>(qkv + c0);
            simd<float, CPT> a = w0 * cs0 + w1 * cs1;
            a += w2 * cs2;
            a += w3 * x;
            simd<float, CPT> act = a / (1.0f + esimd::exp(-a));
            slm_block_store<float, CPT>(cc * 4, act);
            if (hh < NQK && s == 0) {   // single writer of the q/k conv state
              if constexpr (K1_COAL) {
                simd<float, CPT * 3> nb;
                nb.template select<CPT, 3>(0) = cs1;
                nb.template select<CPT, 3>(1) = cs2;
                nb.template select<CPT, 3>(2) = x;
                block_store<float, CPT * 3>(conv_state_new + (size_t)c0 * 3, nb, properties{alignment<16>});
              } else {
                scatter<float, CPT>(conv_state_new, offs, cs1);
                scatter<float, CPT>(conv_state_new, offs + 4, cs2);
                scatter<float, CPT>(conv_state_new, offs + 8, x);
              }
            }
          }
          if constexpr (!K1_HOIST) {
            static_assert(!K1_COAL, "K1_COAL requires K1_HOIST");
            vcs0 = gather<float, R>(conv_state, voffs);
            vcs1 = gather<float, R>(conv_state, voffs + 4);
            vcs2 = gather<float, R>(conv_state, voffs + 8);
            vw0 = gather<float, R>(conv_w, voffw);
            vw1 = gather<float, R>(conv_w, voffw + 4);
            vw2 = gather<float, R>(conv_w, voffw + 8);
            vw3 = gather<float, R>(conv_w, voffw + 12);
            vx = gather<float, R>(qkv, voffx);
          }
          float g_val, b_val;
          if constexpr (K1_GHOIST) {
            const float x_ = al_ + dtb_;
            const float sp = (x_ > 20.0f) ? x_ : sycl::log(1.0f + sycl::exp(x_));
            const float gl = sa_ * sp;
            g_val = sycl::exp2(gl * 1.4426950408889634f);
            b_val = 1.0f / (1.0f + sycl::exp(-be_));
          }
          barrier();
          simd<float, SK> qv = slm_block_load<float, SK>(0);
          simd<float, SK> kv_ = slm_block_load<float, SK>(SK * 4);
          // L2 normalize q, k (same op order as the baseline)
          float q_sq = detail::sum<float, float, SK>(qv * qv);
          float k_sq = detail::sum<float, float, SK>(kv_ * kv_);
          qv = qv * (1.0f / sycl::sqrt(q_sq + 1e-12f));
          kv_ = kv_ * (1.0f / sycl::sqrt(k_sq + 1e-12f));
          qv = qv * QSCALE;

          // ---- 3. gates
          if constexpr (!K1_GHOIST) {
            const float x_ = alpha[hh] + dt_bias[hh];
            const float sp = (x_ > 20.0f) ? x_ : sycl::log(1.0f + sycl::exp(x_));
            const float gl = ssm_a[hh] * sp;
            g_val = sycl::exp2(gl * 1.4426950408889634f);
            b_val = 1.0f / (1.0f + sycl::exp(-beta[hh]));
          }

          // ---- 4. v channels of the owned rows (conv + SiLU), write their conv state
          simd<float, R> v_cur;
          {
            simd<float, R> av = vw0 * vcs0 + vw1 * vcs1;
            av += vw2 * vcs2;
            av += vw3 * vx;
#pragma unroll
            for (int r = 0; r < R; r++) {
              const float acc = av[r];
              v_cur[r] = acc / (1.0f + sycl::exp(-acc));
            }
            if constexpr (K1_COAL) {
              simd<float, 3 * R> nv;
              nv.template select<R, 3>(0) = vcs1;
              nv.template select<R, 3>(1) = vcs2;
              nv.template select<R, 3>(2) = vx;
              block_store<float, 3 * R>(conv_state_new + (size_t)cv0 * 3, nv, properties{alignment<8>});
            } else {
              scatter<float, R>(conv_state_new, voffs, vcs1);
              scatter<float, R>(conv_state_new, voffs + 4, vcs2);
              scatter<float, R>(conv_state_new, voffs + 8, vx);
            }
          }

          // ---- 5. gated delta rule
          simd<float, R> kvm, ov;
#pragma unroll
          for (int r = 0; r < R; r++) {
            st.template select<SK, 1>(r * SK) *= g_val;
            kvm[r] = detail::sum<float, float, SK>(st.template select<SK, 1>(r * SK).read() * kv_);
          }
          simd<float, R> delta = (v_cur - kvm) * b_val;
#pragma unroll
          for (int r = 0; r < R; r++) {
            { const float dr = delta[r]; st.template select<SK, 1>(r * SK) += kv_ * dr; }
            ov[r] = detail::sum<float, float, SK>(st.template select<SK, 1>(r * SK).read() * qv);
          }
#pragma unroll
          for (int r = 0; r < R; r++) {
            st_state<SK>(state + (size_t)hh * SK * SK + (size_t)(row0 + r) * SK,
                         st.template select<SK, 1>(r * SK).read());
          }
          if constexpr (Y_PRE) {
            // y_pre = o * ssm_norm * sigmoid(gate); K2 scales it by the head's rs_h
            simd<float, R> gs = 1.0f / (1.0f + esimd::exp(-gtv));
            simd<float, R> yp = ov * nwv;
            yp = yp * gs;
            if constexpr (K1_COAL)
              block_store<float, R>(o + hh * SK + row0, yp, properties{alignment<8>});
            else
              scatter<float, R>(o, voffg, yp);
            part[hh * (SK / R) + s * T + tid] = detail::sum<float, float, R>(ov * ov);
          } else {
#pragma unroll
            for (int r = 0; r < R; r++) o[hh * SK + row0 + r] = ov[r];
          }
          if constexpr (PF_POS == 0) do_prefetch();
        });
  });
}

// ----------------------------------------------------------------------------
// K2
// ----------------------------------------------------------------------------
template <int... Js, class F>
SYCL_ESIMD_FUNCTION static inline void for_slots(std::integer_sequence<int, Js...>, F&& f) {
  (f(std::integral_constant<int, Js>{}), ...);
}

template <int TW, int NP, int RW, int NPRE>
SYCL_ESIMD_FUNCTION static inline void k2_body(sycl::nd_item<1> it, const float* o, const float* part,
                                              const void* scales, const void* values, float* out) {
  constexpr int COLS = KDIM / TW;                      // columns per thread (prologue)
  constexpr int CW = COLS < 128 ? COLS : 128;          // chunk width
  constexpr int NC = COLS / CW;
  static_assert(COLS % CW == 0 && 128 % CW == 0, "bad K2 chunking");
  constexpr int NB = KDIM / 512;  // 8 weight chunks of 512 per row
  constexpr int PRE = (NPRE < NB) ? NPRE : NB;
  static_assert(PRE >= 1, "bad K2_PRE");
    slm_init<KDIM * 4>();
    const int tid = (int)it.get_local_id(0);
    const int row0 = (int)it.get_global_id(0) * RW;
    const int8_t* rv = (const int8_t*)values + (size_t)row0 * KDIM;
    const sycl::half* rs = (const sycl::half*)scales + (size_t)row0 * (KDIM / 32);

    // weight ring: RW rows x PRE chunks in flight before the prologue
    simd<int8_t, 512> w[RW][PRE];
#pragma unroll
    for (int r = 0; r < RW; r++)
#pragma unroll
      for (int j = 0; j < PRE; j++)
        w[r][j] = ld_w(rv + (size_t)r * KDIM + j * 512);
    simd<sycl::half, 16> sc[RW][PRE];
    if constexpr (K2_SRING && !K2_DSC) {
#pragma unroll
      for (int r = 0; r < RW; r++)
#pragma unroll
        for (int j = 0; j < PRE; j++)
          sc[r][j] = ld_s(rs + (size_t)r * (KDIM / 32) + j * 16);
    }
    simd<sycl::half, 128> dsc[RW];
    if constexpr (K2_DSC) {
#pragma unroll
      for (int r = 0; r < RW; r++)
        dsc[r] = block_load<sycl::half, 128>(rs + (size_t)r * (KDIM / 32), properties{alignment<16>});
    }
    // prologue: y = y_pre * rs_h, rs_h from K1's partials
#pragma unroll
    for (int c = 0; c < NC; c++) {
      const int col0 = tid * COLS + c * CW;
      const int hd = col0 / SK;
      simd<float, NP> pp = block_load<float, NP>(part + hd * NP);
      const float sq = detail::sum<float, float, NP>(pp);
      const float rsq = 1.0f / sycl::sqrt(sq / 128.0f + 1e-6f);
      simd<float, CW> yp = block_load<float, CW>(o + col0);
      yp = yp * rsq;
      slm_block_store<float, CW>(col0 * 4, yp);
    }
    barrier();

    simd<float, 128> acc[RW];
#pragma unroll
    for (int r = 0; r < RW; r++) acc[r] = 0.0f;

    // one 512-wide weight chunk i from ring slot J (compile-time), refilled with chunk i+PRE if REF
    auto step = [&](const int i, auto Jc, auto REFc) SYCL_ESIMD_FUNCTION {
      constexpr int J = decltype(Jc)::value;
      constexpr bool REF = decltype(REFc)::value;
      simd<float, 16> d16[RW];
#pragma unroll
      for (int r = 0; r < RW; r++) {
        if constexpr (K2_DSC)
          d16[r] = convert<float>(dsc[r].template select<16, 1>(i * 16).read());
        else if constexpr (K2_SRING)
          d16[r] = convert<float>(sc[r][J].read());
        else
          d16[r] = convert<float>(block_load<sycl::half, 16>(rs + (size_t)r * (KDIM / 32) + i * 16,
                                                             properties{alignment<16>}));
      }
#pragma unroll
      for (int sub = 0; sub < 4; sub++) {
        simd<float, 128> yv = slm_block_load<float, 128>((i * 512 + sub * 128) * 4);
#pragma unroll
        for (int r = 0; r < RW; r++) {
          simd<float, 128> wd = convert<float>(w[r][J].template select<128, 1>(sub * 128).read());
          simd<float, 128> dexp;
          if constexpr (K2_DREP) {
            dexp = d16[r].template replicate_vs_w_hs<4, 1, 32, 0>(sub * 4);
          } else {
#pragma unroll
            for (int b4 = 0; b4 < 4; b4++) {
              const float dv = d16[r][sub * 4 + b4];
              dexp.template select<32, 1>(b4 * 32) = dv;
            }
          }
          wd = wd * dexp;
          acc[r] += wd * yv;
        }
      }
      if constexpr (REF) {
#pragma unroll
        for (int r = 0; r < RW; r++)
        {
          w[r][J] = ld_w(rv + (size_t)r * KDIM + (i + PRE) * 512);
          if constexpr (K2_SRING && !K2_DSC)
            sc[r][J] = ld_s(rs + (size_t)r * (KDIM / 32) + (i + PRE) * 16);
        }
      }
    };
    constexpr int NG = NB / PRE, REM = NB % PRE;
    // groups 0..NG-2: every refill target exists (no runtime bound test)
#if K2_DSC
#pragma unroll
#else
#pragma nounroll
#endif
    for (int g = 0; g < NG - 1; g++) {
      const int i0 = g * PRE;
      for_slots(std::make_integer_sequence<int, PRE>{}, [&](auto Jc) SYCL_ESIMD_FUNCTION {
        step(i0 + decltype(Jc)::value, Jc, std::true_type{});
      });
    }
    // last full group: refill only slots j < REM (compile-time)
    for_slots(std::make_integer_sequence<int, PRE>{}, [&](auto Jc) SYCL_ESIMD_FUNCTION {
      step((NG - 1) * PRE + decltype(Jc)::value, Jc,
           std::bool_constant<(decltype(Jc)::value < REM)>{});
    });
    // tail: REM chunks, slots 0..REM-1, no refill
    if constexpr (REM > 0) {
      for_slots(std::make_integer_sequence<int, REM>{}, [&](auto Jc) SYCL_ESIMD_FUNCTION {
        step(NG * PRE + decltype(Jc)::value, Jc, std::false_type{});
      });
    }
#pragma unroll
    for (int r = 0; r < RW; r++) out[row0 + r] = detail::sum<float, float, 128>(acc[r]);
}

template <int TW, int NP, int RW, int NPRE, int GRF2>
static void submit_k2(sycl::queue& q, const float* o, const float* part, const void* scales,
                      const void* values, float* out) {
  static_assert(Y_PRE == 1, "node 6 K2 needs the Y_PRE prologue");
  static_assert(RW >= 1 && (HIDDEN / RW) % TW == 0, "bad K2 shape");
  q.submit([&](sycl::handler& cgh) {
    if constexpr (GRF2) {
      sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
      cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(HIDDEN / RW), sycl::range<1>(TW)), props,
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                         k2_body<TW, NP, RW, NPRE>(it, o, part, scales, values, out);
                       });
    } else {
      cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(HIDDEN / RW), sycl::range<1>(TW)),
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                         k2_body<TW, NP, RW, NPRE>(it, o, part, scales, values, out);
                       });
    }
  });
}

// ----------------------------------------------------------------------------
// K1M / K2M: m rows (2..MAX_M) of the same layer in one launch each (K-M7, MTP verify).
// Row t runs exactly the default K1 / K2 arithmetic of an m = 1 call on token t at the state after rows
// 0..t-1 (the TUs build without reassociation / contraction, build.rs deterministic_fp_args), so row t is
// bit-identical to the m = 1 decode of token t. K1M keeps the owned state rows in registers across the m
// rows; the conv taps of row t are (cs0, cs1, cs2, x_0, .., x_{m-1})[t .. t+3]. K2M reads every ssm_out
// weight once for all m rows. The static_asserts pin the m = 1 configuration K1M / K2M copy.
// ----------------------------------------------------------------------------
static_assert(K1_R == 2 && K1_T == 16 && K1_HOIST == 1 && K1_COAL == 1 && Y_PRE == 1 && K1_GHOIST == 1 &&
                  K1_SHINT == 0 && PF_POS == 0 && PF_CHUNKS == 1,
              "K1M copies the default K1 arithmetic: retune K1M with K1");
static_assert(K2_DREP == 0 && K2_DSC == 0 && K2_SRING == 1 && K2_WHINT == 0,
              "K2M copies the default K2 arithmetic: retune K2M with K2");
constexpr int MAX_M = 5;
// One per-row state slot of one layer: state f32 [32][128][128] (gc.gdn_states[i] layout), then the conv
// tail f32 [8192][3] (gc.gdn_conv_states[i] layout); slot t = the state after row t.
constexpr size_t ST_F = (size_t)NV * SK * SK, CS_F = (size_t)QKV * 3, SLOT_F = ST_F + CS_F;

template <int M>
static void submit_k1_m(sycl::queue& q, const float* qkv, const float* alpha, const float* beta,
                        const float* conv_state, const float* conv_w, const float* ssm_a,
                        const float* dt_bias, float* state, float* o, float* part,
                        const float* gate, const float* ssm_norm, float* conv_state_new,
                        const void* pf_scales, const void* pf_values, float* row_states) {
  constexpr int R = 2, T = 16;
  constexpr int ROWS_WG = R * T;
  constexpr int S = SK / ROWS_WG;
  static_assert(S >= 1 && S * ROWS_WG == SK && M >= 2 && M <= MAX_M, "bad K1M shape");
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(NV * S * T), sycl::range<1>(T)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int wg = (int)it.get_group(0);
          const int tid = (int)it.get_local_id(0);
          const int hh = wg / S;
          const int s = wg % S;
          const int qk = hh & (NQK - 1);
          const int row0 = s * ROWS_WG + tid * R;

          // ---- 1. state rows (held in registers across the m rows)
          simd<float, R * SK> st;
#pragma unroll
          for (int r = 0; r < R; r++)
            st.template select<SK, 1>(r * SK) =
                ld_state<SK>(state + (size_t)hh * SK * SK + (size_t)(row0 + r) * SK);

          // ---- 1b. v-channel conv taps + inputs of every row: vseq = (cs0, cs1, cs2, x_0 .. x_{M-1})
          const int cv0 = 4096 + hh * SK + row0;
          simd<float, R> vseq[M + 3];
          simd<float, R> vw0, vw1, vw2, vw3;
          {
            simd<float, 3 * R> cs = block_load<float, 3 * R>(conv_state + (size_t)cv0 * 3,
                                                             properties{alignment<8>});
            simd<float, 4 * R> cw = block_load<float, 4 * R>(conv_w + (size_t)cv0 * 4,
                                                             properties{alignment<16>});
            vseq[0] = cs.template select<R, 3>(0);
            vseq[1] = cs.template select<R, 3>(1);
            vseq[2] = cs.template select<R, 3>(2);
            vw0 = cw.template select<R, 4>(0);
            vw1 = cw.template select<R, 4>(1);
            vw2 = cw.template select<R, 4>(2);
            vw3 = cw.template select<R, 4>(3);
#pragma unroll
            for (int t = 0; t < M; t++)
              vseq[3 + t] = block_load<float, R>(qkv + (size_t)t * QKV + cv0, properties{alignment<8>});
          }

          // ---- gate / ssm_norm of the owned rows, per-head gate scalars of every row
          simd<float, R> gtv[M];
#pragma unroll
          for (int t = 0; t < M; t++)
            gtv[t] = block_load<float, R>(gate + (size_t)t * VD + hh * SK + row0, properties{alignment<8>});
          simd<float, R> nwv = block_load<float, R>(ssm_norm + row0, properties{alignment<8>});
          float al_[M], be_[M];
#pragma unroll
          for (int t = 0; t < M; t++) { al_[t] = alpha[t * NV + hh]; be_[t] = beta[t * NV + hh]; }
          const float dtb_ = dt_bias[hh], sa_ = ssm_a[hh];

          // ---- ssm_out L3 prefetch (K2M row g == K1M global thread id), fire-and-forget
          auto do_prefetch = [=]() SYCL_ESIMD_FUNCTION {
            constexpr int NTHR = NV * S * T;
            constexpr int RPT = HIDDEN / NTHR;
#pragma unroll
            for (int rr = 0; rr < (RPT > 0 ? RPT : 1); rr++) {
              const size_t g = (size_t)it.get_global_id(0) + (size_t)rr * NTHR;
              const uint8_t* rv = (const uint8_t*)pf_values + g * KDIM;
              xmem::lsc_prefetch<uint64_t, 64, xmem::lsc_data_size::default_size,
                                 xmem::cache_hint::uncached, xmem::cache_hint::cached>(
                  reinterpret_cast<const uint64_t*>(rv));
              xmem::lsc_prefetch<uint64_t, 32, xmem::lsc_data_size::default_size,
                                 xmem::cache_hint::uncached, xmem::cache_hint::cached>(
                  reinterpret_cast<const uint64_t*>((const uint8_t*)pf_scales + g * (KDIM / 32) * 2));
            }
          };

          // ---- 2. conv1d + SiLU of the q / k channels of every row, computed once per WG into SLM
          constexpr int CPT = 256 / T;  // q+k channels per thread
          slm_init<M * 256 * 4>();
          {
            const int cc = tid * CPT;                 // 0..255 index into [q128 | k128]
            const int part_ = cc / SK;                // 0 = q, 1 = k
            const int c0 = part_ * 2048 + qk * SK + (cc % SK);
            simd<float, CPT> seq[M + 3];
            simd<float, CPT> w0, w1, w2, w3;
            {
              simd<float, CPT * 3> csb =
                  block_load<float, CPT * 3>(conv_state + (size_t)c0 * 3, properties{alignment<16>});
              simd<float, CPT * 4> cwb =
                  block_load<float, CPT * 4>(conv_w + (size_t)c0 * 4, properties{alignment<16>});
              seq[0] = csb.template select<CPT, 3>(0);
              seq[1] = csb.template select<CPT, 3>(1);
              seq[2] = csb.template select<CPT, 3>(2);
              w0 = cwb.template select<CPT, 4>(0);
              w1 = cwb.template select<CPT, 4>(1);
              w2 = cwb.template select<CPT, 4>(2);
              w3 = cwb.template select<CPT, 4>(3);
            }
#pragma unroll
            for (int t = 0; t < M; t++) seq[3 + t] = block_load<float, CPT>(qkv + (size_t)t * QKV + c0);
#pragma unroll
            for (int t = 0; t < M; t++) {
              simd<float, CPT> a = w0 * seq[t] + w1 * seq[t + 1];
              a += w2 * seq[t + 2];
              a += w3 * seq[t + 3];
              simd<float, CPT> act = a / (1.0f + esimd::exp(-a));
              slm_block_store<float, CPT>((t * 256 + cc) * 4, act);
            }
            if (hh < NQK && s == 0) {   // single writer of the q/k conv state (tail after row t)
#pragma unroll
              for (int t = 0; t < M; t++) {
                float* dst = (t == M - 1) ? conv_state_new + (size_t)c0 * 3
                                          : (row_states ? row_states + t * SLOT_F + ST_F + (size_t)c0 * 3 : nullptr);
                if (dst) {
                  simd<float, CPT * 3> nb;
                  nb.template select<CPT, 3>(0) = seq[t + 1];
                  nb.template select<CPT, 3>(1) = seq[t + 2];
                  nb.template select<CPT, 3>(2) = seq[t + 3];
                  block_store<float, CPT * 3>(dst, nb, properties{alignment<16>});
                }
              }
            }
          }
          float g_val[M], b_val[M];
#pragma unroll
          for (int t = 0; t < M; t++) {
            const float x_ = al_[t] + dtb_;
            const float sp = (x_ > 20.0f) ? x_ : sycl::log(1.0f + sycl::exp(x_));
            const float gl = sa_ * sp;
            g_val[t] = sycl::exp2(gl * 1.4426950408889634f);
            b_val[t] = 1.0f / (1.0f + sycl::exp(-be_[t]));
          }
          barrier();

#pragma unroll
          for (int t = 0; t < M; t++) {
            simd<float, SK> qv = slm_block_load<float, SK>((t * 256) * 4);
            simd<float, SK> kv_ = slm_block_load<float, SK>((t * 256 + SK) * 4);
            // L2 normalize q, k (same op order as the baseline)
            float q_sq = detail::sum<float, float, SK>(qv * qv);
            float k_sq = detail::sum<float, float, SK>(kv_ * kv_);
            qv = qv * (1.0f / sycl::sqrt(q_sq + 1e-12f));
            kv_ = kv_ * (1.0f / sycl::sqrt(k_sq + 1e-12f));
            qv = qv * QSCALE;

            // ---- 4. v channels of the owned rows (conv + SiLU)
            simd<float, R> v_cur;
            {
              simd<float, R> av = vw0 * vseq[t] + vw1 * vseq[t + 1];
              av += vw2 * vseq[t + 2];
              av += vw3 * vseq[t + 3];
#pragma unroll
              for (int r = 0; r < R; r++) {
                const float acc = av[r];
                v_cur[r] = acc / (1.0f + sycl::exp(-acc));
              }
            }

            // ---- 5. gated delta rule
            simd<float, R> kvm, ov;
#pragma unroll
            for (int r = 0; r < R; r++) {
              st.template select<SK, 1>(r * SK) *= g_val[t];
              kvm[r] = detail::sum<float, float, SK>(st.template select<SK, 1>(r * SK).read() * kv_);
            }
            simd<float, R> delta = (v_cur - kvm) * b_val[t];
#pragma unroll
            for (int r = 0; r < R; r++) {
              { const float dr = delta[r]; st.template select<SK, 1>(r * SK) += kv_ * dr; }
              ov[r] = detail::sum<float, float, SK>(st.template select<SK, 1>(r * SK).read() * qv);
            }
            // per-row state slot t (state + v conv tail after row t), rows t < M - 1 only
            if (t < M - 1 && row_states) {
              float* slot = row_states + t * SLOT_F;
#pragma unroll
              for (int r = 0; r < R; r++)
                st_state<SK>(slot + (size_t)hh * SK * SK + (size_t)(row0 + r) * SK,
                             st.template select<SK, 1>(r * SK).read());
              simd<float, 3 * R> nv;
              nv.template select<R, 3>(0) = vseq[t + 1];
              nv.template select<R, 3>(1) = vseq[t + 2];
              nv.template select<R, 3>(2) = vseq[t + 3];
              block_store<float, 3 * R>(slot + ST_F + (size_t)cv0 * 3, nv, properties{alignment<8>});
            }
            // y_pre = o * ssm_norm * sigmoid(gate); K2M scales it by the head's rs_h
            simd<float, R> gs = 1.0f / (1.0f + esimd::exp(-gtv[t]));
            simd<float, R> yp = ov * nwv;
            yp = yp * gs;
            block_store<float, R>(o + (size_t)t * VD + hh * SK + row0, yp, properties{alignment<8>});
            part[t * (NV * (SK / R)) + hh * (SK / R) + s * T + tid] = detail::sum<float, float, R>(ov * ov);
          }
          // ---- live state and conv tail after the last row
#pragma unroll
          for (int r = 0; r < R; r++)
            st_state<SK>(state + (size_t)hh * SK * SK + (size_t)(row0 + r) * SK,
                         st.template select<SK, 1>(r * SK).read());
          {
            simd<float, 3 * R> nv;
            nv.template select<R, 3>(0) = vseq[M];
            nv.template select<R, 3>(1) = vseq[M + 1];
            nv.template select<R, 3>(2) = vseq[M + 2];
            block_store<float, 3 * R>(conv_state_new + (size_t)cv0 * 3, nv, properties{alignment<8>});
          }
          do_prefetch();
        });
  });
}

// K2M: 32 WGs x 64 threads, one ssm_out row per thread, m rows of y staged in SLM (m * 16 KiB <= 80 KiB).
template <int M>
static void submit_k2_m(sycl::queue& q, const float* o, const float* part, const void* scales,
                        const void* values, float* out) {
  constexpr int TW = 64;
  constexpr int NP = SK / K1_R;                        // 64 partials per head
  constexpr int COLS = KDIM / TW;                      // 64 columns per thread (prologue), inside one head
  constexpr int NB = KDIM / 512;                       // 8 weight chunks of 512 per row
  constexpr int PRE = (K2_PRE < NB) ? K2_PRE : NB;
  static_assert(PRE >= 1 && COLS <= SK && SK % COLS == 0 && M >= 2 && M <= MAX_M, "bad K2M shape");
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(HIDDEN), sycl::range<1>(TW)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          slm_init<M * KDIM * 4>();
          const int tid = (int)it.get_local_id(0);
          const int row0 = (int)it.get_global_id(0);
          const int8_t* rv = (const int8_t*)values + (size_t)row0 * KDIM;
          const sycl::half* rs = (const sycl::half*)scales + (size_t)row0 * (KDIM / 32);

          // weight ring: PRE chunks in flight before the prologue
          simd<int8_t, 512> w[PRE];
          simd<sycl::half, 16> sc[PRE];
#pragma unroll
          for (int j = 0; j < PRE; j++) w[j] = ld_w(rv + j * 512);
#pragma unroll
          for (int j = 0; j < PRE; j++) sc[j] = ld_s(rs + j * 16);
          // prologue: y_t = y_pre_t * rs_h(t), rs_h(t) from the partials of row t
#pragma unroll
          for (int t = 0; t < M; t++) {
            const int col0 = tid * COLS;
            const int hd = col0 / SK;
            simd<float, NP> pp = block_load<float, NP>(part + t * (NV * NP) + hd * NP);
            const float sq = detail::sum<float, float, NP>(pp);
            const float rsq = 1.0f / sycl::sqrt(sq / 128.0f + 1e-6f);
            simd<float, COLS> yp = block_load<float, COLS>(o + (size_t)t * VD + col0);
            yp = yp * rsq;
            slm_block_store<float, COLS>((t * KDIM + col0) * 4, yp);
          }
          barrier();

          simd<float, 128> acc[M];
#pragma unroll
          for (int t = 0; t < M; t++) acc[t] = 0.0f;

          auto step = [&](const int i, auto Jc, auto REFc) SYCL_ESIMD_FUNCTION {
            constexpr int J = decltype(Jc)::value;
            constexpr bool REF = decltype(REFc)::value;
            simd<float, 16> d16 = convert<float>(sc[J].read());
#pragma unroll
            for (int sub = 0; sub < 4; sub++) {
              simd<float, 128> wd = convert<float>(w[J].template select<128, 1>(sub * 128).read());
              simd<float, 128> dexp;
#pragma unroll
              for (int b4 = 0; b4 < 4; b4++) {
                const float dv = d16[sub * 4 + b4];
                dexp.template select<32, 1>(b4 * 32) = dv;
              }
              wd = wd * dexp;
#pragma unroll
              for (int t = 0; t < M; t++) {
                simd<float, 128> yv = slm_block_load<float, 128>((t * KDIM + i * 512 + sub * 128) * 4);
                acc[t] += wd * yv;
              }
            }
            if constexpr (REF) {
              w[J] = ld_w(rv + (i + PRE) * 512);
              sc[J] = ld_s(rs + (i + PRE) * 16);
            }
          };
          constexpr int NG = NB / PRE, REM = NB % PRE;
#pragma nounroll
          for (int g = 0; g < NG - 1; g++) {
            const int i0 = g * PRE;
            for_slots(std::make_integer_sequence<int, PRE>{}, [&](auto Jc) SYCL_ESIMD_FUNCTION {
              step(i0 + decltype(Jc)::value, Jc, std::true_type{});
            });
          }
          for_slots(std::make_integer_sequence<int, PRE>{}, [&](auto Jc) SYCL_ESIMD_FUNCTION {
            step((NG - 1) * PRE + decltype(Jc)::value, Jc,
                 std::bool_constant<(decltype(Jc)::value < REM)>{});
          });
          if constexpr (REM > 0) {
            for_slots(std::make_integer_sequence<int, REM>{}, [&](auto Jc) SYCL_ESIMD_FUNCTION {
              step(NG * PRE + decltype(Jc)::value, Jc, std::false_type{});
            });
          }
#pragma unroll
          for (int t = 0; t < M; t++) out[(size_t)t * HIDDEN + row0] = detail::sum<float, float, 128>(acc[t]);
        });
  });
}

}  // namespace q4m_gdn_core

namespace {
inline bool q4m_gc_overlap(const void* a, size_t na, const void* b, size_t nb) {
    const uintptr_t pa = (uintptr_t)a, pb = (uintptr_t)b;
    return pa < pb + nb && pb < pa + na;
}
struct Q4mGcRange { const void* p; size_t n; };
}  // namespace

extern "C" LAIATH_API
int laiath_qwen4moe_gdn_core_decode(
    const float* qkv, const float* alpha, const float* beta, const float* gate,
    const float* conv_state, float* state, const float* conv_w,
    const float* ssm_a, const float* dt_bias, const float* ssm_norm,
    const uint16_t* ssm_out_scales, const int8_t* ssm_out_values,
    float* out, float* conv_state_new, float* o_scratch, float* part_scratch,
    int n_qk_heads, int n_v_heads, int s_k, int hidden, int m, float* row_states)
{
    using namespace q4m_gdn_core;
    if (m < 1 || m > MAX_M) return -4;
    if (m == 1) row_states = nullptr;  // no row t < m - 1: the m = 1 kernels, same bits as before
    if (row_states && ((uintptr_t)row_states & 15)) return -4;
    if (!qkv || !alpha || !beta || !gate || !conv_state || !state || !conv_w || !ssm_a || !dt_bias || !ssm_norm
        || !ssm_out_scales || !ssm_out_values || !out || !conv_state_new || !o_scratch || !part_scratch) return -4;
    if (n_qk_heads != NQK || n_v_heads != NV || s_k != SK || hidden != HIDDEN) return -4;
    const uintptr_t a16 = (uintptr_t)qkv | (uintptr_t)gate | (uintptr_t)conv_state | (uintptr_t)conv_state_new
        | (uintptr_t)state | (uintptr_t)conv_w | (uintptr_t)ssm_norm | (uintptr_t)o_scratch | (uintptr_t)part_scratch;
    const uintptr_t a64 = (uintptr_t)ssm_out_scales | (uintptr_t)ssm_out_values;
    const uintptr_t a4 = (uintptr_t)alpha | (uintptr_t)beta | (uintptr_t)ssm_a | (uintptr_t)dt_bias | (uintptr_t)out;
    if ((a16 & 15) || (a64 & 63) || (a4 & 3)) return -4;
    // Written ranges must not overlap each other or any read range (K1 / K2 read and write concurrently).
    constexpr size_t F = sizeof(float);
    const size_t M_ = (size_t)m;
    const Q4mGcRange rd[] = {
        {qkv, M_ * QKV * F}, {alpha, M_ * NV * F}, {beta, M_ * NV * F}, {gate, M_ * VD * F},
        {conv_state, (size_t)QKV * 3 * F}, {conv_w, (size_t)QKV * 4 * F}, {ssm_a, (size_t)NV * F},
        {dt_bias, (size_t)NV * F}, {ssm_norm, (size_t)SK * F},
        {ssm_out_scales, (size_t)HIDDEN * (KDIM / 32) * 2}, {ssm_out_values, (size_t)HIDDEN * KDIM}};
    // row_states: (m - 1) slots of SLOT_F floats; a null row_states is an empty range (never overlaps).
    const Q4mGcRange wr[] = {
        {state, (size_t)NV * SK * SK * F}, {out, M_ * HIDDEN * F}, {conv_state_new, (size_t)QKV * 3 * F},
        {o_scratch, M_ * VD * F}, {part_scratch, M_ * NV * (SK / K1_R) * F},
        {row_states, row_states ? (M_ - 1) * SLOT_F * F : 0}};
    for (size_t i = 0; i < sizeof(wr) / sizeof(wr[0]); i++) {
        for (size_t j = i + 1; j < sizeof(wr) / sizeof(wr[0]); j++)
            if (q4m_gc_overlap(wr[i].p, wr[i].n, wr[j].p, wr[j].n)) return -4;
        for (const auto& r : rd)
            if (q4m_gc_overlap(wr[i].p, wr[i].n, r.p, r.n)) return -4;
    }
    try {
        sycl::queue& q = get_queue();
        if (m == 1) {
            submit_k1<K1_R, K1_T>(q, qkv, alpha, beta, conv_state, conv_w, ssm_a, dt_bias, state, o_scratch,
                                  part_scratch, gate, ssm_norm, conv_state_new, ssm_out_scales, ssm_out_values);
            submit_k2<K2_TW, SK / K1_R, K2_ROWS, K2_PRE, K2_GRF>(q, o_scratch, part_scratch, ssm_out_scales,
                                                                 ssm_out_values, out);
            return 0;
        }
        auto launch = [&](auto Mc) {
            constexpr int MM = decltype(Mc)::value;
            submit_k1_m<MM>(q, qkv, alpha, beta, conv_state, conv_w, ssm_a, dt_bias, state, o_scratch,
                            part_scratch, gate, ssm_norm, conv_state_new, ssm_out_scales, ssm_out_values,
                            row_states);
            submit_k2_m<MM>(q, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out);
        };
        switch (m) {
            case 2: launch(std::integral_constant<int, 2>{}); break;
            case 3: launch(std::integral_constant<int, 3>{}); break;
            case 4: launch(std::integral_constant<int, 4>{}); break;
            default: launch(std::integral_constant<int, 5>{}); break;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe gdn core decode SYCL error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe gdn core decode error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe gdn core decode unknown error\n");
        return -3;
    }
}
