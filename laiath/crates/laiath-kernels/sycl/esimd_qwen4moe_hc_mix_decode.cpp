// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe decode hyper-connection mix steps A-E. Default: ONE persistent launch with a grid barrier
// (`fused` below; kernel_optimizer run q4m_s1perf_hc_mix_decode_ctx32k_r1, node 1). Fallback: the two
// launches phase0 + phase1 described here (kernel_optimizer run q4m_s1p_hc_chain_decode_r1, node 4, config
// P1_JPT 2 / P1_WG 4 / P1_DRAM_FIRST 0 / PF_FRAC16 14 / PF_POS 2 on node 2's phase0 R4 / T32 / KS32), taken
// when the device cannot hold all fused work-groups at once or `mixed` is not 16 B aligned. Both paths give
// the same bits. Qwen4Moe only; new symbol only. Replaces, at m = 1,
// hc = 4, hidden = 2048, low_rank = 256:
//   laiath_esimd_hc_combine_norm(mode, res, block_out, inj_prev, gamma, w_inject, xn, NULL, inj_out, 1, 4, 2048, eps)
//   laiath_qwen4moe_hc_bcde_decode(xn, w_down, w_up, lo, mixed, 4, 2048, 256)
//
//   phase0: 64 W_down work-groups of 32 threads (4 rows each) plus 4 inject work-groups (one row of
//           W_inject each, only when w_inject is set). Every WG computes the residual combine + RMS
//           statistics once, cooperatively (thread t owns chunks t and t + 32 of 128 elements), fixed-
//           order SLM reduce -> rinv[4] (same code and order in every WG, so the bits match). Down WGs
//           stage bf16_rne(xn) in SLM and run a K-split GEMV (fixed-order SLM reduce of 32 K slices),
//           epilogue silu(x / 4) -> bf16_rne -> lo_act. Inject WGs dot W_inject[k] with the unrounded f32
//           xn (fixed-order reduce over the 32 threads) -> inj_out[k]. WG 0 thread 0 publishes rinv[4].
//           Down WGs also prefetch 14/16 of W_up into L3 for phase1. phase0 only READS res.
//   phase1: hc_up GEMV, 2 hidden columns per thread, fused hc_pre epilogue -> mixed. Each thread
//           recomputes res_new / xn for its own columns of the 4 streams from res, block_out, inj_prev,
//           gamma and the published rinv, and is the only writer of those res elements (in place; the
//           launch boundary orders every phase0 read of res before any phase1 write).
// The two-launch path uses no atomics; the fused path uses atomics only for its grid-barrier arrival counter
// and the lo_act publish. Every reduction runs in a fixed order: the output is deterministic run to run.
//
// Modes (same as hc_combine_norm): 0 NORM_ONLY (res read only), 1 COMBINE
// (res[s][j] += block_out[j] * 2 / (1 + exp(-inj_prev[s] / 4))), 2 INIT (res[s][j] = block_out[j]).
// xn[s][j] = res_new[s][j] / sqrt(mean_j res_new[s][j]^2 + eps) * gamma[s * 2048 + j].
// inj_out[k] = W_inject[k] . xn (k < 4), written only when w_inject is set.
// lo[r] = bf16_rne(silu((W_down[r] . bf16_rne(xn)) / 4)); gate[i] = W_up[i] . lo;
// mixed[j] = 0.25 * sum_s xn[s][j] * sigmoid(gate[s * 2048 + j]).
//
// Layouts: res f32 [4 * 2048] (stream-major, updated in place), block_out f32 [2048], inj_prev / inj_out
// f32 [4], gamma f32 [4 * 2048], w_inject bf16 [4, 8192], w_down bf16 [256, 8192], w_up bf16 [8192, 256],
// scratch f32 [260] (lo_act [256] then rinv [4]), mixed f32 [2048]. Device pointers on the LAIATH queue.
// Returns 0, -4 bad args (no launch), -1/-2/-3 SYCL / std / foreign exception.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include "ffi.h"
#include "exec_ctx.h"

extern sycl::queue& get_queue();

namespace q4m_hc_mix {
using namespace sycl::ext::intel::esimd;
namespace xmem = sycl::ext::intel::experimental::esimd;

enum Mode : int { NORM_ONLY = 0, COMBINE = 1, INIT = 2 };

constexpr int HC = 4;
constexpr int HIDDEN = 2048;
constexpr int LOW_RANK = 256;
constexpr int WIDE = HC * HIDDEN;
constexpr int SCRATCH_F32 = LOW_RANK + HC;  // lo_act [256] + rinv [4]

constexpr int R = 4;               // W_down rows per phase0 WG
constexpr int T = 32;              // threads per phase0 WG
constexpr int KS = 32;             // K slices per row group
constexpr int RG = T / KS;         // row groups per WG
constexpr int RPT = R / RG;        // rows per thread
constexpr int VL = 128;            // elements per chunk
constexpr int NCHUNK = WIDE / VL;  // 64
constexpr int NC = NCHUNK / T;     // prologue chunks per thread
constexpr int NKC = NCHUNK / KS;   // GEMV chunks per thread per row
constexpr int NDOWN = LOW_RANK / R;
constexpr int P1_JPT = 2;          // phase1 hidden columns per thread
constexpr int P1_WG = 4;           // phase1 work-group size
constexpr int PF_FRAC16 = 14;      // sixteenths of W_up prefetched into L3 by phase0
constexpr int PF_MSG_BYTES = 512;

static_assert(T % KS == 0 && R % RG == 0 && NCHUNK % T == 0 && NCHUNK % KS == 0 && LOW_RANK % R == 0, "shape");
static_assert(KS >= 4 && T >= 32 && R <= T && HIDDEN / VL == 16, "shape");
static_assert(HIDDEN % P1_JPT == 0 && (HIDDEN / P1_JPT) % P1_WG == 0, "phase1 shape");
constexpr int OFF_XN = 0;                        // 8192 f32 (bf16-rounded xn)
constexpr int OFF_PART = WIDE * 4;               // 64 chunk slots x 4 f32
constexpr int OFF_RED = OFF_PART + NCHUNK * 16;  // max(R*KS, T) slots x 4 f32
constexpr int RED_SLOTS = (R * KS > T) ? R * KS : T;
constexpr int SLM_BYTES = OFF_RED + RED_SLOTS * 16;

template <int N>
ESIMD_INLINE simd<float, N> bf16_rne(simd<float, N> v) {
    simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> lsb = (u >> 16) & 1;
    u = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
    return u.template bit_cast_view<float>();
}
template <int N>
ESIMD_INLINE simd<float, N> bf16_up(simd<uint16_t, N> w) {
    simd<uint32_t, N> wu = convert<uint32_t>(w) << 16;
    return wu.template bit_cast_view<float>();
}

constexpr int WUP_BYTES = WIDE * LOW_RANK * 2;
constexpr int PF_MSGS = (WUP_BYTES / PF_MSG_BYTES) * PF_FRAC16 / 16;
constexpr int PF_N = PF_MSG_BYTES / 8;

template <int NPARTS>
ESIMD_INLINE void wup_prefetch(const uint8_t* wup, int part) {
    constexpr int MPT = (PF_MSGS + NPARTS - 1) / NPARTS;
#pragma unroll
    for (int k = 0; k < MPT; ++k) {
        const int m = part * MPT + k;
        if (m < PF_MSGS)
            xmem::lsc_prefetch<uint64_t, PF_N, xmem::lsc_data_size::default_size,
                               xmem::cache_hint::uncached, xmem::cache_hint::cached>(
                reinterpret_cast<const uint64_t*>(wup + (size_t)m * PF_MSG_BYTES));
    }
}

ESIMD_INLINE simd<float, HC> stream_weights(int mode, const float* inj_prev) {
    simd<float, HC> wv = 1.0f;
    if (mode == COMBINE) {
        simd<float, HC> ip = block_load<float, HC>(inj_prev);
        wv = 2.0f / (1.0f + exp(-ip * 0.25f));
    }
    return wv;
}

// res_new chunk (VL floats); mode is uniform
ESIMD_INLINE simd<float, VL> rnew_chunk(int mode, const float* resp, const simd<float, VL>& bo, float w) {
    if (mode == INIT) return bo;
    simd<float, VL> r = block_load<float, VL>(resp);
    if (mode == COMBINE) r += bo * w;
    return r;
}

void phase0(sycl::queue& q, int mode, const float* res, const float* block_out, const float* inj_prev,
            const float* gamma, const uint16_t* w_inject, const uint16_t* w_down, const uint16_t* w_up,
            float* lo_act, float* rinv_out, float* inj_out, float eps) {
    const bool has_inj = w_inject != nullptr;
    const int nwg = NDOWN + (has_inj ? HC : 0);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)nwg * T, T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<SLM_BYTES>();
            const int t = (int)it.get_local_id(0);
            const int grp = (int)it.get_group(0);
            const bool inj_wg = grp >= NDOWN;
            const int ks = t % KS;
            const int rg = t / KS;

            // 1. weight stream first (down WGs: RPT rows x NKC chunks; inject WGs: NC chunks)
            simd<uint16_t, VL> wr[RPT][NKC];
            simd<uint16_t, VL> wk[NC];
            if (!inj_wg) {
#pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    const uint16_t* wp = w_down + (size_t)(grp * R + rg * RPT + r) * WIDE;
#pragma unroll
                    for (int i = 0; i < NKC; ++i)
                        wr[r][i] = block_load<uint16_t, VL>(wp + (size_t)(ks + i * KS) * VL);
                }
            } else {
                const uint16_t* wp = w_inject + (size_t)(grp - NDOWN) * WIDE;
#pragma unroll
                for (int i = 0; i < NC; ++i) wk[i] = block_load<uint16_t, VL>(wp + (size_t)(t + i * T) * VL);
            }
            const simd<float, HC> wv = stream_weights(mode, inj_prev);

            // 2. prologue slice: this thread's NC chunks of res_new, per-chunk sum of squares -> SLM
            simd<float, VL> rn[NC];
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const int c = t + i * T;
                const int s = c >> 4;
                simd<float, VL> bo = 0.0f;
                if (mode != NORM_ONLY) bo = block_load<float, VL>(block_out + (size_t)(c & 15) * VL);
                rn[i] = rnew_chunk(mode, res + (size_t)c * VL, bo, float(wv[s]));
                simd<float, VL> sq = rn[i] * rn[i];
                simd<float, 16> a = sq.template select<16, 1>(0);
#pragma unroll
                for (int cc = 1; cc < VL / 16; ++cc) a += sq.template select<16, 1>(cc * 16);
                simd<float, 4> part = 0.0f;
                part[0] = reduce<float>(a, std::plus<>());
                slm_block_store<float, 4>((uint32_t)(OFF_PART + c * 16), part);
            }
            if (!inj_wg) {
                wup_prefetch<NDOWN * T>(reinterpret_cast<const uint8_t*>(w_up), grp * T + t);
            }
            barrier();
            simd<float, HC> ri;
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                simd<float, 64> pv = slm_block_load<float, 64>((uint32_t)(OFF_PART + s * 16 * 16));
                simd<float, 16> sv = pv.template select<16, 4>(0);
                ri[s] = reduce<float>(sv, std::plus<>());
            }
            ri = 1.0f / sqrt(ri * (1.0f / (float)HIDDEN) + eps);
            if (grp == 0 && t == 0) block_store<float, HC>(rinv_out, ri);

            if (!inj_wg) {
                // 3a. stage bf16_rne(xn) in SLM
#pragma unroll
                for (int i = 0; i < NC; ++i) {
                    const int c = t + i * T;
                    simd<float, VL> g = block_load<float, VL>(gamma + (size_t)c * VL);
                    simd<float, VL> xb = bf16_rne<VL>(rn[i] * float(ri[c >> 4]) * g);
                    slm_block_store<float, VL>((uint32_t)(OFF_XN + c * VL * 4), xb);
                }
                barrier();
                // 3b. K-split GEMV
                simd<float, 16> acc[RPT];
#pragma unroll
                for (int r = 0; r < RPT; ++r) acc[r] = 0.0f;
#pragma unroll
                for (int i = 0; i < NKC; ++i) {
                    simd<float, VL> x = slm_block_load<float, VL>((uint32_t)(OFF_XN + (ks + i * KS) * VL * 4));
#pragma unroll
                    for (int r = 0; r < RPT; ++r) {
                        simd<float, VL> p = bf16_up<VL>(wr[r][i]) * x;
#pragma unroll
                        for (int cc = 0; cc < VL / 16; ++cc) acc[r] += p.template select<16, 1>(cc * 16);
                    }
                }
#pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    simd<float, 4> part = 0.0f;
                    part[0] = reduce<float>(acc[r], std::plus<>());
                    slm_block_store<float, 4>((uint32_t)(OFF_RED + ((rg * RPT + r) * KS + ks) * 16), part);
                }
                barrier();
                if (t < R) {
                    simd<float, 4> sum = slm_block_load<float, 4>((uint32_t)(OFF_RED + t * KS * 16));
#pragma unroll
                    for (int k = 1; k < KS; ++k)
                        sum += slm_block_load<float, 4>((uint32_t)(OFF_RED + (t * KS + k) * 16));
                    simd<float, 4> x = sum * 0.25f;
                    simd<float, 4> y = bf16_rne<4>(x / (1.0f + exp(-x)));
                    lo_act[grp * R + t] = y[0];
                }
            } else {
                // 3c. inject: unrounded xn . W_inject[k], straight from registers
                simd<float, 16> acc = 0.0f;
#pragma unroll
                for (int i = 0; i < NC; ++i) {
                    const int c = t + i * T;
                    simd<float, VL> g = block_load<float, VL>(gamma + (size_t)c * VL);
                    simd<float, VL> xn = rn[i] * float(ri[c >> 4]) * g;
                    simd<float, VL> p = xn * bf16_up<VL>(wk[i]);
#pragma unroll
                    for (int cc = 0; cc < VL / 16; ++cc) acc += p.template select<16, 1>(cc * 16);
                }
                simd<float, 4> part = 0.0f;
                part[0] = reduce<float>(acc, std::plus<>());
                slm_block_store<float, 4>((uint32_t)(OFF_RED + t * 16), part);
                barrier();
                if (t == 0) {
                    simd<float, 4> sum = slm_block_load<float, 4>((uint32_t)OFF_RED);
#pragma unroll
                    for (int g2 = 1; g2 < T; ++g2) sum += slm_block_load<float, 4>((uint32_t)(OFF_RED + g2 * 16));
                    inj_out[grp - NDOWN] = sum[0];
                }
            }
        });
    });
}

template <int JPT>
ESIMD_INLINE void phase1_body(int j0, int mode, float* res, const float* block_out, const float* inj_prev,
                              const float* gamma, const uint16_t* w_up, const float* lo_act,
                              const float* rinv, float* mixed) {
    simd<uint16_t, LOW_RANK> w[JPT][HC];
#pragma unroll
    for (int jj = 0; jj < JPT; ++jj)
#pragma unroll
        for (int s = 0; s < HC; ++s)
            w[jj][s] = block_load<uint16_t, LOW_RANK>(w_up + (size_t)(s * HIDDEN + j0 + jj) * LOW_RANK);
    simd<float, LOW_RANK> lo = block_load<float, LOW_RANK>(lo_act);
    const simd<float, HC> ri = block_load<float, HC>(rinv);
    const simd<float, HC> wv = stream_weights(mode, inj_prev);
    simd<float, JPT> b = 0.0f;
    if (mode != NORM_ONLY) b = block_load<float, JPT>(block_out + j0, properties{alignment<4 * JPT>});
    simd<float, JPT> xe[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        simd<float, JPT> r;
        if (mode == INIT) {
            r = b;
        } else {
            r = block_load<float, JPT>(res + s * HIDDEN + j0, properties{alignment<4 * JPT>});
            if (mode == COMBINE) r += b * float(wv[s]);
        }
        if (mode != NORM_ONLY) block_store<float, JPT>(res + s * HIDDEN + j0, r, properties{alignment<4 * JPT>});
        simd<float, JPT> g = block_load<float, JPT>(gamma + s * HIDDEN + j0, properties{alignment<4 * JPT>});
        xe[s] = r * float(ri[s]) * g;
    }
    simd<float, JPT> out;
#pragma unroll
    for (int jj = 0; jj < JPT; ++jj) {
        simd<float, HC> gate;
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            simd<float, LOW_RANK> p = bf16_up<LOW_RANK>(w[jj][s]) * lo;
            simd<float, 16> a = p.template select<16, 1>(0);
#pragma unroll
            for (int c = 1; c < LOW_RANK / 16; ++c) a += p.template select<16, 1>(c * 16);
            gate[s] = reduce<float>(a, std::plus<>());
        }
        simd<float, HC> sig = 1.0f / (1.0f + exp(-gate));
        simd<float, HC> xv;
#pragma unroll
        for (int s = 0; s < HC; ++s) xv[s] = xe[s][jj];
        simd<float, HC> t = xv * sig;
        float acc = t[0];
        acc += t[1];
        acc += t[2];
        acc += t[3];
        out[jj] = acc * 0.25f;
    }
    block_store<float, JPT>(mixed + j0, out, properties{alignment<4 * JPT>});
}

void phase1(sycl::queue& q, int mode, float* res, const float* block_out, const float* inj_prev,
            const float* gamma, const uint16_t* w_up, const float* lo_act, const float* rinv, float* mixed) {
    constexpr int NT = HIDDEN / P1_JPT;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(NT, P1_WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            phase1_body<P1_JPT>((int)it.get_global_id(0) * P1_JPT, mode, res, block_out, inj_prev, gamma, w_up,
                                lo_act, rinv, mixed);
        });
    });
}

// ---------------------------------------------------------------------------------------------
// Single persistent launch (node 1): FNWG work-groups x T threads, all resident: the host asks the runtime
// for this kernel's co-resident work-group limit (max_num_work_groups launch query: GRF mode, SLM and
// threads per Xe core all count) and runs the two-launch path above when FNWG exceeds it. Forward progress
// also holds on a shared GPU: other work only delays the not-yet-dispatched WGs until its finite kernels
// retire, and a preempted context is restored whole. Every WG recomputes the residual
// combine + RMS statistics (same code/order as phase0, bits identical), runs a K-split W_down GEMV over its
// FR rows (double-buffered register batches, same reduction order as phase0) and publishes lo_act; the grid
// then meets at a one-poller barrier (a 64-bit monotonic arrival counter, never reset: generation =
// old / FNWG) while W_up streams into L3 / registers; after the barrier every thread runs the hc_up GEMV for
// FJ hidden columns x 4 streams (first FPRE column batches preloaded in registers) and the hc_pre epilogue.
// Atomics are used only as the arrival counter / its poll; all reductions are fixed order.
// ---------------------------------------------------------------------------------------------
#ifndef F_NWG
#define F_NWG 16
#endif
#ifndef F_RB
#define F_RB 4
#endif
#ifndef F_PRE
#define F_PRE 2
#endif
#ifndef F_PFD
#define F_PFD 1
#endif
#ifndef F_PFU
#define F_PFU 0
#endif
#ifdef F_CNT32
using CntT = uint32_t;
#else
using CntT = uint64_t;
#endif
constexpr int FNWG = F_NWG;
constexpr int FR = LOW_RANK / FNWG;      // W_down rows per WG
constexpr int FRB = F_RB;                // rows per register batch
constexpr int FNB = FR / FRB;            // batches
constexpr int FJ = HIDDEN / (FNWG * T);  // up columns per thread
constexpr int FPRE = F_PRE;              // up column batches preloaded in registers
static_assert(LOW_RANK % FNWG == 0 && FR % FRB == 0 && HIDDEN % (FNWG * T) == 0, "fused shape");
static_assert(KS == T && FNB >= 2 && FPRE >= 1 && FPRE <= FJ && FNWG >= HC, "fused shape");
constexpr int FRED_SLOTS = FR * KS;
constexpr int OFF_INJ = OFF_RED + FRED_SLOTS * 16;
constexpr int FSLM_BYTES = OFF_INJ + T * 16;
constexpr int PFD_ROWS = FR - 2 * FRB;
constexpr int PFD_MSGS = PFD_ROWS * WIDE * 2 / PF_MSG_BYTES;
constexpr int PFD_MPT = PFD_MSGS / T;
static_assert(PFD_ROWS >= 0 && (PFD_MSGS % T) == 0, "prefetch shape");

ESIMD_INLINE void pf512(const void* p) {
    xmem::lsc_prefetch<uint64_t, PF_N, xmem::lsc_data_size::default_size, xmem::cache_hint::uncached,
                       xmem::cache_hint::cached>(reinterpret_cast<const uint64_t*>(p));
}

class FusedK;  // kernel name: the host residency query looks the kernel up by it

void fused(sycl::queue& q, int mode, float* res, const float* block_out, const float* inj_prev,
           const float* gamma, const uint16_t* w_inject, const uint16_t* w_down, const uint16_t* w_up,
           float* lo_act, float* mixed, float* inj_out, float eps, uint64_t* cnt) {
    const bool has_inj = w_inject != nullptr;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<FusedK>(sycl::nd_range<1>((size_t)FNWG * T, T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<FSLM_BYTES>();
            const int t = (int)it.get_local_id(0);
            const int grp = (int)it.get_group(0);
            const int ks = t;
            const bool inj_wg = has_inj && grp < HC;
            const int j0 = (grp * T + t) * FJ;  // first hidden column of this thread's hc_up work

            // 1. first two W_down register batches (critical stream), inject rows for inject WGs
            simd<uint16_t, VL> wb[2][FRB][NKC];
            simd<uint16_t, VL> wk[NC];
#pragma unroll
            for (int b = 0; b < 2; ++b)
#pragma unroll
                for (int r = 0; r < FRB; ++r) {
                    const uint16_t* wp = w_down + (size_t)(grp * FR + b * FRB + r) * WIDE;
#pragma unroll
                    for (int i = 0; i < NKC; ++i)
                        wb[b][r][i] = block_load<uint16_t, VL>(wp + (size_t)(ks + i * KS) * VL);
                }
            if (inj_wg) {
                const uint16_t* wp = w_inject + (size_t)grp * WIDE;
#pragma unroll
                for (int i = 0; i < NC; ++i) wk[i] = block_load<uint16_t, VL>(wp + (size_t)(t + i * T) * VL);
            }
            const simd<float, HC> wv = stream_weights(mode, inj_prev);

            // 2. prologue slice: NC chunks of res_new, per-chunk sum of squares -> SLM
            simd<float, VL> rn[NC];
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const int c = t + i * T;
                const int s = c >> 4;
                simd<float, VL> bo = 0.0f;
                if (mode != NORM_ONLY) bo = block_load<float, VL>(block_out + (size_t)(c & 15) * VL);
                rn[i] = rnew_chunk(mode, res + (size_t)c * VL, bo, float(wv[s]));
                simd<float, VL> sq = rn[i] * rn[i];
                simd<float, 16> a = sq.template select<16, 1>(0);
#pragma unroll
                for (int cc = 1; cc < VL / 16; ++cc) a += sq.template select<16, 1>(cc * 16);
                simd<float, 4> part = 0.0f;
                part[0] = reduce<float>(a, std::plus<>());
                slm_block_store<float, 4>((uint32_t)(OFF_PART + c * 16), part);
            }
            simd<float, VL> gch[NC];
#pragma unroll
            for (int i = 0; i < NC; ++i) gch[i] = block_load<float, VL>(gamma + (size_t)(t + i * T) * VL);
            // 3. prefetch: remaining W_down batches, then this thread's W_up rows, into L3
            if (F_PFD) {
                const uint8_t* base = reinterpret_cast<const uint8_t*>(w_down) +
                                      (size_t)(grp * FR + 2 * FRB) * WIDE * 2;
#pragma unroll
                for (int m = 0; m < PFD_MPT; ++m) pf512(base + (size_t)(m * T + t) * PF_MSG_BYTES);
            }
            if (F_PFU == 1) {
#pragma unroll
                for (int s = 0; s < HC; ++s) {
                    const uint8_t* base = reinterpret_cast<const uint8_t*>(w_up) +
                                          (size_t)(s * HIDDEN + j0) * LOW_RANK * 2;
#pragma unroll
                    for (int k = 0; k < FJ; ++k) pf512(base + k * PF_MSG_BYTES);
                }
            }
            barrier();
            simd<float, HC> ri;
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                simd<float, 64> pv = slm_block_load<float, 64>((uint32_t)(OFF_PART + s * 16 * 16));
                simd<float, 16> sv = pv.template select<16, 4>(0);
                ri[s] = reduce<float>(sv, std::plus<>());
            }
            ri = 1.0f / sqrt(ri * (1.0f / (float)HIDDEN) + eps);

            // 4. stage bf16_rne(xn) in SLM
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const int c = t + i * T;
                simd<float, VL> xb = bf16_rne<VL>(rn[i] * float(ri[c >> 4]) * gch[i]);
                slm_block_store<float, VL>((uint32_t)(OFF_XN + c * VL * 4), xb);
            }
            barrier();

            // 5. K-split GEMV, double-buffered batches, each row refilled as soon as it is consumed
#pragma unroll
            for (int b = 0; b < FNB; ++b) {
#pragma unroll
                for (int r = 0; r < FRB; ++r) {
                    simd<float, 16> acc = 0.0f;
#pragma unroll
                    for (int i = 0; i < NKC; ++i) {
                        simd<float, VL> x = slm_block_load<float, VL>((uint32_t)(OFF_XN + (ks + i * KS) * VL * 4));
                        simd<float, VL> p = bf16_up<VL>(wb[b & 1][r][i]) * x;
#pragma unroll
                        for (int cc = 0; cc < VL / 16; ++cc) acc += p.template select<16, 1>(cc * 16);
                    }
                    if (b + 2 < FNB) {
                        const uint32_t zdep = acc.template bit_cast_view<uint32_t>()[0] & (uint32_t)(mode >> 8);
                        const uint16_t* wp = w_down + (size_t)(grp * FR + (b + 2) * FRB + r) * WIDE + zdep;
#pragma unroll
                        for (int i = 0; i < NKC; ++i)
                            wb[b & 1][r][i] = block_load<uint16_t, VL>(wp + (size_t)(ks + i * KS) * VL);
                    }
                    simd<float, 4> part = 0.0f;
                    part[0] = reduce<float>(acc, std::plus<>());
                    slm_block_store<float, 4>((uint32_t)(OFF_RED + ((b * FRB + r) * KS + ks) * 16), part);
                }
            }
            barrier();
            if (t < FR) {
                simd<float, 4> sum = slm_block_load<float, 4>((uint32_t)(OFF_RED + t * KS * 16));
#pragma unroll
                for (int k = 1; k < KS; ++k)
                    sum += slm_block_load<float, 4>((uint32_t)(OFF_RED + (t * KS + k) * 16));
                simd<float, 4> x = sum * 0.25f;
                simd<float, 4> y = bf16_rne<4>(x / (1.0f + exp(-x)));
                // lo goes out as a device-scope atomic store: a plain store is not reliably visible to the
                // other work-groups' pollers on this device (observed intermittent stale reads)
                simd<uint32_t, 1> yb = y.template select<1, 1>(0).template bit_cast_view<uint32_t>();
                atomic_update<atomic_op::store, uint32_t, 1>((uint32_t*)lo_act, simd<uint32_t, 1>((uint32_t)((grp * FR + t) * 4)), yb, simd_mask<1>(1));
            }
            fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
            barrier();
            if (F_PFU == 2) {
#pragma unroll
                for (int jj = FPRE; jj < FJ; ++jj)
#pragma unroll
                    for (int s = 0; s < HC; ++s)
                        pf512(reinterpret_cast<const uint8_t*>(w_up) +
                              (size_t)(s * HIDDEN + j0 + jj) * LOW_RANK * 2);
            }
            const simd<uint32_t, 1> zoff = 0;
            simd<CntT, 1> arrived = 0;
            if (t == 0)
                arrived = atomic_update<atomic_op::add, CntT, 1>((CntT*)cnt, zoff, simd<CntT, 1>(1),
                                                                  simd_mask<1>(1));

            // 6. work that does not need lo: W_up preload, hc_pre inputs, inject
            simd<uint16_t, LOW_RANK> w[FPRE][HC];
#pragma unroll
            for (int jj = 0; jj < FPRE; ++jj)
#pragma unroll
                for (int s = 0; s < HC; ++s)
                    w[jj][s] = block_load<uint16_t, LOW_RANK>(w_up + (size_t)(s * HIDDEN + j0 + jj) * LOW_RANK);
            simd<float, FJ> b4 = 0.0f;
            if (mode != NORM_ONLY) b4 = block_load<float, FJ>(block_out + j0, properties{alignment<4 * FJ>});
            simd<float, FJ> rnew[HC];
            simd<float, FJ> xe[HC];
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                simd<float, FJ> r;
                if (mode == INIT) {
                    r = b4;
                } else {
                    r = block_load<float, FJ>(res + s * HIDDEN + j0, properties{alignment<4 * FJ>});
                    if (mode == COMBINE) r += b4 * float(wv[s]);
                }
                rnew[s] = r;
                simd<float, FJ> g = block_load<float, FJ>(gamma + s * HIDDEN + j0, properties{alignment<4 * FJ>});
                xe[s] = r * float(ri[s]) * g;
            }
            if (inj_wg) {
                simd<float, 16> acc = 0.0f;
#pragma unroll
                for (int i = 0; i < NC; ++i) {
                    const int c = t + i * T;
                    simd<float, VL> xn = rn[i] * float(ri[c >> 4]) * gch[i];
                    simd<float, VL> p = xn * bf16_up<VL>(wk[i]);
#pragma unroll
                    for (int cc = 0; cc < VL / 16; ++cc) acc += p.template select<16, 1>(cc * 16);
                }
                simd<float, 4> part = 0.0f;
                part[0] = reduce<float>(acc, std::plus<>());
                slm_block_store<float, 4>((uint32_t)(OFF_INJ + t * 16), part);
                barrier();
                if (t == 0) {
                    simd<float, 4> sum = slm_block_load<float, 4>((uint32_t)OFF_INJ);
#pragma unroll
                    for (int g2 = 1; g2 < T; ++g2) sum += slm_block_load<float, 4>((uint32_t)(OFF_INJ + g2 * 16));
                    inj_out[grp] = sum[0];
                }
            }

            // 7. grid barrier: one poller per WG
            if (t == 0) {
                const CntT target = (arrived[0] / (CntT)FNWG + 1) * (CntT)FNWG;
                while (atomic_update<atomic_op::load, CntT, 1>((CntT*)cnt, zoff, simd_mask<1>(1))[0] < target) {
                }
                fence<fence_mask::global_coherent_fence | fence_mask::l1_flush_ro_data>();
            }
            barrier();
            simd<float, LOW_RANK> lo;
#pragma unroll
            for (int k = 0; k < LOW_RANK / 64; ++k)
                lo.template select<64, 1>(k * 64) = block_load<float, 64>(
                    lo_act + k * 64, properties{alignment<16>, cache_hint_L1<cache_hint::uncached>,
                                                cache_hint_L2<cache_hint::cached>});

            // 8. hc_up GEMV + hc_pre epilogue; res written in place only after every WG has read it
            if (mode != NORM_ONLY) {
#pragma unroll
                for (int s = 0; s < HC; ++s)
                    block_store<float, FJ>(res + s * HIDDEN + j0, rnew[s], properties{alignment<4 * FJ>});
            }
            simd<float, FJ> out;
#ifdef DBG_SKIP_D
            out = xe[0] + xe[1] + xe[2] + xe[3] + lo.template select<FJ, 1>(0);
            for (int q2 = 0; q2 < FPRE; ++q2) for (int s2 = 0; s2 < HC; ++s2) out += simd<float, FJ>(w[q2][s2].template select<FJ, 1>(0));
#else
#pragma unroll
            for (int jj = 0; jj < FJ; ++jj) {
                simd<float, HC> gate;
#pragma unroll
                for (int s = 0; s < HC; ++s) {
                    simd<float, 16> a = 0.0f;
#pragma unroll
                    for (int c4 = 0; c4 < LOW_RANK / 64; ++c4) {
                        simd<float, 64> p = bf16_up<64>(w[jj % FPRE][s].template select<64, 1>(c4 * 64)) *
                                            lo.template select<64, 1>(c4 * 64);
#pragma unroll
                        for (int c = 0; c < 4; ++c) a += p.template select<16, 1>(c * 16);
                    }
                    gate[s] = reduce<float>(a, std::plus<>());
                    if (jj + FPRE < FJ) {
                        // runtime-zero data dependency on this row's gate keeps the refill load from being hoisted
                        // above the compute (register pressure)
                        const uint32_t zdep = gate.template bit_cast_view<uint32_t>()[s] & (uint32_t)(mode >> 8);
                        w[jj % FPRE][s] = block_load<uint16_t, LOW_RANK>(
                            w_up + (size_t)(s * HIDDEN + j0 + jj + FPRE) * LOW_RANK + zdep);
                    }
                }
                simd<float, HC> sig = 1.0f / (1.0f + exp(-gate));
                simd<float, HC> xv;
#pragma unroll
                for (int s = 0; s < HC; ++s) xv[s] = xe[s][jj];
                simd<float, HC> tt = xv * sig;
                float a2 = tt[0];
                a2 += tt[1];
                a2 += tt[2];
                a2 += tt[3];
                out[jj] = a2 * 0.25f;
            }
#endif
            block_store<float, FJ>(mixed + j0, out, properties{alignment<4 * FJ>});
        });
    });
}

struct FusedEnv {
    uint64_t* cnt = nullptr;
    bool fits = false;
    sycl::context* ctx = nullptr;
    sycl::device* dev = nullptr;
};

// Arrival counter (device USM, zeroed once, never reset) and the residency check: FNWG <= the runtime's
// co-resident work-group limit of the compiled fused kernel (its actual GRF mode, SLM and threads per Xe core;
// a plain eu_count x hw_threads_per_eu bound ignores GRF mode and SLM). Any query failure -> two-launch path.
inline FusedEnv& fused_env(sycl::queue& q) {
    static std::mutex mu;
    static FusedEnv env_single;
    // Multi-card (KD2b, S9): a thread with a bound LaiathExecCtx uses its card's own counter and residency verdict
    // (owner thread only, no lock); with no context bound, the process instance under the lock as before.
    LaiathExecCtx* mc = laiath_exec_tls_ctx;
    FusedEnv& env = mc ? laiath_exec_ext<McEnvBox<FusedEnv>>(mc, &env_single).e : env_single;
    std::unique_lock<std::mutex> lk(mu, std::defer_lock);
    if (!mc) lk.lock();
    if (env.cnt && (q.get_context() != *env.ctx || q.get_device() != *env.dev)) {
        // Free the host-side context/device copies; the old cnt USM pointer is dropped, never freed
        // against a context that laiath_gpu_reset may have rebuilt (same as esimd_qwen4moe_moe_kq_decode.cpp).
        delete env.ctx; delete env.dev;
        env = FusedEnv{};
    }
    if (!env.ctx) {
        sycl::device d = q.get_device();
        bool fits = false;
        if (d.is_gpu()) {
            try {
                namespace syclex = sycl::ext::oneapi::experimental;
                auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
                    q.get_context(), {d}, {sycl::get_kernel_id<FusedK>()});
                const size_t max_wg = kb.get_kernel<FusedK>()
                    .ext_oneapi_get_info<syclex::info::kernel_queue_specific::max_num_work_groups>(
                        q, sycl::range<1>(T), (size_t)0);
                fits = (size_t)FNWG <= max_wg;
            } catch (...) {
                fits = false;
            }
        }
        uint64_t* c = nullptr;
        if (fits) {
            c = sycl::malloc_device<uint64_t>(8, q);
            if (c) q.memset(c, 0, 8 * sizeof(uint64_t)).wait();
        }
        env.cnt = c;
        env.fits = fits && c != nullptr;
        env.ctx = new sycl::context(q.get_context());
        env.dev = new sycl::device(d);
    }
    return env;
}

struct Range {
    const void* p;
    size_t n;
};

inline bool overlap(const Range& a, const Range& b) {
    if (!a.p || !b.p) return false;
    const uintptr_t a0 = (uintptr_t)a.p, b0 = (uintptr_t)b.p;
    return a0 < b0 + b.n && b0 < a0 + a.n;
}

} // namespace q4m_hc_mix

extern "C" LAIATH_API
int laiath_qwen4moe_hc_mix_decode(
    int mode, float* res, const float* block_out, const float* inj_prev, const float* gamma,
    const uint16_t* w_inject, const uint16_t* w_down, const uint16_t* w_up,
    float* scratch, float* mixed, float* inj_out, int hc, int hidden, int low_rank, float eps)
{
    using namespace q4m_hc_mix;
    if (hc != HC || hidden != HIDDEN || low_rank != LOW_RANK) return -4;
    if (mode != NORM_ONLY && mode != COMBINE && mode != INIT) return -4;
    if (!res || !gamma || !w_down || !w_up || !scratch || !mixed) return -4;
    if (mode != NORM_ONLY && !block_out) return -4;
    if (mode == COMBINE && !inj_prev) return -4;
    if (w_inject && !inj_out) return -4;
    if (!w_inject) inj_out = nullptr;
    if (!(eps > 0.0f)) return -4;
    const uintptr_t a16 = (uintptr_t)res | (uintptr_t)gamma | (uintptr_t)w_down | (uintptr_t)w_up
        | (uintptr_t)scratch | (uintptr_t)block_out | (uintptr_t)inj_prev | (uintptr_t)w_inject;
    if ((a16 & 15) || ((uintptr_t)mixed & 7) || ((uintptr_t)inj_out & 3)) return -4;
    // Written ranges (res in place, scratch, mixed, inj_out) must not overlap each other or any read range.
    constexpr size_t F = sizeof(float);
    const Range rd[] = {
        {mode != NORM_ONLY ? block_out : nullptr, (size_t)HIDDEN * F}, {mode == COMBINE ? inj_prev : nullptr, HC * F},
        {gamma, (size_t)WIDE * F}, {w_inject, (size_t)HC * WIDE * 2}, {w_down, (size_t)LOW_RANK * WIDE * 2},
        {w_up, (size_t)WIDE * LOW_RANK * 2}};
    const Range wr[] = {
        {res, (size_t)WIDE * F}, {scratch, (size_t)SCRATCH_F32 * F}, {mixed, (size_t)HIDDEN * F}, {inj_out, HC * F}};
    for (size_t i = 0; i < sizeof(wr) / sizeof(wr[0]); i++) {
        for (size_t j = i + 1; j < sizeof(wr) / sizeof(wr[0]); j++)
            if (overlap(wr[i], wr[j])) return -4;
        for (const auto& r : rd)
            if (overlap(wr[i], r)) return -4;
    }
    try {
        sycl::queue& q = get_queue();
        const FusedEnv& fe = fused_env(q);
        // fused stores mixed as 4-float blocks with alignment<16>; the API only promises 8 B for mixed
        if (fe.fits && ((uintptr_t)mixed & 15) == 0) {
            fused(q, mode, res, block_out, inj_prev, gamma, w_inject, w_down, w_up, scratch, mixed, inj_out, eps,
                  fe.cnt);
        } else {
            phase0(q, mode, res, block_out, inj_prev, gamma, w_inject, w_down, w_up, scratch, scratch + LOW_RANK,
                   inj_out, eps);
            phase1(q, mode, res, block_out, inj_prev, gamma, w_up, scratch, scratch + LOW_RANK, mixed);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe hc mix decode SYCL error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe hc mix decode error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe hc mix decode unknown error\n");
        return -3;
    }
}

// ============================================================================
// laiath_qwen4moe_hc_mix_decode_q8: Q8_0-SOA weight variant of the symbol above (kernel_optimizer run
// q4m_s1perf_hc_mix_q8_r1, node 7, winning config F_NWG 16 / F_COLMAP 1 / F_RB 4 / F_DROWS 1).
// Same op, modes, fused grid-barrier path + residency check + two-launch fallback, row/thread partition and
// fixed reduction orders as laiath_qwen4moe_hc_mix_decode; only the weight loads differ: W_inject / W_down /
// W_up are read as the LAIATH Q8_0 SOA layout (weights.rs split_q8_to_soa): per weight an fp16 scale array
// w_*_d [rows, n_in / 32] and an int8 value array w_*_q [rows, n_in], row-major, block b of row r = elements
// [32 b, 32 b + 32). Each element is dequantized in registers as w = bf16_rne(float(d) * float(q)) and used
// exactly where the bf16 kernel uses bf16_up(weight), so the outputs are bit-identical to the bf16 kernel on
// the loader-widened bf16 copies of the same Q8_0 values.
// Row count m (1..80; task item K-M5, raised by task 12-10 item KB3): m = 1 is the decode call; m >= 2 runs the
// row-tiled ONE-launch kernel of esimd_qwen4moe_hc_mix_mrow.cpp (q4m_hc_mrow::launch_rows_q8) that reads the
// weights once for all m rows (-5 when its 16-WG grid cannot be co-resident, no launch). Row r uses
// res + r * 8192, block_out + r * 2048, inj_prev / inj_out + r * 4, scratch + r * 260, mixed + r * 2048 and
// gives the bits of an m = 1 call on that row. Why m extends this entry rather than adding one: same op, same
// weights, same argument contract; only the row loop differs (plan rule "Reuse before new kernel/FFI").
// Layouts: w_inject_d fp16 [4, 256], w_inject_q int8 [4, 8192], w_down_d fp16 [256, 256], w_down_q int8
// [256, 8192], w_up_d fp16 [8192, 8], w_up_q int8 [8192, 256]; all other buffers as above. w_inject_d and
// w_inject_q both null = no inject; exactly one null = -4. Every scale and value array must be 16 B aligned.
// Returns 0, -4 bad args (no launch), -1/-2/-3 SYCL / std / foreign exception.
// The tuning macros of the bf16 path are reset so the Q8 path compiles with its own measured config.
// ============================================================================
#undef F_NWG
#undef F_RB
#undef F_PRE
#undef F_PFD
#undef F_PFU
#define F_NWG 16
#define F_COLMAP 1
#define F_RB 4
#define F_DROWS 1

// row-tiled m-row kernel (esimd_qwen4moe_hc_mix_mrow.cpp), used for m >= 2
namespace q4m_hc_mrow {
int launch_rows_q8(sycl::queue& q, int mode, int m, float* res, const float* block_out, const float* inj_prev,
                   const float* gamma, const uint16_t* wid, const int8_t* wiq, const uint16_t* wdd, const int8_t* wdq,
                   const uint16_t* wud, const int8_t* wuq, float* lo_act, int lo_stride, float* mixed, float* inj_out,
                   float eps);
} // namespace q4m_hc_mrow

namespace q4m_hc_mix_q8 {
using namespace sycl::ext::intel::esimd;
namespace xmem = sycl::ext::intel::experimental::esimd;

enum Mode : int { NORM_ONLY = 0, COMBINE = 1, INIT = 2 };

constexpr int HC = 4;
constexpr int HIDDEN = 2048;
constexpr int LOW_RANK = 256;
constexpr int WIDE = HC * HIDDEN;
constexpr int SCRATCH_F32 = LOW_RANK + HC;  // lo_act [256] + rinv [4]
constexpr int GS = 32;                      // Q8_0 block
constexpr int DROW = WIDE / GS;             // fp16 scales per W_down / W_inject row (256)
constexpr int UROW = LOW_RANK / GS;         // fp16 scales per W_up row (8)

constexpr int R = 4;               // W_down rows per phase0 WG
constexpr int T = 32;              // threads per WG
constexpr int KS = 32;             // K slices per row group
constexpr int RG = T / KS;
constexpr int RPT = R / RG;
constexpr int VL = 128;            // elements per chunk (= 4 Q8_0 blocks)
constexpr int NCHUNK = WIDE / VL;  // 64
constexpr int NC = NCHUNK / T;     // prologue chunks per thread
constexpr int NKC = NCHUNK / KS;   // GEMV chunks per thread per row
constexpr int NDOWN = LOW_RANK / R;
constexpr int P1_JPT = 2;
constexpr int P1_WG = 4;
constexpr int PF_FRAC16 = 14;
constexpr int PF_MSG_BYTES = 512;

static_assert(T % KS == 0 && R % RG == 0 && NCHUNK % T == 0 && NCHUNK % KS == 0 && LOW_RANK % R == 0, "shape");
static_assert(KS >= 4 && T >= 32 && R <= T && HIDDEN / VL == 16 && NC == 2 && NKC == 2, "shape");
static_assert(HIDDEN % P1_JPT == 0 && (HIDDEN / P1_JPT) % P1_WG == 0, "phase1 shape");
constexpr int OFF_XN = 0;
constexpr int OFF_PART = WIDE * 4;
constexpr int OFF_RED = OFF_PART + NCHUNK * 16;
constexpr int RED_SLOTS = (R * KS > T) ? R * KS : T;
constexpr int SLM_BYTES = OFF_RED + RED_SLOTS * 16;

template <int N>
ESIMD_INLINE simd<float, N> bf16_rne(simd<float, N> v) {
    simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> lsb = (u >> 16) & 1;
    u = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
    return u.template bit_cast_view<float>();
}
// fp16 scale words -> f32
template <int N>
ESIMD_INLINE simd<float, N> h2f(simd<uint16_t, N> d) {
    simd<sycl::half, N> h = d.template bit_cast_view<sycl::half>();
    return convert<float>(h);
}
// Q8_0 dequant, bf16-rounded (the engine loader's widening d*q -> f32 -> bf16 RNE): N int8 + N / 32 f32 scales
template <int N>
ESIMD_INLINE simd<float, N> deq(simd<int8_t, N> q, simd<float, N / GS> s) {
    simd<float, N> sc = s.template replicate_vs_w_hs<N / GS, 1, GS, 0>(0);
    return bf16_rne<N>(convert<float>(q) * sc);
}

ESIMD_INLINE simd<float, HC> stream_weights(int mode, const float* inj_prev) {
    simd<float, HC> wv = 1.0f;
    if (mode == COMBINE) {
        simd<float, HC> ip = block_load<float, HC>(inj_prev);
        wv = 2.0f / (1.0f + exp(-ip * 0.25f));
    }
    return wv;
}

ESIMD_INLINE simd<float, VL> rnew_chunk(int mode, const float* resp, const simd<float, VL>& bo, float w) {
    if (mode == INIT) return bo;
    simd<float, VL> r = block_load<float, VL>(resp);
    if (mode == COMBINE) r += bo * w;
    return r;
}

ESIMD_INLINE simd<int8_t, VL> ldq128(const int8_t* p) {
    return block_load<int8_t, VL>(p, properties{alignment<16>});
}
ESIMD_INLINE simd<float, 4> lds4(const uint16_t* p) {  // 4 fp16 scales (one 128-element chunk), 8 B aligned
    return h2f<4>(block_load<uint16_t, 4>(p, properties{alignment<8>}));
}
// phase1 / phase1m res store: N lanes of a 4 B scatter, not an N * 4 B block store. On the Arc 140V spir64 JIT
// image the block_store<float, 2> (alignment 8) of the INIT slice s = 0 wrote each store's own destination address
// instead of r (kernel ULT r2r_qwen4moe_hc_mix_decode_q8_mrow); same values, same element order, so bits are unchanged.
template <int N>
ESIMD_INLINE void st_cols(float* p, simd<float, N> v) {
    simd<uint32_t, N> off(0, sizeof(float));
    scatter<float, N>(p, off, v);
}

// ---------------------------------------------------------------------------------------------
// Two-launch fallback (same structure and bits as the bf16 kernel's phase0 / phase1)
// ---------------------------------------------------------------------------------------------
constexpr int WUP_BYTES = WIDE * LOW_RANK;  // int8 values
constexpr int PF_MSGS = (WUP_BYTES / PF_MSG_BYTES) * PF_FRAC16 / 16;
constexpr int PF_N = PF_MSG_BYTES / 8;

template <int NPARTS>
ESIMD_INLINE void wup_prefetch(const uint8_t* wup, int part) {
    constexpr int MPT = (PF_MSGS + NPARTS - 1) / NPARTS;
#pragma unroll
    for (int k = 0; k < MPT; ++k) {
        const int m = part * MPT + k;
        if (m < PF_MSGS)
            xmem::lsc_prefetch<uint64_t, PF_N, xmem::lsc_data_size::default_size, xmem::cache_hint::uncached,
                               xmem::cache_hint::cached>(
                reinterpret_cast<const uint64_t*>(wup + (size_t)m * PF_MSG_BYTES));
    }
}

void phase0(sycl::queue& q, int mode, const float* res, const float* block_out, const float* inj_prev,
            const float* gamma, const uint16_t* wid, const int8_t* wiq, const uint16_t* wdd, const int8_t* wdq,
            const int8_t* wuq, float* lo_act, float* rinv_out, float* inj_out, float eps) {
    const bool has_inj = wiq != nullptr;
    const int nwg = NDOWN + (has_inj ? HC : 0);
    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)nwg * T, T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<SLM_BYTES>();
            const int t = (int)it.get_local_id(0);
            const int grp = (int)it.get_group(0);
            const bool inj_wg = grp >= NDOWN;
            const int ks = t % KS;
            const int rg = t / KS;

            simd<int8_t, VL> wr[RPT][NKC];
            simd<int8_t, VL> wk[NC];
            if (!inj_wg) {
#pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    const int8_t* wp = wdq + (size_t)(grp * R + rg * RPT + r) * WIDE;
#pragma unroll
                    for (int i = 0; i < NKC; ++i) wr[r][i] = ldq128(wp + (size_t)(ks + i * KS) * VL);
                }
            } else {
                const int8_t* wp = wiq + (size_t)(grp - NDOWN) * WIDE;
#pragma unroll
                for (int i = 0; i < NC; ++i) wk[i] = ldq128(wp + (size_t)(t + i * T) * VL);
            }
            const simd<float, HC> wv = stream_weights(mode, inj_prev);

            simd<float, VL> rn[NC];
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const int c = t + i * T;
                const int s = c >> 4;
                simd<float, VL> bo = 0.0f;
                if (mode != NORM_ONLY) bo = block_load<float, VL>(block_out + (size_t)(c & 15) * VL);
                rn[i] = rnew_chunk(mode, res + (size_t)c * VL, bo, float(wv[s]));
                simd<float, VL> sq = rn[i] * rn[i];
                simd<float, 16> a = sq.template select<16, 1>(0);
#pragma unroll
                for (int cc = 1; cc < VL / 16; ++cc) a += sq.template select<16, 1>(cc * 16);
                simd<float, 4> part = 0.0f;
                part[0] = reduce<float>(a, std::plus<>());
                slm_block_store<float, 4>((uint32_t)(OFF_PART + c * 16), part);
            }
            if (!inj_wg) wup_prefetch<NDOWN * T>(reinterpret_cast<const uint8_t*>(wuq), grp * T + t);
            barrier();
            simd<float, HC> ri;
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                simd<float, 64> pv = slm_block_load<float, 64>((uint32_t)(OFF_PART + s * 16 * 16));
                simd<float, 16> sv = pv.template select<16, 4>(0);
                ri[s] = reduce<float>(sv, std::plus<>());
            }
            ri = 1.0f / sqrt(ri * (1.0f / (float)HIDDEN) + eps);
            if (grp == 0 && t == 0) block_store<float, HC>(rinv_out, ri);

            if (!inj_wg) {
#pragma unroll
                for (int i = 0; i < NC; ++i) {
                    const int c = t + i * T;
                    simd<float, VL> g = block_load<float, VL>(gamma + (size_t)c * VL);
                    simd<float, VL> xb = bf16_rne<VL>(rn[i] * float(ri[c >> 4]) * g);
                    slm_block_store<float, VL>((uint32_t)(OFF_XN + c * VL * 4), xb);
                }
                barrier();
                simd<float, 16> acc[RPT];
#pragma unroll
                for (int r = 0; r < RPT; ++r) acc[r] = 0.0f;
#pragma unroll
                for (int i = 0; i < NKC; ++i) {
                    simd<float, VL> x = slm_block_load<float, VL>((uint32_t)(OFF_XN + (ks + i * KS) * VL * 4));
#pragma unroll
                    for (int r = 0; r < RPT; ++r) {
                        const size_t row = (size_t)(grp * R + rg * RPT + r);
                        simd<float, 4> s4 = lds4(wdd + row * DROW + (size_t)(ks + i * KS) * 4);
                        simd<float, VL> p = deq<VL>(wr[r][i], s4) * x;
#pragma unroll
                        for (int cc = 0; cc < VL / 16; ++cc) acc[r] += p.template select<16, 1>(cc * 16);
                    }
                }
#pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    simd<float, 4> part = 0.0f;
                    part[0] = reduce<float>(acc[r], std::plus<>());
                    slm_block_store<float, 4>((uint32_t)(OFF_RED + ((rg * RPT + r) * KS + ks) * 16), part);
                }
                barrier();
                if (t < R) {
                    simd<float, 4> sum = slm_block_load<float, 4>((uint32_t)(OFF_RED + t * KS * 16));
#pragma unroll
                    for (int k = 1; k < KS; ++k)
                        sum += slm_block_load<float, 4>((uint32_t)(OFF_RED + (t * KS + k) * 16));
                    simd<float, 4> x = sum * 0.25f;
                    simd<float, 4> y = bf16_rne<4>(x / (1.0f + exp(-x)));
                    lo_act[grp * R + t] = y[0];
                }
            } else {
                simd<float, 16> acc = 0.0f;
#pragma unroll
                for (int i = 0; i < NC; ++i) {
                    const int c = t + i * T;
                    simd<float, VL> g = block_load<float, VL>(gamma + (size_t)c * VL);
                    simd<float, VL> xn = rn[i] * float(ri[c >> 4]) * g;
                    simd<float, 4> s4 = lds4(wid + (size_t)(grp - NDOWN) * DROW + (size_t)c * 4);
                    simd<float, VL> p = xn * deq<VL>(wk[i], s4);
#pragma unroll
                    for (int cc = 0; cc < VL / 16; ++cc) acc += p.template select<16, 1>(cc * 16);
                }
                simd<float, 4> part = 0.0f;
                part[0] = reduce<float>(acc, std::plus<>());
                slm_block_store<float, 4>((uint32_t)(OFF_RED + t * 16), part);
                barrier();
                if (t == 0) {
                    simd<float, 4> sum = slm_block_load<float, 4>((uint32_t)OFF_RED);
#pragma unroll
                    for (int g2 = 1; g2 < T; ++g2) sum += slm_block_load<float, 4>((uint32_t)(OFF_RED + g2 * 16));
                    inj_out[grp - NDOWN] = sum[0];
                }
            }
        });
    });
}

template <int JPT>
ESIMD_INLINE void phase1_body(int j0, int mode, float* res, const float* block_out, const float* inj_prev,
                              const float* gamma, const uint16_t* wud, const int8_t* wuq, const float* lo_act,
                              const float* rinv, float* mixed) {
    simd<int8_t, LOW_RANK> w[JPT][HC];
    simd<float, UROW> ws[JPT][HC];
#pragma unroll
    for (int jj = 0; jj < JPT; ++jj)
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const size_t row = (size_t)(s * HIDDEN + j0 + jj);
            w[jj][s] = block_load<int8_t, LOW_RANK>(wuq + row * LOW_RANK, properties{alignment<16>});
            ws[jj][s] = h2f<UROW>(block_load<uint16_t, UROW>(wud + row * UROW, properties{alignment<16>}));
        }
    simd<float, LOW_RANK> lo = block_load<float, LOW_RANK>(lo_act);
    const simd<float, HC> ri = block_load<float, HC>(rinv);
    const simd<float, HC> wv = stream_weights(mode, inj_prev);
    simd<float, JPT> b = 0.0f;
    if (mode != NORM_ONLY) b = block_load<float, JPT>(block_out + j0, properties{alignment<4 * JPT>});
    simd<float, JPT> xe[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        simd<float, JPT> r;
        if (mode == INIT) {
            r = b;
        } else {
            r = block_load<float, JPT>(res + s * HIDDEN + j0, properties{alignment<4 * JPT>});
            if (mode == COMBINE) r += b * float(wv[s]);
        }
        if (mode != NORM_ONLY) st_cols<JPT>(res + s * HIDDEN + j0, r);
        simd<float, JPT> g = block_load<float, JPT>(gamma + s * HIDDEN + j0, properties{alignment<4 * JPT>});
        xe[s] = r * float(ri[s]) * g;
    }
    simd<float, JPT> out;
#pragma unroll
    for (int jj = 0; jj < JPT; ++jj) {
        simd<float, HC> gate;
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            simd<float, LOW_RANK> p = deq<LOW_RANK>(w[jj][s], ws[jj][s]) * lo;
            simd<float, 16> a = p.template select<16, 1>(0);
#pragma unroll
            for (int c = 1; c < LOW_RANK / 16; ++c) a += p.template select<16, 1>(c * 16);
            gate[s] = reduce<float>(a, std::plus<>());
        }
        simd<float, HC> sig = 1.0f / (1.0f + exp(-gate));
        simd<float, HC> xv;
#pragma unroll
        for (int s = 0; s < HC; ++s) xv[s] = xe[s][jj];
        simd<float, HC> t = xv * sig;
        float acc = t[0];
        acc += t[1];
        acc += t[2];
        acc += t[3];
        out[jj] = acc * 0.25f;
    }
    block_store<float, JPT>(mixed + j0, out, properties{alignment<4 * JPT>});
}

void phase1(sycl::queue& q, int mode, float* res, const float* block_out, const float* inj_prev,
            const float* gamma, const uint16_t* wud, const int8_t* wuq, const float* lo_act, const float* rinv,
            float* mixed) {
    constexpr int NT = HIDDEN / P1_JPT;
    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(NT, P1_WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            phase1_body<P1_JPT>((int)it.get_global_id(0) * P1_JPT, mode, res, block_out, inj_prev, gamma, wud, wuq,
                                lo_act, rinv, mixed);
        });
    });
}

// m >= 2 rows (task 12-10 item KB3; replaces the K-M5 two-launch phase0m / phase1m pair): the row-tiled one-launch
// kernel of esimd_qwen4moe_hc_mix_mrow.cpp (launch_r), lo_act rows at stride SCRATCH_F32. Row r is bit-identical
// to an m = 1 call on row r. Returns 0 or -5 (grid not co-resident, no launch).
constexpr int MROWS = 80;  // largest row count (task 12-10 BATCH_ROWS_MAX)

// ---------------------------------------------------------------------------------------------
// Single persistent launch (grid barrier), see the bf16 kernel's header comment for the protocol.
// ---------------------------------------------------------------------------------------------
#ifndef F_NWG
#define F_NWG 16
#endif
#ifndef F_RB
#define F_RB 4
#endif
#ifndef F_PRE
#define F_PRE 2
#endif
#ifndef F_PFD
#define F_PFD 1
#endif
#ifndef F_PFU
#define F_PFU 0
#endif
#ifndef F_REDV
#define F_REDV 0
#endif
#ifndef F_LOR
#define F_LOR 0
#endif
#ifndef F_WDH
#define F_WDH 0
#endif
#ifndef F_WUH
#define F_WUH 0
#endif
#ifndef F_LOB
#define F_LOB 1
#endif
using CntT = uint64_t;
#ifndef F_FPG
#define F_FPG 0
#endif
#ifndef F_FPE
#define F_FPE 0
#endif
#ifndef F_XEF
#define F_XEF 0
#endif
#ifndef F_MST
#define F_MST 0
#endif
#ifndef F_GINL
#define F_GINL 0
#endif
#ifndef F_GFMA
#define F_GFMA 0
#endif
#ifndef F_CLAMP
#define F_CLAMP 0
#endif
#ifndef F_COLMAP
#define F_COLMAP 1
#endif
#ifndef F_DROWS
#define F_DROWS 0
#endif
constexpr int FNWG = F_NWG;
constexpr int FRMAX = (LOW_RANK + FNWG - 1) / FNWG;                 // W_down rows of the widest WG
constexpr int FREM = LOW_RANK - FNWG * (FRMAX - 1);                  // WGs 0..FREM-1 carry FRMAX rows, the rest FRMAX-1
constexpr int FRMIN = (FREM == FNWG) ? FRMAX : FRMAX - 1;
constexpr int FRB = F_RB;
constexpr int FNB = (FRMAX + FRB - 1) / FRB;
constexpr int NV = FNWG * T;                                         // threads in the grid
constexpr int NCMAX = (HIDDEN + NV - 1) / NV;                        // W_up columns of the widest thread
constexpr int NCREM = HIDDEN - NV * (NCMAX - 1);                     // threads 0..NCREM-1 carry NCMAX columns
constexpr int FPRE = F_PRE;
constexpr int NCP = NCMAX <= 2 ? 2 : (NCMAX <= 4 ? 4 : 8);
static_assert(NCMAX >= FPRE && FPRE == 2, "column preload");
static_assert(2 * FRB <= FRMIN && FNB >= 2 && FNWG >= HC && FRMAX <= 16, "fused shape");
static_assert(KS == T, "fused shape");
constexpr int FRED_SLOTS = FRMAX * KS;
constexpr int OFF_INJ = OFF_RED + FRED_SLOTS * 16;
constexpr int FSLM_BYTES = OFF_INJ + T * 16;
constexpr int PFD_ROWS = FRMAX - 2 * FRB;
constexpr int PFD_MPT = (PFD_ROWS * 16 + T - 1) / T;
constexpr int NGL = 32;  // W_down scale gather lanes per thread (row = lane >> 1, chunk = lane & 1)
static_assert(FRMAX * NKC <= NGL, "scale gather width");

// W_down row ownership: WG grp's local row lr -> global row
ESIMD_INLINE int fnrows(int grp) { return grp < FREM ? FRMAX : FRMAX - 1; }
ESIMD_INLINE int frow(int grp, int lr) {
    if constexpr (F_DROWS == 0) {
        const int base = grp < FREM ? grp * FRMAX : FREM * FRMAX + (grp - FREM) * (FRMAX - 1);
        return base + lr;
    } else {
        return lr * FNWG + grp;
    }
}
// W_up column ownership: thread v's c-th column
ESIMD_INLINE int fncols(int v) {
    if constexpr (NCREM == NV) return NCMAX;
    else return v < NCREM ? NCMAX : NCMAX - 1;
}
ESIMD_INLINE int fcol(int v, int c) {
    if constexpr (F_COLMAP == 0) {
        return v + NV * c;
    } else {
        const int base = v < NCREM ? v * NCMAX : NCREM * NCMAX + (v - NCREM) * (NCMAX - 1);
        return base + c;
    }
}

// weight-load cache-hint variants (H): 0 default, 1 L1 uncached + L2 cached, 2 L1 streaming + L2 cached,
// 3 L1 uncached + L2 uncached, 4 L1 streaming + L2 uncached (this toolchain exposes L1/L2 hints only)
template <int N, int H>
ESIMD_INLINE simd<int8_t, N> ldq_h(const int8_t* p) {
    if constexpr (H == 0)
        return block_load<int8_t, N>(p, properties{alignment<16>});
    else if constexpr (H == 1)
        return block_load<int8_t, N>(p, properties{alignment<16>, cache_hint_L1<cache_hint::uncached>,
                                                   cache_hint_L2<cache_hint::cached>});
    else if constexpr (H == 2)
        return block_load<int8_t, N>(p, properties{alignment<16>, cache_hint_L1<cache_hint::streaming>,
                                                   cache_hint_L2<cache_hint::cached>});
    else if constexpr (H == 3)
        return block_load<int8_t, N>(p, properties{alignment<16>, cache_hint_L1<cache_hint::uncached>,
                                                   cache_hint_L2<cache_hint::uncached>});
    else
        return block_load<int8_t, N>(p, properties{alignment<16>, cache_hint_L1<cache_hint::streaming>,
                                                   cache_hint_L2<cache_hint::uncached>});
}
template <int N, int H>
ESIMD_INLINE simd<uint16_t, N> lds_h(const uint16_t* p) {
    if constexpr (H == 0)
        return block_load<uint16_t, N>(p, properties{alignment<16>});
    else if constexpr (H == 1)
        return block_load<uint16_t, N>(p, properties{alignment<16>, cache_hint_L1<cache_hint::uncached>,
                                                     cache_hint_L2<cache_hint::cached>});
    else if constexpr (H == 2)
        return block_load<uint16_t, N>(p, properties{alignment<16>, cache_hint_L1<cache_hint::streaming>,
                                                     cache_hint_L2<cache_hint::cached>});
    else if constexpr (H == 3)
        return block_load<uint16_t, N>(p, properties{alignment<16>, cache_hint_L1<cache_hint::uncached>,
                                                     cache_hint_L2<cache_hint::uncached>});
    else
        return block_load<uint16_t, N>(p, properties{alignment<16>, cache_hint_L1<cache_hint::streaming>,
                                                     cache_hint_L2<cache_hint::uncached>});
}
// sum of the KS = 32 partials of one row (16 B SLM slots, lane 0 used), same sequential order k = 0..31 as the
// per-slot loop (sum = p0; sum += p1; ...), partials fetched with one (or two) wide SLM loads
ESIMD_INLINE simd<float, 4> red32(uint32_t off) {
    if constexpr (F_REDV == 0) {
        simd<float, 4> sum = slm_block_load<float, 4>(off);
#pragma unroll
        for (int k = 1; k < KS; ++k) sum += slm_block_load<float, 4>(off + (uint32_t)(k * 16));
        return sum;
    } else if constexpr (F_LOR == 0) {
        simd<float, 128> v = slm_block_load<float, 128>(off);
        simd<float, 4> sum = v.template select<4, 1>(0);
#pragma unroll
        for (int k = 1; k < KS; ++k) sum += v.template select<4, 1>(4 * k);
        return sum;
    } else {
        simd<float, 64> v0 = slm_block_load<float, 64>(off);
        simd<float, 64> v1 = slm_block_load<float, 64>(off + 256u);
        simd<float, 4> sum = v0.template select<4, 1>(0);
#pragma unroll
        for (int k = 1; k < 16; ++k) sum += v0.template select<4, 1>(4 * k);
#pragma unroll
        for (int k = 16; k < KS; ++k) sum += v1.template select<4, 1>(4 * (k - 16));
        return sum;
    }
}

ESIMD_INLINE void pf512(const void* p) {
    xmem::lsc_prefetch<uint64_t, PF_N, xmem::lsc_data_size::default_size, xmem::cache_hint::uncached,
                       xmem::cache_hint::cached>(reinterpret_cast<const uint64_t*>(p));
}

class FusedQ8K;  // kernel name: the host residency query looks the kernel up by it

// one W_up row dot lo (16-lane running sum over 64-element chunks, then one reduce): the single shared gate routine
ESIMD_INLINE float gate_one(simd<int8_t, LOW_RANK> w, simd<uint16_t, UROW> wsc,
                            simd<float, LOW_RANK> lo) {
#if F_FPG == 1
#pragma clang fp contract(off)
#elif F_FPG == 2
#pragma clang fp contract(fast)
#elif F_FPG == 3
#pragma clang fp reassociate(off)
#elif F_FPG == 4
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
#endif
    simd<float, 16> a = 0.0f;
#pragma unroll
    for (int c4 = 0; c4 < LOW_RANK / 64; ++c4) {
        simd<uint16_t, 2> s2h = wsc.template select<2, 1>(c4 * 2);
        simd<int8_t, 64> q64 = w.template select<64, 1>(c4 * 64);
        simd<float, 64> p = deq<64>(q64, h2f<2>(s2h)) * lo.template select<64, 1>(c4 * 64);
#pragma unroll
        for (int c = 0; c < 4; ++c) a += p.template select<16, 1>(c * 16);
    }
    return reduce<float>(a, std::plus<>());
}

void fused(sycl::queue& q, int mode, float* res, const float* block_out, const float* inj_prev,
           const float* gamma, const uint16_t* wid, const int8_t* wiq, const uint16_t* wdd, const int8_t* wdq,
           const uint16_t* wud, const int8_t* wuq, float* lo_act, float* mixed, float* inj_out, float eps,
           uint64_t* cnt) {
    const bool has_inj = wiq != nullptr;
    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
        h.parallel_for<FusedQ8K>(sycl::nd_range<1>((size_t)FNWG * T, T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<FSLM_BYTES>();
            const int t = (int)it.get_local_id(0);
            const int grp = (int)it.get_group(0);
            const int ks = t;
            const bool inj_wg = has_inj && grp < HC;
            const int v = grp * T + t;
            const int nrows = fnrows(grp);
            const int ncol_real = fncols(v);
            const int ncol = F_CLAMP ? NCMAX : ncol_real;  // F_CLAMP: straight-line code, surplus column = repeat of the last valid one

            // 1. first two W_down value batches (critical stream), all of this thread's W_down scales (one
            //    gather), inject rows for inject WGs
            simd<int8_t, VL> wb[2][FRB][NKC];
            simd<int8_t, VL> wk[NC];
#pragma unroll
            for (int b = 0; b < 2; ++b)
#pragma unroll
                for (int r = 0; r < FRB; ++r) {
                    const int8_t* wp = wdq + (size_t)frow(grp, b * FRB + r) * WIDE;
#pragma unroll
                    for (int i = 0; i < NKC; ++i) wb[b][r][i] = ldq_h<VL, F_WDH>(wp + (size_t)(ks + i * KS) * VL);
                }
            simd<uint16_t, NGL * 4> dsc;
            {
                simd<uint32_t, NGL> lane(0, 1);
                simd<uint32_t, NGL> lr = lane >> 1;
                lr = merge(simd<uint32_t, NGL>((uint32_t)(nrows - 1)), lr, lr > (uint32_t)(nrows - 1));
                simd<uint32_t, NGL> row;
                if constexpr (F_DROWS == 0) {
                    row = lr + (uint32_t)frow(grp, 0);
                } else {
                    row = lr * (uint32_t)FNWG + (uint32_t)grp;
                }
                simd<uint32_t, NGL> off = row * (uint32_t)(DROW * 2) + (lane & 1u) * (uint32_t)(KS * 8) +
                                          (uint32_t)(ks * 8);
                simd<uint64_t, NGL> g64 = gather<uint64_t, NGL>(reinterpret_cast<const uint64_t*>(wdd), off);
                dsc = g64.template bit_cast_view<uint16_t>();
            }
            if (inj_wg) {
                const int8_t* wp = wiq + (size_t)grp * WIDE;
#pragma unroll
                for (int i = 0; i < NC; ++i) wk[i] = ldq128(wp + (size_t)(t + i * T) * VL);
            }
            const simd<float, HC> wv = stream_weights(mode, inj_prev);

            // 2. prologue slice
            simd<float, VL> rn[NC];
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const int c = t + i * T;
                const int s = c >> 4;
                simd<float, VL> bo = 0.0f;
                if (mode != NORM_ONLY) bo = block_load<float, VL>(block_out + (size_t)(c & 15) * VL);
                rn[i] = rnew_chunk(mode, res + (size_t)c * VL, bo, float(wv[s]));
                simd<float, VL> sq = rn[i] * rn[i];
                simd<float, 16> a = sq.template select<16, 1>(0);
#pragma unroll
                for (int cc = 1; cc < VL / 16; ++cc) a += sq.template select<16, 1>(cc * 16);
                simd<float, 4> part = 0.0f;
                part[0] = reduce<float>(a, std::plus<>());
                slm_block_store<float, 4>((uint32_t)(OFF_PART + c * 16), part);
            }
            simd<float, VL> gch[NC];
#pragma unroll
            for (int i = 0; i < NC; ++i) gch[i] = block_load<float, VL>(gamma + (size_t)(t + i * T) * VL);
            // 3. prefetch the remaining W_down value batches into L3
            if (F_PFD) {
#pragma unroll
                for (int m = 0; m < PFD_MPT; ++m) {
                    const int idx = m * T + t;
                    const int lr = 2 * FRB + (idx >> 4);
                    if (lr < nrows)
                        pf512(reinterpret_cast<const uint8_t*>(wdq) + (size_t)frow(grp, lr) * WIDE +
                              (size_t)(idx & 15) * PF_MSG_BYTES);
                }
            }
            barrier();
            simd<float, HC> ri;
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                simd<float, 64> pv = slm_block_load<float, 64>((uint32_t)(OFF_PART + s * 16 * 16));
                simd<float, 16> sv = pv.template select<16, 4>(0);
                ri[s] = reduce<float>(sv, std::plus<>());
            }
            ri = 1.0f / sqrt(ri * (1.0f / (float)HIDDEN) + eps);

            // 4. stage bf16_rne(xn) in SLM
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const int c = t + i * T;
                simd<float, VL> xb = bf16_rne<VL>(rn[i] * float(ri[c >> 4]) * gch[i]);
                slm_block_store<float, VL>((uint32_t)(OFF_XN + c * VL * 4), xb);
            }
            barrier();

            // 5. K-split GEMV, double-buffered batches, each row refilled as soon as it is consumed
#pragma unroll
            for (int b = 0; b < FNB; ++b) {
#pragma unroll
                for (int r = 0; r < FRB; ++r) {
                    const int lr = b * FRB + r;
                    if (lr < FRMAX && (lr < FRMIN || lr < nrows)) {
                        simd<float, 16> acc = 0.0f;
#pragma unroll
                        for (int i = 0; i < NKC; ++i) {
                            simd<float, VL> x = slm_block_load<float, VL>((uint32_t)(OFF_XN + (ks + i * KS) * VL * 4));
                            simd<uint16_t, 4> s4h = dsc.template select<4, 1>(4 * (lr * NKC + i));
                            simd<float, VL> p = deq<VL>(wb[b & 1][r][i], h2f<4>(s4h)) * x;
#pragma unroll
                            for (int cc = 0; cc < VL / 16; ++cc) acc += p.template select<16, 1>(cc * 16);
                        }
                        const int lrn = lr + 2 * FRB;
                        if (b + 2 < FNB && lrn < FRMAX && (lrn < FRMIN || lrn < nrows)) {
                            const uint32_t zdep = acc.template bit_cast_view<uint32_t>()[0] & (uint32_t)(mode >> 8);
                            const int8_t* wp = wdq + (size_t)frow(grp, lrn) * WIDE + zdep;
#pragma unroll
                            for (int i = 0; i < NKC; ++i)
                                wb[b & 1][r][i] = ldq_h<VL, F_WDH>(wp + (size_t)(ks + i * KS) * VL);
                        }
                        simd<float, 4> part = 0.0f;
                        part[0] = reduce<float>(acc, std::plus<>());
                        slm_block_store<float, 4>((uint32_t)(OFF_RED + (lr * KS + ks) * 16), part);
                    }
                }
            }
            barrier();
            if (t < nrows) {
                simd<float, 4> sum = red32((uint32_t)(OFF_RED + t * KS * 16));
                simd<float, 4> x = sum * 0.25f;
                simd<float, 4> y = bf16_rne<4>(x / (1.0f + exp(-x)));
                simd<uint32_t, 1> yb = y.template select<1, 1>(0).template bit_cast_view<uint32_t>();
                atomic_update<atomic_op::store, uint32_t, 1>((uint32_t*)lo_act, simd<uint32_t, 1>((uint32_t)(frow(grp, t) * 4)), yb, simd_mask<1>(1));
            }
            fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
            barrier();
            const simd<uint32_t, 1> zoff = 0;
            simd<CntT, 1> arrived = 0;
            if (t == 0)
                arrived = atomic_update<atomic_op::add, CntT, 1>((CntT*)cnt, zoff, simd<CntT, 1>(1),
                                                                  simd_mask<1>(1));

            // 6. work that does not need lo: W_up preload (+ all W_up scales), hc_pre inputs, inject
            simd<int8_t, LOW_RANK> w[FPRE][HC];
            simd<uint16_t, UROW> wsc[NCMAX][HC];
#pragma unroll
            for (int c = 0; c < NCMAX; ++c) {
                if (c < ncol) {
                    const int j = fcol(v, c < ncol_real ? c : ncol_real - 1);
#pragma unroll
                    for (int s = 0; s < HC; ++s)
                        wsc[c][s] = lds_h<UROW, F_WUH>(wud + (size_t)(s * HIDDEN + j) * UROW);
                    if (c < FPRE) {
#pragma unroll
                        for (int s = 0; s < HC; ++s)
                            w[c][s] = ldq_h<LOW_RANK, F_WUH>(wuq + (size_t)(s * HIDDEN + j) * LOW_RANK);
                    }
                }
            }
            // hc_pre inputs of this thread's columns as vectors over the columns (node 6 code shape, FJ -> NCP lanes;
            // lanes past ncol repeat the last valid column and are masked out of every store)
            simd<uint32_t, NCP> colb;
#pragma unroll
            for (int c = 0; c < NCP; ++c) colb[c] = (uint32_t)(fcol(v, c < ncol_real ? c : ncol_real - 1) * 4);
            const simd_mask<NCP> cmask = simd<uint32_t, NCP>(0, 1) < (uint32_t)ncol_real;
            simd<float, NCP> rnew[HC];
            simd<float, NCP> xe[HC];
            simd<float, NCP> b4 = 0.0f;
            if (mode != NORM_ONLY) b4 = gather<float, NCP>(block_out, colb);
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                simd<float, NCP> r;
                if (mode == INIT) {
                    r = b4;
                } else {
                    r = gather<float, NCP>(res + s * HIDDEN, colb);
                    if (mode == COMBINE) r += b4 * float(wv[s]);
                }
                rnew[s] = r;
                simd<float, NCP> g = gather<float, NCP>(gamma + s * HIDDEN, colb);
                xe[s] = r * float(ri[s]) * g;
            }
            if (inj_wg) {
                simd<float, 16> acc = 0.0f;
#pragma unroll
                for (int i = 0; i < NC; ++i) {
                    const int c = t + i * T;
                    simd<float, VL> xn = rn[i] * float(ri[c >> 4]) * gch[i];
                    simd<float, 4> s4 = lds4(wid + (size_t)grp * DROW + (size_t)c * 4);
                    simd<float, VL> p = xn * deq<VL>(wk[i], s4);
#pragma unroll
                    for (int cc = 0; cc < VL / 16; ++cc) acc += p.template select<16, 1>(cc * 16);
                }
                simd<float, 4> part = 0.0f;
                part[0] = reduce<float>(acc, std::plus<>());
                slm_block_store<float, 4>((uint32_t)(OFF_INJ + t * 16), part);
                barrier();
                if (t == 0) {
                    simd<float, 4> sum = red32((uint32_t)OFF_INJ);
                    inj_out[grp] = sum[0];
                }
            }

            // 7. grid barrier: one poller per WG
            if (t == 0) {
                const CntT target = (arrived[0] / (CntT)FNWG + 1) * (CntT)FNWG;
                while (atomic_update<atomic_op::load, CntT, 1>((CntT*)cnt, zoff, simd_mask<1>(1))[0] < target) {
                }
                fence<fence_mask::global_coherent_fence | fence_mask::l1_flush_ro_data>();
            }
            barrier();
            simd<float, LOW_RANK> lo;
#pragma unroll
            for (int k = 0; k < LOW_RANK / 64; ++k)
                lo.template select<64, 1>(k * 64) = block_load<float, 64>(lo_act + k * 64, properties{alignment<16>});

            // 8. hc_up GEMV + hc_pre epilogue; res written in place only after every WG has read it
            if (mode != NORM_ONLY) {
#pragma unroll
                for (int s = 0; s < HC; ++s) scatter<float, NCP>(res + s * HIDDEN, colb, rnew[s], cmask);
            }
            simd<float, NCP> out = 0.0f;
#pragma unroll
            for (int c = 0; c < NCMAX; ++c) {
                if (c < ncol) {
                    const int jj = c;
                    simd<float, HC> gate;
#pragma unroll
                    for (int s = 0; s < HC; ++s) {
#if F_GINL == 0
                        gate[s] = gate_one(w[c % FPRE][s], wsc[c][s], lo);
#else
                        {
                            simd<float, 16> a = 0.0f;
#pragma unroll
                            for (int c4 = 0; c4 < LOW_RANK / 64; ++c4) {
                                simd<uint16_t, 2> s2h = wsc[c][s].template select<2, 1>(c4 * 2);
                                simd<int8_t, 64> q64 = w[c % FPRE][s].template select<64, 1>(c4 * 64);
#if F_GFMA == 0
                                simd<float, 64> p = deq<64>(q64, h2f<2>(s2h)) * lo.template select<64, 1>(c4 * 64);
#pragma unroll
                                for (int cc = 0; cc < 4; ++cc) a += p.template select<16, 1>(cc * 16);
#else
                                simd<float, 64> dq = deq<64>(q64, h2f<2>(s2h));
                                simd<float, 64> lw = lo.template select<64, 1>(c4 * 64);
#pragma unroll
                                for (int cc = 0; cc < 4; ++cc)
                                    {
                                    simd<float, 16> x1 = dq.template select<16, 1>(cc * 16);
                                    simd<float, 16> y1 = lw.template select<16, 1>(cc * 16);
                                    a = simd<float, 16>(__builtin_elementwise_fma(x1.data(), y1.data(), a.data()));
                                }
#endif
                            }
                            gate[s] = reduce<float>(a, std::plus<>());
                        }
#endif
                        if (c + FPRE < NCMAX && c + FPRE < ncol) {
                            const uint32_t zdep = gate.template bit_cast_view<uint32_t>()[s] & (uint32_t)(mode >> 8);
                            w[c % FPRE][s] = ldq_h<LOW_RANK, F_WUH>(
                                wuq + (size_t)(s * HIDDEN + fcol(v, c + FPRE < ncol_real ? c + FPRE : ncol_real - 1)) * LOW_RANK + zdep);
                        }
                    }
                    simd<float, HC> sig = 1.0f / (1.0f + exp(-gate));
                    simd<float, HC> xv;
#pragma unroll
                    for (int s = 0; s < HC; ++s) xv[s] = xe[s][jj];
                    simd<float, HC> tt = xv * sig;
                    float a2 = tt[0];
                    a2 += tt[1];
                    a2 += tt[2];
                    a2 += tt[3];
                    out[jj] = a2 * 0.25f;
                }
            }
#if F_MST == 0
            scatter<float, NCP>(mixed, colb, out, cmask);
#else
#pragma unroll
            for (int c = 0; c < NCMAX; ++c)
                if (c < ncol) scatter<float, 1>(mixed, simd<uint32_t, 1>(colb[c]), simd<float, 1>(out[c]));
#endif
        });
    });
}

struct FusedEnv {
    uint64_t* cnt = nullptr;
    bool fits = false;
    sycl::context* ctx = nullptr;
    sycl::device* dev = nullptr;
};

inline FusedEnv& fused_env(sycl::queue& q) {
    static std::mutex mu;
    static FusedEnv env_single;
    // Multi-card (KD2b, S9): a thread with a bound LaiathExecCtx uses its card's own counter and residency verdict
    // (owner thread only, no lock); with no context bound, the process instance under the lock as before.
    LaiathExecCtx* mc = laiath_exec_tls_ctx;
    FusedEnv& env = mc ? laiath_exec_ext<McEnvBox<FusedEnv>>(mc, &env_single).e : env_single;
    std::unique_lock<std::mutex> lk(mu, std::defer_lock);
    if (!mc) lk.lock();
    if (env.cnt && (q.get_context() != *env.ctx || q.get_device() != *env.dev)) {
        // Free the host-side context/device copies; the old cnt USM pointer is dropped, never freed
        // against a context that laiath_gpu_reset may have rebuilt (same as esimd_qwen4moe_moe_kq_decode.cpp).
        delete env.ctx; delete env.dev;
        env = FusedEnv{};
    }
    if (!env.ctx) {
        sycl::device d = q.get_device();
        bool fits = false;
        if (d.is_gpu()) {
            try {
                namespace syclex = sycl::ext::oneapi::experimental;
                auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
                    q.get_context(), {d}, {sycl::get_kernel_id<FusedQ8K>()});
                const size_t max_wg = kb.get_kernel<FusedQ8K>()
                    .ext_oneapi_get_info<syclex::info::kernel_queue_specific::max_num_work_groups>(
                        q, sycl::range<1>(T), (size_t)0);
                fits = (size_t)FNWG <= max_wg;
            } catch (...) {
                fits = false;
            }
        }
        uint64_t* c = nullptr;
        if (fits) {
            c = sycl::malloc_device<uint64_t>(8, q);
            if (c) q.memset(c, 0, 8 * sizeof(uint64_t)).wait();
        }
        env.cnt = c;
        env.fits = fits && c != nullptr;
        env.ctx = new sycl::context(q.get_context());
        env.dev = new sycl::device(d);
    }
    return env;
}

struct Range {
    const void* p;
    size_t n;
};

inline bool overlap(const Range& a, const Range& b) {
    if (!a.p || !b.p) return false;
    const uintptr_t a0 = (uintptr_t)a.p, b0 = (uintptr_t)b.p;
    return a0 < b0 + b.n && b0 < a0 + a.n;
}

} // namespace q4m_hc_mix_q8

extern "C" LAIATH_API
int laiath_qwen4moe_hc_mix_decode_q8(
    int mode, float* res, const float* block_out, const float* inj_prev, const float* gamma,
    const uint16_t* w_inject_d, const int8_t* w_inject_q, const uint16_t* w_down_d, const int8_t* w_down_q,
    const uint16_t* w_up_d, const int8_t* w_up_q, float* scratch, float* mixed, float* inj_out,
    int m, int hc, int hidden, int low_rank, float eps)
{
    using namespace q4m_hc_mix_q8;
    if (hc != HC || hidden != HIDDEN || low_rank != LOW_RANK) return -4;
    if (m < 1 || m > MROWS) return -4;
    if (mode != NORM_ONLY && mode != COMBINE && mode != INIT) return -4;
    if (!res || !gamma || !w_down_d || !w_down_q || !w_up_d || !w_up_q || !scratch || !mixed) return -4;
    if ((w_inject_d == nullptr) != (w_inject_q == nullptr)) return -4;
    if (mode != NORM_ONLY && !block_out) return -4;
    if (mode == COMBINE && !inj_prev) return -4;
    const bool has_inj = w_inject_q != nullptr;
    if (has_inj && !inj_out) return -4;
    if (!has_inj) inj_out = nullptr;
    if (!(eps > 0.0f)) return -4;
    const uintptr_t a16 = (uintptr_t)res | (uintptr_t)gamma | (uintptr_t)w_down_d | (uintptr_t)w_down_q
        | (uintptr_t)w_up_d | (uintptr_t)w_up_q | (uintptr_t)scratch | (uintptr_t)block_out | (uintptr_t)inj_prev
        | (uintptr_t)w_inject_d | (uintptr_t)w_inject_q;
    if ((a16 & 15) || ((uintptr_t)mixed & 7) || ((uintptr_t)inj_out & 3)) return -4;
    if (m > 1 && ((uintptr_t)mixed & 15)) return -4;  // the row-tiled kernel stores mixed in 16 B blocks
    constexpr size_t F = sizeof(float);
    const size_t mr = (size_t)m;
    const Range rd[] = {
        {mode != NORM_ONLY ? block_out : nullptr, mr * HIDDEN * F}, {mode == COMBINE ? inj_prev : nullptr, mr * HC * F},
        {gamma, (size_t)WIDE * F},
        {w_inject_d, (size_t)HC * DROW * 2}, {w_inject_q, (size_t)HC * WIDE},
        {w_down_d, (size_t)LOW_RANK * DROW * 2}, {w_down_q, (size_t)LOW_RANK * WIDE},
        {w_up_d, (size_t)WIDE * UROW * 2}, {w_up_q, (size_t)WIDE * LOW_RANK}};
    const Range wr[] = {
        {res, mr * WIDE * F}, {scratch, mr * SCRATCH_F32 * F}, {mixed, mr * HIDDEN * F}, {inj_out, mr * HC * F}};
    for (size_t i = 0; i < sizeof(wr) / sizeof(wr[0]); i++) {
        for (size_t j = i + 1; j < sizeof(wr) / sizeof(wr[0]); j++)
            if (overlap(wr[i], wr[j])) return -4;
        for (const auto& r : rd)
            if (overlap(wr[i], r)) return -4;
    }
    try {
        sycl::queue& q = get_queue();
        if (m > 1)
            return q4m_hc_mrow::launch_rows_q8(q, mode, m, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q,
                                               w_down_d, w_down_q, w_up_d, w_up_q, scratch, SCRATCH_F32, mixed, inj_out,
                                               eps);
        const FusedEnv& fe = fused_env(q);
        if (fe.fits && ((uintptr_t)mixed & 15) == 0) {
            fused(q, mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d,
                  w_up_q, scratch, mixed, inj_out, eps, fe.cnt);
        } else {
            phase0(q, mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_q,
                   scratch, scratch + LOW_RANK, inj_out, eps);
            phase1(q, mode, res, block_out, inj_prev, gamma, w_up_d, w_up_q, scratch, scratch + LOW_RANK, mixed);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe hc mix decode q8 SYCL error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe hc mix decode q8 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe hc mix decode q8 unknown error\n");
        return -3;
    }
}

// ============================================================================
// laiath_q4m_hc_mix_rows_q8 (KD-HC, task 12-09-qwen4-35b-a3b-concurrent-decode-s1-quality wp/KD-HC.md, plan.md
// sec. 27): R-row variant of laiath_qwen4moe_hc_mix_decode_q8 for the batched AR body (m == 1, Q8_0 SOA hc weights).
// Row t (0 <= t < rows) reads / writes res + t * 4 * 2048 (in place), block_out + t * 2048, inj_prev + t * 4,
// inj_out + t * 4, mixed + t * 2048 and the scratch set scratch + t * scratch_stride; gamma and the weights are shared.
// Per row the result (res, mixed, inj_out) is BIT-EQUAL to one laiath_qwen4moe_hc_mix_decode_q8 call on that row's
// buffers: the device code per row is the m = 1 code (its helpers are reused from q4m_hc_mix_q8; only the row
// loop and the row pointers are new), every reduction keeps the m = 1 order.
// Why a new entry: laiath_qwen4moe_hc_mix_decode_q8 is not extended in place (its single-row ABI and its arrival
// counter are called 81x per decode token; a row variant on the same device code keeps one numerics and leaves the
// decode kernel untouched). The prefill chain (laiath_esimd_hc_combine_norm + bf16w GEMMs, after a Q8 -> bf16 widen
// of every hc weight) is the slow tier at small R and is not bit-equal to decode.
// Launches per call, whatever rows (1 <= rows <= Q4M_HC_ROWS_CAP = 20; KD-GDNIN raised it from 16, nothing else
// changes: the two-launch grids take rows as a grid dimension, the fused grid stays FNWG WGs with one barrier):
//   fused (selector 1): ONE persistent launch of FNWG = 16 WGs x 32 threads (the m = 1 grid). Phase A loops over the
//     rows inside the launch (per row: combine + RMS, bf16 xn in SLM, K-split W_down GEMV of this WG's rows,
//     lo_act of row t published to scratch set t, inject), then ONE grid barrier, then phase B loops over the rows
//     (W_up GEMV + hc_pre of this thread's columns, res written in place). Barrier rule (KD-HC requirement 5 (a)):
//     a FIXED grid on its OWN monotonic arrival counter: every launch on that counter adds exactly FNWG arrivals at
//     its one barrier whatever rows is, so target = (arrived / FNWG + 1) * FNWG stays exact across calls with any
//     row count (the counter is never shared with the m = 1 symbol's).
//   two-launch (DEFAULT; also when the residency query fails or mixed is not 16 B aligned): phase0 rows (grid
//     rows x (64 + 4) WGs, no barrier) + phase1 rows (grid rows x 1024 threads), the m = 1 two-launch code per row.
// Kernel names all contain q4m_hc_mix_rows (none contains the m = 1 kernel names). Same modes, null rules, alignment
// and return codes as the m = 1 symbol; written ranges are checked for overlap over the whole rows extents.
// ============================================================================
namespace q4m_hc_mix_rows {
using namespace sycl::ext::intel::esimd;
namespace d1 = q4m_hc_mix_q8;  // the m = 1 Q8 device code (helpers, constants and tuning of node 7)

constexpr int ROWS_CAP = 20;                       // Q4M_HC_ROWS_CAP (KD-GDNIN: 16 -> 20)
constexpr int SCR_MIN = (d1::SCRATCH_F32 + 15) / 16 * 16;  // smallest scratch_stride (272)
constexpr int OFF_RI = d1::FSLM_BYTES;             // per-row rinv [ROWS_CAP][4] f32 (16 B slots)
constexpr int RSLM_BYTES = OFF_RI + ROWS_CAP * 16;
static_assert(OFF_RI % 16 == 0, "rinv slots");

class q4m_hc_mix_rows_fused_k;
class q4m_hc_mix_rows_p0_k;
class q4m_hc_mix_rows_p1_k;

void fused(sycl::queue& q, int mode, float* res, const float* block_out, const float* inj_prev,
           const float* gamma, const uint16_t* wid, const int8_t* wiq, const uint16_t* wdd, const int8_t* wdq,
           const uint16_t* wud, const int8_t* wuq, float* scratch, int sstride, float* mixed, float* inj_out,
           int rows, float eps, uint64_t* cnt) {
    using namespace d1;
    const bool has_inj = wiq != nullptr;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<q4m_hc_mix_rows_fused_k>(sycl::nd_range<1>((size_t)FNWG * T, T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<RSLM_BYTES>();
            const int t = (int)it.get_local_id(0);
            const int grp = (int)it.get_group(0);
            const int ks = t;
            const bool inj_wg = has_inj && grp < HC;
            const int v = grp * T + t;
            const int nrows = fnrows(grp);
            const int ncol_real = fncols(v);
            const int ncol = F_CLAMP ? NCMAX : ncol_real;

            // row-independent loads, once per launch: this thread's W_down scales (one gather), inject values,
            // gamma chunks
            simd<uint16_t, NGL * 4> dsc;
            {
                simd<uint32_t, NGL> lane(0, 1);
                simd<uint32_t, NGL> lr = lane >> 1;
                lr = merge(simd<uint32_t, NGL>((uint32_t)(nrows - 1)), lr, lr > (uint32_t)(nrows - 1));
                simd<uint32_t, NGL> row;
                if constexpr (F_DROWS == 0) {
                    row = lr + (uint32_t)frow(grp, 0);
                } else {
                    row = lr * (uint32_t)FNWG + (uint32_t)grp;
                }
                simd<uint32_t, NGL> off = row * (uint32_t)(DROW * 2) + (lane & 1u) * (uint32_t)(KS * 8) +
                                          (uint32_t)(ks * 8);
                simd<uint64_t, NGL> g64 = gather<uint64_t, NGL>(reinterpret_cast<const uint64_t*>(wdd), off);
                dsc = g64.template bit_cast_view<uint16_t>();
            }
            simd<int8_t, VL> wk[NC];
            if (inj_wg) {
                const int8_t* wp = wiq + (size_t)grp * WIDE;
#pragma unroll
                for (int i = 0; i < NC; ++i) wk[i] = ldq128(wp + (size_t)(t + i * T) * VL);
            }
            simd<float, VL> gch[NC];
#pragma unroll
            for (int i = 0; i < NC; ++i) gch[i] = block_load<float, VL>(gamma + (size_t)(t + i * T) * VL);

            // ---------------- phase A: per row, the m = 1 steps 1-5 + lo publish + inject ----------------
#pragma nounroll
            for (int rw = 0; rw < rows; ++rw) {
                const float* res_r = res + (size_t)rw * WIDE;
                const float* bo_r = block_out + (size_t)rw * HIDDEN;
                const float* ip_r = inj_prev + (size_t)rw * HC;
                float* lo_r = scratch + (size_t)rw * sstride;

                simd<int8_t, VL> wb[2][FRB][NKC];
#pragma unroll
                for (int b = 0; b < 2; ++b)
#pragma unroll
                    for (int r = 0; r < FRB; ++r) {
                        const int8_t* wp = wdq + (size_t)frow(grp, b * FRB + r) * WIDE;
#pragma unroll
                        for (int i = 0; i < NKC; ++i) wb[b][r][i] = ldq_h<VL, F_WDH>(wp + (size_t)(ks + i * KS) * VL);
                    }
                const simd<float, HC> wv = stream_weights(mode, ip_r);

                simd<float, VL> rn[NC];
#pragma unroll
                for (int i = 0; i < NC; ++i) {
                    const int c = t + i * T;
                    const int s = c >> 4;
                    simd<float, VL> bo = 0.0f;
                    if (mode != NORM_ONLY) bo = block_load<float, VL>(bo_r + (size_t)(c & 15) * VL);
                    rn[i] = rnew_chunk(mode, res_r + (size_t)c * VL, bo, float(wv[s]));
                    simd<float, VL> sq = rn[i] * rn[i];
                    simd<float, 16> a = sq.template select<16, 1>(0);
#pragma unroll
                    for (int cc = 1; cc < VL / 16; ++cc) a += sq.template select<16, 1>(cc * 16);
                    simd<float, 4> part = 0.0f;
                    part[0] = reduce<float>(a, std::plus<>());
                    slm_block_store<float, 4>((uint32_t)(OFF_PART + c * 16), part);
                }
                if (F_PFD && rw == 0) {
#pragma unroll
                    for (int m = 0; m < PFD_MPT; ++m) {
                        const int idx = m * T + t;
                        const int lr = 2 * FRB + (idx >> 4);
                        if (lr < nrows)
                            pf512(reinterpret_cast<const uint8_t*>(wdq) + (size_t)frow(grp, lr) * WIDE +
                                  (size_t)(idx & 15) * PF_MSG_BYTES);
                    }
                }
                barrier();
                simd<float, HC> ri;
#pragma unroll
                for (int s = 0; s < HC; ++s) {
                    simd<float, 64> pv = slm_block_load<float, 64>((uint32_t)(OFF_PART + s * 16 * 16));
                    simd<float, 16> sv = pv.template select<16, 4>(0);
                    ri[s] = reduce<float>(sv, std::plus<>());
                }
                ri = 1.0f / sqrt(ri * (1.0f / (float)HIDDEN) + eps);
                if (t == 0) slm_block_store<float, HC>((uint32_t)(OFF_RI + rw * 16), ri);

#pragma unroll
                for (int i = 0; i < NC; ++i) {
                    const int c = t + i * T;
                    simd<float, VL> xb = bf16_rne<VL>(rn[i] * float(ri[c >> 4]) * gch[i]);
                    slm_block_store<float, VL>((uint32_t)(OFF_XN + c * VL * 4), xb);
                }
                barrier();

#pragma unroll
                for (int b = 0; b < FNB; ++b) {
#pragma unroll
                    for (int r = 0; r < FRB; ++r) {
                        const int lr = b * FRB + r;
                        if (lr < FRMAX && (lr < FRMIN || lr < nrows)) {
                            simd<float, 16> acc = 0.0f;
#pragma unroll
                            for (int i = 0; i < NKC; ++i) {
                                simd<float, VL> x = slm_block_load<float, VL>((uint32_t)(OFF_XN + (ks + i * KS) * VL * 4));
                                simd<uint16_t, 4> s4h = dsc.template select<4, 1>(4 * (lr * NKC + i));
                                simd<float, VL> p = deq<VL>(wb[b & 1][r][i], h2f<4>(s4h)) * x;
#pragma unroll
                                for (int cc = 0; cc < VL / 16; ++cc) acc += p.template select<16, 1>(cc * 16);
                            }
                            const int lrn = lr + 2 * FRB;
                            if (b + 2 < FNB && lrn < FRMAX && (lrn < FRMIN || lrn < nrows)) {
                                const uint32_t zdep = acc.template bit_cast_view<uint32_t>()[0] & (uint32_t)(mode >> 8);
                                const int8_t* wp = wdq + (size_t)frow(grp, lrn) * WIDE + zdep;
#pragma unroll
                                for (int i = 0; i < NKC; ++i)
                                    wb[b & 1][r][i] = ldq_h<VL, F_WDH>(wp + (size_t)(ks + i * KS) * VL);
                            }
                            simd<float, 4> part = 0.0f;
                            part[0] = reduce<float>(acc, std::plus<>());
                            slm_block_store<float, 4>((uint32_t)(OFF_RED + (lr * KS + ks) * 16), part);
                        }
                    }
                }
                barrier();
                if (t < nrows) {
                    simd<float, 4> sum = red32((uint32_t)(OFF_RED + t * KS * 16));
                    simd<float, 4> x = sum * 0.25f;
                    simd<float, 4> y = bf16_rne<4>(x / (1.0f + exp(-x)));
                    simd<uint32_t, 1> yb = y.template select<1, 1>(0).template bit_cast_view<uint32_t>();
                    atomic_update<atomic_op::store, uint32_t, 1>((uint32_t*)lo_r, simd<uint32_t, 1>((uint32_t)(frow(grp, t) * 4)), yb, simd_mask<1>(1));
                }
                if (inj_wg) {
                    simd<float, 16> acc = 0.0f;
#pragma unroll
                    for (int i = 0; i < NC; ++i) {
                        const int c = t + i * T;
                        simd<float, VL> xn = rn[i] * float(ri[c >> 4]) * gch[i];
                        simd<float, 4> s4 = lds4(wid + (size_t)grp * DROW + (size_t)c * 4);
                        simd<float, VL> p = xn * deq<VL>(wk[i], s4);
#pragma unroll
                        for (int cc = 0; cc < VL / 16; ++cc) acc += p.template select<16, 1>(cc * 16);
                    }
                    simd<float, 4> part = 0.0f;
                    part[0] = reduce<float>(acc, std::plus<>());
                    slm_block_store<float, 4>((uint32_t)(OFF_INJ + t * 16), part);
                    barrier();
                    if (t == 0) {
                        simd<float, 4> sum = red32((uint32_t)OFF_INJ);
                        inj_out[(size_t)rw * HC + grp] = sum[0];
                    }
                }
            }
            fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
            barrier();
            const simd<uint32_t, 1> zoff = 0;
            simd<CntT, 1> arrived = 0;
            if (t == 0)
                arrived = atomic_update<atomic_op::add, CntT, 1>((CntT*)cnt, zoff, simd<CntT, 1>(1),
                                                                  simd_mask<1>(1));

            // row-independent phase B inputs while the grid arrives: all W_up scales, column offsets
            simd<uint16_t, UROW> wsc[NCMAX][HC];
#pragma unroll
            for (int c = 0; c < NCMAX; ++c) {
                if (c < ncol) {
                    const int j = fcol(v, c < ncol_real ? c : ncol_real - 1);
#pragma unroll
                    for (int s = 0; s < HC; ++s)
                        wsc[c][s] = lds_h<UROW, F_WUH>(wud + (size_t)(s * HIDDEN + j) * UROW);
                }
            }
            simd<uint32_t, NCP> colb;
#pragma unroll
            for (int c = 0; c < NCP; ++c) colb[c] = (uint32_t)(fcol(v, c < ncol_real ? c : ncol_real - 1) * 4);
            const simd_mask<NCP> cmask = simd<uint32_t, NCP>(0, 1) < (uint32_t)ncol_real;

            // one grid barrier for all rows (fixed grid, FNWG arrivals per launch)
            if (t == 0) {
                const CntT target = (arrived[0] / (CntT)FNWG + 1) * (CntT)FNWG;
                while (atomic_update<atomic_op::load, CntT, 1>((CntT*)cnt, zoff, simd_mask<1>(1))[0] < target) {
                }
                fence<fence_mask::global_coherent_fence | fence_mask::l1_flush_ro_data>();
            }
            barrier();

            // ---------------- phase B: per row, the m = 1 steps 6 (hc_pre inputs) and 8 ----------------
#pragma nounroll
            for (int rw = 0; rw < rows; ++rw) {
                float* res_r = res + (size_t)rw * WIDE;
                const float* bo_r = block_out + (size_t)rw * HIDDEN;
                const float* ip_r = inj_prev + (size_t)rw * HC;
                const float* lo_r = scratch + (size_t)rw * sstride;
                float* mixed_r = mixed + (size_t)rw * HIDDEN;
                const simd<float, HC> ri = slm_block_load<float, HC>((uint32_t)(OFF_RI + rw * 16));
                const simd<float, HC> wv = stream_weights(mode, ip_r);

                simd<int8_t, LOW_RANK> w[FPRE][HC];
#pragma unroll
                for (int c = 0; c < FPRE; ++c) {
                    if (c < ncol) {
                        const int j = fcol(v, c < ncol_real ? c : ncol_real - 1);
#pragma unroll
                        for (int s = 0; s < HC; ++s)
                            w[c][s] = ldq_h<LOW_RANK, F_WUH>(wuq + (size_t)(s * HIDDEN + j) * LOW_RANK);
                    }
                }
                simd<float, NCP> rnew[HC];
                simd<float, NCP> xe[HC];
                simd<float, NCP> b4 = 0.0f;
                if (mode != NORM_ONLY) b4 = gather<float, NCP>(bo_r, colb);
#pragma unroll
                for (int s = 0; s < HC; ++s) {
                    simd<float, NCP> r;
                    if (mode == INIT) {
                        r = b4;
                    } else {
                        r = gather<float, NCP>(res_r + s * HIDDEN, colb);
                        if (mode == COMBINE) r += b4 * float(wv[s]);
                    }
                    rnew[s] = r;
                    simd<float, NCP> g = gather<float, NCP>(gamma + s * HIDDEN, colb);
                    xe[s] = r * float(ri[s]) * g;
                }
                simd<float, LOW_RANK> lo;
#pragma unroll
                for (int k = 0; k < LOW_RANK / 64; ++k)
                    lo.template select<64, 1>(k * 64) = block_load<float, 64>(lo_r + k * 64, properties{alignment<16>});

                if (mode != NORM_ONLY) {
#pragma unroll
                    for (int s = 0; s < HC; ++s) scatter<float, NCP>(res_r + s * HIDDEN, colb, rnew[s], cmask);
                }
                simd<float, NCP> out = 0.0f;
#pragma unroll
                for (int c = 0; c < NCMAX; ++c) {
                    if (c < ncol) {
                        simd<float, HC> gate;
#pragma unroll
                        for (int s = 0; s < HC; ++s) {
                            gate[s] = gate_one(w[c % FPRE][s], wsc[c][s], lo);
                            if (c + FPRE < NCMAX && c + FPRE < ncol) {
                                const uint32_t zdep = gate.template bit_cast_view<uint32_t>()[s] & (uint32_t)(mode >> 8);
                                w[c % FPRE][s] = ldq_h<LOW_RANK, F_WUH>(
                                    wuq + (size_t)(s * HIDDEN + fcol(v, c + FPRE < ncol_real ? c + FPRE : ncol_real - 1)) * LOW_RANK + zdep);
                            }
                        }
                        simd<float, HC> sig = 1.0f / (1.0f + exp(-gate));
                        simd<float, HC> xv;
#pragma unroll
                        for (int s = 0; s < HC; ++s) xv[s] = xe[s][c];
                        simd<float, HC> tt = xv * sig;
                        float a2 = tt[0];
                        a2 += tt[1];
                        a2 += tt[2];
                        a2 += tt[3];
                        out[c] = a2 * 0.25f;
                    }
                }
                scatter<float, NCP>(mixed_r, colb, out, cmask);
            }
        });
    });
}

// two-launch path: phase0 rows (the m = 1 phase0 per row; no barrier across WGs) + phase1 rows (phase1_body per row)
void phase0(sycl::queue& q, int mode, const float* res, const float* block_out, const float* inj_prev,
            const float* gamma, const uint16_t* wid, const int8_t* wiq, const uint16_t* wdd, const int8_t* wdq,
            const int8_t* wuq, float* scratch, int sstride, float* inj_out, int rows, float eps) {
    using namespace d1;
    const bool has_inj = wiq != nullptr;
    const int nwg = NDOWN + (has_inj ? HC : 0);
    q.submit([&](sycl::handler& h) {
        h.parallel_for<q4m_hc_mix_rows_p0_k>(sycl::nd_range<1>((size_t)nwg * rows * T, T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<SLM_BYTES>();
            const int t = (int)it.get_local_id(0);
            const int gall = (int)it.get_group(0);
            const int rw = gall / nwg;
            const int grp = gall - rw * nwg;
            const bool inj_wg = grp >= NDOWN;
            const int ks = t % KS;
            const int rg = t / KS;
            const float* res_r = res + (size_t)rw * WIDE;
            const float* bo_r = block_out + (size_t)rw * HIDDEN;
            const float* ip_r = inj_prev + (size_t)rw * HC;
            float* lo_act = scratch + (size_t)rw * sstride;
            float* rinv_out = lo_act + LOW_RANK;

            simd<int8_t, VL> wr[RPT][NKC];
            simd<int8_t, VL> wk[NC];
            if (!inj_wg) {
#pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    const int8_t* wp = wdq + (size_t)(grp * R + rg * RPT + r) * WIDE;
#pragma unroll
                    for (int i = 0; i < NKC; ++i) wr[r][i] = ldq128(wp + (size_t)(ks + i * KS) * VL);
                }
            } else {
                const int8_t* wp = wiq + (size_t)(grp - NDOWN) * WIDE;
#pragma unroll
                for (int i = 0; i < NC; ++i) wk[i] = ldq128(wp + (size_t)(t + i * T) * VL);
            }
            const simd<float, HC> wv = stream_weights(mode, ip_r);

            simd<float, VL> rn[NC];
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const int c = t + i * T;
                const int s = c >> 4;
                simd<float, VL> bo = 0.0f;
                if (mode != NORM_ONLY) bo = block_load<float, VL>(bo_r + (size_t)(c & 15) * VL);
                rn[i] = rnew_chunk(mode, res_r + (size_t)c * VL, bo, float(wv[s]));
                simd<float, VL> sq = rn[i] * rn[i];
                simd<float, 16> a = sq.template select<16, 1>(0);
#pragma unroll
                for (int cc = 1; cc < VL / 16; ++cc) a += sq.template select<16, 1>(cc * 16);
                simd<float, 4> part = 0.0f;
                part[0] = reduce<float>(a, std::plus<>());
                slm_block_store<float, 4>((uint32_t)(OFF_PART + c * 16), part);
            }
            if (!inj_wg && rw == 0) wup_prefetch<NDOWN * T>(reinterpret_cast<const uint8_t*>(wuq), grp * T + t);
            barrier();
            simd<float, HC> ri;
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                simd<float, 64> pv = slm_block_load<float, 64>((uint32_t)(OFF_PART + s * 16 * 16));
                simd<float, 16> sv = pv.template select<16, 4>(0);
                ri[s] = reduce<float>(sv, std::plus<>());
            }
            ri = 1.0f / sqrt(ri * (1.0f / (float)HIDDEN) + eps);
            if (grp == 0 && t == 0) block_store<float, HC>(rinv_out, ri);

            if (!inj_wg) {
#pragma unroll
                for (int i = 0; i < NC; ++i) {
                    const int c = t + i * T;
                    simd<float, VL> g = block_load<float, VL>(gamma + (size_t)c * VL);
                    simd<float, VL> xb = bf16_rne<VL>(rn[i] * float(ri[c >> 4]) * g);
                    slm_block_store<float, VL>((uint32_t)(OFF_XN + c * VL * 4), xb);
                }
                barrier();
                simd<float, 16> acc[RPT];
#pragma unroll
                for (int r = 0; r < RPT; ++r) acc[r] = 0.0f;
#pragma unroll
                for (int i = 0; i < NKC; ++i) {
                    simd<float, VL> x = slm_block_load<float, VL>((uint32_t)(OFF_XN + (ks + i * KS) * VL * 4));
#pragma unroll
                    for (int r = 0; r < RPT; ++r) {
                        const size_t row = (size_t)(grp * R + rg * RPT + r);
                        simd<float, 4> s4 = lds4(wdd + row * DROW + (size_t)(ks + i * KS) * 4);
                        simd<float, VL> p = deq<VL>(wr[r][i], s4) * x;
#pragma unroll
                        for (int cc = 0; cc < VL / 16; ++cc) acc[r] += p.template select<16, 1>(cc * 16);
                    }
                }
#pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    simd<float, 4> part = 0.0f;
                    part[0] = reduce<float>(acc[r], std::plus<>());
                    slm_block_store<float, 4>((uint32_t)(OFF_RED + ((rg * RPT + r) * KS + ks) * 16), part);
                }
                barrier();
                if (t < R) {
                    simd<float, 4> sum = slm_block_load<float, 4>((uint32_t)(OFF_RED + t * KS * 16));
#pragma unroll
                    for (int k = 1; k < KS; ++k)
                        sum += slm_block_load<float, 4>((uint32_t)(OFF_RED + (t * KS + k) * 16));
                    simd<float, 4> x = sum * 0.25f;
                    simd<float, 4> y = bf16_rne<4>(x / (1.0f + exp(-x)));
                    lo_act[grp * R + t] = y[0];
                }
            } else {
                simd<float, 16> acc = 0.0f;
#pragma unroll
                for (int i = 0; i < NC; ++i) {
                    const int c = t + i * T;
                    simd<float, VL> g = block_load<float, VL>(gamma + (size_t)c * VL);
                    simd<float, VL> xn = rn[i] * float(ri[c >> 4]) * g;
                    simd<float, 4> s4 = lds4(wid + (size_t)(grp - NDOWN) * DROW + (size_t)c * 4);
                    simd<float, VL> p = xn * deq<VL>(wk[i], s4);
#pragma unroll
                    for (int cc = 0; cc < VL / 16; ++cc) acc += p.template select<16, 1>(cc * 16);
                }
                simd<float, 4> part = 0.0f;
                part[0] = reduce<float>(acc, std::plus<>());
                slm_block_store<float, 4>((uint32_t)(OFF_RED + t * 16), part);
                barrier();
                if (t == 0) {
                    simd<float, 4> sum = slm_block_load<float, 4>((uint32_t)OFF_RED);
#pragma unroll
                    for (int g2 = 1; g2 < T; ++g2) sum += slm_block_load<float, 4>((uint32_t)(OFF_RED + g2 * 16));
                    inj_out[(size_t)rw * HC + (grp - NDOWN)] = sum[0];
                }
            }
        });
    });
}

void phase1(sycl::queue& q, int mode, float* res, const float* block_out, const float* inj_prev,
            const float* gamma, const uint16_t* wud, const int8_t* wuq, float* scratch, int sstride, float* mixed,
            int rows) {
    using namespace d1;
    constexpr int NT = HIDDEN / P1_JPT;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<q4m_hc_mix_rows_p1_k>(sycl::nd_range<1>((size_t)NT * rows, P1_WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = (int)it.get_global_id(0);
            const int rw = gid / NT;
            const float* lo_r = scratch + (size_t)rw * sstride;
            phase1_body<P1_JPT>((gid - rw * NT) * P1_JPT, mode, res + (size_t)rw * WIDE,
                                block_out + (size_t)rw * HIDDEN, inj_prev + (size_t)rw * HC, gamma, wud, wuq,
                                lo_r, lo_r + LOW_RANK, mixed + (size_t)rw * HIDDEN);
        });
    });
}

struct RowsEnv {
    uint64_t* cnt = nullptr;
    bool fits = false;
    sycl::context* ctx = nullptr;
    sycl::device* dev = nullptr;
};

// Own arrival counter (device USM, zeroed once, never reset; never the m = 1 symbol's) and the residency check of
// the rows kernel (its own GRF / SLM use; any query failure -> two-launch path).
inline RowsEnv& rows_env(sycl::queue& q) {
    static std::mutex mu;
    static RowsEnv env;
    std::lock_guard<std::mutex> lk(mu);
    if (env.cnt && (q.get_context() != *env.ctx || q.get_device() != *env.dev)) env = RowsEnv{};
    if (!env.ctx) {
        sycl::device d = q.get_device();
        bool fits = false;
        if (d.is_gpu()) {
            try {
                namespace syclex = sycl::ext::oneapi::experimental;
                auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
                    q.get_context(), {d}, {sycl::get_kernel_id<q4m_hc_mix_rows_fused_k>()});
                const size_t max_wg = kb.get_kernel<q4m_hc_mix_rows_fused_k>()
                    .ext_oneapi_get_info<syclex::info::kernel_queue_specific::max_num_work_groups>(
                        q, sycl::range<1>(d1::T), (size_t)0);
                fits = (size_t)d1::FNWG <= max_wg;
            } catch (...) {
                fits = false;
            }
        }
        uint64_t* c = nullptr;
        if (fits) {
            c = sycl::malloc_device<uint64_t>(8, q);
            if (c) q.memset(c, 0, 8 * sizeof(uint64_t)).wait();
        }
        env.cnt = c;
        env.fits = fits && c != nullptr;
        env.ctx = new sycl::context(q.get_context());
        env.dev = new sycl::device(d);
    }
    return env;
}

// test-only path selector (laiath_q4m_hc_mix_rows_q8_path): 0 auto (= two-launch), 1 fused when possible, 2 two-launch
std::atomic<int> g_force{0};
std::atomic<int> g_last{0};

} // namespace q4m_hc_mix_rows

extern "C" LAIATH_API
int laiath_q4m_hc_mix_rows_q8(
    int mode, float* res, const float* block_out, const float* inj_prev, const float* gamma,
    const uint16_t* w_inject_d, const int8_t* w_inject_q, const uint16_t* w_down_d, const int8_t* w_down_q,
    const uint16_t* w_up_d, const int8_t* w_up_q, float* scratch, int scratch_stride, float* mixed, float* inj_out,
    int rows, int hc, int hidden, int low_rank, float eps)
{
    using namespace q4m_hc_mix_q8;
    using q4m_hc_mix_rows::ROWS_CAP;
    using q4m_hc_mix_rows::SCR_MIN;
    if (hc != HC || hidden != HIDDEN || low_rank != LOW_RANK) return -4;
    if (mode != NORM_ONLY && mode != COMBINE && mode != INIT) return -4;
    if (rows < 1 || rows > ROWS_CAP) return -4;
    if (scratch_stride < SCR_MIN || (scratch_stride % 16) != 0) return -4;
    if (!res || !gamma || !w_down_d || !w_down_q || !w_up_d || !w_up_q || !scratch || !mixed) return -4;
    if ((w_inject_d == nullptr) != (w_inject_q == nullptr)) return -4;
    if (mode != NORM_ONLY && !block_out) return -4;
    if (mode == COMBINE && !inj_prev) return -4;
    const bool has_inj = w_inject_q != nullptr;
    if (has_inj && !inj_out) return -4;
    if (!has_inj) inj_out = nullptr;
    if (!(eps > 0.0f)) return -4;
    const uintptr_t a16 = (uintptr_t)res | (uintptr_t)gamma | (uintptr_t)w_down_d | (uintptr_t)w_down_q
        | (uintptr_t)w_up_d | (uintptr_t)w_up_q | (uintptr_t)scratch | (uintptr_t)block_out | (uintptr_t)inj_prev
        | (uintptr_t)w_inject_d | (uintptr_t)w_inject_q;
    if ((a16 & 15) || ((uintptr_t)mixed & 7) || ((uintptr_t)inj_out & 3)) return -4;
    constexpr size_t F = sizeof(float);
    const size_t n = (size_t)rows;
    const Range rd[] = {
        {mode != NORM_ONLY ? block_out : nullptr, n * HIDDEN * F}, {mode == COMBINE ? inj_prev : nullptr, n * HC * F},
        {gamma, (size_t)WIDE * F},
        {w_inject_d, (size_t)HC * DROW * 2}, {w_inject_q, (size_t)HC * WIDE},
        {w_down_d, (size_t)LOW_RANK * DROW * 2}, {w_down_q, (size_t)LOW_RANK * WIDE},
        {w_up_d, (size_t)WIDE * UROW * 2}, {w_up_q, (size_t)WIDE * LOW_RANK}};
    const Range wr[] = {
        {res, n * WIDE * F}, {scratch, ((n - 1) * (size_t)scratch_stride + SCRATCH_F32) * F},
        {mixed, n * HIDDEN * F}, {inj_out, n * HC * F}};
    for (size_t i = 0; i < sizeof(wr) / sizeof(wr[0]); i++) {
        for (size_t j = i + 1; j < sizeof(wr) / sizeof(wr[0]); j++)
            if (overlap(wr[i], wr[j])) return -4;
        for (const auto& r : rd)
            if (overlap(wr[i], r)) return -4;
    }
    // block_out / inj_prev the mode never reads may be null: the kernels form row pointers from them, never read them
    if (!block_out) block_out = gamma;
    if (!inj_prev) inj_prev = gamma;
    try {
        sycl::queue& q = get_queue();
        const q4m_hc_mix_rows::RowsEnv& re = q4m_hc_mix_rows::rows_env(q);
        const int force = q4m_hc_mix_rows::g_force.load();
        // Default = two-launch: measured on B70 (unitrace -d, KD-HC U1) the row-parallel two-launch kernels take ~3x
        // less device time than the fused grid, whose 16 WGs run the rows of phase A one after another.
        if (force == 1 && re.fits && ((uintptr_t)mixed & 15) == 0) {
            q4m_hc_mix_rows::fused(q, mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d,
                                   w_down_q, w_up_d, w_up_q, scratch, scratch_stride, mixed, inj_out, rows, eps, re.cnt);
            q4m_hc_mix_rows::g_last.store(1);
        } else {
            q4m_hc_mix_rows::phase0(q, mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d,
                                    w_down_q, w_up_q, scratch, scratch_stride, inj_out, rows, eps);
            q4m_hc_mix_rows::phase1(q, mode, res, block_out, inj_prev, gamma, w_up_d, w_up_q, scratch,
                                    scratch_stride, mixed, rows);
            q4m_hc_mix_rows::g_last.store(2);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4m hc mix rows q8 SYCL error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4m hc mix rows q8 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4m hc mix rows q8 unknown error\n");
        return -3;
    }
}

// Test-only path selector of laiath_q4m_hc_mix_rows_q8 (not an env, so one process can run both device paths):
// force 0 auto (= the two-launch path), 1 the fused grid when the residency query admits it and mixed is 16 B
// aligned (else two-launch), 2 the two-launch path; force < 0 leaves the setting. Returns the path the last successful call took (1 fused,
// 2 two-launch, 0 none yet). Not for engine use.
extern "C" LAIATH_API
int laiath_q4m_hc_mix_rows_q8_path(int force)
{
    if (force >= 0 && force <= 2) q4m_hc_mix_rows::g_force.store(force);
    return q4m_hc_mix_rows::g_last.load();
}

// ============================================================================
// laiath_q4m_hc_mix_rows_bf16 (KD-2 item 2, task 12-09-qwen4-35b-a3b-concurrent-decode-s1-quality wp/KD-2.md): R-row
// variant of laiath_qwen4moe_hc_mix_decode (BF16 hc weights: the block-40 MTP draft mixes, whose hc tensors load as
// BF16) for the batched draft. Same row layout, scratch stride rule, row cap (20), modes, null rules, alignment and
// return codes as laiath_q4m_hc_mix_rows_q8; per row the result (res, mixed, inj_out) is BIT-EQUAL to one
// laiath_qwen4moe_hc_mix_decode call on that row's buffers: the device code per row is the m = 1 bf16 two-launch code
// (phase0 copied with row pointers, phase1_body reused; the m = 1 fused path gives the same bits), every reduction
// keeps the m = 1 order. Launches per call: 2 (phase0 rows: rows x (64 + 4) WGs; phase1 rows), whatever rows.
// Why a new symbol: the Q8 rows entry's ABI is Q8_0 SOA (scale + int8 pointer pairs); adding a dtype switch to it
// would change a symbol the batched AR host already calls. The m = 1 bf16 symbol and its kernels are untouched.
// ============================================================================
namespace q4m_hc_mix_rows_bf16 {
using namespace sycl::ext::intel::esimd;
namespace b1 = q4m_hc_mix;  // the m = 1 BF16 device code (helpers, constants)

class q4m_hc_mix_rows_bf16_p0_k;
class q4m_hc_mix_rows_bf16_p1_k;

// phase0 of b1 per row rw = group / nwg (row pointers offset by rw; W_up prefetch by row 0's WGs only).
void phase0(sycl::queue& q, int mode, const float* res, const float* block_out, const float* inj_prev,
            const float* gamma, const uint16_t* w_inject, const uint16_t* w_down, const uint16_t* w_up,
            float* scratch, int sstride, float* inj_out, int rows, float eps) {
    using namespace b1;
    const bool has_inj = w_inject != nullptr;
    const int nwg = NDOWN + (has_inj ? HC : 0);
    q.submit([&](sycl::handler& h) {
        h.parallel_for<q4m_hc_mix_rows_bf16_p0_k>(sycl::nd_range<1>((size_t)nwg * rows * T, T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<SLM_BYTES>();
            const int t = (int)it.get_local_id(0);
            const int gall = (int)it.get_group(0);
            const int rw = gall / nwg;
            const int grp = gall - rw * nwg;
            const bool inj_wg = grp >= NDOWN;
            const int ks = t % KS;
            const int rg = t / KS;
            const float* res_r = res + (size_t)rw * WIDE;
            const float* bo_r = block_out + (size_t)rw * HIDDEN;
            const float* ip_r = inj_prev + (size_t)rw * HC;
            float* lo_act = scratch + (size_t)rw * sstride;
            float* rinv_out = lo_act + LOW_RANK;

            simd<uint16_t, VL> wr[RPT][NKC];
            simd<uint16_t, VL> wk[NC];
            if (!inj_wg) {
#pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    const uint16_t* wp = w_down + (size_t)(grp * R + rg * RPT + r) * WIDE;
#pragma unroll
                    for (int i = 0; i < NKC; ++i)
                        wr[r][i] = block_load<uint16_t, VL>(wp + (size_t)(ks + i * KS) * VL);
                }
            } else {
                const uint16_t* wp = w_inject + (size_t)(grp - NDOWN) * WIDE;
#pragma unroll
                for (int i = 0; i < NC; ++i) wk[i] = block_load<uint16_t, VL>(wp + (size_t)(t + i * T) * VL);
            }
            const simd<float, HC> wv = stream_weights(mode, ip_r);

            simd<float, VL> rn[NC];
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const int c = t + i * T;
                const int s = c >> 4;
                simd<float, VL> bo = 0.0f;
                if (mode != NORM_ONLY) bo = block_load<float, VL>(bo_r + (size_t)(c & 15) * VL);
                rn[i] = rnew_chunk(mode, res_r + (size_t)c * VL, bo, float(wv[s]));
                simd<float, VL> sq = rn[i] * rn[i];
                simd<float, 16> a = sq.template select<16, 1>(0);
#pragma unroll
                for (int cc = 1; cc < VL / 16; ++cc) a += sq.template select<16, 1>(cc * 16);
                simd<float, 4> part = 0.0f;
                part[0] = reduce<float>(a, std::plus<>());
                slm_block_store<float, 4>((uint32_t)(OFF_PART + c * 16), part);
            }
            if (!inj_wg && rw == 0) wup_prefetch<NDOWN * T>(reinterpret_cast<const uint8_t*>(w_up), grp * T + t);
            barrier();
            simd<float, HC> ri;
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                simd<float, 64> pv = slm_block_load<float, 64>((uint32_t)(OFF_PART + s * 16 * 16));
                simd<float, 16> sv = pv.template select<16, 4>(0);
                ri[s] = reduce<float>(sv, std::plus<>());
            }
            ri = 1.0f / sqrt(ri * (1.0f / (float)HIDDEN) + eps);
            if (grp == 0 && t == 0) block_store<float, HC>(rinv_out, ri);

            if (!inj_wg) {
#pragma unroll
                for (int i = 0; i < NC; ++i) {
                    const int c = t + i * T;
                    simd<float, VL> g = block_load<float, VL>(gamma + (size_t)c * VL);
                    simd<float, VL> xb = bf16_rne<VL>(rn[i] * float(ri[c >> 4]) * g);
                    slm_block_store<float, VL>((uint32_t)(OFF_XN + c * VL * 4), xb);
                }
                barrier();
                simd<float, 16> acc[RPT];
#pragma unroll
                for (int r = 0; r < RPT; ++r) acc[r] = 0.0f;
#pragma unroll
                for (int i = 0; i < NKC; ++i) {
                    simd<float, VL> x = slm_block_load<float, VL>((uint32_t)(OFF_XN + (ks + i * KS) * VL * 4));
#pragma unroll
                    for (int r = 0; r < RPT; ++r) {
                        simd<float, VL> p = bf16_up<VL>(wr[r][i]) * x;
#pragma unroll
                        for (int cc = 0; cc < VL / 16; ++cc) acc[r] += p.template select<16, 1>(cc * 16);
                    }
                }
#pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    simd<float, 4> part = 0.0f;
                    part[0] = reduce<float>(acc[r], std::plus<>());
                    slm_block_store<float, 4>((uint32_t)(OFF_RED + ((rg * RPT + r) * KS + ks) * 16), part);
                }
                barrier();
                if (t < R) {
                    simd<float, 4> sum = slm_block_load<float, 4>((uint32_t)(OFF_RED + t * KS * 16));
#pragma unroll
                    for (int k = 1; k < KS; ++k)
                        sum += slm_block_load<float, 4>((uint32_t)(OFF_RED + (t * KS + k) * 16));
                    simd<float, 4> x = sum * 0.25f;
                    simd<float, 4> y = bf16_rne<4>(x / (1.0f + exp(-x)));
                    lo_act[grp * R + t] = y[0];
                }
            } else {
                simd<float, 16> acc = 0.0f;
#pragma unroll
                for (int i = 0; i < NC; ++i) {
                    const int c = t + i * T;
                    simd<float, VL> g = block_load<float, VL>(gamma + (size_t)c * VL);
                    simd<float, VL> xn = rn[i] * float(ri[c >> 4]) * g;
                    simd<float, VL> p = xn * bf16_up<VL>(wk[i]);
#pragma unroll
                    for (int cc = 0; cc < VL / 16; ++cc) acc += p.template select<16, 1>(cc * 16);
                }
                simd<float, 4> part = 0.0f;
                part[0] = reduce<float>(acc, std::plus<>());
                slm_block_store<float, 4>((uint32_t)(OFF_RED + t * 16), part);
                barrier();
                if (t == 0) {
                    simd<float, 4> sum = slm_block_load<float, 4>((uint32_t)OFF_RED);
#pragma unroll
                    for (int g2 = 1; g2 < T; ++g2) sum += slm_block_load<float, 4>((uint32_t)(OFF_RED + g2 * 16));
                    inj_out[(size_t)rw * HC + (grp - NDOWN)] = sum[0];
                }
            }
        });
    });
}

void phase1(sycl::queue& q, int mode, float* res, const float* block_out, const float* inj_prev,
            const float* gamma, const uint16_t* w_up, float* scratch, int sstride, float* mixed, int rows) {
    using namespace b1;
    constexpr int NT = HIDDEN / P1_JPT;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<q4m_hc_mix_rows_bf16_p1_k>(sycl::nd_range<1>((size_t)NT * rows, P1_WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = (int)it.get_global_id(0);
            const int rw = gid / NT;
            const float* lo_r = scratch + (size_t)rw * sstride;
            phase1_body<P1_JPT>((gid - rw * NT) * P1_JPT, mode, res + (size_t)rw * WIDE,
                                block_out + (size_t)rw * HIDDEN, inj_prev + (size_t)rw * HC, gamma, w_up,
                                lo_r, lo_r + LOW_RANK, mixed + (size_t)rw * HIDDEN);
        });
    });
}
} // namespace q4m_hc_mix_rows_bf16

extern "C" LAIATH_API
int laiath_q4m_hc_mix_rows_bf16(
    int mode, float* res, const float* block_out, const float* inj_prev, const float* gamma,
    const uint16_t* w_inject, const uint16_t* w_down, const uint16_t* w_up, float* scratch, int scratch_stride,
    float* mixed, float* inj_out, int rows, int hc, int hidden, int low_rank, float eps)
{
    using namespace q4m_hc_mix;
    using q4m_hc_mix_rows::ROWS_CAP;
    using q4m_hc_mix_rows::SCR_MIN;
    if (hc != HC || hidden != HIDDEN || low_rank != LOW_RANK) return -4;
    if (mode != NORM_ONLY && mode != COMBINE && mode != INIT) return -4;
    if (rows < 1 || rows > ROWS_CAP) return -4;
    if (scratch_stride < SCR_MIN || (scratch_stride % 16) != 0) return -4;
    if (!res || !gamma || !w_down || !w_up || !scratch || !mixed) return -4;
    if (mode != NORM_ONLY && !block_out) return -4;
    if (mode == COMBINE && !inj_prev) return -4;
    if (w_inject && !inj_out) return -4;
    if (!w_inject) inj_out = nullptr;
    if (!(eps > 0.0f)) return -4;
    const uintptr_t a16 = (uintptr_t)res | (uintptr_t)gamma | (uintptr_t)w_down | (uintptr_t)w_up
        | (uintptr_t)scratch | (uintptr_t)block_out | (uintptr_t)inj_prev | (uintptr_t)w_inject;
    if ((a16 & 15) || ((uintptr_t)mixed & 7) || ((uintptr_t)inj_out & 3)) return -4;
    constexpr size_t F = sizeof(float);
    const size_t n = (size_t)rows;
    const Range rd[] = {
        {mode != NORM_ONLY ? block_out : nullptr, n * HIDDEN * F}, {mode == COMBINE ? inj_prev : nullptr, n * HC * F},
        {gamma, (size_t)WIDE * F}, {w_inject, (size_t)HC * WIDE * 2}, {w_down, (size_t)LOW_RANK * WIDE * 2},
        {w_up, (size_t)WIDE * LOW_RANK * 2}};
    const Range wr[] = {
        {res, n * WIDE * F}, {scratch, ((n - 1) * (size_t)scratch_stride + SCRATCH_F32) * F},
        {mixed, n * HIDDEN * F}, {inj_out, n * HC * F}};
    for (size_t i = 0; i < sizeof(wr) / sizeof(wr[0]); i++) {
        for (size_t j = i + 1; j < sizeof(wr) / sizeof(wr[0]); j++)
            if (overlap(wr[i], wr[j])) return -4;
        for (const auto& r : rd)
            if (overlap(wr[i], r)) return -4;
    }
    // block_out / inj_prev the mode never reads may be null: the kernels form row pointers from them, never read them
    if (!block_out) block_out = gamma;
    if (!inj_prev) inj_prev = gamma;
    try {
        sycl::queue& q = get_queue();
        q4m_hc_mix_rows_bf16::phase0(q, mode, res, block_out, inj_prev, gamma, w_inject, w_down, w_up, scratch,
                                     scratch_stride, inj_out, rows, eps);
        q4m_hc_mix_rows_bf16::phase1(q, mode, res, block_out, inj_prev, gamma, w_up, scratch, scratch_stride, mixed,
                                     rows);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4m hc mix rows bf16 SYCL error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4m hc mix rows bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4m hc mix rows bf16 unknown error\n");
        return -3;
    }
}

// ============================================================================
// laiath_qwen4moe_hc_q8_widen_bf16 (item K1b, task plan "### Design (round t60)"): device widen of one Q8_0
// SOA hc weight to BF16 for the qwen4moe prefill hc readers (hc_combine_norm w_inject, bf16w matvec / GEMM
// w_down / w_up), which read BF16 only, so prefill can serve from the same Q8_0 SOA copy decode reads.
//   out[r * n_in + k] = bf16_rne(float(d[r * (n_in / 32) + k / 32]) * float(q[r * n_in + k]))
// Bits equal the engine loader's widening `q8_0_rows_to_bf16` (weights_qwen4moe.rs: f64 d * q -> f32 ->
// `f32_to_bf16_rne`, a NaN keeps its high half with bit 0x40 set): f32(d) * f32(q) is exact (fp16 d has 11
// significant bits, |q| <= 128 has 8), so it equals the f64 product rounded to f32; the RNE step and the NaN
// rule below are that function's, bit for bit.
// Why a new symbol, not `laiath_dequant_iq_to_bf16` extended by a parameter: that entry takes one AOS packed
// pointer and dispatches on the IQ dtypes 20 / 21 / 23 (dequant_matvec_iq.cpp); the hc weights exist on the
// device only as the Q8_0 SOA pair (two pointers, weights.rs `split_q8_to_soa`), so extending it would change
// the signature of an IQ entry for all its callers with a second pointer none of its dtypes uses.
// Layout: d fp16 [rows, n_in / 32], q int8 [rows, n_in], out bf16 [rows, n_in], all row-major and dense, so
// the op is flat over N = rows * n_in: element e reads d[e / 32] and q[e].
// Work split: one work-item (ESIMD thread) per 256-element span (8 Q8_0 blocks: 16 B of d, 256 B of q, 512 B of
// out; every offset is a multiple of 16 B from 16 B aligned bases); the N % 256 tail is one work-item per
// 32-element block (scalar scale read). No SLM, no atomics, no reduction; every output element has exactly one
// writer and nothing outside out[0, N) is written (deterministic run to run).
// Requires rows > 0, n_in > 0, n_in % 32 == 0, d / q / out non-null and 16 B aligned, out not overlapping d or q
// (d and q are only read). Returns 0, -4 bad args (no launch), -1/-2/-3 SYCL / std / foreign exception.
// Submitted on get_queue() (the in-order main queue); returns without waiting.
// ============================================================================
namespace q4m_hc_widen {
using namespace sycl::ext::intel::esimd;

constexpr int GS = 32;   // Q8_0 block
constexpr int VL = 256;  // elements per main work-item
constexpr int WG = 16;   // work-items per work-group

static_assert(VL % GS == 0 && (VL / GS) * 2 == 16, "one 16 B scale load per main work-item");

// bf16 bits of float(d) * float(q), RNE, NaN -> (high half) | 0x40 (weights_qwen4moe.rs f32_to_bf16_rne)
template <int N>
ESIMD_INLINE simd<uint16_t, N> widen(simd<int8_t, N> q, simd<float, N / GS> s) {
    simd<float, N> sc = s.template replicate_vs_w_hs<N / GS, 1, GS, 0>(0);
    simd<float, N> v = convert<float>(q) * sc;
    simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> r = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    simd<uint32_t, N> nan = (u >> 16) | 0x40u;
    r.merge(nan, (u & 0x7FFFFFFFu) > 0x7F800000u);
    return convert<uint16_t>(r);
}

} // namespace q4m_hc_widen

extern "C" LAIATH_API
int laiath_qwen4moe_hc_q8_widen_bf16(const uint16_t* d, const int8_t* q, uint16_t* out, int rows, int n_in)
{
    using namespace q4m_hc_widen;
    if (!d || !q || !out) return -4;
    if (rows <= 0 || n_in <= 0 || (n_in % GS) != 0) return -4;
    if ((((uintptr_t)d | (uintptr_t)q | (uintptr_t)out) & 15) != 0) return -4;
    const size_t n = (size_t)rows * (size_t)n_in;
    const q4m_hc_mix::Range wr{out, n * 2};
    if (q4m_hc_mix::overlap(wr, {d, n / GS * 2}) || q4m_hc_mix::overlap(wr, {q, n})) return -4;
    const size_t n_main = n / VL;
    const size_t n_items = n_main + (n % VL) / GS;
    const size_t global = (n_items + WG - 1) / WG * WG;
    try {
        sycl::queue& qu = get_queue();
        qu.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const size_t i = it.get_global_id(0);
                if (i >= n_items) return;
                if (i < n_main) {
                    const size_t e = i * VL;
                    simd<uint16_t, VL / GS> dw = block_load<uint16_t, VL / GS>(d + e / GS, properties{alignment<16>});
                    simd<sycl::half, VL / GS> dh = dw.template bit_cast_view<sycl::half>();
                    simd<int8_t, VL> qv = block_load<int8_t, VL>(q + e, properties{alignment<16>});
                    block_store<uint16_t, VL>(out + e, widen<VL>(qv, convert<float>(dh)), properties{alignment<16>});
                } else {
                    const size_t e = n_main * VL + (i - n_main) * GS;
                    simd<float, 1> s = (float)sycl::bit_cast<sycl::half>(d[e / GS]);
                    simd<int8_t, GS> qv = block_load<int8_t, GS>(q + e, properties{alignment<16>});
                    block_store<uint16_t, GS>(out + e, widen<GS>(qv, s), properties{alignment<16>});
                }
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe hc q8 widen bf16 SYCL error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe hc q8 widen bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe hc q8 widen bf16 unknown error\n");
        return -3;
    }
}
