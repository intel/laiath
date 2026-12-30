// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4exp hyper-connection (hc) mix kernels (plan.md s7 K5, contract C-HC).
//
// Design doc: .trellis/tasks/11-10-qwen38-flash-next-iq2xs-s1-quality/kernels/K5-hc_mix.md
// Formula source F5 (design input only): per sublayer, residual R[t] = 4 streams x n_embd (f32,
// stream-major, contiguous by stream):
//   xn[t,s,:]  = R[t,s,:] * rsqrt(mean(R[t,s,:]^2) + eps) * gamma[s*n_embd + :]   (grouped RMSNorm:
//                one RMS per STREAM, a distinct gamma per element of the 4*n_embd layout; the GGUF
//                gamma is already the folded (1 + w))
//   inj[t,k]   = W_inject[k,:] . xn[t,:]                    (k < 4, raw logit, bf16 weights)
//   lo[t,:]    = silu((W_down . xn[t,:]) / 4)                 (W_down matvec: K4)
//   gate[t,:]  = W_up . lo[t,:]                               (K4)
//   mixed[t,j] = (1/4) * sum_s xn[t,s,j] * sigmoid(gate[t,s*n_embd + j])
//   block_out  = sublayer(mixed)
//   R[t,s,:]  += block_out[t,:] * 2*sigmoid(inj[t,s] / 4)
// Model init: R[t,s,:] = embedding[t,:] for every s. Head: the final mix (no inject) is the output norm.
//
// Existing entry considered: laiath_esimd_rms_norm{,_mt} (esimd_elementwise.cpp) normalise rows
// with ONE shared weight vector; the hc norm needs one RMS per 2560-wide stream but a different
// gamma slice per stream, so 4*T separate launches (decode: 4 per sublayer, prefill: 4*T) would be
// needed. The fused add+norm kernels add an unscaled addend; the hc combine scales the addend by a
// per-stream sigmoid weight that is itself produced by the previous mix. Hence a new TU with new
// symbols only; the BF16 down/up matvecs stay K4's.
//
// Entry points (all f32 residual, global queue, rc 0 ok, -4 bad shape/args, -1..-3 exceptions):
//   laiath_esimd_hc_combine_norm  combine (or init) + grouped norm + inject dot, 4 WGs per token (KH1-A)
//   laiath_esimd_hc_lowrank_act   lo = silu(lo / hc) in place (+ optional bf16 copy)
//   laiath_esimd_hc_pre           mixed = mean_s(xn * sigmoid(gate)) (+ optional bf16 copy)
//   laiath_esimd_hc_combine_norm_rms  combine_norm + per-(token, stream) 1/rms output
//   laiath_esimd_hc_up_collapse   prefill: gate = lo_bf16 . W_up^T on XMX (DPAS) fused with the collapse,
//                                 xn recomputed from R * rms_inv * gamma (bit-identical to combine_norm's xn);
//                                 neither gate nor xn f32 touches memory
//   laiath_esimd_hc_bcde_fused    decode / verify rows (ntok <= 8): down + act + up + collapse in 2 launches,
//                                 bit-identical per row to the bf16w / lowrank_act / bf16w / hc_pre chain
//
// Skills: S-104 intel-esimd-base (block_load/store, vector widths), S-103 esimd-lsc-slm (slm_init
// first, uniform barriers only), S-105 intel-esimd-fuse (combine + norm + inject dot fused so R is
// read once), S-302 esimd-kernel-testing (f64 CPU oracle, NaN guard, R2R).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <functional>
#include <mutex>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif
#include "ffi.h"

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;

extern sycl::queue& get_queue();

namespace {

constexpr int HC_EPT = 64;                // elements per chunk (one block_load)
constexpr int HC_N = 4;                   // hyper-connection streams (hc_count)
constexpr int HC_TPS = 8;                 // threads per stream
constexpr int HC_WG = HC_N * HC_TPS;      // 32 threads per token work-group
constexpr int HC_MAX_NCH = 8;             // n_embd <= 8 * 512 = 4096
constexpr int HC_SLM_FLOATS = HC_WG + HC_N * HC_WG;  // sumsq partials + inject partials
constexpr int HC_KS4_MAX_NTOK = 8;       // KH1-A: 4 WGs per token up to this many tokens, else 1

enum HcMode : int { HC_NORM_ONLY = 0, HC_COMBINE = 1, HC_INIT = 2 };

// RNE f32 -> bf16, bit-identical to f32_vec_to_bf16_vec in esimd_elementwise.cpp (copied: that one is
// file-static).
inline simd<uint16_t, HC_EPT> hc_f32_to_bf16(simd<float, HC_EPT> v) {
    simd<uint32_t, HC_EPT> bits = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, HC_EPT> bias = ((bits >> 16) & uint32_t(1)) + uint32_t(0x7FFFu);
    simd<uint32_t, HC_EPT> rounded = (bits + bias) >> 16;
    auto view = rounded.template bit_cast_view<uint16_t>();
    return view.template select<HC_EPT, 2>(0);
}

inline simd<float, HC_EPT> hc_bf16_to_f32(simd<uint16_t, HC_EPT> b) {
    simd<uint32_t, HC_EPT> u = b;
    u = u << 16;
    return u.template bit_cast_view<float>();
}

// KH1-A (task 12-11-qwen38-flash-iq2-mtp WP-S1q27d; design doc .laiath/tasks/12-11-qwen38-flash-iq2-mtp/kd/
// KH1A-hc-combine-norm.md). The 8501c8f34 kernel ran ONE 32-thread work-group per token: at verify / decode
// (ntok 1..5) that is 1..5 work-groups on a 32-Xe-core device, and one Xe core's instruction throughput plus its
// serial chain (res -> barrier -> gamma load -> barrier-free norm -> W_inject load -> inject -> barrier) bounded
// it (6.06 us at m = 3). Now:
//   * KS = 4 work-groups per token when the inject dot is requested and ntok <= 8 (verify / decode / draft rows):
//     WG (t, k) recomputes the whole token's
//     combine + per-stream sum of squares + norm, and computes only inj_out[t, k];
//   * KS = 1 (no inject: the head mix, the combine-only prelude; or ntok > 8: prefill, where the device is
//     already full): one WG per token, as before, its inject (when requested) the 8501c8f34 loop over the 4 rows;
//   * every load the WG needs (gamma, its W_inject row, res / block_out) is issued before the first barrier
//     (gamma and W_inject are no longer behind the sum-of-squares barrier).
// Bits (C-KH1A): thread tid of every WG owns stream s = tid / 8 and the chunks i*8 + (tid % 8), i < NCH, of
// that stream, exactly as the 8501c8f34 kernel; per-lane chains (acc += x*x, a += x*w over i = 0..NCH-1), the
// reduce<float> of each 64-lane vector, the 8-partial per-stream reduce and the 32-partial reduce of inject row k
// are the same operations in the same order (the TU builds with -fno-associative-math -ffp-contract=off), so
// every WG of a token holds bit-identical res / rms_inv / xn, and inj_out[t, k] is the old value bit for bit.
// Stores (each output element written exactly once): xn_f32 / xn_bf16 / rms_out of stream s by WG k == s
// (KS = 4) or by the only WG (KS = 1); inj_out[t, k] by thread 0 of WG k; res:
//   INIT    (nobody reads res)          -> WG k == 0, before the barrier;
//   COMBINE (every WG reads res first)  -> KS = 1: the WG itself, before the barrier (as before);
//                                          KS = 4: the LAST WG of the token to arrive at the token's arrival
//                                          counter. Each WG's thread 0 arrives (device-scope atomic add) after
//                                          the sum-of-squares barrier, i.e. after all 32 threads consumed their
//                                          res loads; the arrival that returns old % 4 == 3 is the fourth, so
//                                          every WG of the token has read res when that WG writes it. Wait-free
//                                          (no WG ever waits for another), so no co-residency assumption.
//                                          Counters are monotonic (never reset; 4 per token per launch, so
//                                          old % 4 is exact across launches, u32 wrap included).
//   NORM_ONLY                           -> never written.
// Barriers: do_norm / KS are uniform over a WG; every barrier is reached by all 32 threads.
template <int NCH, int KS>
int hc_combine_norm_impl(sycl::queue& q, int mode, float* res, const float* block_out,
                         const float* inj_prev, const float* gamma, const uint16_t* w_inject,
                         float* xn_f32, uint16_t* xn_bf16, float* inj_out, float* rms_out, int ntok,
                         float eps, uint32_t* cnt) {
    static_assert(NCH >= 1 && NCH <= HC_MAX_NCH, "NCH must be in 1..8 (n_embd = NCH * 512)");
    static_assert(KS == 1 || KS == HC_N, "KS: 1 WG per token (no inject) or one WG per inject row");
    constexpr int N_EMBD = NCH * HC_TPS * HC_EPT;
    constexpr int HC_DIM = HC_N * N_EMBD;
    constexpr int VLEN = NCH * HC_EPT;
    constexpr int SLM_SS = 0;                         // [32] sum-of-squares partials
    constexpr int SLM_INJ = HC_WG;                    // [32 * rows] inject partials (KS = 4: row k; KS = 1: 4 rows)
    constexpr int SLM_LAST = (1 + HC_N) * HC_WG;      // [1]  last-arrival flag (KS = 4, COMBINE)
    constexpr int SLM_FLOATS = (1 + HC_N) * HC_WG + 16;
    const bool do_norm = gamma != nullptr;    // KS == 4 implies gamma and w_inject (entry checks)
    const bool do_inj = w_inject != nullptr;  // KS == 1: optional (prefill rows ntok > 8, or none)

    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)ntok * KS * HC_WG), sycl::range<1>(HC_WG)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                slm_init(SLM_FLOATS * (int)sizeof(float));

                const int t = (int)it.get_group(0) / KS;
                const int k = (int)it.get_group(0) % KS;
                const int tid = (int)it.get_local_id(0);
                const int s = tid / HC_TPS;
                const int l = tid % HC_TPS;
                const size_t row = (size_t)t * HC_DIM + (size_t)s * N_EMBD;  // stream row offset
                const size_t brow = (size_t)t * N_EMBD;                     // block_out row
                const bool mine = KS == 1 || s == k;                         // stores stream s's xn / rms

                // gamma / W_inject row k first: independent of res, in flight with the res loads below
                simd<float, VLEN> gv;
                simd<uint16_t, VLEN> wv;
                if (do_norm) {
#pragma unroll
                    for (int i = 0; i < NCH; i++) {
                        const int c = (i * HC_TPS + l) * HC_EPT;
                        gv.template select<HC_EPT, 1>(i * HC_EPT) =
                            block_load<float, HC_EPT>(gamma + (size_t)s * N_EMBD + c);
                    }
                }
                if constexpr (KS == HC_N) {
#pragma unroll
                    for (int i = 0; i < NCH; i++) {
                        const int c = (i * HC_TPS + l) * HC_EPT;
                        wv.template select<HC_EPT, 1>(i * HC_EPT) = block_load<uint16_t, HC_EPT>(
                            w_inject + (size_t)k * HC_DIM + (size_t)s * N_EMBD + c);
                    }
                }

                simd<float, VLEN> v;
                if (mode == HC_INIT) {
#pragma unroll
                    for (int i = 0; i < NCH; i++) {
                        const int c = (i * HC_TPS + l) * HC_EPT;
                        v.template select<HC_EPT, 1>(i * HC_EPT) =
                            block_load<float, HC_EPT>(block_out + brow + c);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < NCH; i++) {
                        const int c = (i * HC_TPS + l) * HC_EPT;
                        v.template select<HC_EPT, 1>(i * HC_EPT) =
                            block_load<float, HC_EPT>(res + row + c);
                    }
                    if (mode == HC_COMBINE) {
                        // scatter weight 2*sigmoid(inj / hc); inj_prev is the previous mix's raw logit
                        const float z = inj_prev[(size_t)t * HC_N + s] * (1.0f / (float)HC_N);
                        const float w = 2.0f / (1.0f + sycl::exp(-z));
#pragma unroll
                        for (int i = 0; i < NCH; i++) {
                            const int c = (i * HC_TPS + l) * HC_EPT;
                            simd<float, HC_EPT> b = block_load<float, HC_EPT>(block_out + brow + c);
                            v.template select<HC_EPT, 1>(i * HC_EPT) += b * w;
                        }
                    }
                }
                if ((mode == HC_INIT && k == 0) || (mode == HC_COMBINE && KS == 1)) {
#pragma unroll
                    for (int i = 0; i < NCH; i++) {
                        const int c = (i * HC_TPS + l) * HC_EPT;
                        simd<float, HC_EPT> x = v.template select<HC_EPT, 1>(i * HC_EPT);
                        block_store<float, HC_EPT>(res + row + c, x);
                    }
                }
                if (!do_norm) return;   // KS == 1 only; uniform over the WG, no barrier reached

                simd<float, HC_EPT> acc = 0.0f;
#pragma unroll
                for (int i = 0; i < NCH; i++) {
                    simd<float, HC_EPT> x = v.template select<HC_EPT, 1>(i * HC_EPT);
                    acc += x * x;
                }
                simd<float, 1> pv = reduce<float>(acc, std::plus<>());
                slm_block_store<float, 1>((uint32_t)((SLM_SS + tid) * sizeof(float)), pv);
                barrier();
                if constexpr (KS == HC_N) {
                    // every thread of this WG has consumed its res loads: arrive (COMBINE only)
                    if (mode == HC_COMBINE && tid == 0) {
                        simd<uint32_t, 1> old = atomic_update<atomic_op::add, uint32_t, 1>(
                            cnt, simd<uint32_t, 1>((uint32_t)t * 4u), simd<uint32_t, 1>(1u), simd_mask<1>(1));
                        simd<float, 1> last = ((old[0] & 3u) == 3u) ? 1.0f : 0.0f;
                        slm_block_store<float, 1>((uint32_t)(SLM_LAST * sizeof(float)), last);
                    }
                }
                // every thread of the stream reduces the same 8 partials in the same order
                simd<float, HC_TPS> parts =
                    slm_block_load<float, HC_TPS>((uint32_t)((SLM_SS + s * HC_TPS) * sizeof(float)));
                const float total = reduce<float>(parts, std::plus<>());
                const float rms_inv = 1.0f / sycl::sqrt(total / (float)N_EMBD + eps);
                // per-(token, stream) 1/rms for the fused up + collapse (which recomputes xn from R)
                if (rms_out != nullptr && mine && l == 0) rms_out[(size_t)t * HC_N + s] = rms_inv;

                simd<float, HC_EPT> a = 0.0f;
#pragma unroll
                for (int i = 0; i < NCH; i++) {
                    const int c = (i * HC_TPS + l) * HC_EPT;
                    simd<float, HC_EPT> g = gv.template select<HC_EPT, 1>(i * HC_EPT);
                    simd<float, HC_EPT> x = v.template select<HC_EPT, 1>(i * HC_EPT);
                    x = x * rms_inv * g;
                    if constexpr (KS == 1) v.template select<HC_EPT, 1>(i * HC_EPT) = x;  // res already stored
                    if (xn_f32 && mine) block_store<float, HC_EPT>(xn_f32 + row + c, x);
                    if (xn_bf16 && mine) block_store<uint16_t, HC_EPT>(xn_bf16 + row + c, hc_f32_to_bf16(x));
                    if constexpr (KS == HC_N) {
                        simd<uint16_t, HC_EPT> wb = wv.template select<HC_EPT, 1>(i * HC_EPT);
                        a += x * hc_bf16_to_f32(wb);
                    }
                }
                if constexpr (KS == HC_N) {
                    simd<float, 1> p = reduce<float>(a, std::plus<>());
                    slm_block_store<float, 1>((uint32_t)((SLM_INJ + tid) * sizeof(float)), p);
                    barrier();
                    if (tid == 0) {
                        simd<float, HC_WG> parts2 =
                            slm_block_load<float, HC_WG>((uint32_t)(SLM_INJ * sizeof(float)));
                        inj_out[(size_t)t * HC_N + k] = reduce<float>(parts2, std::plus<>());
                    }
                    if (mode == HC_COMBINE) {
                        // flag written before the barrier above by thread 0
                        simd<float, 1> last = slm_block_load<float, 1>((uint32_t)(SLM_LAST * sizeof(float)));
                        if (last[0] != 0.0f) {
#pragma unroll
                            for (int i = 0; i < NCH; i++) {
                                const int c = (i * HC_TPS + l) * HC_EPT;
                                simd<float, HC_EPT> x = v.template select<HC_EPT, 1>(i * HC_EPT);
                                block_store<float, HC_EPT>(res + row + c, x);
                            }
                        }
                    }
                } else {
                    // KS = 1 with inject (ntok > 8): the 8501c8f34 inject loop and SLM order, W_inject from memory
                    if (do_inj) {
#pragma unroll
                        for (int kk = 0; kk < HC_N; kk++) {
                            simd<float, HC_EPT> a1 = 0.0f;
#pragma unroll
                            for (int i = 0; i < NCH; i++) {
                                const int c = (i * HC_TPS + l) * HC_EPT;
                                simd<uint16_t, HC_EPT> wb = block_load<uint16_t, HC_EPT>(
                                    w_inject + (size_t)kk * HC_DIM + (size_t)s * N_EMBD + c);
                                simd<float, HC_EPT> x = v.template select<HC_EPT, 1>(i * HC_EPT);
                                a1 += x * hc_bf16_to_f32(wb);
                            }
                            simd<float, 1> p = reduce<float>(a1, std::plus<>());
                            slm_block_store<float, 1>((uint32_t)((SLM_INJ + kk * HC_WG + tid) * sizeof(float)), p);
                        }
                        barrier();
                        if (tid < HC_N) {
                            simd<float, HC_WG> parts2 = slm_block_load<float, HC_WG>(
                                (uint32_t)((SLM_INJ + tid * HC_WG) * sizeof(float)));
                            inj_out[(size_t)t * HC_N + tid] = reduce<float>(parts2, std::plus<>());
                        }
                    }
                }
            });
    });
    return 0;
}

struct HcCntEnv {
    uint32_t* cnt = nullptr;
    size_t cap = 0;
    sycl::context* ctx = nullptr;
    sycl::device* dev = nullptr;
};

// Per-token arrival counters of the KS = 4 COMBINE launch: device USM, zeroed at allocation, never reset (see the
// kernel comment), grown by doubling (the old block is freed after a queue wait). Context / device change (e.g.
// laiath_gpu_reset): the old pointer is dropped, never freed against a rebuilt context (as esimd_qwen4moe_hc_mix_
// decode.cpp fused_env). nullptr on allocation failure (the entry then returns -1: no other route).
inline uint32_t* hc_cnt(sycl::queue& q, int ntok) {
    static std::mutex mu;
    static HcCntEnv env;
    std::lock_guard<std::mutex> lk(mu);
    if (env.ctx && (q.get_context() != *env.ctx || q.get_device() != *env.dev)) {
        delete env.ctx;
        delete env.dev;
        env = HcCntEnv{};
    }
    if (env.cap < (size_t)ntok) {
        size_t cap = env.cap ? env.cap : 64;
        while (cap < (size_t)ntok) cap *= 2;
        uint32_t* c = sycl::malloc_device<uint32_t>(cap, q);
        if (!c) return nullptr;
        q.memset(c, 0, cap * sizeof(uint32_t)).wait();
        if (env.cnt) {
            q.wait();
            sycl::free(env.cnt, q);
        }
        env.cnt = c;
        env.cap = cap;
        if (!env.ctx) {
            env.ctx = new sycl::context(q.get_context());
            env.dev = new sycl::device(q.get_device());
        }
    }
    return env.cnt;
}

// q4m-dec-H4 LAIATH_H_MOE_DEFER (default off): COMBINE-mode hc_combine_norm_impl that also does the MoE prefill
// "combine" (q4m_pfv1::launch_combine_v1) of the previous layer, so the routed sum C never goes to memory:
//   blk[t,:] = fl(C[t,:] + S[t,:]),  C[t,:] = (..(down[pos[t,0]] * w[t,0]) + down[pos[t,1]] * w[t,1] ..) (slot order),
//   S = the shared-expert down GEMM's row-scaled output (written WITHOUT the oneDNN sum post-op).
// The C chain is launch_combine_v1's expression verbatim; fl(C + S) is what the oneDNN sum(1.0) post-op computed on
// dst = C (checked bit-equal at m = 4096 / 3860 / 2204, H_art/cb/dn.cpp) -> blk is bit-identical to today's block_out,
// and the rest of the kernel is hc_combine_norm_impl's COMBINE path. Thread (s, l) builds the blk chunks i = s, s + 4,
// .. of the token into SLM (8 rows x 256 B loads each), one barrier, then every stream reads blk from SLM.
// Saves per call the combine's C write + the GEMM's dst read (2 x m x 8 KB) and one launch.
template <int NCH>
int hc_combine_norm_moe_impl(sycl::queue& q, float* res, const float* s_blk, const float* down, const int* pos,
                             const float* wgt, const float* inj_prev, const float* gamma, const uint16_t* w_inject,
                             uint16_t* xn_bf16, float* inj_out, float* rms_out, int ntok, float eps) {
    constexpr int N_EMBD = NCH * HC_TPS * HC_EPT;
    constexpr int HC_DIM = HC_N * N_EMBD;
    constexpr int VLEN = NCH * HC_EPT;
    constexpr int TOPK = 8;
    constexpr int BLK_OFF = 256;   // floats: blk of the token after the partial-sum region (HC_SLM_FLOATS = 160)
    static_assert(HC_SLM_FLOATS <= BLK_OFF, "SLM layout");
    const bool do_inj = w_inject != nullptr;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)ntok * HC_WG), sycl::range<1>(HC_WG)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                slm_init((BLK_OFF + N_EMBD) * (int)sizeof(float));
                const int t = (int)it.get_group(0);
                const int tid = (int)it.get_local_id(0);
                const int s = tid / HC_TPS;
                const int l = tid % HC_TPS;
                const size_t row = (size_t)t * HC_DIM + (size_t)s * N_EMBD;
                const size_t brow = (size_t)t * N_EMBD;
                {
                    simd<float, 8> w8 = block_load<float, 8>(wgt + (size_t)t * TOPK);
                    simd<int, 8> p8 = block_load<int, 8>(pos + (size_t)t * TOPK);
#pragma unroll
                    for (int i = s; i < NCH; i += HC_N) {
                        const int c = (i * HC_TPS + l) * HC_EPT;
                        simd<float, HC_EPT> acc = block_load<float, HC_EPT>(down + (size_t)p8[0] * N_EMBD + c) * (float)w8[0];
#pragma unroll
                        for (int j = 1; j < TOPK; ++j) {
                            simd<float, HC_EPT> d = block_load<float, HC_EPT>(down + (size_t)p8[j] * N_EMBD + c);
                            acc += d * (float)w8[j];
                        }
                        simd<float, HC_EPT> sb = block_load<float, HC_EPT>(s_blk + brow + c);
                        acc = acc + sb;
                        slm_block_store<float, HC_EPT>((uint32_t)((BLK_OFF + c) * sizeof(float)), acc);
                    }
                }
                simd<float, VLEN> v;
#pragma unroll
                for (int i = 0; i < NCH; i++) {
                    const int c = (i * HC_TPS + l) * HC_EPT;
                    v.template select<HC_EPT, 1>(i * HC_EPT) = block_load<float, HC_EPT>(res + row + c);
                }
                const float z = inj_prev[(size_t)t * HC_N + s] * (1.0f / (float)HC_N);
                const float w = 2.0f / (1.0f + sycl::exp(-z));
                barrier();
#pragma unroll
                for (int i = 0; i < NCH; i++) {
                    const int c = (i * HC_TPS + l) * HC_EPT;
                    simd<float, HC_EPT> b = slm_block_load<float, HC_EPT>((uint32_t)((BLK_OFF + c) * sizeof(float)));
                    v.template select<HC_EPT, 1>(i * HC_EPT) += b * w;
                }
#pragma unroll
                for (int i = 0; i < NCH; i++) {
                    const int c = (i * HC_TPS + l) * HC_EPT;
                    simd<float, HC_EPT> x = v.template select<HC_EPT, 1>(i * HC_EPT);
                    block_store<float, HC_EPT>(res + row + c, x);
                }
                simd<float, HC_EPT> acc = 0.0f;
#pragma unroll
                for (int i = 0; i < NCH; i++) {
                    simd<float, HC_EPT> x = v.template select<HC_EPT, 1>(i * HC_EPT);
                    acc += x * x;
                }
                simd<float, 1> pv = reduce<float>(acc, std::plus<>());
                slm_block_store<float, 1>((uint32_t)(tid * sizeof(float)), pv);
                barrier();
                simd<float, HC_TPS> parts = slm_block_load<float, HC_TPS>((uint32_t)(s * HC_TPS * sizeof(float)));
                const float total = reduce<float>(parts, std::plus<>());
                const float rms_inv = 1.0f / sycl::sqrt(total / (float)N_EMBD + eps);
                if (rms_out != nullptr && l == 0) rms_out[(size_t)t * HC_N + s] = rms_inv;
#pragma unroll
                for (int i = 0; i < NCH; i++) {
                    const int c = (i * HC_TPS + l) * HC_EPT;
                    simd<float, HC_EPT> g = block_load<float, HC_EPT>(gamma + (size_t)s * N_EMBD + c);
                    simd<float, HC_EPT> x = v.template select<HC_EPT, 1>(i * HC_EPT);
                    x = x * rms_inv * g;
                    v.template select<HC_EPT, 1>(i * HC_EPT) = x;
                    if (xn_bf16) block_store<uint16_t, HC_EPT>(xn_bf16 + row + c, hc_f32_to_bf16(x));
                }
                if (do_inj) {
#pragma unroll
                    for (int k = 0; k < HC_N; k++) {
                        simd<float, HC_EPT> a = 0.0f;
#pragma unroll
                        for (int i = 0; i < NCH; i++) {
                            const int c = (i * HC_TPS + l) * HC_EPT;
                            simd<uint16_t, HC_EPT> wb = block_load<uint16_t, HC_EPT>(
                                w_inject + (size_t)k * HC_DIM + (size_t)s * N_EMBD + c);
                            simd<float, HC_EPT> x = v.template select<HC_EPT, 1>(i * HC_EPT);
                            a += x * hc_bf16_to_f32(wb);
                        }
                        simd<float, 1> p = reduce<float>(a, std::plus<>());
                        slm_block_store<float, 1>((uint32_t)((HC_WG + k * HC_WG + tid) * sizeof(float)), p);
                    }
                    barrier();
                    if (tid < HC_N) {
                        simd<float, HC_WG> parts2 = slm_block_load<float, HC_WG>((uint32_t)((HC_WG + tid * HC_WG) * sizeof(float)));
                        inj_out[(size_t)t * HC_N + tid] = reduce<float>(parts2, std::plus<>());
                    }
                }
            });
    });
    return 0;
}

#ifdef LAIATH_HC_MIX_NEGCTRL
// Negative control (design doc s10 / KH1A s10): NCH = 9 and KS = 3 must each fail a static_assert above.
template int hc_combine_norm_impl<9, 1>(sycl::queue&, int, float*, const float*, const float*,
                                        const float*, const uint16_t*, float*, uint16_t*, float*, float*,
                                        int, float, uint32_t*);
template int hc_combine_norm_impl<5, 3>(sycl::queue&, int, float*, const float*, const float*,
                                        const float*, const uint16_t*, float*, uint16_t*, float*, float*,
                                        int, float, uint32_t*);
#endif

}  // namespace

// ============================================================================
// laiath_esimd_hc_combine_norm
//   mode 0 (norm only): R read, not written            (layer 1 attn mix after PLE)
//   mode 1 (combine):   R[t,s,:] += block_out[t,:] * 2*sigmoid(inj_prev[t,s] / 4)
//   mode 2 (init):      R[t,s,:]  = block_out[t,:]      (block_out = token embedding)
//   gamma != null:      xn = grouped RMSNorm(R) * gamma -> xn_f32 and/or xn_bf16 (either may be null)
//   w_inject != null:   inj_out[t,k] = W_inject[k,:] . xn[t,:]  (raw logit; needs gamma)
// Launch (KH1-A): 4 work-groups per token with w_inject and ntok <= 8, else 1 (see hc_combine_norm_impl).
// Layouts: res / xn [ntok, 4, n_embd]; block_out [ntok, n_embd]; inj_prev / inj_out [ntok, 4];
// gamma [4 * n_embd] f32; w_inject [4, 4 * n_embd] bf16 bits. No pointer may alias another.
// Shapes: hc == 4, n_embd % 512 == 0 and n_embd <= 4096 (qwen4exp: 2560), else -4.
// ============================================================================
static int hc_combine_norm_entry(int mode, float* res, const float* block_out, const float* inj_prev,
                                 const float* gamma, const uint16_t* w_inject, float* xn_f32,
                                 uint16_t* xn_bf16, float* inj_out, float* rms_out, int ntok, int hc,
                                 int n_embd, float eps)
{
    if (hc != HC_N || n_embd <= 0 || n_embd % (HC_TPS * HC_EPT) != 0 ||
        n_embd / (HC_TPS * HC_EPT) > HC_MAX_NCH || ntok < 0 || res == nullptr)
        return -4;
    if (mode != HC_NORM_ONLY && mode != HC_COMBINE && mode != HC_INIT) return -4;
    if (mode != HC_NORM_ONLY && block_out == nullptr) return -4;
    if (mode == HC_COMBINE && inj_prev == nullptr) return -4;
    if (w_inject != nullptr && (gamma == nullptr || inj_out == nullptr)) return -4;
    if (rms_out != nullptr && gamma == nullptr) return -4;
    if (ntok == 0) return 0;
    try {
        auto& q = get_queue();
        // KS = 4 only while 4 WGs per token still leave Xe cores idle (<= 1 WG per Xe core, 16 EUs each: 32 cores
        // give ntok <= 8, an 8-core iGPU ntok <= 2); above that the device is full and the 4x recomputed combine /
        // norm costs more than it saves (measured ~1% at ntok 2048, ~25% at ntok 5 and 8 on an 8-core Arc 140V).
        const int eus = (int)q.get_device().get_info<sycl::info::device::max_compute_units>();
        const int ks4_max = std::min(HC_KS4_MAX_NTOK, std::max(1, eus / (HC_N * 16)));
        const bool ks4 = w_inject != nullptr && ntok <= ks4_max;
        uint32_t* cnt = nullptr;
        if (ks4 && mode == HC_COMBINE && (cnt = hc_cnt(q, ntok)) == nullptr) {
            std::fprintf(stderr, "[LAIATH] esimd_hc_combine_norm: arrival counter allocation failed (ntok %d)\n", ntok);
            return -1;
        }
#define HC_CN(N) return ks4 ? hc_combine_norm_impl<N, HC_N>(q, mode, res, block_out, inj_prev, gamma, w_inject, xn_f32, xn_bf16, inj_out, rms_out, ntok, eps, cnt) \
                            : hc_combine_norm_impl<N, 1>(q, mode, res, block_out, inj_prev, gamma, w_inject, xn_f32, xn_bf16, inj_out, rms_out, ntok, eps, cnt)
        switch (n_embd / (HC_TPS * HC_EPT)) {
            case 1: HC_CN(1);
            case 2: HC_CN(2);
            case 3: HC_CN(3);
            case 4: HC_CN(4);
            case 5: HC_CN(5);
            case 6: HC_CN(6);
            case 7: HC_CN(7);
            case 8: HC_CN(8);
            default: return -4;
        }
#undef HC_CN
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_hc_combine_norm error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_hc_combine_norm error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_hc_combine_norm unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_esimd_hc_combine_norm(int mode, float* res, const float* block_out, const float* inj_prev,
                                 const float* gamma, const uint16_t* w_inject, float* xn_f32,
                                 uint16_t* xn_bf16, float* inj_out, int ntok, int hc, int n_embd,
                                 float eps)
{
    return hc_combine_norm_entry(mode, res, block_out, inj_prev, gamma, w_inject, xn_f32, xn_bf16, inj_out,
                                 nullptr, ntok, hc, n_embd, eps);
}

// laiath_esimd_hc_combine_norm_rms: laiath_esimd_hc_combine_norm plus rms_out [ntok, 4] (nullable, needs
// gamma): rms_out[t,s] = the f32 1/rms the kernel multiplies stream s of token t by, so that
// xn[t,s,j] == (R[t,s,j] * rms_out[t,s]) * gamma[s*n_embd + j] bit for bit (the fused up + collapse
// below recomputes xn from R this way instead of reading an xn f32 copy).
extern "C" LAIATH_API
int laiath_esimd_hc_combine_norm_rms(int mode, float* res, const float* block_out, const float* inj_prev,
                                     const float* gamma, const uint16_t* w_inject, float* xn_f32,
                                     uint16_t* xn_bf16, float* inj_out, float* rms_out, int ntok, int hc,
                                     int n_embd, float eps)
{
    return hc_combine_norm_entry(mode, res, block_out, inj_prev, gamma, w_inject, xn_f32, xn_bf16, inj_out,
                                 rms_out, ntok, hc, n_embd, eps);
}

// q4m-dec-H4 laiath_esimd_hc_combine_norm_rms_moe (LAIATH_H_MOE_DEFER): laiath_esimd_hc_combine_norm_rms in COMBINE mode
// (gamma required, xn f32 not written) whose block_out is built in-kernel as fl(C + s_blk) from the deferred MoE prefill
// combine inputs (down [rows, n_embd] f32, pos / wgt [ntok, 8]; see hc_combine_norm_moe_impl). qwen4moe n_embd 2048 only.
extern "C" LAIATH_API
int laiath_esimd_hc_combine_norm_rms_moe(float* res, const float* s_blk, const float* down, const int* pos,
                                         const float* wgt, const float* inj_prev, const float* gamma,
                                         const uint16_t* w_inject, uint16_t* xn_bf16, float* inj_out, float* rms_out,
                                         int ntok, int hc, int n_embd, float eps)
{
    if (hc != HC_N || n_embd != 4 * HC_TPS * HC_EPT || ntok < 0 || !res || !s_blk || !down || !pos || !wgt ||
        !inj_prev || !gamma || (w_inject && !inj_out))
        return -4;
    if (ntok == 0) return 0;
    try {
        return hc_combine_norm_moe_impl<4>(get_queue(), res, s_blk, down, pos, wgt, inj_prev, gamma, w_inject, xn_bf16,
                                           inj_out, rms_out, ntok, eps);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_hc_combine_norm_rms_moe error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_hc_combine_norm_rms_moe error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_hc_combine_norm_rms_moe unknown foreign exception\n"); return -3;
    }
}

// ============================================================================
// laiath_esimd_hc_lowrank_act: lo[i] = silu(lo[i] / hc) in place over n = ntok * low_rank
// elements; lo_bf16 (nullable) receives the RNE bf16 copy. Existing entry considered:
// laiath_esimd_silu has no pre-scale and no bf16 output; a scale launch + silu launch would be two.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_hc_lowrank_act(float* lo, uint16_t* lo_bf16, int n, int hc)
{
    if (lo == nullptr || n < 0 || hc <= 0) return -4;
    if (n == 0) return 0;
    try {
        auto& q = get_queue();
        const float inv_hc = 1.0f / (float)hc;
        const int nthreads = (n + HC_EPT - 1) / HC_EPT;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nthreads), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                const int base = (int)idx[0] * HC_EPT;
                if (base + HC_EPT <= n) {
                    simd<float, HC_EPT> x = block_load<float, HC_EPT>(lo + base) * inv_hc;
                    simd<float, HC_EPT> y = x / (1.0f + exp(-x));
                    block_store<float, HC_EPT>(lo + base, y);
                    if (lo_bf16) block_store<uint16_t, HC_EPT>(lo_bf16 + base, hc_f32_to_bf16(y));
                } else {
                    for (int i = base; i < n; i++) {
                        const float x = lo[i] * inv_hc;
                        const float y = x / (1.0f + sycl::exp(-x));
                        lo[i] = y;
                        if (lo_bf16) {
                            uint32_t u = sycl::bit_cast<uint32_t>(y);
                            lo_bf16[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                        }
                    }
                }
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_hc_lowrank_act error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_hc_lowrank_act error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_hc_lowrank_act unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// laiath_esimd_hc_pre: mixed[t,j] = (1/hc) * sum_{s<hc} xn[t,s,j] * sigmoid(gate[t,s,j]).
// xn, gate [ntok, hc, n_embd] f32; mixed_f32 / mixed_bf16 [ntok, n_embd] (either may be null, not
// both). n_embd % 64 == 0, hc == 4, else -4.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_hc_pre(const float* xn, const float* gate, float* mixed_f32, uint16_t* mixed_bf16,
                        int ntok, int hc, int n_embd)
{
    if (xn == nullptr || gate == nullptr || (mixed_f32 == nullptr && mixed_bf16 == nullptr) ||
        hc != HC_N || ntok < 0 || n_embd <= 0 || n_embd % HC_EPT != 0)
        return -4;
    if (ntok == 0) return 0;
    try {
        auto& q = get_queue();
        const int cpt = n_embd / HC_EPT;  // chunks per token
        const size_t nthreads = (size_t)ntok * cpt;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nthreads), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                const size_t t = idx[0] / cpt;
                const int c = (int)(idx[0] % cpt) * HC_EPT;
                const size_t base = t * (size_t)(HC_N * n_embd) + c;
                simd<float, HC_EPT> acc = 0.0f;
#pragma unroll
                for (int s = 0; s < HC_N; s++) {
                    simd<float, HC_EPT> x = block_load<float, HC_EPT>(xn + base + (size_t)s * n_embd);
                    simd<float, HC_EPT> g = block_load<float, HC_EPT>(gate + base + (size_t)s * n_embd);
                    acc += x * (1.0f / (1.0f + exp(-g)));
                }
                acc = acc * (1.0f / (float)HC_N);
                const size_t o = t * (size_t)n_embd + c;
                if (mixed_f32) block_store<float, HC_EPT>(mixed_f32 + o, acc);
                if (mixed_bf16) block_store<uint16_t, HC_EPT>(mixed_bf16 + o, hc_f32_to_bf16(acc));
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_hc_pre error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_hc_pre error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_hc_pre unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// laiath_esimd_hc_up_collapse (prefill, n > 1): steps D + E of the mix in one kernel.
//   gate[t, s*n_embd + j] = sum_k lo_bf16[t, k] * W_up[s*n_embd + j, k]      (bf16 x bf16 DPAS, f32 acc)
//   xn[t, s, j]           = (R[t, s, j] * rms_inv[t, s]) * gamma[s*n_embd + j] (f32, the exact op order of
//                           hc_combine_norm_impl: bit-identical to the xn it would have written)
//   mixed[t, j]           = (sum_{s=0..3} xn[t,s,j] * (1 / (1 + exp(-gate))))  * (1/4)   (hc_pre's order)
// Mapping (dpas-operand-patterns "weights as A / Usage 2"): one thread = 8*NJ output columns j x 4 streams x
// 16*NTB tokens. A = the 8*NJ W_up rows s*n_embd + j0 .. (natural row-major 2D load, NJ stacked 8 x 16 bf16
// tiles), B = lo^T (transposed u32 2D load of lo_bf16 [ntok, LR] = VNNI [8 k-pairs x 16 tokens]);
// acc = [8 j x 16 tok] tiles, 8 independent DPAS chains, 64 GRF, no spills in the 128-GRF B70 JIT image.
// The epilogue reads R^T with the same transposed u32 2D load ([8 j x 16 tok], the acc layout, no shuffle)
// and writes mixed with SOA scatters (lane = token, 8 consecutive floats per A tile). NJ = 2 makes every
// thread touch whole 64 B lines of R and mixed (NJ = 1: 32 B halves, measured ~20% slower: the epilogue's
// memory path, not the DPAS, bounds this kernel: DPAS alone 104 us vs epilogue alone 226 us at m = 2548). Tokens >= ntok:
// 2D loads past the surface height return 0, the scatter is masked. Every gate is the same fixed-order
// K reduction of its own (token, row) pair: deterministic and independent of ntok / the tiling.
// Work-group: WT token tiles x WJ column tiles (L1 sharing of lo across WJ, of W_up across WT); the column
// tile is the fastest-varying WG index, so co-resident WGs cover whole token rows of R (full 64 B lines).
// ============================================================================
namespace hc_upc {

namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;
using CH = xesimd::cache_hint;

constexpr int JT = 8;    // rows of one DPAS A tile (output columns per A tile)
constexpr int TB = 16;   // tokens per DPAS B tile
constexpr int KS = 16;   // K per bf16 DPAS (systolic depth 8 x 2)

// NJ: 8-row A tiles per stream per thread (thread columns JC = 8 * NJ); NTB: 16-token B tiles per thread.
// DIAG (timing diagnostics only, wrong results): 1 = no DPAS, 2 = no epilogue, 3 = non-transposed R load.
// ST (q4m-dec-H LAIATH_H_UPC_ST=1, DIAG 0 only): the epilogue stages the work-group's [WT*16*NTB tokens x WJ*JC
// columns] f32 mixed tile in SLM (same SOA scatters, into SLM) and writes every token row of it with ONE 1D block
// store (WJ*JC*4 B = whole 64 B lines) plus one bf16 block store, instead of per-thread 32 B / 64 B half-line
// scatters that reach DRAM as partial lines (unitrace: +21 MB DRAM writes and +22 MB RMW reads per m = 4096 call).
// Values and op order are unchanged (store path only) -> bit-identical mixed / mixed_bf16.
template <int LR, int NJ, int NTB, int WT, int WJ, int DIAG = 0, int ST = 0>
void launch(sycl::queue& q, const float* res, const float* rms, const float* gamma, const uint16_t* lo_b,
            const uint16_t* w_up, float* out, uint16_t* out_b, int ntok, int n_embd) {
    static_assert(LR % KS == 0, "low rank must be a multiple of 16");
    static_assert(NJ == 1 || NJ == 2, "NJ must be 1 or 2");
    constexpr int TT = NTB * TB;
    constexpr int JC = JT * NJ;
    const int njt = n_embd / JC;
    const int ntt = (ntok + TT - 1) / TT;
    const int gt = (ntt + WT - 1) / WT, gj = (njt + WJ - 1) / WJ;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t)gt * WT, (size_t)gj * WJ), sycl::range<2>(WT, WJ)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                constexpr int ST_ROWS = WT * NTB * TB, ST_COLS = WJ * JT * NJ;   // SLM tile (ST only)
                if constexpr (ST != 0) slm_init<ST_ROWS * ST_COLS * 4>();
                const int tt = (int)it.get_global_id(0);
                const int jt = (int)it.get_global_id(1);
                // ST: every thread reaches the barrier; a token tile past ntok only reads zeros (2D loads past the
                // surface height, masked gathers) and its SLM rows are never stored. njt % WJ == 0 is checked by the entry.
                if constexpr (ST == 0) { if (tt >= ntt || jt >= njt) return; }  // no barriers in this kernel
                const int t0 = tt * TT, j0 = jt * JC;
                constexpr uint32_t ROWB = (uint32_t)LR * 2u - 1u;              // lo / W_up row bytes - 1
                const uint32_t tok_h = (uint32_t)ntok - 1u;
                const uint32_t w_h = (uint32_t)(HC_N * n_embd) - 1u;
                const uint32_t r_pitch = (uint32_t)(HC_N * n_embd) * 4u - 1u;

                // acc[(s * NTB + b) * NJ + jj] = gate^T tile [8 j x 16 tok], j = j0 + jj*8 .., tok = t0 + b*16 ..
                simd<float, 128> acc[HC_N * NTB * NJ];
#pragma unroll
                for (int i = 0; i < HC_N * NTB * NJ; i++) acc[i] = 0.0f;
                if constexpr (DIAG != 1) {   // DIAG 1 (diagnostics): no DPAS, acc stays 0
#pragma unroll
                for (int k = 0; k < LR; k += KS) {
                    simd<uint32_t, 128> bt[NTB];
#pragma unroll
                    for (int b = 0; b < NTB; b++)
                        bt[b] = xesimd::lsc_load_2d<uint32_t, 8, TB, 1, true, false, CH::cached, CH::cached>(
                            (const uint32_t*)lo_b, ROWB, tok_h, ROWB, k / 2, t0 + b * TB);
#pragma unroll
                    for (int s = 0; s < HC_N; s++) {
                        // NJ stacked A tiles [8 rows x 16 k] (rows s*n_embd + j0 ..), one 2D load
                        simd<uint16_t, 128 * NJ> a = xesimd::lsc_load_2d<uint16_t, KS, JT * NJ, 1, false, false,
                            CH::cached, CH::cached>(w_up, ROWB, w_h, ROWB, k, s * n_embd + j0);
#pragma unroll
                        for (int jj = 0; jj < NJ; jj++) {
                            simd<uint16_t, 128> aj = a.template select<128, 1>(jj * 128);
                            simd<bf16, 128> av = aj.template bit_cast_view<bf16>();
#pragma unroll
                            for (int b = 0; b < NTB; b++) {
                                simd<bf16, 256> bv = bt[b].template bit_cast_view<bf16>();
                                const int ai = (s * NTB + b) * NJ + jj;
                                acc[ai] = xmx::dpas<8, 8, float, float, bf16, bf16>(acc[ai], bv, av);
                            }
                        }
                    }
                }
                }

                const simd<uint32_t, TB> lane(0u, 1u);
                if constexpr (DIAG == 2) {
#pragma unroll
                    for (int b = 0; b < NTB; b++) {
                        simd<uint32_t, TB> tok = lane + (uint32_t)(t0 + b * TB);
                        simd<float, 128 * NJ> o;
#pragma unroll
                        for (int jj = 0; jj < NJ; jj++)
                            o.template select<128, 1>(jj * 128) = acc[b * NJ + jj] + acc[(NTB + b) * NJ + jj] +
                                acc[(2 * NTB + b) * NJ + jj] + acc[(3 * NTB + b) * NJ + jj];
#pragma unroll
                        for (int jj = 0; jj < NJ; jj++)
                            xesimd::lsc_scatter<float, JT, xesimd::lsc_data_size::u32, CH::none, CH::none, TB, uint32_t>(
                                out, tok * (uint32_t)(n_embd * 4) + (uint32_t)((j0 + jj * JT) * 4),
                                simd<float, 128>(o.template select<128, 1>(jj * 128)), tok < (uint32_t)ntok);
                    }
                    return;
                }
#pragma unroll
                for (int b = 0; b < NTB; b++) {
                    const int tb0 = t0 + b * TB;
                    simd<uint32_t, TB> tok = lane + (uint32_t)tb0;
                    simd_mask<TB> live = tok < (uint32_t)ntok;
                    // o[j * 16 + tok] over the JC columns (per A tile: the SOA layout of an 8-float-per-lane scatter)
                    simd<float, 128 * NJ> o = 0.0f;
#pragma unroll
                    for (int s = 0; s < HC_N; s++) {
                        simd<float, TB> rs = gather<float, TB>(rms, (tok * (uint32_t)HC_N + (uint32_t)s) * 4u, live);
                        simd<float, JC> g = block_load<float, JC>(gamma + (size_t)s * n_embd + j0);
#pragma unroll
                        for (int jj = 0; jj < NJ; jj++) {
                            simd<uint32_t, 128> ru;
                            if constexpr (DIAG == 3)
                                ru = xesimd::lsc_load_2d<uint32_t, JT, TB, 1, false, false, CH::cached, CH::cached>(
                                    (const uint32_t*)res, r_pitch, tok_h, r_pitch, s * n_embd + j0 + jj * JT, tb0);
                            else
                                ru = xesimd::lsc_load_2d<uint32_t, JT, TB, 1, true, false, CH::cached, CH::cached>(
                                    (const uint32_t*)res, r_pitch, tok_h, r_pitch, s * n_embd + j0 + jj * JT, tb0);
                            simd<float, 128> r = ru.template bit_cast_view<float>();
                            simd<float, 128> sg = 1.0f / (1.0f + exp(-acc[(s * NTB + b) * NJ + jj]));
#pragma unroll
                            for (int jr = 0; jr < JT; jr++) {
                                simd<float, TB> x = r.template select<TB, 1>(jr * TB) * rs;
                                const float gj = g[jj * JT + jr];
                                x = x * gj;
                                simd<float, TB> sv = sg.template select<TB, 1>(jr * TB);
                                o.template select<TB, 1>((jj * JT + jr) * TB) += x * sv;
                            }
                        }
                    }
                    o = o * (1.0f / (float)HC_N);
                    if constexpr (ST != 0) {
                        const uint32_t lt = (uint32_t)it.get_local_id(0), lj = (uint32_t)it.get_local_id(1);
                        simd<uint32_t, TB> srow = lane + (lt * (uint32_t)(NTB * TB) + (uint32_t)(b * TB));
#pragma unroll
                        for (int jj = 0; jj < NJ; jj++)
                            xesimd::lsc_slm_scatter<float, JT, xesimd::lsc_data_size::u32, TB>(
                                srow * (uint32_t)(ST_COLS * 4) + (lj * (uint32_t)JC + (uint32_t)(jj * JT)) * 4u,
                                simd<float, 128>(o.template select<128, 1>(jj * 128)));
                        continue;
                    }
                    // one 8-float-per-lane SOA scatter per A tile (a 16-float x 16-lane scatter is not legal);
                    // the NJ halves of each 64 B row segment go out back to back
#pragma unroll
                    for (int jj = 0; jj < NJ; jj++)
                        xesimd::lsc_scatter<float, JT, xesimd::lsc_data_size::u32, CH::none, CH::none, TB, uint32_t>(
                            out, tok * (uint32_t)(n_embd * 4) + (uint32_t)((j0 + jj * JT) * 4),
                            simd<float, 128>(o.template select<128, 1>(jj * 128)), live);
                    if (out_b) {
                        // RNE bf16 copy of the same f32 values (the next block's bf16 GEMM operand): columns
                        // (2c, 2c + 1) of a token packed into one u32 word, SOA [c * 16 + tok], all JC columns of the
                        // token in one scatter message (JC * 2 bytes per lane)
                        simd<uint32_t, 128 * NJ> bits = o.template bit_cast_view<uint32_t>();
                        simd<uint32_t, 128 * NJ> rb = (bits + (((bits >> 16) & uint32_t(1)) + uint32_t(0x7FFFu))) >> 16;
                        simd<uint32_t, 64 * NJ> pk;
#pragma unroll
                        for (int c = 0; c < JC / 2; c++)
                            pk.template select<TB, 1>(c * TB) = rb.template select<TB, 1>(2 * c * TB) |
                                (rb.template select<TB, 1>((2 * c + 1) * TB) << 16);
                        xesimd::lsc_scatter<uint32_t, JC / 2, xesimd::lsc_data_size::u32, CH::none, CH::none, TB,
                            uint32_t>((uint32_t*)out_b, tok * (uint32_t)(n_embd * 2) + (uint32_t)(j0 * 2), pk, live);
                    }
                }
                if constexpr (ST != 0) {
                    barrier();
                    constexpr int NTH = WT * WJ, RPT = ST_ROWS / NTH;    // token rows stored per thread
                    static_assert(ST_ROWS % NTH == 0, "ST tile rows must split evenly");
                    const int lid = (int)it.get_local_id(0) * WJ + (int)it.get_local_id(1);
                    const int wt0 = (int)it.get_group(0) * ST_ROWS, wj0 = (int)it.get_group(1) * ST_COLS;
#pragma unroll
                    for (int i = 0; i < RPT; i++) {
                        const int r = lid * RPT + i, tg = wt0 + r;
                        if (tg >= ntok) break;
                        simd<float, ST_COLS> row = slm_block_load<float, ST_COLS>((uint32_t)(r * ST_COLS * 4));
                        block_store<float, ST_COLS>(out + (size_t)tg * n_embd + wj0, row, properties{alignment<16>});
                        if (out_b) {
                            simd<uint32_t, ST_COLS> bits = row.template bit_cast_view<uint32_t>();
                            simd<uint32_t, ST_COLS> rb = (bits + (((bits >> 16) & uint32_t(1)) + uint32_t(0x7FFFu))) >> 16;
                            simd<uint16_t, ST_COLS> hb = rb;
                            block_store<uint16_t, ST_COLS>(out_b + (size_t)tg * n_embd + wj0, hb, properties{alignment<16>});
                        }
                    }
                }
            });
    });
}

// q4m-dec-H LAIATH_H_UPC_ST (read once, default off): 1 = the SLM-staged full-line store epilogue (see launch ST).
inline bool h_upc_st() {
    static const bool on = [] { const char* e = laiath_diag_getenv("LAIATH_H_UPC_ST"); return e && e[0] == '1'; }();
    return on;
}

// LAIATH_HC_UPC_VARIANT (read once): launch-shape A/B and timing diagnostics; 0 = default.
inline int variant() {
    static const int v = [] {
        const char* e = laiath_diag_getenv("LAIATH_HC_UPC_VARIANT");
        return e ? std::atoi(e) : 0;
    }();
    return v;
}

}  // namespace hc_upc

// ============================================================================
// laiath_esimd_hc_up_collapse: mixed[t, j] = (1/4) sum_s xn[t,s,j] * sigmoid(lo_bf16[t,:] . W_up[s*n_embd+j,:])
// with xn = (res * rms_inv[t,s]) * gamma recomputed in f32 (see the kernel comment above).
// res f32 [ntok, 4, n_embd]; rms_inv f32 [ntok, 4] (laiath_esimd_hc_combine_norm_rms); gamma f32 [4*n_embd];
// lo_bf16 [ntok, low_rank] bf16 bits; w_up [4*n_embd, low_rank] bf16 bits; mixed f32 [ntok, n_embd] (written
// for rows < ntok only); mixed_bf16 [ntok, n_embd] (nullable): the RNE bf16 copy of mixed (bit-equal to an
// f32 -> bf16 staging of mixed). hc == 4, low_rank == 256, n_embd % 8 == 0 (% 16 with mixed_bf16), res / lo_bf16 /
// w_up 64 B aligned (2D surface bases), gamma 32 B aligned; else -4. -1..-3 exceptions.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_hc_up_collapse(const float* res, const float* rms_inv, const float* gamma,
                                const uint16_t* lo_bf16, const uint16_t* w_up, float* mixed, uint16_t* mixed_bf16,
                                int ntok, int hc, int n_embd, int low_rank)
{
    auto al = [](const void* p, uintptr_t a) { return ((uintptr_t)p & (a - 1)) == 0; };
    if (res == nullptr || rms_inv == nullptr || gamma == nullptr || lo_bf16 == nullptr || w_up == nullptr ||
        mixed == nullptr || hc != HC_N || low_rank != 256 || ntok < 0 || n_embd < hc_upc::JT ||
        n_embd % hc_upc::JT != 0 || (long long)HC_N * n_embd * 4 > (1ll << 24) || ntok > (1 << 24) ||
        !al(res, 64) || !al(lo_bf16, 64) || !al(w_up, 64) || !al(gamma, 32) || !al(mixed, 4) ||
        (mixed_bf16 != nullptr && (!al(mixed_bf16, 4) || n_embd % 16 != 0)))
        return -4;
    if (ntok == 0) return 0;
    try {
        auto& q = get_queue();
        // launch<LR, NJ, NTB, WT, WJ, DIAG>. Default: 16 columns x 4 streams x 16 tokens per thread, WG 8 token
        // tiles x 2 column tiles (m = 2548: 241-244 us = 77% of the 587 GB/s roofline; m = 4096: 80%; the
        // NJ = 1 / 32-token tiles of the first version: 205 us at m = 2048 vs 170).
#define HC_UPC(...) hc_upc::launch<__VA_ARGS__>(q, res, rms_inv, gamma, lo_bf16, w_up, mixed, mixed_bf16, ntok, n_embd); break
        // ST path: whole 32-column token rows per work-group (n_embd % 32), 16 B aligned row starts.
        if (hc_upc::h_upc_st() && hc_upc::variant() == 0 && n_embd % 32 == 0 && al(mixed, 16) &&
            (mixed_bf16 == nullptr || al(mixed_bf16, 16))) {
            hc_upc::launch<256, 2, 1, 8, 2, 0, 1>(q, res, rms_inv, gamma, lo_bf16, w_up, mixed, mixed_bf16, ntok, n_embd);
            return 0;
        }
        switch (hc_upc::variant()) {
            case 1: HC_UPC(256, 2, 1, 4, 4);
            case 2: HC_UPC(256, 1, 1, 4, 4);
            case 3: HC_UPC(256, 1, 2, 4, 4);
            case 4: HC_UPC(256, 2, 1, 16, 1);
            case 11: HC_UPC(256, 2, 1, 8, 2, 1);  // diagnostics (wrong results): no DPAS
            case 12: HC_UPC(256, 2, 1, 8, 2, 2);  // DPAS only
            case 13: HC_UPC(256, 2, 1, 8, 2, 3);  // non-transposed R load
            default: HC_UPC(256, 2, 1, 8, 2);
        }
#undef HC_UPC
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_hc_up_collapse error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_hc_up_collapse error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_hc_up_collapse unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// laiath_esimd_hc_bcde_fused (task 12-11-qwen38-flash-iq2-mtp, perf item F4): mix steps B-E in TWO launches
// instead of four, bit-identical per row to the four-launch chain the decode / verify rows ran
// (qwen4exp.rs `hc_bcde`, qwen4exp_rows.rs `hc_bcde_rows`):
//   laiath_bf16w_matvec_f32io_m(w_down, xn, lo, m, 320, 10240)    (bf16w_mv_launch<MT>, G = 16)
//   laiath_esimd_hc_lowrank_act(lo, NULL, m * 320, 4)
//   laiath_bf16w_matvec_f32io_m(w_up, lo, gate, m, 10240, 320)     (bf16w_mv_launch<MT>, G = 1)
//   laiath_esimd_hc_pre(xn, gate, mixed, NULL, m, 4, 2560)
// Structure from esimd_qwen4moe_hc_bcde.cpp (phase0 = down GEMV + act epilogue, phase1 = up GEMV + collapse
// epilogue), retargeted to hidden 2560 / rank 320, with the bf16w accumulation order kept exactly:
//   * bf16w_pick_g(320, 10240) = 16 and bf16w_pick_g(10240, 320) = 1 (esimd_bf16w_matvec.cpp): the down row
//     is split in 16 CONTIGUOUS K slices of 640 (not the interleaved chunks of the qwen4moe kernel), each
//     slice walked in 64-element chunks c = 0..9 with acc16 += ((p0 + p1) + p2) + p3, p = w * rne(x);
//     the slice partial is reduce<float>(acc16, plus) and the 16 partials are summed g = 0..15 in order
//     (SLM, one reducer per row); the up row is one work-item, chunks c = 0..4, the same chunk sum and
//     reduce.  The SYCL TUs build with -fno-associative-math -ffp-contract=off (build.rs
//     `deterministic_fp_args`), so the source order above is the executed order.
//   * act = hc_lowrank_act: x = sum * 0.25f (its runtime inv_hc = 1.0f / 4), y = x / (1.0f + exp(-x));
//     y is stored f32 into lo (as the old lo buffer held it) and rne-rounded when phase1 reads it, as
//     bf16w rounds its activation on load.
//   * collapse = hc_pre: acc = 0; acc += xn[s] * (1.0f / (1.0f + exp(-gate[s]))) for s = 0..3;
//     acc * (1.0f / 4).  esimd::exp is exp2(x * log2e) per lane, so the vector width does not matter.
// Tokens: MT in {1, 2, 4, 8} by the bf16w mapping (m = 1, 2, 3..4, 5..8); rows t >= m are clamped
// reads and never stored.  `gate` never touches memory; `lo` [m, 320] is written (scratch).
// Skills: S-105 intel-esimd-fuse (epilogue fusion), S-103 esimd-lsc-slm (slm_init first, uniform barrier),
// S-302 esimd-kernel-testing (bit-equality vs the old chain, R2R).
// =====================================================================
// ============================================================================
namespace hc_bcde {

constexpr int HIDDEN = 2560;
constexpr int LR = 320;
constexpr int WIDE = HC_N * HIDDEN;      // 10240
constexpr int CH = 64;                   // bf16w BF16W_CHUNK
constexpr int MTMAX = 8;                 // bf16w BF16W_MAX_MT
constexpr int DG = 16;                   // bf16w_pick_g(LR, WIDE): K split of the old hc_down launch
constexpr int DKS = WIDE / DG;           // 640 elements per K slice
constexpr int DNCH = DKS / CH;           // 10 chunks per slice
constexpr int UNCH = LR / CH;            // 5 chunks per hc_up row (bf16w_pick_g(WIDE, LR) == 1)
constexpr int P1_WG = 4;                 // phase1 local size (qwen4moe tuned value)
static_assert(DKS * DG == WIDE && DNCH * CH == DKS && UNCH * CH == LR, "hc_bcde chunking");

// bf16w_round (esimd_bf16w_matvec.cpp), copied: RNE f32 -> bf16 -> f32.
template <int N>
ESIMD_INLINE simd<float, N> rne(simd<float, N> v) {
    simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> lsb = (u >> 16) & 1;
    u = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
    return u.template bit_cast_view<float>();
}

template <int N>
ESIMD_INLINE simd<float, N> bf16_up(simd<uint16_t, N> w) {
    simd<uint32_t, N> wu = esimd::convert<uint32_t>(w) << 16;
    return wu.template bit_cast_view<float>();
}

// phase0: lo[t, row] = act(w_down[row, :] . rne(xn[t, :])). One work-group of DG work-items per RPT rows;
// work-item kg owns K slice [kg * DKS, (kg + 1) * DKS) of each of its RPT rows (the xn chunk is loaded and
// rounded once per token and reused across the RPT rows).
template <int MT, int RPT>
void down_act(sycl::queue& q, const float* xn, const uint16_t* w_down, float* lo, int m) {
    static_assert(MT > 0 && MT <= MTMAX && (MT & (MT - 1)) == 0, "hc_bcde: MT must be a power of two <= 8");
    static_assert(RPT >= 1 && RPT <= DG && LR % RPT == 0, "hc_bcde: RPT must divide 320 and be <= 16");
    constexpr int NGRP = LR / RPT;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)NGRP * DG, DG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            using namespace sycl::ext::intel::esimd;
            slm_init<DG * RPT * MTMAX * sizeof(float)>();
            const int kg = (int)it.get_local_id(0);
            const int row0 = (int)it.get_group(0) * RPT;
            const size_t k0 = (size_t)kg * DKS;

            simd<float, MT * 16> acc[RPT];
#pragma unroll
            for (int r = 0; r < RPT; ++r) acc[r] = 0.0f;
#pragma unroll 1
            for (int c = 0; c < DNCH; ++c) {
                const size_t off = k0 + (size_t)c * CH;
                simd<float, CH> wf[RPT];
#pragma unroll
                for (int r = 0; r < RPT; ++r)
                    wf[r] = bf16_up<CH>(block_load<uint16_t, CH>(w_down + (size_t)(row0 + r) * WIDE + off));
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    const int tt = t < m ? t : m - 1;   // clamp; never stored
                    simd<float, CH> xv = rne<CH>(block_load<float, CH>(xn + (size_t)tt * WIDE + off));
#pragma unroll
                    for (int r = 0; r < RPT; ++r) {
                        simd<float, CH> p = wf[r] * xv;
                        acc[r].template select<16, 1>(t * 16) +=
                            p.template select<16, 1>(0) + p.template select<16, 1>(16) +
                            p.template select<16, 1>(32) + p.template select<16, 1>(48);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < RPT; ++r) {
                simd<float, MTMAX> part = 0.0f;
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    simd<float, 16> a = acc[r].template select<16, 1>(t * 16);
                    part[t] = reduce<float>(a, std::plus<>());
                }
                slm_block_store<float, MTMAX>((uint32_t)((r * DG + kg) * MTMAX * sizeof(float)), part);
            }
            barrier();   // every work-item reaches it (no early return above)
            if (kg < RPT) {
                const int r = kg;
                simd<float, MTMAX> sum = slm_block_load<float, MTMAX>((uint32_t)(r * DG * MTMAX * sizeof(float)));
                for (int g = 1; g < DG; ++g)
                    sum += slm_block_load<float, MTMAX>((uint32_t)((r * DG + g) * MTMAX * sizeof(float)));
                const float inv_hc = 1.0f / (float)HC_N;   // hc_lowrank_act's inv_hc
                simd<float, MTMAX> x = sum * inv_hc;
                simd<float, MTMAX> y = x / (1.0f + exp(-x));
#pragma unroll
                for (int t = 0; t < MT; ++t)
                    if (t < m) lo[(size_t)t * LR + row0 + r] = y[t];
            }
        });
    });
}

// phase1: gate[t, s*HIDDEN + j] = w_up[s*HIDDEN + j, :] . rne(lo[t, :]) for the 4 streams of JPT columns j,
// then mixed[t, j] = hc_pre(xn[t, :, j], gate). One work-item per JPT columns (4 * JPT hc_up rows).
template <int MT, int JPT>
void up_pre(sycl::queue& q, const float* xn, const uint16_t* w_up, const float* lo, float* mixed, int m) {
    static_assert(MT > 0 && MT <= MTMAX && (MT & (MT - 1)) == 0, "hc_bcde: MT must be a power of two <= 8");
    static_assert(JPT >= 1 && JPT <= 4 && HIDDEN % JPT == 0 && (HIDDEN / JPT) % P1_WG == 0,
                  "hc_bcde: JPT must divide 2560 (and 2560 / JPT by the work-group)");
    constexpr int NT = HIDDEN / JPT;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(NT, P1_WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            using namespace sycl::ext::intel::esimd;
            const int j0 = (int)it.get_global_id(0) * JPT;
            simd<float, MT * 16> acc[HC_N][JPT];
#pragma unroll
            for (int s = 0; s < HC_N; ++s)
#pragma unroll
                for (int jj = 0; jj < JPT; ++jj) acc[s][jj] = 0.0f;
#pragma unroll 1
            for (int c = 0; c < UNCH; ++c) {
                const int off = c * CH;
                simd<float, CH> xv[MT];
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    const int tt = t < m ? t : m - 1;   // clamp; never stored
                    xv[t] = rne<CH>(block_load<float, CH>(lo + (size_t)tt * LR + off));
                }
#pragma unroll
                for (int s = 0; s < HC_N; ++s) {
#pragma unroll
                    for (int jj = 0; jj < JPT; ++jj) {
                        simd<float, CH> wf = bf16_up<CH>(
                            block_load<uint16_t, CH>(w_up + (size_t)(s * HIDDEN + j0 + jj) * LR + off));
#pragma unroll
                        for (int t = 0; t < MT; ++t) {
                            simd<float, CH> p = wf * xv[t];
                            acc[s][jj].template select<16, 1>(t * 16) +=
                                p.template select<16, 1>(0) + p.template select<16, 1>(16) +
                                p.template select<16, 1>(32) + p.template select<16, 1>(48);
                        }
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (t < m) {
                    simd<float, JPT> res = 0.0f;
#pragma unroll
                    for (int s = 0; s < HC_N; ++s) {
                        simd<float, JPT> g;
#pragma unroll
                        for (int jj = 0; jj < JPT; ++jj) {
                            simd<float, 16> a = acc[s][jj].template select<16, 1>(t * 16);
                            g[jj] = reduce<float>(a, std::plus<>());
                        }
                        simd<float, JPT> x = block_load<float, JPT>(
                            xn + (size_t)t * WIDE + (size_t)s * HIDDEN + j0, properties{alignment<4 * JPT>});
                        res += x * (1.0f / (1.0f + exp(-g)));
                    }
                    res = res * (1.0f / (float)HC_N);
                    block_store<float, JPT>(mixed + (size_t)t * HIDDEN + j0, res, properties{alignment<4 * JPT>});
                }
            }
        });
    });
}

template <int MT>
void launch(sycl::queue& q, const float* xn, const uint16_t* w_down, const uint16_t* w_up, float* lo,
            float* mixed, int m) {
    down_act<MT, 2>(q, xn, w_down, lo, m);
    // JPT 2 keeps phase1 at 4 * 2 * MT * 16 accumulators (MT 4: 32 GRF); MT 8 takes JPT 1 (also 32 GRF).
    up_pre<MT, (MT <= 4 ? 2 : 1)>(q, xn, w_up, lo, mixed, m);
}

#ifdef LAIATH_HC_MIX_NEGCTRL
// Negative control: every line must fail its static_assert (MT not a power of two; RPT = 3 does not
// divide 320; JPT = 3 does not divide 2560).
template void down_act<3, 2>(sycl::queue&, const float*, const uint16_t*, float*, int);
template void down_act<4, 3>(sycl::queue&, const float*, const uint16_t*, float*, int);
template void up_pre<4, 3>(sycl::queue&, const float*, const uint16_t*, const float*, float*, int);
#endif

}  // namespace hc_bcde

// xn [ntok, 4, 2560] f32, w_down bf16 [320, 10240], w_up bf16 [10240, 320], lo [ntok, 320] f32 scratch (written),
// mixed [ntok, 2560] f32. Only hc 4, n_embd 2560, low_rank 320, 1 <= ntok <= 8; xn / lo / w_down / w_up 16 B
// aligned, mixed 8 B aligned; anything else returns -4 without launching (the caller keeps the 4-launch chain).
extern "C" LAIATH_API
int laiath_esimd_hc_bcde_fused(const float* xn, const uint16_t* w_down, const uint16_t* w_up, float* lo,
                               float* mixed, int ntok, int hc, int n_embd, int low_rank)
{
    if (!xn || !w_down || !w_up || !lo || !mixed) return -4;
    if (hc != HC_N || n_embd != hc_bcde::HIDDEN || low_rank != hc_bcde::LR) return -4;
    if (ntok < 1 || ntok > hc_bcde::MTMAX) return -4;
    if (((uintptr_t)xn & 15) || ((uintptr_t)lo & 15) || ((uintptr_t)w_down & 15) || ((uintptr_t)w_up & 15) ||
        ((uintptr_t)mixed & 7))
        return -4;
    try {
        auto& q = get_queue();
        if (ntok == 1)      hc_bcde::launch<1>(q, xn, w_down, w_up, lo, mixed, ntok);
        else if (ntok == 2) hc_bcde::launch<2>(q, xn, w_down, w_up, lo, mixed, ntok);
        else if (ntok <= 4) hc_bcde::launch<4>(q, xn, w_down, w_up, lo, mixed, ntok);
        else                hc_bcde::launch<8>(q, xn, w_down, w_up, lo, mixed, ntok);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_hc_bcde_fused error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_hc_bcde_fused error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_hc_bcde_fused unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Frozen bit oracle (task 12-11-qwen38-flash-iq2-mtp WP-S1q27d, plan.md 34.15.6 (a)): a verbatim copy of the
// 8501c8f34 hc_combine_norm body (one work-group per token), names suffixed _ref8501. TEST-ONLY: its two
// extern "C" entries are declared only in tests/hc_mix_kernel_test.rs; no laiath-kernels/src FFI line, no
// engine caller, no selector reaches it. U0 (kd/kh1a-u0-ref8501-verbatim.sh) cmp-checks the two regions below
// against `git show 8501c8f34:<this file>` :84-204 and :226-287.
// ============================================================================
namespace {
// BEGIN REF8501-A
template <int NCH>
int hc_combine_norm_impl_ref8501(sycl::queue& q, int mode, float* res, const float* block_out,
                         const float* inj_prev, const float* gamma, const uint16_t* w_inject,
                         float* xn_f32, uint16_t* xn_bf16, float* inj_out, float* rms_out, int ntok,
                         float eps) {
    static_assert(NCH >= 1 && NCH <= HC_MAX_NCH, "NCH must be in 1..8 (n_embd = NCH * 512)");
    constexpr int N_EMBD = NCH * HC_TPS * HC_EPT;
    constexpr int HC_DIM = HC_N * N_EMBD;
    constexpr int VLEN = NCH * HC_EPT;
    const bool do_norm = gamma != nullptr;
    const bool do_inj = w_inject != nullptr;

    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)ntok * HC_WG), sycl::range<1>(HC_WG)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                slm_init(HC_SLM_FLOATS * (int)sizeof(float));

                const int t = (int)it.get_group(0);
                const int tid = (int)it.get_local_id(0);
                const int s = tid / HC_TPS;
                const int l = tid % HC_TPS;
                const size_t row = (size_t)t * HC_DIM + (size_t)s * N_EMBD;  // stream row offset
                const size_t brow = (size_t)t * N_EMBD;                     // block_out row

                simd<float, VLEN> v;
                if (mode == HC_INIT) {
#pragma unroll
                    for (int i = 0; i < NCH; i++) {
                        const int c = (i * HC_TPS + l) * HC_EPT;
                        v.template select<HC_EPT, 1>(i * HC_EPT) =
                            block_load<float, HC_EPT>(block_out + brow + c);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < NCH; i++) {
                        const int c = (i * HC_TPS + l) * HC_EPT;
                        v.template select<HC_EPT, 1>(i * HC_EPT) =
                            block_load<float, HC_EPT>(res + row + c);
                    }
                    if (mode == HC_COMBINE) {
                        // scatter weight 2*sigmoid(inj / hc); inj_prev is the previous mix's raw logit
                        const float z = inj_prev[(size_t)t * HC_N + s] * (1.0f / (float)HC_N);
                        const float w = 2.0f / (1.0f + sycl::exp(-z));
#pragma unroll
                        for (int i = 0; i < NCH; i++) {
                            const int c = (i * HC_TPS + l) * HC_EPT;
                            simd<float, HC_EPT> b = block_load<float, HC_EPT>(block_out + brow + c);
                            v.template select<HC_EPT, 1>(i * HC_EPT) += b * w;
                        }
                    }
                }
                if (mode != HC_NORM_ONLY) {
#pragma unroll
                    for (int i = 0; i < NCH; i++) {
                        const int c = (i * HC_TPS + l) * HC_EPT;
                        simd<float, HC_EPT> x = v.template select<HC_EPT, 1>(i * HC_EPT);
                        block_store<float, HC_EPT>(res + row + c, x);
                    }
                }

                // do_norm / do_inj are kernel arguments: uniform over the work-group, so the
                // barriers below are never divergent.
                if (do_norm) {
                    simd<float, HC_EPT> acc = 0.0f;
#pragma unroll
                    for (int i = 0; i < NCH; i++) {
                        simd<float, HC_EPT> x = v.template select<HC_EPT, 1>(i * HC_EPT);
                        acc += x * x;
                    }
                    simd<float, 1> pv = reduce<float>(acc, std::plus<>());
                    slm_block_store<float, 1>((uint32_t)(tid * sizeof(float)), pv);
                    barrier();
                    // every thread of the stream reduces the same 8 partials in the same order
                    simd<float, HC_TPS> parts =
                        slm_block_load<float, HC_TPS>((uint32_t)(s * HC_TPS * sizeof(float)));
                    const float total = reduce<float>(parts, std::plus<>());
                    const float rms_inv = 1.0f / sycl::sqrt(total / (float)N_EMBD + eps);
                    // per-(token, stream) 1/rms for the fused up + collapse (which recomputes xn from R)
                    if (rms_out != nullptr && l == 0) rms_out[(size_t)t * HC_N + s] = rms_inv;

#pragma unroll
                    for (int i = 0; i < NCH; i++) {
                        const int c = (i * HC_TPS + l) * HC_EPT;
                        simd<float, HC_EPT> g = block_load<float, HC_EPT>(gamma + (size_t)s * N_EMBD + c);
                        simd<float, HC_EPT> x = v.template select<HC_EPT, 1>(i * HC_EPT);
                        x = x * rms_inv * g;
                        v.template select<HC_EPT, 1>(i * HC_EPT) = x;
                        if (xn_f32) block_store<float, HC_EPT>(xn_f32 + row + c, x);
                        if (xn_bf16) block_store<uint16_t, HC_EPT>(xn_bf16 + row + c, hc_f32_to_bf16(x));
                    }

                    if (do_inj) {
#pragma unroll
                        for (int k = 0; k < HC_N; k++) {
                            simd<float, HC_EPT> a = 0.0f;
#pragma unroll
                            for (int i = 0; i < NCH; i++) {
                                const int c = (i * HC_TPS + l) * HC_EPT;
                                simd<uint16_t, HC_EPT> wb = block_load<uint16_t, HC_EPT>(
                                    w_inject + (size_t)k * HC_DIM + (size_t)s * N_EMBD + c);
                                simd<float, HC_EPT> x = v.template select<HC_EPT, 1>(i * HC_EPT);
                                a += x * hc_bf16_to_f32(wb);
                            }
                            simd<float, 1> p = reduce<float>(a, std::plus<>());
                            slm_block_store<float, 1>(
                                (uint32_t)((HC_WG + k * HC_WG + tid) * sizeof(float)), p);
                        }
                        barrier();
                        if (tid < HC_N) {
                            simd<float, HC_WG> parts2 = slm_block_load<float, HC_WG>(
                                (uint32_t)((HC_WG + tid * HC_WG) * sizeof(float)));
                            inj_out[(size_t)t * HC_N + tid] = reduce<float>(parts2, std::plus<>());
                        }
                    }
                }
            });
    });
    return 0;
}
// END REF8501-A
}  // namespace

// BEGIN REF8501-B
static int hc_combine_norm_entry_ref8501(int mode, float* res, const float* block_out, const float* inj_prev,
                                 const float* gamma, const uint16_t* w_inject, float* xn_f32,
                                 uint16_t* xn_bf16, float* inj_out, float* rms_out, int ntok, int hc,
                                 int n_embd, float eps)
{
    if (hc != HC_N || n_embd <= 0 || n_embd % (HC_TPS * HC_EPT) != 0 ||
        n_embd / (HC_TPS * HC_EPT) > HC_MAX_NCH || ntok < 0 || res == nullptr)
        return -4;
    if (mode != HC_NORM_ONLY && mode != HC_COMBINE && mode != HC_INIT) return -4;
    if (mode != HC_NORM_ONLY && block_out == nullptr) return -4;
    if (mode == HC_COMBINE && inj_prev == nullptr) return -4;
    if (w_inject != nullptr && (gamma == nullptr || inj_out == nullptr)) return -4;
    if (rms_out != nullptr && gamma == nullptr) return -4;
    if (ntok == 0) return 0;
    try {
        auto& q = get_queue();
        switch (n_embd / (HC_TPS * HC_EPT)) {
            case 1: return hc_combine_norm_impl_ref8501<1>(q, mode, res, block_out, inj_prev, gamma, w_inject, xn_f32, xn_bf16, inj_out, rms_out, ntok, eps);
            case 2: return hc_combine_norm_impl_ref8501<2>(q, mode, res, block_out, inj_prev, gamma, w_inject, xn_f32, xn_bf16, inj_out, rms_out, ntok, eps);
            case 3: return hc_combine_norm_impl_ref8501<3>(q, mode, res, block_out, inj_prev, gamma, w_inject, xn_f32, xn_bf16, inj_out, rms_out, ntok, eps);
            case 4: return hc_combine_norm_impl_ref8501<4>(q, mode, res, block_out, inj_prev, gamma, w_inject, xn_f32, xn_bf16, inj_out, rms_out, ntok, eps);
            case 5: return hc_combine_norm_impl_ref8501<5>(q, mode, res, block_out, inj_prev, gamma, w_inject, xn_f32, xn_bf16, inj_out, rms_out, ntok, eps);
            case 6: return hc_combine_norm_impl_ref8501<6>(q, mode, res, block_out, inj_prev, gamma, w_inject, xn_f32, xn_bf16, inj_out, rms_out, ntok, eps);
            case 7: return hc_combine_norm_impl_ref8501<7>(q, mode, res, block_out, inj_prev, gamma, w_inject, xn_f32, xn_bf16, inj_out, rms_out, ntok, eps);
            case 8: return hc_combine_norm_impl_ref8501<8>(q, mode, res, block_out, inj_prev, gamma, w_inject, xn_f32, xn_bf16, inj_out, rms_out, ntok, eps);
            default: return -4;
        }
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_hc_combine_norm error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_hc_combine_norm error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_hc_combine_norm unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_esimd_hc_combine_norm_ref8501(int mode, float* res, const float* block_out, const float* inj_prev,
                                 const float* gamma, const uint16_t* w_inject, float* xn_f32,
                                 uint16_t* xn_bf16, float* inj_out, int ntok, int hc, int n_embd,
                                 float eps)
{
    return hc_combine_norm_entry_ref8501(mode, res, block_out, inj_prev, gamma, w_inject, xn_f32, xn_bf16, inj_out,
                                 nullptr, ntok, hc, n_embd, eps);
}

// laiath_esimd_hc_combine_norm_rms: laiath_esimd_hc_combine_norm plus rms_out [ntok, 4] (nullable, needs
// gamma): rms_out[t,s] = the f32 1/rms the kernel multiplies stream s of token t by, so that
// xn[t,s,j] == (R[t,s,j] * rms_out[t,s]) * gamma[s*n_embd + j] bit for bit (the fused up + collapse
// below recomputes xn from R this way instead of reading an xn f32 copy).
extern "C" LAIATH_API
int laiath_esimd_hc_combine_norm_rms_ref8501(int mode, float* res, const float* block_out, const float* inj_prev,
                                     const float* gamma, const uint16_t* w_inject, float* xn_f32,
                                     uint16_t* xn_bf16, float* inj_out, float* rms_out, int ntok, int hc,
                                     int n_embd, float eps)
{
    return hc_combine_norm_entry_ref8501(mode, res, block_out, inj_prev, gamma, w_inject, xn_f32, xn_bf16, inj_out,
                                 rms_out, ntok, hc, n_embd, eps);
}
// END REF8501-B
// q4m-dec-H4 LAIATH_H_MOE_DEFER hand-off between the routed MoE prefill TUs and the next hc combine (engine thread
// only, one prefill at a time per process): laiath_h_moe_defer_arm(1) before a routed prefill call asks it to skip the
// combine; the routed TU (v1 kernels, no LAIATH_MOE_DN_V2) calls laiath_h_moe_defer_record with its down / pos / wgt
// scratch and passes out = null to the LGRF entry (no combine launched). laiath_h_moe_defer_pending hands the record
// to the caller once (and disarms). laiath_h_moe_defer_flush runs the skipped combine into out (the LGRF
// launch_combine_v1, same kernel as the normal path) for callers that cannot take the fused form.
// ============================================================================
namespace {
struct HMoeDefer { int armed = 0; int have = 0; const float* down = nullptr; const int* pos = nullptr; const float* wgt = nullptr; int m = 0; };
HMoeDefer g_h_moe_defer;
}
extern "C" LAIATH_API void laiath_h_moe_defer_arm(int on) { g_h_moe_defer.armed = on ? 1 : 0; g_h_moe_defer.have = 0; }
extern "C" LAIATH_API int laiath_h_moe_defer_record(const float* down, const int* pos, const float* wgt, int m) {
    if (!g_h_moe_defer.armed) return 0;
    const char* e = std::getenv("LAIATH_MOE_DN_V2");
    if (e && std::atoi(e) != 0) return 0;   // the fused down v2 writes out itself
    g_h_moe_defer.armed = 0; g_h_moe_defer.have = 1;
    g_h_moe_defer.down = down; g_h_moe_defer.pos = pos; g_h_moe_defer.wgt = wgt; g_h_moe_defer.m = m;
    return 1;
}
extern "C" LAIATH_API int laiath_h_moe_defer_pending(const float** down, const int** pos, const float** wgt, int* m) {
    const int h = g_h_moe_defer.have;
    if (h) { *down = g_h_moe_defer.down; *pos = g_h_moe_defer.pos; *wgt = g_h_moe_defer.wgt; *m = g_h_moe_defer.m; }
    g_h_moe_defer = HMoeDefer{};
    return h;
}
typedef int (*HCombineFn)(const float*, const int*, const float*, float*, int);
extern "C" LAIATH_API int laiath_h_moe_defer_flush(const float* down, const int* pos, const float* wgt, float* out, int m) {
#if defined(_WIN32)
    return -4;
#else
    static HCombineFn f = (HCombineFn)dlsym(RTLD_DEFAULT, "laiath_qwen4moe_moe_pf_v1_combine_lgrf");
    return f ? f(down, pos, wgt, out, m) : -4;
#endif
}
