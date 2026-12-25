// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Multi-card (2xB70 TP+EP) fork of the qwen4moe fused MoE decode kernels, EP (expert range) + TP2 shared expert
// (KDLL-2c; plan.md 18.3 K2 / K3, 18.4 "Forked kernels", 18.11, OS-R2 A; DA-31, DA-33, DA-34, DA-35, DA-40).
//
// Fork-by-copy sources (single-card laiath-kernels TUs, copied at c909df022; base sha 1f5946a53, KD3 sha af90a5799
// KD3a for all three; esimd_qwen4moe_moe_kq_decode.cpp also carries the KD2b hunk 9f4231088 at that sha):
//   laiath/crates/laiath-kernels/sycl/esimd_qwen4moe_moe_decode.cpp      -> laiath_mc_qwen4moe_moe_iq4xs_decode_ep
//   laiath/crates/laiath-kernels/sycl/esimd_qwen4moe_moe_kq_decode.cpp   -> laiath_mc_qwen4moe_moe_q4k_decode_ep
//   laiath/crates/laiath-kernels/sycl/esimd_qwen4moe_moe_q5k_decode.cpp  -> laiath_mc_qwen4moe_moe_q5k_decode_ep
// Copied unchanged: every kernel body of the namespaces q4m_moe_dec / q4m_moe_kq / q4m_moe_q5k (each kept as its own
// inner namespace), every tuning macro and default (the three TUs' macro names are disjoint and no TU uses another's
// macro name as an identifier, checked at the fork), the file-scope `#pragma clang fp contract(off) reassociate(off)`
// (identical in the three sources, stated once here before any code) and the `_ep` argument / alignment checks (the
// full EP range and shared_ffn 512 | 256: the fork at (expert_base 0, n_local 256, shared_ffn 512) is the single-card
// instance and equals the single-card base entry bit for bit). Changed, and only this: (1) everything sits in
// namespace laiath_mc so the copied lambda / functor kernel names (L2Kernel included) differ from the single-card
// image's (DA-34); (2) the queue is laiath_get_active_queue_ptr() (the card's bound execution context, else the
// single-card global queue) instead of the single-card TU-internal queue getter; (3) the entries are renamed
// laiath_mc_*_ep and exported with LAIATH_MC_API; the pre-KD3 forwarding symbols are not forked; (4) q4k: the
// bound-context ticket counter comes from the exec-ctx C API laiath_exec_ctx_bound() / laiath_exec_ctx_scratch()
// under the key "mc.qwen4moe.moe_kq_decode.ctr" (DA-40; distinct from the single-card key), the unbound branch keeps
// the source's function-local static counter (distinct statics: a different function); (5) the host fprintf error
// texts name the fork ("[LAIATH] mc qwen4moe ... tp2" / "_ep" in place of the single-card text); message text only,
// return codes unchanged. iq4xs and q5k take no named
// scratch (q5k's ctr is a caller pointer).
//
// The three source headers follow verbatim (their single-card notes describe the base entries; the kernels compiled
// here are the same).
//
// ===================== source header: esimd_qwen4moe_moe_decode.cpp (c909df022) =====================
// qwen4moe decode MoE block of an IQ4_XS layer (layers 0-7) in THREE launches (kernel_optimizer run
// q4m_s1p_moe_decode_r1, node 1; std GRF). Qwen4Moe only; new symbol only. Replaces, at m = 1, the
// 12-launch chain of forward/qwen4moe_moe.rs moe_iq4xs_rows (router matvec_f32_batched ->
// top_k_softmax_batched -> laiath_moe_iq4xs_gate_up_swiglu_rows_f32 -> q5_k SOA batched_perbatch down
// -> moe_weighted_sum_f32_m -> Q8_0 SOA shexp gate / up -> swiglu -> shexp down -> shexp gate_inp
// matvec -> sigmoid -> scaled_add). m > 1 and prefill keep that chain.
//   L1 (ESIMD, 769 threads): router logits (256 rows f32) | shexp gate+up Q8_0 + swiglu -> sha[512]
//                            | shexp gate_inp dot + sigmoid -> ssc
//   L2 (SIMT sg16, 512 WGs): per-WG top-8 + softmax (SG0, SLM broadcast; WG0 publishes idx/wgt),
//                            routed IQ4_XS gate/up swiglu for 8 x 512 rows (moe_iq4xs_rows.cpp math)
//   L3 (ESIMD, 2048 threads): per output row i: Q5_K down for the 8 experts (SOA planes), fixed
//                            j order weighted combine, + sigmoid(gsh.x) * Q8_0 shexp down. One writer per i.
// Top-8 = 8 argmax rounds over the logits, ties -> lowest index; softmax over the 8 selected logits.
// A round with no logit > -inf (NaN / -inf input) selects expert 0, never an out-of-range id.
// Q5_K down reads the legacy (verbatim) qh layout only: the caller refuses LAIATH_Q5K_SHUFFLE.
// Fixed-order reductions, no atomics: deterministic run to run. Weights are read in place:
// IQ4_XS raw GGUF rows (expert stride 512 * 8 * 136 B), Q5_K SOA planes (weights.rs
// convert_moe_q5k_to_soa, legacy qh), Q8_0 SOA (scales fp16 [rows * cols/32], values int8 [rows * cols]).
//
// Layouts: x f32 [2048]; router_w f32 [256, 2048]; shexp_gate_inp f32 [2048]; out f32 [2048].
// Scratch (caller-owned, device): logits f32 [256], idx i32 [8], wgt f32 [8], act f32 [8 * 512],
// sha f32 [512], ssc f32 [1]; no zeroing needed.
// Only hidden 2048, ffn 512, n_experts (router width) 256, k 8; the _ep entry also takes the EP expert range
// [expert_base, expert_base + n_local) and shared_ffn 512 or 256 (KD3, multi-card); any other shape, a null pointer or a misaligned
// pointer returns -4 without launching. -1/-2/-3 SYCL / std / foreign exception.
//
// ===================== source header: esimd_qwen4moe_moe_kq_decode.cpp (c909df022) =====================
// qwen4moe decode MoE block of a Q4_K gate/up, Q5_K down, Q8_0 shared-expert layer (layers 8-31) in THREE
// launches (kernel_optimizer run q4m_s1perf_moe_r1, node 2, tuned on the PTL 12XE iGPU; std GRF; previous
// body: run q4m_s1p_moe_kq_decode_r1 node 1). Qwen4Moe only.
// Replaces, at m = 1, the K-quant chain of forward/qwen4moe_moe.rs moe_kquant (f32 -> bf16 copy ->
// laiath_esimd_matvec_bf16 router -> laiath_top_k_softmax -> laiath_moe_fused_int4 -> bf16 -> f32 copy).
// m > 1, prefill and the Q5_K gate/up layers keep that chain.
//   L1 (ESIMD, K-split WGs, fixed-order SLM reduce): group 0: shexp gate_inp dot + sigmoid -> ssc, and
//                            publishes xr = bf16(x) as f32 | router WGs: bf16 router logits (256 rows, f32 accum)
//                            | shexp gate+up Q8_0 + swiglu -> sha[512]. The last router WG to arrive (integer
//                            arrival ticket) runs the exact top-8 + softmax and publishes idx/wgt.
//   L2 (ESIMD, K-split over the 8 Q4_K blocks, all loads up front, fixed-order SLM reduce): routed Q4_K
//                            gate/up swiglu for 8 x 512 rows -> act.
//   L3 (ESIMD, 2048 threads): per output row: Q5_K down for the 8 experts, fixed j-order combine,
//                            + sigmoid(gsh.x) * Q8_0 shexp down. One writer per element.
// Top-8 = 8 argmax rounds over the logits, ties -> lowest index (the chain's heap keeps the earlier index);
// softmax over the 8 selected logits. A round with no logit > -inf (NaN / -inf router input) selects
// expert 0, never an out-of-range id. Every operand is bf16(x) (RNE), as the chain's x_bf16. f32
// intermediates: the chain's bf16 rounding of the routed sum is not reproduced (contract allows it).
// Q5_K down reads the legacy (verbatim) qh layout only: the caller refuses LAIATH_Q5K_SHUFFLE.
// Fixed-order reductions; the only atomic is an integer ticket counter (no float atomics): deterministic
// run to run. The ticket counter is a 64 B device allocation per (context, device), reset by launch 2.
// Weights are read in place:
// router gate_inp_bf16 (u16 [256 * 2048]), Q4_K SOA planes (weights.rs convert_moe_q4k_to_soa; block
// (e * 512 + r) * 8 + b: d fp16, dmin fp16, scales 12 B, qs 128 B), Q5_K SOA planes (block (e * 2048 + r) * 2
// + b: d, dmin, scales 12 B, qh 32 B legacy, qs 128 B), Q8_0 SOA (scales fp16 [rows * cols/32], values int8
// [rows * cols]).
//
// Layouts: x f32 [2048]; shexp_gate_inp f32 [2048]; out f32 [2048].
// Scratch (caller-owned, device): logits f32 [256], idx i32 [8], wgt f32 [8], act f32 [8 * 512],
// sha f32 [512], ssc f32 [1], xr f32 [2048]; no zeroing needed (every element is written before it is read).
// Only hidden 2048, ffn 512, n_experts 256, k 8; any other shape, a null pointer or a misaligned
// pointer returns -4 without launching. -1/-2/-3 SYCL / std / foreign exception.
//
// ===================== source header: esimd_qwen4moe_moe_q5k_decode.cpp (c909df022) =====================
// qwen4moe decode MoE block of a Q5_K gate/up, Q6_K down, Q8_0 shared-expert layer (layers 32-39) in THREE
// launches (kernel_optimizer run q4m_s1p_moe_q5k_decode_r1, node 8, config L1_W_HINT 2 / L2_W_HINT 2 /
// L3_W_HINT 0 / DOWN_PF_EARLY 0; std GRF). Qwen4Moe only; new symbol only.
// Replaces, at m = 1, the K-quant chain of forward/qwen4moe_moe.rs moe_kquant (f32 -> bf16 copy ->
// laiath_esimd_matvec_bf16 router -> laiath_top_k_softmax -> laiath_moe_fused_int4 -> bf16 -> f32 copy).
// m > 1, prefill and the Q4_K gate/up layers keep their own paths.
//   L1 (ESIMD, 769 threads): bf16(x) -> router logits (256 rows bf16 weights, f32 accum); the last of the 256
//                            router items (integer arrival ticket) runs top-8 + softmax and publishes idx/wgt
//                            | shexp gate+up Q8_0 + swiglu -> sha[512] (+ L2 prefetch of the shexp down rows)
//                            | shexp gate_inp dot + sigmoid -> ssc, publishes xr = bf16(x) as f32 and the
//                              32-element sub-block sums xs of xr
//   L2 (ESIMD, 4096 threads, thread per row): routed Q5_K gate/up swiglu for 8 x 512 rows (+ L2 prefetch of
//                            the row's Q6_K down slice for L3)
//   L3 (ESIMD, 2048 threads): per output row: Q6_K down for the 8 experts, fixed j-order combine,
//                            + sigmoid(gsh.x) * Q8_0 shexp down. One writer per element.
// Top-8 = 8 argmax rounds over the logits, ties -> lowest index; softmax over the 8 selected logits. A round
// with no logit > -inf (NaN / -inf router input) selects expert 0, never an out-of-range id. Every operand is
// bf16(x) (RNE), as the chain's x_bf16. f32 intermediates: the chain's bf16 rounding of the routed sum is not
// reproduced (contract allows it). Q5_K gate/up read the legacy (verbatim) qh layout only: the caller refuses
// LAIATH_Q5K_SHUFFLE. Fixed-order reductions; the only atomic is the integer ticket counter (no float
// atomics): deterministic run to run. Weights are read in place: router gate_inp_bf16 (u16 [256 * 2048]),
// Q5_K SOA planes (block (e * 512 + r) * 8 + b: d fp16, dmin fp16, scales 12 B, qh 32 B legacy, qs 128 B),
// Q6_K SOA planes (block (e * 2048 + r) * 2 + b: ql 128 B, qh 64 B, scales 16 int8, d fp16), Q8_0 SOA
// (scales fp16 [rows * cols/32], values int8 [rows * cols]).
//
// Layouts: x f32 [2048]; shexp_gate_inp f32 [2048]; out f32 [2048].
// Scratch (caller-owned, device): logits f32 [256], idx i32 [8], wgt f32 [8], act f32 [8 * 512], sha f32 [512],
// ssc f32 [1], xr f32 [2048], xs f32 [64]: no zeroing needed; ctr u32 [1]: zero once at allocation (the
// kernel resets it to 0 at the end of every call). One call at a time per scratch set (in-order queue).
// Only hidden 2048, ffn 512, n_experts (router width) 256, k 8; the _ep entry also takes the EP expert range
// [expert_base, expert_base + n_local) and shared_ffn 512 or 256 (KD3, multi-card); any other shape, a null pointer or a misaligned pointer
// returns -4 without launching. -1/-2/-3 SYCL / std / foreign exception.
#pragma clang fp contract(off) reassociate(off)
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <mutex>
#include <type_traits>
#include "mc_api.h"

// laiath_kernels (gpu_runtime_int4.cpp): the queue of the bound execution context of the calling thread, else the
// single-card global queue. laiath_kernels (gpu_runtime.cpp, laiath_exec_ctx C API): the calling thread's bound
// execution context (null when unbound) and that context's named device scratch. Resolved through laiath_kernels'
// import library / .so.
extern "C" void* laiath_get_active_queue_ptr(void);
extern "C" void* laiath_exec_ctx_bound(void);
extern "C" void* laiath_exec_ctx_scratch(const char* key, size_t bytes, int* fresh);

namespace laiath_mc {
static inline sycl::queue& mc_queue() { return *static_cast<sycl::queue*>(laiath_get_active_queue_ptr()); }
}  // namespace laiath_mc

// ============================== fork of esimd_qwen4moe_moe_decode.cpp ==============================
// esimd_qwen4moe_moe_decode.cpp:36-402 at c909df022, verbatim inside namespace laiath_mc.
namespace laiath_mc {

#ifndef Q4M_L3_RPT
#define Q4M_L3_RPT 1
#endif

namespace q4m_moe_dec {

using namespace sycl::ext::intel::esimd;

constexpr int HIDDEN = 2048, FFN = 512, NEXP = 256, TOPK = 8;
constexpr int BLK_PER_ROW_Q5 = FFN / 256;  // 2

ESIMD_INLINE float esimd_exp1(float v) {
    simd<float, 8> t(v);
    simd<float, 8> r = exp(t);
    return r[0];
}

// dot of f32[2048] weight row with x (x in global/L1)
ESIMD_INLINE float dot_f32_2048(const float* w, const float* x) {
    constexpr int CH = 64, UNR = 8;
    simd<float, CH> acc = 0.0f;
#pragma unroll 1
    for (int o = 0; o < HIDDEN; o += CH * UNR) {
        simd<float, CH> wv[UNR], xv[UNR];
#pragma unroll
        for (int u = 0; u < UNR; ++u) {
            wv[u] = block_load<float, CH>(w + o + u * CH);
            xv[u] = block_load<float, CH>(x + o + u * CH);
        }
#pragma unroll
        for (int u = 0; u < UNR; ++u) acc += wv[u] * xv[u];
    }
    return detail::sum<float, float, CH>(acc);
}

// ============================ launch 1 ============================
sycl::event launch1(sycl::queue& q, const float* x, const float* router_w,
                    const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                    const float* gate_inp, float* logits, float* sha, float* ssc, int sffn) {
    // sffn = shared-expert intermediate rows (512 single card; 256 on a TP2 rank, KD3).
    const int n_task = NEXP + sffn + 1;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(n_task), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int t = (int)id[0];
            if (t < NEXP) {
                logits[t] = dot_f32_2048(router_w + (size_t)t * HIDDEN, x);
            } else if (t < NEXP + sffn) {
                const int i = t - NEXP;
                const int8_t* gv = (const int8_t*)sg_v + (size_t)i * HIDDEN;
                const int8_t* uv = (const int8_t*)su_v + (size_t)i * HIDDEN;
                simd<float, 64> gsc = convert<float>(block_load<sycl::half, 64>((const sycl::half*)sg_s + (size_t)i * 64));
                simd<float, 64> usc = convert<float>(block_load<sycl::half, 64>((const sycl::half*)su_s + (size_t)i * 64));
                simd<float, 32> ga = 0.0f, ua = 0.0f;
#pragma unroll 1
                for (int o = 0; o < HIDDEN; o += 256) {
                    simd<int8_t, 256> gq = block_load<int8_t, 256>(gv + o, properties{alignment<16>});
                    simd<int8_t, 256> uq = block_load<int8_t, 256>(uv + o, properties{alignment<16>});
                    simd<float, 256> xv;
#pragma unroll
                    for (int u = 0; u < 4; ++u) xv.template select<64, 1>(u * 64) = block_load<float, 64>(x + o + u * 64);
#pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        simd<float, 32> xb = xv.template select<32, 1>(b * 32);
                        simd<float, 32> gf = simd<float, 32>(gq.template select<32, 1>(b * 32));
                        simd<float, 32> uf = simd<float, 32>(uq.template select<32, 1>(b * 32));
                        ga += (gf * xb) * (float)gsc[o / 32 + b];
                        ua += (uf * xb) * (float)usc[o / 32 + b];
                    }
                }
                const float g = detail::sum<float, float, 32>(ga);
                const float u = detail::sum<float, float, 32>(ua);
                sha[i] = (g / (1.0f + esimd_exp1(-g))) * u;
            } else {
                const float v = dot_f32_2048(gate_inp, x);
                ssc[0] = 1.0f / (1.0f + esimd_exp1(-v));
            }
        });
    });
}

// ============================ launch 2 ============================
constexpr int Q4Q_SG = 16;
constexpr int Q4Q_SGS = 8;
constexpr int Q4Q_STEP = 256;
constexpr int Q4Q_BB = 136;
constexpr int8_t Q4Q_KVALUES[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
constexpr long long IQ4_STRIDE = (long long)FFN * (HIDDEN / 256) * 136;  // 557056 B

struct L2Kernel {
    const uint8_t* gate;
    const uint8_t* up;
    const float* x;
    const float* logits;
    float* act;
    int* idx_out;
    float* wgt_out;
    int ebase, nlocal;   // EP (KD3): this card holds experts [ebase, ebase + nlocal); 0 / 256 single card
    sycl::local_accessor<float, 1> kv_slm;
    sycl::local_accessor<int, 1> idx_slm;

    [[sycl::reqd_sub_group_size(Q4Q_SG)]] void operator()(sycl::nd_item<1> it) const {
        const int lid = (int)it.get_local_id(0);
        float* kv = kv_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        int* sidx = idx_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        const int sgid = (int)sg.get_group_linear_id();
        if (lid < 16) kv[lid] = (float)Q4Q_KVALUES[lid];
        if (sgid == 0) {
            // top-8 over 256 logits: 8 argmax rounds, ties -> lowest index
            float v[16];
#pragma unroll
            for (int k = 0; k < 16; ++k) v[k] = logits[k * 16 + lane];
            float sv[8];
            int si[8];
#pragma unroll
            for (int r = 0; r < TOPK; ++r) {
                float bv = -std::numeric_limits<float>::infinity();
                int bi = 0x7fffffff;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    if (v[k] > bv) { bv = v[k]; bi = k * 16 + lane; }
                }
                const float m = sycl::reduce_over_group(sg, bv, sycl::maximum<float>());
                const int cand = (bv == m) ? bi : 0x7fffffff;
                const int mi_raw = sycl::reduce_over_group(sg, cand, sycl::minimum<int>());
                // Fewer than 8 logits > -inf (NaN / -inf router input): no candidate this round. Take
                // expert 0 like laiath_top_k_softmax_batched's unfilled slot (t_i = 0) instead of
                // indexing expert 0x7fffffff (out-of-bounds weight reads in L2 and L3).
                const int mi = (mi_raw < NEXP) ? mi_raw : 0;
                sv[r] = m; si[r] = mi;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    if (k * 16 + lane == mi) v[k] = -std::numeric_limits<float>::infinity();
                }
            }
            if (lane == 0) {
#pragma unroll
                for (int j = 0; j < TOPK; ++j) sidx[j] = si[j];
                if (it.get_group(0) == 0) {
                    const float max_v = sv[0];
                    float sum = 0.0f;
                    float ex[TOPK];
#pragma unroll
                    for (int j = 0; j < TOPK; ++j) { ex[j] = sycl::exp(sv[j] - max_v); sum += ex[j]; }
                    const float inv_sum = 1.0f / sum;
#pragma unroll
                    for (int j = 0; j < TOPK; ++j) { idx_out[j] = si[j]; wgt_out[j] = ex[j] * inv_sum; }
                }
            }
        }
        sycl::group_barrier(it.get_group());

        const size_t g = (size_t)it.get_group(0) * Q4Q_SGS + (size_t)sgid;
        const size_t r_ = g / (size_t)FFN;
        const int i = (int)(g % (size_t)FFN);
        const int r = (int)r_;
        const int e = sidx[r] - ebase;   // local expert index (global id - ebase; single card: unchanged)
        if (e < 0 || e >= nlocal) {      // another card's expert (sub-group uniform; no barrier follows)
            if (lane == 0) act[(size_t)r * FFN + i] = 0.0f;
            return;
        }
        const int ib = lane >> 1;
        const int j0 = (lane & 1) * 8;
        const size_t rb = (size_t)(HIDDEN / Q4Q_STEP) * Q4Q_BB;
        constexpr int nsteps = HIDDEN / Q4Q_STEP;
        const size_t wofs = (size_t)e * (size_t)IQ4_STRIDE + (size_t)i * rb;
        const uint8_t* gw = gate + wofs;
        const uint8_t* uw = up + wofs;
        float acc_gate = 0.0f, acc_up = 0.0f;
#pragma unroll
        for (int s = 0; s < nsteps; ++s) {
            const int c0 = s * Q4Q_STEP + ib * 32 + j0;
            float xa[8], xb[8];
            const sycl::vec<float, 4>* xp0 = reinterpret_cast<const sycl::vec<float, 4>*>(x + c0);
            const sycl::vec<float, 4>* xp1 = reinterpret_cast<const sycl::vec<float, 4>*>(x + c0 + 16);
            const sycl::vec<float, 4> x00 = xp0[0], x01 = xp0[1], x10 = xp1[0], x11 = xp1[1];
            xa[0] = x00[0]; xa[1] = x00[1]; xa[2] = x00[2]; xa[3] = x00[3];
            xa[4] = x01[0]; xa[5] = x01[1]; xa[6] = x01[2]; xa[7] = x01[3];
            xb[0] = x10[0]; xb[1] = x10[1]; xb[2] = x10[2]; xb[3] = x10[3];
            xb[4] = x11[0]; xb[5] = x11[1]; xb[6] = x11[2]; xb[7] = x11[3];
            float wv[16];
#pragma unroll
            for (int wsel = 0; wsel < 2; ++wsel) {
                const uint8_t* blk = (wsel == 0 ? gw : uw) + (size_t)s * Q4Q_BB;
                const sycl::vec<uint32_t, 2> hd = *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(blk);
                const sycl::vec<uint32_t, 2> qq = *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(blk + 8 + ib * 16 + j0);
                const uint32_t h0 = hd[0], h1 = hd[1];
                const float d = (float)sycl::bit_cast<sycl::half>((uint16_t)(h0 & 0xffffu));
                const uint32_t sh = h0 >> 16;
                const uint32_t sl = (h1 >> (8 * (ib >> 1))) & 0xffu;
                const int ls = (int)(((sl >> (4 * (ib & 1))) & 0xfu) | (((sh >> (2 * ib)) & 3u) << 4));
                const float dl = d * (float)(ls - 32);
#pragma unroll
                for (int ii = 0; ii < 8; ++ii) {
                    const uint32_t qv = ((ii < 4 ? qq[0] : qq[1]) >> (8 * (ii & 3))) & 0xffu;
                    wv[ii]     = dl * kv[qv & 0xfu];
                    wv[8 + ii] = dl * kv[qv >> 4];
                }
                float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                for (int ii = 0; ii < 8; ++ii) {
                    a0 = sycl::fma(wv[ii], xa[ii], a0);
                    a1 = sycl::fma(wv[8 + ii], xb[ii], a1);
                }
                if (wsel == 0) acc_gate += a0 + a1; else acc_up += a0 + a1;
            }
        }
        const float gsum = sycl::reduce_over_group(sg, acc_gate, sycl::plus<float>());
        const float usum = sycl::reduce_over_group(sg, acc_up, sycl::plus<float>());
        if (lane == 0) {
            act[(size_t)r * FFN + i] = (gsum / (1.0f + sycl::exp(-gsum))) * usum;
        }
    }
};

sycl::event launch2(sycl::queue& q, const void* gate, const void* up, const float* x, const float* logits,
                    float* act, int* idx_out, float* wgt_out, int ebase, int nlocal) {
    constexpr size_t n_wg = (size_t)TOPK * FFN / Q4Q_SGS;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> kv_slm(sycl::range<1>(16), h);
        sycl::local_accessor<int, 1> idx_slm(sycl::range<1>(8), h);
        L2Kernel kern{static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up), x, logits, act,
                      idx_out, wgt_out, ebase, nlocal, kv_slm, idx_slm};
        h.parallel_for(sycl::nd_range<1>(n_wg * (size_t)(Q4Q_SGS * Q4Q_SG), (size_t)(Q4Q_SGS * Q4Q_SG)), kern);
    });
}

// ============================ launch 3 ============================
ESIMD_INLINE void q5k_scales(const uint8_t* scales /*24 B for 2 blocks*/, simd<float, 8>* sc, simd<float, 8>* mn) {
    simd<uint8_t, 16> s0 = block_load<uint8_t, 16>(scales, properties{alignment<8>});
    simd<uint8_t, 8> s1 = block_load<uint8_t, 8>(scales + 16, properties{alignment<8>});
    // block 0: bytes 0..11 ; block 1: bytes 12..23
    simd<int32_t, 24> s;
    s.template select<16, 1>(0) = s0;
    s.template select<8, 1>(16) = s1;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        simd<int32_t, 4> a = s.template select<4, 1>(b * 12);       // scales[0..3]
        simd<int32_t, 4> c = s.template select<4, 1>(b * 12 + 4);   // scales[4..7]
        simd<int32_t, 4> d = s.template select<4, 1>(b * 12 + 8);   // scales[8..11]
        simd<int32_t, 4> sc_lo = a & 63;
        simd<int32_t, 4> mn_lo = c & 63;
        simd<int32_t, 4> sc_hi = (d & 0x0F) | ((a >> 6) << 4);
        simd<int32_t, 4> mn_hi = (d >> 4) | ((c >> 6) << 4);
        sc[b].template select<4, 1>(0) = convert<float>(sc_lo);
        sc[b].template select<4, 1>(4) = convert<float>(sc_hi);
        mn[b].template select<4, 1>(0) = convert<float>(mn_lo);
        mn[b].template select<4, 1>(4) = convert<float>(mn_hi);
    }
}

// SF = shared-expert intermediate (Q8_0 down columns): 512 single card (the SF == 512 branch is the pre-KD3 code),
// 256 on a TP2 rank. ebase / nlocal: EP expert range of this card (0 / 256 single card).
template <int RPT, int SF>
sycl::event launch3(sycl::queue& q, const sycl::half* d_g, const sycl::half* dmin_g, const uint8_t* scales_g,
                    const uint8_t* qh_g, const uint8_t* qs_g, const void* shd_s, const void* shd_v,
                    const int* idx, const float* wgt, const float* act, const float* sha, const float* ssc,
                    float* out, int ebase, int nlocal) {
    static_assert(SF == 512 || SF == 256, "shared ffn 512 or 256");
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(HIDDEN / RPT), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int i0 = (int)id[0] * RPT;
            simd<int32_t, 8> eidx = block_load<int32_t, 8>(idx);
            simd<float, 8> wj = block_load<float, 8>(wgt);
            float comb[RPT];
#pragma unroll
            for (int r = 0; r < RPT; ++r) comb[r] = 0.0f;

#pragma unroll 1
            for (int j = 0; j < TOPK; ++j) {
                const int e = eidx[j] - ebase;
                if (e < 0 || e >= nlocal) continue;   // another card's expert: its term is added there
                const float w = wj[j];
                const float* actj = act + j * FFN;
                simd<float, 32> acc[RPT];
                simd<float, 8> sc[RPT][2], mn[RPT][2], dsc[RPT][2], dmn[RPT][2];
                simd<uint8_t, 64> qh[RPT];
#pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    acc[r] = 0.0f;
                    const size_t blk0 = ((size_t)e * HIDDEN + (size_t)(i0 + r)) * BLK_PER_ROW_Q5;
                    simd<float, 2> dd = convert<float>(block_load<sycl::half, 2>(d_g + blk0, properties{alignment<4>}));
                    simd<float, 2> dm = convert<float>(block_load<sycl::half, 2>(dmin_g + blk0, properties{alignment<4>}));
                    q5k_scales(scales_g + blk0 * 12, sc[r], mn[r]);
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        dsc[r][b] = sc[r][b] * (float)dd[b];
                        dmn[r][b] = mn[r][b] * (float)dm[b];
                    }
                    qh[r] = block_load<uint8_t, 64>(qh_g + blk0 * 32, properties{alignment<16>});
                }
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    simd<float, 256> inb;
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        inb.template select<64, 1>(u * 64) = block_load<float, 64>(actj + b * 256 + u * 64);
#pragma unroll
                    for (int r = 0; r < RPT; ++r) {
                        const size_t blk = ((size_t)e * HIDDEN + (size_t)(i0 + r)) * BLK_PER_ROW_Q5 + b;
                        simd<uint8_t, 128> qs = block_load<uint8_t, 128>(qs_g + blk * 128, properties{alignment<16>});
                        simd<int32_t, 32> qhb = qh[r].template select<32, 1>(b * 32);
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            simd<int32_t, 32> packed = qs.template select<32, 1>(c * 32);
                            simd<int32_t, 32> lo_q = (packed & 0x0F) | (((qhb >> (c * 2)) & 1) << 4);
                            simd<int32_t, 32> hi_q = ((packed >> 4) & 0x0F) | (((qhb >> (c * 2 + 1)) & 1) << 4);
                            simd<float, 32> lo = convert<float>(lo_q) * (float)dsc[r][b][2 * c] - (float)dmn[r][b][2 * c];
                            simd<float, 32> hi = convert<float>(hi_q) * (float)dsc[r][b][2 * c + 1] - (float)dmn[r][b][2 * c + 1];
                            acc[r] += lo * inb.template select<32, 1>(c * 64);
                            acc[r] += hi * inb.template select<32, 1>(c * 64 + 32);
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < RPT; ++r) comb[r] += w * detail::sum<float, float, 32>(acc[r]);
            }

            // shared expert down (Q8_0 SOA, SF cols = SF / 32 blocks)
            simd<float, 32> sacc[RPT];
            if constexpr (SF == 512) {
                simd<float, 512> sx;
#pragma unroll
                for (int u = 0; u < 8; ++u) sx.template select<64, 1>(u * 64) = block_load<float, 64>(sha + u * 64);
#pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    const int i = i0 + r;
                    simd<float, 16> dsc = convert<float>(block_load<sycl::half, 16>((const sycl::half*)shd_s + (size_t)i * 16, properties{alignment<32>}));
                    const int8_t* vp = (const int8_t*)shd_v + (size_t)i * FFN;
                    simd<int8_t, 256> q0 = block_load<int8_t, 256>(vp, properties{alignment<16>});
                    simd<int8_t, 256> q1 = block_load<int8_t, 256>(vp + 256, properties{alignment<16>});
                    sacc[r] = 0.0f;
#pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        sacc[r] += (simd<float, 32>(q0.template select<32, 1>(b * 32)) * sx.template select<32, 1>(b * 32)) * (float)dsc[b];
                        sacc[r] += (simd<float, 32>(q1.template select<32, 1>(b * 32)) * sx.template select<32, 1>(256 + b * 32)) * (float)dsc[8 + b];
                    }
                }
            } else {
                simd<float, 256> sx;
#pragma unroll
                for (int u = 0; u < 4; ++u) sx.template select<64, 1>(u * 64) = block_load<float, 64>(sha + u * 64);
#pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    const int i = i0 + r;
                    simd<float, 8> dsc = convert<float>(block_load<sycl::half, 8>((const sycl::half*)shd_s + (size_t)i * 8, properties{alignment<16>}));
                    const int8_t* vp = (const int8_t*)shd_v + (size_t)i * SF;
                    simd<int8_t, 256> q0 = block_load<int8_t, 256>(vp, properties{alignment<16>});
                    sacc[r] = 0.0f;
#pragma unroll
                    for (int b = 0; b < 8; ++b)
                        sacc[r] += (simd<float, 32>(q0.template select<32, 1>(b * 32)) * sx.template select<32, 1>(b * 32)) * (float)dsc[b];
                }
            }
            const float s = ssc[0];
#pragma unroll
            for (int r = 0; r < RPT; ++r) {
                const float shd = detail::sum<float, float, 32>(sacc[r]);
                out[i0 + r] = comb[r] + s * shd;
            }
        });
    });
}

} // namespace q4m_moe_dec
}  // namespace laiath_mc

// Reuse rejected (DA-35): the single-card entry laiath_qwen4moe_moe_iq4xs_decode_ep was considered; it cannot carry
// the EP / TP2 instance because the decoupling requirement (plan 18.3 K2) forbids EP / TP2 arms in single-card TUs.
// Copied from esimd_qwen4moe_moe_decode.cpp:412-456 at c909df022; same contract as that entry.
// n_experts = router width (256 on every card; top-8 + softmax over all of it, global weights); the routed weights
// hold n_local experts (card expert e = global id expert_base + e); a selected id outside [expert_base, expert_base
// + n_local) adds nothing here (its act rows are written 0); idx / wgt hold the global top-8 ids and weights after
// the call; the shared expert has shared_ffn rows (Q8_0 down: shared_ffn columns).
extern "C" LAIATH_MC_API
int laiath_mc_qwen4moe_moe_iq4xs_decode_ep(
    const float* x, const float* router_w, const uint8_t* gate_exps, const uint8_t* up_exps,
    const uint16_t* down_d, const uint16_t* down_dmin, const uint8_t* down_scales,
    const uint8_t* down_qh, const uint8_t* down_qs,
    const uint16_t* sh_gate_sc, const int8_t* sh_gate_va, const uint16_t* sh_up_sc, const int8_t* sh_up_va,
    const uint16_t* sh_down_sc, const int8_t* sh_down_va, const float* shexp_gate_inp,
    float* out, float* logits, int32_t* idx, float* wgt, float* act, float* sha, float* ssc,
    int hidden, int ffn, int n_experts, int k, int expert_base, int n_local, int shared_ffn)
{
    using namespace laiath_mc::q4m_moe_dec;
    if (!x || !router_w || !gate_exps || !up_exps || !down_d || !down_dmin || !down_scales || !down_qh
        || !down_qs || !sh_gate_sc || !sh_gate_va || !sh_up_sc || !sh_up_va || !sh_down_sc || !sh_down_va
        || !shexp_gate_inp || !out || !logits || !idx || !wgt || !act || !sha || !ssc) return -4;
    if (hidden != HIDDEN || ffn != FFN || n_experts != NEXP || k != TOPK) return -4;
    if (expert_base < 0 || n_local < 1 || expert_base > NEXP - n_local) return -4;
    if (shared_ffn != 512 && shared_ffn != 256) return -4;
    const uintptr_t a16 = (uintptr_t)x | (uintptr_t)router_w | (uintptr_t)shexp_gate_inp | (uintptr_t)down_qh
        | (uintptr_t)down_qs | (uintptr_t)sh_gate_va | (uintptr_t)sh_up_va | (uintptr_t)sh_down_va
        | (uintptr_t)idx | (uintptr_t)wgt | (uintptr_t)act | (uintptr_t)sha;
    const uintptr_t a8 = (uintptr_t)gate_exps | (uintptr_t)up_exps | (uintptr_t)down_scales;
    const uintptr_t a4 = (uintptr_t)down_d | (uintptr_t)down_dmin | (uintptr_t)out | (uintptr_t)logits | (uintptr_t)ssc;
    // Q8_0 scale planes: 32 B aligned at shared_ffn 512 (16-half down rows), 16 B at 256 (8-half rows).
    const uintptr_t a_sc = (uintptr_t)sh_gate_sc | (uintptr_t)sh_up_sc | (uintptr_t)sh_down_sc;
    if ((a16 & 15) || (a8 & 7) || (a4 & 3) || (a_sc & (shared_ffn == 512 ? 31 : 15))) return -4;
    try {
        sycl::queue& q = laiath_mc::mc_queue();
        launch1(q, x, router_w, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, shexp_gate_inp, logits, sha, ssc,
                shared_ffn);
        launch2(q, gate_exps, up_exps, x, logits, act, idx, wgt, expert_base, n_local);
        auto L3 = [&](auto sf) {
            launch3<Q4M_L3_RPT, decltype(sf)::value>(q, reinterpret_cast<const sycl::half*>(down_d),
                reinterpret_cast<const sycl::half*>(down_dmin), down_scales, down_qh, down_qs, sh_down_sc, sh_down_va,
                idx, wgt, act, sha, ssc, out, expert_base, n_local);
        };
        if (shared_ffn == 512) L3(std::integral_constant<int, 512>{}); else L3(std::integral_constant<int, 256>{});
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] mc qwen4moe moe iq4xs decode_ep error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] mc qwen4moe moe iq4xs decode_ep error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] mc qwen4moe moe iq4xs decode_ep unknown foreign exception\n"); return -3;
    }
}

// ============================== fork of esimd_qwen4moe_moe_kq_decode.cpp ==============================
// esimd_qwen4moe_moe_kq_decode.cpp:45-517 at c909df022, verbatim inside namespace laiath_mc.
namespace laiath_mc {

namespace q4m_moe_kq {

using namespace sycl::ext::intel::esimd;

constexpr int HIDDEN = 2048, FFN = 512, NEXP = 256, TOPK = 8;

ESIMD_INLINE float esimd_exp1(float v) {
    simd<float, 8> t(v);
    simd<float, 8> r = exp(t);
    return r[0];
}

// RNE round of f32 to bf16 precision (result kept as f32); NaN stays NaN.
template <int N>
ESIMD_INLINE simd<float, N> bf16r(simd<float, N> v) {
    simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> r = (u + (((u >> 16) & 1u) + 0x7fffu)) & 0xffff0000u;
    simd_mask<N> isnan = (u & 0x7fffffffu) > 0x7f800000u;
    r.merge(u, isnan);
    simd<float, N> o = r.template bit_cast_view<float>();
    return o;
}

// ============================ launch 1 (K-split, fixed-order SLM reduce) ============================
// Tunables (compile-time macros, defaults below):
//   KSPLIT_ROUTER    threads per bf16 router row (2048 cols split into contiguous K slices)
//   KSPLIT_SHEXP     threads per Q8_0 shared-expert gate/up row pair (slices aligned to the 32-col block grid)
//   ROWS_PER_WG      router rows per work-group; WG size = ROWS_PER_WG * KSPLIT_ROUTER threads
//   GATE_INP_THREADS threads of the single gate_inp WG that take part in the 2048-wide dot (<= WG size)
// Work-group roles (uniform inside a WG, so the one barrier is reached by every thread):
//   group 0: gate_inp dot + xr = bf16(x); groups 1..G_R: router rows; then shexp gate/up rows.
// Each thread issues every weight block_load of its slice before any math, writes its partial(s) to SLM,
// barrier, then the row leader (slice 0) sums the partials in slice order 0..K-1 (fixed order, no atomics).
#ifndef KSPLIT_ROUTER
#define KSPLIT_ROUTER 4
#endif
#ifndef KSPLIT_SHEXP
#define KSPLIT_SHEXP 4
#endif
#ifndef ROWS_PER_WG
#define ROWS_PER_WG 4
#endif
#ifndef GATE_INP_THREADS
#define GATE_INP_THREADS 8
#endif

// SF = shared-expert intermediate rows: 512 single card (pre-KD3 grid), 256 on a TP2 rank (KD3).
template <int KR, int KS, int RPW, int GI, int SF>
sycl::event launch1_t(sycl::queue& q, const float* x, const uint16_t* router_w,
                      const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                      const float* gate_inp, float* logits, float* sha, float* ssc, float* xr,
                      uint32_t* ctr, int* idx_out, float* wgt_out) {
    constexpr int WG_T = RPW * KR;
    constexpr int RPW_S = WG_T / KS;
    constexpr int SLR = HIDDEN / KR;   // router slice cols
    constexpr int SLS = HIDDEN / KS;   // shexp slice cols
    constexpr int GSL = HIDDEN / GI;   // gate_inp slice cols
    static_assert(WG_T % KS == 0 && NEXP % RPW == 0 && SF % RPW_S == 0, "bad row grouping");
    static_assert(HIDDEN % KR == 0 && SLR % 64 == 0, "router slice must be a multiple of 64 columns");
    static_assert(HIDDEN % KS == 0 && SLS % 256 == 0, "shexp slice must be a multiple of 256 columns (32-col block grid)");
    static_assert(GI <= WG_T && HIDDEN % GI == 0 && GSL % 64 == 0, "bad gate_inp split");
    constexpr int G_R = NEXP / RPW;
    static_assert((G_R & (G_R - 1)) == 0, "router WG count must be a power of two (free-running ticket counter, wraps at 2^32)");
    constexpr int G_S = SF / RPW_S;
    constexpr int NG = 1 + G_R + G_S;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)NG * WG_T, (size_t)WG_T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<WG_T * 32>();
            const int grp = (int)it.get_group(0);
            const int lid = (int)it.get_local_id(0);
            simd<float, 8> part = 0.0f;
            if (grp == 0) {
                if (lid < GI) {
                    const int c0 = lid * GSL;
                    simd<float, 64> wv[GSL / 64], xv[GSL / 64];
#pragma unroll
                    for (int u = 0; u < GSL / 64; ++u) wv[u] = block_load<float, 64>(gate_inp + c0 + u * 64);
#pragma unroll
                    for (int u = 0; u < GSL / 64; ++u) {
                        xv[u] = bf16r<64>(block_load<float, 64>(x + c0 + u * 64));
                        block_store<float, 64>(xr + c0 + u * 64, xv[u]);
                    }
                    simd<float, 64> acc = 0.0f;
#pragma unroll
                    for (int u = 0; u < GSL / 64; ++u) acc += wv[u] * xv[u];
                    part[0] = detail::sum<float, float, 64>(acc);
                }
            } else if (grp <= G_R) {
                const int row = (grp - 1) * RPW + lid / KR;
                const int c0 = (lid % KR) * SLR;
                const uint16_t* w = router_w + (size_t)row * HIDDEN + c0;
                simd<uint16_t, 64> wu[SLR / 64];
#pragma unroll
                for (int u = 0; u < SLR / 64; ++u) wu[u] = block_load<uint16_t, 64>(w + u * 64, properties{alignment<16>});
                simd<float, 64> acc = 0.0f;
#pragma unroll
                for (int u = 0; u < SLR / 64; ++u) {
                    simd<float, 64> xv = block_load<float, 64>(x + c0 + u * 64);
                    simd<uint32_t, 64> wi = wu[u];
                    wi <<= 16;
                    simd<float, 64> wf = wi.template bit_cast_view<float>();
                    acc += wf * bf16r<64>(xv);
                }
                part[0] = detail::sum<float, float, 64>(acc);
            } else {
                const int i = (grp - 1 - G_R) * RPW_S + lid / KS;
                const int sl = lid % KS;
                const int c0 = sl * SLS;
                const int8_t* gv = (const int8_t*)sg_v + (size_t)i * HIDDEN + c0;
                const int8_t* uv = (const int8_t*)su_v + (size_t)i * HIDDEN + c0;
                simd<int8_t, 256> gq[SLS / 256], uq[SLS / 256];
#pragma unroll
                for (int c = 0; c < SLS / 256; ++c) {
                    gq[c] = block_load<int8_t, 256>(gv + c * 256, properties{alignment<16>});
                    uq[c] = block_load<int8_t, 256>(uv + c * 256, properties{alignment<16>});
                }
                simd<float, SLS / 32> gsc = convert<float>(block_load<sycl::half, SLS / 32>((const sycl::half*)sg_s + (size_t)i * 64 + sl * (SLS / 32)));
                simd<float, SLS / 32> usc = convert<float>(block_load<sycl::half, SLS / 32>((const sycl::half*)su_s + (size_t)i * 64 + sl * (SLS / 32)));
                simd<float, 32> ga = 0.0f, ua = 0.0f;
#pragma unroll
                for (int c = 0; c < SLS / 256; ++c) {
                    simd<float, 256> xv;
#pragma unroll
                    for (int u = 0; u < 4; ++u) xv.template select<64, 1>(u * 64) = block_load<float, 64>(x + c0 + c * 256 + u * 64);
                    xv = bf16r<256>(xv);
#pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        simd<float, 32> xb = xv.template select<32, 1>(b * 32);
                        simd<float, 32> gf = simd<float, 32>(gq[c].template select<32, 1>(b * 32));
                        simd<float, 32> uf = simd<float, 32>(uq[c].template select<32, 1>(b * 32));
                        ga += (gf * xb) * (float)gsc[c * 8 + b];
                        ua += (uf * xb) * (float)usc[c * 8 + b];
                    }
                }
                part[0] = detail::sum<float, float, 32>(ga);
                part[1] = detail::sum<float, float, 32>(ua);
            }
            slm_block_store<float, 8>((uint32_t)lid * 32u, part);
            barrier();
            if (grp == 0) {
                if (lid == 0) {
                    float v = 0.0f;
#pragma unroll 1
                    for (int k = 0; k < GI; ++k) v += slm_block_load<float, 8>((uint32_t)k * 32u)[0];
                    ssc[0] = 1.0f / (1.0f + esimd_exp1(-v));
                }
            } else if (grp <= G_R) {
                if (lid % KR == 0) {
                    float s = 0.0f;
#pragma unroll
                    for (int k = 0; k < KR; ++k) s += slm_block_load<float, 8>((uint32_t)(lid + k) * 32u)[0];
                    logits[(grp - 1) * RPW + lid / KR] = s;
                    // publish this thread's logit to device scope before the WG's arrival ticket
                    fence<memory_kind::global, fence_flush_op::evict, fence_scope::gpu>();
                }
            } else {
                if (lid % KS == 0) {
                    float g = 0.0f, u = 0.0f;
#pragma unroll
                    for (int k = 0; k < KS; ++k) {
                        simd<float, 8> p = slm_block_load<float, 8>((uint32_t)(lid + k) * 32u);
                        g += p[0];
                        u += p[1];
                    }
                    sha[(grp - 1 - G_R) * RPW_S + lid / KS] = (g / (1.0f + esimd_exp1(-g))) * u;
                }
            }
            // ---- router WGs: integer arrival ticket; the last router WG runs the exact top-8 + softmax ----
            barrier();   // uniform: every thread of every WG (all logits stores + fences of the WG are done)
            if (grp >= 1 && grp <= G_R && lid == 0) {
                simd<uint32_t, 1> tk = atomic_update<atomic_op::inc, uint32_t, 1>(ctr, simd<uint32_t, 1>(0), simd_mask<1>(1));
                if ((tk[0] & (uint32_t)(G_R - 1)) == (uint32_t)(G_R - 1)) {
                    fence<memory_kind::global, fence_flush_op::invalidate, fence_scope::gpu>();
                    simd<float, 256> v;
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        v.template select<64, 1>(u * 64) = block_load<float, 64>(
                            logits + u * 64, properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
                    const float ninf = -std::numeric_limits<float>::infinity();
                    v.merge(simd<float, 256>(ninf), !(v > ninf));   // NaN never wins (baseline: v > best, best = -inf)
                    simd<uint32_t, 256> iota;
#pragma unroll
                    for (int u = 0; u < 256; u += 16) iota.template select<16, 1>(u) = simd<uint32_t, 16>(0, 1) + (uint32_t)u;
                    simd<float, 8> sv;
                    simd<int32_t, 8> si;
#pragma unroll
                    for (int r = 0; r < TOPK; ++r) {
                        const float m = hmax<float>(v);
                        simd<uint32_t, 256> cand = 0x7fffffffu;
                        cand.merge(iota, v == m);
                        const uint32_t mi_raw = hmin<uint32_t>(cand);
                        const uint32_t mi = (m > ninf && mi_raw < (uint32_t)NEXP) ? mi_raw : 0u;   // no finite logit left -> expert 0
                        sv[r] = m; si[r] = (int32_t)mi;
                        v.merge(simd<float, 256>(ninf), iota == mi);
                    }
                    const float smax = sv[0];
                    float ex[TOPK];
                    float sum = 0.0f;
#pragma unroll
                    for (int j = 0; j < TOPK; ++j) { ex[j] = esimd_exp1(sv[j] - smax); sum += ex[j]; }
                    const float inv_sum = 1.0f / sum;
                    simd<float, 8> wv;
#pragma unroll
                    for (int j = 0; j < TOPK; ++j) wv[j] = ex[j] * inv_sum;
                    block_store<int32_t, 8>(idx_out, si);
                    block_store<float, 8>(wgt_out, wv);
                }
            }
        });
    });
}
// Counter reset: launch 2 (strictly after every ticket of this call on the in-order queue, strictly before the
// next call's launch 1) stores 0, so each call's launch 1 starts from 0 whatever an earlier call left (e.g. a
// launch 1 that died mid-kernel); the mod-G_R test above then still names exactly one WG per call.

template <int SF>
sycl::event launch1(sycl::queue& q, const float* x, const uint16_t* router_w,
                    const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                    const float* gate_inp, float* logits, float* sha, float* ssc, float* xr,
                    uint32_t* ctr, int* idx_out, float* wgt_out) {
    return launch1_t<KSPLIT_ROUTER, KSPLIT_SHEXP, ROWS_PER_WG, GATE_INP_THREADS, SF>(q, x, router_w, sg_s, sg_v, su_s,
                                                                                    su_v, gate_inp, logits, sha, ssc, xr,
                                                                                    ctr, idx_out, wgt_out);
}

// ============================ launch 2 (ESIMD K-split, idx/wgt from launch 1) ============================
// Tunables: KSPLIT_L2 threads per (expert,row) gate+up pair over its 8 Q4_K blocks (divides 8; 1 = flat);
// ROWS_PER_THREAD_L2 pairs per thread group (all loads up front); ROWS_PER_WG_L2 row groups per WG.
#ifndef KSPLIT_L2
#define KSPLIT_L2 4
#endif
#ifndef ROWS_PER_THREAD_L2
#define ROWS_PER_THREAD_L2 2
#endif
#ifndef ROWS_PER_WG_L2
#define ROWS_PER_WG_L2 2
#endif

// one 256-element Q4_K block (SOA: 128 B qs, 12 B packed scales as 4 words (word 3 unused), d, dmin) into acc[32]
ESIMD_INLINE void q4k_blk_acc(simd<float, 32>& acc, simd<uint8_t, 128> qs, simd<uint32_t, 4> sw,
                              float d, float dm, simd<float, 256> xv) {
    simd<uint8_t, 16> sb = sw.template bit_cast_view<uint8_t>();
    simd<int32_t, 4> a = sb.template select<4, 1>(0);
    simd<int32_t, 4> c = sb.template select<4, 1>(4);
    simd<int32_t, 4> e = sb.template select<4, 1>(8);
    simd<float, 8> sc, mn;
    sc.template select<4, 1>(0) = convert<float>(a & 63);
    mn.template select<4, 1>(0) = convert<float>(c & 63);
    sc.template select<4, 1>(4) = convert<float>((e & 0x0F) | ((a >> 6) << 4));
    mn.template select<4, 1>(4) = convert<float>((e >> 4) | ((c >> 6) << 4));
    simd<float, 8> dsc = sc * d;
    simd<float, 8> dmn = mn * dm;
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        simd<int32_t, 32> packed = qs.template select<32, 1>(ch * 32);
        simd<int32_t, 32> lo_q = packed & 0x0F;
        simd<int32_t, 32> hi_q = (packed >> 4) & 0x0F;
        simd<float, 32> lo = convert<float>(lo_q) * (float)dsc[2 * ch] - (float)dmn[2 * ch];
        simd<float, 32> hi = convert<float>(hi_q) * (float)dsc[2 * ch + 1] - (float)dmn[2 * ch + 1];
        acc += lo * xv.template select<32, 1>(ch * 64);
        acc += hi * xv.template select<32, 1>(ch * 64 + 32);
    }
}

template <int KS, int RPT, int RPW>
sycl::event launch2_t(sycl::queue& q, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc, const uint8_t* gqs,
                      const sycl::half* ud, const sycl::half* udm, const uint8_t* usc, const uint8_t* uqs,
                      const float* xr, const int* idx, float* act, uint32_t* ctr, int ebase, int nlocal) {
    static_assert(8 % KS == 0 && FFN % RPT == 0 && (TOPK * FFN / RPT) % RPW == 0, "bad L2 grouping");
    constexpr int BPT = 8 / KS;            // Q4_K blocks per thread
    constexpr int WG_T = RPW * KS;
    constexpr int N_WG = TOPK * FFN / RPT / RPW;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)N_WG * WG_T, (size_t)WG_T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<WG_T * RPT * 32>();
            const int grp = (int)it.get_group(0);
            const int lid = (int)it.get_local_id(0);
            if (grp == 0 && lid == 0)
                atomic_update<atomic_op::store, uint32_t, 1>(ctr, simd<uint32_t, 1>(0), simd<uint32_t, 1>(0), simd_mask<1>(1));
            const int item = grp * RPW + lid / KS;
            const int s = lid % KS;
            const int p0 = item * RPT;
            const int j = p0 / FFN;
            const int r0 = p0 % FFN;
            const int e = idx[j] - ebase;   // local expert (KD3 EP; single card ebase 0: unchanged)
            const int b0 = s * BPT;
            // Another card's expert: every thread of the WG shares j (RPT * RPW rows divide FFN), so the return is
            // WG-uniform and comes before the WG's barrier; the counter reset above already ran.
            static_assert(FFN % (RPT * RPW) == 0, "a WG must cover rows of one expert slot");
            if (e < 0 || e >= nlocal) {
                if (s == 0) {
#pragma unroll
                    for (int t = 0; t < RPT; ++t) act[(size_t)j * FFN + r0 + t] = 0.0f;
                }
                return;
            }
            // ---- every load first ----
            simd<uint8_t, 128> gq[RPT][BPT], uq[RPT][BPT];
            simd<uint32_t, 4> gw[RPT][BPT], uw[RPT][BPT];
            float gdf[RPT][BPT], gmf[RPT][BPT], udf[RPT][BPT], umf[RPT][BPT];
            const simd_mask<4> m3 = simd<uint32_t, 4>(0, 1) < 3u;
            const simd<uint32_t, 4> woff(0, 4);
#pragma unroll
            for (int t = 0; t < RPT; ++t) {
#pragma unroll
                for (int b = 0; b < BPT; ++b) {
                    const size_t blk = ((size_t)e * FFN + (size_t)(r0 + t)) * 8 + (size_t)(b0 + b);
                    gq[t][b] = block_load<uint8_t, 128>(gqs + blk * 128, properties{alignment<16>});
                    uq[t][b] = block_load<uint8_t, 128>(uqs + blk * 128, properties{alignment<16>});
                    gw[t][b] = gather<uint32_t, 4>((const uint32_t*)(gsc + blk * 12), woff, m3);
                    uw[t][b] = gather<uint32_t, 4>((const uint32_t*)(usc + blk * 12), woff, m3);
                    gdf[t][b] = (float)gd[blk]; gmf[t][b] = (float)gdm[blk];
                    udf[t][b] = (float)ud[blk]; umf[t][b] = (float)udm[blk];
                }
            }
            simd<float, 256> xv[BPT];
#pragma unroll
            for (int b = 0; b < BPT; ++b)
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    xv[b].template select<64, 1>(u * 64) = block_load<float, 64>(xr + (size_t)(b0 + b) * 256 + u * 64, properties{alignment<16>});
            // ---- math ----
#pragma unroll
            for (int t = 0; t < RPT; ++t) {
                simd<float, 32> ag = 0.0f, au = 0.0f;
#pragma unroll
                for (int b = 0; b < BPT; ++b) {
                    q4k_blk_acc(ag, gq[t][b], gw[t][b], gdf[t][b], gmf[t][b], xv[b]);
                    q4k_blk_acc(au, uq[t][b], uw[t][b], udf[t][b], umf[t][b], xv[b]);
                }
                simd<float, 8> part = 0.0f;
                part[0] = detail::sum<float, float, 32>(ag);
                part[1] = detail::sum<float, float, 32>(au);
                slm_block_store<float, 8>((uint32_t)(lid * RPT + t) * 32u, part);
            }
            barrier();
            if (s == 0) {
#pragma unroll
                for (int t = 0; t < RPT; ++t) {
                    float g = 0.0f, u = 0.0f;
#pragma unroll
                    for (int k = 0; k < KS; ++k) {
                        simd<float, 8> p = slm_block_load<float, 8>((uint32_t)((lid + k) * RPT + t) * 32u);
                        g += p[0];
                        u += p[1];
                    }
                    act[(size_t)j * FFN + r0 + t] = (g / (1.0f + esimd_exp1(-g))) * u;
                }
            }
        });
    });
}

sycl::event launch2(sycl::queue& q, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc, const uint8_t* gqs,
                    const sycl::half* ud, const sycl::half* udm, const uint8_t* usc, const uint8_t* uqs,
                    const float* xr, const int* idx, float* act, uint32_t* ctr, int ebase, int nlocal) {
    return launch2_t<KSPLIT_L2, ROWS_PER_THREAD_L2, ROWS_PER_WG_L2>(q, gd, gdm, gsc, gqs, ud, udm, usc, uqs, xr, idx, act, ctr,
                                                                    ebase, nlocal);
}

// ============================ launch 3 ============================
ESIMD_INLINE void q5k_scales(const uint8_t* scales /*24 B for 2 blocks*/, simd<float, 8>* sc, simd<float, 8>* mn) {
    simd<uint8_t, 16> s0 = block_load<uint8_t, 16>(scales, properties{alignment<8>});
    simd<uint8_t, 8> s1 = block_load<uint8_t, 8>(scales + 16, properties{alignment<8>});
    // block 0: bytes 0..11 ; block 1: bytes 12..23
    simd<int32_t, 24> s;
    s.template select<16, 1>(0) = s0;
    s.template select<8, 1>(16) = s1;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        simd<int32_t, 4> a = s.template select<4, 1>(b * 12);       // scales[0..3]
        simd<int32_t, 4> c = s.template select<4, 1>(b * 12 + 4);   // scales[4..7]
        simd<int32_t, 4> d = s.template select<4, 1>(b * 12 + 8);   // scales[8..11]
        simd<int32_t, 4> sc_lo = a & 63;
        simd<int32_t, 4> mn_lo = c & 63;
        simd<int32_t, 4> sc_hi = (d & 0x0F) | ((a >> 6) << 4);
        simd<int32_t, 4> mn_hi = (d >> 4) | ((c >> 6) << 4);
        sc[b].template select<4, 1>(0) = convert<float>(sc_lo);
        sc[b].template select<4, 1>(4) = convert<float>(sc_hi);
        mn[b].template select<4, 1>(0) = convert<float>(mn_lo);
        mn[b].template select<4, 1>(4) = convert<float>(mn_hi);
    }
}

constexpr int BLK_PER_ROW_Q5 = FFN / 256;  // 2

// SF: shared-expert intermediate (512: the pre-KD3 code; 256: TP2 rank). ebase / nlocal: EP range (0 / 256 single).
template <int SF>
sycl::event launch3(sycl::queue& q, const sycl::half* d_g, const sycl::half* dmin_g, const uint8_t* scales_g,
                    const uint8_t* qh_g, const uint8_t* qs_g, const void* shd_s, const void* shd_v,
                    const int* idx, const float* wgt, const float* act, const float* sha, const float* ssc,
                    float* out, int ebase, int nlocal) {
    static_assert(SF == 512 || SF == 256, "shared ffn 512 or 256");
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(HIDDEN), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int i0 = (int)id[0];
            simd<int32_t, 8> eidx = block_load<int32_t, 8>(idx);
            simd<float, 8> wj = block_load<float, 8>(wgt);
            float comb = 0.0f;
#pragma unroll 1
            for (int j = 0; j < TOPK; ++j) {
                const int e = eidx[j] - ebase;
                if (e < 0 || e >= nlocal) continue;   // another card's expert: its term is added there
                const float w = wj[j];
                const float* actj = act + j * FFN;
                simd<float, 32> acc = 0.0f;
                simd<float, 8> sc[2], mn[2], dsc[2], dmn[2];
                const size_t blk0 = ((size_t)e * HIDDEN + (size_t)i0) * BLK_PER_ROW_Q5;
                simd<float, 2> dd = convert<float>(block_load<sycl::half, 2>(d_g + blk0, properties{alignment<4>}));
                simd<float, 2> dm = convert<float>(block_load<sycl::half, 2>(dmin_g + blk0, properties{alignment<4>}));
                q5k_scales(scales_g + blk0 * 12, sc, mn);
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    dsc[b] = sc[b] * (float)dd[b];
                    dmn[b] = mn[b] * (float)dm[b];
                }
                simd<uint8_t, 64> qh = block_load<uint8_t, 64>(qh_g + blk0 * 32, properties{alignment<16>});
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    simd<float, 256> inb;
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        inb.template select<64, 1>(u * 64) = block_load<float, 64>(actj + b * 256 + u * 64);
                    simd<uint8_t, 128> qs = block_load<uint8_t, 128>(qs_g + (blk0 + b) * 128, properties{alignment<16>});
                    simd<int32_t, 32> qhb = qh.template select<32, 1>(b * 32);
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        simd<int32_t, 32> packed = qs.template select<32, 1>(c * 32);
                        simd<int32_t, 32> lo_q = (packed & 0x0F) | (((qhb >> (c * 2)) & 1) << 4);
                        simd<int32_t, 32> hi_q = ((packed >> 4) & 0x0F) | (((qhb >> (c * 2 + 1)) & 1) << 4);
                        simd<float, 32> lo = convert<float>(lo_q) * (float)dsc[b][2 * c] - (float)dmn[b][2 * c];
                        simd<float, 32> hi = convert<float>(hi_q) * (float)dsc[b][2 * c + 1] - (float)dmn[b][2 * c + 1];
                        acc += lo * inb.template select<32, 1>(c * 64);
                        acc += hi * inb.template select<32, 1>(c * 64 + 32);
                    }
                }
                comb += w * detail::sum<float, float, 32>(acc);
            }

            // shared expert down (Q8_0 SOA, SF cols = SF / 32 blocks)
            simd<float, 32> sacc = 0.0f;
            if constexpr (SF == 512) {
                simd<float, 512> sx;
#pragma unroll
                for (int u = 0; u < 8; ++u) sx.template select<64, 1>(u * 64) = block_load<float, 64>(sha + u * 64);
                simd<float, 16> dsc = convert<float>(block_load<sycl::half, 16>((const sycl::half*)shd_s + (size_t)i0 * 16, properties{alignment<32>}));
                const int8_t* vp = (const int8_t*)shd_v + (size_t)i0 * FFN;
                simd<int8_t, 256> q0 = block_load<int8_t, 256>(vp, properties{alignment<16>});
                simd<int8_t, 256> q1 = block_load<int8_t, 256>(vp + 256, properties{alignment<16>});
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    sacc += (simd<float, 32>(q0.template select<32, 1>(b * 32)) * sx.template select<32, 1>(b * 32)) * (float)dsc[b];
                    sacc += (simd<float, 32>(q1.template select<32, 1>(b * 32)) * sx.template select<32, 1>(256 + b * 32)) * (float)dsc[8 + b];
                }
            } else {
                simd<float, 256> sx;
#pragma unroll
                for (int u = 0; u < 4; ++u) sx.template select<64, 1>(u * 64) = block_load<float, 64>(sha + u * 64);
                simd<float, 8> dsc = convert<float>(block_load<sycl::half, 8>((const sycl::half*)shd_s + (size_t)i0 * 8, properties{alignment<16>}));
                const int8_t* vp = (const int8_t*)shd_v + (size_t)i0 * SF;
                simd<int8_t, 256> q0 = block_load<int8_t, 256>(vp, properties{alignment<16>});
#pragma unroll
                for (int b = 0; b < 8; ++b)
                    sacc += (simd<float, 32>(q0.template select<32, 1>(b * 32)) * sx.template select<32, 1>(b * 32)) * (float)dsc[b];
            }
            const float s = ssc[0];
            out[i0] = comb + s * detail::sum<float, float, 32>(sacc);
        });
    });
}

} // namespace q4m_moe_kq
}  // namespace laiath_mc

// Reuse rejected (DA-35): the single-card entry laiath_qwen4moe_moe_q4k_decode_ep was considered; it cannot carry
// the EP / TP2 instance because the decoupling requirement (plan 18.3 K2) forbids EP / TP2 arms in single-card TUs.
// Copied from esimd_qwen4moe_moe_kq_decode.cpp:526-610 at c909df022; same contract as that entry.
// n_experts = router width (256 on every card; top-8 + softmax over all of it, global weights); the routed weights
// hold n_local experts (card expert e = global id expert_base + e); a selected id outside [expert_base, expert_base
// + n_local) adds nothing here (its act rows are written 0); idx / wgt hold the global top-8 ids and weights after
// the call; the shared expert has shared_ffn rows (Q8_0 down: shared_ffn columns).
extern "C" LAIATH_MC_API
int laiath_mc_qwen4moe_moe_q4k_decode_ep(
    const float* x, const uint16_t* router_w_bf16,
    const uint16_t* gate_d, const uint16_t* gate_dmin, const uint8_t* gate_scales, const uint8_t* gate_qs,
    const uint16_t* up_d, const uint16_t* up_dmin, const uint8_t* up_scales, const uint8_t* up_qs,
    const uint16_t* down_d, const uint16_t* down_dmin, const uint8_t* down_scales,
    const uint8_t* down_qh, const uint8_t* down_qs,
    const uint16_t* sh_gate_sc, const int8_t* sh_gate_va, const uint16_t* sh_up_sc, const int8_t* sh_up_va,
    const uint16_t* sh_down_sc, const int8_t* sh_down_va, const float* shexp_gate_inp,
    float* out, float* logits, int32_t* idx, float* wgt, float* act, float* sha, float* ssc, float* xr,
    int hidden, int ffn, int n_experts, int k, int expert_base, int n_local, int shared_ffn)
{
    using namespace laiath_mc::q4m_moe_kq;
    if (!x || !router_w_bf16 || !gate_d || !gate_dmin || !gate_scales || !gate_qs || !up_d || !up_dmin
        || !up_scales || !up_qs || !down_d || !down_dmin || !down_scales || !down_qh || !down_qs
        || !sh_gate_sc || !sh_gate_va || !sh_up_sc || !sh_up_va || !sh_down_sc || !sh_down_va
        || !shexp_gate_inp || !out || !logits || !idx || !wgt || !act || !sha || !ssc || !xr) return -4;
    if (hidden != HIDDEN || ffn != FFN || n_experts != NEXP || k != TOPK) return -4;
    if (expert_base < 0 || n_local < 1 || expert_base > NEXP - n_local) return -4;
    if (shared_ffn != 512 && shared_ffn != 256) return -4;
    // 16 B: block loads / stores and the vec4 xr reads; 8 B: qs vec2 reads and Q5_K scales; 4 B: u32 Q4_K
    // scale reads, Q5_K d / dmin pairs and scalar f32; 2 B: Q4_K d / dmin halves; 32 B: Q8_0 scale planes.
    const uintptr_t a16 = (uintptr_t)x | (uintptr_t)router_w_bf16 | (uintptr_t)shexp_gate_inp | (uintptr_t)down_qh
        | (uintptr_t)down_qs | (uintptr_t)sh_gate_va | (uintptr_t)sh_up_va | (uintptr_t)sh_down_va
        | (uintptr_t)idx | (uintptr_t)wgt | (uintptr_t)act | (uintptr_t)sha | (uintptr_t)xr | (uintptr_t)logits
        | (uintptr_t)gate_qs | (uintptr_t)up_qs;
    const uintptr_t a8 = (uintptr_t)down_scales;
    const uintptr_t a4 = (uintptr_t)gate_scales | (uintptr_t)up_scales | (uintptr_t)down_d | (uintptr_t)down_dmin
        | (uintptr_t)out | (uintptr_t)ssc;
    const uintptr_t a2 = (uintptr_t)gate_d | (uintptr_t)gate_dmin | (uintptr_t)up_d | (uintptr_t)up_dmin;
    // Q8_0 scale planes: 32 B at shared_ffn 512 (16-half down rows), 16 B at 256 (8-half rows).
    const uintptr_t a32 = (uintptr_t)sh_gate_sc | (uintptr_t)sh_up_sc | (uintptr_t)sh_down_sc;
    if ((a16 & 15) || (a8 & 7) || (a4 & 3) || (a2 & 1) || (a32 & (shared_ffn == 512 ? 31 : 15))) return -4;
    try {
        sycl::queue& q = laiath_mc::mc_queue();
        auto H = [](const uint16_t* p) { return reinterpret_cast<const sycl::half*>(p); };
        // Integer ticket counter (no float atomics anywhere): one 64 B device allocation per (context, device),
        // zeroed at allocation; launch 2 resets it to 0 every call. Re-made when the queue's context or device
        // changes (laiath_gpu_reset rebuilds the context: the old pointer is dropped, never freed against it).
        uint32_t* ctr = nullptr;
        if (laiath_exec_ctx_bound()) {
            // Bound execution context (a card's worker thread): this card's own counter, zeroed at allocation,
            // kept for the context (exec-ctx scratch, key prefixed mc., DA-40).
            int fresh = 0;
            ctr = static_cast<uint32_t*>(laiath_exec_ctx_scratch("mc.qwen4moe.moe_kq_decode.ctr", 16 * sizeof(uint32_t), &fresh));
            if (!ctr) return -1;
            if (fresh) q.memset(ctr, 0, 16 * sizeof(uint32_t)).wait();
        } else {
            static std::mutex mu;
            static uint32_t* g_ctr = nullptr;
            static sycl::context* g_ctx = nullptr;
            static sycl::device* g_dev = nullptr;
            std::lock_guard<std::mutex> lk(mu);
            if (g_ctx && (q.get_context() != *g_ctx || q.get_device() != *g_dev)) {
                delete g_ctx; delete g_dev;
                g_ctr = nullptr; g_ctx = nullptr; g_dev = nullptr;
            }
            if (!g_ctr) {
                uint32_t* c = sycl::malloc_device<uint32_t>(16, q);
                if (!c) return -1;
                q.memset(c, 0, 16 * sizeof(uint32_t)).wait();
                g_ctr = c;
                g_ctx = new sycl::context(q.get_context());
                g_dev = new sycl::device(q.get_device());
            }
            ctr = g_ctr;
        }
        auto run = [&](auto sf) {
            constexpr int SF = decltype(sf)::value;
            launch1<SF>(q, x, router_w_bf16, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, shexp_gate_inp, logits, sha,
                        ssc, xr, ctr, idx, wgt);
            launch2(q, H(gate_d), H(gate_dmin), gate_scales, gate_qs, H(up_d), H(up_dmin), up_scales, up_qs,
                    xr, idx, act, ctr, expert_base, n_local);
            launch3<SF>(q, H(down_d), H(down_dmin), down_scales, down_qh, down_qs, sh_down_sc, sh_down_va,
                        idx, wgt, act, sha, ssc, out, expert_base, n_local);
        };
        if (shared_ffn == 512) run(std::integral_constant<int, 512>{}); else run(std::integral_constant<int, 256>{});
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] mc qwen4moe moe q4k decode_ep error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] mc qwen4moe moe q4k decode_ep error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] mc qwen4moe moe q4k decode_ep unknown foreign exception\n"); return -3;
    }
}

// ============================== fork of esimd_qwen4moe_moe_q5k_decode.cpp ==============================
// esimd_qwen4moe_moe_q5k_decode.cpp:43-507 at c909df022, verbatim inside namespace laiath_mc.
namespace laiath_mc {

namespace q4m_moe_q5k {

using namespace sycl::ext::intel::esimd;

constexpr int HIDDEN = 2048, FFN = 512, NEXP = 256, TOPK = 8;

#define L2_W_HINT 2
#define L3_W_HINT 0
#define L1_W_HINT 2
#define DOWN_PF_EARLY 0

// Weight-plane load with a compile-time cache-hint policy. H=0: default properties (node-7 code path, typed load).
// H=1: L1 uncached + L2(L3) cached. H=2: L1 streaming + L2(L3) cached (L2 streaming is not a legal load hint). Hinted loads reinterpret the plane as uint32 (legal N, align>=4).
template <int H, typename T, int NB, int A = 16>
ESIMD_INLINE simd<T, NB / sizeof(T)> ldw(const void* p) {
    constexpr int N = NB / (int)sizeof(T);
    if constexpr (H == 0) {
        return block_load<T, N>((const T*)p, properties{alignment<A>});
    } else if constexpr (H == 1) {
        simd<uint32_t, NB / 4> r = block_load<uint32_t, NB / 4>((const uint32_t*)p,
            properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<(A < 4 ? 4 : A)>});
        return r.template bit_cast_view<T>();
    } else {
        simd<uint32_t, NB / 4> r = block_load<uint32_t, NB / 4>((const uint32_t*)p,
            properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::cached>, alignment<(A < 4 ? 4 : A)>});
        return r.template bit_cast_view<T>();
    }
}

ESIMD_INLINE float esimd_exp1(float v) {
    simd<float, 8> t(v);
    simd<float, 8> r = exp(t);
    return r[0];
}

// RNE round of f32 to bf16 precision (result kept as f32); NaN stays NaN.
template <int N>
ESIMD_INLINE simd<float, N> bf16r(simd<float, N> v) {
    simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> r = (u + (((u >> 16) & 1u) + 0x7fffu)) & 0xffff0000u;
    simd_mask<N> isnan = (u & 0x7fffffffu) > 0x7f800000u;
    r.merge(u, isnan);
    simd<float, N> o = r.template bit_cast_view<float>();
    return o;
}

// ============================ launch 1 ============================
sycl::event launch1(sycl::queue& q, const float* x, const uint16_t* router_w,
                    const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                    const float* gate_inp, const void* shd_s, const void* shd_v, float* logits, float* sha, float* ssc, float* xr,
                    uint32_t* ctr, int* idx_out, float* wgt_out, float* xs, int sffn) {
    // sffn = shared-expert intermediate rows (512 single card; 256 on a TP2 rank, KD3).
    const int n_task = NEXP + sffn + 1;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(n_task), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int t = (int)id[0];
            if (t < NEXP) {
                const uint16_t* w = router_w + (size_t)t * HIDDEN;
                simd<float, 64> acc = 0.0f;
#pragma unroll 1
                for (int o = 0; o < HIDDEN; o += 256) {
                    simd<uint16_t, 64> wu[4];
                    simd<float, 64> xv[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        wu[u] = ldw<L1_W_HINT, uint16_t, 128>(w + o + u * 64);
                        xv[u] = block_load<float, 64>(x + o + u * 64);
                    }
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        simd<uint32_t, 64> wi = wu[u];
                        wi <<= 16;
                        simd<float, 64> wf = wi.template bit_cast_view<float>();
                        acc += wf * bf16r<64>(xv[u]);
                    }
                }
                logits[t] = detail::sum<float, float, 64>(acc);
                // ---- last-arriver ticket: the 256th router item runs top-8 + softmax ----
                fence<memory_kind::global, fence_flush_op::evict, fence_scope::gpu>();
                simd<uint32_t, 1> tk = atomic_update<atomic_op::inc, uint32_t, 1>(ctr, simd<uint32_t, 1>(0), simd_mask<1>(1));
                if (tk[0] == (uint32_t)(NEXP - 1)) {
                    fence<memory_kind::global, fence_flush_op::invalidate, fence_scope::gpu>();
                    simd<float, 256> v;
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        v.template select<64, 1>(u * 64) = block_load<float, 64>(
                            logits + u * 64, properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
                    const float ninf = -std::numeric_limits<float>::infinity();
                    // NaN never wins (baseline: v > best with best = -inf)
                    v.merge(simd<float, 256>(ninf), !(v > ninf));
                    simd<uint32_t, 256> iota;
#pragma unroll
                    for (int u = 0; u < 256; u += 16) iota.template select<16, 1>(u) = simd<uint32_t, 16>(0, 1) + (uint32_t)u;
                    simd<float, 8> sv;
                    simd<int32_t, 8> si;
#pragma unroll
                    for (int r = 0; r < TOPK; ++r) {
                        const float m = hmax<float>(v);
                        simd<uint32_t, 256> cand = 0x7fffffffu;
                        cand.merge(iota, v == m);
                        const uint32_t mi_raw = hmin<uint32_t>(cand);
                        const uint32_t mi = (mi_raw < (uint32_t)NEXP) ? mi_raw : 0u;   // non-finite round -> expert 0
                        sv[r] = m; si[r] = (int32_t)mi;
                        v.merge(simd<float, 256>(ninf), iota == mi);
                    }
                    const float smax = sv[0];
                    simd<float, 8> ex = exp(sv - smax);
                    float sum = 0.0f;
#pragma unroll
                    for (int j = 0; j < TOPK; ++j) sum += ex[j];
                    simd<float, 8> wv = ex * (1.0f / sum);
                    block_store<int32_t, 8>(idx_out, si);
                    block_store<float, 8>(wgt_out, wv);
                    atomic_update<atomic_op::store, uint32_t, 1>(ctr, simd<uint32_t, 1>(0), simd<uint32_t, 1>(0), simd_mask<1>(1));
                }
            }
            else if (t < NEXP + sffn) {
                const int i = t - NEXP;
                const int8_t* gv = (const int8_t*)sg_v + (size_t)i * HIDDEN;
                const int8_t* uv = (const int8_t*)su_v + (size_t)i * HIDDEN;
                simd<float, 64> gsc = convert<float>(ldw<L1_W_HINT, sycl::half, 128>((const sycl::half*)sg_s + (size_t)i * 64));
                simd<float, 64> usc = convert<float>(ldw<L1_W_HINT, sycl::half, 128>((const sycl::half*)su_s + (size_t)i * 64));
                simd<float, 32> ga = 0.0f, ua = 0.0f;
#pragma unroll 1
                for (int o = 0; o < HIDDEN; o += 256) {
                    simd<int8_t, 256> gq = ldw<L1_W_HINT, int8_t, 256>(gv + o);
                    simd<int8_t, 256> uq = ldw<L1_W_HINT, int8_t, 256>(uv + o);
                    simd<float, 256> xv;
#pragma unroll
                    for (int u = 0; u < 4; ++u) xv.template select<64, 1>(u * 64) = block_load<float, 64>(x + o + u * 64);
                    xv = bf16r<256>(xv);
#pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        simd<float, 32> xb = xv.template select<32, 1>(b * 32);
                        simd<float, 32> gf = simd<float, 32>(gq.template select<32, 1>(b * 32));
                        simd<float, 32> uf = simd<float, 32>(uq.template select<32, 1>(b * 32));
                        ga += (gf * xb) * (float)gsc[o / 32 + b];
                        ua += (uf * xb) * (float)usc[o / 32 + b];
                    }
                }
                const float g = detail::sum<float, float, 32>(ga);
                const float u = detail::sum<float, float, 32>(ua);
                sha[i] = (g / (1.0f + esimd_exp1(-g))) * u;
                // prefetch shexp-down rows (HIDDEN / sffn of them: 4i..4i+3 at 512) for launch 3 (L1 uncached, L3
                // cached): values 2048 B, scales 128 B per item whatever sffn (i * 4 * 512 == i * HIDDEN bytes)
                {
                    const uint32_t* pv = (const uint32_t*)((const int8_t*)shd_v + (size_t)i * HIDDEN);
#pragma unroll
                    for (int u2 = 0; u2 < 8; ++u2)
                        prefetch<uint32_t, 64>(pv + u2 * 64, properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
                    const uint32_t* ps = (const uint32_t*)((const sycl::half*)shd_s + (size_t)i * 4 * 16);
                    prefetch<uint32_t, 32>(ps, properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
                }
            }
            else {
                simd<float, 64> acc = 0.0f;
#pragma unroll 1
                for (int o = 0; o < HIDDEN; o += 256) {
                    simd<float, 64> wv[4], xv[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        wv[u] = block_load<float, 64>(gate_inp + o + u * 64);
                        xv[u] = bf16r<64>(block_load<float, 64>(x + o + u * 64));
                        block_store<float, 64>(xr + o + u * 64, xv[u]);
                    }
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        acc += wv[u] * xv[u];
                        xs[(o + u * 64) / 32] = detail::sum<float, float, 32>(xv[u].template select<32, 1>(0));
                        xs[(o + u * 64) / 32 + 1] = detail::sum<float, float, 32>(xv[u].template select<32, 1>(32));
                    }
                }
                const float v = detail::sum<float, float, 64>(acc);
                ssc[0] = 1.0f / (1.0f + esimd_exp1(-v));
            }
        });
    });
}

// ============================ launch 2 ============================
// ESIMD, thread-per-row(s): one thread owns ROWS_PER_THREAD consecutive FFN rows (gate+up pair each) of one routed expert slot.
// A row's 8 Q5_K blocks are contiguous in every SOA plane, so qs/qh are fetched in BLOCKS_PER_ROUND-block bursts before the
// round's dequant/FMA; scales/d/dmin are decoded once per row with vector ops; x sub-block sums come from launch 1.
#ifndef ROWS_PER_THREAD
#define ROWS_PER_THREAD 1
#endif
#ifndef BLOCKS_PER_ROUND
#define BLOCKS_PER_ROUND 1
#endif
#ifndef WG_THREADS
#define WG_THREADS 32
#endif
constexpr int RPT = ROWS_PER_THREAD;
constexpr int BPR = BLOCKS_PER_ROUND;
static_assert(FFN % RPT == 0 && 8 % BPR == 0, "bad sweep params");

// decode the 8 blocks of one matrix row: S[s*8+j] = d[s]*sc_j, M[s*8+j] = dmin[s]*mn_j  (ggml get_scale_min_k4)
ESIMD_INLINE void decode_scales(const uint8_t* sp, const sycl::half* dp, const sycl::half* dmp, simd<float, 64>& S, simd<float, 64>& M) {
    simd<uint8_t, 96> sb;
    sb.template select<64, 1>(0) = ldw<L2_W_HINT, uint8_t, 64, 32>(sp);
    sb.template select<32, 1>(64) = ldw<L2_W_HINT, uint8_t, 32, 32>(sp + 64);
    simd<float, 8> df = convert<float>(ldw<L2_W_HINT, sycl::half, 16, 16>(dp));
    simd<float, 8> dmf = convert<float>(ldw<L2_W_HINT, sycl::half, 16, 16>(dmp));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        simd<int32_t, 8> qj = sb.template select<8, 12>(j);
        simd<int32_t, 8> qj4 = sb.template select<8, 12>(4 + j);
        simd<int32_t, 8> qj8 = sb.template select<8, 12>(8 + j);
        simd<int32_t, 8> sc_lo = qj & 63, mn_lo = qj4 & 63;
        simd<int32_t, 8> sc_hi = (qj8 & 15) | ((qj >> 6) << 4);
        simd<int32_t, 8> mn_hi = (qj8 >> 4) | ((qj4 >> 6) << 4);
        S.template select<8, 8>(j) = df * convert<float>(sc_lo);
        M.template select<8, 8>(j) = dmf * convert<float>(mn_lo);
        S.template select<8, 8>(4 + j) = df * convert<float>(sc_hi);
        M.template select<8, 8>(4 + j) = dmf * convert<float>(mn_hi);
    }
}


// prefetch one row-slice of expert e's Q6_K down planes (8 blocks) for launch 3 (L1 uncached, L2 cached)
ESIMD_INLINE void down_pf(int e, int row, const uint8_t* dql, const uint8_t* dqh, const int8_t* dsc, const sycl::half* dd) {
    const size_t pblk = ((size_t)e * HIDDEN + (size_t)row * 4) * 2;
    const uint32_t* pq = (const uint32_t*)(dql + pblk * 128);
#pragma unroll
    for (int u = 0; u < 4; ++u)
        prefetch<uint32_t, 64>(pq + u * 64, properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
    const uint32_t* ph = (const uint32_t*)(dqh + pblk * 64);
#pragma unroll
    for (int u = 0; u < 2; ++u)
        prefetch<uint32_t, 64>(ph + u * 64, properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
    prefetch<uint32_t, 32>((const uint32_t*)((const uint8_t*)dsc + pblk * 16),
                           properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
    prefetch<uint32_t, 4>((const uint32_t*)((const uint8_t*)dd + pblk * 2),
                          properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<4>});
}

sycl::event launch2(sycl::queue& q, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc, const uint8_t* gqh, const uint8_t* gqs,
                    const sycl::half* ud, const sycl::half* udm, const uint8_t* usc, const uint8_t* uqh, const uint8_t* uqs,
                    const uint8_t* dql, const uint8_t* dqh, const int8_t* dsc, const sycl::half* dd,
                    const float* xr, const float* xs, const int* idx_in, float* act, int ebase, int nlocal) {
    constexpr size_t n_rt = (size_t)TOPK * FFN / RPT;
    constexpr size_t n_thr = n_rt;
    static_assert(n_rt % WG_THREADS == 0, "routed must be WG aligned");
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(n_thr, (size_t)WG_THREADS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t gid = it.get_global_id(0);
            const int row0 = (int)gid * RPT;
            const int r = row0 / FFN;
            const int i0 = row0 % FFN;
            simd<int32_t, 8> eidx = block_load<int32_t, 8>(idx_in);
            const int e = eidx[r] - ebase;   // local expert (KD3 EP; single card ebase 0: unchanged)
            if (e < 0 || e >= nlocal) {      // another card's expert (no barrier in this kernel)
#pragma unroll
                for (int rr = 0; rr < RPT; ++rr) act[(size_t)r * FFN + (size_t)(i0 + rr)] = 0.0f;
                return;
            }
#if DOWN_PF_EARLY
#pragma unroll
            for (int rr = 0; rr < RPT; ++rr) down_pf(e, i0 + rr, dql, dqh, dsc, dd);
#endif
            const uint8_t* qsp[2] = {gqs, uqs};
            const uint8_t* qhp[2] = {gqh, uqh};
            size_t base[RPT];
            simd<float, 64> S[RPT][2], M[RPT][2];
            simd<float, 32> acc[RPT][2];
            const simd<float, 64> xsum = block_load<float, 64>(xs);
#pragma unroll
            for (int rr = 0; rr < RPT; ++rr) {
                base[rr] = ((size_t)e * FFN + (size_t)(i0 + rr)) * 8;
                decode_scales(gsc + base[rr] * 12, gd + base[rr], gdm + base[rr], S[rr][0], M[rr][0]);
                decode_scales(usc + base[rr] * 12, ud + base[rr], udm + base[rr], S[rr][1], M[rr][1]);
                acc[rr][0] = 0.0f;
                acc[rr][1] = 0.0f;
            }
#pragma unroll
            for (int rd = 0; rd < 8 / BPR; ++rd) {
                simd<uint8_t, 128 * BPR> qs[RPT][2];
                simd<uint8_t, 32 * BPR> qh[RPT][2];
#pragma unroll
                for (int rr = 0; rr < RPT; ++rr)
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        const size_t b0 = base[rr] + (size_t)rd * BPR;
                        qs[rr][w] = ldw<L2_W_HINT, uint8_t, 128 * BPR>(qsp[w] + b0 * 128);
                        qh[rr][w] = ldw<L2_W_HINT, uint8_t, 32 * BPR>(qhp[w] + b0 * 32);
                    }
#pragma unroll
                for (int sl = 0; sl < BPR; ++sl) {
                    const int s = rd * BPR + sl;
                    simd<float, 256> xv;
#pragma unroll
                    for (int u = 0; u < 4; ++u) xv.template select<64, 1>(u * 64) = block_load<float, 64>(xr + s * 256 + u * 64);
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        simd<float, 32> xlo = xv.template select<32, 1>(c * 64);
                        simd<float, 32> xhi = xv.template select<32, 1>(c * 64 + 32);
#pragma unroll
                        for (int rr = 0; rr < RPT; ++rr)
#pragma unroll
                            for (int w = 0; w < 2; ++w) {
                                simd<int32_t, 32> qb = qs[rr][w].template select<32, 1>(sl * 128 + c * 32);
                                simd<int32_t, 32> hb = qh[rr][w].template select<32, 1>(sl * 32);
                                simd<int32_t, 32> lo = (qb & 15) | (((hb >> (2 * c)) & 1) << 4);
                                simd<int32_t, 32> hi = (qb >> 4) | (((hb >> (2 * c + 1)) & 1) << 4);
                                acc[rr][w] += (convert<float>(lo) * xlo) * (float)S[rr][w][s * 8 + 2 * c];
                                acc[rr][w] += (convert<float>(hi) * xhi) * (float)S[rr][w][s * 8 + 2 * c + 1];
                            }
                    }
                }
            }
#pragma unroll
            for (int rr = 0; rr < RPT; ++rr) {
                const float gsum = detail::sum<float, float, 32>(acc[rr][0]) - detail::sum<float, float, 64>(M[rr][0] * xsum);
                const float usum = detail::sum<float, float, 32>(acc[rr][1]) - detail::sum<float, float, 64>(M[rr][1] * xsum);
                act[(size_t)r * FFN + (size_t)(i0 + rr)] = (gsum / (1.0f + esimd_exp1(-gsum))) * usum;
#if !DOWN_PF_EARLY
                down_pf(e, i0 + rr, dql, dqh, dsc, dd);
#endif
            }
        });
    });
}

// ============================ launch 3 ============================
// ESIMD row tiling: one thread owns ROWS3 contiguous output rows. Each act/sha 32-float chunk is loaded once and reused across
// the ROWS3 rows; the rows' Q6_K SOA planes (blocks (e*2048+r)*2+b, contiguous over r and b) are single block_loads per plane.
// Per-row arithmetic and combine order are identical to node 5 (b, hf, fq1..4 into acc; tot += acc*w per j; one writer per element).
#ifndef ROWS3
#define ROWS3 1
#endif
#ifndef WG3
#define WG3 16
#endif
#ifndef EXP_BURST3
#define EXP_BURST3 1
#endif
constexpr int R3 = ROWS3, EB = EXP_BURST3;
static_assert(HIDDEN % R3 == 0 && TOPK % EB == 0 && (HIDDEN / R3) % WG3 == 0, "bad launch-3 sweep params");

// SF: shared-expert intermediate (512: the pre-KD3 code; 256: TP2 rank). ebase / nlocal: EP range (0 / 256 single).
template <int SF>
sycl::event launch3(sycl::queue& q, const uint8_t* ql_g, const uint8_t* qh_g, const int8_t* sc_g, const sycl::half* d_g,
                    const void* shd_s, const void* shd_v,
                    const int* idx, const float* wgt, const float* act, const float* sha, const float* ssc,
                    float* out, int ebase, int nlocal) {
    static_assert(SF == 512 || SF == 256, "shared ffn 512 or 256");
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)(HIDDEN / R3), (size_t)WG3), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int i0 = (int)it.get_global_id(0) * R3;
            simd<int32_t, 8> eidx = block_load<int32_t, 8>(idx);
            simd<float, 8> wj = block_load<float, 8>(wgt);
            simd<float, 32> tot[R3];
#pragma unroll
            for (int rr = 0; rr < R3; ++rr) tot[rr] = 0.0f;
#pragma unroll 1
            for (int j0 = 0; j0 < TOPK; j0 += EB) {
                simd<uint8_t, 256 * R3> ql[EB];
                simd<uint8_t, 128 * R3> qh[EB];
                simd<int8_t, 32 * R3> sci[EB];
                simd<sycl::half, 2 * R3> dh[EB];
                bool loc[EB];   // KD3 EP: expert of slot j0 + eb lives on this card
#pragma unroll
                for (int eb = 0; eb < EB; ++eb) {
                    const int e = eidx[j0 + eb] - ebase;
                    loc[eb] = e >= 0 && e < nlocal;
                    if (!loc[eb]) continue;   // another card's expert: no load, no term
                    const size_t blk0 = ((size_t)e * HIDDEN + (size_t)i0) * 2;
                    ql[eb] = ldw<L3_W_HINT, uint8_t, 256 * R3>(ql_g + blk0 * 128);
                    qh[eb] = ldw<L3_W_HINT, uint8_t, 128 * R3>(qh_g + blk0 * 64);
                    sci[eb] = ldw<L3_W_HINT, int8_t, 32 * R3>(sc_g + blk0 * 16);
                    dh[eb] = ldw<L3_W_HINT, sycl::half, 4 * R3, 4>(d_g + blk0);
                }
#pragma unroll
                for (int eb = 0; eb < EB; ++eb) {
                    if (!loc[eb]) continue;
                    const float w = wj[j0 + eb];
                    const float* actj = act + (j0 + eb) * FFN;
                    simd<float, 2 * R3> df = convert<float>(dh[eb]);
                    simd<float, 32> acc[R3];
#pragma unroll
                    for (int rr = 0; rr < R3; ++rr) acc[rr] = 0.0f;
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        simd<float, 16> scf[R3];
#pragma unroll
                        for (int rr = 0; rr < R3; ++rr)
                            scf[rr] = convert<float>(simd<int32_t, 16>(sci[eb].template select<16, 1>((rr * 2 + b) * 16))) * (float)df[rr * 2 + b];
#pragma unroll
                        for (int hf = 0; hf < 2; ++hf) {
                            const float* ab = actj + b * 256 + hf * 128;
                            simd<float, 32> a1 = block_load<float, 32>(ab + 0);
                            simd<float, 32> a2 = block_load<float, 32>(ab + 32);
                            simd<float, 32> a3 = block_load<float, 32>(ab + 64);
                            simd<float, 32> a4 = block_load<float, 32>(ab + 96);
#pragma unroll
                            for (int rr = 0; rr < R3; ++rr) {
                                const int k = rr * 2 + b;
                                simd<uint8_t, 32> qll = ql[eb].template select<32, 1>(k * 128 + hf * 64);
                                simd<uint8_t, 32> qlh = ql[eb].template select<32, 1>(k * 128 + hf * 64 + 32);
                                simd<uint8_t, 32> qhv = qh[eb].template select<32, 1>(k * 64 + hf * 32);
                                simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qhv & 0x03) << 4)) - 32);
                                simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qhv >> 2) & 0x03) << 4)) - 32);
                                simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qhv >> 4) & 0x03) << 4)) - 32);
                                simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qhv >> 6) & 0x03) << 4)) - 32);
                                fq1.template select<16, 1>(0) *= (float)scf[rr][hf * 8 + 0]; fq1.template select<16, 1>(16) *= (float)scf[rr][hf * 8 + 1];
                                fq2.template select<16, 1>(0) *= (float)scf[rr][hf * 8 + 2]; fq2.template select<16, 1>(16) *= (float)scf[rr][hf * 8 + 3];
                                fq3.template select<16, 1>(0) *= (float)scf[rr][hf * 8 + 4]; fq3.template select<16, 1>(16) *= (float)scf[rr][hf * 8 + 5];
                                fq4.template select<16, 1>(0) *= (float)scf[rr][hf * 8 + 6]; fq4.template select<16, 1>(16) *= (float)scf[rr][hf * 8 + 7];
                                acc[rr] += fq1 * a1;
                                acc[rr] += fq2 * a2;
                                acc[rr] += fq3 * a3;
                                acc[rr] += fq4 * a4;
                            }
                        }
                    }
#pragma unroll
                    for (int rr = 0; rr < R3; ++rr) tot[rr] += acc[rr] * w;
                }
            }

            // shared expert down (Q8_0 SOA, SF cols = SF / 32 blocks), sha chunk loaded once for all R3 rows
            if constexpr (SF == 512) {
            simd<float, 512> sx;
#pragma unroll
            for (int u = 0; u < 8; ++u) sx.template select<64, 1>(u * 64) = block_load<float, 64>(sha + u * 64);
            simd<float, 16 * R3> dsc = convert<float>(ldw<L3_W_HINT, sycl::half, 32 * R3, 32>((const sycl::half*)shd_s + (size_t)i0 * 16));
            const float sscv = ssc[0];
#pragma unroll
            for (int rr = 0; rr < R3; ++rr) {
                simd<float, 32> sacc = 0.0f;
                const int8_t* vp = (const int8_t*)shd_v + (size_t)(i0 + rr) * FFN;
                simd<int8_t, 256> q0 = ldw<L3_W_HINT, int8_t, 256>(vp);
                simd<int8_t, 256> q1 = ldw<L3_W_HINT, int8_t, 256>(vp + 256);
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    sacc += (simd<float, 32>(q0.template select<32, 1>(b * 32)) * sx.template select<32, 1>(b * 32)) * (float)dsc[rr * 16 + b];
                    sacc += (simd<float, 32>(q1.template select<32, 1>(b * 32)) * sx.template select<32, 1>(256 + b * 32)) * (float)dsc[rr * 16 + 8 + b];
                }
                const float comb = detail::sum<float, float, 32>(tot[rr]);
                out[i0 + rr] = comb + sscv * detail::sum<float, float, 32>(sacc);
            }
            } else {
            simd<float, 256> sx;
#pragma unroll
            for (int u = 0; u < 4; ++u) sx.template select<64, 1>(u * 64) = block_load<float, 64>(sha + u * 64);
            simd<float, 8 * R3> dsc = convert<float>(ldw<L3_W_HINT, sycl::half, 16 * R3, 16>((const sycl::half*)shd_s + (size_t)i0 * 8));
            const float sscv = ssc[0];
#pragma unroll
            for (int rr = 0; rr < R3; ++rr) {
                simd<float, 32> sacc = 0.0f;
                const int8_t* vp = (const int8_t*)shd_v + (size_t)(i0 + rr) * SF;
                simd<int8_t, 256> q0 = ldw<L3_W_HINT, int8_t, 256>(vp);
#pragma unroll
                for (int b = 0; b < 8; ++b)
                    sacc += (simd<float, 32>(q0.template select<32, 1>(b * 32)) * sx.template select<32, 1>(b * 32)) * (float)dsc[rr * 8 + b];
                const float comb = detail::sum<float, float, 32>(tot[rr]);
                out[i0 + rr] = comb + sscv * detail::sum<float, float, 32>(sacc);
            }
            }
        });
    });
}

} // namespace q4m_moe_q5k
}  // namespace laiath_mc

// Reuse rejected (DA-35): the single-card entry laiath_qwen4moe_moe_q5k_decode_ep was considered; it cannot carry
// the EP / TP2 instance because the decoupling requirement (plan 18.3 K2) forbids EP / TP2 arms in single-card TUs.
// Copied from esimd_qwen4moe_moe_q5k_decode.cpp:517-575 at c909df022; same contract as that entry.
// n_experts = router width (256 on every card; top-8 + softmax over all of it, global weights); the routed weights
// hold n_local experts (card expert e = global id expert_base + e); a selected id outside [expert_base, expert_base
// + n_local) adds nothing here (its act rows are written 0); idx / wgt hold the global top-8 ids and weights after
// the call; the shared expert has shared_ffn rows (Q8_0 down: shared_ffn columns).
extern "C" LAIATH_MC_API
int laiath_mc_qwen4moe_moe_q5k_decode_ep(
    const float* x, const uint16_t* router_w_bf16,
    const uint16_t* gate_d, const uint16_t* gate_dmin, const uint8_t* gate_scales, const uint8_t* gate_qh,
    const uint8_t* gate_qs,
    const uint16_t* up_d, const uint16_t* up_dmin, const uint8_t* up_scales, const uint8_t* up_qh,
    const uint8_t* up_qs,
    const uint8_t* down_ql, const uint8_t* down_qh, const int8_t* down_scales, const uint16_t* down_d,
    const uint16_t* sh_gate_sc, const int8_t* sh_gate_va, const uint16_t* sh_up_sc, const int8_t* sh_up_va,
    const uint16_t* sh_down_sc, const int8_t* sh_down_va, const float* shexp_gate_inp,
    float* out, float* logits, int32_t* idx, float* wgt, float* act, float* sha, float* ssc, float* xr,
    float* xs, uint32_t* ctr, int hidden, int ffn, int n_experts, int k, int expert_base, int n_local, int shared_ffn)
{
    using namespace laiath_mc::q4m_moe_q5k;
    if (!x || !router_w_bf16 || !gate_d || !gate_dmin || !gate_scales || !gate_qh || !gate_qs || !up_d
        || !up_dmin || !up_scales || !up_qh || !up_qs || !down_ql || !down_qh || !down_scales || !down_d
        || !sh_gate_sc || !sh_gate_va || !sh_up_sc || !sh_up_va || !sh_down_sc || !sh_down_va
        || !shexp_gate_inp || !out || !logits || !idx || !wgt || !act || !sha || !ssc || !xr || !xs || !ctr)
        return -4;
    if (hidden != HIDDEN || ffn != FFN || n_experts != NEXP || k != TOPK) return -4;
    if (expert_base < 0 || n_local < 1 || expert_base > NEXP - n_local) return -4;
    if (shared_ffn != 512 && shared_ffn != 256) return -4;
    // 32 B: Q5_K scales planes (64 + 32 B loads) and Q8_0 scale planes; 16 B: every other block load /
    // prefetch base (router, Q5_K d/dmin/qh/qs, Q6_K ql/qh/scales, Q8 values, x, gate_inp, scratch vectors);
    // 4 B: Q6_K d plane, out, ssc, ctr.
    // Q8_0 down scale plane: 32 B at shared_ffn 512 (16-half rows), 16 B at 256 (8-half rows, KD3).
    const uintptr_t a32 = (uintptr_t)gate_scales | (uintptr_t)up_scales | (uintptr_t)sh_gate_sc
        | (uintptr_t)sh_up_sc | (shared_ffn == 512 ? (uintptr_t)sh_down_sc : (uintptr_t)0);
    if (shared_ffn == 256 && ((uintptr_t)sh_down_sc & 15)) return -4;
    const uintptr_t a16 = (uintptr_t)x | (uintptr_t)router_w_bf16 | (uintptr_t)gate_d | (uintptr_t)gate_dmin
        | (uintptr_t)gate_qh | (uintptr_t)gate_qs | (uintptr_t)up_d | (uintptr_t)up_dmin | (uintptr_t)up_qh
        | (uintptr_t)up_qs | (uintptr_t)down_ql | (uintptr_t)down_qh | (uintptr_t)down_scales
        | (uintptr_t)sh_gate_va | (uintptr_t)sh_up_va | (uintptr_t)sh_down_va | (uintptr_t)shexp_gate_inp
        | (uintptr_t)logits | (uintptr_t)idx | (uintptr_t)wgt | (uintptr_t)act | (uintptr_t)sha
        | (uintptr_t)xr | (uintptr_t)xs;
    const uintptr_t a4 = (uintptr_t)down_d | (uintptr_t)out | (uintptr_t)ssc | (uintptr_t)ctr;
    if ((a32 & 31) || (a16 & 15) || (a4 & 3)) return -4;
    try {
        sycl::queue& q = laiath_mc::mc_queue();
        auto H = [](const uint16_t* p) { return reinterpret_cast<const sycl::half*>(p); };
        launch1(q, x, router_w_bf16, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, shexp_gate_inp, sh_down_sc,
                sh_down_va, logits, sha, ssc, xr, ctr, idx, wgt, xs, shared_ffn);
        launch2(q, H(gate_d), H(gate_dmin), gate_scales, gate_qh, gate_qs, H(up_d), H(up_dmin), up_scales, up_qh,
                up_qs, down_ql, down_qh, down_scales, H(down_d), xr, xs, idx, act, expert_base, n_local);
        if (shared_ffn == 512)
            launch3<512>(q, down_ql, down_qh, down_scales, H(down_d), sh_down_sc, sh_down_va, idx, wgt, act, sha, ssc,
                         out, expert_base, n_local);
        else
            launch3<256>(q, down_ql, down_qh, down_scales, H(down_d), sh_down_sc, sh_down_va, idx, wgt, act, sha, ssc,
                         out, expert_base, n_local);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] mc qwen4moe moe q5k decode_ep error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] mc qwen4moe moe q5k decode_ep error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] mc qwen4moe moe q5k decode_ep unknown foreign exception\n"); return -3;
    }
}
