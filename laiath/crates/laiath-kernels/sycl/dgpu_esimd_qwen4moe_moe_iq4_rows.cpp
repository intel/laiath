// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// dGPU (B70) variant of esimd_qwen4moe_moe_iq4_rows.cpp: origin/main 0711a3d3b's file VERBATIM except for this header, the namespace
// renames (q4m_moe_iq4_rows -> q4m_moe_iq4_rows_dgpu) and the `_dgpu` suffix on every exported entry. The MTP batch branch re-tuned esimd_qwen4moe_moe_iq4_rows.cpp for the PTL iGPU; every other device keeps
// main's exact kernels through these symbols (the Rust wrappers pick them when `gpu::q4m_igpu_batch_kernels()` is
// false). Body = that file plus the DFlash2 S1/perf edits of task 12-11 (shared expert dequantized once in launch 2), every row bit-equal to m = 1 unless the 2 <= m <= 8 union-major path is on (fm_on, tolerance contract).
// qwen4moe MTP verify MoE block of an IQ4_XS layer (layers 0-7) for M = 2..20 token rows in THREE launches (S2 perf
// r3, MoE m-row track; row cap 20 by row groups, KD-MOE). Qwen4Moe only; the M = 1 AR kernel
// (esimd_qwen4moe_moe_decode.cpp) is not touched.
//
// Row contract: row r of this call equals laiath_qwen4moe_moe_iq4xs_decode (the AR m = 1 kernel) on row r BIT FOR
// BIT: every per-row value is produced by the m = 1 code verbatim (the same functions, called with row r's pointers).
// The rows share weight reads:
//   L1 (ESIMD, (256 + 512 + 1) * M items): item (task, row) with the M rows of one task adjacent, so the router row /
//      shared-expert gate+up rows are read once from memory and served to the other rows by the cache.
//   L2 (SIMT sg16): sub-group r < M of every WG runs the m = 1 top-8 of row r (WG 0 publishes idx / wgt of every row);
//      work = (row r, slot j, ffn row i); the WG runs only when expert e = idx[r][j] is not selected by a row r' < r,
//      and then runs the m = 1 gate/up body for every row r'' >= r that selected e (its slot j''): e's IQ4_XS rows
//      are read once from memory, the repeats hit the cache. t263: each step's IQ4_XS dequant runs once per item for
//      covered row when it covers two or more rows (gate_up_rows).
//   L3 (ESIMD, M x 2048 threads): thread (i, r) = id i * M + r runs the m = 1 launch-3 body for row r.
// Row groups (KD-MOE): m <= GROUP (5) runs the launches above (the pre-KD-MOE kernels, unchanged). m in 6..20 runs
//   L1 over all m rows (an item (task, row) is per row already), L2 as ng = ceil(m / 5) row groups (rows [5 g, 5 g + 5),
//   the last group the rest; each group runs the M <= 5 body: top-8 of the group's rows, experts shared inside the
//   group, WG 0 of each group publishes the group's idx / wgt) and L3 as thread (group, i) over the rows of its group:
//   every row's operations and order are those of the M <= 5 kernel, so row r stays bit-equal to the m = 1 kernel.
// Layouts: x f32 [M][2048], out f32 [M][2048]; scratch per row r: logits r*256, idx / wgt r*8, act r*4096, sha r*512,
// ssc r. Only hidden 2048, ffn 512, n_experts 256, k 8, 2 <= m <= 20; anything else (or a null / misaligned pointer)
// returns -4 without launching. -1/-2/-3 SYCL / std / foreign exception. Fixed-order reductions, no atomics.
//
// Expert-offload pair (task 12-10-qwen4-moe-offload-16g KD1, plan C-PTR / C-EQ), 1 <= m <= 5, same device code:
//   laiath_qwen4moe_moe_iq4xs_route_dgpu   = L1 + the L2 top-8 (one WG, sub-group r runs top8_row of row r, publishes
//                                       every row): logits, idx, wgt, sha, ssc of every row.
//   laiath_qwen4moe_moe_iq4xs_experts_dgpu = L2 without the top-8 (idx read from the route's scratch) + L3, the routed
//                                       weights read through a per-(row, slot) record table instead of
//                                       base + e * stride: rec[t*8 + j] = the C-PTR record of expert idx[t*8 + j]
//                                       ([gate IQ4_XS 557056 B][up IQ4_XS 557056 B][down Q5_K SOA 720896 B]).
// The PTR template flag only changes the address of each weight load (expert e's plane = record + plane offset,
// e index 0); every arithmetic expression is the resident one, so row r equals the m = 1 kernel bit for bit.
#pragma clang fp contract(off) reassociate(off)
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include "ffi.h"

extern sycl::queue& get_queue();

namespace q4m_moe_iq4_rows_dgpu {
// TEST ONLY launch mask (bit 0 L1, bit 1 L2, bit 2 L3 [+ L4]; default 7): a timing test runs one launch alone.
static int g_launch_mask = 7;
// TEST ONLY fm-path variant (-1: read LAIATH_Q4M_MOE_ROWS_FMVAR once, default 0).
static int g_fm_var = -1;

using namespace sycl::ext::intel::esimd;

constexpr int HIDDEN = 2048, FFN = 512, NEXP = 256, TOPK = 8;
constexpr int BLK_PER_ROW_Q5 = FFN / 256;  // 2
constexpr int GROUP = 5;     // rows of one L2 / L3 row group: the M <= 5 body
constexpr int M_MAX = 20;    // row cap

ESIMD_INLINE float esimd_exp1(float v) {
    simd<float, 8> t(v);
    simd<float, 8> r = exp(t);
    return r[0];
}

// ---- verbatim m = 1 code (esimd_qwen4moe_moe_decode.cpp) ----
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

// One launch-1 task of the m = 1 kernel (task t of row pointers x / logits / sha / ssc).
ESIMD_INLINE void l1_task(int t, const float* x, const float* router_w, const void* sg_s, const void* sg_v,
                          const void* su_s, const void* su_v, const float* gate_inp, float* logits, float* sha,
                          float* ssc) {
    if (t < NEXP) {
        logits[t] = dot_f32_2048(router_w + (size_t)t * HIDDEN, x);
    } else if (t < NEXP + FFN) {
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
}

template <int M>
sycl::event launch1(sycl::queue& q, const float* x, const float* router_w,
                    const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                    const float* gate_inp, float* logits, float* sha, float* ssc) {
    constexpr int N_TASK = NEXP + FFN + 1;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>((size_t)N_TASK * M), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int t = (int)id[0] / M;
            const int r = (int)id[0] % M;
            l1_task(t, x + (size_t)r * HIDDEN, router_w, sg_s, sg_v, su_s, su_v, gate_inp,
                    logits + (size_t)r * NEXP, sha + (size_t)r * FFN, ssc + r);
        });
    });
}

// m > GROUP: the same items over all m rows (row r = item % m).
sycl::event launch1n(sycl::queue& q, int m, const float* x, const float* router_w,
                     const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                     const float* gate_inp, float* logits, float* sha, float* ssc) {
    constexpr int N_TASK = NEXP + FFN + 1;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>((size_t)N_TASK * m), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int t = (int)id[0] / m;
            const int r = (int)id[0] - t * m;
            l1_task(t, x + (size_t)r * HIDDEN, router_w, sg_s, sg_v, su_s, su_v, gate_inp,
                    logits + (size_t)r * NEXP, sha + (size_t)r * FFN, ssc + r);
        });
    });
}

// ============================ launch 2 (SIMT) ============================
constexpr int Q4Q_SG = 16;
constexpr int Q4Q_SGS = 8;
constexpr int Q4Q_STEP = 256;
constexpr int Q4Q_BB = 136;
constexpr int8_t Q4Q_KVALUES[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
constexpr long long IQ4_STRIDE = (long long)FFN * (HIDDEN / 256) * 136;  // 557056 B

// C-PTR record of one expert (expert_ssd_store.rs append_soa_only + convert_layer_direct_to_combined):
// [gate IQ4_XS verbatim][up IQ4_XS verbatim][down Q5_K SOA planes d, dmin, scales, qh, qs (4096 blocks)].
constexpr size_t REC_UP = (size_t)IQ4_STRIDE;                 // 557056
constexpr size_t REC_DOWN = 2 * (size_t)IQ4_STRIDE;           // 1114112
constexpr size_t Q5_NB = (size_t)HIDDEN * BLK_PER_ROW_Q5;      // 4096 down blocks
constexpr size_t Q5_D = 0, Q5_DMIN = Q5_NB * 2, Q5_SC = Q5_NB * 4, Q5_QH = Q5_NB * 16, Q5_QS = Q5_NB * 48;
constexpr size_t REC_BYTES = REC_DOWN + Q5_NB * 176;           // 1835008
static_assert(REC_BYTES == 1835008, "C-PTR IQ4_XS band record size");

// The m = 1 kernel's top-8 + softmax of one row on one sub-group (lane < 16): writes sidx[0..8) (lane 0) and, when
// `publish`, idx_out / wgt_out.
inline void top8_row(const sycl::sub_group& sg, int lane, const float* logits, int* sidx, bool publish,
                     int* idx_out, float* wgt_out) {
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
        if (publish) {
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

// The m = 1 kernel's gate/up body for expert e, ffn row i, of one row (x, act row slot pointer `act_ri`).
inline void gate_up_row(const sycl::sub_group& sg, int lane, const uint8_t* gate, const uint8_t* up, const float* x,
                        const float* kv, int e, int i, float* act_ri) {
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
        *act_ri = (gsum / (1.0f + sycl::exp(-gsum))) * usum;
    }
}

// The m = 1 kernel's gate/up body (gate_up_row above, one call per covered (row, slot)) for every covered row at once (t263). Covered (row c, slot j2): c >= r, (c == r: j2 >= j), sidx == ec.
// Each step's IQ4_XS dequant (wv) runs once and is applied to every covered row c with the m = 1 per-row operations
// in the m = 1 order (fma chain a0 / a1, acc += a0 + a1, sub-group reduce, swiglu), so row c's act is the m = 1
// value bit for bit; a row holding e in several slots (top-8 fallback) gets it in each slot.
template <int M>
inline void gate_up_rows(const sycl::sub_group& sg, int lane, const uint8_t* gate, const uint8_t* up, const float* x,
                         const float* kv, int e, int i, const int* sidx, int r, int j, int ec, float* act) {
    bool cov[M];
#pragma unroll
    for (int c = 0; c < M; ++c) {
        cov[c] = false;
        if (c >= r)
            for (int j2 = (c == r ? j : 0); j2 < TOPK; ++j2)
                if (sidx[c * TOPK + j2] == ec) cov[c] = true;
    }
    const int ib = lane >> 1;
    const int j0 = (lane & 1) * 8;
    const size_t rb = (size_t)(HIDDEN / Q4Q_STEP) * Q4Q_BB;
    constexpr int nsteps = HIDDEN / Q4Q_STEP;
    const size_t wofs = (size_t)e * (size_t)IQ4_STRIDE + (size_t)i * rb;
    const uint8_t* gw = gate + wofs;
    const uint8_t* uw = up + wofs;
    float acc_gate[M], acc_up[M];
#pragma unroll
    for (int c = 0; c < M; ++c) { acc_gate[c] = 0.0f; acc_up[c] = 0.0f; }
#pragma unroll
    for (int s = 0; s < nsteps; ++s) {
        const int c0 = s * Q4Q_STEP + ib * 32 + j0;
        float wv[2][16];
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
                wv[wsel][ii]     = dl * kv[qv & 0xfu];
                wv[wsel][8 + ii] = dl * kv[qv >> 4];
            }
        }
#pragma unroll
        for (int c = 0; c < M; ++c) {
            if (!cov[c]) continue;
            const float* xc = x + (size_t)c * HIDDEN;
            float xa[8], xb[8];
            const sycl::vec<float, 4>* xp0 = reinterpret_cast<const sycl::vec<float, 4>*>(xc + c0);
            const sycl::vec<float, 4>* xp1 = reinterpret_cast<const sycl::vec<float, 4>*>(xc + c0 + 16);
            const sycl::vec<float, 4> x00 = xp0[0], x01 = xp0[1], x10 = xp1[0], x11 = xp1[1];
            xa[0] = x00[0]; xa[1] = x00[1]; xa[2] = x00[2]; xa[3] = x00[3];
            xa[4] = x01[0]; xa[5] = x01[1]; xa[6] = x01[2]; xa[7] = x01[3];
            xb[0] = x10[0]; xb[1] = x10[1]; xb[2] = x10[2]; xb[3] = x10[3];
            xb[4] = x11[0]; xb[5] = x11[1]; xb[6] = x11[2]; xb[7] = x11[3];
#pragma unroll
            for (int wsel = 0; wsel < 2; ++wsel) {
                float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                for (int ii = 0; ii < 8; ++ii) {
                    a0 = sycl::fma(wv[wsel][ii], xa[ii], a0);
                    a1 = sycl::fma(wv[wsel][8 + ii], xb[ii], a1);
                }
                if (wsel == 0) acc_gate[c] += a0 + a1; else acc_up[c] += a0 + a1;
            }
        }
    }
#pragma unroll
    for (int c = 0; c < M; ++c) {
        if (!cov[c]) continue;                       // uniform in the sub-group (sidx is the WG's SLM copy)
        const float gsum = sycl::reduce_over_group(sg, acc_gate[c], sycl::plus<float>());
        const float usum = sycl::reduce_over_group(sg, acc_up[c], sycl::plus<float>());
        if (lane == 0) {
            const float v = (gsum / (1.0f + sycl::exp(-gsum))) * usum;
            for (int j2 = (c == r ? j : 0); j2 < TOPK; ++j2)
                if (sidx[c * TOPK + j2] == ec) act[(size_t)c * TOPK * FFN + (size_t)j2 * FFN + i] = v;
        }
    }
}

// Launch-2 work-group `grp` (0 .. M * TOPK * FFN / Q4Q_SGS) of one row group of M rows (pointers at the group's
// row 0); WG 0 publishes the group's idx / wgt. `kv` (16 floats) and `sidx` (>= M * TOPK ints) are the WG's SLM.
// PTR = false: the resident kernel (top-8 in every WG, weights at gate / up + e * IQ4_STRIDE).
// PTR = true: the offload experts launch (idx from the route's scratch idx_in, weights in the record rec[pair]).
template <int M, bool PTR = false>
inline void l2_body(const sycl::nd_item<1>& it, int grp, float* kv, int* sidx, const uint8_t* gate, const uint8_t* up,
                    const float* x, const float* logits, float* act, int* idx_out, float* wgt_out,
                    const uint8_t* const* rec = nullptr, const int* idx_in = nullptr) {
    static_assert(M <= Q4Q_SGS && FFN % Q4Q_SGS == 0, "one sub-group per row's top-8; a WG stays in one slot");
    static_assert(M * TOPK <= Q4Q_SGS * Q4Q_SG, "one thread per idx entry");
    const int lid = (int)it.get_local_id(0);
    auto sg = it.get_sub_group();
    const int lane = (int)sg.get_local_linear_id();
    const int sgid = (int)sg.get_group_linear_id();
    if (lid < 16) kv[lid] = (float)Q4Q_KVALUES[lid];
    if constexpr (PTR) {
        if (lid < M * TOPK) sidx[lid] = idx_in[lid];
    } else {
        if (sgid < M)
            top8_row(sg, lane, logits + (size_t)sgid * NEXP, sidx + sgid * TOPK, grp == 0,
                     idx_out + sgid * TOPK, wgt_out + sgid * TOPK);
    }
    sycl::group_barrier(it.get_group());

    const size_t g = (size_t)grp * Q4Q_SGS + (size_t)sgid;
    const int pair = (int)(g / (size_t)FFN);          // (row, slot), uniform in the WG
    const int i = (int)(g % (size_t)FFN);
    const int r = pair / TOPK;
    const int j = pair % TOPK;
    const int e = sidx[r * TOPK + j];
    // The first (row, slot) in (row, slot) order that holds e owns it (uniform in the WG; no barrier
    // follows). A row holds an expert in at most one slot except for the expert-0 fallback of the top-8;
    // the owner then writes every (row >= r, slot) that holds e, so each act entry is written once.
    for (int p = 0; p < pair; ++p)
        if (sidx[p] == e) return;
    // Record mode: the owner pair's record holds expert e (rec[p] is e's record for every p with idx[p] == e),
    // read at expert index 0; resident mode: plane base + e * IQ4_STRIDE.
    const uint8_t* gb = gate;
    const uint8_t* ub = up;
    int ea = e;
    if constexpr (PTR) {
        gb = rec[pair];
        ub = gb + REC_UP;
        ea = 0;
    }
    // t263: an item covering one row runs gate_up_row per slot (the pre-t263 body); two or more rows share the
    // dequant (gate_up_rows). ncov is uniform in the WG (sidx is the WG's SLM copy).
    int ncov = 0;
#pragma unroll
    for (int c = 0; c < M; ++c) {
        bool cv = false;
        if (c >= r)
            for (int j2 = (c == r ? j : 0); j2 < TOPK; ++j2) cv = cv || sidx[c * TOPK + j2] == e;
        ncov += cv ? 1 : 0;
    }
    if (ncov == 1) {
        for (int j2 = j; j2 < TOPK; ++j2) {
            if (sidx[r * TOPK + j2] != e) continue;
            gate_up_row(sg, lane, gb, ub, x + (size_t)r * HIDDEN, kv, ea, i,
                        act + (size_t)r * TOPK * FFN + (size_t)j2 * FFN + i);
        }
        return;
    }
    gate_up_rows<M>(sg, lane, gb, ub, x, kv, ea, i, sidx, r, j, e, act);
}

template <int M, bool PTR = false>
struct L2Kernel {
    const uint8_t* gate;
    const uint8_t* up;
    const float* x;
    const float* logits;
    float* act;
    int* idx_out;
    float* wgt_out;
    sycl::local_accessor<float, 1> kv_slm;
    sycl::local_accessor<int, 1> idx_slm;
    const uint8_t* const* rec;   // PTR only: [M * TOPK] record base per (row, slot)
    const int* idx_in;           // PTR only: [M * TOPK] the route's idx

    [[sycl::reqd_sub_group_size(Q4Q_SG)]] void operator()(sycl::nd_item<1> it) const {
        float* kv = kv_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        int* sidx = idx_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        l2_body<M, PTR>(it, (int)it.get_group(0), kv, sidx, gate, up, x, logits, act, idx_out, wgt_out, rec,
                        idx_in);
    }
};

// Row-group form: groups 0 .. ng - 2 of GROUP rows (N5 WGs each), then the last group of T rows.
template <int T>
struct L2KernelG {
    static constexpr int N5 = GROUP * TOPK * FFN / Q4Q_SGS;
    const uint8_t* gate;
    const uint8_t* up;
    const float* x;
    const float* logits;
    float* act;
    int* idx_out;
    float* wgt_out;
    int ng;
    sycl::local_accessor<float, 1> kv_slm;
    sycl::local_accessor<int, 1> idx_slm;

    [[sycl::reqd_sub_group_size(Q4Q_SG)]] void operator()(sycl::nd_item<1> it) const {
        float* kv = kv_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        int* sidx = idx_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        const int g = (int)it.get_group(0);
        const int gg = (g / N5 < ng - 1) ? g / N5 : ng - 1;
        const int lg = g - gg * N5;
        const size_t r0 = (size_t)gg * GROUP;
        if (gg < ng - 1)
            l2_body<GROUP>(it, lg, kv, sidx, gate, up, x + r0 * HIDDEN, logits + r0 * NEXP, act + r0 * TOPK * FFN,
                           idx_out + r0 * TOPK, wgt_out + r0 * TOPK);
        else
            l2_body<T>(it, lg, kv, sidx, gate, up, x + r0 * HIDDEN, logits + r0 * NEXP, act + r0 * TOPK * FFN,
                       idx_out + r0 * TOPK, wgt_out + r0 * TOPK);
    }
};

template <int M, bool PTR = false>
sycl::event launch2(sycl::queue& q, const void* gate, const void* up, const float* x, const float* logits,
                    float* act, int* idx_out, float* wgt_out, const uint8_t* const* rec = nullptr,
                    const int* idx_in = nullptr) {
    constexpr size_t n_wg = (size_t)M * TOPK * FFN / Q4Q_SGS;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> kv_slm(sycl::range<1>(16), h);
        sycl::local_accessor<int, 1> idx_slm(sycl::range<1>(M * TOPK), h);
        L2Kernel<M, PTR> kern{static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up), x, logits, act,
                              idx_out, wgt_out, kv_slm, idx_slm, rec, idx_in};
        h.parallel_for(sycl::nd_range<1>(n_wg * (size_t)(Q4Q_SGS * Q4Q_SG), (size_t)(Q4Q_SGS * Q4Q_SG)), kern);
    });
}

template <int T>
sycl::event launch2g(sycl::queue& q, int ng, const void* gate, const void* up, const float* x, const float* logits,
                     float* act, int* idx_out, float* wgt_out) {
    const size_t n_wg = (size_t)(ng - 1) * L2KernelG<T>::N5 + (size_t)T * TOPK * FFN / Q4Q_SGS;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> kv_slm(sycl::range<1>(16), h);
        sycl::local_accessor<int, 1> idx_slm(sycl::range<1>(GROUP * TOPK), h);
        L2KernelG<T> kern{static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up), x, logits, act,
                          idx_out, wgt_out, ng, kv_slm, idx_slm};
        h.parallel_for(sycl::nd_range<1>(n_wg * (size_t)(Q4Q_SGS * Q4Q_SG), (size_t)(Q4Q_SGS * Q4Q_SG)), kern);
    });
}

// Offload route, top-8 half: one WG, sub-group r runs the m = 1 top-8 + softmax of row r (top8_row, publish on)
// and writes idx / wgt row r; the same function the resident L2 runs in its WG 0.
template <int M>
struct TopKernel {
    const float* logits;
    int* idx_out;
    float* wgt_out;
    sycl::local_accessor<int, 1> idx_slm;

    [[sycl::reqd_sub_group_size(Q4Q_SG)]] void operator()(sycl::nd_item<1> it) const {
        int* sidx = idx_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        const int sgid = (int)sg.get_group_linear_id();
        top8_row(sg, lane, logits + (size_t)sgid * NEXP, sidx + sgid * TOPK, true,
                 idx_out + sgid * TOPK, wgt_out + sgid * TOPK);
    }
};

template <int M>
sycl::event launch_top8(sycl::queue& q, const float* logits, int* idx_out, float* wgt_out) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> idx_slm(sycl::range<1>(M * TOPK), h);
        TopKernel<M> kern{logits, idx_out, wgt_out, idx_slm};
        h.parallel_for(sycl::nd_range<1>((size_t)M * Q4Q_SG, (size_t)M * Q4Q_SG), kern);
    });
}

// ============================ launch 3 ============================
ESIMD_INLINE void q5k_scales(const uint8_t* scales /*24 B for 2 blocks*/, simd<float, 8>* sc, simd<float, 8>* mn) {
    simd<uint8_t, 16> s0 = block_load<uint8_t, 16>(scales, properties{alignment<8>});
    simd<uint8_t, 8> s1 = block_load<uint8_t, 8>(scales + 16, properties{alignment<8>});
    simd<int32_t, 24> s;
    s.template select<16, 1>(0) = s0;
    s.template select<8, 1>(16) = s1;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        simd<int32_t, 4> a = s.template select<4, 1>(b * 12);
        simd<int32_t, 4> c = s.template select<4, 1>(b * 12 + 4);
        simd<int32_t, 4> d = s.template select<4, 1>(b * 12 + 8);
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

// The m = 1 kernel's launch-3 body (RPT = 1, its default) for output i0 of one row. PTR: slot j's down planes are
// in the record rec[j] (this row's 8 entries) at expert index 0 instead of the plane bases at expert eidx[j].
template <int RPT, bool PTR = false>
ESIMD_INLINE void l3_body(int i0, const sycl::half* d_g0, const sycl::half* dmin_g0, const uint8_t* scales_g0,
                          const uint8_t* qh_g0, const uint8_t* qs_g0, const void* shd_s, const void* shd_v,
                          const int* idx, const float* wgt, const float* act, const float* sha, const float* ssc,
                          float* out, const uint8_t* const* rec = nullptr) {
    simd<int32_t, 8> eidx = block_load<int32_t, 8>(idx);
    simd<float, 8> wj = block_load<float, 8>(wgt);
    float comb[RPT];
#pragma unroll
    for (int r = 0; r < RPT; ++r) comb[r] = 0.0f;

#pragma unroll 1
    for (int j = 0; j < TOPK; ++j) {
        const sycl::half* d_g = d_g0;
        const sycl::half* dmin_g = dmin_g0;
        const uint8_t* scales_g = scales_g0;
        const uint8_t* qh_g = qh_g0;
        const uint8_t* qs_g = qs_g0;
        int e = eidx[j];
        if constexpr (PTR) {
            const uint8_t* db = rec[j] + REC_DOWN;
            d_g = reinterpret_cast<const sycl::half*>(db + Q5_D);
            dmin_g = reinterpret_cast<const sycl::half*>(db + Q5_DMIN);
            scales_g = db + Q5_SC;
            qh_g = db + Q5_QH;
            qs_g = db + Q5_QS;
            e = 0;
        }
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

    simd<float, 32> sacc[RPT];
    {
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
    }
    const float s = ssc[0];
#pragma unroll
    for (int r = 0; r < RPT; ++r) {
        const float shd = detail::sum<float, float, 32>(sacc[r]);
        out[i0 + r] = comb[r] + s * shd;
    }
}

// K-M12: launch 3 runs one thread per (output element, row) unless LAIATH_Q4M_MOE_ROWS_L3SPLIT=0 (the r3 form: one
// thread per output element walking the rows). Both forms run the same per-row body, so both are bit-equal.
inline bool l3_split() {
    static const bool on = [] { const char* e = laiath_diag_getenv("LAIATH_Q4M_MOE_ROWS_L3SPLIT"); return !(e && e[0] == '0'); }();
    return on;
}

template <int M, bool PTR = false>
sycl::event launch3(sycl::queue& q, const sycl::half* d_g, const sycl::half* dmin_g, const uint8_t* scales_g,
                    const uint8_t* qh_g, const uint8_t* qs_g, const void* shd_s, const void* shd_v,
                    const int* idx, const float* wgt, const float* act, const float* sha, const float* ssc,
                    float* out, const uint8_t* const* rec = nullptr) {
    if (l3_split()) {
        // K-M12: one thread per (output element, row), rows of one element on adjacent threads; same body as the
        // loop below (bit-equal).
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>((size_t)HIDDEN * M), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                const int g = (int)id[0];
                const int i0 = g / M, r = g % M;
                l3_body<1, PTR>(i0, d_g, dmin_g, scales_g, qh_g, qs_g, shd_s, shd_v, idx + r * TOPK, wgt + r * TOPK,
                                act + (size_t)r * TOPK * FFN, sha + (size_t)r * FFN, ssc + r, out + (size_t)r * HIDDEN,
                                PTR ? rec + r * TOPK : nullptr);
            });
        });
    }
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(HIDDEN), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int i0 = (int)id[0];
#pragma unroll 1
            for (int r = 0; r < M; ++r)
                l3_body<1, PTR>(i0, d_g, dmin_g, scales_g, qh_g, qs_g, shd_s, shd_v, idx + r * TOPK, wgt + r * TOPK,
                                act + (size_t)r * TOPK * FFN, sha + (size_t)r * FFN, ssc + r, out + (size_t)r * HIDDEN,
                                PTR ? rec + r * TOPK : nullptr);
        });
    });
}

// Row-group form: the same one thread per (output i, row) over all m rows (L3 has no per-group state).
sycl::event launch3g(sycl::queue& q, int ng, int m, const sycl::half* d_g, const sycl::half* dmin_g, const uint8_t* scales_g,
                     const uint8_t* qh_g, const uint8_t* qs_g, const void* shd_s, const void* shd_v,
                     const int* idx, const float* wgt, const float* act, const float* sha, const float* ssc,
                     float* out) {
    (void)ng;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>((size_t)m * HIDDEN), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int i0 = (int)id[0] / m;
            const int r = (int)id[0] - i0 * m;
            l3_body<1>(i0, d_g, dmin_g, scales_g, qh_g, qs_g, shd_s, shd_v, idx + r * TOPK, wgt + r * TOPK,
                       act + (size_t)r * TOPK * FFN, sha + (size_t)r * FFN, ssc + r, out + (size_t)r * HIDDEN);
        });
    });
}

// ---- expert-offload pair (KD1): same launches, route / experts split at the top-8 ----
template <int M>
void route_all(sycl::queue& q, const float* x, const float* router_w, const void* sgs, const void* sgv,
               const void* sus, const void* suv, const float* gate_inp, float* logits, int* idx, float* wgt,
               float* sha, float* ssc) {
    if (g_launch_mask & 1) launch1<M>(q, x, router_w, sgs, sgv, sus, suv, gate_inp, logits, sha, ssc);
    launch_top8<M>(q, logits, idx, wgt);
}

template <int M>
void experts_all(sycl::queue& q, const float* x, const uint8_t* const* rec, const void* sds, const void* sdv,
                 float* out, const int* idx, const float* wgt, float* act, const float* sha, const float* ssc) {
    // Plane-base arguments are unused in record mode (every address comes from rec).
    if (g_launch_mask & 2) launch2<M, true>(q, nullptr, nullptr, x, nullptr, act, nullptr, nullptr, rec, idx);
    if (g_launch_mask & 4) launch3<M, true>(q, nullptr, nullptr, nullptr, nullptr, nullptr, sds, sdv, idx, wgt, act, sha, ssc, out, rec);
}

template <int M>
void launch_all(sycl::queue& q, const float* x, const float* router_w, const uint8_t* gate_exps, const uint8_t* up_exps,
                const sycl::half* dd, const sycl::half* ddm, const uint8_t* dsc, const uint8_t* dqh, const uint8_t* dqs,
                const void* sgs, const void* sgv, const void* sus, const void* suv, const void* sds, const void* sdv,
                const float* gate_inp, float* out, float* logits, int* idx, float* wgt, float* act, float* sha,
                float* ssc) {
    if (g_launch_mask & 1) launch1<M>(q, x, router_w, sgs, sgv, sus, suv, gate_inp, logits, sha, ssc);
    if (g_launch_mask & 2) launch2<M>(q, gate_exps, up_exps, x, logits, act, idx, wgt);
    if (g_launch_mask & 4) launch3<M>(q, dd, ddm, dsc, dqh, dqs, sds, sdv, idx, wgt, act, sha, ssc, out);
}

// m in GROUP + 1 .. M_MAX rows: ng = ceil(m / GROUP) row groups, the last of T = m - GROUP * (ng - 1) rows.
template <int T>
void launch_allg(sycl::queue& q, int ng, int m, const float* x, const float* router_w, const uint8_t* gate_exps,
                 const uint8_t* up_exps, const sycl::half* dd, const sycl::half* ddm, const uint8_t* dsc,
                 const uint8_t* dqh, const uint8_t* dqs,
                 const void* sgs, const void* sgv, const void* sus, const void* suv, const void* sds, const void* sdv,
                 const float* gate_inp, float* out, float* logits, int* idx, float* wgt, float* act, float* sha,
                 float* ssc) {
    if (g_launch_mask & 1) launch1n(q, m, x, router_w, sgs, sgv, sus, suv, gate_inp, logits, sha, ssc);
    if (g_launch_mask & 2) launch2g<T>(q, ng, gate_exps, up_exps, x, logits, act, idx, wgt);
    if (g_launch_mask & 4) launch3g(q, ng, m, dd, ddm, dsc, dqh, dqs, sds, sdv, idx, wgt, act, sha, ssc, out);
}






// ======== union-major path BEGIN (verify contract, 2 <= m <= 8) ========
// Row-position invariance (df2-g2fix): a verify row must give the same bits at ANY position of the batch, not only at
// its own index r, because a token verified at row k of one call is the row-0 token of the next call. The row loops
// are compile-time unrolled (sfor), and the ESIMD backend fuses a plain `x + y * z` into a mad in some unrolled row
// copies and not in others (seen: q4k shared-down sum, q5k / iq4 shared gate / up sums; B70, IGC 2.22.2), so row 0 and
// rows >= 1 differed in the low bits and the DFlash2 output depended on the verify width. Rule for this path:
// every multiply-add in per-row code (and in per-M code feeding it) is an explicit xe::fma with one fixed operand
// order (products that are not fused are separate values), so the backend has no fusion choice left. Checked by the
// ROWS-POS block of the kernel test (distinct routing per row, every position of m = 2..8).
namespace fm {
namespace xe = sycl::ext::intel::experimental::esimd;

constexpr int MP = 8;                     // row cap of this path
constexpr int T2 = 16;                    // ffn rows per launch-2 work-group (SIMD lanes)
constexpr int NT2 = FFN / T2;             // 32
constexpr int T3 = 64;                    // outputs per launch-3 work-group / combine tile
constexpr int NT3 = HIDDEN / T3;          // 32
constexpr size_t WS_P = 0;                                       // f32 P[MP][9][HIDDEN] (slot partials + shared down)
constexpr size_t WS_BYTES = (size_t)MP * 9 * HIDDEN * 4;
constexpr size_t WS_XP = WS_BYTES + (size_t)2 * MP * 256 * 4;   // after the launch-1 router partial logits:
                                                                // bf16(x) bits [HIDDEN / 16 segments][8 rows][16] (DPAS A)
constexpr size_t WS_XS = WS_XP + (size_t)HIDDEN * 8 * 2;          // f32 [HIDDEN / 32 groups][8 rows] group sums of bf16(x)
constexpr size_t WS_ALLOC = WS_XS + (size_t)(HIDDEN / 32) * 8 * 4;

template <int B, int E, typename F> ESIMD_INLINE void sfor(F&& f) {
    if constexpr (B < E) {
        f(std::integral_constant<int, B>{});
        sfor<B + 1, E>(f);
    }
}

ESIMD_INLINE simd<float, 16> h16(const void* base, simd<uint32_t, 16> boff) {
    simd<uint16_t, 16> v = gather<uint16_t, 16>((const uint16_t*)base, boff);
    simd<sycl::half, 16> hv = v.template bit_cast_view<sycl::half>();
    return convert<float>(hv);
}
// NV consecutive dwords per lane, result [dword v][lane].
template <int NV> ESIMD_INLINE simd<uint32_t, NV * 16> gv(const void* base, simd<uint32_t, 16> boff) {
    return xe::lsc_gather<uint32_t, NV, xe::lsc_data_size::u32, xe::cache_hint::cached, xe::cache_hint::cached, 16,
                          uint32_t>((const uint32_t*)base, boff);
}
ESIMD_INLINE simd<uint32_t, 128> g8(const void* base, simd<uint32_t, 16> boff) { return gv<8>(base, boff); }
// K-quant 6-bit scale / min of sub-block S from the 12 scale bytes (w0 = bytes 0..3, w1 = 4..7, w2 = 8..11).
template <int S> ESIMD_INLINE void kq_scale(simd<uint32_t, 16> w0, simd<uint32_t, 16> w1, simd<uint32_t, 16> w2,
                                            simd<float, 16>& sc, simd<float, 16>& mn) {
    if constexpr (S < 4) {
        sc = convert<float>((w0 >> (8 * S)) & 63u);
        mn = convert<float>((w1 >> (8 * S)) & 63u);
    } else {
        constexpr int J = S - 4;
        sc = convert<float>(((w2 >> (8 * J)) & 15u) | (((w0 >> (8 * J + 6)) & 3u) << 4));
        mn = convert<float>(((w2 >> (8 * J + 4)) & 15u) | (((w1 >> (8 * J + 6)) & 3u) << 4));
    }
}

// Pair p = (row p / 8, slot p % 8) of the call's idx: expert e; false when an earlier pair (row-major) holds e (that
// pair's work-group owns e). cslot[r] = bit mask of the slots of row r holding e (0: row r does not hold e).
template <int M>
ESIMD_INLINE bool pair_owner(const int* idx, int p, int& e, uint32_t* cslot) {
    simd<int32_t, M * TOPK> ids;
#pragma unroll
    for (int r = 0; r < M; ++r) ids.template select<TOPK, 1>(r * TOPK) = block_load<int32_t, TOPK>(idx + r * TOPK);
    e = ids[p];
    simd<int32_t, M * TOPK> iota(0, 1);
    simd_mask<M * TOPK> hit = (ids == e) & (iota < p);
    if (hit.any()) return false;
#pragma unroll
    for (int r = 0; r < M; ++r) {
        simd<int32_t, TOPK> row = ids.template select<TOPK, 1>(r * TOPK);
        simd_mask<TOPK> eq = row == e;
        cslot[r] = pack_mask(eq);
    }
    return true;
}

// Byte values (4 per dword, qv[i] = values of k = 4 i + byte, SIMD over 16 weight rows) -> float [k][lane].
template <bool SIGNED> ESIMD_INLINE simd<float, 512> bytes_f(simd<uint32_t, 128> qv) {
    simd<float, 512> qf;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        simd<uint32_t, 16> d = qv.template select<16, 1>(i * 16);
        if constexpr (SIGNED) {
            simd<int8_t, 64> bv = d.template bit_cast_view<int8_t>();
#pragma unroll
            for (int bb = 0; bb < 4; ++bb) qf.template select<16, 1>((4 * i + bb) * 16) = convert<float>(simd<int8_t, 16>(bv.template select<16, 4>(bb)));
        } else {
            simd<uint8_t, 64> bv = d.template bit_cast_view<uint8_t>();
#pragma unroll
            for (int bb = 0; bb < 4; ++bb) qf.template select<16, 1>((4 * i + bb) * 16) = convert<float>(simd<uint8_t, 16>(bv.template select<16, 4>(bb)));
        }
    }
    return qf;
}

// One 32-sub-block (affine K-quant: w = dsc q - dmn) applied to every covered row:
// acc[r] += dsc * sum_k q_k x[r][k] - dmn * sum_k x[r][k]. xc = x values of every row (r * XW), OFF = sub-block offset.
// Same expression for every row and every m.
template <int M, int OFF, int XW>
ESIMD_INLINE void sub_apply(simd<uint32_t, 128> qv, simd<float, 16> dsc, simd<float, 16> dmn, uint32_t cov,
                            simd<float, M * 16>& acc, simd<float, M * XW>& xc) {
    simd<float, 512> qf = bytes_f<false>(qv);
    sfor<0, M>([&](auto R) {
        constexpr int r = decltype(R)::value;
        if ((cov >> r) & 1u) {
            simd<float, 32> xv = xc.template select<32, 1>(r * XW + OFF);
            simd<float, 16> s = qf.template select<16, 1>(0) * xv[0];
#pragma unroll
            for (int k = 1; k < 32; ++k) s = xe::fma(simd<float, 16>(qf.template select<16, 1>(k * 16)), simd<float, 16>((float)xv[k]), s);
            const float xs = detail::sum<float, float, 32>(xv);
            simd<float, 16> a = acc.template select<16, 1>(r * 16);
            const simd<float, 16> t = dmn * xs;
            acc.template select<16, 1>(r * 16) = a + xe::fma(s, dsc, -t);   // explicit fma: see the fm header (row-position invariance)
        }
    });
}

// Shared expert down (Q8_0 [HIDDEN][FFN] int8 + [HIDDEN][16] half scales) for all M rows -> P[r][8][i]. Work-group
// = 64 outputs (tile t); 16 threads: lid = 4 st + kq, 16 outputs x K quarter kq; fixed-order SLM reduce over kq.
template <int M>
ESIMD_INLINE void shdown_fm(int t, int lid, const void* shd_s, const void* shd_v, const float* sha, float* P) {
    const int st = lid >> 2, kq = lid & 3;
    const int i0 = t * T3 + st * 16;
    const int k0 = kq * 128;
    const simd<uint32_t, 16> lane(0, 1);
    simd<float, M * 16> acc = 0.0f;
    const simd<uint32_t, 16> vrow = (lane + (uint32_t)i0) * (uint32_t)FFN + (uint32_t)k0;
    const simd<uint32_t, 16> srow = ((lane + (uint32_t)i0) * 16u + (uint32_t)(kq * 4)) * 2u;
    simd<uint32_t, 128> dqa[4];
    simd<float, 16> dsca[4];
#pragma unroll
    for (int sb = 0; sb < 4; ++sb) { dqa[sb] = g8(shd_v, vrow + (uint32_t)(sb * 32)); dsca[sb] = h16(shd_s, srow + (uint32_t)(sb * 2)); }
    sfor<0, 4>([&](auto S) {
        constexpr int sb = decltype(S)::value;
        simd<float, M * 32> xs;
#pragma unroll
        for (int r = 0; r < M; ++r)
            xs.template select<32, 1>(r * 32) = block_load<float, 32>(sha + (size_t)r * FFN + k0 + sb * 32, properties{alignment<16>});
        simd<float, 512> qf = bytes_f<true>(dqa[sb]);
        sfor<0, M>([&](auto R) {
            constexpr int r = decltype(R)::value;
            simd<float, 32> xv = xs.template select<32, 1>(r * 32);
            simd<float, 16> a = qf.template select<16, 1>(0) * xv[0];
#pragma unroll
            for (int k = 1; k < 32; ++k) a = xe::fma(simd<float, 16>(qf.template select<16, 1>(k * 16)), simd<float, 16>((float)xv[k]), a);
            acc.template select<16, 1>(r * 16) = xe::fma(a, dsca[sb], simd<float, 16>(acc.template select<16, 1>(r * 16)));
        });
    });
    sfor<0, M>([&](auto R) {
        constexpr int r = decltype(R)::value;
        slm_block_store<float, 16>((uint32_t)((lid * M + r) * 64), acc.template select<16, 1>(r * 16));
    });
    barrier();
    if (kq == 0) {
        sfor<0, M>([&](auto R) {
            constexpr int r = decltype(R)::value;
            simd<float, 16> v = slm_block_load<float, 16>((uint32_t)((lid * M + r) * 64));
#pragma unroll
            for (int k = 1; k < 4; ++k) v = v + slm_block_load<float, 16>((uint32_t)(((lid + k) * M + r) * 64));
            block_store<float, 16>(P + ((size_t)r * 9 + 8) * HIDDEN + i0, v);
        });
    }
}

// Launch-2 epilogue: fixed-order SLM reduce of the 16 thread partials (thread lid = 2 b + mat: block b, gate / up),
// swiglu, act[r][slot] for every slot of row r holding the expert. SLM partial layout [lid][r][16 lanes].
template <int M>
ESIMD_INLINE void l2_epilogue(int lid, int n0, uint32_t cov, const uint32_t* cslot, simd<float, M * 16>& acc, float* act) {
    sfor<0, M>([&](auto R) {
        constexpr int r = decltype(R)::value;
        if ((cov >> r) & 1u) slm_block_store<float, 16>((uint32_t)((lid * M + r) * 64), acc.template select<16, 1>(r * 16));
    });
    barrier();
    sfor<0, M>([&](auto R) {
        constexpr int r = decltype(R)::value;
        if (lid == r && ((cov >> r) & 1u)) {
            simd<float, 16> g = slm_block_load<float, 16>((uint32_t)((0 * M + r) * 64));
            simd<float, 16> u = slm_block_load<float, 16>((uint32_t)((1 * M + r) * 64));
#pragma unroll
            for (int bb = 1; bb < 8; ++bb) {
                g = g + slm_block_load<float, 16>((uint32_t)(((2 * bb) * M + r) * 64));
                u = u + slm_block_load<float, 16>((uint32_t)(((2 * bb + 1) * M + r) * 64));
            }
            simd<float, 16> v = (g / (1.0f + exp(-g))) * u;
            float* actr = act + (size_t)r * TOPK * FFN + n0;
#pragma unroll 1
            for (uint32_t sl = cslot[r]; sl != 0u; sl &= sl - 1u)
                block_store<float, 16>(actr + (size_t)__builtin_ctz(sl) * FFN, v);
        }
    });
}

// Launch-3 epilogue: fixed-order SLM reduce over the 4 K quarters (lid = 4 st + kq) -> P[r][slot][i] for every slot.
template <int M>
ESIMD_INLINE void l3_epilogue(int lid, int i0, uint32_t cov, const uint32_t* cslot, simd<float, M * 16>& acc, float* P) {
    const int kq = lid & 3;
    sfor<0, M>([&](auto R) {
        constexpr int r = decltype(R)::value;
        if ((cov >> r) & 1u) slm_block_store<float, 16>((uint32_t)((lid * M + r) * 64), acc.template select<16, 1>(r * 16));
    });
    barrier();
    if (kq == 0) {
        sfor<0, M>([&](auto R) {
            constexpr int r = decltype(R)::value;
            if ((cov >> r) & 1u) {
                simd<float, 16> v = slm_block_load<float, 16>((uint32_t)((lid * M + r) * 64));
#pragma unroll
                for (int k = 1; k < 4; ++k) v = v + slm_block_load<float, 16>((uint32_t)(((lid + k) * M + r) * 64));
#pragma unroll 1
                for (uint32_t sl = cslot[r]; sl != 0u; sl &= sl - 1u)
                    block_store<float, 16>(P + ((size_t)r * 9 + __builtin_ctz(sl)) * HIDDEN + i0, v);
            }
        });
    }
}

// Launch 4: out[r][i] = (sum_j wgt[r][j] P[r][j][i], j ascending) + ssc[r] P[r][8][i]. Thread = (row r, 16 outputs).
inline sycl::event launch4_fm(sycl::queue& q, int m, const float* wgt, const float* ssc, float* out, uint8_t* ws) {
    const float* P = (const float*)(ws + WS_P);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)m * (HIDDEN / 16), 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int g = (int)it.get_global_id(0);
            const int r = g / (HIDDEN / 16), ic = (g % (HIDDEN / 16)) * 16;
            simd<float, 8> wj = block_load<float, 8>(wgt + r * TOPK);
            simd<float, 16> comb = (float)wj[0] * block_load<float, 16>(P + ((size_t)r * 9 + 0) * HIDDEN + ic);
#pragma unroll
            for (int j = 1; j < TOPK; ++j) comb = comb + (float)wj[j] * block_load<float, 16>(P + ((size_t)r * 9 + j) * HIDDEN + ic);
            simd<float, 16> ps = block_load<float, 16>(P + ((size_t)r * 9 + 8) * HIDDEN + ic);
            block_store<float, 16>(out + (size_t)r * HIDDEN + ic, comb + ps * ssc[r]);
        });
    });
}

// The path's own workspace (P), one device allocation per (context, device), zeroed once.
inline uint8_t* ws_buf(sycl::queue& q) {
    static std::mutex mu;
    static uint8_t* g = nullptr;
    static sycl::context* gc = nullptr;
    static sycl::device* gdv = nullptr;
    std::lock_guard<std::mutex> lk(mu);
    if (gc && (q.get_context() != *gc || q.get_device() != *gdv)) {
        delete gc; delete gdv;
        g = nullptr; gc = nullptr; gdv = nullptr;
    }
    if (!g) {
        uint8_t* p = sycl::malloc_device<uint8_t>(WS_ALLOC, q);
        if (!p) return nullptr;
        q.memset(p, 0, WS_ALLOC).wait();
        g = p;
        gc = new sycl::context(q.get_context());
        gdv = new sycl::device(q.get_device());
    }
    return g;
}
// ---------------- launch 1, union-major path form (L1fm) ----------------
// Router logits + top-8 / softmax, shared-expert gate/up (Q8_0) -> sha, shared gate -> ssc, xr (bf16(x), XB only) for
// all M rows in ONE pass over the weights. Work-group = 16 threads; a thread owns a K slice and 16 weight rows (SIMD
// lanes, lane gathers), the M rows' x are scalar operands: every weight is read and converted once for all rows.
//   grp < 16 KH: router WG (expert group grp % 16 = experts 16 g .. 16 g + 15, K part grp / 16 of KH);
//   next 32: shared WG (ffn rows 16 s .. 16 s + 15); last: ssc / xr WG.
// Partial dots are reduced over the 16 K slices in fixed order (SLM). The router WGs take a ticket ctr[0]; the last of
// the 16 KH runs the top-8 + softmax of every row (thread r = row r) and resets ctr[0] to 0 (no inter-WG waiting).
// Every row runs the same expressions for every M (row loops compile-time unrolled), so row r is m-invariant.
constexpr int L1_NS = FFN / 16;                                 // 32 shared WGs
constexpr int L1T = 32;                                         // threads per launch-1 WG (K slices)
constexpr uint32_t L1_FLAG = L1T * MP * 2 * 64;                 // SLM ticket-result word
constexpr size_t WS_LG = WS_BYTES;                              // f32 [KH][MP][NEXP] router partial logits (KH > 1)

// Explicit tree reductions (depth 8) for the serial top-8 head.
template <typename T, int N> ESIMD_INLINE T tree_max(simd<T, N> v) {
    if constexpr (N == 1) return v[0];
    else return tree_max<T, N / 2>(max(simd<T, N / 2>(v.template select<N / 2, 1>(0)), simd<T, N / 2>(v.template select<N / 2, 1>(N / 2))));
}
template <typename T, int N> ESIMD_INLINE T tree_min(simd<T, N> v) {
    if constexpr (N == 1) return v[0];
    else return tree_min<T, N / 2>(min(simd<T, N / 2>(v.template select<N / 2, 1>(0)), simd<T, N / 2>(v.template select<N / 2, 1>(N / 2))));
}
ESIMD_INLINE void top8_row(int r, simd<float, 256> v, int* idx_out, float* wgt_out) {
    const float ninf = -std::numeric_limits<float>::infinity();
    v.merge(simd<float, 256>(ninf), !(v > ninf));
    simd<uint32_t, 256> iota;
#pragma unroll
    for (int u = 0; u < 256; u += 16) iota.template select<16, 1>(u) = simd<uint32_t, 16>(0, 1) + (uint32_t)u;
    simd<float, 8> sv;
    simd<int32_t, 8> si;
#pragma unroll
    for (int j = 0; j < TOPK; ++j) {
        const float mx = tree_max<float, 256>(v);
        simd<uint32_t, 256> cand = 0x7fffffffu;
        cand.merge(iota, v == mx);
        const uint32_t mi_raw = tree_min<uint32_t, 256>(cand);
        const uint32_t mi = (mi_raw < (uint32_t)NEXP) ? mi_raw : 0u;
        sv[j] = mx; si[j] = (int32_t)mi;
        v.merge(simd<float, 256>(ninf), iota == mi);
    }
    const float smax = sv[0];
    simd<float, 8> ex = exp(sv - smax);
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < TOPK; ++j) sum += ex[j];
    simd<float, 8> wv = ex * (1.0f / sum);
    block_store<int32_t, 8>(idx_out + r * TOPK, si);
    block_store<float, 8>(wgt_out + r * TOPK, wv);
}

template <bool XB> ESIMD_INLINE simd<float, 32> xload32(const float* p) {
    simd<float, 32> v = block_load<float, 32>(p, properties{alignment<16>});
    if constexpr (XB) {
        simd<uint32_t, 32> u = v.template bit_cast_view<uint32_t>();
        simd<uint32_t, 32> rr = (u + (((u >> 16) & 1u) + 0x7fffu)) & 0xffff0000u;
        simd_mask<32> isnan = (u & 0x7fffffffu) > 0x7f800000u;
        rr.merge(u, isnan);
        v = rr.template bit_cast_view<float>();
    }
    return v;
}

// RT = uint16_t (bf16 router) or float (f32 router); KH = K parts of the router (K slice per thread = 2048 / (16 KH)).
template <int M, typename RT, bool XB, int KH>
ESIMD_INLINE void l1fm_body(int grp, int lid, const float* x, const RT* router, const void* sg_s, const void* sg_v,
                            const void* su_s, const void* su_v, const float* gate_inp, float* logits, int* idx,
                            float* wgt, float* sha, float* ssc, float* xr, uint32_t* ctr, float* lgp, uint16_t* xp,
                            float* xsum) {
    constexpr int NRG = 16 * KH;
    const simd<uint32_t, 16> lane(0, 1);
    if (grp < NRG) {
        const int eg = grp % 16, h = grp / 16;
        constexpr int KW = HIDDEN / (L1T * KH);                  // K slice per thread
        const int k0 = h * (HIDDEN / KH) + lid * KW;
        const simd<uint32_t, 16> roff = ((lane + (uint32_t)(eg * 16)) * (uint32_t)HIDDEN + (uint32_t)k0) * (uint32_t)sizeof(RT);
        simd<float, M * 16> acc = 0.0f;
        sfor<0, KW / 32>([&](auto C) {
            constexpr int c = decltype(C)::value;
            simd<float, 512> wf;                                 // [k][lane]
            if constexpr (sizeof(RT) == 2) {
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    simd<uint32_t, 128> d = g8(router, roff + (uint32_t)(c * 64 + g * 32));
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        simd<uint32_t, 16> di = d.template select<16, 1>(i * 16);
                        simd<uint32_t, 16> lo = di << 16, hi = di & 0xffff0000u;
                        wf.template select<16, 1>((g * 16 + 2 * i) * 16) = lo.template bit_cast_view<float>();
                        wf.template select<16, 1>((g * 16 + 2 * i + 1) * 16) = hi.template bit_cast_view<float>();
                    }
                }
            } else {
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    simd<uint32_t, 128> d = g8(router, roff + (uint32_t)(c * 128 + g * 32));
                    wf.template select<128, 1>(g * 128) = d.template bit_cast_view<float>();
                }
            }
            sfor<0, M>([&](auto R) {
                constexpr int r = decltype(R)::value;
                simd<float, 32> xv = xload32<XB>(x + (size_t)r * HIDDEN + k0 + c * 32);
                simd<float, 16> a = acc.template select<16, 1>(r * 16);
#pragma unroll
                for (int k = 0; k < 32; ++k) a = xe::fma(simd<float, 16>(wf.template select<16, 1>(k * 16)), simd<float, 16>((float)xv[k]), a);
                acc.template select<16, 1>(r * 16) = a;
            });
        });
        sfor<0, M>([&](auto R) {
            constexpr int r = decltype(R)::value;
            slm_block_store<float, 16>((uint32_t)((lid * M + r) * 64), acc.template select<16, 1>(r * 16));
        });
        barrier();
        if (lid < M) {
            simd<float, 16> v = slm_block_load<float, 16>((uint32_t)((0 * M + lid) * 64));
#pragma unroll
            for (int k = 1; k < L1T; ++k) v = v + slm_block_load<float, 16>((uint32_t)((k * M + lid) * 64));
            // KH is a template constant: pick the destination at compile time (no constant-false branch).
            float* dst;
            if constexpr (KH == 1) dst = logits + (size_t)lid * NEXP;
            else dst = lgp + ((size_t)h * MP + lid) * NEXP;
            block_store<float, 16>(dst + eg * 16, v);
            fence<memory_kind::global, fence_flush_op::evict, fence_scope::gpu>();
        }
        barrier();
        if (lid == 0) {
            simd<uint32_t, 1> tk = atomic_update<atomic_op::inc, uint32_t, 1>(ctr, simd<uint32_t, 1>(0), simd_mask<1>(1));
            slm_block_store<uint32_t, 4>(L1_FLAG, simd<uint32_t, 4>(tk[0] == (uint32_t)(NRG - 1) ? 1u : 0u));
        }
        barrier();
        const uint32_t last = slm_block_load<uint32_t, 4>(L1_FLAG)[0];
        if (last && lid < M) {
            fence<memory_kind::global, fence_flush_op::invalidate, fence_scope::gpu>();
            const float* src;
            if constexpr (KH == 1) src = logits + (size_t)lid * NEXP;
            else src = lgp + (size_t)lid * NEXP;
            simd<float, 256> lv;
#pragma unroll
            for (int u = 0; u < NEXP; u += 64) {
                simd<float, 64> s = block_load<float, 64>(src + u,
                    properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
                if constexpr (KH > 1) {
#pragma unroll
                    for (int hh = 1; hh < KH; ++hh)
                        s = s + block_load<float, 64>(lgp + ((size_t)hh * MP + lid) * NEXP + u,
                            properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
                }
                if constexpr (KH > 1) block_store<float, 64>(logits + (size_t)lid * NEXP + u, s);
                lv.template select<64, 1>(u) = s;
            }
            top8_row(lid, lv, idx, wgt);
            if (lid == 0)
                atomic_update<atomic_op::store, uint32_t, 1>(ctr, simd<uint32_t, 1>(0), simd<uint32_t, 1>(0), simd_mask<1>(1));
        }
        return;
    }
    grp -= NRG;
    if (grp < L1_NS) {
        const int n0 = grp * 16;
        const int k0 = lid * 64;
        const simd<uint32_t, 16> vrow = (lane + (uint32_t)n0) * (uint32_t)HIDDEN + (uint32_t)k0;
        const simd<uint32_t, 16> srow = ((lane + (uint32_t)n0) * 64u + (uint32_t)(k0 / 32)) * 2u;
        simd<float, M * 16> ag = 0.0f, au = 0.0f;
        simd<uint32_t, 128> gq[2], uq[2];
        simd<float, 16> gs[2], us[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            gq[j] = g8(sg_v, vrow + (uint32_t)(j * 32)); uq[j] = g8(su_v, vrow + (uint32_t)(j * 32));
            gs[j] = h16(sg_s, srow + (uint32_t)(j * 2)); us[j] = h16(su_s, srow + (uint32_t)(j * 2));
        }
        sfor<0, 2>([&](auto J) {
            constexpr int j = decltype(J)::value;
            simd<float, M * 32> xs;
            sfor<0, M>([&](auto R) {
                constexpr int r = decltype(R)::value;
                xs.template select<32, 1>(r * 32) = xload32<XB>(x + (size_t)r * HIDDEN + k0 + j * 32);
            });
#pragma unroll
            for (int mat = 0; mat < 2; ++mat) {
                simd<float, 512> qf = bytes_f<true>(mat ? uq[j] : gq[j]);
                sfor<0, M>([&](auto R) {
                    constexpr int r = decltype(R)::value;
                    simd<float, 32> xv = xs.template select<32, 1>(r * 32);
                    simd<float, 16> s = qf.template select<16, 1>(0) * xv[0];
#pragma unroll
                    for (int k = 1; k < 32; ++k) s = xe::fma(simd<float, 16>(qf.template select<16, 1>(k * 16)), simd<float, 16>((float)xv[k]), s);
                    if (mat) au.template select<16, 1>(r * 16) = xe::fma(s, us[j], simd<float, 16>(au.template select<16, 1>(r * 16)));
                    else     ag.template select<16, 1>(r * 16) = xe::fma(s, gs[j], simd<float, 16>(ag.template select<16, 1>(r * 16)));
                });
            }
        });
        sfor<0, M>([&](auto R) {
            constexpr int r = decltype(R)::value;
            slm_block_store<float, 16>((uint32_t)(((lid * M + r) * 2 + 0) * 64), ag.template select<16, 1>(r * 16));
            slm_block_store<float, 16>((uint32_t)(((lid * M + r) * 2 + 1) * 64), au.template select<16, 1>(r * 16));
        });
        barrier();
        if (lid < M) {
            simd<float, 16> g = slm_block_load<float, 16>((uint32_t)(((0 * M + lid) * 2 + 0) * 64));
            simd<float, 16> u = slm_block_load<float, 16>((uint32_t)(((0 * M + lid) * 2 + 1) * 64));
#pragma unroll
            for (int k = 1; k < L1T; ++k) {
                g = g + slm_block_load<float, 16>((uint32_t)(((k * M + lid) * 2 + 0) * 64));
                u = u + slm_block_load<float, 16>((uint32_t)(((k * M + lid) * 2 + 1) * 64));
            }
            block_store<float, 16>(sha + (size_t)lid * FFN + n0, (g / (1.0f + exp(-g))) * u);
        }
        return;
    }
    // ssc / xr work-group: thread lid = K slice of 64 for every row.
    const int k0 = lid * 64;
    simd<float, 64> gi = block_load<float, 64>(gate_inp + k0, properties{alignment<16>});
    sfor<0, M>([&](auto R) {
        constexpr int r = decltype(R)::value;
        simd<float, 64> xv;
#pragma unroll
        for (int c = 0; c < 2; ++c) xv.template select<32, 1>(c * 32) = xload32<XB>(x + (size_t)r * HIDDEN + k0 + c * 32);
        if constexpr (XB) {
            block_store<float, 64>(xr + (size_t)r * HIDDEN + k0, xv);
            // DPAS A operand of the launch-2 DPAS form: bf16(x) bits of every 32-group stored [evens][odds] as
            // segments xp[seg][row][16], and the f32 sum of the group xsum[g][row] (fixed order).
            simd<uint32_t, 64> ub = xv.template bit_cast_view<uint32_t>();
            simd<uint16_t, 64> hb = ub >> 16;
#pragma unroll
            for (int h2 = 0; h2 < 2; ++h2) {
                const int g = k0 / 32 + h2;
                block_store<uint16_t, 16>(xp + ((size_t)(2 * g) * 8 + r) * 16, simd<uint16_t, 16>(hb.template select<16, 2>(h2 * 32)));
                block_store<uint16_t, 16>(xp + ((size_t)(2 * g + 1) * 8 + r) * 16, simd<uint16_t, 16>(hb.template select<16, 2>(h2 * 32 + 1)));
                xsum[(size_t)g * 8 + r] = detail::sum<float, float, 32>(simd<float, 32>(xv.template select<32, 1>(h2 * 32)));
            }
        }
        const simd<float, 32> ph = simd<float, 32>(gi.template select<32, 1>(32)) * simd<float, 32>(xv.template select<32, 1>(32));
        simd<float, 16> p = detail::sum<float, float, 32>(xe::fma(simd<float, 32>(gi.template select<32, 1>(0)), simd<float, 32>(xv.template select<32, 1>(0)), ph));
        slm_block_store<float, 16>((uint32_t)((lid * M + r) * 64), p);
    });
    barrier();
    if (lid < M) {
        float v = slm_block_load<float, 16>((uint32_t)((0 * M + lid) * 64))[0];
#pragma unroll
        for (int k = 1; k < L1T; ++k) v = v + slm_block_load<float, 16>((uint32_t)((k * M + lid) * 64))[0];
        simd<float, 8> t(-v);
        simd<float, 8> ev = exp(t);
        ssc[lid] = 1.0f / (1.0f + ev[0]);
    }
}

template <int M, typename RT, bool XB, int KH>
sycl::event launch1fm(sycl::queue& q, const float* x, const RT* router, const void* sg_s, const void* sg_v, const void* su_s,
                      const void* su_v, const float* gate_inp, float* logits, int* idx, float* wgt, float* sha, float* ssc,
                      float* xr, uint32_t* ctr, uint8_t* ws) {
    float* lgp = (float*)(ws + WS_LG);
    uint16_t* xp = (uint16_t*)(ws + WS_XP);
    float* xsum = (float*)(ws + WS_XS);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)(16 * KH + L1_NS + 1) * L1T, L1T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<L1_FLAG + 64>();
            l1fm_body<M, RT, XB, KH>((int)it.get_group(0), (int)it.get_local_id(0), x, router, sg_s, sg_v, su_s, su_v, gate_inp,
                                     logits, idx, wgt, sha, ssc, xr, ctr, lgp, xp, xsum);
        });
    });
}
// ---------------- launch 2: routed gate/up (IQ4_XS, raw 136 B blocks), union-major ----------------
// Work-group grp < NT3: shared-expert down tile grp. Else (pair p, tile nt of 16 ffn rows): only the owner pair of
// expert e runs; 16 threads = 8 IQ4_XS blocks x {gate, up}. A thread gathers its 16 rows' block (header 8 B + qs 128 B
// per lane), looks every 4-bit code up ONCE in the non-linear table (register-indirect select) and applies it to every
// covered row: per 32-sub-block acc[r] += d (ls - 32) * sum_k kv[q_k] x[r][k]. x is the f32 row (the model's IQ4_XS
// layers do not round x).
// Code lookup through an SLM pair table: entry (byte value v, lane L) at dword v * 16 + L holds
// kv[v & 15] (low int16) | kv[v >> 4] (high int16), replicated per lane so a 16-lane gather is bank-conflict free.
constexpr uint32_t KV_TBO = 16 * MP * 64;                 // after the launch-2 reduce area
constexpr uint32_t KV_TBYTES = 256 * 16 * 4;
// q4m-dec-H ALU decode of IQ4_XS codes (hybrid with the SLM LUT, KO gemv-mx-quant/mxfp4 "DQ=3 hybrid": part of the
// bytes of every dword decoded on the ALU pipes, the rest by slm_gather, so the lookup-rate bound is shared):
// kv[q] = rnde(P4(q)), P4 = the degree-4 least-squares fit of the 16 grid values (max |P4(q) - kv[q]| = 0.476 < 0.5,
// Horner with explicit fma; exhaustively checked for q = 0..15). Exact integer floats = the LUT values bit for bit.
ESIMD_INLINE simd<float, 16> h_kv_alu(simd<uint16_t, 16> q) {
    const simd<float, 16> f = convert<float>(q);
    simd<float, 16> p = xe::fma(f, simd<float, 16>(0.0013247202150523663f), simd<float, 16>(0.04121682420372963f));
    p = xe::fma(p, f, simd<float, 16>(-1.5001835823059082f));
    p = xe::fma(p, f, simd<float, 16>(24.74324607849121f));
    p = xe::fma(p, f, simd<float, 16>(-127.0436019897461f));
    return rnde<float>(p);
}
ESIMD_INLINE void kv_table_fill(int lid) {
    constexpr int16_t kvt[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int v = lid * 16 + i;
        const uint32_t ent = (uint32_t)(uint16_t)kvt[v & 15] | ((uint32_t)(uint16_t)kvt[v >> 4] << 16);
        slm_block_store<uint32_t, 16>(KV_TBO + (uint32_t)v * 64u, simd<uint32_t, 16>(ent));
    }
}

template <int M, int HY = 0>
ESIMD_INLINE void l2_fm(int grp, int lid, const uint8_t* gate, const uint8_t* up, const float* x, const int* idx, float* act,
                        const void* shd_s, const void* shd_v, const float* sha, float* P, int nsh) {
    if (grp < nsh) { shdown_fm<M>(grp, lid, shd_s, shd_v, sha, P); return; }
    grp -= nsh;
    const int p = grp / NT2, nt = grp % NT2;
    int e;
    uint32_t cslot[M];
    if (!pair_owner<M>(idx, p, e, cslot)) return;          // uniform per work-group
    uint32_t cov = 0;
#pragma unroll
    for (int r = 0; r < M; ++r) cov |= (cslot[r] != 0u ? 1u : 0u) << r;
    const int mat = lid & 1, b = lid >> 1;
    const uint8_t* wbase = mat ? up : gate;
    const int n0 = nt * T2;
    const simd<uint32_t, 16> lane(0, 1);
    const simd<uint32_t, 16> boff = (((uint32_t)e * FFN + (uint32_t)n0 + lane) * 8u + (uint32_t)b) * 136u;
    simd<uint32_t, 32> hd = gv<2>(wbase, boff);
    simd<uint32_t, 128> q[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) q[c] = g8(wbase, boff + (uint32_t)(8 + c * 32));
    const simd<uint32_t, 16> h0 = hd.template select<16, 1>(0), h1 = hd.template select<16, 1>(16);
    simd<uint16_t, 16> dh = h0 & 0xffffu;
    simd<float, 16> d = convert<float>(dh.template bit_cast_view<sycl::half>().read());
    const simd<uint32_t, 16> sh = h0 >> 16;
    kv_table_fill(lid);
    barrier();
    const simd<uint32_t, 16> lane4 = lane * 4u + KV_TBO;
    simd<float, M * 16> acc = 0.0f;
    sfor<0, 8>([&](auto IB) {
        constexpr int ib = decltype(IB)::value;
        const simd<uint32_t, 16> ls = ((h1 >> (8 * (ib >> 1) + 4 * (ib & 1))) & 15u) | (((sh >> (2 * ib)) & 3u) << 4);
        const simd<float, 16> dl = d * convert<float>(simd<int32_t, 16>(ls) - 32);
        simd<float, M * 32> xc;
        sfor<0, M>([&](auto R) {
            constexpr int r = decltype(R)::value;
            if ((cov >> r) & 1u)
                xc.template select<32, 1>(r * 32) = block_load<float, 32>(x + (size_t)r * HIDDEN + b * 256 + ib * 32, properties{alignment<16>});
        });
        // codes of this sub-block: qs bytes ib*16 .. ib*16+15 = dwords (ib % 2) * 4 .. + 3 of gather ib / 2
        simd<float, 512> wf;                                 // [k][lane]
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            simd<uint32_t, 16> dw = q[ib >> 1].template select<16, 1>(((ib & 1) * 4 + i) * 16);
            simd<uint8_t, 64> by = dw.template bit_cast_view<uint8_t>();
            // bb is a compile-time index so the decode choice is resolved per instantiation (HY = 0 has no ALU bytes)
            sfor<0, 4>([&](auto BB) {
                constexpr int bb = decltype(BB)::value;
                const int j = 4 * i + bb;                    // byte j: low nibble -> k = j, high -> k = 16 + j
                if constexpr (bb >= 4 - HY) {                // q4m-dec-H hybrid: ALU decode (same float values)
                    simd<uint16_t, 16> bw = by.template select<16, 4>(bb);
                    wf.template select<16, 1>(j * 16) = h_kv_alu(bw & (uint16_t)15);
                    wf.template select<16, 1>((16 + j) * 16) = h_kv_alu(bw >> 4);
                } else {
                simd<uint32_t, 16> off = simd<uint32_t, 16>(by.template select<16, 4>(bb)) * 64u + lane4;
                simd<uint32_t, 16> pr = slm_gather<uint32_t, 16>(off);
                simd<int16_t, 32> pv = pr.template bit_cast_view<int16_t>();
                wf.template select<16, 1>(j * 16) = convert<float>(simd<int16_t, 16>(pv.template select<16, 2>(0)));
                wf.template select<16, 1>((16 + j) * 16) = convert<float>(simd<int16_t, 16>(pv.template select<16, 2>(1)));
                }
            });
        }
        sfor<0, M>([&](auto R) {
            constexpr int r = decltype(R)::value;
            if ((cov >> r) & 1u) {
                simd<float, 32> xv = xc.template select<32, 1>(r * 32);
                simd<float, 16> s = wf.template select<16, 1>(0) * xv[0];
#pragma unroll
                for (int k = 1; k < 32; ++k) s = xe::fma(simd<float, 16>(wf.template select<16, 1>(k * 16)), simd<float, 16>((float)xv[k]), s);
                simd<float, 16> a = acc.template select<16, 1>(r * 16);
                acc.template select<16, 1>(r * 16) = xe::fma(s, dl, a);
            }
        });
    });
    l2_epilogue<M>(lid, n0, cov, cslot, acc, act);
}

// q4m-dec-H XMX launch 2 (variant 1: LAIATH_H_IQ4_DPAS=1 or laiath_h_iq4_l2_variant_dgpu(1)). Same work-group / thread
// mapping, weight gathers, scales and epilogue as l2_fm; the per-row 32-k dot products of every sub-block run on XMX:
//   B = the 16 weight rows' codes of the sub-block as their exact bf16 grid values (SLM table entry of code byte j =
//       (bf16 kv[lo nibble], bf16 kv[hi nibble]) = the VNNI pair (k = j, k = j + 16)), two 8-pair DPAS k-steps;
//   A = the 8 rows' x of the sub-block in the same k pairing, f32 split into three bf16 parts hi + mid + lo (each
//       product exact; ~24 bits of x kept); rows the expert does not cover (and rows >= M) are zero A rows.
//   One DPAS chain from zero per sub-block in the fixed order (hi k0, hi k1, mid k0, mid k1, lo k0, lo k1), then
//   acc[r] = fma(c[r], dl, acc[r]) (one explicit fma over all 8 rows).
// Row contract (verify contract, tolerance vs m = 1): row r's value is its own DPAS C row + per-element XVE ops, independent
// of M, of its position and of the other rows (a zero / other row only feeds its own C row); run-to-run deterministic.
ESIMD_INLINE void kv_table_fill_bf(int lid) {
    constexpr int16_t kvt[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int v = lid * 16 + i;
        const uint32_t lo = sycl::bit_cast<uint32_t>((float)kvt[v & 15]) >> 16;   // exact: |kv| <= 127
        const uint32_t hi = sycl::bit_cast<uint32_t>((float)kvt[v >> 4]) >> 16;
        slm_block_store<uint32_t, 16>(KV_TBO + (uint32_t)v * 64u, simd<uint32_t, 16>(lo | (hi << 16)));
    }
}
template <int N>
ESIMD_INLINE simd<uint16_t, N> h_cvbf(simd<float, N> v) {
    simd<sycl::ext::oneapi::bfloat16, N> b = convert<sycl::ext::oneapi::bfloat16>(v);
    return b.template bit_cast_view<uint16_t>();
}
template <int N>
ESIMD_INLINE simd<float, N> h_bf2f(simd<uint16_t, N> b) {
    simd<uint32_t, N> u = convert<uint32_t>(b);
    u = u << 16;
    return u.template bit_cast_view<float>();
}

template <int M, int HY = 0>
ESIMD_INLINE void l2_fm_dp(int grp, int lid, const uint8_t* gate, const uint8_t* up, const float* x, const int* idx, float* act,
                           const void* shd_s, const void* shd_v, const float* sha, float* P, int nsh) {
    namespace xmx = sycl::ext::intel::esimd::xmx;
    using bf16 = sycl::ext::oneapi::bfloat16;
    if (grp < nsh) { shdown_fm<M>(grp, lid, shd_s, shd_v, sha, P); return; }
    grp -= nsh;
    const int p = grp / NT2, nt = grp % NT2;
    int e;
    uint32_t cslot[M];
    if (!pair_owner<M>(idx, p, e, cslot)) return;          // uniform per work-group
    uint32_t cov = 0;
#pragma unroll
    for (int r = 0; r < M; ++r) cov |= (cslot[r] != 0u ? 1u : 0u) << r;
    const int mat = lid & 1, b = lid >> 1;
    const uint8_t* wbase = mat ? up : gate;
    const int n0 = nt * T2;
    const simd<uint32_t, 16> lane(0, 1);
    const simd<uint32_t, 16> boff = (((uint32_t)e * FFN + (uint32_t)n0 + lane) * 8u + (uint32_t)b) * 136u;
    simd<uint32_t, 32> hd = gv<2>(wbase, boff);
    simd<uint32_t, 128> q[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) q[c] = g8(wbase, boff + (uint32_t)(8 + c * 32));
    const simd<uint32_t, 16> h0 = hd.template select<16, 1>(0), h1 = hd.template select<16, 1>(16);
    simd<uint16_t, 16> dh = h0 & 0xffffu;
    simd<float, 16> d = convert<float>(dh.template bit_cast_view<sycl::half>().read());
    const simd<uint32_t, 16> sh = h0 >> 16;
    kv_table_fill_bf(lid);
    barrier();
    const simd<uint32_t, 16> lane4 = lane * 4u + KV_TBO;
    simd<float, 128> acc = 0.0f;                             // [8 rows][16 lanes]
    sfor<0, 8>([&](auto IB) {
        constexpr int ib = decltype(IB)::value;
        const simd<uint32_t, 16> ls = ((h1 >> (8 * (ib >> 1) + 4 * (ib & 1))) & 15u) | (((sh >> (2 * ib)) & 3u) << 4);
        const simd<float, 16> dl = d * convert<float>(simd<int32_t, 16>(ls) - 32);
        simd<uint16_t, 256> ap[3];                           // part p: [k-step h][row][16] bf16 bits
#pragma unroll
        for (int pp = 0; pp < 3; ++pp) ap[pp] = 0;
        sfor<0, M>([&](auto R) {
            constexpr int r = decltype(R)::value;
            if ((cov >> r) & 1u) {
                simd<float, 32> xv = block_load<float, 32>(x + (size_t)r * HIDDEN + b * 256 + ib * 32, properties{alignment<16>});
                simd<float, 32> xpm;                         // pair t = (k = t, k = t + 16)
                xpm.template select<16, 2>(0) = xv.template select<16, 1>(0);
                xpm.template select<16, 2>(1) = xv.template select<16, 1>(16);
                simd<uint16_t, 32> hi = h_cvbf<32>(xpm);
                simd<float, 32> r1 = xpm - h_bf2f<32>(hi);
                simd<uint16_t, 32> mid = h_cvbf<32>(r1);
                simd<float, 32> r2 = r1 - h_bf2f<32>(mid);
                simd<uint16_t, 32> lo = h_cvbf<32>(r2);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    ap[0].template select<16, 1>(h * 128 + r * 16) = hi.template select<16, 1>(h * 16);
                    ap[1].template select<16, 1>(h * 128 + r * 16) = mid.template select<16, 1>(h * 16);
                    ap[2].template select<16, 1>(h * 128 + r * 16) = lo.template select<16, 1>(h * 16);
                }
            }
        });
        simd<uint32_t, 256> bt;                              // [k-step h][pair t][lane]
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            simd<uint32_t, 16> dw = q[ib >> 1].template select<16, 1>(((ib & 1) * 4 + i) * 16);
            simd<uint8_t, 64> by = dw.template bit_cast_view<uint8_t>();
            // compile-time bb: the decode choice is resolved per instantiation (HY = 0 has no ALU bytes)
            sfor<0, 4>([&](auto BB) {
                constexpr int bb = decltype(BB)::value;
                const int j = 4 * i + bb;
                if constexpr (bb >= 4 - HY) {                // hybrid: ALU decode, bf16 bits of the exact integer floats
                    simd<uint16_t, 16> bw = by.template select<16, 4>(bb);
                    simd<float, 16> vl = h_kv_alu(bw & (uint16_t)15), vh = h_kv_alu(bw >> 4);
                    simd<uint32_t, 16> ul = vl.template bit_cast_view<uint32_t>(), uh = vh.template bit_cast_view<uint32_t>();
                    bt.template select<16, 1>(j * 16) = (ul >> 16) | (uh & 0xffff0000u);
                } else {
                simd<uint32_t, 16> off = simd<uint32_t, 16>(by.template select<16, 4>(bb)) * 64u + lane4;
                bt.template select<16, 1>(j * 16) = slm_gather<uint32_t, 16>(off);
                }
            });
        }
        simd<float, 128> c;
#pragma unroll
        for (int pp = 0; pp < 3; ++pp) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                simd<uint32_t, 128> bh = bt.template select<128, 1>(h * 128);
                simd<bf16, 256> bv = bh.template bit_cast_view<bf16>();
                simd<uint16_t, 128> ah = ap[pp].template select<128, 1>(h * 128);
                simd<bf16, 128> av = ah.template bit_cast_view<bf16>();
                if (pp == 0 && h == 0) c = xmx::dpas<8, 8, float, bf16, bf16>(bv, av);
                else c = xmx::dpas<8, 8, float, float, bf16, bf16>(c, bv, av);
            }
        }
        acc = xe::fma(c, dl.template replicate<8>(), acc);
    });
    simd<float, M * 16> accm = acc.template select<M * 16, 1>(0);
    l2_epilogue<M>(lid, n0, cov, cslot, accm, act);
}

template <int M, int HY = 0>
sycl::event launch2_fm(sycl::queue& q, const uint8_t* gate, const uint8_t* up, const float* x, const int* idx, float* act,
                       const void* sds, const void* sdv, const float* sha, uint8_t* ws, bool with_shdown = true) {
    float* P = (float*)(ws + WS_P);
    const int nsh = with_shdown ? NT3 : 0;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)(nsh + M * TOPK * NT2) * 16, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<KV_TBO + KV_TBYTES>();
            l2_fm<M, HY>((int)it.get_group(0), (int)it.get_local_id(0), gate, up, x, idx, act, sds, sdv, sha, P, nsh);
        });
    });
}
// q4m-dec-H: launch 2 variant (0 = l2_fm, 1 = l2_fm_dp XMX); LAIATH_H_IQ4_DPAS=1 sets 1, the bench setter overrides.
inline int& h_l2_var() {
    static int v = [] { const char* e = laiath_diag_getenv("LAIATH_H_IQ4_DPAS"); return e ? (std::atoi(e) & 7) : 0; }();
    return v;
}
template <int M, int HY = 0>
sycl::event launch2_fm_dp(sycl::queue& q, const uint8_t* gate, const uint8_t* up, const float* x, const int* idx, float* act,
                          const void* sds, const void* sdv, const float* sha, uint8_t* ws, bool with_shdown = true) {
    float* P = (float*)(ws + WS_P);
    const int nsh = with_shdown ? NT3 : 0;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)(nsh + M * TOPK * NT2) * 16, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<KV_TBO + KV_TBYTES>();
            l2_fm_dp<M, HY>((int)it.get_group(0), (int)it.get_local_id(0), gate, up, x, idx, act, sds, sdv, sha, P, nsh);
        });
    });
}

// q4m-dec-H launch-2 variant dispatch: 0 XVE (shipped), 1 XMX, 2 XVE + hybrid decode (2 of 4 bytes ALU), 3 XMX + hybrid 2,
// 4 XVE + hybrid 1, 5 XMX + hybrid 1. 0 / 2 / 4 give the same bits; 1 / 3 / 5 give the same bits.
template <int M>
inline void h_launch2(sycl::queue& q, const uint8_t* gate, const uint8_t* up, const float* x, const int* idx, float* act,
                      const void* sds, const void* sdv, const float* sha, uint8_t* ws, bool with_shdown) {
    switch (h_l2_var()) {
        case 1: launch2_fm_dp<M, 0>(q, gate, up, x, idx, act, sds, sdv, sha, ws, with_shdown); break;
        case 2: launch2_fm<M, 2>(q, gate, up, x, idx, act, sds, sdv, sha, ws, with_shdown); break;
        case 3: launch2_fm_dp<M, 2>(q, gate, up, x, idx, act, sds, sdv, sha, ws, with_shdown); break;
        case 4: launch2_fm<M, 1>(q, gate, up, x, idx, act, sds, sdv, sha, ws, with_shdown); break;
        case 5: launch2_fm_dp<M, 1>(q, gate, up, x, idx, act, sds, sdv, sha, ws, with_shdown); break;
        default: launch2_fm<M, 0>(q, gate, up, x, idx, act, sds, sdv, sha, ws, with_shdown); break;
    }
}

// ---------------- launch 3: routed down (Q5_K SOA), union-major (q4k file's l3_fm) ----------------
// Work-group (pair p, tile t of T3 = 64 outputs); 16 threads: lid = 4 st + kq, outputs 16 st .. 16 st + 15 of the
// tile, K quarter kq (128 ffn columns = 4 sub-blocks of Q5_K block kq / 2). Fixed-order SLM reduce over kq;
// P[r][slot][i] for every slot of row r holding the expert.
template <int M>
ESIMD_INLINE void l3_fm(int grp, int lid, const sycl::half* dd, const sycl::half* ddm, const uint8_t* dsc_,
                        const uint8_t* dqh, const uint8_t* dqs, const int* idx, const float* act, float* P) {
    const int p = grp / NT3, t = grp % NT3;
    const int st = lid >> 2, kq = lid & 3;
    const int i0 = t * T3 + st * 16;
    const int k0 = kq * 128;
    const simd<uint32_t, 16> lane(0, 1);
    int e;
    uint32_t cslot[M];
    if (!pair_owner<M>(idx, p, e, cslot)) return;          // uniform per work-group
    uint32_t cov = 0;
#pragma unroll
    for (int r = 0; r < M; ++r) cov |= (cslot[r] != 0u ? 1u : 0u) << r;
    const int b = kq >> 1, h = kq & 1;
    const simd<uint32_t, 16> blk = ((uint32_t)e * HIDDEN + (uint32_t)i0 + lane) * 2u + (uint32_t)b;
    simd<uint32_t, 128> q[2];
#pragma unroll
    for (int c = 0; c < 2; ++c) q[c] = g8(dqs, blk * 128u + (uint32_t)(h * 64 + c * 32));
    simd<uint32_t, 128> qh = g8(dqh, blk * 32u);
    simd<uint32_t, 48> w = gv<3>(dsc_, blk * 12u);
    simd<float, 16> df = h16(dd, blk * 2u), mf = h16(ddm, blk * 2u);
    const simd<uint32_t, 16> w0 = w.template select<16, 1>(0), w1 = w.template select<16, 1>(16), w2 = w.template select<16, 1>(32);
    int jf[M];
#pragma unroll
    for (int r = 0; r < M; ++r) jf[r] = cslot[r] ? __builtin_ctz(cslot[r]) : 0;
    simd<float, M * 16> acc = 0.0f;
    sfor<0, 2>([&](auto C) {
        constexpr int c = decltype(C)::value;
        const int ch = 2 * h + c;                          // Q5_K chunk of the block (sub-blocks 2 ch, 2 ch + 1)
        simd<float, M * 64> xc;
        sfor<0, M>([&](auto R) {
            constexpr int r = decltype(R)::value;
            if ((cov >> r) & 1u)
                xc.template select<64, 1>(r * 64) = block_load<float, 64>(act + ((size_t)r * TOPK + jf[r]) * FFN + k0 + c * 64, properties{alignment<16>});
        });
        simd<float, 16> s0, m0, s1, m1;
        if (h == 0) { kq_scale<2 * c>(w0, w1, w2, s0, m0); kq_scale<2 * c + 1>(w0, w1, w2, s1, m1); }
        else        { kq_scale<4 + 2 * c>(w0, w1, w2, s0, m0); kq_scale<5 + 2 * c>(w0, w1, w2, s1, m1); }
        simd<uint32_t, 128> lo = (q[c] & 0x0F0F0F0Fu) | (((qh >> (2 * ch)) & 0x01010101u) << 4);
        sub_apply<M, 0, 64>(lo, s0 * df, m0 * mf, cov, acc, xc);
        simd<uint32_t, 128> hi = ((q[c] >> 4) & 0x0F0F0F0Fu) | (((qh >> (2 * ch + 1)) & 0x01010101u) << 4);
        sub_apply<M, 32, 64>(hi, s1 * df, m1 * mf, cov, acc, xc);
    });
    l3_epilogue<M>(lid, i0, cov, cslot, acc, P);
}

template <int M>
sycl::event launch3_fm(sycl::queue& q, const sycl::half* dd, const sycl::half* ddm, const uint8_t* dsc, const uint8_t* dqh,
                       const uint8_t* dqs, const int* idx, const float* act, uint8_t* ws) {
    float* P = (float*)(ws + WS_P);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)M * TOPK * NT3 * 16, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<16 * M * 64>();
            l3_fm<M>((int)it.get_group(0), (int)it.get_local_id(0), dd, ddm, dsc, dqh, dqs, idx, act, P);
        });
    });
}

// The file's ticket counter for launch 1 (the IQ4_XS rows entry has no ctr argument): one word in one 64 B device
// allocation per (context, device), zeroed at allocation, reset to 0 by every call.
inline uint32_t* file_ctr(sycl::queue& q) {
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
        if (!c) return nullptr;
        q.memset(c, 0, 16 * sizeof(uint32_t)).wait();
        g_ctr = c;
        g_ctx = new sycl::context(q.get_context());
        g_dev = new sycl::device(q.get_device());
    }
    return g_ctr;
}

inline int fm_var() {
    if (g_fm_var < 0) { const char* e = laiath_diag_getenv("LAIATH_Q4M_MOE_IQ4_ROWS_FMVAR"); g_fm_var = e ? std::atoi(e) & 63 : 0; }
    return g_fm_var;
}
inline bool fm_on() {
    // Unset: on, except in a process that requested the exact verify kernels (DFlash2).
    static const bool on = [] {
        const char* e = laiath_diag_getenv("LAIATH_Q4M_MOE_IQ4_ROWS_FMA");
        return e ? e[0] != '0' : laiath_q4m_exact_verify_latch() == 0;
    }();
    return on;
}
} // namespace fm
// ======== union-major path END ========

} // namespace q4m_moe_iq4_rows_dgpu

// M-row form of laiath_qwen4moe_moe_iq4xs_decode for the MTP verify and the batched body (2 <= m <= 20); see the
// file comment.
extern "C" LAIATH_API
int laiath_qwen4moe_moe_iq4xs_decode_rows_dgpu(
    const float* x, const float* router_w, const uint8_t* gate_exps, const uint8_t* up_exps,
    const uint16_t* down_d, const uint16_t* down_dmin, const uint8_t* down_scales,
    const uint8_t* down_qh, const uint8_t* down_qs,
    const uint16_t* sh_gate_sc, const int8_t* sh_gate_va, const uint16_t* sh_up_sc, const int8_t* sh_up_va,
    const uint16_t* sh_down_sc, const int8_t* sh_down_va, const float* shexp_gate_inp,
    float* out, float* logits, int32_t* idx, float* wgt, float* act, float* sha, float* ssc,
    int hidden, int ffn, int n_experts, int k, int m)
{
    using namespace q4m_moe_iq4_rows_dgpu;
    if (m < 2 || m > M_MAX) return -4;
    if (!x || !router_w || !gate_exps || !up_exps || !down_d || !down_dmin || !down_scales || !down_qh
        || !down_qs || !sh_gate_sc || !sh_gate_va || !sh_up_sc || !sh_up_va || !sh_down_sc || !sh_down_va
        || !shexp_gate_inp || !out || !logits || !idx || !wgt || !act || !sha || !ssc) return -4;
    if (hidden != HIDDEN || ffn != FFN || n_experts != NEXP || k != TOPK) return -4;
    // Same alignment rules as the m = 1 kernel; every per-row offset keeps them (row strides are multiples of 32 B).
    const uintptr_t a16 = (uintptr_t)x | (uintptr_t)router_w | (uintptr_t)shexp_gate_inp | (uintptr_t)down_qh
        | (uintptr_t)down_qs | (uintptr_t)sh_gate_va | (uintptr_t)sh_up_va | (uintptr_t)sh_down_va
        | (uintptr_t)idx | (uintptr_t)wgt | (uintptr_t)act | (uintptr_t)sha;
    const uintptr_t a8 = (uintptr_t)gate_exps | (uintptr_t)up_exps | (uintptr_t)down_scales;
    const uintptr_t a4 = (uintptr_t)down_d | (uintptr_t)down_dmin | (uintptr_t)out | (uintptr_t)logits | (uintptr_t)ssc;
    const uintptr_t a32 = (uintptr_t)sh_gate_sc | (uintptr_t)sh_up_sc | (uintptr_t)sh_down_sc;
    if ((a16 & 15) || (a8 & 7) || (a4 & 3) || (a32 & 31)) return -4;
    try {
        sycl::queue& q = get_queue();
        auto H = [](const uint16_t* p) { return reinterpret_cast<const sycl::half*>(p); };
#define Q4M_IQ4_ROWS_CASE(MM) case MM: launch_all<MM>(q, x, router_w, gate_exps, up_exps, H(down_d), H(down_dmin), \
            down_scales, down_qh, down_qs, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, \
            shexp_gate_inp, out, logits, idx, wgt, act, sha, ssc); break;
#define Q4M_IQ4_ROWSG_CASE(TT) case TT: launch_allg<TT>(q, ng, m, x, router_w, gate_exps, up_exps, H(down_d), \
            H(down_dmin), down_scales, down_qh, down_qs, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, \
            sh_down_va, shexp_gate_inp, out, logits, idx, wgt, act, sha, ssc); break;
        if (m <= fm::MP && fm::fm_on()) {
            // Union-major path (verify contract): launch 1 (router + top-8 ticket, shared gate/up, ssc) over all rows in
            // one weight pass, then the union-major launches 2 (shared down + routed gate/up) / 3 (routed down) / 4
            // (slot-order combine).
            uint8_t* ws = fm::ws_buf(q);
            uint32_t* ctr = fm::file_ctr(q);
            if (!ws || !ctr) return -1;
#define Q4M_IQ4_FM_CASE(MM) case MM: \
            if (g_launch_mask & 1) fm::launch1fm<MM, float, false, 1>(q, x, router_w, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, \
                shexp_gate_inp, logits, idx, wgt, sha, ssc, nullptr, ctr, ws); \
            if (g_launch_mask & 2) fm::h_launch2<MM>(q, gate_exps, up_exps, x, idx, act, sh_down_sc, sh_down_va, sha, ws, \
                !(fm::fm_var() & 2)); \
            if (g_launch_mask & 4) { if (fm::fm_var() & 2) launch3<MM>(q, H(down_d), H(down_dmin), down_scales, down_qh, down_qs, \
                sh_down_sc, sh_down_va, idx, wgt, act, sha, ssc, out); \
                else { fm::launch3_fm<MM>(q, H(down_d), H(down_dmin), down_scales, down_qh, down_qs, idx, act, ws); \
                fm::launch4_fm(q, MM, wgt, ssc, out, ws); } } \
            break;
            switch (m) {
                Q4M_IQ4_FM_CASE(2)
                Q4M_IQ4_FM_CASE(3)
                Q4M_IQ4_FM_CASE(4)
                Q4M_IQ4_FM_CASE(5)
                Q4M_IQ4_FM_CASE(6)
                Q4M_IQ4_FM_CASE(7)
                Q4M_IQ4_FM_CASE(8)
                default: return -4;
            }
#undef Q4M_IQ4_FM_CASE
        } else if (m <= GROUP) {
            switch (m) {
                Q4M_IQ4_ROWS_CASE(2)
                Q4M_IQ4_ROWS_CASE(3)
                Q4M_IQ4_ROWS_CASE(4)
                Q4M_IQ4_ROWS_CASE(5)
                default: return -4;
            }
        } else {
            const int ng = (m + GROUP - 1) / GROUP;
            switch (m - GROUP * (ng - 1)) {
                Q4M_IQ4_ROWSG_CASE(1)
                Q4M_IQ4_ROWSG_CASE(2)
                Q4M_IQ4_ROWSG_CASE(3)
                Q4M_IQ4_ROWSG_CASE(4)
                Q4M_IQ4_ROWSG_CASE(5)
                default: return -4;
            }
        }
#undef Q4M_IQ4_ROWS_CASE
#undef Q4M_IQ4_ROWSG_CASE
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe iq4xs decode rows error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe iq4xs decode rows error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe iq4xs decode rows unknown foreign exception\n"); return -3;
    }
}

// ============================ expert-offload pair (KD1) ============================
// New entries rather than an extended laiath_qwen4moe_moe_iq4xs_decode[_rows]: the existing signatures are called
// by the resident arms (forward/qwen4moe_moe.rs) and have no slot for a record table; a null-router sentinel or a
// mode argument would change their -4 contract and every caller. Performance first: these entries run the same
// templated device code as the resident rows kernel (PTR only changes addresses), so the offload decode keeps
// the resident fast-tier launch shapes; variant count: one route + one experts symbol per band.

// Route half (1 <= m <= 5): L1 of laiath_qwen4moe_moe_iq4xs_decode_rows_dgpu (router logits, shared-expert gate/up +
// swiglu -> sha, gate_inp sigmoid -> ssc) and its top-8 + softmax for every row -> idx, wgt. Scratch row layout
// as the rows kernel (logits r*256, idx / wgt r*8, sha r*512, ssc r). Same -4 / -1..-3 contract.
extern "C" LAIATH_API
int laiath_qwen4moe_moe_iq4xs_route_dgpu(
    const float* x, const float* router_w,
    const uint16_t* sh_gate_sc, const int8_t* sh_gate_va, const uint16_t* sh_up_sc, const int8_t* sh_up_va,
    const float* shexp_gate_inp, float* logits, int32_t* idx, float* wgt, float* sha, float* ssc,
    int hidden, int ffn, int n_experts, int k, int m)
{
    using namespace q4m_moe_iq4_rows_dgpu;
    if (m < 1 || m > GROUP) return -4;  // offload pair: 1 <= m <= 5 (the M <= 5 body)
    if (!x || !router_w || !sh_gate_sc || !sh_gate_va || !sh_up_sc || !sh_up_va || !shexp_gate_inp || !logits
        || !idx || !wgt || !sha || !ssc) return -4;
    if (hidden != HIDDEN || ffn != FFN || n_experts != NEXP || k != TOPK) return -4;
    const uintptr_t a16 = (uintptr_t)x | (uintptr_t)router_w | (uintptr_t)shexp_gate_inp | (uintptr_t)sh_gate_va
        | (uintptr_t)sh_up_va | (uintptr_t)idx | (uintptr_t)wgt | (uintptr_t)sha;
    const uintptr_t a4 = (uintptr_t)logits | (uintptr_t)ssc;
    const uintptr_t a32 = (uintptr_t)sh_gate_sc | (uintptr_t)sh_up_sc;
    if ((a16 & 15) || (a4 & 3) || (a32 & 31)) return -4;
    try {
        sycl::queue& q = get_queue();
#define Q4M_IQ4_ROUTE_CASE(MM) case MM: route_all<MM>(q, x, router_w, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, \
            shexp_gate_inp, logits, idx, wgt, sha, ssc); break;
        switch (m) {
            Q4M_IQ4_ROUTE_CASE(1)
            Q4M_IQ4_ROUTE_CASE(2)
            Q4M_IQ4_ROUTE_CASE(3)
            Q4M_IQ4_ROUTE_CASE(4)
            Q4M_IQ4_ROUTE_CASE(5)
            default: return -4;
        }
#undef Q4M_IQ4_ROUTE_CASE
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe iq4xs route error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe iq4xs route error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe iq4xs route unknown foreign exception\n"); return -3;
    }
}

// Experts half (1 <= m <= 5): L2 (routed IQ4_XS gate/up swiglu) + L3 (Q5_K down, fixed slot-order weighted sum,
// + ssc * Q8_0 shared down; no residual) of the rows kernel, idx / wgt / sha / ssc from the route's scratch, the
// routed weights from rec (device-readable [m * 8] table, entry t*8 + j = C-PTR record of expert idx[t*8 + j],
// every record 64 B aligned and REC_BYTES long). out row r == laiath_qwen4moe_moe_iq4xs_decode on row r, bit for bit.
extern "C" LAIATH_API
int laiath_qwen4moe_moe_iq4xs_experts_dgpu(
    const float* x, const uint8_t* const* rec, const uint16_t* sh_down_sc, const int8_t* sh_down_va,
    float* out, const int32_t* idx, const float* wgt, float* act, const float* sha, const float* ssc,
    int hidden, int ffn, int n_experts, int k, int m)
{
    using namespace q4m_moe_iq4_rows_dgpu;
    if (m < 1 || m > GROUP) return -4;  // offload pair: 1 <= m <= 5 (the M <= 5 body)
    if (!x || !rec || !sh_down_sc || !sh_down_va || !out || !idx || !wgt || !act || !sha || !ssc) return -4;
    if (hidden != HIDDEN || ffn != FFN || n_experts != NEXP || k != TOPK) return -4;
    const uintptr_t a16 = (uintptr_t)x | (uintptr_t)sh_down_va | (uintptr_t)idx | (uintptr_t)wgt | (uintptr_t)act
        | (uintptr_t)sha;
    const uintptr_t a8 = (uintptr_t)rec;
    const uintptr_t a4 = (uintptr_t)out | (uintptr_t)ssc;
    const uintptr_t a32 = (uintptr_t)sh_down_sc;
    if ((a16 & 15) || (a8 & 7) || (a4 & 3) || (a32 & 31)) return -4;
    try {
        sycl::queue& q = get_queue();
#define Q4M_IQ4_EXP_CASE(MM) case MM: experts_all<MM>(q, x, rec, sh_down_sc, sh_down_va, out, idx, wgt, act, sha, \
            ssc); break;
        switch (m) {
            Q4M_IQ4_EXP_CASE(1)
            Q4M_IQ4_EXP_CASE(2)
            Q4M_IQ4_EXP_CASE(3)
            Q4M_IQ4_EXP_CASE(4)
            Q4M_IQ4_EXP_CASE(5)
            default: return -4;
        }
#undef Q4M_IQ4_EXP_CASE
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe iq4xs experts error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe iq4xs experts error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe iq4xs experts unknown foreign exception\n"); return -3;
    }
}

// Test-only setters: launch mask 1..7 sets it (other values only read); fm variant v >= 0 sets it. Both return the old value.
// q4m-dec-H TEST/bench: launch-2 variant of the union-major path (0 XVE, 1 XMX); returns the previous one.
extern "C" LAIATH_API int laiath_h_iq4_l2_variant_dgpu(int v) {
    const int old = q4m_moe_iq4_rows_dgpu::fm::h_l2_var();
    if (v >= 0 && v <= 5) q4m_moe_iq4_rows_dgpu::fm::h_l2_var() = v;
    return old;
}
extern "C" LAIATH_API int laiath_qwen4moe_moe_iq4_rows_launch_mask_dgpu(int mask) {
    const int old = q4m_moe_iq4_rows_dgpu::g_launch_mask;
    if (mask >= 1 && mask <= 7) q4m_moe_iq4_rows_dgpu::g_launch_mask = mask;
    return old;
}
extern "C" LAIATH_API int laiath_qwen4moe_moe_iq4_rows_fm_variant_dgpu(int v) {
    const int old = q4m_moe_iq4_rows_dgpu::g_fm_var;
    if (v >= 0) q4m_moe_iq4_rows_dgpu::g_fm_var = v;
    return old;
}
