// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe MTP verify MoE block of an IQ4_XS layer (layers 0-7) for M = 1..80 token rows in THREE launches (S2 perf
// r3, MoE m-row track; MTP batch KB2: M = 6..80 by the R-row path at the end of the namespace; the KD-MOE row-group
// form for 6..20 below is no longer reached by the rows entry). Qwen4Moe only; the M = 1 AR kernel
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
//      are read once from memory, the repeats hit the cache.
//   L3 (ESIMD, M x 2048 threads): thread (i, r) = id i * M + r runs the m = 1 launch-3 body for row r.
// Row groups (KD-MOE): m <= GROUP (5) runs the launches above (the pre-KD-MOE kernels, unchanged). m in 6..20 runs
//   L1 over all m rows (an item (task, row) is per row already), L2 as ng = ceil(m / 5) row groups (rows [5 g, 5 g + 5),
//   the last group the rest; each group runs the M <= 5 body: top-8 of the group's rows, experts shared inside the
//   group, WG 0 of each group publishes the group's idx / wgt) and L3 as thread (group, i) over the rows of its group:
//   every row's operations and order are those of the M <= 5 kernel, so row r stays bit-equal to the m = 1 kernel.
// Layouts: x f32 [M][2048], out f32 [M][2048]; scratch per row r: logits r*256, idx / wgt r*8, act r*4096, sha r*512,
// ssc r. Only hidden 2048, ffn 512, n_experts 256, k 8, 1 <= m <= 80; anything else (or a null / misaligned pointer)
// returns -4 without launching. -1/-2/-3 SYCL / std / foreign exception. Fixed-order reductions; atomics only in
// the R-row path (integer tickets).
//
// Expert-offload pair (task 12-10-qwen4-moe-offload-16g KD1, plan C-PTR / C-EQ), 1 <= m <= 5, same device code:
//   laiath_qwen4moe_moe_iq4xs_route   = L1 + the L2 top-8 (one WG, sub-group r runs top8_row of row r, publishes
//                                       every row): logits, idx, wgt, sha, ssc of every row.
//   laiath_qwen4moe_moe_iq4xs_experts = L2 without the top-8 (idx read from the route's scratch) + L3, the routed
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
#include "ffi.h"
#include "qwen4moe_moe_union.h"

extern sycl::queue& get_queue();

namespace q4m_moe_iq4_rows {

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
    LAIATH_COUNT_SUBMIT();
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
    LAIATH_COUNT_SUBMIT();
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
#pragma unroll
    for (int c = 0; c < M; ++c) {
        if (c < r) continue;
        for (int j2 = (c == r ? j : 0); j2 < TOPK; ++j2) {
            if (sidx[c * TOPK + j2] != e) continue;
            gate_up_row(sg, lane, gb, ub, x + (size_t)c * HIDDEN, kv, ea, i,
                        act + (size_t)c * TOPK * FFN + (size_t)j2 * FFN + i);
        }
    }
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
    LAIATH_COUNT_SUBMIT();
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
    LAIATH_COUNT_SUBMIT();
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
    LAIATH_COUNT_SUBMIT();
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
        LAIATH_COUNT_SUBMIT();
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
    LAIATH_COUNT_SUBMIT();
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
    LAIATH_COUNT_SUBMIT();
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
    launch1<M>(q, x, router_w, sgs, sgv, sus, suv, gate_inp, logits, sha, ssc);
    launch_top8<M>(q, logits, idx, wgt);
}

template <int M>
void experts_all(sycl::queue& q, const float* x, const uint8_t* const* rec, const void* sds, const void* sdv,
                 float* out, const int* idx, const float* wgt, float* act, const float* sha, const float* ssc) {
    // Plane-base arguments are unused in record mode (every address comes from rec).
    launch2<M, true>(q, nullptr, nullptr, x, nullptr, act, nullptr, nullptr, rec, idx);
    launch3<M, true>(q, nullptr, nullptr, nullptr, nullptr, nullptr, sds, sdv, idx, wgt, act, sha, ssc, out, rec);
}

template <int M>
void launch_all(sycl::queue& q, const float* x, const float* router_w, const uint8_t* gate_exps, const uint8_t* up_exps,
                const sycl::half* dd, const sycl::half* ddm, const uint8_t* dsc, const uint8_t* dqh, const uint8_t* dqs,
                const void* sgs, const void* sgv, const void* sus, const void* suv, const void* sds, const void* sdv,
                const float* gate_inp, float* out, float* logits, int* idx, float* wgt, float* act, float* sha,
                float* ssc) {
    launch1<M>(q, x, router_w, sgs, sgv, sus, suv, gate_inp, logits, sha, ssc);
    launch2<M>(q, gate_exps, up_exps, x, logits, act, idx, wgt);
    launch3<M>(q, dd, ddm, dsc, dqh, dqs, sds, sdv, idx, wgt, act, sha, ssc, out);
}

// m in GROUP + 1 .. M_MAX rows: ng = ceil(m / GROUP) row groups, the last of T = m - GROUP * (ng - 1) rows.
template <int T>
void launch_allg(sycl::queue& q, int ng, int m, const float* x, const float* router_w, const uint8_t* gate_exps,
                 const uint8_t* up_exps, const sycl::half* dd, const sycl::half* ddm, const uint8_t* dsc,
                 const uint8_t* dqh, const uint8_t* dqs,
                 const void* sgs, const void* sgv, const void* sus, const void* suv, const void* sds, const void* sdv,
                 const float* gate_inp, float* out, float* logits, int* idx, float* wgt, float* act, float* sha,
                 float* ssc) {
    launch1n(q, m, x, router_w, sgs, sgv, sus, suv, gate_inp, logits, sha, ssc);
    launch2g<T>(q, ng, gate_exps, up_exps, x, logits, act, idx, wgt);
    launch3g(q, ng, m, dd, ddm, dsc, dqh, dqs, sds, sdv, idx, wgt, act, sha, ssc, out);
}

// ============================ R-row path (6 <= R <= 80, qwen4moe MTP batch KB2) ============================
// launch 1: the m-row items with a runtime row count; each router item takes its row's ticket (union buffer OFF_RT)
//   and the last of a row's 256 runs that row's top-8 SELECTION in ESIMD (exact: the same index and value rule as
//   the SIMT top8_row: largest value first, the smallest index among equal values, NaN never chosen, the expert-0
//   fallback with value -inf once no finite value is left), writes idx and the 8 values (OFF_SV), then takes the
//   rows-done ticket; the last taker builds the expert union.
// launch 2 (SIMT, sg16): sub-group g < R first computes row g's softmax weights from the 8 values with the m = 1
//   lane-0 code verbatim (sycl::exp, same order); then sub-group per (union entry u, ffn row i) runs the m = 1
//   gate/up body for every (row, slot) that picked e: e's IQ4_XS rows are read from memory once, the repeats hit the
//   cache.
// launch 3: the m-row launch 3 with a runtime row count.
// Rationale for a second path next to launch*<M> (m <= 5): every m-row launch-2 work-group runs the top-8 of every
// row and scans M x 8 owners, which does not scale to 80 rows; the m <= 5 code stays as it is (bit-equal, same speed).
namespace U = q4m_moe_union;
constexpr int R_MAX = U::ROWS_MAX;

sycl::event launch1_rt(sycl::queue& q, int R, const float* x, const float* router_w,
                       const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                       const float* gate_inp, float* logits, float* sha, float* ssc, int* idx_out, uint32_t* ub) {
    constexpr int N_TASK = NEXP + FFN + 1;
    LAIATH_COUNT_SUBMIT();
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>((size_t)N_TASK * R), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int t = (int)id[0] / R;
            const int r = (int)id[0] % R;
            l1_task(t, x + (size_t)r * HIDDEN, router_w, sg_s, sg_v, su_s, su_v, gate_inp,
                    logits + (size_t)r * NEXP, sha + (size_t)r * FFN, ssc + r);
            if (t >= NEXP) return;
            fence<memory_kind::global, fence_flush_op::evict, fence_scope::gpu>();
            simd<uint32_t, 1> tk = atomic_update<atomic_op::inc, uint32_t, 1>(ub + U::OFF_RT + r, simd<uint32_t, 1>(0), simd_mask<1>(1));
            if (tk[0] != (uint32_t)(NEXP - 1)) return;
            fence<memory_kind::global, fence_flush_op::invalidate, fence_scope::gpu>();
            const float ninf = -std::numeric_limits<float>::infinity();
            simd<uint32_t, 256> iota;
#pragma unroll
            for (int u = 0; u < 256; u += 16) iota.template select<16, 1>(u) = simd<uint32_t, 16>(0, 1) + (uint32_t)u;
            simd<float, 256> v;
#pragma unroll
            for (int u = 0; u < 4; ++u)
                v.template select<64, 1>(u * 64) = block_load<float, 64>(
                    logits + (size_t)r * NEXP + u * 64,
                    properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
            v.merge(simd<float, 256>(ninf), !(v > ninf));
            simd<float, 8> sv;
            simd<int32_t, 8> si;
#pragma unroll
            for (int k = 0; k < TOPK; ++k) {
                const float m = hmax<float>(v);
                simd<uint32_t, 256> cand = 0x7fffffffu;
                cand.merge(iota, v == m);
                const uint32_t mi_raw = hmin<uint32_t>(cand);
                const uint32_t mi = (m > ninf && mi_raw < (uint32_t)NEXP) ? mi_raw : 0u;
                sv[k] = m; si[k] = (int32_t)mi;
                v.merge(simd<float, 256>(ninf), iota == mi);
            }
            block_store<int32_t, 8>(idx_out + (size_t)r * TOPK, si);
            block_store<uint32_t, 8>(ub + U::OFF_SV + r * TOPK, sv.template bit_cast_view<uint32_t>().read());
            atomic_update<atomic_op::store, uint32_t, 1>(ub + U::OFF_RT + r, simd<uint32_t, 1>(0), simd<uint32_t, 1>(0), simd_mask<1>(1));
            fence<memory_kind::global, fence_flush_op::evict, fence_scope::gpu>();
            simd<uint32_t, 1> dn = atomic_update<atomic_op::inc, uint32_t, 1>(ub + U::OFF_DONE, simd<uint32_t, 1>(0), simd_mask<1>(1));
            if (dn[0] != (uint32_t)(R - 1)) return;
            fence<memory_kind::global, fence_flush_op::invalidate, fence_scope::gpu>();
            U::build_union(R, [idx_out](int c) {
                return block_load<int32_t, 8>(idx_out + c * TOPK,
                    properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
            }, ub);
            atomic_update<atomic_op::store, uint32_t, 1>(ub + U::OFF_DONE, simd<uint32_t, 1>(0), simd<uint32_t, 1>(0), simd_mask<1>(1));
        });
    });
}

struct L2KernelRT {
    const uint8_t* gate;
    const uint8_t* up;
    const float* x;
    float* act;
    float* wgt_out;
    const uint32_t* ub;
    int R;
    sycl::local_accessor<float, 1> kv_slm;

    [[sycl::reqd_sub_group_size(Q4Q_SG)]] void operator()(sycl::nd_item<1> it) const {
        const int lid = (int)it.get_local_id(0);
        float* kv = kv_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        const int sgid = (int)sg.get_group_linear_id();
        if (lid < 16) kv[lid] = (float)Q4Q_KVALUES[lid];
        sycl::group_barrier(it.get_group());

        const size_t g = (size_t)it.get_group(0) * Q4Q_SGS + (size_t)sgid;
        if (lane == 0 && g < (size_t)R) {
            // top8_row's publish block (lane 0) verbatim, on row g's 8 values from launch 1.
            float sv[TOPK];
#pragma unroll
            for (int j = 0; j < TOPK; ++j) sv[j] = sycl::bit_cast<float>(ub[U::OFF_SV + g * TOPK + j]);
            const float max_v = sv[0];
            float sum = 0.0f;
            float ex[TOPK];
#pragma unroll
            for (int j = 0; j < TOPK; ++j) { ex[j] = sycl::exp(sv[j] - max_v); sum += ex[j]; }
            const float inv_sum = 1.0f / sum;
#pragma unroll
            for (int j = 0; j < TOPK; ++j) wgt_out[g * TOPK + j] = ex[j] * inv_sum;
        }
        const int u = (int)(g / (size_t)FFN);         // union entry, uniform in the WG
        const int i = (int)(g % (size_t)FFN);
        if (u >= (int)ub[U::OFF_NU]) return;          // no barrier follows
        const int e = (int)ub[U::OFF_UEXP + u];
        const int cnt = (int)ub[U::OFF_CNT + e];
        const uint32_t* lst = ub + U::OFF_LIST + e * R_MAX;
        for (int n = 0; n < cnt; ++n) {
            const uint32_t ent = lst[n];
            const int c = (int)(ent >> 8);
            for (int j2 = 0; j2 < TOPK; ++j2) {
                if (!((ent >> j2) & 1u)) continue;
                gate_up_row(sg, lane, gate, up, x + (size_t)c * HIDDEN, kv, e, i,
                            act + (size_t)c * TOPK * FFN + (size_t)j2 * FFN + i);
            }
        }
    }
};

sycl::event launch2_rt(sycl::queue& q, int R, const void* gate, const void* up, const float* x, float* act,
                       float* wgt_out, const uint32_t* ub) {
    const size_t n_wg = (size_t)U::union_bound(R) * FFN / Q4Q_SGS;
    LAIATH_COUNT_SUBMIT();
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> kv_slm(sycl::range<1>(16), h);
        L2KernelRT kern{static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up), x, act, wgt_out, ub, R,
                        kv_slm};
        h.parallel_for(sycl::nd_range<1>(n_wg * (size_t)(Q4Q_SGS * Q4Q_SG), (size_t)(Q4Q_SGS * Q4Q_SG)), kern);
    });
}

sycl::event launch3_rt(sycl::queue& q, int R, const sycl::half* d_g, const sycl::half* dmin_g, const uint8_t* scales_g,
                       const uint8_t* qh_g, const uint8_t* qs_g, const void* shd_s, const void* shd_v,
                       const int* idx, const float* wgt, const float* act, const float* sha, const float* ssc,
                       float* out) {
    LAIATH_COUNT_SUBMIT();
    if (l3_split()) {
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>((size_t)HIDDEN * R), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                const int g = (int)id[0];
                const int i0 = g / R, r = g % R;
                l3_body<1>(i0, d_g, dmin_g, scales_g, qh_g, qs_g, shd_s, shd_v, idx + r * TOPK, wgt + r * TOPK,
                           act + (size_t)r * TOPK * FFN, sha + (size_t)r * FFN, ssc + r, out + (size_t)r * HIDDEN);
            });
        });
    }
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(HIDDEN), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int i0 = (int)id[0];
#pragma unroll 1
            for (int r = 0; r < R; ++r)
                l3_body<1>(i0, d_g, dmin_g, scales_g, qh_g, qs_g, shd_s, shd_v, idx + r * TOPK, wgt + r * TOPK,
                           act + (size_t)r * TOPK * FFN, sha + (size_t)r * FFN, ssc + r, out + (size_t)r * HIDDEN);
        });
    });
}

} // namespace q4m_moe_iq4_rows

// M-row form of laiath_qwen4moe_moe_iq4xs_decode for the MTP verify and the MTP batch (1 <= m <= 80): m <= 5 runs
// launch*<m>, 6 <= m <= 80 the R-row path (expert union); three device submissions per call either way.
extern "C" LAIATH_API
int laiath_qwen4moe_moe_iq4xs_decode_rows(
    const float* x, const float* router_w, const uint8_t* gate_exps, const uint8_t* up_exps,
    const uint16_t* down_d, const uint16_t* down_dmin, const uint8_t* down_scales,
    const uint8_t* down_qh, const uint8_t* down_qs,
    const uint16_t* sh_gate_sc, const int8_t* sh_gate_va, const uint16_t* sh_up_sc, const int8_t* sh_up_va,
    const uint16_t* sh_down_sc, const int8_t* sh_down_va, const float* shexp_gate_inp,
    float* out, float* logits, int32_t* idx, float* wgt, float* act, float* sha, float* ssc,
    int hidden, int ffn, int n_experts, int k, int m)
{
    using namespace q4m_moe_iq4_rows;
    if (m < 1 || m > R_MAX) return -4;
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
        if (m > GROUP) {
            // KB2: 6..80 rows on the R-row path (expert union over all rows).
            uint32_t* ub = U::buffer(q);
            if (!ub) return -1;
            launch1_rt(q, m, x, router_w, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, shexp_gate_inp, logits, sha, ssc,
                       idx, ub);
            launch2_rt(q, m, gate_exps, up_exps, x, act, wgt, ub);
            launch3_rt(q, m, H(down_d), H(down_dmin), down_scales, down_qh, down_qs, sh_down_sc, sh_down_va, idx, wgt,
                       act, sha, ssc, out);
            return 0;
        }
        if (m <= GROUP) {
            switch (m) {
                Q4M_IQ4_ROWS_CASE(1)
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

// Route half (1 <= m <= 5): L1 of laiath_qwen4moe_moe_iq4xs_decode_rows (router logits, shared-expert gate/up +
// swiglu -> sha, gate_inp sigmoid -> ssc) and its top-8 + softmax for every row -> idx, wgt. Scratch row layout
// as the rows kernel (logits r*256, idx / wgt r*8, sha r*512, ssc r). Same -4 / -1..-3 contract.
extern "C" LAIATH_API
int laiath_qwen4moe_moe_iq4xs_route(
    const float* x, const float* router_w,
    const uint16_t* sh_gate_sc, const int8_t* sh_gate_va, const uint16_t* sh_up_sc, const int8_t* sh_up_va,
    const float* shexp_gate_inp, float* logits, int32_t* idx, float* wgt, float* sha, float* ssc,
    int hidden, int ffn, int n_experts, int k, int m)
{
    using namespace q4m_moe_iq4_rows;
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
int laiath_qwen4moe_moe_iq4xs_experts(
    const float* x, const uint8_t* const* rec, const uint16_t* sh_down_sc, const int8_t* sh_down_va,
    float* out, const int32_t* idx, const float* wgt, float* act, const float* sha, const float* ssc,
    int hidden, int ffn, int n_experts, int k, int m)
{
    using namespace q4m_moe_iq4_rows;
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
