// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// dGPU (B70) variant of esimd_qwen4moe_moe_kq_rows.cpp: origin/main 0711a3d3b's file VERBATIM except for this header, the namespace
// renames (q4m_moe_kq_rows -> q4m_moe_kq_rows_dgpu) and the `_dgpu` suffix on every exported entry. The MTP batch branch re-tuned esimd_qwen4moe_moe_kq_rows.cpp for the PTL iGPU; every other device keeps
// main's exact kernels through these symbols (the Rust wrappers pick them when `gpu::q4m_igpu_batch_kernels()` is
// false). Body = that file plus the DFlash2 S1/perf edits of task 12-11 (shared expert dequantized once in launch 2; verify event-profiling tags), every row bit-equal to m = 1 unless the 2 <= m <= 8 union-major path is on (fm_on, tolerance contract).
// Also: the C-NULL record sentinel of the offload experts path (l2_body / l3_row_m1 PTR branches, task
// 12-16-qwen4-cpu-expert-enable WP-S1q6) is applied to both twins; keep it when regenerating.
// qwen4moe MTP verify MoE block of a Q4_K gate/up, Q5_K down, Q8_0 shared-expert layer (layers 8-31) for M = 2..20
// token rows in THREE launches (S2 perf r3, MoE m-row track; row cap 20 by a row-group grid, KD-MOE). Qwen4Moe only.
// New file: the M = 1 AR kernel (esimd_qwen4moe_moe_kq_decode.cpp) is not touched.
//
// Row contract: row r of this call equals laiath_qwen4moe_moe_q4k_decode (the AR m = 1 kernel) on row r BIT FOR BIT.
// Every per-row value is computed by the same operations in the same order as the m = 1 kernel; only the weight
// loads are shared between rows:
//   L1 (a pre-pass launch writes xr[r] = bf16(x[r]); K-split WGs, fixed-order SLM reduce over xr): group 0: shexp
//      gate_inp dot + sigmoid -> ssc[r] |
//      router WGs: each weight slice loaded once, the M rows' partial dots computed from it | shexp gate+up Q8_0
//      rows loaded once, M rows' swiglu -> sha[r]. The last router WG to arrive (integer ticket, one counter per
//      call) runs the exact top-8 + softmax of every row and publishes idx[r] / wgt[r].
//   L2 (K-split over the 8 Q4_K blocks): work item = (row r, slot j, 2 ffn rows). The item runs only when expert
//      e = idx[r][j] is not selected by any row r' < r (the first selector owns the expert): it loads e's gate/up
//      blocks once and computes act[r''][j''] for every row r'' >= r that selected e (at slot j''). Uniform per WG.
//      t263: an item covering one row runs the m = 1 body verbatim; an item covering two or more rows dequantizes
//      each ffn row once and applies it to every covered row with the m = 1 kernel's compiled fma chain written
//      explicitly (chain2), so each row stays bit-equal.
//   L3 (M x 2048 threads): output element i of row r: thread (i, r) = id i * M + r runs the m = 1 launch-3 body for
//      row r (verbatim code, so bit-equal); the M rows of output i are adjacent threads, so a down row two rows share
//      (and the shared-expert down row) is read by neighbouring threads and the second read hits the cache
//      (K-M12; LAIATH_Q4M_MOE_ROWS_L3SPLIT=0 restores the m <= 5 row loop: thread i runs rows 0 .. M-1 in turn).
// Row groups (KD-MOE): m <= GROUP (5) runs the launches above as one group (the pre-KD-MOE kernels, unchanged).
//   m in 6..20 runs ng = ceil(m / 5) row groups g (rows [5 g, 5 g + 5), the last group the m - 5 (ng - 1) rest) in
//   the same three launches: a grid dimension per launch; each group runs the M <= 5 body on its own rows and scratch
//   rows, so every row's operations and their order are those of the M <= 5 kernel (row r bit-equal to the m = 1
//   kernel). Weights are shared inside a group only (expert union per group); L3 thread (group, i) runs its group's
//   rows. Each group has its own ticket word ctr[g] with its own modulo: the last router WG of group g runs top-8 of
//   group g's rows only, after all of group g's router partials. t263: L2 uses its own row groups of G2 = 8 rows
//   (m <= 8: one group, experts shared over all rows); L2's global WG 0 resets every L1 ticket word ctr[0 .. ng).
// Layouts: x f32 [M][2048]; out f32 [M][2048]. Scratch per row r (caller-owned, device): logits r*256, idx / wgt
// r*8, act r*4096, sha r*512, ssc r, xr r*2048 (the m = 1 scratch of row r). No zeroing needed.
// Only hidden 2048, ffn 512, n_experts 256, k 8, 2 <= m <= 20 (m = 1 is the AR kernel's job); any other shape, a
// null or misaligned pointer returns -4 without launching. -1/-2/-3 SYCL / std / foreign exception.
// Deterministic: fixed-order reductions, the only atomics are the integer ticket counters (one word per row group,
// in this file's own device buffer; reset by L2 every call).
//
// Expert-offload pair (task 12-10-qwen4-moe-offload-16g KD1, plan C-PTR / C-EQ), 1 <= m <= 5, same device code:
//   laiath_qwen4moe_moe_q4k_route_dgpu   = L1 alone (its last router WG already runs the top-8): logits, idx, wgt, sha,
//                                     ssc, xr of every row. The ticket test is mod G_R (each L1 adds exactly G_R), so
//                                     a route with no experts call after it leaves the next route correct.
//   laiath_qwen4moe_moe_q4k_experts_dgpu = L2 + L3 with the routed weights read through the record table rec[t*8 + j] =
//                                     C-PTR record of expert idx[t*8 + j] ([gate Q4_K SOA d, dmin, scales, qs]
//                                     [up Q4_K SOA][down Q5_K SOA d, dmin, scales, qh, qs]) instead of plane + e.
// The PTR template flag only changes the address of each weight load (record + plane offset, expert index 0); every
// arithmetic expression is the resident one, so row r equals the m = 1 kernel bit for bit.
// KO r2 (run q4m_df2_moe_q4k_rows_m5_r2, node 9 via nodes 2/4): x-rounding pre-pass launch, exact-magic integer->float
// convert in L2 / L3 (same float values), row-parallel L1 ticket tail + compact owner-slot list read by the m <= 5 L2, one
// owner item per L2 WG, rows of a multi-row L2 item processed in pairs over the once-dequantized tile (per-row op order
// unchanged), L3 slot loop unrolled by 2 (combine order j = 0..7 unchanged) and L3 work-group size 16; every row still
// bit-equal to m = 1.
#pragma clang fp contract(off) reassociate(off)
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include "ffi.h"

extern sycl::queue& get_queue();

extern "C" int laiath_prof_on(void);
extern "C" void laiath_prof_mark(const char* name, int len, uint64_t host_ts);

namespace q4m_moe_kq_rows_dgpu {

using namespace sycl::ext::intel::esimd;

constexpr int HIDDEN = 2048, FFN = 512, NEXP = 256, TOPK = 8;
constexpr int GROUP = 5;     // rows of one row group: the M <= 5 body
constexpr int M_MAX = 20;    // row cap (4 row groups)
static_assert(M_MAX % GROUP == 0 && M_MAX / GROUP <= 16, "ticket words of the row groups exceed the 16-word buffer");

ESIMD_INLINE float esimd_exp1(float v) {
    simd<float, 8> t(v);
    simd<float, 8> r = exp(t);
    return r[0];
}

// RNE round of f32 to bf16 precision (result kept as f32); NaN stays NaN. Same as the m = 1 kernel.
template <int N>
ESIMD_INLINE simd<float, N> bf16r(simd<float, N> v) {
    simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> r = (u + (((u >> 16) & 1u) + 0x7fffu)) & 0xffff0000u;
    simd_mask<N> isnan = (u & 0x7fffffffu) > 0x7f800000u;
    r.merge(u, isnan);
    simd<float, N> o = r.template bit_cast_view<float>();
    return o;
}

// Same tunables as the m = 1 kernel (the per-row reduction trees must match it).
constexpr int KR = 4, KS1 = 4, RPW = 4, GI = 8;                // launch 1
constexpr int KS2 = 4, RPT = 2, RPW2 = 1;                      // launch 2: one owner item per work-group
constexpr int L3_LWS = 16;                                     // launch-3 work-group size (divides 2048 * m)
static_assert(HIDDEN % L3_LWS == 0, "launch-3 work-group size must divide the output width");

// C-PTR record of one expert (expert_ssd_store.rs append_soa_only + convert_layer_direct_to_combined), 4096 blocks
// per matrix: [gate Q4_K d, dmin, scales, qs][up Q4_K ...][down Q5_K d, dmin, scales, qh, qs].
constexpr size_t NB = 4096;
constexpr size_t Q4_D = 0, Q4_DMIN = NB * 2, Q4_SC = NB * 4, Q4_QS = NB * 16, Q4_REC = NB * 144;   // 589824
constexpr size_t Q5_D = 0, Q5_DMIN = NB * 2, Q5_SC = NB * 4, Q5_QH = NB * 16, Q5_QS = NB * 48;
constexpr size_t REC_UP = Q4_REC, REC_DOWN = 2 * Q4_REC, REC_BYTES = REC_DOWN + NB * 176;
static_assert(REC_BYTES == 1900544, "C-PTR Q4_K band record size");

// ============================ launch 1 ============================
constexpr int WG_T1 = RPW * KR;
constexpr int RPW_S = WG_T1 / KS1;
constexpr int SLR = HIDDEN / KR;
constexpr int SLS = HIDDEN / KS1;
constexpr int GSL = HIDDEN / GI;
static_assert(WG_T1 % KS1 == 0 && NEXP % RPW == 0 && FFN % RPW_S == 0, "bad row grouping");
static_assert(HIDDEN % KR == 0 && SLR % 64 == 0, "router slice must be a multiple of 64 columns");
static_assert(HIDDEN % KS1 == 0 && SLS % 256 == 0, "shexp slice must be a multiple of 256 columns");
static_assert(GI <= WG_T1 && HIDDEN % GI == 0 && GSL % 64 == 0, "bad gate_inp split");
constexpr int G_R = NEXP / RPW;
static_assert((G_R & (G_R - 1)) == 0, "router WG count must be a power of two (free-running ticket counter)");
constexpr int G_S = FFN / RPW_S;
constexpr int NG1 = 1 + G_R + G_S;  // work-groups of one row group
constexpr int LIST_OFF = 16;        // owner-slot list: words 16 .. 16 + M_MAX * TOPK of the file counter buffer

// Launch-1 work-group `grp` (0 .. NG1) of one row group of M rows (pointers at the group's row 0, ticket word of
// the group). SLM: one 32 B partial slot per (thread, row), offset (lid * M + r) * 32, within WG_T1 * M * 32 B.
// LIST: the last router WG also publishes the compact owner-slot list of launch 2 into lst[0 .. M * TOPK): the slots
// s = r * 8 + j whose expert is not held by an earlier slot (the first-selector owner rule of launch 2), ascending, then
// LIST_END sentinels. Single row group only (launch1); launch1g passes LIST = false.
constexpr uint32_t LIST_END = 0xFFFFFFFFu;
template <int M, bool LIST = false, bool RX = false>
ESIMD_INLINE void l1_body(int grp, int lid, const float* x, const uint16_t* router_w,
                          const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                          const float* gate_inp, float* logits, float* sha, float* ssc,
                          uint32_t* ctr, int* idx_out, float* wgt_out, uint32_t* lst = nullptr,
                          float* xr = nullptr, uint16_t* xp = nullptr, float* xsum = nullptr) {
    // RX = false (bit-equal path): x is the bf16-rounded activation xr written by the x-rounding pre-pass launch
    // (launch_xr). RX = true (FMA union path, group 0 only, no pre-pass): x is the raw activation; group 0 rounds it,
    // stores xr = bf16(x) and (xp != nullptr) the DPAS A operand xp / xsum. Same values either way.
    if (grp == 0) {
        if (lid < GI) {
            const int c0 = lid * GSL;
            simd<float, 64> wv[GSL / 64];
#pragma unroll
            for (int u = 0; u < GSL / 64; ++u) wv[u] = block_load<float, 64>(gate_inp + c0 + u * 64);
#pragma unroll
            for (int r = 0; r < M; ++r) {
                simd<float, 64> xv[GSL / 64];
#pragma unroll
                for (int u = 0; u < GSL / 64; ++u) {
                    xv[u] = block_load<float, 64>(x + (size_t)r * HIDDEN + c0 + u * 64);
                    if constexpr (RX) {
                        xv[u] = bf16r<64>(xv[u]);
                        block_store<float, 64>(xr + (size_t)r * HIDDEN + c0 + u * 64, xv[u]);
                    }
                }
                if (RX && xp) {
                    // FMA/DPAS path only: bf16(x) bits in the DPAS K order (each 32-group stored [evens][odds]) as
                    // segments xp[seg][row][16], and the f32 sum of every 32-group xsum[g][row] (fixed order).
                    simd<float, GSL / 32> gs;
#pragma unroll
                    for (int u = 0; u < GSL / 64; ++u) {
                        simd<uint32_t, 64> ub = xv[u].template bit_cast_view<uint32_t>();
                        simd<uint16_t, 64> hb = ub >> 16;
#pragma unroll
                        for (int h2 = 0; h2 < 2; ++h2) {
                            const int g = (c0 + u * 64) / 32 + h2;
                            block_store<uint16_t, 16>(xp + ((size_t)(2 * g) * 8 + r) * 16, simd<uint16_t, 16>(hb.template select<16, 2>(h2 * 32)));
                            block_store<uint16_t, 16>(xp + ((size_t)(2 * g + 1) * 8 + r) * 16, simd<uint16_t, 16>(hb.template select<16, 2>(h2 * 32 + 1)));
                            gs[u * 2 + h2] = detail::sum<float, float, 32>(simd<float, 32>(xv[u].template select<32, 1>(h2 * 32)));
                        }
                    }
                    simd<uint32_t, GSL / 32> so = (simd<uint32_t, GSL / 32>(0, 1) + (uint32_t)(c0 / 32)) * 32u + (uint32_t)r * 4u;
                    scatter<float, GSL / 32>(xsum, so, gs);
                }
                simd<float, 64> acc = 0.0f;
#pragma unroll
                for (int u = 0; u < GSL / 64; ++u) acc += wv[u] * xv[u];
                simd<float, 8> part = 0.0f;
                part[0] = detail::sum<float, float, 64>(acc);
                slm_block_store<float, 8>((uint32_t)(lid * M + r) * 32u, part);
            }
        }
    } else if (grp <= G_R) {
        const int row = (grp - 1) * RPW + lid / KR;
        const int c0 = (lid % KR) * SLR;
        const uint16_t* w = router_w + (size_t)row * HIDDEN + c0;
        simd<uint16_t, 64> wu[SLR / 64];
#pragma unroll
        for (int u = 0; u < SLR / 64; ++u) wu[u] = block_load<uint16_t, 64>(w + u * 64, properties{alignment<16>});
#pragma unroll
        for (int r = 0; r < M; ++r) {
            simd<float, 64> acc = 0.0f;
#pragma unroll
            for (int u = 0; u < SLR / 64; ++u) {
                simd<float, 64> xv = block_load<float, 64>(x + (size_t)r * HIDDEN + c0 + u * 64);
                simd<uint32_t, 64> wi = wu[u];
                wi <<= 16;
                simd<float, 64> wf = wi.template bit_cast_view<float>();
                acc += wf * xv;
            }
            simd<float, 8> part = 0.0f;
            part[0] = detail::sum<float, float, 64>(acc);
            slm_block_store<float, 8>((uint32_t)(lid * M + r) * 32u, part);
        }
    } else {
        const int i = (grp - 1 - G_R) * RPW_S + lid / KS1;
        const int sl = lid % KS1;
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
#pragma unroll
        for (int r = 0; r < M; ++r) {
            simd<float, 32> ga = 0.0f, ua = 0.0f;
#pragma unroll
            for (int c = 0; c < SLS / 256; ++c) {
                simd<float, 256> xv;
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    xv.template select<64, 1>(u * 64) = block_load<float, 64>(x + (size_t)r * HIDDEN + c0 + c * 256 + u * 64);
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    simd<float, 32> xb = xv.template select<32, 1>(b * 32);
                    simd<float, 32> gf = simd<float, 32>(gq[c].template select<32, 1>(b * 32));
                    simd<float, 32> uf = simd<float, 32>(uq[c].template select<32, 1>(b * 32));
                    ga += (gf * xb) * (float)gsc[c * 8 + b];
                    ua += (uf * xb) * (float)usc[c * 8 + b];
                }
            }
            simd<float, 8> part = 0.0f;
            part[0] = detail::sum<float, float, 32>(ga);
            part[1] = detail::sum<float, float, 32>(ua);
            slm_block_store<float, 8>((uint32_t)(lid * M + r) * 32u, part);
        }
    }
    barrier();
    if (grp == 0) {
        if (lid < M) {
            const int r = lid;
            float v = 0.0f;
#pragma unroll 1
            for (int k = 0; k < GI; ++k) v += slm_block_load<float, 8>((uint32_t)(k * M + r) * 32u)[0];
            ssc[r] = 1.0f / (1.0f + esimd_exp1(-v));
        }
    } else if (grp <= G_R) {
        if (lid % KR == 0) {
#pragma unroll
            for (int r = 0; r < M; ++r) {
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < KR; ++k) s += slm_block_load<float, 8>((uint32_t)((lid + k) * M + r) * 32u)[0];
                logits[(size_t)r * NEXP + (grp - 1) * RPW + lid / KR] = s;
            }
            fence<memory_kind::global, fence_flush_op::evict, fence_scope::gpu>();
        }
    } else {
        if (lid % KS1 == 0) {
#pragma unroll
            for (int r = 0; r < M; ++r) {
                float g = 0.0f, u = 0.0f;
#pragma unroll
                for (int k = 0; k < KS1; ++k) {
                    simd<float, 8> p = slm_block_load<float, 8>((uint32_t)((lid + k) * M + r) * 32u);
                    g += p[0];
                    u += p[1];
                }
                sha[(size_t)r * FFN + (grp - 1 - G_R) * RPW_S + lid / KS1] = (g / (1.0f + esimd_exp1(-g))) * u;
            }
        }
    }
    barrier();
    if (grp >= 1 && grp <= G_R) {
        // The ticket is taken by lid 0 and broadcast through SLM (slot 0, after every partial was read above); the
        // last router WG then runs row rr's top-8 + softmax on thread lid = rr (rows in parallel, each row the same
        // code as the m = 1 kernel). Uniform per WG.
        if (lid == 0) {
            simd<uint32_t, 1> tk = atomic_update<atomic_op::inc, uint32_t, 1>(ctr, simd<uint32_t, 1>(0), simd_mask<1>(1));
            slm_scalar_store<uint32_t>(0u, tk[0]);
        }
        barrier();
        const uint32_t tk0 = slm_scalar_load<uint32_t>(0u);
        if ((tk0 & (uint32_t)(G_R - 1)) == (uint32_t)(G_R - 1)) {   // uniform in the WG
            fence<memory_kind::global, fence_flush_op::invalidate, fence_scope::gpu>();
            simd<int32_t, 8> si = 0;
            if (lid < M) {
            const float ninf = -std::numeric_limits<float>::infinity();
            simd<uint32_t, 256> iota;
#pragma unroll
            for (int u = 0; u < 256; u += 16) iota.template select<16, 1>(u) = simd<uint32_t, 16>(0, 1) + (uint32_t)u;
            {
                const int rr = lid;
                simd<float, 256> v;
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    v.template select<64, 1>(u * 64) = block_load<float, 64>(
                        logits + (size_t)rr * NEXP + u * 64,
                        properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
                v.merge(simd<float, 256>(ninf), !(v > ninf));
                simd<float, 8> sv;
#pragma unroll
                for (int r = 0; r < TOPK; ++r) {
                    const float m = hmax<float>(v);
                    simd<uint32_t, 256> cand = 0x7fffffffu;
                    cand.merge(iota, v == m);
                    const uint32_t mi_raw = hmin<uint32_t>(cand);
                    const uint32_t mi = (m > ninf && mi_raw < (uint32_t)NEXP) ? mi_raw : 0u;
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
                block_store<int32_t, 8>(idx_out + (size_t)rr * TOPK, si);
                block_store<float, 8>(wgt_out + (size_t)rr * TOPK, wv);
            }
            }
            if constexpr (LIST) {
                // Owner-slot list (rank formula, no atomics). SLM: the top WG_T1 * M * 32 B region is free (every partial
                // was read before the second barrier, the ticket word is slot 0): ids rows at SB + r * 32, masks at MB.
                constexpr uint32_t MB = (uint32_t)(WG_T1 * M * 32 - 32);
                constexpr uint32_t SB = MB - (uint32_t)(M * 32);
                if (lid < M) slm_block_store<int32_t, 8>(SB + (uint32_t)lid * 32u, si);
                barrier();
                if (lid < M) {
                    simd<int32_t, M * TOPK> ids;
#pragma unroll
                    for (int r2 = 0; r2 < M; ++r2) ids.template select<TOPK, 1>(r2 * TOPK) = slm_block_load<int32_t, TOPK>(SB + (uint32_t)r2 * 32u);
                    simd<int32_t, M * TOPK> iota(0, 1);
                    uint32_t mask = 0u;
#pragma unroll
                    for (int j = 0; j < TOPK; ++j) {
                        simd_mask<M * TOPK> hit = (ids == (int32_t)si[j]) & (iota < (lid * TOPK + j));
                        mask |= (hit.any() ? 0u : 1u) << j;
                    }
                    slm_scalar_store<uint32_t>(MB + (uint32_t)lid * 4u, mask);
                }
                barrier();
                simd<uint32_t, 8> mv = slm_block_load<uint32_t, 8>(MB);
                uint32_t total = 0u, base = 0u;
#pragma unroll
                for (int r2 = 0; r2 < M; ++r2) {
                    const uint32_t pc = (uint32_t)__builtin_popcount(mv[r2]);
                    total += pc;
                    base += (r2 < lid) ? pc : 0u;
                }
                if (lid < M) {
                    uint32_t mm = mv[lid];
                    uint32_t k = base;
#pragma unroll 1
                    while (mm != 0u) {
                        const int j = __builtin_ctz(mm);
                        mm &= mm - 1u;
                        lst[k++] = (uint32_t)(lid * TOPK + j);
                    }
                }
#pragma unroll
                for (int i = 0; i < (M * TOPK + WG_T1 - 1) / WG_T1; ++i) {
                    const uint32_t k = total + (uint32_t)lid + (uint32_t)(i * WG_T1);
                    if (k < (uint32_t)(M * TOPK)) lst[k] = LIST_END;
                }
            }
        }
    }
}

// x-rounding pre-pass: xr[r][c] = bf16r(x[r][c]) for `rows` rows (one WG of 16 threads per row, 128 columns per thread).
// Launch 1's router / shexp / gate_inp work-groups then read xr, so the RNE rounding is done once per element instead of
// once per (weight row, element) in every work-group; the rounded values are the same bits.
constexpr int XR_T = 16, XR_C = HIDDEN / XR_T;
static_assert(XR_C == 128, "x-rounding pre-pass: 128 columns per thread");
inline void launch_xr(sycl::queue& q, int rows, const float* x, float* xr) {
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)rows * XR_T, (size_t)XR_T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t o = (size_t)it.get_group(0) * HIDDEN + (size_t)it.get_local_id(0) * XR_C;
            simd<float, 64> a = block_load<float, 64>(x + o);
            simd<float, 64> b = block_load<float, 64>(x + o + 64);
            block_store<float, 64>(xr + o, bf16r<64>(a));
            block_store<float, 64>(xr + o + 64, bf16r<64>(b));
        });
    });
}

template <int M>
sycl::event launch1(sycl::queue& q, const float* x, const uint16_t* router_w,
                    const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                    const float* gate_inp, float* logits, float* sha, float* ssc, float* xr,
                    uint32_t* ctr, int* idx_out, float* wgt_out) {
    launch_xr(q, M, x, xr);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)NG1 * WG_T1, (size_t)WG_T1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<WG_T1 * M * 32>();
            l1_body<M, true>((int)it.get_group(0), (int)it.get_local_id(0), xr, router_w, sg_s, sg_v, su_s, su_v,
                       gate_inp, logits, sha, ssc, ctr, idx_out, wgt_out, ctr + LIST_OFF);
        });
    });
}

// Row-group form (m > GROUP): ng groups of GROUP rows, the last of T rows; work-group g runs l1_body of group
// g / NG1 on that group's rows, with ticket word ctr[g / NG1] (one counter and one modulo per group).
template <int T>
sycl::event launch1g(sycl::queue& q, int ng, const float* x, const uint16_t* router_w,
                     const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                     const float* gate_inp, float* logits, float* sha, float* ssc, float* xr,
                     uint32_t* ctr, int* idx_out, float* wgt_out) {
    launch_xr(q, (ng - 1) * GROUP + T, x, xr);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)ng * NG1 * WG_T1, (size_t)WG_T1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<WG_T1 * GROUP * 32>();
            const int g = (int)it.get_group(0);
            const int gg = g / NG1;
            const int lg = g - gg * NG1;
            const size_t r0 = (size_t)gg * GROUP;
            const int lid = (int)it.get_local_id(0);
            if (gg < ng - 1)
                l1_body<GROUP>(lg, lid, xr + r0 * HIDDEN, router_w, sg_s, sg_v, su_s, su_v, gate_inp, logits + r0 * NEXP,
                               sha + r0 * FFN, ssc + r0, ctr + gg, idx_out + r0 * TOPK, wgt_out + r0 * TOPK);
            else
                l1_body<T>(lg, lid, xr + r0 * HIDDEN, router_w, sg_s, sg_v, su_s, su_v, gate_inp, logits + r0 * NEXP,
                           sha + r0 * FFN, ssc + r0, ctr + gg, idx_out + r0 * TOPK, wgt_out + r0 * TOPK);
        });
    });
}

// ============================ launch 2 ============================
// Int -> float conversion of the small dequant codes is the exact exponent-magic form: (n | 0x4B000000) bit-cast to
// float minus 2^23 == float(n) exactly for 0 <= n < 2^23, so every later float op sees the same operands. The Q4_K high
// nibble is fed as (packed & 0xF0) = 16 n (exact) times dsc / 16 (exact power-of-two scale, no denormals: dsc = sc * d
// with an fp16 d), which equals n * dsc bit for bit and saves the shift; the dequant mul-sub is written as the explicit
// fma that IGC fuses the m = 1 kernel's form into (bit-exact against it). Rows of a multi-row owner item
// are processed in pairs over one pass of the once-dequantized tile.

namespace xesimd = sycl::ext::intel::experimental::esimd;

template <int N>
ESIMD_INLINE simd<float, N> magic_cvt(simd<uint32_t, N> n) {
    simd<uint32_t, N> b = n | 0x4B000000u;
    simd<float, N> f = b.template bit_cast_view<float>();
    return f - 8388608.0f;
}

// One chunk's (lo, hi) dequantized halves from 32 packed bytes: lo = code_lo * dsc_lo - dmn_lo, hi likewise.
// dsc / dmn are the block's 8 scale and min values, dsc16 = dsc * (1/16).
ESIMD_INLINE void q4k_dq(simd<uint8_t, 128> qs, int ch, simd<float, 8> dsc, simd<float, 8> dsc16, simd<float, 8> dmn,
                         simd<float, 32>& lo, simd<float, 32>& hi) {
    simd<uint32_t, 32> packed = qs.template select<32, 1>(ch * 32);
    lo = xesimd::fma(magic_cvt<32>(packed & 0x0Fu), simd<float, 32>((float)dsc[2 * ch]), simd<float, 32>(-(float)dmn[2 * ch]));
    hi = xesimd::fma(magic_cvt<32>(packed & 0xF0u), simd<float, 32>((float)dsc16[2 * ch + 1]), simd<float, 32>(-(float)dmn[2 * ch + 1]));
}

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
    simd<float, 8> dsc16 = dsc * 0.0625f;
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        simd<float, 32> lo, hi;
        q4k_dq(qs, ch, dsc, dsc16, dmn, lo, hi);
        acc += lo * xv.template select<32, 1>(ch * 64);
        acc += hi * xv.template select<32, 1>(ch * 64 + 32);
    }
}

// One chunk's two accumulation steps (acc += lo * xl; acc += hi * xh) in the rounding form of the compiled m = 1
// kernel (q4k_blk_acc after IGC): the chain start (block b0, chunk 0; acc = 0 folded) is fma(lo, xl, hi * xh), every
// later chunk fma(lo, xl, acc) then fma(hi, xh, acc). Written explicitly (fp contract off) so it does not depend on
// what the compiler would contract; probed on the box against the separate mul / add form and the fma(hi, xh,
// lo * xl) start: only this form is bit-equal to the m = 1 kernel (all 97 bit_equal_m1 cases).
ESIMD_INLINE void chain2(simd<float, 32>& acc, simd<float, 32> lo, simd<float, 32> hi, simd<float, 32> xl,
                         simd<float, 32> xh, bool first) {
    if (first) {
        simd<float, 32> ph = hi * xh;
        acc = xesimd::fma(lo, xl, ph);
    } else {
        acc = xesimd::fma(lo, xl, acc);
        acc = xesimd::fma(hi, xh, acc);
    }
}

// The m = 1 kernel's q4k_blk_acc (acc += dequant(block) * x, chunk by chunk) split in two (t263, shared dequant
// across rows): the scale/min vectors of one block, and chunk ch's lo / hi dequantized halves. Same expressions as
// q4k_blk_acc, so the values are the same bits; l2_body applies `acc += lo * x_lo; acc += hi * x_hi` per row.
ESIMD_INLINE void q4k_dsc(simd<uint32_t, 4> sw, float d, float dm, simd<float, 8>& dsc, simd<float, 8>& dmn) {
    simd<uint8_t, 16> sb = sw.template bit_cast_view<uint8_t>();
    simd<int32_t, 4> a = sb.template select<4, 1>(0);
    simd<int32_t, 4> c = sb.template select<4, 1>(4);
    simd<int32_t, 4> e = sb.template select<4, 1>(8);
    simd<float, 8> sc, mn;
    sc.template select<4, 1>(0) = convert<float>(a & 63);
    mn.template select<4, 1>(0) = convert<float>(c & 63);
    sc.template select<4, 1>(4) = convert<float>((e & 0x0F) | ((a >> 6) << 4));
    mn.template select<4, 1>(4) = convert<float>((e >> 4) | ((c >> 6) << 4));
    dsc = sc * d;
    dmn = mn * dm;
}

ESIMD_INLINE void q4k_chunk(simd<uint8_t, 128> qs, int ch, simd<float, 8> dsc, simd<float, 8> dmn,
                            simd<float, 32>& lo, simd<float, 32>& hi) {
    q4k_dq(qs, ch, dsc, dsc * 0.0625f, dmn, lo, hi);
}

// Bit mask of the slots holding expert e in each row r2 >= r of this call (0: row r2 < r or e not selected).
// `ids` = idx of all rows. A row holds an expert in one slot except for the expert-0 fallback of the top-8, which
// can repeat; every slot holding e gets the (identical) act value, like the m = 1 kernel writes each slot.
// Static row index: everything stays in registers.
template <int M>
ESIMD_INLINE void covered_slots(simd<int32_t, M * TOPK> ids, int r, int e, uint32_t* slots, int* first) {
#pragma unroll
    for (int r2 = 0; r2 < M; ++r2) {
        simd<int32_t, TOPK> row = ids.template select<TOPK, 1>(r2 * TOPK);
        simd_mask<TOPK> eq = row == e;
        simd<uint32_t, TOPK> iota(0, 1);
        simd<uint32_t, TOPK> cand = 0xffffu;
        cand.merge(iota, eq);
        first[r2] = (int)hmin<uint32_t>(cand);
        slots[r2] = (r2 >= r) ? pack_mask(eq) : 0u;
    }
}

// True when expert e is held by a (row, slot) pair before pair `rs` in (row, slot) order: that pair's item owns it.
template <int M>
ESIMD_INLINE bool owned_earlier(simd<int32_t, M * TOPK> ids, int rs, int e) {
    simd<int32_t, M * TOPK> iota(0, 1);
    simd_mask<M * TOPK> hit = (ids == e) & (iota < rs);
    return hit.any();
}

constexpr int BPT2 = 8 / KS2;
constexpr int WG_T2 = RPW2 * KS2;
constexpr int ITEMS_PER_SLOT = FFN / RPT;               // 256
static_assert(8 % KS2 == 0 && FFN % RPT == 0 && ITEMS_PER_SLOT % RPW2 == 0, "bad L2 grouping (a WG must stay in one slot)");
template <int M> constexpr int n_wg2() { return M * TOPK * ITEMS_PER_SLOT / RPW2; }

// Launch-2 work-group `grp` (0 .. n_wg2<M>) of one row group of M rows (pointers at the group's row 0). WG 0 resets
// the group's ticket word. SLM within WG_T2 * RPT * M * 32 B.
// PTR: the routed gate/up weights are read from the record rec[rs] of the owner pair (expert index 0) instead of
// the plane bases at expert e (main #337 KD1 offload experts launch).
// G covered rows (cs[0..G)) applied to the once-dequantized tile of one ffn row: per row the same block / chunk /
// lo-hi order and chain2 form as before, with the G rows' independent accumulator chains interleaved per chunk.
// G = 1 is the plain per-row loop. Partials go to the SLM slot (slm_base + c) * 32.
template <int M, int G, int BPT>
ESIMD_INLINE void l2_rows(simd<float, 256> (&gdq)[BPT], simd<float, 256> (&udq)[BPT], const float* xr,
                          int b0, const int* cs, int slm_base) {
    simd<float, 32> ag[G], au[G];
#pragma unroll
    for (int g = 0; g < G; ++g) { ag[g] = 0.0f; au[g] = 0.0f; }
#pragma unroll
    for (int b = 0; b < BPT; ++b) {
        simd<float, 256> xv[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float* xrr = xr + (size_t)cs[g] * HIDDEN;
#pragma unroll
            for (int u = 0; u < 4; ++u)
                xv[g].template select<64, 1>(u * 64) = block_load<float, 64>(xrr + (size_t)(b0 + b) * 256 + u * 64, properties{alignment<16>});
        }
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                simd<float, 32> xl = xv[g].template select<32, 1>(ch * 64);
                simd<float, 32> xh = xv[g].template select<32, 1>(ch * 64 + 32);
                chain2(ag[g], gdq[b].template select<32, 1>(ch * 64), gdq[b].template select<32, 1>(ch * 64 + 32), xl, xh, b == 0 && ch == 0);
                chain2(au[g], udq[b].template select<32, 1>(ch * 64), udq[b].template select<32, 1>(ch * 64 + 32), xl, xh, b == 0 && ch == 0);
            }
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        simd<float, 8> part = 0.0f;
        part[0] = detail::sum<float, float, 32>(ag[g]);
        part[1] = detail::sum<float, float, 32>(au[g]);
        slm_block_store<float, 8>((uint32_t)(slm_base + cs[g]) * 32u, part);
    }
}

// CPT: work-group w maps to owner-list entry w / (WGs per pair) of the list launch 1 published (lst), and returns when
// that entry is LIST_END; the owner test is skipped (the list holds exactly the owners, same rule). Single L1 row group
// only (launch2 with m <= 5); the PTR (offload) instances and the row-group forms keep the owner test.
template <int M, bool PTR = false, bool CPT = false>
ESIMD_INLINE void l2_body(int grp, int lid, const sycl::half* gd0, const sycl::half* gdm0, const uint8_t* gsc0,
                          const uint8_t* gqs0, const sycl::half* ud0, const sycl::half* udm0, const uint8_t* usc0,
                          const uint8_t* uqs0, const float* xr, const int* idx, float* act, uint32_t* ctr, int nctr,
                          const uint8_t* const* rec = nullptr) {
    constexpr int KS = KS2;
    constexpr int BPT = BPT2;
    // WG 0 resets the nctr launch-1 ticket words ctr[0 .. nctr) (one per L1 row group, nctr <= 4 <= WG_T2).
    if (grp == 0 && lid < nctr)
        atomic_update<atomic_op::store, uint32_t, 1>(ctr + lid, simd<uint32_t, 1>(0), simd<uint32_t, 1>(0), simd_mask<1>(1));
    int rs, r0;                                          // (row, slot) pair, uniform in the WG
    if constexpr (CPT) {
        constexpr int WPP = ITEMS_PER_SLOT / RPW2;       // work-groups per pair
        const int k = grp / WPP;
        const uint32_t sv = ctr[LIST_OFF + k];
        if (sv == LIST_END) return;                      // uniform in the WG
        rs = (int)sv;
        r0 = ((grp - k * WPP) * RPW2 + lid / KS) * RPT;
    } else {
        const int item = grp * RPW2 + lid / KS;
        rs = item / ITEMS_PER_SLOT;
        r0 = (item % ITEMS_PER_SLOT) * RPT;
    }
    const int r = rs / TOPK;
    const int j = rs % TOPK;
    simd<int32_t, M * TOPK> ids;
#pragma unroll
    for (int r2 = 0; r2 < M; ++r2) ids.template select<TOPK, 1>(r2 * TOPK) = block_load<int32_t, TOPK>(idx + r2 * TOPK);
    if constexpr (PTR) {
        // C-NULL (task 12-16-qwen4-cpu-expert-enable WP-S1q6): a 0 entry of rec = slot served by the CPU. Its item
        // returns (after the ticket reset above; rs is uniform in the WG, so no barrier is split), and the slot's
        // expert id is masked to -1 so it is never an owner (owned_earlier) nor a covered slot (covered_slots): the
        // first NON-null pair holding e owns it, and act of a null slot is neither read nor written. A table with no
        // 0 entry leaves ids unchanged (bit-identical). Sentinel on this entry rather than a new kernel: one kernel
        // to keep in sync with the resident rows kernel.
#pragma unroll
        for (int r2 = 0; r2 < M; ++r2) {
            simd<uint64_t, TOPK> rp = block_load<uint64_t, TOPK>(reinterpret_cast<const uint64_t*>(rec) + r2 * TOPK,
                                                                properties{alignment<8>});
            simd<int32_t, TOPK> row = ids.template select<TOPK, 1>(r2 * TOPK);
            row.merge(simd<int32_t, TOPK>(-1), rp == (uint64_t)0);
            ids.template select<TOPK, 1>(r2 * TOPK) = row;
        }
        if (rec[rs] == nullptr) return;
    }
    const int e = ids[r * TOPK + j];
    if constexpr (!CPT) {
        if (owned_earlier<M>(ids, rs, e)) return;          // uniform in the WG: no barrier is skipped by part of it
    }
    uint32_t cslot[M];
    int cfirst[M];
    covered_slots<M>(ids, r, e, cslot, cfirst);
    // Record mode: the owner pair's record holds expert e, read at expert index 0.
    const sycl::half* gd = gd0; const sycl::half* gdm = gdm0; const uint8_t* gsc = gsc0; const uint8_t* gqs = gqs0;
    const sycl::half* ud = ud0; const sycl::half* udm = udm0; const uint8_t* usc = usc0; const uint8_t* uqs = uqs0;
    int ea = e;
    if constexpr (PTR) {
        const uint8_t* rb = rec[rs];
        gd = reinterpret_cast<const sycl::half*>(rb + Q4_D);
        gdm = reinterpret_cast<const sycl::half*>(rb + Q4_DMIN);
        gsc = rb + Q4_SC;
        gqs = rb + Q4_QS;
        ud = reinterpret_cast<const sycl::half*>(rb + REC_UP + Q4_D);
        udm = reinterpret_cast<const sycl::half*>(rb + REC_UP + Q4_DMIN);
        usc = rb + REC_UP + Q4_SC;
        uqs = rb + REC_UP + Q4_QS;
        ea = 0;
    }
    const int s = lid % KS;
    const int b0 = s * BPT;
    simd<uint8_t, 128> gq[RPT][BPT], uq[RPT][BPT];
    simd<uint32_t, 4> gw[RPT][BPT], uw[RPT][BPT];
    float gdf[RPT][BPT], gmf[RPT][BPT], udf[RPT][BPT], umf[RPT][BPT];
    const simd_mask<4> m3 = simd<uint32_t, 4>(0, 1) < 3u;
    const simd<uint32_t, 4> woff(0, 4);
#pragma unroll
    for (int t = 0; t < RPT; ++t) {
#pragma unroll
        for (int b = 0; b < BPT; ++b) {
            const size_t blk = ((size_t)ea * FFN + (size_t)(r0 + t)) * 8 + (size_t)(b0 + b);
            gq[t][b] = block_load<uint8_t, 128>(gqs + blk * 128, properties{alignment<16>});
            uq[t][b] = block_load<uint8_t, 128>(uqs + blk * 128, properties{alignment<16>});
            gw[t][b] = gather<uint32_t, 4>((const uint32_t*)(gsc + blk * 12), woff, m3);
            uw[t][b] = gather<uint32_t, 4>((const uint32_t*)(usc + blk * 12), woff, m3);
            gdf[t][b] = (float)gd[blk]; gmf[t][b] = (float)gdm[blk];
            udf[t][b] = (float)ud[blk]; umf[t][b] = (float)udm[blk];
        }
    }
    // t263: rows sharing expert e. One covered row (the common case of independent rows): the pre-t263 per-row body
    // (q4k_blk_acc, verbatim). Two or more: each Q4_K chunk is dequantized ONCE per (ffn row t, block b, chunk ch)
    // and applied to every covered row c with the m = 1 kernel's compiled accumulation chain written explicitly
    // (chain2; per accumulator the same block / chunk / lo-hi order), so row c stays bit-equal to the m = 1 kernel.
    int ncov = 0;
#pragma unroll
    for (int c = 0; c < M; ++c) ncov += cslot[c] != 0u ? 1 : 0;
    if (ncov == 1) {
#pragma unroll
        for (int c = 0; c < M; ++c) {
            if (cslot[c] != 0u) {
                const float* xrr = xr + (size_t)c * HIDDEN;
                simd<float, 256> xv[BPT];
#pragma unroll
                for (int b = 0; b < BPT; ++b)
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        xv[b].template select<64, 1>(u * 64) = block_load<float, 64>(xrr + (size_t)(b0 + b) * 256 + u * 64, properties{alignment<16>});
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
                    slm_block_store<float, 8>((uint32_t)((lid * RPT + t) * M + c) * 32u, part);
                }
            }
        }
    } else {
        uint32_t cov = 0u;                                 // bit c: row c covered
#pragma unroll
        for (int c = 0; c < M; ++c) cov |= (cslot[c] != 0u ? 1u : 0u) << c;
#pragma unroll
        for (int t = 0; t < RPT; ++t) {
            // ffn row t's gate / up blocks dequantized once: [b][ch * 64 + (0 lo | 32 hi) + lane]
            simd<float, 256> gdq[BPT], udq[BPT];
#pragma unroll
            for (int b = 0; b < BPT; ++b) {
                simd<float, 8> gds, gdm, uds, udm;
                q4k_dsc(gw[t][b], gdf[t][b], gmf[t][b], gds, gdm);
                q4k_dsc(uw[t][b], udf[t][b], umf[t][b], uds, udm);
#pragma unroll
                for (int ch = 0; ch < 4; ++ch) {
                    simd<float, 32> lo, hi;
                    q4k_chunk(gq[t][b], ch, gds, gdm, lo, hi);
                    gdq[b].template select<32, 1>(ch * 64) = lo;
                    gdq[b].template select<32, 1>(ch * 64 + 32) = hi;
                    q4k_chunk(uq[t][b], ch, uds, udm, lo, hi);
                    udq[b].template select<32, 1>(ch * 64) = lo;
                    udq[b].template select<32, 1>(ch * 64 + 32) = hi;
                }
            }
            uint32_t cv = cov;
#pragma unroll 1
            while (cv != 0u) {
                const int nleft = __builtin_popcount(cv);
                if (nleft >= 2) {                          // two rows interleaved over the tile
                    int cs[2];
#pragma unroll
                    for (int g = 0; g < 2; ++g) { cs[g] = __builtin_ctz(cv); cv &= cv - 1u; }
                    l2_rows<M, 2, BPT>(gdq, udq, xr, b0, cs, ((lid * RPT + t) * M));
                    continue;
                }
                int cs[1];                                 // the last odd row
                cs[0] = __builtin_ctz(cv); cv &= cv - 1u;
                l2_rows<M, 1, BPT>(gdq, udq, xr, b0, cs, ((lid * RPT + t) * M));
            }
        }
    }
    barrier();
    if (s == 0) {
#pragma unroll
        for (int c = 0; c < M; ++c) {
            if (cslot[c] != 0u) {
                float* actc = act + (size_t)c * TOPK * FFN;
#pragma unroll
                for (int t = 0; t < RPT; ++t) {
                    float g = 0.0f, u = 0.0f;
#pragma unroll
                    for (int k = 0; k < KS; ++k) {
                        simd<float, 8> p = slm_block_load<float, 8>((uint32_t)(((lid + k) * RPT + t) * M + c) * 32u);
                        g += p[0];
                        u += p[1];
                    }
                    const float v = (g / (1.0f + esimd_exp1(-g))) * u;
                    actc[(size_t)cfirst[c] * FFN + r0 + t] = v;
                    if (cslot[c] & (cslot[c] - 1u)) {      // expert repeated in this row (top-8 fallback)
#pragma unroll 1
                        for (int j2 = cfirst[c] + 1; j2 < TOPK; ++j2)
                            if ((cslot[c] >> j2) & 1u) actc[(size_t)j2 * FFN + r0 + t] = v;
                    }
                }
            }
        }
    }
}

template <int M, bool PTR = false, bool CPT = false>
sycl::event launch2(sycl::queue& q, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc, const uint8_t* gqs,
                    const sycl::half* ud, const sycl::half* udm, const uint8_t* usc, const uint8_t* uqs,
                    const float* xr, const int* idx, float* act, uint32_t* ctr, int nctr,
                    const uint8_t* const* rec = nullptr) {
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)n_wg2<M>() * WG_T2, (size_t)WG_T2), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<WG_T2 * RPT * M * 32>();
            l2_body<M, PTR, CPT>((int)it.get_group(0), (int)it.get_local_id(0), gd, gdm, gsc, gqs, ud, udm, usc, uqs, xr, idx,
                            act, ctr, nctr, rec);
        });
    });
}

// t263: launch 2 shares experts over L2 row groups of G2 = 8 rows (independent of launch 1's 5-row groups: launch 2
// has no per-group state besides the ticket reset). m <= 8 runs launch2<m> as one group; m in 9..20 runs ng2 =
// ceil(m / 8) groups, the last of T rows. Global WG 0 resets the nctr launch-1 ticket words.
constexpr int G2 = 8;
static_assert(M_MAX <= 4 * G2 && M_MAX / GROUP <= WG_T2, "L2 row groups / ticket reset");
template <int G, int T>
sycl::event launch2g(sycl::queue& q, int ng2, int nctr, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc,
                     const uint8_t* gqs, const sycl::half* ud, const sycl::half* udm, const uint8_t* usc, const uint8_t* uqs,
                     const float* xr, const int* idx, float* act, uint32_t* ctr) {
    constexpr int N8 = n_wg2<G>();
    const size_t n_wg = (size_t)(ng2 - 1) * N8 + n_wg2<T>();
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(n_wg * WG_T2, (size_t)WG_T2), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<WG_T2 * RPT * G * 32>();
            const int g = (int)it.get_group(0);
            const int gg = (g / N8 < ng2 - 1) ? g / N8 : ng2 - 1;
            const int lg = g - gg * N8;
            const size_t r0 = (size_t)gg * G;
            const int lid = (int)it.get_local_id(0);
            const int nc = gg == 0 ? nctr : 0;
            if (gg < ng2 - 1)
                l2_body<G>(lg, lid, gd, gdm, gsc, gqs, ud, udm, usc, uqs, xr + r0 * HIDDEN, idx + r0 * TOPK,
                            act + r0 * TOPK * FFN, ctr, nc);
            else
                l2_body<T>(lg, lid, gd, gdm, gsc, gqs, ud, udm, usc, uqs, xr + r0 * HIDDEN, idx + r0 * TOPK,
                           act + r0 * TOPK * FFN, ctr, nc);
        });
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

// Q5_K chunk c (0..3) of one block: lo code = (packed & 15) | bit(2c) << 4, hi code = (packed >> 4) | bit(2c+1) << 4,
// with qhb the 32 qh bytes of the block; the codes are built in u32 lanes and converted by the exact exponent-magic
// form (see magic_cvt).
template <int C>
ESIMD_INLINE simd<uint32_t, 32> q5_bit(simd<uint32_t, 32> qhb) {   // (qhb >> C) & 1) << 4, from one shift
    if constexpr (C >= 4) return (qhb >> (C - 4)) & 0x10u;
    else return (qhb << (4 - C)) & 0x10u;
}
template <int C>
ESIMD_INLINE void q5_dq_c(simd<uint8_t, 32> qs32, simd<uint32_t, 32> qhb, simd<float, 8> dsc, simd<float, 8> dmn,
                          simd<float, 32>& lo, simd<float, 32>& hi) {
    simd<uint32_t, 32> packed = qs32;
    simd<uint32_t, 32> lo_q = (packed & 0x0Fu) | q5_bit<2 * C>(qhb);
    simd<uint32_t, 32> hi_q16 = (packed & 0xF0u) | ((qhb << (8 - (2 * C + 1))) & 0x100u);   // high code as 16 n
    lo = magic_cvt<32>(lo_q) * (float)dsc[2 * C] - (float)dmn[2 * C];
    hi = magic_cvt<32>(hi_q16) * ((float)dsc[2 * C + 1] * 0.0625f) - (float)dmn[2 * C + 1];   // exact dsc / 16
}
ESIMD_INLINE void q5_dq(simd<uint8_t, 32> qs32, simd<uint32_t, 32> qhb, int c, simd<float, 8> dsc, simd<float, 8> dmn,
                        simd<float, 32>& lo, simd<float, 32>& hi) {
    if (c == 0) q5_dq_c<0>(qs32, qhb, dsc, dmn, lo, hi);
    else if (c == 1) q5_dq_c<1>(qs32, qhb, dsc, dmn, lo, hi);
    else if (c == 2) q5_dq_c<2>(qs32, qhb, dsc, dmn, lo, hi);
    else q5_dq_c<3>(qs32, qhb, dsc, dmn, lo, hi);
}

constexpr int BLK_PER_ROW_Q5 = FFN / 256;  // 2

// K-M12: launch 3 runs one thread per (output element, row) unless LAIATH_Q4M_MOE_ROWS_L3SPLIT=0 (the r3 form: one
// thread per output element walking the rows). Both forms run the same per-row body, so both are bit-equal.
inline bool l3_split() {
    static const bool on = [] { const char* e = laiath_diag_getenv("LAIATH_Q4M_MOE_ROWS_L3SPLIT"); return !(e && e[0] == '0'); }();
    return on;
}

// Launch 3, one row of the call: the m = 1 kernel's launch-3 body verbatim (row pointers offset by rr). A shared
// dequantization across rows was measured 1 ulp off the m = 1 kernel on 235 of 2048 outputs (GPU backend code
// shape) and slower; this form is bit-equal and the rows reuse the routed / shared-expert weight rows through the
// cache (the same thread reads them back to back).
// PTR: slot j's down planes are in the record rec_b[rr * 8 + j] at expert index 0.
template <bool PTR = false>
ESIMD_INLINE void l3_row_m1(int i0, int rr, const sycl::half* d_g0, const sycl::half* dmin_g0, const uint8_t* scales_g0,
                            const uint8_t* qh_g0, const uint8_t* qs_g0, const void* shd_s, const void* shd_v,
                            const int* idx_b, const float* wgt_b, const float* act_b, const float* sha_b,
                            const float* ssc_b, float* out_b, const uint8_t* const* rec_b = nullptr) {
            const int* idx = idx_b + rr * TOPK;
            const float* wgt = wgt_b + rr * TOPK;
            const float* act = act_b + (size_t)rr * TOPK * FFN;
            const float* sha = sha_b + (size_t)rr * FFN;
            const float* ssc = ssc_b + rr;
            float* out = out_b + (size_t)rr * HIDDEN;
            simd<int32_t, 8> eidx = block_load<int32_t, 8>(idx);
            simd<float, 8> wj = block_load<float, 8>(wgt);
            float comb = 0.0f;
#pragma unroll 2
            for (int j = 0; j < TOPK; ++j) {
                const sycl::half* d_g = d_g0;
                const sycl::half* dmin_g = dmin_g0;
                const uint8_t* scales_g = scales_g0;
                const uint8_t* qh_g = qh_g0;
                const uint8_t* qs_g = qs_g0;
                int e = eidx[j];
                if constexpr (PTR) {
                    // C-NULL: a null record (CPU slot) adds nothing; the other slots keep their fixed j order.
                    const uint8_t* rbj = rec_b[rr * TOPK + j];
                    if (rbj == nullptr) continue;
                    const uint8_t* db = rbj + REC_DOWN;
                    d_g = reinterpret_cast<const sycl::half*>(db + Q5_D);
                    dmin_g = reinterpret_cast<const sycl::half*>(db + Q5_DMIN);
                    scales_g = db + Q5_SC;
                    qh_g = db + Q5_QH;
                    qs_g = db + Q5_QS;
                    e = 0;
                }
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
                    simd<uint32_t, 32> qhb = qh.template select<32, 1>(b * 32);
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        simd<float, 32> lo, hi;
                        q5_dq(qs.template select<32, 1>(c * 32), qhb, c, dsc[b], dmn[b], lo, hi);
                        acc += lo * inb.template select<32, 1>(c * 64);
                        acc += hi * inb.template select<32, 1>(c * 64 + 32);
                    }
                }
                comb += w * detail::sum<float, float, 32>(acc);
            }

            simd<float, 32> sacc = 0.0f;
            {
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
            }
            const float s = ssc[0];
            out[i0] = comb + s * detail::sum<float, float, 32>(sacc);
}

template <int M, bool PTR = false>
sycl::event launch3(sycl::queue& q, const sycl::half* d_g, const sycl::half* dmin_g, const uint8_t* scales_g,
                    const uint8_t* qh_g, const uint8_t* qs_g, const void* shd_s, const void* shd_v,
                    const int* idx_b, const float* wgt_b, const float* act_b, const float* sha_b, const float* ssc_b,
                    float* out_b, const uint8_t* const* rec = nullptr) {
    if (l3_split()) {
        // K-M12: one thread per (output element, row), rows of one element on adjacent threads (shared down rows
        // hit the same cache lines). Each thread runs the same per-row body as the loop below: bit-equal.
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>((size_t)HIDDEN * M, (size_t)L3_LWS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int g = (int)it.get_global_id(0);
                l3_row_m1<PTR>(g / M, g % M, d_g, dmin_g, scales_g, qh_g, qs_g, shd_s, shd_v, idx_b, wgt_b, act_b, sha_b,
                               ssc_b, out_b, rec);
            });
        });
    }
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(HIDDEN), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int i0 = (int)id[0];
#pragma unroll 1
            for (int rr = 0; rr < M; ++rr)
                l3_row_m1<PTR>(i0, rr, d_g, dmin_g, scales_g, qh_g, qs_g, shd_s, shd_v, idx_b, wgt_b, act_b, sha_b, ssc_b,
                               out_b, rec);
        });
    });
}

// Row-group form: the same one thread per (output i, row) over all m rows (L3 has no per-group state).
sycl::event launch3g(sycl::queue& q, int ng, int m, const sycl::half* d_g, const sycl::half* dmin_g, const uint8_t* scales_g,
                     const uint8_t* qh_g, const uint8_t* qs_g, const void* shd_s, const void* shd_v,
                     const int* idx_b, const float* wgt_b, const float* act_b, const float* sha_b, const float* ssc_b,
                     float* out_b) {
    (void)ng;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>((size_t)m * HIDDEN), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int i0 = (int)id[0] / m;
            const int rr = (int)id[0] - i0 * m;
            l3_row_m1(i0, rr, d_g, dmin_g, scales_g, qh_g, qs_g, shd_s, shd_v, idx_b, wgt_b, act_b, sha_b, ssc_b, out_b);
        });
    });
}

// TEST ONLY launch mask (bit 0 L1, bit 1 L2, bit 2 L3; default 7): lets a timing test run one launch alone on the
// scratch a full call left (not an env: one process times every launch).
static int g_launch_mask = 7;

// ---- expert-offload pair (KD1) ----
template <int M>
void experts_all(sycl::queue& q, const uint8_t* const* rec, const void* sds, const void* sdv, float* out,
                 const int* idx, const float* wgt, float* act, const float* sha, const float* ssc, const float* xr,
                 uint32_t* ctr) {
    // Plane-base arguments are unused in record mode (every routed address comes from rec).
    launch2<M, true>(q, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, xr, idx, act, ctr, 1, rec);
    launch3<M, true>(q, nullptr, nullptr, nullptr, nullptr, nullptr, sds, sdv, idx, wgt, act, sha, ssc, out, rec);
}

// The file's integer ticket counters: one word per row group (16 words) + the L2 owner-slot list (M_MAX * 8 words, 704 B in all), in one device allocation per
// (context, device), zeroed at allocation, each reset to 0 by launch 2 every call; nullptr when the allocation fails.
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
        uint32_t* c = sycl::malloc_device<uint32_t>(LIST_OFF + M_MAX * TOPK, q);
        if (!c) return nullptr;
        q.memset(c, 0, (LIST_OFF + M_MAX * TOPK) * sizeof(uint32_t)).wait();
        g_ctr = c;
        g_ctx = new sycl::context(q.get_context());
        g_dev = new sycl::device(q.get_device());
    }
    return g_ctr;
}

template <int M>
void launch_all(sycl::queue& q, const float* x, const uint16_t* router_w_bf16,
                const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc, const uint8_t* gqs,
                const sycl::half* ud, const sycl::half* udm, const uint8_t* usc, const uint8_t* uqs,
                const sycl::half* dd, const sycl::half* ddm, const uint8_t* dsc, const uint8_t* dqh, const uint8_t* dqs,
                const void* sgs, const void* sgv, const void* sus, const void* suv, const void* sds, const void* sdv,
                const float* gate_inp, float* out, float* logits, int* idx, float* wgt, float* act, float* sha,
                float* ssc, float* xr, uint32_t* ctr) {
    if (g_launch_mask & 1) launch1<M>(q, x, router_w_bf16, sgs, sgv, sus, suv, gate_inp, logits, sha, ssc, xr, ctr, idx, wgt);
    if (laiath_prof_on()) laiath_prof_mark("q4k_rows_L1", 11, 0);   // t359 diag (default off)
    if (g_launch_mask & 2) launch2<M, false, true>(q, gd, gdm, gsc, gqs, ud, udm, usc, uqs, xr, idx, act, ctr, 1);
    if (laiath_prof_on()) laiath_prof_mark("q4k_rows_L2", 11, 0);
    if (g_launch_mask & 4) launch3<M>(q, dd, ddm, dsc, dqh, dqs, sds, sdv, idx, wgt, act, sha, ssc, out);
}

// ============================ FMA union path (relaxed contract, task df2-moe-opt) ============================
// 2 <= m <= 8 (LAIATH_Q4M_MOE_ROWS_FMA=0 restores the bit-equal path above). Numeric contract (relaxed verify
// contract): row r of this path is within the oracle tolerance of the m = 1 kernel (not bit-equal to it), bitwise
// independent of m and of the other rows' contents, and run-to-run deterministic. Every per-row value is computed
// from the row's own data by the same code for every m (the row loops are compile-time unrolled, each row the same
// expression); the expert union only decides WHICH weights a work-group streams and which rows it applies them to.
// Four launches:
// Launch 1 (L1f, x-reuse head): group 0 = the bit-equal path's group 0 (ssc, xr = bf16(x)) + the DPAS A operand of
//   launch 2 (xp = bf16(x) bits per 16-k segment [seg][8 rows][16] in the nibble order of a Q4_K chunk, xsum = f32
//   sum of every 32-group, fixed order); 64 router WGs = 4 expert rows x 16 column slices of 128 (one bf16(x) slice
//   reused for 4 rows), 128 shared WGs = 4 ffn rows x {gate, up} x 16 slices (Q8_0 x f16 scale, exact); fixed-order
//   16-slice SLM reduce; the last router WG (integer ticket) runs top-8 + softmax of every row.
// Launch 2 (gate/up, union-major, DPAS): WGs 0..31 = shared-expert down (Q8_0, all rows -> P[r][8][i], longest WGs
//   first); then work-group (pair p = (row, slot), tile of 16 ffn rows); the pair that holds expert e first
//   (row-major) owns it, other pairs exit. 16 threads = 8 Q4_K blocks x {gate, up}; a thread gathers its 16 ffn rows'
//   block (lsc gather, [dword][ffn row]) and per 32-sub-block runs two bf16 DPAS (repeat 8 = rows padded to 8, B =
//   16 + q exact bf16 by an exponent OR, A = xp): acc[r] += dsc * C[r] - (16 dsc + dmn) * xsum[r]. Fixed-order SLM
//   reduce over the 8 blocks, swiglu, act[r][slot] (every slot of row r holding e).
// Launch 3 (routed down, union-major, FMA): work-group (pair p, tile of 64 outputs), 16 threads = 4 x 16 outputs x
//   4 K-quarters; Q5_K nibble + qh bit converted once, applied to every covered row (acc += q * act[r][k], per
//   sub-block dsc / dmn); fixed-order SLM reduce over the quarters -> P[r][slot][i] for every slot holding e.
// Launch 4 (combine): out[r][i] = (sum_j wgt[r][j] P[r][j][i], j ascending) + ssc[r] P[r][8][i].
// Row-position invariance (df2-g2fix): a verify row must give the same bits at ANY position of the batch, not only at
// its own index r, because a token verified at row k of one call is the row-0 token of the next call. The row loops
// are compile-time unrolled (sfor), and the ESIMD backend fuses a plain `x + y * z` into a mad in some unrolled row
// copies and not in others (seen: q4k shared-down sum, q5k / iq4 shared gate / up sums; B70, IGC 2.22.2), so row 0 and
// rows >= 1 differed in the low bits and the DFlash2 output depended on the verify width. Rule for this path:
// every multiply-add in per-row code (and in per-M code feeding it) is an explicit xe::fma with one fixed operand
// order (products that are not fused are separate values), so the backend has no fusion choice left. Checked by the
// ROWS-POS block of the kernel test (distinct routing per row, every position of m = 2..8).
// Falsified (history of branch df2-moe-opt): FMA-form launch 2 (23f88acc3, slower than DPAS), output-column split of
// the down over the union (af728c0e8, 1.5-2x slower), last-arriver ticket combine inside launch 3 (+10 us).
namespace fm {

namespace xe = sycl::ext::intel::experimental::esimd;

constexpr int MP = 8;                     // row cap of this path
constexpr int T2 = 16;                    // ffn rows per launch-2 work-group (SIMD lanes)
constexpr int NT2 = FFN / T2;             // 32
constexpr int T3 = 64;                    // outputs per launch-3 work-group / combine tile
constexpr int NT3 = HIDDEN / T3;          // 32
constexpr size_t WS_P = 0;                                       // f32 [MP][9][HIDDEN]
constexpr size_t WS_XP = (size_t)MP * 9 * HIDDEN * 4;            // bf16 bits [HIDDEN / 16 segments][8 rows][16]
constexpr size_t WS_XS = WS_XP + (size_t)HIDDEN * 8 * 2;          // f32 [HIDDEN / 32 groups][8 rows]
constexpr size_t WS_LST = WS_XS + (size_t)(HIDDEN / 32) * 8 * 4;  // q4m-dec-A: u32 [0] = U, entries at 4 + 4 k
constexpr size_t WS_TC = WS_LST + (size_t)(4 + 4 * MP * TOPK) * 4;    // q4m-dec-A: u32 [NT3] fused-combine tickets
constexpr size_t WS_BYTES = WS_TC + (size_t)64 * 4;
// q4m-dec-A variant flag bits (template FL of the list-driven launches; bench / env LAIATH_Q4M_MOE_ROWS_A)
constexpr int FL_BS = 8;      // d / dmin as one block load per work-group tile + register select (no 16-address gathers)
constexpr int FL_Q2D = 16;    // qs (and Q5_K qh) as transposed 2D block loads instead of 16-address 8-dword gathers
constexpr int FL_FUSE = 32;
constexpr int FL_XA = 64;
constexpr int FL_RC = 128;    // launch 2: DPAS repeat count = M (A operand = the M real rows only; xp loads M * 32 B, not 256 B)     // launch 3: both act chunks of every covered row requested before the first FMA   // launch 3 does the combine (last work-group of each output tile), no launch 4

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
// 8 consecutive dwords per lane (32 B), result [dword v][lane].
ESIMD_INLINE simd<uint32_t, 128> g8(const void* base, simd<uint32_t, 16> boff) {
    return xe::lsc_gather<uint32_t, 8, xe::lsc_data_size::u32, xe::cache_hint::cached, xe::cache_hint::cached, 16,
                          uint32_t>((const uint32_t*)base, boff);
}
ESIMD_INLINE simd<uint32_t, 48> g3(const void* base, simd<uint32_t, 16> boff) {
    return xe::lsc_gather<uint32_t, 3, xe::lsc_data_size::u32, xe::cache_hint::cached, xe::cache_hint::cached, 16,
                          uint32_t>((const uint32_t*)base, boff);
}
// fp16 lanes b, b + R, ... of a block-loaded [16][R] half tile (same values as h16 of the matching addresses).
template <int R> ESIMD_INLINE simd<float, 16> hsel(simd<uint16_t, 16 * R> v, int b) {
    simd<uint16_t, 16> s = v.template select<16, R>(b);
    simd<sycl::half, 16> hv = s.template bit_cast_view<sycl::half>();
    return convert<float>(hv);
}
// Transposed 2D load of 16 rows x 8 dwords at (x dwords, y rows) of a [h][pitch] surface: [dword v][row] = g8 layout.
ESIMD_INLINE simd<uint32_t, 128> t2d(const void* base, uint32_t pitch, uint32_t h, int x, int y) {
    return xe::lsc_load_2d<uint32_t, 8, 16, 1, true, false, xe::cache_hint::cached, xe::cache_hint::cached>(
        (const uint32_t*)base, pitch - 1u, h - 1u, pitch - 1u, x, y);
}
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

// Pair info of pair p (row p / 8, slot p % 8) over the call's idx: e, owner (no earlier pair holds e), and for every
// row the slot mask of e (0: row does not hold e).
template <int M>
ESIMD_INLINE bool pair_owner(const int* idx, int p, int& e, uint32_t* cslot) {
    simd<int32_t, M * TOPK> ids;
#pragma unroll
    for (int r = 0; r < M; ++r) ids.template select<TOPK, 1>(r * TOPK) = block_load<int32_t, TOPK>(idx + r * TOPK);
    e = ids[p];
    if (owned_earlier<M>(ids, p, e)) return false;
    int first[M];
    covered_slots<M>(ids, 0, e, cslot, first);
    return true;
}

// One 32-sub-block half (8 nibble dwords = 32 k, SIMD over 16 weight rows) applied to every covered row:
// acc[r] += dsc * sum_k q_k x[r][k] - dmn * sum_k x[r][k]. qv[i] (i = 0..7) = values of k = 4 i + byte (0..3).
// xc = the 64 x values of the chunk for every row (r * 64), OFF = 0 / 32 for the lo / hi sub-block. Same expression
// for every row and every m.
template <int M, int OFF>
ESIMD_INLINE void sub_apply(simd<uint32_t, 128> qv, simd<float, 16> dsc, simd<float, 16> dmn, uint32_t cov,
                            simd<float, M * 16>& acc, simd<float, M * 64>& xc) {
    simd<float, 512> qf;                                   // [k][lane], k = 4 i + byte
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        simd<uint32_t, 16> d = qv.template select<16, 1>(i * 16);
        simd<uint8_t, 64> bv = d.template bit_cast_view<uint8_t>();
#pragma unroll
        for (int bb = 0; bb < 4; ++bb) qf.template select<16, 1>((4 * i + bb) * 16) = convert<float>(simd<uint8_t, 16>(bv.template select<16, 4>(bb)));
    }
    sfor<0, M>([&](auto R) {
        constexpr int r = decltype(R)::value;
        if ((cov >> r) & 1u) {
            simd<float, 32> xv = xc.template select<32, 1>(r * 64 + OFF);
            simd<float, 16> s = qf.template select<16, 1>(0) * xv[0];
#pragma unroll
            for (int k = 1; k < 32; ++k) s = xe::fma(simd<float, 16>(qf.template select<16, 1>(k * 16)), simd<float, 16>((float)xv[k]), s);
            const float xs = detail::sum<float, float, 32>(xv);
            simd<float, 16> a = acc.template select<16, 1>(r * 16);
            const simd<float, 16> t = dmn * xs;
            acc.template select<16, 1>(r * 16) = a + xe::fma(s, dsc, -t);   // explicit fma: see fm header (row-position invariance)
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
        simd<float, 512> qf;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            simd<uint32_t, 16> d = dqa[sb].template select<16, 1>(i * 16);
            simd<int8_t, 64> bv = d.template bit_cast_view<int8_t>();
#pragma unroll
            for (int bb = 0; bb < 4; ++bb) qf.template select<16, 1>((4 * i + bb) * 16) = convert<float>(simd<int8_t, 16>(bv.template select<16, 4>(bb)));
        }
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

// ---------------- launch 1, x-reuse form (L1f) ----------------
// Same outputs as l1_body (logits, top-8 idx / wgt, sha, ssc, xr, + xp / xsum), but every router / shared thread
// applies one bf16(x) slice to several weight rows: router thread = 4 expert rows x 128 columns (base: 1 x 512),
// shared thread = 4 ffn rows x {gate, up} x 128 columns (base: 1 x 512). x (re)loads per row drop 4x; the per-row
// cost of the serial head was the x re-reads (~2.75 us / row measured). Partial dots reduced over the 16 column
// slices in fixed order. Q8_0 weights are pre-multiplied by their f16 scale (int8 x f16 = exact in f32).
constexpr int L1F_RR = 4, L1F_RS = 4, L1F_KW = HIDDEN / 16;     // rows per router / shared WG, columns per thread (RS 1 / 2 / 4: m5 L1 24.1 / 19.4 / 17.3 us; RR 8: 18.0)
constexpr int L1F_GR = NEXP / L1F_RR;                          // 64 (power of two: free-running ticket)
constexpr int L1F_GS = FFN / L1F_RS;                           // 128
static_assert(L1F_GR == G_R, "router ticket modulus shared with the base launch 1");
template <int M, bool LST = false, bool XP = false>
ESIMD_INLINE void l1f_body(int grp, int lid, const float* x, const uint16_t* router_w,
                           const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                           const float* gate_inp, float* logits, float* sha, float* ssc, float* xr,
                           uint32_t* ctr, int* idx_out, float* wgt_out, uint16_t* xp, float* xsum,
                           uint32_t* lst = nullptr, int abl = 0) {
    // abl (bench-only ablation, LST form only; outputs then invalid): 1 shared WGs exit, 2 router WGs skip the top-k
    // tail, 4 WG 0 exits.
    if constexpr (LST) {
        if ((abl & 4) && grp == 0) return;
        if ((abl & 1) && grp > L1F_GR) return;
    }
    if (grp == 0) {
        l1_body<M, false, true>(0, lid, x, router_w, sg_s, sg_v, su_s, su_v, gate_inp, logits, sha, ssc, ctr, idx_out, wgt_out,
                                nullptr, xr, xp, xsum);
        return;
    }
    const int c0 = lid * L1F_KW;
    if (grp <= L1F_GR) {
        const int e0 = (grp - 1) * L1F_RR;
        simd<float, L1F_RR * L1F_KW> wf;
#pragma unroll
        for (int j = 0; j < L1F_RR; ++j) {
            simd<uint32_t, L1F_KW> wi = block_load<uint16_t, L1F_KW>(router_w + (size_t)(e0 + j) * HIDDEN + c0, properties{alignment<16>});
            wi <<= 16;
            wf.template select<L1F_KW, 1>(j * L1F_KW) = wi.template bit_cast_view<float>();
        }
        // XP (q4m-dec-A): every row's x slice is requested before the first dot (one latency instead of M).
        constexpr int XR = XP ? M : 1;
        simd<float, XR * L1F_KW> xall;
        if constexpr (XP) {
#pragma unroll
            for (int r = 0; r < M; ++r) xall.template select<L1F_KW, 1>(r * L1F_KW) = block_load<float, L1F_KW>(x + (size_t)r * HIDDEN + c0);
        }
        sfor<0, M>([&](auto R) {
            constexpr int r = decltype(R)::value;
            simd<float, L1F_KW> xv;
            if constexpr (XP) xv = bf16r<L1F_KW>(simd<float, L1F_KW>(xall.template select<L1F_KW, 1>(r * L1F_KW)));
            else xv = bf16r<L1F_KW>(block_load<float, L1F_KW>(x + (size_t)r * HIDDEN + c0));
            simd<float, 4> part;
#pragma unroll
            for (int j = 0; j < L1F_RR; ++j) {
                simd<float, 64> a = wf.template select<64, 1>(j * L1F_KW) * xv.template select<64, 1>(0);
                a = xe::fma(simd<float, 64>(wf.template select<64, 1>(j * L1F_KW + 64)), simd<float, 64>(xv.template select<64, 1>(64)), a);
                part[j] = detail::sum<float, float, 64>(a);
            }
            slm_block_store<float, 4>((uint32_t)((lid * M + r) * 32), part);
        });
    } else {
        const int i0 = (grp - 1 - L1F_GR) * L1F_RS;
        simd<float, 2 * L1F_RS * L1F_KW> wf;                     // [mat][row][k]
        if constexpr (XP) {
            // all 8 weight slices + scales requested first (base: load -> convert -> next load, 8 round trips)
            simd<int8_t, 2 * L1F_RS * L1F_KW> qr;
            simd<sycl::half, 2 * L1F_RS * (L1F_KW / 32)> sr;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int j = 0; j < L1F_RS; ++j) {
                    const int t = mt * L1F_RS + j;
                    qr.template select<L1F_KW, 1>(t * L1F_KW) = block_load<int8_t, L1F_KW>(
                        (const int8_t*)(mt ? su_v : sg_v) + (size_t)(i0 + j) * HIDDEN + c0, properties{alignment<16>});
                    sr.template select<L1F_KW / 32, 1>(t * (L1F_KW / 32)) = block_load<sycl::half, L1F_KW / 32>(
                        (const sycl::half*)(mt ? su_s : sg_s) + (size_t)(i0 + j) * (HIDDEN / 32) + c0 / 32, properties{alignment<8>});
                }
            }
#pragma unroll
            for (int t = 0; t < 2 * L1F_RS; ++t) {
                simd<float, L1F_KW / 32> scl = convert<float>(simd<sycl::half, L1F_KW / 32>(sr.template select<L1F_KW / 32, 1>(t * (L1F_KW / 32))));
                simd<float, L1F_KW> q = convert<float>(simd<int8_t, L1F_KW>(qr.template select<L1F_KW, 1>(t * L1F_KW)));
#pragma unroll
                for (int b = 0; b < L1F_KW / 32; ++b)
                    wf.template select<32, 1>(t * L1F_KW + b * 32) = q.template select<32, 1>(b * 32) * (float)scl[b];
            }
        } else {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int j = 0; j < L1F_RS; ++j) {
                const int8_t* v = (const int8_t*)(mt ? su_v : sg_v) + (size_t)(i0 + j) * HIDDEN + c0;
                simd<float, L1F_KW / 32> scl = convert<float>(block_load<sycl::half, L1F_KW / 32>(
                    (const sycl::half*)(mt ? su_s : sg_s) + (size_t)(i0 + j) * (HIDDEN / 32) + c0 / 32, properties{alignment<8>}));
                simd<float, L1F_KW> q = convert<float>(block_load<int8_t, L1F_KW>(v, properties{alignment<16>}));
#pragma unroll
                for (int b = 0; b < L1F_KW / 32; ++b)
                    wf.template select<32, 1>((mt * L1F_RS + j) * L1F_KW + b * 32) = q.template select<32, 1>(b * 32) * (float)scl[b];
            }
        }
        }
        constexpr int XS = (XP && M <= 2) ? M : 1;               // x prefetch only where GRF allows (wf = 64 GRF; M 3 / 4 measured slower)
        simd<float, XS * L1F_KW> xall;
        if constexpr (XS > 1) {
#pragma unroll
            for (int r = 0; r < M; ++r) xall.template select<L1F_KW, 1>(r * L1F_KW) = block_load<float, L1F_KW>(x + (size_t)r * HIDDEN + c0);
        }
        sfor<0, M>([&](auto R) {
            constexpr int r = decltype(R)::value;
            simd<float, L1F_KW> xv;
            if constexpr (XS > 1) xv = bf16r<L1F_KW>(simd<float, L1F_KW>(xall.template select<L1F_KW, 1>(r * L1F_KW)));
            else xv = bf16r<L1F_KW>(block_load<float, L1F_KW>(x + (size_t)r * HIDDEN + c0));
            simd<float, 2 * L1F_RS> part;
#pragma unroll
            for (int t = 0; t < 2 * L1F_RS; ++t) {
                simd<float, 64> a = wf.template select<64, 1>(t * L1F_KW) * xv.template select<64, 1>(0);
                a = xe::fma(simd<float, 64>(wf.template select<64, 1>(t * L1F_KW + 64)), simd<float, 64>(xv.template select<64, 1>(64)), a);
                part[t] = detail::sum<float, float, 64>(a);
            }
            slm_block_store<float, 2 * L1F_RS>((uint32_t)((lid * M + r) * 32), part);
        });
    }
    barrier();
    if (grp <= L1F_GR) {
        if (lid < L1F_RR) {
            sfor<0, M>([&](auto R) {
                constexpr int r = decltype(R)::value;
                float sum = 0.0f;
#pragma unroll
                for (int k = 0; k < 16; ++k) sum += slm_scalar_load<float>((uint32_t)((k * M + r) * 32 + lid * 4));
                if (LST && (abl & 16)) {
                    // NOEV: write-through store (L1 uncached) + gpu-scope fence without the L1 evict
                    simd<float, 1> sv1 = sum;
                    block_store<float, 1>(logits + (size_t)r * NEXP + (grp - 1) * L1F_RR + lid, sv1,
                                          properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::write_back>});
                } else {
                    logits[(size_t)r * NEXP + (grp - 1) * L1F_RR + lid] = sum;
                }
            });
            if (LST && (abl & 16)) fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
            else fence<memory_kind::global, fence_flush_op::evict, fence_scope::gpu>();
        }
    } else {
        if (lid < L1F_RS) {
            sfor<0, M>([&](auto R) {
                constexpr int r = decltype(R)::value;
                float g = 0.0f, u = 0.0f;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    g += slm_scalar_load<float>((uint32_t)((k * M + r) * 32 + lid * 4));
                    u += slm_scalar_load<float>((uint32_t)((k * M + r) * 32 + (L1F_RS + lid) * 4));
                }
                sha[(size_t)r * FFN + (grp - 1 - L1F_GR) * L1F_RS + lid] = (g / (1.0f + esimd_exp1(-g))) * u;
            });
        }
    }
    barrier();
    if constexpr (LST) { if (abl & 2) return; }
    if (grp >= 1 && grp <= L1F_GR) {
        if (lid == 0) {
            simd<uint32_t, 1> tk = atomic_update<atomic_op::inc, uint32_t, 1>(ctr, simd<uint32_t, 1>(0), simd_mask<1>(1));
            slm_scalar_store<uint32_t>(0u, tk[0]);
        }
        barrier();
        const uint32_t tk0 = slm_scalar_load<uint32_t>(0u);
        if ((tk0 & (uint32_t)(L1F_GR - 1)) == (uint32_t)(L1F_GR - 1) && lid < M) {
            fence<memory_kind::global, fence_flush_op::invalidate, fence_scope::gpu>();
            const float ninf = -std::numeric_limits<float>::infinity();
            simd<uint32_t, 256> iota;
#pragma unroll
            for (int u = 0; u < 256; u += 16) iota.template select<16, 1>(u) = simd<uint32_t, 16>(0, 1) + (uint32_t)u;
            const int rr = lid;
            simd<float, 256> v;
#pragma unroll
            for (int u = 0; u < 4; ++u)
                v.template select<64, 1>(u * 64) = block_load<float, 64>(
                    logits + (size_t)rr * NEXP + u * 64,
                    properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
            v.merge(simd<float, 256>(ninf), !(v > ninf));
            simd<float, 8> sv;
            simd<int32_t, 8> si;
#pragma unroll
            for (int r = 0; r < TOPK; ++r) {
                const float m = hmax<float>(v);
                simd<uint32_t, 256> cand = 0x7fffffffu;
                cand.merge(iota, v == m);
                const uint32_t mi_raw = hmin<uint32_t>(cand);
                const uint32_t mi = (m > ninf && mi_raw < (uint32_t)NEXP) ? mi_raw : 0u;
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
            block_store<int32_t, 8>(idx_out + (size_t)rr * TOPK, si);
            block_store<float, 8>(wgt_out + (size_t)rr * TOPK, wv);
            if constexpr (LST) slm_block_store<int32_t, 8>(64u + (uint32_t)rr * 32u, si);
        }
        if constexpr (LST) {
            // q4m-dec-A expert list (last router WG only, uniform): the distinct experts of the call in first-selector
            // (row, slot) order with every row's slot mask, for the list-driven launches 2 / 3. Entry k at
            // lst[4 + 4 k] = {e, slot bytes of rows 0..3, rows 4..7, 0}; lst[0] = U. Rank formula, no atomics.
            if ((tk0 & (uint32_t)(L1F_GR - 1)) == (uint32_t)(L1F_GR - 1)) {
                constexpr uint32_t SB = 64u, MB = 64u + (uint32_t)(M * 32);
                barrier();
                simd<int32_t, M * TOPK> ids;
#pragma unroll
                for (int r2 = 0; r2 < M; ++r2) ids.template select<TOPK, 1>(r2 * TOPK) = slm_block_load<int32_t, TOPK>(SB + (uint32_t)r2 * 32u);
                const simd<int32_t, M * TOPK> iota(0, 1);
                uint32_t mask = 0u;
                if (lid < M) {
#pragma unroll
                    for (int j = 0; j < TOPK; ++j) {
                        simd_mask<M * TOPK> hit = (ids == (int32_t)ids[lid * TOPK + j]) & (iota < (lid * TOPK + j));
                        mask |= (hit.any() ? 0u : 1u) << j;
                    }
                    slm_scalar_store<uint32_t>(MB + (uint32_t)lid * 4u, mask);
                }
                barrier();
                uint32_t total = 0u, base = 0u;
#pragma unroll
                for (int r2 = 0; r2 < M; ++r2) {
                    const uint32_t pc = (uint32_t)__builtin_popcount(slm_scalar_load<uint32_t>(MB + (uint32_t)r2 * 4u));
                    total += pc;
                    base += (r2 < lid) ? pc : 0u;
                }
                if (lid < M) {
                    uint32_t k = base;
#pragma unroll 1
                    for (uint32_t mm = mask; mm != 0u; mm &= mm - 1u) {
                        const int j = __builtin_ctz(mm);
                        const int e = ids[lid * TOPK + j];
                        simd<uint32_t, 4> ent = 0u;
                        ent[0] = (uint32_t)e;
#pragma unroll
                        for (int r2 = 0; r2 < M; ++r2) {
                            simd<int32_t, TOPK> row = ids.template select<TOPK, 1>(r2 * TOPK);
                            const uint32_t bits = pack_mask(row == e);
                            ent[1 + r2 / 4] = ent[1 + r2 / 4] | (bits << (8 * (r2 % 4)));
                        }
                        block_store<uint32_t, 4>(lst + 4 + 4 * k, ent);
                        ++k;
                    }
                }
                if (lid == 0) lst[0] = total;
            }
        }
    }
}

template <int M>
sycl::event launch1f(sycl::queue& q, const float* x, const uint16_t* router_w,
                     const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                     const float* gate_inp, float* logits, float* sha, float* ssc, float* xr,
                     uint32_t* ctr, int* idx_out, float* wgt_out, uint16_t* xp, float* xsum) {
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)(1 + L1F_GR + L1F_GS) * WG_T1, (size_t)WG_T1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<WG_T1 * M * 32>();
            l1f_body<M>((int)it.get_group(0), (int)it.get_local_id(0), x, router_w, sg_s, sg_v, su_s, su_v, gate_inp,
                        logits, sha, ssc, xr, ctr, idx_out, wgt_out, xp, xsum);
        });
    });
}

// q4m-dec-A: launch 1 + the expert list (lst) for the list-driven launches.
template <int M, bool XP = false>
sycl::event launch1f_l(sycl::queue& q, const float* x, const uint16_t* router_w,
                       const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                       const float* gate_inp, float* logits, float* sha, float* ssc, float* xr,
                       uint32_t* ctr, int* idx_out, float* wgt_out, uint16_t* xp, float* xsum, uint32_t* lst, int abl) {
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)(1 + L1F_GR + L1F_GS) * WG_T1, (size_t)WG_T1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<WG_T1 * M * 32 < 1024 ? 1024 : WG_T1 * M * 32>();
            l1f_body<M, true, XP>((int)it.get_group(0), (int)it.get_local_id(0), x, router_w, sg_s, sg_v, su_s, su_v, gate_inp,
                              logits, sha, ssc, xr, ctr, idx_out, wgt_out, xp, xsum, lst, abl);
        });
    });
}

// ---------------- launch 2, DPAS form: routed gate/up with the rows as the DPAS A operand ----------------
// Same work-group / thread shape as l2_fm. Per 32-sub-block, two bf16 DPAS (K 16 each, repeat 8 = rows padded to 8)
// compute C[r][n] = sum_k (16 + q[n][k]) * bf16(x[r][k]) exactly-represented operands (16 + q is an exact bf16 built by
// an exponent OR; bf16(x) is the model's own x rounding, as in every other path), f32 accumulate. Then
// acc[r] += dsc * C[r] - (16 dsc + dmn) * sum_k x[r][k]. DPAS rows are independent and every row runs the same
// instructions for every m (repeat count always 8), so row r stays m- and other-row-invariant.
using bf16 = sycl::ext::oneapi::bfloat16;
ESIMD_INLINE simd<float, 128> dp8(simd<uint32_t, 128> b, simd<uint16_t, 128> a) {
    simd<bf16, 256> bb = b.template bit_cast_view<bf16>();
    simd<bf16, 128> aa = a.template bit_cast_view<bf16>();
    return xmx::dpas<8, 8, float, bf16, bf16>(bb, aa);
}
ESIMD_INLINE simd<float, 128> dp8(simd<float, 128> c, simd<uint32_t, 128> b, simd<uint16_t, 128> a) {
    simd<bf16, 256> bb = b.template bit_cast_view<bf16>();
    simd<bf16, 128> aa = a.template bit_cast_view<bf16>();
    return xmx::dpas<8, 8, float, float, bf16, bf16>(c, bb, aa);
}
template <int RC> ESIMD_INLINE simd<float, RC * 16> dpr(simd<uint32_t, 128> b, simd<uint16_t, RC * 16> a) {
    simd<bf16, 256> bb = b.template bit_cast_view<bf16>();
    simd<bf16, RC * 16> aa = a.template bit_cast_view<bf16>();
    return xmx::dpas<8, RC, float, bf16, bf16>(bb, aa);
}
template <int RC> ESIMD_INLINE simd<float, RC * 16> dpr(simd<float, RC * 16> c, simd<uint32_t, 128> b, simd<uint16_t, RC * 16> a) {
    simd<bf16, 256> bb = b.template bit_cast_view<bf16>();
    simd<bf16, RC * 16> aa = a.template bit_cast_view<bf16>();
    return xmx::dpas<8, RC, float, float, bf16, bf16>(c, bb, aa);
}
constexpr uint32_t Q4C = 0x41804180u, Q4MSK = 0x00780078u;   // bf16 16 + q (q << 3 into the mantissa)

template <int M>
ESIMD_INLINE void l2_dp(int grp, int lid, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc,
                        const uint8_t* gqs, const sycl::half* ud, const sycl::half* udm, const uint8_t* usc,
                        const uint8_t* uqs, const int* idx, float* act, uint32_t* ctr, int nctr,
                        const void* shd_s, const void* shd_v, const float* sha, float* P, const uint16_t* xp,
                        const float* xsum) {
    if (grp == 0 && lid < nctr)
        atomic_update<atomic_op::store, uint32_t, 1>(ctr + lid, simd<uint32_t, 1>(0), simd<uint32_t, 1>(0), simd_mask<1>(1));
    if (grp < NT3) { shdown_fm<M>(grp, lid, shd_s, shd_v, sha, P); return; }
    grp -= NT3;
    const int p = grp / NT2, nt = grp % NT2;
    int e;
    uint32_t cslot[M];
    if (!pair_owner<M>(idx, p, e, cslot)) return;
    uint32_t cov = 0;
#pragma unroll
    for (int r = 0; r < M; ++r) cov |= (cslot[r] != 0u ? 1u : 0u) << r;
    const int mat = lid & 1, b = lid >> 1;
    const uint8_t* qs = mat ? uqs : gqs;
    const uint8_t* sc = mat ? usc : gsc;
    const sycl::half* dd = mat ? ud : gd;
    const sycl::half* dm = mat ? udm : gdm;
    const int n0 = nt * T2;
    const simd<uint32_t, 16> lane(0, 1);
    const simd<uint32_t, 16> blk = ((uint32_t)e * FFN + (uint32_t)n0 + lane) * 8u + (uint32_t)b;
    simd<uint32_t, 128> q[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) q[c] = g8(qs, blk * 128u + (uint32_t)(c * 32));
    simd<uint32_t, 48> w = g3(sc, blk * 12u);
    simd<float, 16> df = h16(dd, blk * 2u), mf = h16(dm, blk * 2u);
    const simd<uint32_t, 16> w0 = w.template select<16, 1>(0), w1 = w.template select<16, 1>(16), w2 = w.template select<16, 1>(32);
    simd<float, M * 16> acc = 0.0f;
    sfor<0, 4>([&](auto C) {
        constexpr int ch = decltype(C)::value;
        const int seg = b * 16 + ch * 4;
        simd<uint16_t, 128> a0 = block_load<uint16_t, 128>(xp + (size_t)(seg + 0) * 128);
        simd<uint16_t, 128> a1 = block_load<uint16_t, 128>(xp + (size_t)(seg + 1) * 128);
        simd<uint16_t, 128> a2 = block_load<uint16_t, 128>(xp + (size_t)(seg + 2) * 128);
        simd<uint16_t, 128> a3 = block_load<uint16_t, 128>(xp + (size_t)(seg + 3) * 128);
        simd<float, 16> xs = block_load<float, 16>(xsum + (size_t)(b * 8 + 2 * ch) * 8);   // [lo rows 0..7][hi rows 0..7]
        const simd<uint32_t, 128> d = q[ch];
        simd<float, 128> clo = dp8(((d << 3) & Q4MSK) | Q4C, a0);
        clo = dp8(clo, ((d >> 5) & Q4MSK) | Q4C, a1);
        simd<float, 128> chi = dp8(((d >> 1) & Q4MSK) | Q4C, a2);
        chi = dp8(chi, ((d >> 9) & Q4MSK) | Q4C, a3);
        simd<float, 16> s0, m0, s1, m1;
        kq_scale<2 * ch>(w0, w1, w2, s0, m0);
        kq_scale<2 * ch + 1>(w0, w1, w2, s1, m1);
        const simd<float, 16> d0 = s0 * df, d1 = s1 * df;
        const simd<float, 16> k0 = xe::fma(m0, mf, d0 * 16.0f), k1 = xe::fma(m1, mf, d1 * 16.0f);
        sfor<0, M>([&](auto R) {
            constexpr int r = decltype(R)::value;
            if ((cov >> r) & 1u) {
                simd<float, 16> a = acc.template select<16, 1>(r * 16);
                const simd<float, 16> t0 = k0 * (float)xs[r], t1 = k1 * (float)xs[8 + r];
                a = a + xe::fma(simd<float, 16>(clo.template select<16, 1>(r * 16)), d0, -t0);
                a = a + xe::fma(simd<float, 16>(chi.template select<16, 1>(r * 16)), d1, -t1);
                acc.template select<16, 1>(r * 16) = a;
            }
        });
    });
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

template <int M>
sycl::event launch2_dp(sycl::queue& q, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc, const uint8_t* gqs,
                       const sycl::half* ud, const sycl::half* udm, const uint8_t* usc, const uint8_t* uqs,
                       const int* idx, float* act, uint32_t* ctr, int nctr, const void* sds,
                       const void* sdv, const float* sha, uint8_t* ws) {
    float* P = (float*)(ws + WS_P);
    const uint16_t* xp = (const uint16_t*)(ws + WS_XP);
    const float* xsum = (const float*)(ws + WS_XS);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)(NT3 + M * TOPK * NT2) * 16, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<16 * M * 64>();
            l2_dp<M>((int)it.get_group(0), (int)it.get_local_id(0), gd, gdm, gsc, gqs, ud, udm, usc, uqs, idx, act, ctr, nctr,
                     sds, sdv, sha, P, xp, xsum);
        });
    });
}

// ---------------- q4m-dec-A launch 2v: list-driven, NS x 16 ffn rows per thread ----------------
// Same per-(row, ffn row) arithmetic as l2_dp (bit-identical): work-group w after the NT3 shared-down WGs maps to list
// entry k = w / (NT2 / NS) (expert e, slot masks), tile nt of T2 * NS ffn rows; WGs past U * tiles return after one
// scalar load (live WGs first). A thread runs NS 16-row sub-tiles of one (block, mat) over the same xp / xsum loads.
template <int M, int NS, int FL = 0>
ESIMD_INLINE void l2_dpv(int grp, int lid, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc,
                         const uint8_t* gqs, const sycl::half* ud, const sycl::half* udm, const uint8_t* usc,
                         const uint8_t* uqs, float* act, uint32_t* ctr, int nctr,
                         const void* shd_s, const void* shd_v, const float* sha, float* P, const uint16_t* xp,
                         const float* xsum, const uint32_t* lst) {
    if (grp == 0 && lid < nctr)
        atomic_update<atomic_op::store, uint32_t, 1>(ctr + lid, simd<uint32_t, 1>(0), simd<uint32_t, 1>(0), simd_mask<1>(1));
    if (grp < NT3) { shdown_fm<M>(grp, lid, shd_s, shd_v, sha, P); return; }
    grp -= NT3;
    constexpr int NTV = NT2 / NS;
    const int k = grp / NTV, nt = grp % NTV;
    if ((uint32_t)k >= lst[0]) return;
    const simd<uint32_t, 4> ent = block_load<uint32_t, 4>(lst + 4 + 4 * k);
    const int e = (int)ent[0];
    uint32_t cslot[M];
    uint32_t cov = 0;
#pragma unroll
    for (int r = 0; r < M; ++r) {
        cslot[r] = ((uint32_t)ent[1 + r / 4] >> (8 * (r % 4))) & 0xFFu;
        cov |= (cslot[r] != 0u ? 1u : 0u) << r;
    }
    const int mat = lid & 1, b = lid >> 1;
    const uint8_t* qs = mat ? uqs : gqs;
    const uint8_t* sc = mat ? usc : gsc;
    const sycl::half* dd = mat ? ud : gd;
    const sycl::half* dm = mat ? udm : gdm;
    const simd<uint32_t, 16> lane(0, 1);
    simd<uint32_t, 128> q[NS][4];
    simd<uint32_t, 48> w[NS];
    simd<float, 16> df[NS], mf[NS];
#pragma unroll
    for (int su = 0; su < NS; ++su) {
        const int n0 = (nt * NS + su) * T2;
        const simd<uint32_t, 16> blk = ((uint32_t)e * FFN + (uint32_t)n0 + lane) * 8u + (uint32_t)b;
        if constexpr ((FL & FL_Q2D) != 0) {
            // expert surface [FFN rows][1024 B]; thread block b, chunk c = dwords 32 b + 8 c
            const uint8_t* qe = qs + (size_t)e * FFN * 1024;
#pragma unroll
            for (int c = 0; c < 4; ++c) q[su][c] = t2d(qe, 1024u, (uint32_t)FFN, b * 32 + c * 8, n0);
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c) q[su][c] = g8(qs, blk * 128u + (uint32_t)(c * 32));
        }
        w[su] = g3(sc, blk * 12u);
        if constexpr ((FL & FL_BS) != 0) {
            const size_t o = ((size_t)e * FFN + n0) * 8;    // [16 rows][8 blocks] halves, 256 B
            df[su] = hsel<8>(block_load<uint16_t, 128>((const uint16_t*)dd + o, properties{alignment<16>}), b);
            mf[su] = hsel<8>(block_load<uint16_t, 128>((const uint16_t*)dm + o, properties{alignment<16>}), b);
        } else {
            df[su] = h16(dd, blk * 2u);
            mf[su] = h16(dm, blk * 2u);
        }
    }
    simd<float, M * 16> acc[NS];
#pragma unroll
    for (int su = 0; su < NS; ++su) acc[su] = 0.0f;
    sfor<0, 4>([&](auto C) {
        constexpr int ch = decltype(C)::value;
        const int seg = b * 16 + ch * 4;
        constexpr int RC = (FL & FL_RC) ? M : 8;
        simd<uint16_t, RC * 16> a0 = block_load<uint16_t, RC * 16>(xp + (size_t)(seg + 0) * 128);
        simd<uint16_t, RC * 16> a1 = block_load<uint16_t, RC * 16>(xp + (size_t)(seg + 1) * 128);
        simd<uint16_t, RC * 16> a2 = block_load<uint16_t, RC * 16>(xp + (size_t)(seg + 2) * 128);
        simd<uint16_t, RC * 16> a3 = block_load<uint16_t, RC * 16>(xp + (size_t)(seg + 3) * 128);
        simd<float, 16> xs = block_load<float, 16>(xsum + (size_t)(b * 8 + 2 * ch) * 8);
#pragma unroll
        for (int su = 0; su < NS; ++su) {
            const simd<uint32_t, 16> w0 = w[su].template select<16, 1>(0), w1 = w[su].template select<16, 1>(16), w2 = w[su].template select<16, 1>(32);
            const simd<uint32_t, 128> d = q[su][ch];
            simd<float, RC * 16> clo = dpr<RC>(((d << 3) & Q4MSK) | Q4C, a0);
            clo = dpr<RC>(clo, ((d >> 5) & Q4MSK) | Q4C, a1);
            simd<float, RC * 16> chi = dpr<RC>(((d >> 1) & Q4MSK) | Q4C, a2);
            chi = dpr<RC>(chi, ((d >> 9) & Q4MSK) | Q4C, a3);
            simd<float, 16> s0, m0, s1, m1;
            kq_scale<2 * ch>(w0, w1, w2, s0, m0);
            kq_scale<2 * ch + 1>(w0, w1, w2, s1, m1);
            const simd<float, 16> d0 = s0 * df[su], d1 = s1 * df[su];
            const simd<float, 16> k0 = xe::fma(m0, mf[su], d0 * 16.0f), k1 = xe::fma(m1, mf[su], d1 * 16.0f);
            sfor<0, M>([&](auto R) {
                constexpr int r = decltype(R)::value;
                if ((cov >> r) & 1u) {
                    simd<float, 16> a = acc[su].template select<16, 1>(r * 16);
                    const simd<float, 16> t0 = k0 * (float)xs[r], t1 = k1 * (float)xs[8 + r];
                    a = a + xe::fma(simd<float, 16>(clo.template select<16, 1>(r * 16)), d0, -t0);
                    a = a + xe::fma(simd<float, 16>(chi.template select<16, 1>(r * 16)), d1, -t1);
                    acc[su].template select<16, 1>(r * 16) = a;
                }
            });
        }
    });
#pragma unroll
    for (int su = 0; su < NS; ++su) {
        sfor<0, M>([&](auto R) {
            constexpr int r = decltype(R)::value;
            if ((cov >> r) & 1u) slm_block_store<float, 16>((uint32_t)(((su * 16 + lid) * M + r) * 64), acc[su].template select<16, 1>(r * 16));
        });
    }
    barrier();
#pragma unroll
    for (int su = 0; su < NS; ++su) {
        const int n0 = (nt * NS + su) * T2;
        sfor<0, M>([&](auto R) {
            constexpr int r = decltype(R)::value;
            if (lid == r && ((cov >> r) & 1u)) {
                const uint32_t sb = (uint32_t)(su * 16 * M * 64);
                simd<float, 16> g = slm_block_load<float, 16>(sb + (uint32_t)((0 * M + r) * 64));
                simd<float, 16> u = slm_block_load<float, 16>(sb + (uint32_t)((1 * M + r) * 64));
#pragma unroll
                for (int bb = 1; bb < 8; ++bb) {
                    g = g + slm_block_load<float, 16>(sb + (uint32_t)(((2 * bb) * M + r) * 64));
                    u = u + slm_block_load<float, 16>(sb + (uint32_t)(((2 * bb + 1) * M + r) * 64));
                }
                simd<float, 16> v = (g / (1.0f + exp(-g))) * u;
                float* actr = act + (size_t)r * TOPK * FFN + n0;
#pragma unroll 1
                for (uint32_t sl = cslot[r]; sl != 0u; sl &= sl - 1u)
                    block_store<float, 16>(actr + (size_t)__builtin_ctz(sl) * FFN, v);
            }
        });
    }
}

template <int M, int NS, int FL = 0>
sycl::event launch2_dpv(sycl::queue& q, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc, const uint8_t* gqs,
                        const sycl::half* ud, const sycl::half* udm, const uint8_t* usc, const uint8_t* uqs,
                        float* act, uint32_t* ctr, int nctr, const void* sds, const void* sdv, const float* sha, uint8_t* ws) {
    float* P = (float*)(ws + WS_P);
    const uint16_t* xp = (const uint16_t*)(ws + WS_XP);
    const float* xsum = (const float*)(ws + WS_XS);
    const uint32_t* lst = (const uint32_t*)(ws + WS_LST);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)(NT3 + M * TOPK * (NT2 / NS)) * 16, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<16 * M * 64 * NS>();
            l2_dpv<M, NS, FL>((int)it.get_group(0), (int)it.get_local_id(0), gd, gdm, gsc, gqs, ud, udm, usc, uqs, act, ctr, nctr,
                          sds, sdv, sha, P, xp, xsum, lst);
        });
    });
}

// ---------------- launch 3: routed down ----------------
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
    simd<uint32_t, 48> w = g3(dsc_, blk * 12u);
    simd<float, 16> df = h16(dd, blk * 2u), mf = h16(ddm, blk * 2u);
    const simd<uint32_t, 16> w0 = w.template select<16, 1>(0), w1 = w.template select<16, 1>(16), w2 = w.template select<16, 1>(32);
    int jf[M];
#pragma unroll
    for (int r = 0; r < M; ++r) jf[r] = cslot[r] ? __builtin_ctz(cslot[r]) : 0;
    simd<float, M * 16> acc = 0.0f;
    sfor<0, 2>([&](auto C) {
        constexpr int c = decltype(C)::value;
        const int ch = 2 * h + c;                          // Q5_K chunk of the block (sub-blocks 2 ch, 2 ch + 1)
        simd<float, M * 64> xc;                            // covered rows only, loads issued together before the FMAs
        sfor<0, M>([&](auto R) {
            constexpr int r = decltype(R)::value;
            if ((cov >> r) & 1u)
                xc.template select<64, 1>(r * 64) = block_load<float, 64>(act + ((size_t)r * TOPK + jf[r]) * FFN + k0 + c * 64, properties{alignment<16>});
        });
        simd<float, 16> s0, m0, s1, m1;
        if (h == 0) { kq_scale<2 * c>(w0, w1, w2, s0, m0); kq_scale<2 * c + 1>(w0, w1, w2, s1, m1); }
        else        { kq_scale<4 + 2 * c>(w0, w1, w2, s0, m0); kq_scale<5 + 2 * c>(w0, w1, w2, s1, m1); }
        simd<uint32_t, 128> lo = (q[c] & 0x0F0F0F0Fu) | (((qh >> (2 * ch)) & 0x01010101u) << 4);
        sub_apply<M, 0>(lo, s0 * df, m0 * mf, cov, acc, xc);
        simd<uint32_t, 128> hi = ((q[c] >> 4) & 0x0F0F0F0Fu) | (((qh >> (2 * ch + 1)) & 0x01010101u) << 4);
        sub_apply<M, 32>(hi, s1 * df, m1 * mf, cov, acc, xc);
    });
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

// ---------------- q4m-dec-A launch 3v: list-driven routed down, NS x 16 outputs per thread ----------------
// Same per-(row, output) arithmetic as l3_fm (bit-identical): work-group w maps to list entry k = w / (NT3 / NS), tile
// t of T3 * NS outputs; thread lid = 4 st + kq runs NS sub-tiles of 16 outputs (outputs t * T3 * NS + (st * NS + su) * 16)
// over K quarter kq; fixed-order SLM reduce over kq per sub-tile.
template <int M, int NS, int FL = 0>
ESIMD_INLINE void l3_fmv(int grp, int lid, const sycl::half* dd, const sycl::half* ddm, const uint8_t* dsc_,
                         const uint8_t* dqh, const uint8_t* dqs, const float* act, float* P, const uint32_t* lst,
                         const float* wgt = nullptr, const float* ssc = nullptr, float* out = nullptr,
                         uint32_t* tc = nullptr) {
    constexpr int NTV = NT3 / NS;
    const int k = grp / NTV, t = grp % NTV;
    const uint32_t U = lst[0];
    if ((uint32_t)k >= U) return;
    const simd<uint32_t, 4> ent = block_load<uint32_t, 4>(lst + 4 + 4 * k);
    const int e = (int)ent[0];
    uint32_t cslot[M];
    uint32_t cov = 0;
#pragma unroll
    for (int r = 0; r < M; ++r) {
        cslot[r] = ((uint32_t)ent[1 + r / 4] >> (8 * (r % 4))) & 0xFFu;
        cov |= (cslot[r] != 0u ? 1u : 0u) << r;
    }
    const int st = lid >> 2, kq = lid & 3;
    const int k0 = kq * 128;
    const simd<uint32_t, 16> lane(0, 1);
    const int b = kq >> 1, h = kq & 1;
    simd<uint32_t, 128> q[NS][2], qh[NS];
    simd<uint32_t, 48> w[NS];
    simd<float, 16> df[NS], mf[NS];
#pragma unroll
    for (int su = 0; su < NS; ++su) {
        const int i0 = t * T3 * NS + (st * NS + su) * 16;
        const simd<uint32_t, 16> blk = ((uint32_t)e * HIDDEN + (uint32_t)i0 + lane) * 2u + (uint32_t)b;
        if constexpr ((FL & FL_Q2D) != 0) {
            // expert surfaces: qs [HIDDEN rows][256 B], qh [HIDDEN rows][64 B]
            const uint8_t* qe = dqs + (size_t)e * HIDDEN * 256;
            const uint8_t* he = dqh + (size_t)e * HIDDEN * 64;
#pragma unroll
            for (int c = 0; c < 2; ++c) q[su][c] = t2d(qe, 256u, (uint32_t)HIDDEN, b * 32 + h * 16 + c * 8, i0);
            qh[su] = t2d(he, 64u, (uint32_t)HIDDEN, b * 8, i0);
        } else {
#pragma unroll
            for (int c = 0; c < 2; ++c) q[su][c] = g8(dqs, blk * 128u + (uint32_t)(h * 64 + c * 32));
            qh[su] = g8(dqh, blk * 32u);
        }
        w[su] = g3(dsc_, blk * 12u);
        if constexpr ((FL & FL_BS) != 0) {
            const size_t o = ((size_t)e * HIDDEN + i0) * 2;   // [16 rows][2 blocks] halves, 64 B
            df[su] = hsel<2>(block_load<uint16_t, 32>((const uint16_t*)dd + o, properties{alignment<16>}), b);
            mf[su] = hsel<2>(block_load<uint16_t, 32>((const uint16_t*)ddm + o, properties{alignment<16>}), b);
        } else {
            df[su] = h16(dd, blk * 2u);
            mf[su] = h16(ddm, blk * 2u);
        }
    }
    int jf[M];
#pragma unroll
    for (int r = 0; r < M; ++r) jf[r] = cslot[r] ? __builtin_ctz(cslot[r]) : 0;
    simd<float, M * 16> acc[NS];
#pragma unroll
    for (int su = 0; su < NS; ++su) acc[su] = 0.0f;
    simd<float, ((FL & FL_XA) ? 2 : 1) * M * 64> xa;
    if constexpr ((FL & FL_XA) != 0) {
        sfor<0, M>([&](auto R) {
            constexpr int r = decltype(R)::value;
            if ((cov >> r) & 1u) {
#pragma unroll
                for (int c = 0; c < 2; ++c)
                    xa.template select<64, 1>(c * M * 64 + r * 64) = block_load<float, 64>(act + ((size_t)r * TOPK + jf[r]) * FFN + k0 + c * 64, properties{alignment<16>});
            }
        });
    }
    sfor<0, 2>([&](auto C) {
        constexpr int c = decltype(C)::value;
        const int ch = 2 * h + c;
        simd<float, M * 64> xc;
        if constexpr ((FL & FL_XA) != 0) {
            xc = xa.template select<M * 64, 1>(c * M * 64);
        } else {
            sfor<0, M>([&](auto R) {
                constexpr int r = decltype(R)::value;
                if ((cov >> r) & 1u)
                    xc.template select<64, 1>(r * 64) = block_load<float, 64>(act + ((size_t)r * TOPK + jf[r]) * FFN + k0 + c * 64, properties{alignment<16>});
            });
        }
#pragma unroll
        for (int su = 0; su < NS; ++su) {
            const simd<uint32_t, 16> w0 = w[su].template select<16, 1>(0), w1 = w[su].template select<16, 1>(16), w2 = w[su].template select<16, 1>(32);
            simd<float, 16> s0, m0, s1, m1;
            if (h == 0) { kq_scale<2 * c>(w0, w1, w2, s0, m0); kq_scale<2 * c + 1>(w0, w1, w2, s1, m1); }
            else        { kq_scale<4 + 2 * c>(w0, w1, w2, s0, m0); kq_scale<5 + 2 * c>(w0, w1, w2, s1, m1); }
            simd<uint32_t, 128> lo = (q[su][c] & 0x0F0F0F0Fu) | (((qh[su] >> (2 * ch)) & 0x01010101u) << 4);
            sub_apply<M, 0>(lo, s0 * df[su], m0 * mf[su], cov, acc[su], xc);
            simd<uint32_t, 128> hi = ((q[su][c] >> 4) & 0x0F0F0F0Fu) | (((qh[su] >> (2 * ch + 1)) & 0x01010101u) << 4);
            sub_apply<M, 32>(hi, s1 * df[su], m1 * mf[su], cov, acc[su], xc);
        }
    });
#pragma unroll
    for (int su = 0; su < NS; ++su) {
        sfor<0, M>([&](auto R) {
            constexpr int r = decltype(R)::value;
            if ((cov >> r) & 1u) slm_block_store<float, 16>((uint32_t)(((su * 16 + lid) * M + r) * 64), acc[su].template select<16, 1>(r * 16));
        });
    }
    barrier();
    if (kq == 0) {
#pragma unroll
        for (int su = 0; su < NS; ++su) {
            const int i0 = t * T3 * NS + (st * NS + su) * 16;
            sfor<0, M>([&](auto R) {
                constexpr int r = decltype(R)::value;
                if ((cov >> r) & 1u) {
                    const uint32_t sb = (uint32_t)(su * 16 * M * 64);
                    simd<float, 16> v = slm_block_load<float, 16>(sb + (uint32_t)((lid * M + r) * 64));
#pragma unroll
                    for (int kk = 1; kk < 4; ++kk) v = v + slm_block_load<float, 16>(sb + (uint32_t)(((lid + kk) * M + r) * 64));
#pragma unroll 1
                    for (uint32_t sl = cslot[r]; sl != 0u; sl &= sl - 1u)
                        if constexpr ((FL & FL_FUSE) != 0)
                            block_store<float, 16>(P + ((size_t)r * 9 + __builtin_ctz(sl)) * HIDDEN + i0, v,
                                                   properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::write_back>});
                        else
                            block_store<float, 16>(P + ((size_t)r * 9 + __builtin_ctz(sl)) * HIDDEN + i0, v);
                }
            });
        }
    }
    if constexpr ((FL & FL_FUSE) != 0) {
        // Fused combine: the last of the U live work-groups of output tile t (ticket tc[t], reset by that WG) runs
        // launch 4's expression for the tile's T3 * NS outputs of every row (same code, same order -> same bits).
        if (kq == 0) fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
        barrier();
        if (lid == 0) {
            simd<uint32_t, 1> tk = atomic_update<atomic_op::inc, uint32_t, 1>(tc + t, simd<uint32_t, 1>(0), simd_mask<1>(1));
            slm_scalar_store<uint32_t>(0u, tk[0]);
        }
        barrier();
        if (slm_scalar_load<uint32_t>(0u) == U - 1u) {       // uniform per work-group
            if (lid == 0)
                atomic_update<atomic_op::store, uint32_t, 1>(tc + t, simd<uint32_t, 1>(0), simd<uint32_t, 1>(0), simd_mask<1>(1));
            fence<memory_kind::global, fence_flush_op::invalidate, fence_scope::gpu>();
            constexpr int NI = M * (T3 * NS / 16);
#pragma unroll 1
            for (int wi = lid; wi < NI; wi += 16) {
                const int r = wi / (T3 * NS / 16), ic = t * T3 * NS + (wi % (T3 * NS / 16)) * 16;
                constexpr auto UC = properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>};
                simd<float, 8> wj = block_load<float, 8>(wgt + r * TOPK);
                simd<float, 16> comb = (float)wj[0] * block_load<float, 16>(P + ((size_t)r * 9 + 0) * HIDDEN + ic, UC);
#pragma unroll
                for (int j = 1; j < TOPK; ++j) comb = comb + (float)wj[j] * block_load<float, 16>(P + ((size_t)r * 9 + j) * HIDDEN + ic, UC);
                simd<float, 16> ps = block_load<float, 16>(P + ((size_t)r * 9 + 8) * HIDDEN + ic);
                block_store<float, 16>(out + (size_t)r * HIDDEN + ic, comb + ps * ssc[r]);
            }
        }
    }
}

template <int M, int NS, int FL = 0>
sycl::event launch3_fmv(sycl::queue& q, const sycl::half* dd, const sycl::half* ddm, const uint8_t* dsc, const uint8_t* dqh,
                        const uint8_t* dqs, const float* act, uint8_t* ws, const float* wgt = nullptr,
                        const float* ssc = nullptr, float* out = nullptr) {
    float* P = (float*)(ws + WS_P);
    const uint32_t* lst = (const uint32_t*)(ws + WS_LST);
    uint32_t* tc = (uint32_t*)(ws + WS_TC);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)M * TOPK * (NT3 / NS) * 16, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<16 * M * 64 * NS>();
            l3_fmv<M, NS, FL>((int)it.get_group(0), (int)it.get_local_id(0), dd, ddm, dsc, dqh, dqs, act, P, lst, wgt, ssc,
                              out, tc);
        });
    });
}

// ---------------- launch 4: combine ----------------
// out[r][i] = (sum_j wgt[r][j] P[r][j][i], j ascending) + ssc[r] P[r][8][i]. Thread = (row r, 16 outputs).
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
        uint8_t* p = sycl::malloc_device<uint8_t>(WS_BYTES, q);
        if (!p) return nullptr;
        q.memset(p, 0, WS_BYTES).wait();
        g = p;
        gc = new sycl::context(q.get_context());
        gdv = new sycl::device(q.get_device());
    }
    return g;
}

// q4m-dec-A variant knob (LAIATH_Q4M_MOE_ROWS_A, default 0 = the PR #382 kernels; the bench sets it per call batch).
inline int& a_variant() {
    // Unset / 0 = the PR #382 kernels (default OFF until the A/B and contracts pass). 3721 = list-driven L2 / L3 (1)
    // + block-loaded d / dmin (8) + DPAS repeat count = M (128, m = 3 / 5 only) + L1 load batching (512) + no-evict
    // logits publish (1024) + L3 act prefetch (2048).
    static int v = [] { const char* e = laiath_diag_getenv("LAIATH_Q4M_MOE_ROWS_A"); return e ? std::atoi(e) : 0; }();
    return v;
}

inline bool fm_on() {
    // Unset: on, except in a process that requested the exact verify kernels (DFlash2).
    static const bool on = [] {
        const char* e = laiath_diag_getenv("LAIATH_Q4M_MOE_ROWS_FMA");
        return e ? e[0] != '0' : laiath_q4m_exact_verify_latch() == 0;
    }();
    return on;
}

} // namespace fm

} // namespace q4m_moe_kq_rows_dgpu

// Test-only launch mask setter (see g_launch_mask): mask 1..7 sets it, any other value only reads; returns the mask
// in force before the call.
extern "C" LAIATH_API int laiath_qwen4moe_moe_q4k_rows_launch_mask_dgpu(int mask) {
    const int old = q4m_moe_kq_rows_dgpu::g_launch_mask;
    if (mask >= 1 && mask <= 7) q4m_moe_kq_rows_dgpu::g_launch_mask = mask;
    return old;
}

// Bench-only variant setter (q4m-dec-A): v >= 0 sets, v < 0 only reads; returns the variant in force before.
extern "C" LAIATH_API int laiath_qwen4moe_moe_q4k_rows_variant_dgpu(int v) {
    const int old = q4m_moe_kq_rows_dgpu::fm::a_variant();
    if (v >= 0) q4m_moe_kq_rows_dgpu::fm::a_variant() = v;
    return old;
}

// M-row form of laiath_qwen4moe_moe_q4k_decode for the MTP verify and the batched body (2 <= m <= 20); see the file
// comment.
extern "C" LAIATH_API
int laiath_qwen4moe_moe_q4k_decode_rows_dgpu(
    const float* x, const uint16_t* router_w_bf16,
    const uint16_t* gate_d, const uint16_t* gate_dmin, const uint8_t* gate_scales, const uint8_t* gate_qs,
    const uint16_t* up_d, const uint16_t* up_dmin, const uint8_t* up_scales, const uint8_t* up_qs,
    const uint16_t* down_d, const uint16_t* down_dmin, const uint8_t* down_scales,
    const uint8_t* down_qh, const uint8_t* down_qs,
    const uint16_t* sh_gate_sc, const int8_t* sh_gate_va, const uint16_t* sh_up_sc, const int8_t* sh_up_va,
    const uint16_t* sh_down_sc, const int8_t* sh_down_va, const float* shexp_gate_inp,
    float* out, float* logits, int32_t* idx, float* wgt, float* act, float* sha, float* ssc, float* xr,
    int hidden, int ffn, int n_experts, int k, int m)
{
    using namespace q4m_moe_kq_rows_dgpu;
    if (m < 2 || m > M_MAX) return -4;
    if (!x || !router_w_bf16 || !gate_d || !gate_dmin || !gate_scales || !gate_qs || !up_d || !up_dmin
        || !up_scales || !up_qs || !down_d || !down_dmin || !down_scales || !down_qh || !down_qs
        || !sh_gate_sc || !sh_gate_va || !sh_up_sc || !sh_up_va || !sh_down_sc || !sh_down_va
        || !shexp_gate_inp || !out || !logits || !idx || !wgt || !act || !sha || !ssc || !xr) return -4;
    if (hidden != HIDDEN || ffn != FFN || n_experts != NEXP || k != TOPK) return -4;
    // Same alignment rules as the m = 1 kernel; every per-row offset keeps them (row strides are multiples of 32 B,
    // ssc is read / written as scalar f32).
    const uintptr_t a16 = (uintptr_t)x | (uintptr_t)router_w_bf16 | (uintptr_t)shexp_gate_inp | (uintptr_t)down_qh
        | (uintptr_t)down_qs | (uintptr_t)sh_gate_va | (uintptr_t)sh_up_va | (uintptr_t)sh_down_va
        | (uintptr_t)idx | (uintptr_t)wgt | (uintptr_t)act | (uintptr_t)sha | (uintptr_t)xr | (uintptr_t)logits
        | (uintptr_t)gate_qs | (uintptr_t)up_qs;
    const uintptr_t a8 = (uintptr_t)down_scales;
    const uintptr_t a4 = (uintptr_t)gate_scales | (uintptr_t)up_scales | (uintptr_t)down_d | (uintptr_t)down_dmin
        | (uintptr_t)out | (uintptr_t)ssc;
    const uintptr_t a2 = (uintptr_t)gate_d | (uintptr_t)gate_dmin | (uintptr_t)up_d | (uintptr_t)up_dmin;
    const uintptr_t a32 = (uintptr_t)sh_gate_sc | (uintptr_t)sh_up_sc | (uintptr_t)sh_down_sc;
    if ((a16 & 15) || (a8 & 7) || (a4 & 3) || (a2 & 1) || (a32 & 31)) return -4;
    try {
        sycl::queue& q = get_queue();
        auto H = [](const uint16_t* p) { return reinterpret_cast<const sycl::half*>(p); };
        // Integer ticket counters of this file (independent of the m = 1 kernel's): one word per row group (word 0
        // shared with the offload route / experts entries below, which run the same L1 / L2 at m <= 5).
        uint32_t* ctr = file_ctr(q);
        if (!ctr) return -1;
#define Q4M_KQ_ROWS_CASE(MM) case MM: launch_all<MM>(q, x, router_w_bf16, H(gate_d), H(gate_dmin), gate_scales, gate_qs, \
            H(up_d), H(up_dmin), up_scales, up_qs, H(down_d), H(down_dmin), down_scales, down_qh, down_qs, \
            sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp, \
            out, logits, idx, wgt, act, sha, ssc, xr, ctr); break;
#define Q4M_KQ_L1G_CASE(TT) case TT: launch1g<TT>(q, ng, x, router_w_bf16, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, \
            shexp_gate_inp, logits, sha, ssc, xr, ctr, idx, wgt); break;
#define Q4M_KQ_L2_CASE(MM) case MM: launch2<MM>(q, H(gate_d), H(gate_dmin), gate_scales, gate_qs, H(up_d), H(up_dmin), \
            up_scales, up_qs, xr, idx, act, ctr, ng); break;
#define Q4M_KQ_L2G_CASE(TT) case TT: launch2g<G2, TT>(q, ng2, ng, H(gate_d), H(gate_dmin), gate_scales, gate_qs, H(up_d), \
            H(up_dmin), up_scales, up_qs, xr, idx, act, ctr); break;
        if (m <= fm::MP && fm::fm_on()) {
            // FMA union path (relaxed contract): launch 1 of the bit-equal path, then the union-major launches 2 / 3.
            uint8_t* ws = fm::ws_buf(q);
            if (!ws) return -1;
            // Launch 1 as ONE row group for every m <= 8 (router / shared gate-up weights read once; each row runs the
            // same per-row code for every M, so row r stays independent of m).
            const int ng = 1;
            uint16_t* xpw = (uint16_t*)(ws + fm::WS_XP);
            float* xsw = (float*)(ws + fm::WS_XS);
            int av = fm::a_variant();
            uint32_t* lstw = (uint32_t*)(ws + fm::WS_LST);
            if (((uintptr_t)gate_qs | (uintptr_t)up_qs | (uintptr_t)down_qs | (uintptr_t)down_qh) & 63) av &= ~fm::FL_Q2D;
            if (((uintptr_t)gate_d | (uintptr_t)gate_dmin | (uintptr_t)up_d | (uintptr_t)up_dmin | (uintptr_t)down_d
                 | (uintptr_t)down_dmin) & 15) av &= ~fm::FL_BS;
            // q4m-dec-H: XP only at m <= 5 (bench, card 97:00, real w7 / w8 routing: m7 3593 125.2 vs 3081 120.6 us, m8 136.1
            // vs 130.3; m5 3593 98.6 vs 3081 99.2) -- the L1 load batching costs GRF at M 6..8.
            // abl: 8 L1 load batching (XP, av 512), 16 no-evict publish (NOEV, av 1024), 32 launch 3 FL_XA (av 2048);
            // bench-only L1 ablations 1 / 2 / 4 (outputs invalid) come from av bits 16 / 17 / 18 ONLY. (They used to
            // be av 64 / 128 / 256, so FL_RC = 128 also switched on ablation 2 = "router WGs skip the top-k tail":
            // idx / wgt / the expert list were never written and launches 2 / 3 ran on the previous call's list.)
            const int abl = ((av >> 6) & 56) | ((av >> 16) & 7);
            const int fl2 = av & (fm::FL_BS | fm::FL_Q2D | fm::FL_RC);
            const int fl3 = av & (fm::FL_BS | fm::FL_Q2D | fm::FL_FUSE) | ((abl & 32) ? fm::FL_XA : 0);
            if (g_launch_mask & 1) {
                switch (m) {
#define Q4M_KQ_FM_L1(MM) case MM: if ((av & 1) && (abl & 8) && MM <= 5) fm::launch1f_l<MM, true>(q, x, router_w_bf16, sh_gate_sc, sh_gate_va, sh_up_sc, \
                    sh_up_va, shexp_gate_inp, logits, sha, ssc, xr, ctr, idx, wgt, xpw, xsw, lstw, abl); \
                    else if (av & 1) fm::launch1f_l<MM>(q, x, router_w_bf16, sh_gate_sc, sh_gate_va, sh_up_sc, \
                    sh_up_va, shexp_gate_inp, logits, sha, ssc, xr, ctr, idx, wgt, xpw, xsw, lstw, abl); \
                    else fm::launch1f<MM>(q, x, router_w_bf16, sh_gate_sc, sh_gate_va, sh_up_sc, \
                    sh_up_va, shexp_gate_inp, logits, sha, ssc, xr, ctr, idx, wgt, xpw, xsw); break;
                    Q4M_KQ_FM_L1(2)
                    Q4M_KQ_FM_L1(3)
                    Q4M_KQ_FM_L1(4)
                    Q4M_KQ_FM_L1(5)
                    Q4M_KQ_FM_L1(6)
                    Q4M_KQ_FM_L1(7)
                    Q4M_KQ_FM_L1(8)
#undef Q4M_KQ_FM_L1
                    default: return -4;
                }
            }
            if (laiath_prof_on()) laiath_prof_mark("q4k_rows_L1", 11, 0);
#define Q4M_KQ_FM_L2A(MM, F) case F: fm::launch2_dpv<(MM > 5 ? 5 : MM), 1, F>(q, H(gate_d), H(gate_dmin), gate_scales, gate_qs, \
                H(up_d), H(up_dmin), up_scales, up_qs, act, ctr, ng, sh_down_sc, sh_down_va, sha, ws); break;
#define Q4M_KQ_FM_L2F(MM) switch ((MM == 2 || MM == 4) ? (fl2 & ~fm::FL_RC) : fl2) { Q4M_KQ_FM_L2A(MM, 8) Q4M_KQ_FM_L2A(MM, 16) Q4M_KQ_FM_L2A(MM, 24) Q4M_KQ_FM_L2A(MM, 136) \
                default: fm::launch2_dpv<MM, 1>(q, H(gate_d), H(gate_dmin), gate_scales, gate_qs, H(up_d), H(up_dmin), up_scales, up_qs, act, ctr, ng, sh_down_sc, sh_down_va, sha, ws); break; }
#define Q4M_KQ_FM_L3A(MM, F) case F: fm::launch3_fmv<(MM > 5 ? 5 : MM), 1, F>(q, H(down_d), H(down_dmin), down_scales, down_qh, \
                down_qs, act, ws, wgt, ssc, out); break;
#define Q4M_KQ_FM_L3F(MM) switch (fl3) { Q4M_KQ_FM_L3A(MM, 8) Q4M_KQ_FM_L3A(MM, 16) Q4M_KQ_FM_L3A(MM, 24) Q4M_KQ_FM_L3A(MM, 32) \
                Q4M_KQ_FM_L3A(MM, 40) Q4M_KQ_FM_L3A(MM, 48) Q4M_KQ_FM_L3A(MM, 56) Q4M_KQ_FM_L3A(MM, 72) \
                Q4M_KQ_FM_L3A(MM, 104) Q4M_KQ_FM_L3A(MM, 88) \
                default: fm::launch3_fmv<MM, 1>(q, H(down_d), H(down_dmin), down_scales, down_qh, down_qs, act, ws); break; }
#define Q4M_KQ_FM_CASE(MM) case MM: \
            if (g_launch_mask & 2) { \
                if (!(av & 1)) fm::launch2_dp<MM>(q, H(gate_d), H(gate_dmin), gate_scales, gate_qs, H(up_d), H(up_dmin), \
                    up_scales, up_qs, idx, act, ctr, ng, sh_down_sc, sh_down_va, sha, ws); \
                else if (av & 2) fm::launch2_dpv<MM, 2>(q, H(gate_d), H(gate_dmin), gate_scales, gate_qs, H(up_d), H(up_dmin), \
                    up_scales, up_qs, act, ctr, ng, sh_down_sc, sh_down_va, sha, ws); \
                else if (MM > 5 || fl2 == 0) fm::launch2_dpv<MM, 1>(q, H(gate_d), H(gate_dmin), gate_scales, gate_qs, H(up_d), H(up_dmin), \
                    up_scales, up_qs, act, ctr, ng, sh_down_sc, sh_down_va, sha, ws); \
                else Q4M_KQ_FM_L2F(MM) } \
            if (laiath_prof_on()) laiath_prof_mark("q4k_rows_L2", 11, 0); \
            if (g_launch_mask & 4) { \
                if (!(av & 1)) fm::launch3_fm<MM>(q, H(down_d), H(down_dmin), down_scales, down_qh, down_qs, idx, act, ws); \
                else if (av & 4) fm::launch3_fmv<MM, 2>(q, H(down_d), H(down_dmin), down_scales, down_qh, down_qs, act, ws); \
                else if (MM > 5 || fl3 == 0) fm::launch3_fmv<MM, 1>(q, H(down_d), H(down_dmin), down_scales, down_qh, down_qs, act, ws); \
                else Q4M_KQ_FM_L3F(MM) \
                if (!(av & 1) || (av & 4) || MM > 5 || !(fl3 & fm::FL_FUSE)) fm::launch4_fm(q, MM, wgt, ssc, out, ws); } \
            break;
            switch (m) {
                Q4M_KQ_FM_CASE(2)
                Q4M_KQ_FM_CASE(3)
                Q4M_KQ_FM_CASE(4)
                Q4M_KQ_FM_CASE(5)
                Q4M_KQ_FM_CASE(6)
                Q4M_KQ_FM_CASE(7)
                Q4M_KQ_FM_CASE(8)
                default: return -4;
            }
#undef Q4M_KQ_FM_CASE
#undef Q4M_KQ_FM_L2A
#undef Q4M_KQ_FM_L2F
#undef Q4M_KQ_FM_L3A
#undef Q4M_KQ_FM_L3F
        } else if (m <= GROUP) {
            switch (m) {
                Q4M_KQ_ROWS_CASE(2)
                Q4M_KQ_ROWS_CASE(3)
                Q4M_KQ_ROWS_CASE(4)
                Q4M_KQ_ROWS_CASE(5)
                default: return -4;
            }
        } else {
            // m in 6..20: launch 1 in ng = ceil(m / 5) row groups (the M <= 5 body), launch 2 in L2 groups of up to
            // G2 = 8 rows (t263), launch 3 one thread per (output, row).
            const int ng = (m + GROUP - 1) / GROUP;
            if (g_launch_mask & 1) {
                switch (m - GROUP * (ng - 1)) {
                    Q4M_KQ_L1G_CASE(1)
                    Q4M_KQ_L1G_CASE(2)
                    Q4M_KQ_L1G_CASE(3)
                    Q4M_KQ_L1G_CASE(4)
                    Q4M_KQ_L1G_CASE(5)
                    default: return -4;
                }
            }
            if (g_launch_mask & 2) {
                if (m <= G2) {
                    switch (m) {
                        Q4M_KQ_L2_CASE(6)
                        Q4M_KQ_L2_CASE(7)
                        Q4M_KQ_L2_CASE(8)
                        default: return -4;
                    }
                } else {
                    const int ng2 = (m + G2 - 1) / G2;
                    switch (m - G2 * (ng2 - 1)) {
                        Q4M_KQ_L2G_CASE(1)
                        Q4M_KQ_L2G_CASE(2)
                        Q4M_KQ_L2G_CASE(3)
                        Q4M_KQ_L2G_CASE(4)
                        Q4M_KQ_L2G_CASE(5)
                        Q4M_KQ_L2G_CASE(6)
                        Q4M_KQ_L2G_CASE(7)
                        Q4M_KQ_L2G_CASE(8)
                        default: return -4;
                    }
                }
            }
            if (g_launch_mask & 4)
                launch3g(q, ng, m, H(down_d), H(down_dmin), down_scales, down_qh, down_qs, sh_down_sc, sh_down_va,
                         idx, wgt, act, sha, ssc, out);
        }
#undef Q4M_KQ_ROWS_CASE
#undef Q4M_KQ_L1G_CASE
#undef Q4M_KQ_L2_CASE
#undef Q4M_KQ_L2G_CASE
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q4k decode rows error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q4k decode rows error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q4k decode rows unknown foreign exception\n"); return -3;
    }
}

// ============================ expert-offload pair (KD1) ============================
// New entries rather than an extended laiath_qwen4moe_moe_q4k_decode[_rows]: the existing signatures are called by
// the resident arms (forward/qwen4moe_moe.rs) and have no slot for a record table; a null-router sentinel or a mode
// argument would change their -4 contract and every caller. Performance first: these entries run the same templated
// device code as the resident rows kernel (PTR only changes addresses), so the offload decode keeps the resident
// fast-tier launch shapes; variant count: one route + one experts symbol per band.

// Route half (1 <= m <= 5): L1 of laiath_qwen4moe_moe_q4k_decode_rows_dgpu -> logits, idx, wgt, sha, ssc, xr (= bf16(x),
// read by the experts half) of every row. Scratch row layout as the rows kernel. Same -4 / -1..-3 contract.
extern "C" LAIATH_API
int laiath_qwen4moe_moe_q4k_route_dgpu(
    const float* x, const uint16_t* router_w_bf16,
    const uint16_t* sh_gate_sc, const int8_t* sh_gate_va, const uint16_t* sh_up_sc, const int8_t* sh_up_va,
    const float* shexp_gate_inp, float* logits, int32_t* idx, float* wgt, float* sha, float* ssc, float* xr,
    int hidden, int ffn, int n_experts, int k, int m)
{
    using namespace q4m_moe_kq_rows_dgpu;
    if (m < 1 || m > GROUP) return -4;  // offload pair: 1 <= m <= 5 (the M <= 5 body)
    if (!x || !router_w_bf16 || !sh_gate_sc || !sh_gate_va || !sh_up_sc || !sh_up_va || !shexp_gate_inp
        || !logits || !idx || !wgt || !sha || !ssc || !xr) return -4;
    if (hidden != HIDDEN || ffn != FFN || n_experts != NEXP || k != TOPK) return -4;
    const uintptr_t a16 = (uintptr_t)x | (uintptr_t)router_w_bf16 | (uintptr_t)shexp_gate_inp | (uintptr_t)sh_gate_va
        | (uintptr_t)sh_up_va | (uintptr_t)idx | (uintptr_t)wgt | (uintptr_t)sha | (uintptr_t)xr | (uintptr_t)logits;
    const uintptr_t a4 = (uintptr_t)ssc;
    const uintptr_t a32 = (uintptr_t)sh_gate_sc | (uintptr_t)sh_up_sc;
    if ((a16 & 15) || (a4 & 3) || (a32 & 31)) return -4;
    try {
        sycl::queue& q = get_queue();
        uint32_t* ctr = file_ctr(q);
        if (!ctr) return -1;
#define Q4M_KQ_ROUTE_CASE(MM) case MM: launch1<MM>(q, x, router_w_bf16, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, \
            shexp_gate_inp, logits, sha, ssc, xr, ctr, idx, wgt); break;
        switch (m) {
            Q4M_KQ_ROUTE_CASE(1)
            Q4M_KQ_ROUTE_CASE(2)
            Q4M_KQ_ROUTE_CASE(3)
            Q4M_KQ_ROUTE_CASE(4)
            Q4M_KQ_ROUTE_CASE(5)
            default: return -4;
        }
#undef Q4M_KQ_ROUTE_CASE
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q4k route error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q4k route error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q4k route unknown foreign exception\n"); return -3;
    }
}

// Experts half (1 <= m <= 5): L2 (routed Q4_K gate/up swiglu over xr) + L3 (Q5_K down, fixed slot-order weighted sum,
// + ssc * Q8_0 shared down; no residual), idx / wgt / sha / ssc / xr from the route's scratch, the routed weights
// from rec (device-readable [m * 8] table, entry t*8 + j = C-PTR record of expert idx[t*8 + j], every record 64 B
// aligned and REC_BYTES long). out row r == laiath_qwen4moe_moe_q4k_decode on row r, bit for bit.
// C-NULL (WP-S1q6): a 0 entry of rec = slot computed on the CPU, contributing 0 (same rule and device code as
// laiath_qwen4moe_moe_q4k_experts in esimd_qwen4moe_moe_kq_rows.cpp, which the Rust offload wrapper calls on every
// device); a table with no 0 entry is bit-identical to the pre-C-NULL kernel.
extern "C" LAIATH_API
int laiath_qwen4moe_moe_q4k_experts_dgpu(
    const uint8_t* const* rec, const uint16_t* sh_down_sc, const int8_t* sh_down_va,
    float* out, const int32_t* idx, const float* wgt, float* act, const float* sha, const float* ssc, const float* xr,
    int hidden, int ffn, int n_experts, int k, int m)
{
    using namespace q4m_moe_kq_rows_dgpu;
    if (m < 1 || m > GROUP) return -4;  // offload pair: 1 <= m <= 5 (the M <= 5 body)
    if (!rec || !sh_down_sc || !sh_down_va || !out || !idx || !wgt || !act || !sha || !ssc || !xr) return -4;
    if (hidden != HIDDEN || ffn != FFN || n_experts != NEXP || k != TOPK) return -4;
    const uintptr_t a16 = (uintptr_t)sh_down_va | (uintptr_t)idx | (uintptr_t)wgt | (uintptr_t)act | (uintptr_t)sha
        | (uintptr_t)xr;
    const uintptr_t a8 = (uintptr_t)rec;
    const uintptr_t a4 = (uintptr_t)out | (uintptr_t)ssc;
    const uintptr_t a32 = (uintptr_t)sh_down_sc;
    if ((a16 & 15) || (a8 & 7) || (a4 & 3) || (a32 & 31)) return -4;
    try {
        sycl::queue& q = get_queue();
        uint32_t* ctr = file_ctr(q);
        if (!ctr) return -1;
#define Q4M_KQ_EXP_CASE(MM) case MM: experts_all<MM>(q, rec, sh_down_sc, sh_down_va, out, idx, wgt, act, sha, ssc, xr, \
            ctr); break;
        switch (m) {
            Q4M_KQ_EXP_CASE(1)
            Q4M_KQ_EXP_CASE(2)
            Q4M_KQ_EXP_CASE(3)
            Q4M_KQ_EXP_CASE(4)
            Q4M_KQ_EXP_CASE(5)
            default: return -4;
        }
#undef Q4M_KQ_EXP_CASE
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q4k experts error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q4k experts error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q4k experts unknown foreign exception\n"); return -3;
    }
}
