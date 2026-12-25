// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe MTP verify MoE block of a Q4_K gate/up, Q5_K down, Q8_0 shared-expert layer (layers 8-31) for M = 1..80
// token rows in THREE launches (S2 perf r3, MoE m-row track). m <= 5: launch*<m>; m = 6..30 (M_MAX): launch 1 and 3 of
// the R-row path with the row-group launch 2 (launch2g, see "Row groups" below); m = 31..80: the R-row path at the end
// of the namespace (MTP batch, KB2: expert union over all rows). Qwen4Moe only.
// New file: the M = 1 AR kernel (esimd_qwen4moe_moe_kq_decode.cpp) is not touched.
//
// Row contract: row r of this call equals laiath_qwen4moe_moe_q4k_decode (the AR m = 1 kernel) on row r BIT FOR BIT.
// Every per-row value is computed by the same operations in the same order as the m = 1 kernel; only the weight
// loads are shared between rows:
//   L1 (K-split WGs, fixed-order SLM reduce): group 0: shexp gate_inp dot + sigmoid -> ssc[r], xr[r] = bf16(x[r]) |
//      router WGs: each weight slice loaded once, the M rows' partial dots computed from it | shexp gate+up Q8_0
//      rows loaded once, M rows' swiglu -> sha[r]. The last router WG to arrive (integer ticket, one counter per
//      call) runs the exact top-8 + softmax of every row and publishes idx[r] / wgt[r].
//   L2 (K-split over the 8 Q4_K blocks): work item = (row r, slot j, 2 ffn rows). The item runs only when expert
//      e = idx[r][j] is not selected by any row r' < r (the first selector owns the expert): it loads e's gate/up
//      blocks once and computes act[r''][j''] for every row r'' >= r that selected e (at slot j''). Uniform per WG.
//   L3 (M x 2048 threads): output element i of row r: thread (i, r) = id i * M + r runs the m = 1 launch-3 body for
//      row r (verbatim code, so bit-equal); the M rows of output i are adjacent threads, so a down row two rows share
//      (and the shared-expert down row) is read by neighbouring threads and the second read hits the cache
//      (K-M12; LAIATH_Q4M_MOE_ROWS_L3SPLIT=0 restores the m <= 5 row loop: thread i runs rows 0 .. M-1 in turn).
// Row groups (KD-MOE, #323): m <= GROUP (5) runs the launches above as one group (the pre-KD-MOE kernels, unchanged).
//   m in 6..M_MAX (30) runs launch 2 as ng = ceil(m / 5) row groups g (rows [5 g, 5 g + 5), the last group the
//   m - 5 (ng - 1) rest) in ONE launch (a grid dimension): each group runs the M <= 5 L2 body on its own rows and
//   scratch rows, so every row's operations and their order are those of the M <= 5 kernel (row r bit-equal to the
//   m = 1 kernel). Expert weights are shared inside a group only (expert union per group: ceil(m / 5) reads of an
//   expert the groups share), but the unrolled <= 5-row body overlaps the rows' loads and math where the R-row L2
//   walks an expert's rows one by one: measured on PTL (bench_kq2, 2026-12-12) R = 12 L2 1339 -> 1014 us
//   (independent rows) and 730 -> 472 us (3-row sessions); the R-row L2 wins from R = 40 (independent rows), hence
//   the cap 30. Launch 1 and launch 3 of these m are the R-row path's (launch1_rt: same per-row values, no spill;
//   its ticket word ctr[0] is reset by group 0's L2 WG 0, every other group's WG 0 resets its unused word ctr[g]).
// Layouts: x f32 [M][2048]; out f32 [M][2048]. Scratch per row r (caller-owned, device): logits r*256, idx / wgt
// r*8, act r*4096, sha r*512, ssc r, xr r*2048 (the m = 1 scratch of row r). No zeroing needed.
// Only hidden 2048, ffn 512, n_experts 256, k 8, 1 <= m <= 80 (m = 1 equals the AR kernel); any other shape, a
// null or misaligned pointer returns -4 without launching. -1/-2/-3 SYCL / std / foreign exception.
// Deterministic: fixed-order reductions, the only atomics are the integer ticket counters (one word per row group,
// in this file's own device buffer; reset by L2 every call).
//
// Expert-offload pair (task 12-10-qwen4-moe-offload-16g KD1, plan C-PTR / C-EQ), 1 <= m <= 5, same device code:
//   laiath_qwen4moe_moe_q4k_route   = L1 alone (its last router WG already runs the top-8): logits, idx, wgt, sha,
//                                     ssc, xr of every row. The ticket test is mod G_R (each L1 adds exactly G_R), so
//                                     a route with no experts call after it leaves the next route correct.
//   laiath_qwen4moe_moe_q4k_experts = L2 + L3 with the routed weights read through the record table rec[t*8 + j] =
//                                     C-PTR record of expert idx[t*8 + j] ([gate Q4_K SOA d, dmin, scales, qs]
//                                     [up Q4_K SOA][down Q5_K SOA d, dmin, scales, qh, qs]) instead of plane + e.
// The PTR template flag only changes the address of each weight load (record + plane offset, expert index 0); every
// arithmetic expression is the resident one, so row r equals the m = 1 kernel bit for bit.
#pragma clang fp contract(off) reassociate(off)
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include "ffi.h"
#include "exec_ctx.h"
#include "qwen4moe_moe_union.h"

extern sycl::queue& get_queue();

namespace q4m_moe_kq_rows {

using namespace sycl::ext::intel::esimd;

constexpr int HIDDEN = 2048, FFN = 512, NEXP = 256, TOPK = 8;
constexpr int GROUP = 5;     // rows of one row group: the M <= 5 body
constexpr int M_MAX = 30;    // row cap of the row-group launch 2 (6 row groups); m > M_MAX: the R-row L2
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
constexpr int KS2 = 4, RPT = 2, RPW2 = 2;                      // launch 2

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

// Launch-1 work-group `grp` (0 .. NG1) of one row group of M rows (pointers at the group's row 0, ticket word of
// the group). SLM: one 32 B partial slot per (thread, row), offset (lid * M + r) * 32, within WG_T1 * M * 32 B.
template <int M>
ESIMD_INLINE void l1_body(int grp, int lid, const float* x, const uint16_t* router_w,
                          const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                          const float* gate_inp, float* logits, float* sha, float* ssc, float* xr,
                          uint32_t* ctr, int* idx_out, float* wgt_out) {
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
                    xv[u] = bf16r<64>(block_load<float, 64>(x + (size_t)r * HIDDEN + c0 + u * 64));
                    block_store<float, 64>(xr + (size_t)r * HIDDEN + c0 + u * 64, xv[u]);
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
                acc += wf * bf16r<64>(xv);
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
        if ((tk0 & (uint32_t)(G_R - 1)) == (uint32_t)(G_R - 1) && lid < M) {
            fence<memory_kind::global, fence_flush_op::invalidate, fence_scope::gpu>();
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
            }
        }
    }
}

template <int M>
sycl::event launch1(sycl::queue& q, const float* x, const uint16_t* router_w,
                    const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                    const float* gate_inp, float* logits, float* sha, float* ssc, float* xr,
                    uint32_t* ctr, int* idx_out, float* wgt_out) {
    LAIATH_COUNT_SUBMIT();
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)NG1 * WG_T1, (size_t)WG_T1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<WG_T1 * M * 32>();
            l1_body<M>((int)it.get_group(0), (int)it.get_local_id(0), x, router_w, sg_s, sg_v, su_s, su_v, gate_inp,
                       logits, sha, ssc, xr, ctr, idx_out, wgt_out);
        });
    });
}

// ============================ launch 2 ============================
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
template <int M, bool PTR = false>
ESIMD_INLINE void l2_body(int grp, int lid, const sycl::half* gd0, const sycl::half* gdm0, const uint8_t* gsc0,
                          const uint8_t* gqs0, const sycl::half* ud0, const sycl::half* udm0, const uint8_t* usc0,
                          const uint8_t* uqs0, const float* xr, const int* idx, float* act, uint32_t* ctr,
                          const uint8_t* const* rec = nullptr) {
    constexpr int KS = KS2;
    constexpr int BPT = BPT2;
    if (grp == 0 && lid == 0)
        atomic_update<atomic_op::store, uint32_t, 1>(ctr, simd<uint32_t, 1>(0), simd<uint32_t, 1>(0), simd_mask<1>(1));
    const int item = grp * RPW2 + lid / KS;
    const int rs = item / ITEMS_PER_SLOT;                // (row, slot) pair, uniform in the WG
    const int r = rs / TOPK;
    const int j = rs % TOPK;
    const int r0 = (item % ITEMS_PER_SLOT) * RPT;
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
    if (owned_earlier<M>(ids, rs, e)) return;              // uniform in the WG: no barrier is skipped by part of it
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

template <int M, bool PTR = false>
sycl::event launch2(sycl::queue& q, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc, const uint8_t* gqs,
                    const sycl::half* ud, const sycl::half* udm, const uint8_t* usc, const uint8_t* uqs,
                    const float* xr, const int* idx, float* act, uint32_t* ctr, const uint8_t* const* rec = nullptr) {
    LAIATH_COUNT_SUBMIT();
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)n_wg2<M>() * WG_T2, (size_t)WG_T2), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<WG_T2 * RPT * M * 32>();
            l2_body<M, PTR>((int)it.get_group(0), (int)it.get_local_id(0), gd, gdm, gsc, gqs, ud, udm, usc, uqs, xr, idx,
                            act, ctr, rec);
        });
    });
}

// Row-group form: groups 0 .. ng - 2 of GROUP rows (n_wg2<GROUP> WGs each), then the last group of T rows; each
// group's experts are shared inside the group only (the M <= 5 body), its ticket word ctr[g] reset by its WG 0.
template <int T>
sycl::event launch2g(sycl::queue& q, int ng, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc, const uint8_t* gqs,
                     const sycl::half* ud, const sycl::half* udm, const uint8_t* usc, const uint8_t* uqs,
                     const float* xr, const int* idx, float* act, uint32_t* ctr) {
    constexpr int N5 = n_wg2<GROUP>();
    const size_t n_wg = (size_t)(ng - 1) * N5 + n_wg2<T>();
    LAIATH_COUNT_SUBMIT();
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(n_wg * WG_T2, (size_t)WG_T2), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<WG_T2 * RPT * GROUP * 32>();
            const int g = (int)it.get_group(0);
            const int gg = (g / N5 < ng - 1) ? g / N5 : ng - 1;
            const int lg = g - gg * N5;
            const size_t r0 = (size_t)gg * GROUP;
            const int lid = (int)it.get_local_id(0);
            if (gg < ng - 1)
                l2_body<GROUP>(lg, lid, gd, gdm, gsc, gqs, ud, udm, usc, uqs, xr + r0 * HIDDEN, idx + r0 * TOPK,
                               act + r0 * TOPK * FFN, ctr + gg);
            else
                l2_body<T>(lg, lid, gd, gdm, gsc, gqs, ud, udm, usc, uqs, xr + r0 * HIDDEN, idx + r0 * TOPK,
                           act + r0 * TOPK * FFN, ctr + gg);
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
#pragma unroll 1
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
        LAIATH_COUNT_SUBMIT();
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>((size_t)HIDDEN * M), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                const int g = (int)id[0];
                l3_row_m1<PTR>(g / M, g % M, d_g, dmin_g, scales_g, qh_g, qs_g, shd_s, shd_v, idx_b, wgt_b, act_b, sha_b,
                               ssc_b, out_b, rec);
            });
        });
    }
    LAIATH_COUNT_SUBMIT();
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

// TEST ONLY launch mask (bit 0 L1, bit 1 L2, bit 2 L3; default 7): lets a timing test run one launch alone on the
// scratch a full call left (not an env: one process times every launch).
static int g_launch_mask = 7;

// ---- expert-offload pair (KD1) ----
template <int M>
void experts_all(sycl::queue& q, const uint8_t* const* rec, const void* sds, const void* sdv, float* out,
                 const int* idx, const float* wgt, float* act, const float* sha, const float* ssc, const float* xr,
                 uint32_t* ctr) {
    // Plane-base arguments are unused in record mode (every routed address comes from rec).
    launch2<M, true>(q, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, xr, idx, act, ctr, rec);
    launch3<M, true>(q, nullptr, nullptr, nullptr, nullptr, nullptr, sds, sdv, idx, wgt, act, sha, ssc, out, rec);
}

// The file's integer ticket counters: one word per row group (16 words), in one 64 B device allocation per
// (context, device), zeroed at allocation, each reset to 0 by launch 2 every call; nullptr when the allocation fails.
inline uint32_t* file_ctr(sycl::queue& q) {
    if (laiath_exec_tls_ctx) {
        // Multi-card (KD2b, S9 / RT-6): this card's own counters, zeroed at allocation, kept for the context.
        bool fresh = false;
        auto* c = static_cast<uint32_t*>(laiath_ctx_scratch("qwen4moe.moe_kq_rows.ctr", 16 * sizeof(uint32_t), &fresh));
        if (c && fresh) q.memset(c, 0, 16 * sizeof(uint32_t)).wait();
        return c;
    }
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

template <int M>
void launch_all(sycl::queue& q, const float* x, const uint16_t* router_w_bf16,
                const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc, const uint8_t* gqs,
                const sycl::half* ud, const sycl::half* udm, const uint8_t* usc, const uint8_t* uqs,
                const sycl::half* dd, const sycl::half* ddm, const uint8_t* dsc, const uint8_t* dqh, const uint8_t* dqs,
                const void* sgs, const void* sgv, const void* sus, const void* suv, const void* sds, const void* sdv,
                const float* gate_inp, float* out, float* logits, int* idx, float* wgt, float* act, float* sha,
                float* ssc, float* xr, uint32_t* ctr) {
    if (g_launch_mask & 1) launch1<M>(q, x, router_w_bf16, sgs, sgv, sus, suv, gate_inp, logits, sha, ssc, xr, ctr, idx, wgt);
    if (g_launch_mask & 2) launch2<M>(q, gd, gdm, gsc, gqs, ud, udm, usc, uqs, xr, idx, act, ctr);
    if (g_launch_mask & 4) launch3<M>(q, dd, ddm, dsc, dqh, dqs, sds, sdv, idx, wgt, act, sha, ssc, out);
}

// ============================ R-row path (6 <= R <= 80, qwen4moe MTP batch KB2) ============================
// The same three launches with the row count a runtime value: weights stay in registers while the work-item walks
// the rows in tiles of RT1 / RT2 (fixed-order SLM reduce per tile, the m = 1 reduction tree per row), and launch 2
// runs one slice per distinct expert of the union of all rows (qwen4moe_moe_union.h), so each expert's gate/up
// weights are read once per call. Per-row arithmetic is the m-row path's (= the m = 1 kernel's) verbatim.
// Rationale for a second path next to launch*<M> (m <= 5): extending the template to 80 rows would unroll 80-row
// register arrays (spill) and 640-entry ownership scans; the m <= 5 code stays as it is (bit-equal, same speed).
namespace U = q4m_moe_union;
constexpr int R_MAX = U::ROWS_MAX;
constexpr int RT1 = 8;   // launch-1 row tile (SLM slots per thread)
constexpr int RT2 = 8;   // launch-2 row tile
constexpr int L1_SLM_PART = 16 * RT1 * 32;            // WG_T (16) threads x RT1 rows x 32 B
constexpr int L1_SLM_IDS = L1_SLM_PART;                // [R_MAX][8] i32 top-8 ids of the last router WG
constexpr int L1_SLM_FLAG = L1_SLM_IDS + R_MAX * 32;   // "last router WG" flag
constexpr int L1_SLM = L1_SLM_FLAG + 32;

ESIMD_INLINE void topk_row(const float* logits_r, int* idx_r, float* wgt_r, simd<int32_t, 8>& si) {
    const float ninf = -std::numeric_limits<float>::infinity();
    simd<uint32_t, 256> iota;
#pragma unroll
    for (int u = 0; u < 256; u += 16) iota.template select<16, 1>(u) = simd<uint32_t, 16>(0, 1) + (uint32_t)u;
    simd<float, 256> v;
#pragma unroll
    for (int u = 0; u < 4; ++u)
        v.template select<64, 1>(u * 64) = block_load<float, 64>(
            logits_r + u * 64,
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
    block_store<int32_t, 8>(idx_r, si);
    block_store<float, 8>(wgt_r, wv);
}

sycl::event launch1_rt(sycl::queue& q, int R, const float* x, const uint16_t* router_w,
                       const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                       const float* gate_inp, float* logits, float* sha, float* ssc, float* xr,
                       uint32_t* ctr, int* idx_out, float* wgt_out, uint32_t* ub) {
    constexpr int WG_T = RPW * KR;
    constexpr int RPW_S = WG_T / KS1;
    constexpr int SLR = HIDDEN / KR;
    constexpr int SLS = HIDDEN / KS1;
    constexpr int GSL = HIDDEN / GI;
    static_assert(WG_T == 16 && WG_T * RT1 * 32 == L1_SLM_PART, "SLM layout assumes 16 threads");
    constexpr int G_R = NEXP / RPW;
    constexpr int G_S = FFN / RPW_S;
    constexpr int NG = 1 + G_R + G_S;
    LAIATH_COUNT_SUBMIT();
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)NG * WG_T, (size_t)WG_T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<L1_SLM>();
            const int grp = (int)it.get_group(0);
            const int lid = (int)it.get_local_id(0);
            if (grp == 0) {
                const int c0 = lid * GSL;
                simd<float, 64> wv[GSL / 64];
                if (lid < GI) {
#pragma unroll
                    for (int u = 0; u < GSL / 64; ++u) wv[u] = block_load<float, 64>(gate_inp + c0 + u * 64);
                }
#pragma unroll 1
                for (int r0 = 0; r0 < R; r0 += RT1) {
                    if (lid < GI) {
#pragma unroll 1
                        for (int rr = 0; rr < RT1; ++rr) {
                            const int r = r0 + rr;
                            if (r < R) {
                                simd<float, 64> xv[GSL / 64];
#pragma unroll
                                for (int u = 0; u < GSL / 64; ++u) {
                                    xv[u] = bf16r<64>(block_load<float, 64>(x + (size_t)r * HIDDEN + c0 + u * 64));
                                    block_store<float, 64>(xr + (size_t)r * HIDDEN + c0 + u * 64, xv[u]);
                                }
                                simd<float, 64> acc = 0.0f;
#pragma unroll
                                for (int u = 0; u < GSL / 64; ++u) acc += wv[u] * xv[u];
                                simd<float, 8> part = 0.0f;
                                part[0] = detail::sum<float, float, 64>(acc);
                                slm_block_store<float, 8>((uint32_t)(lid * RT1 + rr) * 32u, part);
                            }
                        }
                    }
                    barrier();
                    if (lid < RT1 && r0 + lid < R) {
                        const int r = r0 + lid;
                        float v = 0.0f;
#pragma unroll 1
                        for (int k = 0; k < GI; ++k) v += slm_block_load<float, 8>((uint32_t)(k * RT1 + lid) * 32u)[0];
                        ssc[r] = 1.0f / (1.0f + esimd_exp1(-v));
                    }
                    barrier();
                }
            } else if (grp <= G_R) {
                const int c0 = (lid % KR) * SLR;
                const uint16_t* w = router_w + (size_t)((grp - 1) * RPW + lid / KR) * HIDDEN + c0;
                simd<uint16_t, 64> wu[SLR / 64];
#pragma unroll
                for (int u = 0; u < SLR / 64; ++u) wu[u] = block_load<uint16_t, 64>(w + u * 64, properties{alignment<16>});
#pragma unroll 1
                for (int r0 = 0; r0 < R; r0 += RT1) {
#pragma unroll 1
                    for (int rr = 0; rr < RT1; ++rr) {
                        const int r = r0 + rr;
                        if (r < R) {
                            simd<float, 64> acc = 0.0f;
#pragma unroll
                            for (int u = 0; u < SLR / 64; ++u) {
                                simd<float, 64> xv = block_load<float, 64>(x + (size_t)r * HIDDEN + c0 + u * 64);
                                simd<uint32_t, 64> wi = wu[u];
                                wi <<= 16;
                                simd<float, 64> wf = wi.template bit_cast_view<float>();
                                acc += wf * bf16r<64>(xv);
                            }
                            simd<float, 8> part = 0.0f;
                            part[0] = detail::sum<float, float, 64>(acc);
                            slm_block_store<float, 8>((uint32_t)(lid * RT1 + rr) * 32u, part);
                        }
                    }
                    barrier();
                    if (lid % KR == 0) {
#pragma unroll
                        for (int rr = 0; rr < RT1; ++rr) {
                            const int r = r0 + rr;
                            if (r < R) {
                                float s = 0.0f;
#pragma unroll
                                for (int k = 0; k < KR; ++k) s += slm_block_load<float, 8>((uint32_t)((lid + k) * RT1 + rr) * 32u)[0];
                                logits[(size_t)r * NEXP + (grp - 1) * RPW + lid / KR] = s;
                            }
                        }
                        fence<memory_kind::global, fence_flush_op::evict, fence_scope::gpu>();
                    }
                    barrier();
                }
                // Arrival ticket (one per router WG, free-running, reset by launch 2): the last router WG runs the
                // top-8 of every row (thread lid: rows lid, lid + 16, ..) and then builds the expert union.
                if (lid == 0) {
                    simd<uint32_t, 1> tk = atomic_update<atomic_op::inc, uint32_t, 1>(ctr, simd<uint32_t, 1>(0), simd_mask<1>(1));
                    simd<uint32_t, 8> fl = ((tk[0] & (uint32_t)(G_R - 1)) == (uint32_t)(G_R - 1)) ? 1u : 0u;
                    slm_block_store<uint32_t, 8>((uint32_t)L1_SLM_FLAG, fl);
                }
                barrier();
                const uint32_t last = slm_block_load<uint32_t, 8>((uint32_t)L1_SLM_FLAG)[0];
                if (last) {
                    fence<memory_kind::global, fence_flush_op::invalidate, fence_scope::gpu>();
#pragma unroll 1
                    for (int rr = lid; rr < R; rr += WG_T) {
                        simd<int32_t, 8> si;
                        topk_row(logits + (size_t)rr * NEXP, idx_out + (size_t)rr * TOPK, wgt_out + (size_t)rr * TOPK, si);
                        slm_block_store<int32_t, 8>((uint32_t)(L1_SLM_IDS + rr * 32), si);
                    }
                    barrier();
                    if (lid == 0)
                        U::build_union(R, [](int c) { return slm_block_load<int32_t, 8>((uint32_t)(L1_SLM_IDS + c * 32)); }, ub);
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
#pragma unroll 1
                for (int r0 = 0; r0 < R; r0 += RT1) {
#pragma unroll 1
                    for (int rr = 0; rr < RT1; ++rr) {
                        const int r = r0 + rr;
                        if (r < R) {
                            simd<float, 32> ga = 0.0f, ua = 0.0f;
#pragma unroll
                            for (int c = 0; c < SLS / 256; ++c) {
                                simd<float, 256> xv;
#pragma unroll
                                for (int u = 0; u < 4; ++u)
                                    xv.template select<64, 1>(u * 64) = block_load<float, 64>(x + (size_t)r * HIDDEN + c0 + c * 256 + u * 64);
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
                            simd<float, 8> part = 0.0f;
                            part[0] = detail::sum<float, float, 32>(ga);
                            part[1] = detail::sum<float, float, 32>(ua);
                            slm_block_store<float, 8>((uint32_t)(lid * RT1 + rr) * 32u, part);
                        }
                    }
                    barrier();
                    if (sl == 0) {
#pragma unroll
                        for (int rr = 0; rr < RT1; ++rr) {
                            const int r = r0 + rr;
                            if (r < R) {
                                float g = 0.0f, u = 0.0f;
#pragma unroll
                                for (int k = 0; k < KS1; ++k) {
                                    simd<float, 8> p = slm_block_load<float, 8>((uint32_t)((lid + k) * RT1 + rr) * 32u);
                                    g += p[0];
                                    u += p[1];
                                }
                                sha[(size_t)r * FFN + i] = (g / (1.0f + esimd_exp1(-g))) * u;
                            }
                        }
                    }
                    barrier();
                }
            }
        });
    });
}

sycl::event launch2_rt(sycl::queue& q, int R, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc,
                       const uint8_t* gqs, const sycl::half* ud, const sycl::half* udm, const uint8_t* usc,
                       const uint8_t* uqs, const float* xr, float* act, uint32_t* ctr, const uint32_t* ub) {
    constexpr int KS = KS2;
    constexpr int BPT = 8 / KS;
    constexpr int WG_T = RPW2 * KS;
    constexpr int WG_PER_EXP = FFN / RPT / RPW2;           // 128 work-groups per union entry
    const size_t n_wg = (size_t)U::union_bound(R) * WG_PER_EXP;
    LAIATH_COUNT_SUBMIT();
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(n_wg * WG_T, (size_t)WG_T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<WG_T * RPT * RT2 * 32>();
            const int grp = (int)it.get_group(0);
            const int lid = (int)it.get_local_id(0);
            if (grp == 0 && lid == 0)
                atomic_update<atomic_op::store, uint32_t, 1>(ctr, simd<uint32_t, 1>(0), simd<uint32_t, 1>(0), simd_mask<1>(1));
            const int u = grp / WG_PER_EXP;                    // union entry, uniform in the WG
            if (u >= (int)ub[U::OFF_NU]) return;               // uniform: no barrier is skipped by part of the WG
            const int e = (int)ub[U::OFF_UEXP + u];
            const int cnt = (int)ub[U::OFF_CNT + e];
            const uint32_t* lst = ub + U::OFF_LIST + e * R_MAX;
            const int r0 = ((grp % WG_PER_EXP) * RPW2 + lid / KS) * RPT;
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
                    const size_t blk = ((size_t)e * FFN + (size_t)(r0 + t)) * 8 + (size_t)(b0 + b);
                    gq[t][b] = block_load<uint8_t, 128>(gqs + blk * 128, properties{alignment<16>});
                    uq[t][b] = block_load<uint8_t, 128>(uqs + blk * 128, properties{alignment<16>});
                    gw[t][b] = gather<uint32_t, 4>((const uint32_t*)(gsc + blk * 12), woff, m3);
                    uw[t][b] = gather<uint32_t, 4>((const uint32_t*)(usc + blk * 12), woff, m3);
                    gdf[t][b] = (float)gd[blk]; gmf[t][b] = (float)gdm[blk];
                    udf[t][b] = (float)ud[blk]; umf[t][b] = (float)udm[blk];
                }
            }
#pragma unroll 1
            for (int n0 = 0; n0 < cnt; n0 += RT2) {
                // Not unrolled: an unrolled tile hoists the RT2 rows' x loads (RT2 x 2 KiB) and spills 4 KiB per thread.
#pragma unroll 1
                for (int c = 0; c < RT2; ++c) {
                    if (n0 + c < cnt) {
                        const int row = (int)(lst[n0 + c] >> 8);
                        const float* xrr = xr + (size_t)row * HIDDEN;
                        simd<float, 256> xv[BPT];
#pragma unroll
                        for (int b = 0; b < BPT; ++b)
#pragma unroll
                            for (int uu = 0; uu < 4; ++uu)
                                xv[b].template select<64, 1>(uu * 64) = block_load<float, 64>(xrr + (size_t)(b0 + b) * 256 + uu * 64, properties{alignment<16>});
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
                            slm_block_store<float, 8>((uint32_t)((lid * RPT + t) * RT2 + c) * 32u, part);
                        }
                    }
                }
                barrier();
                if (s == 0) {
#pragma unroll
                    for (int c = 0; c < RT2; ++c) {
                        if (n0 + c < cnt) {
                            const uint32_t ent = lst[n0 + c];
                            const uint32_t msk = ent & 0xffu;
                            float* actc = act + (size_t)(ent >> 8) * TOPK * FFN;
#pragma unroll
                            for (int t = 0; t < RPT; ++t) {
                                float g = 0.0f, uv = 0.0f;
#pragma unroll
                                for (int k = 0; k < KS; ++k) {
                                    simd<float, 8> p = slm_block_load<float, 8>((uint32_t)(((lid + k) * RPT + t) * RT2 + c) * 32u);
                                    g += p[0];
                                    uv += p[1];
                                }
                                const float v = (g / (1.0f + esimd_exp1(-g))) * uv;
#pragma unroll 1
                                for (int j2 = 0; j2 < TOPK; ++j2)
                                    if ((msk >> j2) & 1u) actc[(size_t)j2 * FFN + r0 + t] = v;
                            }
                        }
                    }
                }
                barrier();
            }
        });
    });
}

sycl::event launch3_rt(sycl::queue& q, int R, const sycl::half* d_g, const sycl::half* dmin_g, const uint8_t* scales_g,
                       const uint8_t* qh_g, const uint8_t* qs_g, const void* shd_s, const void* shd_v,
                       const int* idx_b, const float* wgt_b, const float* act_b, const float* sha_b, const float* ssc_b,
                       float* out_b) {
    LAIATH_COUNT_SUBMIT();
    if (l3_split()) {
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>((size_t)HIDDEN * R), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                const int g = (int)id[0];
                l3_row_m1(g / R, g % R, d_g, dmin_g, scales_g, qh_g, qs_g, shd_s, shd_v, idx_b, wgt_b, act_b, sha_b,
                          ssc_b, out_b);
            });
        });
    }
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(HIDDEN), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int i0 = (int)id[0];
#pragma unroll 1
            for (int rr = 0; rr < R; ++rr)
                l3_row_m1(i0, rr, d_g, dmin_g, scales_g, qh_g, qs_g, shd_s, shd_v, idx_b, wgt_b, act_b, sha_b, ssc_b, out_b);
        });
    });
}

} // namespace q4m_moe_kq_rows

// Test-only launch mask setter (see g_launch_mask): mask 1..7 sets it, any other value only reads; returns the mask
// in force before the call.
extern "C" LAIATH_API int laiath_qwen4moe_moe_q4k_rows_launch_mask(int mask) {
    const int old = q4m_moe_kq_rows::g_launch_mask;
    if (mask >= 1 && mask <= 7) q4m_moe_kq_rows::g_launch_mask = mask;
    return old;
}

// M-row form of laiath_qwen4moe_moe_q4k_decode for the MTP verify and the MTP batch (1 <= m <= 80): m <= 5 runs
// launch*<m>, 6 <= m <= 80 the R-row path (expert union); three device submissions per call either way.
extern "C" LAIATH_API
int laiath_qwen4moe_moe_q4k_decode_rows(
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
    using namespace q4m_moe_kq_rows;
    if (m < 1 || m > R_MAX) return -4;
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
        if (m > GROUP) {
            // 6..80 rows, three launches: L1 / L3 of the R-row path; L2 = the row-group grid for m <= M_MAX (expert
            // union per group of 5 rows, unrolled row body), the R-row union L2 above it (KB2, weights read once).
            uint32_t* ub = U::buffer(q);
            if (!ub) return -1;
            if (g_launch_mask & 1)
                launch1_rt(q, m, x, router_w_bf16, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, shexp_gate_inp, logits,
                           sha, ssc, xr, ctr, idx, wgt, ub);
            if (g_launch_mask & 2) {
                if (m <= M_MAX) {
                    const int ng = (m + GROUP - 1) / GROUP;
#define Q4M_KQ_L2G_CASE(TT) case TT: launch2g<TT>(q, ng, H(gate_d), H(gate_dmin), gate_scales, gate_qs, H(up_d), \
                        H(up_dmin), up_scales, up_qs, xr, idx, act, ctr); break;
                    switch (m - GROUP * (ng - 1)) {
                        Q4M_KQ_L2G_CASE(1)
                        Q4M_KQ_L2G_CASE(2)
                        Q4M_KQ_L2G_CASE(3)
                        Q4M_KQ_L2G_CASE(4)
                        Q4M_KQ_L2G_CASE(5)
                        default: return -4;
                    }
#undef Q4M_KQ_L2G_CASE
                } else {
                    launch2_rt(q, m, H(gate_d), H(gate_dmin), gate_scales, gate_qs, H(up_d), H(up_dmin), up_scales, up_qs,
                               xr, act, ctr, ub);
                }
            }
            if (g_launch_mask & 4)
                launch3_rt(q, m, H(down_d), H(down_dmin), down_scales, down_qh, down_qs, sh_down_sc, sh_down_va, idx, wgt,
                           act, sha, ssc, out);
            return 0;
        }
        switch (m) {
            Q4M_KQ_ROWS_CASE(1)
            Q4M_KQ_ROWS_CASE(2)
            Q4M_KQ_ROWS_CASE(3)
            Q4M_KQ_ROWS_CASE(4)
            Q4M_KQ_ROWS_CASE(5)
            default: return -4;
        }
#undef Q4M_KQ_ROWS_CASE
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

// Route half (1 <= m <= 5): L1 of laiath_qwen4moe_moe_q4k_decode_rows -> logits, idx, wgt, sha, ssc, xr (= bf16(x),
// read by the experts half) of every row. Scratch row layout as the rows kernel. Same -4 / -1..-3 contract.
extern "C" LAIATH_API
int laiath_qwen4moe_moe_q4k_route(
    const float* x, const uint16_t* router_w_bf16,
    const uint16_t* sh_gate_sc, const int8_t* sh_gate_va, const uint16_t* sh_up_sc, const int8_t* sh_up_va,
    const float* shexp_gate_inp, float* logits, int32_t* idx, float* wgt, float* sha, float* ssc, float* xr,
    int hidden, int ffn, int n_experts, int k, int m)
{
    using namespace q4m_moe_kq_rows;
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
// C-NULL (task 12-16-qwen4-cpu-expert-enable WP-S1q6): a 0 entry rec[t*8 + j] marks a slot computed on the CPU (its
// result is added later by laiath_moe_cpu_combine_f32): the slot contributes 0 to row t's routed sum, nothing of it
// is read and act[t][j] is not written; the other slots keep their fixed j order and the shared expert is unchanged,
// so row t equals the same table with that slot's weight set to 0. A table with no 0 entry is bit-identical to the
// pre-C-NULL kernel. Same fast-tier launches (L2 + L3, no fallback path) with or without null entries.
extern "C" LAIATH_API
int laiath_qwen4moe_moe_q4k_experts(
    const uint8_t* const* rec, const uint16_t* sh_down_sc, const int8_t* sh_down_va,
    float* out, const int32_t* idx, const float* wgt, float* act, const float* sha, const float* ssc, const float* xr,
    int hidden, int ffn, int n_experts, int k, int m)
{
    using namespace q4m_moe_kq_rows;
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
