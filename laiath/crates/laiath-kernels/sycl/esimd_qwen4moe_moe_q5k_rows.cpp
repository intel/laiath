// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe MTP verify MoE block of a Q5_K gate/up, Q6_K down, Q8_0 shared-expert layer (layers 32-39) for M = 1..80
// token rows in THREE launches (S2 perf r3, MoE m-row track; MTP batch KB2: M = 6..80 by the R-row path at the end of
// the namespace; the KD-MOE row-group form for 6..20 below is no longer reached by the rows entry). Qwen4Moe only; the M = 1 AR kernel
// (esimd_qwen4moe_moe_q5k_decode.cpp) is not touched.
//
// Row contract: row r of this call equals laiath_qwen4moe_moe_q5k_decode (the AR m = 1 kernel) on row r BIT FOR BIT:
// every per-row value is produced by the m = 1 code verbatim (same expressions in the same order):
//   L1 (ESIMD, (256 + 512 + 1) * M items): item (task, row), the M rows of one task adjacent (router / shared-expert
//      rows read once from memory, the other rows hit the cache). Row r has its own arrival ticket ctr[r]: the last
//      of row r's 256 router items runs row r's top-8 + softmax and resets ctr[r] to 0, as the m = 1 kernel does.
//   L2 (ESIMD, M * 4096 threads, thread per (row r, slot j, ffn row i)): the thread runs only when expert e =
//      idx[r][j] is not held by an earlier (row, slot) pair; it decodes e's gate/up row i once (the m = 1 loads) and
//      then runs the m = 1 accumulation for every (row c >= r, slot) holding e with row c's xr / xs, writing
//      act[c][slot][i]: one weight read for all rows that picked e.
//   L3 (ESIMD, M x 2048 threads): thread (i, r) = id i * M + r runs the m = 1 launch-3 body for row r.
// Row groups (KD-MOE): m <= GROUP (5) runs the launches above (the pre-KD-MOE kernels, unchanged). m in 6..20 runs
//   L1 over all m rows (an item (task, row) is per row already), L2 as ng = ceil(m / 5) row groups (rows [5 g, 5 g + 5),
//   the last group the rest; each group runs the M <= 5 body, experts shared inside the group) and L3 as thread
//   (group, i) over the rows of its group: every row's operations and order are those of the M <= 5 kernel, so row r
//   stays bit-equal to the m = 1 kernel. Still three launches.
// Layouts: x f32 [M][2048], out f32 [M][2048]; scratch per row r: logits r*256, idx / wgt r*8, act r*4096, sha r*512,
// ssc r, xr r*2048, xs r*64, ctr r (u32, zero at allocation, reset by every call; CTR_MIN = m words, the host buffers
// hold Q4M_MOE_CTR_WORDS = 80). Only hidden 2048, ffn 512, n_experts 256, k 8, 1 <= m <= 80; anything else (or a
// null / misaligned pointer) returns -4 without launching.
// -1/-2/-3 SYCL / std / foreign exception. Fixed-order reductions; the only atomics are the integer tickets.
//
// Expert-offload pair (task 12-10-qwen4-moe-offload-16g KD1, plan C-PTR / C-EQ), 1 <= m <= 5, same device code:
//   laiath_qwen4moe_moe_q5k_route   = L1 alone (row r's last router item runs row r's top-8 and resets ctr[r]):
//                                     logits, idx, wgt, sha, ssc, xr, xs of every row.
//   laiath_qwen4moe_moe_q5k_experts = L2 + L3 with the routed weights read through the record table rec[t*8 + j] =
//                                     C-PTR record of expert idx[t*8 + j] ([gate Q5_K SOA d, dmin, scales, qh, qs]
//                                     [up Q5_K SOA][down Q6_K SOA ql, qh, scales, d]) instead of plane + e.
// The PTR template flag only changes the address of each weight load / prefetch (record + plane offset, expert index
// 0); every arithmetic expression is the resident one, so row r equals the m = 1 kernel bit for bit.
#pragma clang fp contract(off) reassociate(off)
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>
#include "ffi.h"
#include "qwen4moe_moe_union.h"

extern sycl::queue& get_queue();

namespace q4m_moe_q5k_rows {

using namespace sycl::ext::intel::esimd;

constexpr int HIDDEN = 2048, FFN = 512, NEXP = 256, TOPK = 8;
constexpr int GROUP = 5;     // rows of one L2 / L3 row group: the M <= 5 body
constexpr int M_MAX = 20;    // row cap
constexpr int XS = HIDDEN / 32;  // 64 sub-block sums per row

// m = 1 kernel configuration (L1_W_HINT 2 / L2_W_HINT 2 / L3_W_HINT 0, RPT 1, BPR 1, WG 32, R3 1, WG3 16, EB 1).
constexpr int L1H = 2, L2H = 2, L3H = 0;
constexpr int WG_THREADS = 32, WG3 = 16;

// C-PTR record of one expert (expert_ssd_store.rs append_soa_only + convert_layer_direct_to_combined), 4096 blocks
// per matrix: [gate Q5_K d, dmin, scales, qh, qs][up Q5_K ...][down Q6_K ql, qh, scales, d].
constexpr size_t NB = 4096;
constexpr size_t Q5_D = 0, Q5_DMIN = NB * 2, Q5_SC = NB * 4, Q5_QH = NB * 16, Q5_QS = NB * 48, Q5_REC = NB * 176;
constexpr size_t Q6_QL = 0, Q6_QH = NB * 128, Q6_SC = NB * 192, Q6_D = NB * 208;
constexpr size_t REC_UP = Q5_REC, REC_DOWN = 2 * Q5_REC, REC_BYTES = REC_DOWN + NB * 210;
static_assert(REC_BYTES == 2301952, "C-PTR Q5_K band record size");

// ---- verbatim m = 1 code (esimd_qwen4moe_moe_q5k_decode.cpp) ----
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
// One launch-1 task of the m = 1 kernel, with row pointers (x, logits, sha, ssc, xr, ctr, idx_out, wgt_out, xs).
// UNION (the R-row path): the item that finishes a row's top-8 also takes the call's rows-done ticket, and the one
// finishing the last of the R rows builds the expert union (qwen4moe_moe_union.h) from idx rows 0 .. R-1 (idx_all).
template <bool UNION = false>
ESIMD_INLINE void l1_task(int t, const float* x, const uint16_t* router_w,
                          const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                          const float* gate_inp, const void* shd_s, const void* shd_v, float* logits, float* sha,
                          float* ssc, float* xr, uint32_t* ctr, int* idx_out, float* wgt_out, float* xs,
                          const int* idx_all = nullptr, uint32_t* ub = nullptr, int R = 0) {
    if (t < NEXP) {
        const uint16_t* w = router_w + (size_t)t * HIDDEN;
        simd<float, 64> acc = 0.0f;
#pragma unroll 1
        for (int o = 0; o < HIDDEN; o += 256) {
            simd<uint16_t, 64> wu[4];
            simd<float, 64> xv[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                wu[u] = ldw<L1H, uint16_t, 128>(w + o + u * 64);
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
                const uint32_t mi = (mi_raw < (uint32_t)NEXP) ? mi_raw : 0u;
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
            if constexpr (UNION) {
                namespace U = q4m_moe_union;
                fence<memory_kind::global, fence_flush_op::evict, fence_scope::gpu>();
                simd<uint32_t, 1> dn = atomic_update<atomic_op::inc, uint32_t, 1>(ub + U::OFF_DONE, simd<uint32_t, 1>(0), simd_mask<1>(1));
                if (dn[0] == (uint32_t)(R - 1)) {
                    fence<memory_kind::global, fence_flush_op::invalidate, fence_scope::gpu>();
                    U::build_union(R, [idx_all](int c) {
                        return block_load<int32_t, 8>(idx_all + c * TOPK,
                            properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
                    }, ub);
                    atomic_update<atomic_op::store, uint32_t, 1>(ub + U::OFF_DONE, simd<uint32_t, 1>(0), simd<uint32_t, 1>(0), simd_mask<1>(1));
                }
            }
        }
    } else if (t < NEXP + FFN) {
        const int i = t - NEXP;
        const int8_t* gv = (const int8_t*)sg_v + (size_t)i * HIDDEN;
        const int8_t* uv = (const int8_t*)su_v + (size_t)i * HIDDEN;
        simd<float, 64> gsc = convert<float>(ldw<L1H, sycl::half, 128>((const sycl::half*)sg_s + (size_t)i * 64));
        simd<float, 64> usc = convert<float>(ldw<L1H, sycl::half, 128>((const sycl::half*)su_s + (size_t)i * 64));
        simd<float, 32> ga = 0.0f, ua = 0.0f;
#pragma unroll 1
        for (int o = 0; o < HIDDEN; o += 256) {
            simd<int8_t, 256> gq = ldw<L1H, int8_t, 256>(gv + o);
            simd<int8_t, 256> uq = ldw<L1H, int8_t, 256>(uv + o);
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
        {
            const uint32_t* pv = (const uint32_t*)((const int8_t*)shd_v + (size_t)i * 4 * FFN);
#pragma unroll
            for (int u2 = 0; u2 < 8; ++u2)
                prefetch<uint32_t, 64>(pv + u2 * 64, properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
            const uint32_t* ps = (const uint32_t*)((const sycl::half*)shd_s + (size_t)i * 4 * 16);
            prefetch<uint32_t, 32>(ps, properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
        }
    } else {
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
}

template <int M>
sycl::event launch1(sycl::queue& q, const float* x, const uint16_t* router_w,
                    const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                    const float* gate_inp, const void* shd_s, const void* shd_v, float* logits, float* sha, float* ssc,
                    float* xr, uint32_t* ctr, int* idx_out, float* wgt_out, float* xs) {
    constexpr int N_TASK = NEXP + FFN + 1;
    LAIATH_COUNT_SUBMIT();
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>((size_t)N_TASK * M), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int t = (int)id[0] / M;
            const int r = (int)id[0] % M;
            l1_task(t, x + (size_t)r * HIDDEN, router_w, sg_s, sg_v, su_s, su_v, gate_inp, shd_s, shd_v,
                    logits + (size_t)r * NEXP, sha + (size_t)r * FFN, ssc + r, xr + (size_t)r * HIDDEN, ctr + r,
                    idx_out + r * TOPK, wgt_out + r * TOPK, xs + (size_t)r * XS);
        });
    });
}

// m > GROUP: the same items over all m rows (row r = item % m).
sycl::event launch1n(sycl::queue& q, int m, const float* x, const uint16_t* router_w,
                     const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                     const float* gate_inp, const void* shd_s, const void* shd_v, float* logits, float* sha, float* ssc,
                     float* xr, uint32_t* ctr, int* idx_out, float* wgt_out, float* xs) {
    constexpr int N_TASK = NEXP + FFN + 1;
    LAIATH_COUNT_SUBMIT();
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>((size_t)N_TASK * m), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int t = (int)id[0] / m;
            const int r = (int)id[0] - t * m;
            l1_task(t, x + (size_t)r * HIDDEN, router_w, sg_s, sg_v, su_s, su_v, gate_inp, shd_s, shd_v,
                    logits + (size_t)r * NEXP, sha + (size_t)r * FFN, ssc + r, xr + (size_t)r * HIDDEN, ctr + r,
                    idx_out + r * TOPK, wgt_out + r * TOPK, xs + (size_t)r * XS);
        });
    });
}

// ============================ launch 2 ============================
ESIMD_INLINE void decode_scales(const uint8_t* sp, const sycl::half* dp, const sycl::half* dmp, simd<float, 64>& S, simd<float, 64>& M) {
    simd<uint8_t, 96> sb;
    sb.template select<64, 1>(0) = ldw<L2H, uint8_t, 64, 32>(sp);
    sb.template select<32, 1>(64) = ldw<L2H, uint8_t, 32, 32>(sp + 64);
    simd<float, 8> df = convert<float>(ldw<L2H, sycl::half, 16, 16>(dp));
    simd<float, 8> dmf = convert<float>(ldw<L2H, sycl::half, 16, 16>(dmp));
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


static_assert(FFN % WG_THREADS == 0, "a WG must stay in one (row, slot) pair");

// Launch-2 thread `gid` (0 .. M * TOPK * FFN) of one row group of M rows (pointers at the group's row 0).
// PTR: the routed gate/up/down weights are read from the record rec[pair] of the owner pair (expert index 0)
// instead of the plane bases at expert e (main #337 KD1 offload experts launch).
template <int M, bool PTR = false>
ESIMD_INLINE void l2_body(int gid, const sycl::half* gd0, const sycl::half* gdm0, const uint8_t* gsc0,
                          const uint8_t* gqh0, const uint8_t* gqs0, const sycl::half* ud0, const sycl::half* udm0,
                          const uint8_t* usc0, const uint8_t* uqh0, const uint8_t* uqs0,
                          const uint8_t* dql0, const uint8_t* dqh0, const int8_t* dsc0, const sycl::half* dd0,
                          const float* xr, const float* xs, const int* idx_in, float* act,
                          const uint8_t* const* rec = nullptr) {
    const int pair = gid / FFN;                 // (row, slot), uniform in the WG
    const int i = gid % FFN;
    const int r = pair / TOPK;
    simd<int32_t, M * TOPK> ids;
#pragma unroll
    for (int r2 = 0; r2 < M; ++r2) ids.template select<TOPK, 1>(r2 * TOPK) = block_load<int32_t, TOPK>(idx_in + r2 * TOPK);
    const int e = ids[pair];
    {
        simd<int32_t, M * TOPK> iota(0, 1);
        simd_mask<M * TOPK> earlier = (ids == e) & (iota < pair);
        if (earlier.any()) return;              // an earlier (row, slot) pair owns e; no barrier in this kernel
    }
    // Slots holding e in every row c >= r (bit mask; 0 = row not covered).
    uint32_t slots[M];
    int first[M];
#pragma unroll
    for (int c = 0; c < M; ++c) {
        simd_mask<TOPK> eq = ids.template select<TOPK, 1>(c * TOPK) == e;
        simd<uint32_t, TOPK> iota8(0, 1);
        simd<uint32_t, TOPK> cand = 0xffffu;
        cand.merge(iota8, eq);
        first[c] = (int)hmin<uint32_t>(cand);
        slots[c] = (c >= r) ? pack_mask(eq) : 0u;
    }
    // The m = 1 thread body (RPT 1, BPR 1) with its per-row part repeated for every covered row c: each
    // block's weights are loaded and decoded once; row c's accumulation order (s, c4, w) is the m = 1 order.
    // Record mode: the owner pair's record holds expert e, read at expert index 0.
    const sycl::half* gd = gd0; const sycl::half* gdm = gdm0; const uint8_t* gsc = gsc0;
    const uint8_t* gqh = gqh0; const uint8_t* gqs = gqs0;
    const sycl::half* ud = ud0; const sycl::half* udm = udm0; const uint8_t* usc = usc0;
    const uint8_t* uqh = uqh0; const uint8_t* uqs = uqs0;
    const uint8_t* dql = dql0; const uint8_t* dqh = dqh0; const int8_t* dsc = dsc0; const sycl::half* dd = dd0;
    int ea = e;
    if constexpr (PTR) {
        const uint8_t* rb = rec[pair];
        gd = reinterpret_cast<const sycl::half*>(rb + Q5_D);
        gdm = reinterpret_cast<const sycl::half*>(rb + Q5_DMIN);
        gsc = rb + Q5_SC; gqh = rb + Q5_QH; gqs = rb + Q5_QS;
        ud = reinterpret_cast<const sycl::half*>(rb + REC_UP + Q5_D);
        udm = reinterpret_cast<const sycl::half*>(rb + REC_UP + Q5_DMIN);
        usc = rb + REC_UP + Q5_SC; uqh = rb + REC_UP + Q5_QH; uqs = rb + REC_UP + Q5_QS;
        dql = rb + REC_DOWN + Q6_QL; dqh = rb + REC_DOWN + Q6_QH;
        dsc = reinterpret_cast<const int8_t*>(rb + REC_DOWN + Q6_SC);
        dd = reinterpret_cast<const sycl::half*>(rb + REC_DOWN + Q6_D);
        ea = 0;
    }
    const size_t base = ((size_t)ea * FFN + (size_t)i) * 8;
    const uint8_t* qsp[2] = {gqs, uqs};
    const uint8_t* qhp[2] = {gqh, uqh};
    simd<float, 64> S[2], Mn[2];
    simd<float, 32> acc[M][2];
    decode_scales(gsc + base * 12, gd + base, gdm + base, S[0], Mn[0]);
    decode_scales(usc + base * 12, ud + base, udm + base, S[1], Mn[1]);
#pragma unroll
    for (int c = 0; c < M; ++c) {
        acc[c][0] = 0.0f;
        acc[c][1] = 0.0f;
    }
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        simd<uint8_t, 128> qs[2];
        simd<uint8_t, 32> qh[2];
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            qs[w] = ldw<L2H, uint8_t, 128>(qsp[w] + (base + s) * 128);
            qh[w] = ldw<L2H, uint8_t, 32>(qhp[w] + (base + s) * 32);
        }
#pragma unroll
        for (int c = 0; c < M; ++c) {
            if (slots[c] == 0u) continue;
            const float* xrc = xr + (size_t)c * HIDDEN;
            simd<float, 256> xv;
#pragma unroll
            for (int u = 0; u < 4; ++u) xv.template select<64, 1>(u * 64) = block_load<float, 64>(xrc + s * 256 + u * 64);
#pragma unroll
            for (int c4 = 0; c4 < 4; ++c4) {
                simd<float, 32> xlo = xv.template select<32, 1>(c4 * 64);
                simd<float, 32> xhi = xv.template select<32, 1>(c4 * 64 + 32);
#pragma unroll
                for (int w = 0; w < 2; ++w) {
                    simd<int32_t, 32> qb = qs[w].template select<32, 1>(c4 * 32);
                    simd<int32_t, 32> hb = qh[w];
                    simd<int32_t, 32> lo = (qb & 15) | (((hb >> (2 * c4)) & 1) << 4);
                    simd<int32_t, 32> hi = (qb >> 4) | (((hb >> (2 * c4 + 1)) & 1) << 4);
                    acc[c][w] += (convert<float>(lo) * xlo) * (float)S[w][s * 8 + 2 * c4];
                    acc[c][w] += (convert<float>(hi) * xhi) * (float)S[w][s * 8 + 2 * c4 + 1];
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < M; ++c) {
        if (slots[c] == 0u) continue;
        const simd<float, 64> xsum = block_load<float, 64>(xs + (size_t)c * XS);
        const float gsum = detail::sum<float, float, 32>(acc[c][0]) - detail::sum<float, float, 64>(Mn[0] * xsum);
        const float usum = detail::sum<float, float, 32>(acc[c][1]) - detail::sum<float, float, 64>(Mn[1] * xsum);
        const float v = (gsum / (1.0f + esimd_exp1(-gsum))) * usum;
        float* actc = act + (size_t)c * TOPK * FFN + (size_t)i;
        actc[(size_t)first[c] * FFN] = v;
        if (slots[c] & (slots[c] - 1u)) {              // expert repeated in this row (top-8 fallback)
#pragma unroll 1
            for (int j2 = first[c] + 1; j2 < TOPK; ++j2)
                if ((slots[c] >> j2) & 1u) actc[(size_t)j2 * FFN] = v;
        }
    }
    down_pf(ea, i, dql, dqh, dsc, dd);
}

template <int M, bool PTR = false>
sycl::event launch2(sycl::queue& q, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc, const uint8_t* gqh, const uint8_t* gqs,
                    const sycl::half* ud, const sycl::half* udm, const uint8_t* usc, const uint8_t* uqh, const uint8_t* uqs,
                    const uint8_t* dql, const uint8_t* dqh, const int8_t* dsc, const sycl::half* dd,
                    const float* xr, const float* xs, const int* idx_in, float* act, const uint8_t* const* rec = nullptr) {
    constexpr size_t n_thr = (size_t)M * TOPK * FFN;
    LAIATH_COUNT_SUBMIT();
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(n_thr, (size_t)WG_THREADS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            l2_body<M, PTR>((int)it.get_global_id(0), gd, gdm, gsc, gqh, gqs, ud, udm, usc, uqh, uqs, dql, dqh, dsc, dd,
                            xr, xs, idx_in, act, rec);
        });
    });
}

// Row-group form: groups 0 .. ng - 2 of GROUP rows, then the last group of T rows (a WG never straddles groups:
// the thread count of a group is a multiple of FFN).
template <int T>
sycl::event launch2g(sycl::queue& q, int ng, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc, const uint8_t* gqh, const uint8_t* gqs,
                     const sycl::half* ud, const sycl::half* udm, const uint8_t* usc, const uint8_t* uqh, const uint8_t* uqs,
                     const uint8_t* dql, const uint8_t* dqh, const int8_t* dsc, const sycl::half* dd,
                     const float* xr, const float* xs, const int* idx_in, float* act) {
    constexpr int N5 = GROUP * TOPK * FFN;
    const size_t n_thr = (size_t)(ng - 1) * N5 + (size_t)T * TOPK * FFN;
    LAIATH_COUNT_SUBMIT();
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(n_thr, (size_t)WG_THREADS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = (int)it.get_global_id(0);
            const int gg = (gid / N5 < ng - 1) ? gid / N5 : ng - 1;
            const int lgid = gid - gg * N5;
            const size_t r0 = (size_t)gg * GROUP;
            if (gg < ng - 1)
                l2_body<GROUP>(lgid, gd, gdm, gsc, gqh, gqs, ud, udm, usc, uqh, uqs, dql, dqh, dsc, dd,
                               xr + r0 * HIDDEN, xs + r0 * XS, idx_in + r0 * TOPK, act + r0 * TOPK * FFN);
            else
                l2_body<T>(lgid, gd, gdm, gsc, gqh, gqs, ud, udm, usc, uqh, uqs, dql, dqh, dsc, dd,
                           xr + r0 * HIDDEN, xs + r0 * XS, idx_in + r0 * TOPK, act + r0 * TOPK * FFN);
        });
    });
}

// ============================ launch 3 ============================
// The m = 1 kernel's launch-3 body (R3 1, EB 1) for output row i0 of one row's (idx, wgt, act, sha, ssc, out).
// PTR: slot j0's down planes are in the record rec[j0] (this row's 8 entries) at expert index 0.
template <bool PTR = false>
ESIMD_INLINE void l3_body(int i0, const uint8_t* ql_g0, const uint8_t* qh_g0, const int8_t* sc_g0, const sycl::half* d_g0,
                          const void* shd_s, const void* shd_v,
                          const int* idx, const float* wgt, const float* act, const float* sha, const float* ssc,
                          float* out, const uint8_t* const* rec = nullptr) {
    simd<int32_t, 8> eidx = block_load<int32_t, 8>(idx);
    simd<float, 8> wj = block_load<float, 8>(wgt);
    simd<float, 32> tot = 0.0f;
#pragma unroll 1
    for (int j0 = 0; j0 < TOPK; ++j0) {
        const uint8_t* ql_g = ql_g0;
        const uint8_t* qh_g = qh_g0;
        const int8_t* sc_g = sc_g0;
        const sycl::half* d_g = d_g0;
        int e = eidx[j0];
        if constexpr (PTR) {
            const uint8_t* db = rec[j0] + REC_DOWN;
            ql_g = db + Q6_QL;
            qh_g = db + Q6_QH;
            sc_g = reinterpret_cast<const int8_t*>(db + Q6_SC);
            d_g = reinterpret_cast<const sycl::half*>(db + Q6_D);
            e = 0;
        }
        const size_t blk0 = ((size_t)e * HIDDEN + (size_t)i0) * 2;
        simd<uint8_t, 256> ql = ldw<L3H, uint8_t, 256>(ql_g + blk0 * 128);
        simd<uint8_t, 128> qh = ldw<L3H, uint8_t, 128>(qh_g + blk0 * 64);
        simd<int8_t, 32> sci = ldw<L3H, int8_t, 32>(sc_g + blk0 * 16);
        simd<sycl::half, 2> dh = ldw<L3H, sycl::half, 4, 4>(d_g + blk0);
        const float w = wj[j0];
        const float* actj = act + j0 * FFN;
        simd<float, 2> df = convert<float>(dh);
        simd<float, 32> acc = 0.0f;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            simd<float, 16> scf = convert<float>(simd<int32_t, 16>(sci.template select<16, 1>(b * 16))) * (float)df[b];
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const float* ab = actj + b * 256 + hf * 128;
                simd<float, 32> a1 = block_load<float, 32>(ab + 0);
                simd<float, 32> a2 = block_load<float, 32>(ab + 32);
                simd<float, 32> a3 = block_load<float, 32>(ab + 64);
                simd<float, 32> a4 = block_load<float, 32>(ab + 96);
                const int k = b;
                simd<uint8_t, 32> qll = ql.template select<32, 1>(k * 128 + hf * 64);
                simd<uint8_t, 32> qlh = ql.template select<32, 1>(k * 128 + hf * 64 + 32);
                simd<uint8_t, 32> qhv = qh.template select<32, 1>(k * 64 + hf * 32);
                simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qhv & 0x03) << 4)) - 32);
                simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qhv >> 2) & 0x03) << 4)) - 32);
                simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qhv >> 4) & 0x03) << 4)) - 32);
                simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qhv >> 6) & 0x03) << 4)) - 32);
                fq1.template select<16, 1>(0) *= (float)scf[hf * 8 + 0]; fq1.template select<16, 1>(16) *= (float)scf[hf * 8 + 1];
                fq2.template select<16, 1>(0) *= (float)scf[hf * 8 + 2]; fq2.template select<16, 1>(16) *= (float)scf[hf * 8 + 3];
                fq3.template select<16, 1>(0) *= (float)scf[hf * 8 + 4]; fq3.template select<16, 1>(16) *= (float)scf[hf * 8 + 5];
                fq4.template select<16, 1>(0) *= (float)scf[hf * 8 + 6]; fq4.template select<16, 1>(16) *= (float)scf[hf * 8 + 7];
                acc += fq1 * a1;
                acc += fq2 * a2;
                acc += fq3 * a3;
                acc += fq4 * a4;
            }
        }
        tot += acc * w;
    }
    simd<float, 512> sx;
#pragma unroll
    for (int u = 0; u < 8; ++u) sx.template select<64, 1>(u * 64) = block_load<float, 64>(sha + u * 64);
    simd<float, 16> dsc = convert<float>(ldw<L3H, sycl::half, 32, 32>((const sycl::half*)shd_s + (size_t)i0 * 16));
    const float sscv = ssc[0];
    simd<float, 32> sacc = 0.0f;
    const int8_t* vp = (const int8_t*)shd_v + (size_t)i0 * FFN;
    simd<int8_t, 256> q0 = ldw<L3H, int8_t, 256>(vp);
    simd<int8_t, 256> q1 = ldw<L3H, int8_t, 256>(vp + 256);
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        sacc += (simd<float, 32>(q0.template select<32, 1>(b * 32)) * sx.template select<32, 1>(b * 32)) * (float)dsc[b];
        sacc += (simd<float, 32>(q1.template select<32, 1>(b * 32)) * sx.template select<32, 1>(256 + b * 32)) * (float)dsc[8 + b];
    }
    const float comb = detail::sum<float, float, 32>(tot);
    out[i0] = comb + sscv * detail::sum<float, float, 32>(sacc);
}

// K-M12: launch 3 runs one thread per (output element, row) unless LAIATH_Q4M_MOE_ROWS_L3SPLIT=0 (the r3 form: one
// thread per output element walking the rows). Both forms run the same per-row body, so both are bit-equal.
inline bool l3_split() {
    static const bool on = [] { const char* e = laiath_diag_getenv("LAIATH_Q4M_MOE_ROWS_L3SPLIT"); return !(e && e[0] == '0'); }();
    return on;
}

template <int M, bool PTR = false>
sycl::event launch3(sycl::queue& q, const uint8_t* ql_g, const uint8_t* qh_g, const int8_t* sc_g, const sycl::half* d_g,
                    const void* shd_s, const void* shd_v,
                    const int* idx, const float* wgt, const float* act, const float* sha, const float* ssc,
                    float* out, const uint8_t* const* rec = nullptr) {
    if (l3_split()) {
        // K-M12: one thread per (output element, row), rows of one element on adjacent threads; same body as the
        // loop below (bit-equal).
        LAIATH_COUNT_SUBMIT();
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>((size_t)HIDDEN * M, (size_t)WG3), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int g = (int)it.get_global_id(0);
                const int i0 = g / M, r = g % M;
                l3_body<PTR>(i0, ql_g, qh_g, sc_g, d_g, shd_s, shd_v, idx + r * TOPK, wgt + r * TOPK,
                             act + (size_t)r * TOPK * FFN, sha + (size_t)r * FFN, ssc + r, out + (size_t)r * HIDDEN,
                             PTR ? rec + r * TOPK : nullptr);
            });
        });
    }
    LAIATH_COUNT_SUBMIT();
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)HIDDEN, (size_t)WG3), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int i0 = (int)it.get_global_id(0);
#pragma unroll 1
            for (int r = 0; r < M; ++r)
                l3_body<PTR>(i0, ql_g, qh_g, sc_g, d_g, shd_s, shd_v, idx + r * TOPK, wgt + r * TOPK,
                             act + (size_t)r * TOPK * FFN, sha + (size_t)r * FFN, ssc + r, out + (size_t)r * HIDDEN,
                             PTR ? rec + r * TOPK : nullptr);
        });
    });
}

// Row-group form: the same one thread per (output i, row) over all m rows (L3 has no per-group state).
sycl::event launch3g(sycl::queue& q, int ng, int m, const uint8_t* ql_g, const uint8_t* qh_g, const int8_t* sc_g,
                     const sycl::half* d_g, const void* shd_s, const void* shd_v,
                     const int* idx, const float* wgt, const float* act, const float* sha, const float* ssc,
                     float* out) {
    (void)ng;
    LAIATH_COUNT_SUBMIT();
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)m * HIDDEN, (size_t)WG3), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = (int)it.get_global_id(0);
            const int i0 = gid / m;
            const int r = gid - i0 * m;
            l3_body(i0, ql_g, qh_g, sc_g, d_g, shd_s, shd_v, idx + r * TOPK, wgt + r * TOPK,
                    act + (size_t)r * TOPK * FFN, sha + (size_t)r * FFN, ssc + r, out + (size_t)r * HIDDEN);
        });
    });
}

// ---- expert-offload pair (KD1) ----
template <int M>
void experts_all(sycl::queue& q, const uint8_t* const* rec, const void* sds, const void* sdv, float* out,
                 const int* idx, const float* wgt, float* act, const float* sha, const float* ssc, const float* xr,
                 const float* xs) {
    // Plane-base arguments are unused in record mode (every routed address comes from rec).
    launch2<M, true>(q, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                     nullptr, nullptr, nullptr, nullptr, xr, xs, idx, act, rec);
    launch3<M, true>(q, nullptr, nullptr, nullptr, nullptr, sds, sdv, idx, wgt, act, sha, ssc, out, rec);
}

template <int M>
void launch_all(sycl::queue& q, const float* x, const uint16_t* router_w,
                const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc, const uint8_t* gqh, const uint8_t* gqs,
                const sycl::half* ud, const sycl::half* udm, const uint8_t* usc, const uint8_t* uqh, const uint8_t* uqs,
                const uint8_t* dql, const uint8_t* dqh, const int8_t* dsc, const sycl::half* dd,
                const void* sgs, const void* sgv, const void* sus, const void* suv, const void* sds, const void* sdv,
                const float* gate_inp, float* out, float* logits, int* idx, float* wgt, float* act, float* sha,
                float* ssc, float* xr, float* xs, uint32_t* ctr) {
    launch1<M>(q, x, router_w, sgs, sgv, sus, suv, gate_inp, sds, sdv, logits, sha, ssc, xr, ctr, idx, wgt, xs);
    launch2<M>(q, gd, gdm, gsc, gqh, gqs, ud, udm, usc, uqh, uqs, dql, dqh, dsc, dd, xr, xs, idx, act);
    launch3<M>(q, dql, dqh, dsc, dd, sds, sdv, idx, wgt, act, sha, ssc, out);
}

// m in GROUP + 1 .. M_MAX rows: ng = ceil(m / GROUP) row groups, the last of T = m - GROUP * (ng - 1) rows.
template <int T>
void launch_allg(sycl::queue& q, int ng, int m, const float* x, const uint16_t* router_w,
                 const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc, const uint8_t* gqh, const uint8_t* gqs,
                 const sycl::half* ud, const sycl::half* udm, const uint8_t* usc, const uint8_t* uqh, const uint8_t* uqs,
                 const uint8_t* dql, const uint8_t* dqh, const int8_t* dsc, const sycl::half* dd,
                 const void* sgs, const void* sgv, const void* sus, const void* suv, const void* sds, const void* sdv,
                 const float* gate_inp, float* out, float* logits, int* idx, float* wgt, float* act, float* sha,
                 float* ssc, float* xr, float* xs, uint32_t* ctr) {
    launch1n(q, m, x, router_w, sgs, sgv, sus, suv, gate_inp, sds, sdv, logits, sha, ssc, xr, ctr, idx, wgt, xs);
    // KD-MOE-L2W: m 6..10 runs ONE l2_body<m> over all rows (an expert two row groups select is decoded once; each
    // row's act is the same l2_body arithmetic, so the bytes equal the per-group form); larger m keeps the groups.
    switch (m) {
#define Q4M_Q5K_L2W(MM) case MM: launch2<MM>(q, gd, gdm, gsc, gqh, gqs, ud, udm, usc, uqh, uqs, dql, dqh, dsc, dd, xr, xs, idx, act); break;
        Q4M_Q5K_L2W(6) Q4M_Q5K_L2W(7) Q4M_Q5K_L2W(8) Q4M_Q5K_L2W(9) Q4M_Q5K_L2W(10)
#undef Q4M_Q5K_L2W
        default: launch2g<T>(q, ng, gd, gdm, gsc, gqh, gqs, ud, udm, usc, uqh, uqs, dql, dqh, dsc, dd, xr, xs, idx, act);
    }
    launch3g(q, ng, m, dql, dqh, dsc, dd, sds, sdv, idx, wgt, act, sha, ssc, out);
}

// ============================ R-row path (6 <= R <= 80, qwen4moe MTP batch KB2) ============================
// launch 1: the m-row items with a runtime row count (row tickets ctr[r] as before) plus the rows-done ticket whose
// last taker builds the expert union; launch 2: thread per (union entry u, ffn row i): e's gate/up scales decoded
// once, the rows that picked e walked in tiles of TT (each row's accumulation order is the m = 1 order; the quant
// blocks of a tile after the first come from the cache), so each distinct expert is read from memory once per call;
// launch 3: the m-row launch 3 with a runtime row count.
// Rationale for a second path next to launch*<M> (m <= 5): an 80-row template would carry 640-entry ownership scans
// and 80 accumulator pairs per thread; the m <= 5 code stays as it is (bit-equal, same speed).
namespace U = q4m_moe_union;
constexpr int R_MAX = U::ROWS_MAX;
constexpr int TT = 5;   // launch-2 row tile (accumulator pairs per thread, as M_MAX)

sycl::event launch1_rt(sycl::queue& q, int R, const float* x, const uint16_t* router_w,
                       const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                       const float* gate_inp, const void* shd_s, const void* shd_v, float* logits, float* sha,
                       float* ssc, float* xr, uint32_t* ctr, int* idx_out, float* wgt_out, float* xs, uint32_t* ub) {
    constexpr int N_TASK = NEXP + FFN + 1;
    LAIATH_COUNT_SUBMIT();
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>((size_t)N_TASK * R), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int t = (int)id[0] / R;
            const int r = (int)id[0] % R;
            l1_task<true>(t, x + (size_t)r * HIDDEN, router_w, sg_s, sg_v, su_s, su_v, gate_inp, shd_s, shd_v,
                          logits + (size_t)r * NEXP, sha + (size_t)r * FFN, ssc + r, xr + (size_t)r * HIDDEN, ctr + r,
                          idx_out + r * TOPK, wgt_out + r * TOPK, xs + (size_t)r * XS, idx_out, ub, R);
        });
    });
}

sycl::event launch2_rt(sycl::queue& q, int R, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc,
                       const uint8_t* gqh, const uint8_t* gqs, const sycl::half* ud, const sycl::half* udm,
                       const uint8_t* usc, const uint8_t* uqh, const uint8_t* uqs,
                       const uint8_t* dql, const uint8_t* dqh, const int8_t* dsc, const sycl::half* dd,
                       const float* xr, const float* xs, float* act, const uint32_t* ub) {
    const size_t n_thr = (size_t)U::union_bound(R) * FFN;
    static_assert(FFN % WG_THREADS == 0, "a WG must stay in one union entry");
    LAIATH_COUNT_SUBMIT();
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(n_thr, (size_t)WG_THREADS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = (int)it.get_global_id(0);
            const int u = gid / FFN;                     // union entry
            const int i = gid % FFN;
            if (u >= (int)ub[U::OFF_NU]) return;         // no barrier in this kernel
            const int e = (int)ub[U::OFF_UEXP + u];
            const int cnt = (int)ub[U::OFF_CNT + e];
            const uint32_t* lst = ub + U::OFF_LIST + e * R_MAX;
            const size_t base = ((size_t)e * FFN + (size_t)i) * 8;
            const uint8_t* qsp[2] = {gqs, uqs};
            const uint8_t* qhp[2] = {gqh, uqh};
            simd<float, 64> S[2], Mn[2];
            decode_scales(gsc + base * 12, gd + base, gdm + base, S[0], Mn[0]);
            decode_scales(usc + base * 12, ud + base, udm + base, S[1], Mn[1]);
#pragma unroll 1
            for (int n0 = 0; n0 < cnt; n0 += TT) {
                uint32_t ent[TT];
#pragma unroll
                for (int c = 0; c < TT; ++c) ent[c] = (n0 + c < cnt) ? lst[n0 + c] : 0u;
                simd<float, 32> acc[TT][2];
#pragma unroll
                for (int c = 0; c < TT; ++c) {
                    acc[c][0] = 0.0f;
                    acc[c][1] = 0.0f;
                }
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    simd<uint8_t, 128> qs[2];
                    simd<uint8_t, 32> qh[2];
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        qs[w] = ldw<L2H, uint8_t, 128>(qsp[w] + (base + s) * 128);
                        qh[w] = ldw<L2H, uint8_t, 32>(qhp[w] + (base + s) * 32);
                    }
#pragma unroll
                    for (int c = 0; c < TT; ++c) {
                        if (n0 + c >= cnt) continue;
                        const float* xrc = xr + (size_t)(ent[c] >> 8) * HIDDEN;
                        simd<float, 256> xv;
#pragma unroll
                        for (int uu = 0; uu < 4; ++uu) xv.template select<64, 1>(uu * 64) = block_load<float, 64>(xrc + s * 256 + uu * 64);
#pragma unroll
                        for (int c4 = 0; c4 < 4; ++c4) {
                            simd<float, 32> xlo = xv.template select<32, 1>(c4 * 64);
                            simd<float, 32> xhi = xv.template select<32, 1>(c4 * 64 + 32);
#pragma unroll
                            for (int w = 0; w < 2; ++w) {
                                simd<int32_t, 32> qb = qs[w].template select<32, 1>(c4 * 32);
                                simd<int32_t, 32> hb = qh[w];
                                simd<int32_t, 32> lo = (qb & 15) | (((hb >> (2 * c4)) & 1) << 4);
                                simd<int32_t, 32> hi = (qb >> 4) | (((hb >> (2 * c4 + 1)) & 1) << 4);
                                acc[c][w] += (convert<float>(lo) * xlo) * (float)S[w][s * 8 + 2 * c4];
                                acc[c][w] += (convert<float>(hi) * xhi) * (float)S[w][s * 8 + 2 * c4 + 1];
                            }
                        }
                    }
                }
#pragma unroll
                for (int c = 0; c < TT; ++c) {
                    if (n0 + c >= cnt) continue;
                    const int row = (int)(ent[c] >> 8);
                    const uint32_t msk = ent[c] & 0xffu;
                    const simd<float, 64> xsum = block_load<float, 64>(xs + (size_t)row * XS);
                    const float gsum = detail::sum<float, float, 32>(acc[c][0]) - detail::sum<float, float, 64>(Mn[0] * xsum);
                    const float usum = detail::sum<float, float, 32>(acc[c][1]) - detail::sum<float, float, 64>(Mn[1] * xsum);
                    const float v = (gsum / (1.0f + esimd_exp1(-gsum))) * usum;
                    float* actc = act + (size_t)row * TOPK * FFN + (size_t)i;
#pragma unroll 1
                    for (int j2 = 0; j2 < TOPK; ++j2)
                        if ((msk >> j2) & 1u) actc[(size_t)j2 * FFN] = v;
                }
            }
            down_pf(e, i, dql, dqh, dsc, dd);
        });
    });
}

sycl::event launch3_rt(sycl::queue& q, int R, const uint8_t* ql_g, const uint8_t* qh_g, const int8_t* sc_g,
                       const sycl::half* d_g, const void* shd_s, const void* shd_v, const int* idx, const float* wgt,
                       const float* act, const float* sha, const float* ssc, float* out) {
    LAIATH_COUNT_SUBMIT();
    if (l3_split()) {
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>((size_t)HIDDEN * R, (size_t)WG3), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int g = (int)it.get_global_id(0);
                const int i0 = g / R, r = g % R;
                l3_body(i0, ql_g, qh_g, sc_g, d_g, shd_s, shd_v, idx + r * TOPK, wgt + r * TOPK,
                        act + (size_t)r * TOPK * FFN, sha + (size_t)r * FFN, ssc + r, out + (size_t)r * HIDDEN);
            });
        });
    }
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)HIDDEN, (size_t)WG3), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int i0 = (int)it.get_global_id(0);
#pragma unroll 1
            for (int r = 0; r < R; ++r)
                l3_body(i0, ql_g, qh_g, sc_g, d_g, shd_s, shd_v, idx + r * TOPK, wgt + r * TOPK,
                        act + (size_t)r * TOPK * FFN, sha + (size_t)r * FFN, ssc + r, out + (size_t)r * HIDDEN);
        });
    });
}

} // namespace q4m_moe_q5k_rows

// M-row form of laiath_qwen4moe_moe_q5k_decode for the MTP verify and the MTP batch (1 <= m <= 80): m <= 5 runs
// launch*<m>, 6 <= m <= 80 the R-row path (expert union); three device submissions per call either way.
// ctr: at least m words (the host allocates Q4M_MOE_CTR_WORDS).
extern "C" LAIATH_API
int laiath_qwen4moe_moe_q5k_decode_rows(
    const float* x, const uint16_t* router_w_bf16,
    const uint16_t* gate_d, const uint16_t* gate_dmin, const uint8_t* gate_scales, const uint8_t* gate_qh,
    const uint8_t* gate_qs,
    const uint16_t* up_d, const uint16_t* up_dmin, const uint8_t* up_scales, const uint8_t* up_qh,
    const uint8_t* up_qs,
    const uint8_t* down_ql, const uint8_t* down_qh, const int8_t* down_scales, const uint16_t* down_d,
    const uint16_t* sh_gate_sc, const int8_t* sh_gate_va, const uint16_t* sh_up_sc, const int8_t* sh_up_va,
    const uint16_t* sh_down_sc, const int8_t* sh_down_va, const float* shexp_gate_inp,
    float* out, float* logits, int32_t* idx, float* wgt, float* act, float* sha, float* ssc, float* xr,
    float* xs, uint32_t* ctr, int hidden, int ffn, int n_experts, int k, int m)
{
    using namespace q4m_moe_q5k_rows;
    if (m < 1 || m > R_MAX) return -4;
    if (!x || !router_w_bf16 || !gate_d || !gate_dmin || !gate_scales || !gate_qh || !gate_qs || !up_d
        || !up_dmin || !up_scales || !up_qh || !up_qs || !down_ql || !down_qh || !down_scales || !down_d
        || !sh_gate_sc || !sh_gate_va || !sh_up_sc || !sh_up_va || !sh_down_sc || !sh_down_va
        || !shexp_gate_inp || !out || !logits || !idx || !wgt || !act || !sha || !ssc || !xr || !xs || !ctr)
        return -4;
    if (hidden != HIDDEN || ffn != FFN || n_experts != NEXP || k != TOPK) return -4;
    // Same alignment rules as the m = 1 kernel; every per-row offset keeps them (row strides are multiples of 32 B).
    const uintptr_t a32 = (uintptr_t)gate_scales | (uintptr_t)up_scales | (uintptr_t)sh_gate_sc
        | (uintptr_t)sh_up_sc | (uintptr_t)sh_down_sc;
    const uintptr_t a16 = (uintptr_t)x | (uintptr_t)router_w_bf16 | (uintptr_t)gate_d | (uintptr_t)gate_dmin
        | (uintptr_t)gate_qh | (uintptr_t)gate_qs | (uintptr_t)up_d | (uintptr_t)up_dmin | (uintptr_t)up_qh
        | (uintptr_t)up_qs | (uintptr_t)down_ql | (uintptr_t)down_qh | (uintptr_t)down_scales
        | (uintptr_t)sh_gate_va | (uintptr_t)sh_up_va | (uintptr_t)sh_down_va | (uintptr_t)shexp_gate_inp
        | (uintptr_t)logits | (uintptr_t)idx | (uintptr_t)wgt | (uintptr_t)act | (uintptr_t)sha
        | (uintptr_t)xr | (uintptr_t)xs;
    const uintptr_t a4 = (uintptr_t)down_d | (uintptr_t)out | (uintptr_t)ssc | (uintptr_t)ctr;
    if ((a32 & 31) || (a16 & 15) || (a4 & 3)) return -4;
    try {
        sycl::queue& q = get_queue();
        auto H = [](const uint16_t* p) { return reinterpret_cast<const sycl::half*>(p); };
#define Q4M_Q5K_ROWS_CASE(MM) case MM: launch_all<MM>(q, x, router_w_bf16, H(gate_d), H(gate_dmin), gate_scales, \
            gate_qh, gate_qs, H(up_d), H(up_dmin), up_scales, up_qh, up_qs, down_ql, down_qh, down_scales, H(down_d), \
            sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp, out, logits, idx, wgt, \
            act, sha, ssc, xr, xs, ctr); break;
#define Q4M_Q5K_ROWSG_CASE(TT) case TT: launch_allg<TT>(q, ng, m, x, router_w_bf16, H(gate_d), H(gate_dmin), \
            gate_scales, gate_qh, gate_qs, H(up_d), H(up_dmin), up_scales, up_qh, up_qs, down_ql, down_qh, down_scales, \
            H(down_d), sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp, out, logits, \
            idx, wgt, act, sha, ssc, xr, xs, ctr); break;
        if (m > GROUP) {
            // KB2: 6..80 rows on the R-row path (expert union over all rows).
            uint32_t* ub = U::buffer(q);
            if (!ub) return -1;
            launch1_rt(q, m, x, router_w_bf16, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, shexp_gate_inp, sh_down_sc,
                       sh_down_va, logits, sha, ssc, xr, ctr, idx, wgt, xs, ub);
            launch2_rt(q, m, H(gate_d), H(gate_dmin), gate_scales, gate_qh, gate_qs, H(up_d), H(up_dmin), up_scales,
                       up_qh, up_qs, down_ql, down_qh, down_scales, H(down_d), xr, xs, act, ub);
            launch3_rt(q, m, down_ql, down_qh, down_scales, H(down_d), sh_down_sc, sh_down_va, idx, wgt, act, sha, ssc,
                       out);
            return 0;
        }
        if (m <= GROUP) {
            switch (m) {
                Q4M_Q5K_ROWS_CASE(1)
                Q4M_Q5K_ROWS_CASE(2)
                Q4M_Q5K_ROWS_CASE(3)
                Q4M_Q5K_ROWS_CASE(4)
                Q4M_Q5K_ROWS_CASE(5)
                default: return -4;
            }
        } else {
            const int ng = (m + GROUP - 1) / GROUP;
            switch (m - GROUP * (ng - 1)) {
                Q4M_Q5K_ROWSG_CASE(1)
                Q4M_Q5K_ROWSG_CASE(2)
                Q4M_Q5K_ROWSG_CASE(3)
                Q4M_Q5K_ROWSG_CASE(4)
                Q4M_Q5K_ROWSG_CASE(5)
                default: return -4;
            }
        }
#undef Q4M_Q5K_ROWS_CASE
#undef Q4M_Q5K_ROWSG_CASE
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q5k decode rows error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q5k decode rows error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q5k decode rows unknown foreign exception\n"); return -3;
    }
}

// ============================ expert-offload pair (KD1) ============================
// New entries rather than an extended laiath_qwen4moe_moe_q5k_decode[_rows]: the existing signatures are called by
// the resident arms (forward/qwen4moe_moe.rs) and have no slot for a record table; a null-router sentinel or a mode
// argument would change their -4 contract and every caller. Performance first: these entries run the same templated
// device code as the resident rows kernel (PTR only changes addresses), so the offload decode keeps the resident
// fast-tier launch shapes; variant count: one route + one experts symbol per band.

// Route half (1 <= m <= 5): L1 of laiath_qwen4moe_moe_q5k_decode_rows -> logits, idx, wgt, sha, ssc, xr (= bf16(x))
// and xs (32-element sub-block sums of xr), the last two read by the experts half. sh_down_sc / sh_down_va are only
// prefetched (as the resident L1 does). ctr: m u32 counters, zero at allocation, left 0 by every call.
extern "C" LAIATH_API
int laiath_qwen4moe_moe_q5k_route(
    const float* x, const uint16_t* router_w_bf16,
    const uint16_t* sh_gate_sc, const int8_t* sh_gate_va, const uint16_t* sh_up_sc, const int8_t* sh_up_va,
    const uint16_t* sh_down_sc, const int8_t* sh_down_va, const float* shexp_gate_inp,
    float* logits, int32_t* idx, float* wgt, float* sha, float* ssc, float* xr, float* xs, uint32_t* ctr,
    int hidden, int ffn, int n_experts, int k, int m)
{
    using namespace q4m_moe_q5k_rows;
    if (m < 1 || m > GROUP) return -4;  // offload pair: 1 <= m <= 5 (the M <= 5 body)
    if (!x || !router_w_bf16 || !sh_gate_sc || !sh_gate_va || !sh_up_sc || !sh_up_va || !sh_down_sc || !sh_down_va
        || !shexp_gate_inp || !logits || !idx || !wgt || !sha || !ssc || !xr || !xs || !ctr) return -4;
    if (hidden != HIDDEN || ffn != FFN || n_experts != NEXP || k != TOPK) return -4;
    const uintptr_t a32 = (uintptr_t)sh_gate_sc | (uintptr_t)sh_up_sc | (uintptr_t)sh_down_sc;
    const uintptr_t a16 = (uintptr_t)x | (uintptr_t)router_w_bf16 | (uintptr_t)sh_gate_va | (uintptr_t)sh_up_va
        | (uintptr_t)sh_down_va | (uintptr_t)shexp_gate_inp | (uintptr_t)logits | (uintptr_t)idx | (uintptr_t)wgt
        | (uintptr_t)sha | (uintptr_t)xr | (uintptr_t)xs;
    const uintptr_t a4 = (uintptr_t)ssc | (uintptr_t)ctr;
    if ((a32 & 31) || (a16 & 15) || (a4 & 3)) return -4;
    try {
        sycl::queue& q = get_queue();
#define Q4M_Q5K_ROUTE_CASE(MM) case MM: launch1<MM>(q, x, router_w_bf16, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, \
            shexp_gate_inp, sh_down_sc, sh_down_va, logits, sha, ssc, xr, ctr, idx, wgt, xs); break;
        switch (m) {
            Q4M_Q5K_ROUTE_CASE(1)
            Q4M_Q5K_ROUTE_CASE(2)
            Q4M_Q5K_ROUTE_CASE(3)
            Q4M_Q5K_ROUTE_CASE(4)
            Q4M_Q5K_ROUTE_CASE(5)
            default: return -4;
        }
#undef Q4M_Q5K_ROUTE_CASE
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q5k route error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q5k route error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q5k route unknown foreign exception\n"); return -3;
    }
}

// Experts half (1 <= m <= 5): L2 (routed Q5_K gate/up swiglu over xr / xs) + L3 (Q6_K down, fixed slot-order weighted
// sum, + ssc * Q8_0 shared down; no residual), idx / wgt / sha / ssc / xr / xs from the route's scratch, the routed
// weights from rec (device-readable [m * 8] table, entry t*8 + j = C-PTR record of expert idx[t*8 + j], every record
// 64 B aligned and REC_BYTES long). out row r == laiath_qwen4moe_moe_q5k_decode on row r, bit for bit.
extern "C" LAIATH_API
int laiath_qwen4moe_moe_q5k_experts(
    const uint8_t* const* rec, const uint16_t* sh_down_sc, const int8_t* sh_down_va,
    float* out, const int32_t* idx, const float* wgt, float* act, const float* sha, const float* ssc,
    const float* xr, const float* xs, int hidden, int ffn, int n_experts, int k, int m)
{
    using namespace q4m_moe_q5k_rows;
    if (m < 1 || m > GROUP) return -4;  // offload pair: 1 <= m <= 5 (the M <= 5 body)
    if (!rec || !sh_down_sc || !sh_down_va || !out || !idx || !wgt || !act || !sha || !ssc || !xr || !xs) return -4;
    if (hidden != HIDDEN || ffn != FFN || n_experts != NEXP || k != TOPK) return -4;
    const uintptr_t a32 = (uintptr_t)sh_down_sc;
    const uintptr_t a16 = (uintptr_t)sh_down_va | (uintptr_t)idx | (uintptr_t)wgt | (uintptr_t)act | (uintptr_t)sha
        | (uintptr_t)xr | (uintptr_t)xs;
    const uintptr_t a8 = (uintptr_t)rec;
    const uintptr_t a4 = (uintptr_t)out | (uintptr_t)ssc;
    if ((a32 & 31) || (a16 & 15) || (a8 & 7) || (a4 & 3)) return -4;
    try {
        sycl::queue& q = get_queue();
#define Q4M_Q5K_EXP_CASE(MM) case MM: experts_all<MM>(q, rec, sh_down_sc, sh_down_va, out, idx, wgt, act, sha, ssc, xr, \
            xs); break;
        switch (m) {
            Q4M_Q5K_EXP_CASE(1)
            Q4M_Q5K_EXP_CASE(2)
            Q4M_Q5K_EXP_CASE(3)
            Q4M_Q5K_EXP_CASE(4)
            Q4M_Q5K_EXP_CASE(5)
            default: return -4;
        }
#undef Q4M_Q5K_EXP_CASE
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q5k experts error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q5k experts error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q5k experts unknown foreign exception\n"); return -3;
    }
}
