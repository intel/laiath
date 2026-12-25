// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// dGPU (B70) variant of esimd_qwen4moe_moe_q5k_rows.cpp: origin/main 0711a3d3b's file VERBATIM except for this header, the namespace
// renames (q4m_moe_q5k_rows -> q4m_moe_q5k_rows_dgpu) and the `_dgpu` suffix on every exported entry. The MTP batch branch re-tuned esimd_qwen4moe_moe_q5k_rows.cpp for the PTL iGPU; every other device keeps
// main's exact kernels through these symbols (the Rust wrappers pick them when `gpu::q4m_igpu_batch_kernels()` is
// false). Body = that file plus the DFlash2 S1/perf edits of task 12-11 (shared expert dequantized once in launch 2), every row bit-equal to m = 1 unless the 2 <= m <= 8 union-major path is on (fm_on, tolerance contract).
// qwen4moe MTP verify MoE block of a Q5_K gate/up, Q6_K down, Q8_0 shared-expert layer (layers 32-39) for M = 2..20
// token rows in THREE launches (S2 perf r3, MoE m-row track; row cap 20 by row groups, KD-MOE). Qwen4Moe only; the M = 1 AR kernel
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
//      act[c][slot][i]: one weight read for all rows that picked e. t263: the integer decode + convert of each block
//      runs once for all covered rows (exact); the per-row float expressions are unchanged.
//   L3 (ESIMD, M x 2048 threads): thread (i, r) = id i * M + r runs the m = 1 launch-3 body for row r.
// Row groups (KD-MOE): m <= GROUP (5) runs the launches above (the pre-KD-MOE kernels, unchanged). m in 6..20 runs
//   L1 over all m rows (an item (task, row) is per row already), L2 as ng = ceil(m / 5) row groups (rows [5 g, 5 g + 5),
//   the last group the rest; each group runs the M <= 5 body, experts shared inside the group) and L3 as thread
//   (group, i) over the rows of its group: every row's operations and order are those of the M <= 5 kernel, so row r
//   stays bit-equal to the m = 1 kernel. Still three launches.
// Layouts: x f32 [M][2048], out f32 [M][2048]; scratch per row r: logits r*256, idx / wgt r*8, act r*4096, sha r*512,
// ssc r, xr r*2048, xs r*64, ctr r (u32, zero at allocation, reset by every call; CTR_MIN = m words, the host buffers
// hold Q4M_MOE_CTR_WORDS = 32). Only hidden 2048, ffn 512, n_experts 256, k 8, 2 <= m <= 20; anything else (or a
// null / misaligned pointer) returns -4 without launching.
// -1/-2/-3 SYCL / std / foreign exception. Fixed-order reductions; the only atomics are the integer tickets.
//
// Expert-offload pair (task 12-10-qwen4-moe-offload-16g KD1, plan C-PTR / C-EQ), 1 <= m <= 5, same device code:
//   laiath_qwen4moe_moe_q5k_route_dgpu   = L1 alone (row r's last router item runs row r's top-8 and resets ctr[r]):
//                                     logits, idx, wgt, sha, ssc, xr, xs of every row.
//   laiath_qwen4moe_moe_q5k_experts_dgpu = L2 + L3 with the routed weights read through the record table rec[t*8 + j] =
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
#include <mutex>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>
#include "ffi.h"

extern sycl::queue& get_queue();

namespace q4m_moe_q5k_rows_dgpu {
// TEST ONLY launch mask (bit 0 L1, bit 1 L2, bit 2 L3 [+ L4]; default 7): a timing test runs one launch alone.
static int g_launch_mask = 7;
// TEST ONLY fm-path variant (-1: read LAIATH_Q4M_MOE_ROWS_FMVAR once, default 0).
static int g_fm_var = -1;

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
ESIMD_INLINE void l1_task(int t, const float* x, const uint16_t* router_w,
                          const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                          const float* gate_inp, const void* shd_s, const void* shd_v, float* logits, float* sha,
                          float* ssc, float* xr, uint32_t* ctr, int* idx_out, float* wgt_out, float* xs) {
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


namespace xesimd = sycl::ext::intel::experimental::esimd;

// One c4 step of a covered row's accumulator (acc += (lo * xlo) * slo; acc += (hi * xhi) * shi) in the rounding form
// of the compiled m = 1 kernel: acc = fma(lo * xlo, slo, acc), then fma(hi * xhi, shi, acc). Written explicitly (fp
// contract off) so it does not depend on what the compiler would contract; probed on the box against the separate
// mul / add form and an fma(tl, slo, th * shi) chain start: only this form is bit-equal (all 97 bit_equal_m1 cases).
ESIMD_INLINE void q5chain(simd<float, 32>& acc, simd<float, 32> lof, simd<float, 32> xlo, float slo, simd<float, 32> hif,
                          simd<float, 32> xhi, float shi) {
    simd<float, 32> tl = lof * xlo;
    simd<float, 32> th = hif * xhi;
    acc = xesimd::fma(tl, simd<float, 32>(slo), acc);
    acc = xesimd::fma(th, simd<float, 32>(shi), acc);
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
    int ncov = 0;
#pragma unroll
    for (int c = 0; c < M; ++c) ncov += slots[c] != 0u ? 1 : 0;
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
        if (ncov == 1) {
            // One covered row: the m = 1 per-row body verbatim.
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
        } else {
            // t263: the integer decode + int -> float convert of block s (exact, row independent) runs once for all
            // covered rows; each row's float operations are the m = 1 kernel's compiled rounding chain written explicitly (q5chain).
            simd<float, 256> qf[2];                 // [w][c4 * 64 + (0 lo | 32 hi) + lane]
#pragma unroll
            for (int w = 0; w < 2; ++w) {
#pragma unroll
                for (int c4 = 0; c4 < 4; ++c4) {
                    simd<int32_t, 32> qb = qs[w].template select<32, 1>(c4 * 32);
                    simd<int32_t, 32> hb = qh[w];
                    simd<int32_t, 32> lo = (qb & 15) | (((hb >> (2 * c4)) & 1) << 4);
                    simd<int32_t, 32> hi = (qb >> 4) | (((hb >> (2 * c4 + 1)) & 1) << 4);
                    qf[w].template select<32, 1>(c4 * 64) = convert<float>(lo);
                    qf[w].template select<32, 1>(c4 * 64 + 32) = convert<float>(hi);
                }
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
                        simd<float, 32> lof = qf[w].template select<32, 1>(c4 * 64);
                        simd<float, 32> hif = qf[w].template select<32, 1>(c4 * 64 + 32);
                        q5chain(acc[c][w], lof, xlo, (float)S[w][s * 8 + 2 * c4], hif, xhi, (float)S[w][s * 8 + 2 * c4 + 1]);
                    }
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
    if (g_launch_mask & 2) launch2<M, true>(q, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                     nullptr, nullptr, nullptr, nullptr, xr, xs, idx, act, rec);
    if (g_launch_mask & 4) launch3<M, true>(q, nullptr, nullptr, nullptr, nullptr, sds, sdv, idx, wgt, act, sha, ssc, out, rec);
}

template <int M>
void launch_all(sycl::queue& q, const float* x, const uint16_t* router_w,
                const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc, const uint8_t* gqh, const uint8_t* gqs,
                const sycl::half* ud, const sycl::half* udm, const uint8_t* usc, const uint8_t* uqh, const uint8_t* uqs,
                const uint8_t* dql, const uint8_t* dqh, const int8_t* dsc, const sycl::half* dd,
                const void* sgs, const void* sgv, const void* sus, const void* suv, const void* sds, const void* sdv,
                const float* gate_inp, float* out, float* logits, int* idx, float* wgt, float* act, float* sha,
                float* ssc, float* xr, float* xs, uint32_t* ctr) {
    if (g_launch_mask & 1) launch1<M>(q, x, router_w, sgs, sgv, sus, suv, gate_inp, sds, sdv, logits, sha, ssc, xr, ctr, idx, wgt, xs);
    if (g_launch_mask & 2) launch2<M>(q, gd, gdm, gsc, gqh, gqs, ud, udm, usc, uqh, uqs, dql, dqh, dsc, dd, xr, xs, idx, act);
    if (g_launch_mask & 4) launch3<M>(q, dql, dqh, dsc, dd, sds, sdv, idx, wgt, act, sha, ssc, out);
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
    if (g_launch_mask & 1) launch1n(q, m, x, router_w, sgs, sgv, sus, suv, gate_inp, sds, sdv, logits, sha, ssc, xr, ctr, idx, wgt, xs);
    // KD-MOE-L2W: m 6..10 runs ONE l2_body<m> over all rows (an expert two row groups select is decoded once; each
    // row's act is the same l2_body arithmetic, so the bytes equal the per-group form); larger m keeps the groups.
    switch (m) {
#define Q4M_Q5K_L2W(MM) case MM: if (g_launch_mask & 2) launch2<MM>(q, gd, gdm, gsc, gqh, gqs, ud, udm, usc, uqh, uqs, dql, dqh, dsc, dd, xr, xs, idx, act); break;
        Q4M_Q5K_L2W(6) Q4M_Q5K_L2W(7) Q4M_Q5K_L2W(8) Q4M_Q5K_L2W(9) Q4M_Q5K_L2W(10)
#undef Q4M_Q5K_L2W
        default: if (g_launch_mask & 2) launch2g<T>(q, ng, gd, gdm, gsc, gqh, gqs, ud, udm, usc, uqh, uqs, dql, dqh, dsc, dd, xr, xs, idx, act);
    }
    if (g_launch_mask & 4) launch3g(q, ng, m, dql, dqh, dsc, dd, sds, sdv, idx, wgt, act, sha, ssc, out);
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
// ---------------- launch 2: routed gate/up (Q5_K), union-major ----------------
// Work-group grp < NT3: shared-expert down tile grp (longest work-groups first). Else (pair p, tile nt of 16 ffn rows):
// only the owner pair of expert e runs; 16 threads = 8 Q5_K blocks x {gate, up}. A thread gathers its 16 rows' block
// (qs 128 B, qh 32 B, scales 12 B, d, dmin per lane), converts each 5-bit value once and applies it to every covered row.
template <int M>
ESIMD_INLINE void l2_fm(int grp, int lid, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc, const uint8_t* gqh,
                        const uint8_t* gqs, const sycl::half* ud, const sycl::half* udm, const uint8_t* usc,
                        const uint8_t* uqh, const uint8_t* uqs, const float* xr, const int* idx, float* act,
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
    const uint8_t* qs = mat ? uqs : gqs;
    const uint8_t* qhp = mat ? uqh : gqh;
    const uint8_t* sc = mat ? usc : gsc;
    const sycl::half* dd = mat ? ud : gd;
    const sycl::half* dm = mat ? udm : gdm;
    const int n0 = nt * T2;
    const simd<uint32_t, 16> lane(0, 1);
    const simd<uint32_t, 16> blk = ((uint32_t)e * FFN + (uint32_t)n0 + lane) * 8u + (uint32_t)b;
    simd<uint32_t, 128> q[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) q[c] = g8(qs, blk * 128u + (uint32_t)(c * 32));
    simd<uint32_t, 128> qh = g8(qhp, blk * 32u);
    simd<uint32_t, 48> w = gv<3>(sc, blk * 12u);
    simd<float, 16> df = h16(dd, blk * 2u), mf = h16(dm, blk * 2u);
    const simd<uint32_t, 16> w0 = w.template select<16, 1>(0), w1 = w.template select<16, 1>(16), w2 = w.template select<16, 1>(32);
    simd<float, M * 16> acc = 0.0f;
    sfor<0, 4>([&](auto C) {
        constexpr int ch = decltype(C)::value;
        simd<float, 16> s0, m0, s1, m1;
        kq_scale<2 * ch>(w0, w1, w2, s0, m0);
        kq_scale<2 * ch + 1>(w0, w1, w2, s1, m1);
        simd<float, M * 64> xc;                            // covered rows only, loads issued together before the FMAs
        sfor<0, M>([&](auto R) {
            constexpr int r = decltype(R)::value;
            if ((cov >> r) & 1u)
                xc.template select<64, 1>(r * 64) = block_load<float, 64>(xr + (size_t)r * HIDDEN + b * 256 + ch * 64, properties{alignment<16>});
        });
        simd<uint32_t, 128> lo = (q[ch] & 0x0F0F0F0Fu) | (((qh >> (2 * ch)) & 0x01010101u) << 4);
        sub_apply<M, 0, 64>(lo, s0 * df, m0 * mf, cov, acc, xc);
        simd<uint32_t, 128> hi = ((q[ch] >> 4) & 0x0F0F0F0Fu) | (((qh >> (2 * ch + 1)) & 0x01010101u) << 4);
        sub_apply<M, 32, 64>(hi, s1 * df, m1 * mf, cov, acc, xc);
    });
    l2_epilogue<M>(lid, n0, cov, cslot, acc, act);
}

template <int M>
sycl::event launch2_fm(sycl::queue& q, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc, const uint8_t* gqh,
                       const uint8_t* gqs, const sycl::half* ud, const sycl::half* udm, const uint8_t* usc, const uint8_t* uqh,
                       const uint8_t* uqs, const float* xr, const int* idx, float* act, const void* sds, const void* sdv,
                       const float* sha, uint8_t* ws, bool with_shdown = true) {
    float* P = (float*)(ws + WS_P);
    const int nsh = with_shdown ? NT3 : 0;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)(nsh + M * TOPK * NT2) * 16, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<16 * M * 64>();
            l2_fm<M>((int)it.get_group(0), (int)it.get_local_id(0), gd, gdm, gsc, gqh, gqs, ud, udm, usc, uqh, uqs, xr, idx,
                     act, sds, sdv, sha, P, nsh);
        });
    });
}

// ---------------- launch 2, DPAS form (Q5_K): the rows as the DPAS A operand ----------------
// Same work-group / thread shape as l2_fm. Per 32-sub-block, two bf16 DPAS (K 16 each, repeat 8 = rows padded to 8)
// compute C[r][n] = sum_k (32 + q[n][k]) * bf16(x[r][k]) with exactly represented operands (32 + q, q = 5-bit Q5_K
// value, built as a bf16 by an exponent OR; bf16(x) is the model's own rounding of x for these layers), f32
// accumulate. Then acc[r] += dsc C[r] - (32 dsc + dmn) sum_k x[r][k]. The B dword of lane n pairs bytes (0, 2) /
// (1, 3) of a qs dword, i.e. k = 4 i + {0, 2} / {1, 3}: launch 1 stores each 32-group of bf16(x) as [evens][odds]
// (xp) to match. DPAS rows are independent and every row runs the same instructions for every m (repeat count
// always 8), so row r stays m- and other-row-invariant.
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
constexpr uint32_t Q5C = 0x42004200u, Q5MSK = 0x003C003Cu, Q5HB = 0x00010001u;   // bf16 32 + q: q << 2 into the mantissa

template <int M>
ESIMD_INLINE void l2_dp(int grp, int lid, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc, const uint8_t* gqh,
                        const uint8_t* gqs, const sycl::half* ud, const sycl::half* udm, const uint8_t* usc,
                        const uint8_t* uqh, const uint8_t* uqs, const int* idx, float* act, const void* shd_s,
                        const void* shd_v, const float* sha, float* P, int nsh, const uint16_t* xp, const float* xsum) {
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
    const uint8_t* qs = mat ? uqs : gqs;
    const uint8_t* qhp = mat ? uqh : gqh;
    const uint8_t* sc = mat ? usc : gsc;
    const sycl::half* dd = mat ? ud : gd;
    const sycl::half* dm = mat ? udm : gdm;
    const int n0 = nt * T2;
    const simd<uint32_t, 16> lane(0, 1);
    const simd<uint32_t, 16> blk = ((uint32_t)e * FFN + (uint32_t)n0 + lane) * 8u + (uint32_t)b;
    simd<uint32_t, 128> q[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) q[c] = g8(qs, blk * 128u + (uint32_t)(c * 32));
    simd<uint32_t, 128> qh = g8(qhp, blk * 32u);
    simd<uint32_t, 48> w = gv<3>(sc, blk * 12u);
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
        const simd<uint32_t, 128> hl = qh >> (2 * ch), hh = qh >> (2 * ch + 1);
        simd<float, 128> clo = dp8(((d << 2) & Q5MSK) | ((hl & Q5HB) << 6) | Q5C, a0);
        clo = dp8(clo, ((d >> 6) & Q5MSK) | (((hl >> 8) & Q5HB) << 6) | Q5C, a1);
        simd<float, 128> chi = dp8(((d >> 2) & Q5MSK) | ((hh & Q5HB) << 6) | Q5C, a2);
        chi = dp8(chi, ((d >> 10) & Q5MSK) | (((hh >> 8) & Q5HB) << 6) | Q5C, a3);
        simd<float, 16> s0, m0, s1, m1;
        kq_scale<2 * ch>(w0, w1, w2, s0, m0);
        kq_scale<2 * ch + 1>(w0, w1, w2, s1, m1);
        const simd<float, 16> d0 = s0 * df, d1 = s1 * df;
        const simd<float, 16> k0 = xe::fma(m0, mf, d0 * 32.0f), k1 = xe::fma(m1, mf, d1 * 32.0f);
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
    l2_epilogue<M>(lid, n0, cov, cslot, acc, act);
}

template <int M>
sycl::event launch2_dp(sycl::queue& q, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc, const uint8_t* gqh,
                       const uint8_t* gqs, const sycl::half* ud, const sycl::half* udm, const uint8_t* usc, const uint8_t* uqh,
                       const uint8_t* uqs, const int* idx, float* act, const void* sds, const void* sdv, const float* sha,
                       uint8_t* ws, bool with_shdown) {
    float* P = (float*)(ws + WS_P);
    const uint16_t* xp = (const uint16_t*)(ws + WS_XP);
    const float* xsum = (const float*)(ws + WS_XS);
    const int nsh = with_shdown ? NT3 : 0;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)(nsh + M * TOPK * NT2) * 16, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<16 * M * 64>();
            l2_dp<M>((int)it.get_group(0), (int)it.get_local_id(0), gd, gdm, gsc, gqh, gqs, ud, udm, usc, uqh, uqs, idx, act,
                     sds, sdv, sha, P, nsh, xp, xsum);
        });
    });
}

// ---------------- launch 3: routed down (Q6_K), union-major ----------------
// Work-group (pair p, tile t of T3 = 64 outputs); 16 threads: lid = 4 st + kq, outputs 16 st .. 16 st + 15 of the
// tile, K quarter kq = half hf of Q6_K block b (128 ffn columns: ql 64 B, qh 32 B, 8 scales, d per lane). Value
// q - 32 is formed exactly as an int8 per byte (6-bit two's complement sign extension); per 16 columns
// acc += (d sc) sum_k (q_k - 32) act_k. Fixed-order SLM reduce over kq; P[r][slot][i] for every slot holding e.
template <int M>
ESIMD_INLINE void l3_fm(int grp, int lid, const uint8_t* dql, const uint8_t* dqh, const int8_t* dsc_, const sycl::half* dd,
                        const int* idx, const float* act, float* P) {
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
    const int b = kq >> 1, hf = kq & 1;
    const simd<uint32_t, 16> blk = ((uint32_t)e * HIDDEN + (uint32_t)i0 + lane) * 2u + (uint32_t)b;
    simd<uint32_t, 128> ql0 = g8(dql, blk * 128u + (uint32_t)(hf * 64));
    simd<uint32_t, 128> ql1 = g8(dql, blk * 128u + (uint32_t)(hf * 64 + 32));
    simd<uint32_t, 128> qh = g8(dqh, blk * 64u + (uint32_t)(hf * 32));
    simd<uint32_t, 32> scw = gv<2>(dsc_, blk * 16u + (uint32_t)(hf * 8));
    simd<float, 16> df = h16(dd, blk * 2u);
    int jf[M];
#pragma unroll
    for (int r = 0; r < M; ++r) jf[r] = cslot[r] ? __builtin_ctz(cslot[r]) : 0;
    simd<float, M * 16> acc = 0.0f;
    sfor<0, 4>([&](auto U) {
        constexpr int u = decltype(U)::value;
        simd<float, M * 32> xc;
        sfor<0, M>([&](auto R) {
            constexpr int r = decltype(R)::value;
            if ((cov >> r) & 1u)
                xc.template select<32, 1>(r * 32) = block_load<float, 32>(act + ((size_t)r * TOPK + jf[r]) * FFN + k0 + u * 32, properties{alignment<16>});
        });
        simd<uint32_t, 128> qa = (u & 1) ? ql1 : ql0;
        simd<uint32_t, 128> v = ((qa >> (4 * (u >> 1))) & 0x0F0F0F0Fu) | (((qh >> (2 * u)) & 0x03030303u) << 4);
        v = v ^ 0x20202020u;                               // 6-bit two's complement of q - 32
        simd<uint32_t, 128> sgn = v & 0x20202020u;
        v = v | (sgn << 1) | (sgn << 2);                   // sign-extend to int8 per byte (no cross-byte carry)
        simd<float, 512> qf = bytes_f<true>(v);
        // scales 2u (k 0..15) and 2u + 1 (k 16..31): bytes of dword (2u) / 4 of scw
        simd<uint32_t, 16> sw = scw.template select<16, 1>(((2 * u) / 4) * 16);
        simd<int32_t, 16> s0i = simd<int32_t, 16>(sw << (24 - 8 * ((2 * u) % 4))) >> 24;
        simd<int32_t, 16> s1i = simd<int32_t, 16>(sw << (24 - 8 * ((2 * u + 1) % 4))) >> 24;
        simd<float, 16> ds0 = convert<float>(s0i) * df, ds1 = convert<float>(s1i) * df;
        sfor<0, M>([&](auto R) {
            constexpr int r = decltype(R)::value;
            if ((cov >> r) & 1u) {
                simd<float, 32> xv = xc.template select<32, 1>(r * 32);
                simd<float, 16> s = qf.template select<16, 1>(0) * xv[0];
#pragma unroll
                for (int k = 1; k < 16; ++k) s = xe::fma(simd<float, 16>(qf.template select<16, 1>(k * 16)), simd<float, 16>((float)xv[k]), s);
                simd<float, 16> s2 = qf.template select<16, 1>(16 * 16) * xv[16];
#pragma unroll
                for (int k = 17; k < 32; ++k) s2 = xe::fma(simd<float, 16>(qf.template select<16, 1>(k * 16)), simd<float, 16>((float)xv[k]), s2);
                simd<float, 16> a = acc.template select<16, 1>(r * 16);
                acc.template select<16, 1>(r * 16) = a + xe::fma(s, ds0, simd<float, 16>(s2 * ds1));
            }
        });
    });
    l3_epilogue<M>(lid, i0, cov, cslot, acc, P);
}

template <int M>
sycl::event launch3_fm(sycl::queue& q, const uint8_t* dql, const uint8_t* dqh, const int8_t* dsc, const sycl::half* dd,
                       const int* idx, const float* act, uint8_t* ws) {
    float* P = (float*)(ws + WS_P);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)M * TOPK * NT3 * 16, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<16 * M * 64>();
            l3_fm<M>((int)it.get_group(0), (int)it.get_local_id(0), dql, dqh, dsc, dd, idx, act, P);
        });
    });
}

inline int fm_var() {
    if (g_fm_var < 0) { const char* e = laiath_diag_getenv("LAIATH_Q4M_MOE_Q5K_ROWS_FMVAR"); g_fm_var = e ? std::atoi(e) & 63 : 0; }
    return g_fm_var;
}
inline bool fm_on() {
    // Unset: on, except in a process that requested the exact verify kernels (DFlash2).
    static const bool on = [] {
        const char* e = laiath_diag_getenv("LAIATH_Q4M_MOE_Q5K_ROWS_FMA");
        return e ? e[0] != '0' : laiath_q4m_exact_verify_latch() == 0;
    }();
    return on;
}
} // namespace fm
// ======== union-major path END ========

} // namespace q4m_moe_q5k_rows_dgpu

// M-row form of laiath_qwen4moe_moe_q5k_decode for the MTP verify and the batched body (2 <= m <= 20); see the
// file comment. ctr: at least m words (CTR_MIN; the host allocates Q4M_MOE_CTR_WORDS).
extern "C" LAIATH_API
int laiath_qwen4moe_moe_q5k_decode_rows_dgpu(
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
    using namespace q4m_moe_q5k_rows_dgpu;
    if (m < 2 || m > M_MAX) return -4;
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
        if (m <= fm::MP && fm::fm_on()) {
            // Union-major path (verify contract): launch1fm (router + shared gate/up + top-8, one weight pass for all
            // rows), launch 2 (routed gate/up, union-major), launch 3 (routed + shared down).
            uint8_t* ws = fm::ws_buf(q);
            if (!ws) return -1;
            // Launch 3: the bit-equal path's routed + shared down (per (output, row) thread; measured faster than the
            // union-major Q6_K down + combine here); FMVAR bit 1 selects the union-major down (shared down in launch 2).
            const bool l3fm = (fm::fm_var() & 2) != 0;
            // Launch 2: DPAS gate/up form by default (A operand xp/xsum comes from launch1fm); FMVAR bit 4 (16) selects
            // the FMA form (also forced with bit 0, the bit-equal path's launch 1, which writes no xp/xsum).
            const bool l2dp = (fm::fm_var() & 17) == 0;
#define Q4M_Q5K_FM_CASE(MM) case MM: \
            if (g_launch_mask & 1) { if (fm::fm_var() & 1) launch1<MM>(q, x, router_w_bf16, sh_gate_sc, sh_gate_va, sh_up_sc, \
                sh_up_va, shexp_gate_inp, sh_down_sc, sh_down_va, logits, sha, ssc, xr, ctr, idx, wgt, xs); \
                else fm::launch1fm<MM, uint16_t, true, 1>(q, x, router_w_bf16, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, \
                shexp_gate_inp, logits, idx, wgt, sha, ssc, xr, ctr, ws); } \
            if (g_launch_mask & 2) { if (l2dp) fm::launch2_dp<MM>(q, H(gate_d), H(gate_dmin), gate_scales, gate_qh, \
                gate_qs, H(up_d), H(up_dmin), up_scales, up_qh, up_qs, idx, act, sh_down_sc, sh_down_va, sha, ws, l3fm); \
                else fm::launch2_fm<MM>(q, H(gate_d), H(gate_dmin), gate_scales, gate_qh, gate_qs, H(up_d), \
                H(up_dmin), up_scales, up_qh, up_qs, xr, idx, act, sh_down_sc, sh_down_va, sha, ws, l3fm); } \
            if (g_launch_mask & 4) { if (!l3fm) launch3<MM>(q, down_ql, down_qh, down_scales, H(down_d), sh_down_sc, \
                sh_down_va, idx, wgt, act, sha, ssc, out); \
                else { fm::launch3_fm<MM>(q, down_ql, down_qh, down_scales, H(down_d), idx, act, ws); \
                fm::launch4_fm(q, MM, wgt, ssc, out, ws); } } \
            break;
            switch (m) {
                Q4M_Q5K_FM_CASE(2)
                Q4M_Q5K_FM_CASE(3)
                Q4M_Q5K_FM_CASE(4)
                Q4M_Q5K_FM_CASE(5)
                Q4M_Q5K_FM_CASE(6)
                Q4M_Q5K_FM_CASE(7)
                Q4M_Q5K_FM_CASE(8)
                default: return -4;
            }
#undef Q4M_Q5K_FM_CASE
        } else if (m <= GROUP) {
            switch (m) {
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

// Route half (1 <= m <= 5): L1 of laiath_qwen4moe_moe_q5k_decode_rows_dgpu -> logits, idx, wgt, sha, ssc, xr (= bf16(x))
// and xs (32-element sub-block sums of xr), the last two read by the experts half. sh_down_sc / sh_down_va are only
// prefetched (as the resident L1 does). ctr: m u32 counters, zero at allocation, left 0 by every call.
extern "C" LAIATH_API
int laiath_qwen4moe_moe_q5k_route_dgpu(
    const float* x, const uint16_t* router_w_bf16,
    const uint16_t* sh_gate_sc, const int8_t* sh_gate_va, const uint16_t* sh_up_sc, const int8_t* sh_up_va,
    const uint16_t* sh_down_sc, const int8_t* sh_down_va, const float* shexp_gate_inp,
    float* logits, int32_t* idx, float* wgt, float* sha, float* ssc, float* xr, float* xs, uint32_t* ctr,
    int hidden, int ffn, int n_experts, int k, int m)
{
    using namespace q4m_moe_q5k_rows_dgpu;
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
#define Q4M_Q5K_ROUTE_CASE(MM) case MM: if (g_launch_mask & 1) launch1<MM>(q, x, router_w_bf16, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, \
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
int laiath_qwen4moe_moe_q5k_experts_dgpu(
    const uint8_t* const* rec, const uint16_t* sh_down_sc, const int8_t* sh_down_va,
    float* out, const int32_t* idx, const float* wgt, float* act, const float* sha, const float* ssc,
    const float* xr, const float* xs, int hidden, int ffn, int n_experts, int k, int m)
{
    using namespace q4m_moe_q5k_rows_dgpu;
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

// Test-only setters: launch mask 1..7 sets it (other values only read); fm variant v >= 0 sets it. Both return the old value.
extern "C" LAIATH_API int laiath_qwen4moe_moe_q5k_rows_launch_mask_dgpu(int mask) {
    const int old = q4m_moe_q5k_rows_dgpu::g_launch_mask;
    if (mask >= 1 && mask <= 7) q4m_moe_q5k_rows_dgpu::g_launch_mask = mask;
    return old;
}
extern "C" LAIATH_API int laiath_qwen4moe_moe_q5k_rows_fm_variant_dgpu(int v) {
    const int old = q4m_moe_q5k_rows_dgpu::g_fm_var;
    if (v >= 0) q4m_moe_q5k_rows_dgpu::g_fm_var = v;
    return old;
}
