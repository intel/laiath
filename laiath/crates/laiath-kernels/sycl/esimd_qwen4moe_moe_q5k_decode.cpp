// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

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
// Only hidden 2048, ffn 512, n_experts 256, k 8; any other shape, a null pointer or a misaligned pointer
// returns -4 without launching. -1/-2/-3 SYCL / std / foreign exception.
#pragma clang fp contract(off) reassociate(off)
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>
#include "ffi.h"

extern sycl::queue& get_queue();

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
                    uint32_t* ctr, int* idx_out, float* wgt_out, float* xs) {
    constexpr int N_TASK = NEXP + FFN + 1;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(N_TASK), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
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
            else if (t < NEXP + FFN) {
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
                // prefetch shexp-down rows 4i..4i+3 for launch 3 (L1 uncached, L3 cached): values 2048 B, scales 128 B
                {
                    const uint32_t* pv = (const uint32_t*)((const int8_t*)shd_v + (size_t)i * 4 * FFN);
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
                    const float* xr, const float* xs, const int* idx_in, float* act) {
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
            const int e = eidx[r];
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

sycl::event launch3(sycl::queue& q, const uint8_t* ql_g, const uint8_t* qh_g, const int8_t* sc_g, const sycl::half* d_g,
                    const void* shd_s, const void* shd_v,
                    const int* idx, const float* wgt, const float* act, const float* sha, const float* ssc,
                    float* out) {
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
#pragma unroll
                for (int eb = 0; eb < EB; ++eb) {
                    const int e = eidx[j0 + eb];
                    const size_t blk0 = ((size_t)e * HIDDEN + (size_t)i0) * 2;
                    ql[eb] = ldw<L3_W_HINT, uint8_t, 256 * R3>(ql_g + blk0 * 128);
                    qh[eb] = ldw<L3_W_HINT, uint8_t, 128 * R3>(qh_g + blk0 * 64);
                    sci[eb] = ldw<L3_W_HINT, int8_t, 32 * R3>(sc_g + blk0 * 16);
                    dh[eb] = ldw<L3_W_HINT, sycl::half, 4 * R3, 4>(d_g + blk0);
                }
#pragma unroll
                for (int eb = 0; eb < EB; ++eb) {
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

            // shared expert down (Q8_0 SOA, 512 cols = 16 blocks), sha chunk loaded once for all R3 rows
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
        });
    });
}

} // namespace q4m_moe_q5k


extern "C" LAIATH_API
int laiath_qwen4moe_moe_q5k_decode(
    const float* x, const uint16_t* router_w_bf16,
    const uint16_t* gate_d, const uint16_t* gate_dmin, const uint8_t* gate_scales, const uint8_t* gate_qh,
    const uint8_t* gate_qs,
    const uint16_t* up_d, const uint16_t* up_dmin, const uint8_t* up_scales, const uint8_t* up_qh,
    const uint8_t* up_qs,
    const uint8_t* down_ql, const uint8_t* down_qh, const int8_t* down_scales, const uint16_t* down_d,
    const uint16_t* sh_gate_sc, const int8_t* sh_gate_va, const uint16_t* sh_up_sc, const int8_t* sh_up_va,
    const uint16_t* sh_down_sc, const int8_t* sh_down_va, const float* shexp_gate_inp,
    float* out, float* logits, int32_t* idx, float* wgt, float* act, float* sha, float* ssc, float* xr,
    float* xs, uint32_t* ctr, int hidden, int ffn, int n_experts, int k)
{
    using namespace q4m_moe_q5k;
    if (!x || !router_w_bf16 || !gate_d || !gate_dmin || !gate_scales || !gate_qh || !gate_qs || !up_d
        || !up_dmin || !up_scales || !up_qh || !up_qs || !down_ql || !down_qh || !down_scales || !down_d
        || !sh_gate_sc || !sh_gate_va || !sh_up_sc || !sh_up_va || !sh_down_sc || !sh_down_va
        || !shexp_gate_inp || !out || !logits || !idx || !wgt || !act || !sha || !ssc || !xr || !xs || !ctr)
        return -4;
    if (hidden != HIDDEN || ffn != FFN || n_experts != NEXP || k != TOPK) return -4;
    // 32 B: Q5_K scales planes (64 + 32 B loads) and Q8_0 scale planes; 16 B: every other block load /
    // prefetch base (router, Q5_K d/dmin/qh/qs, Q6_K ql/qh/scales, Q8 values, x, gate_inp, scratch vectors);
    // 4 B: Q6_K d plane, out, ssc, ctr.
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
        launch1(q, x, router_w_bf16, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, shexp_gate_inp, sh_down_sc,
                sh_down_va, logits, sha, ssc, xr, ctr, idx, wgt, xs);
        launch2(q, H(gate_d), H(gate_dmin), gate_scales, gate_qh, gate_qs, H(up_d), H(up_dmin), up_scales, up_qh,
                up_qs, down_ql, down_qh, down_scales, H(down_d), xr, xs, idx, act);
        launch3(q, down_ql, down_qh, down_scales, H(down_d), sh_down_sc, sh_down_va, idx, wgt, act, sha, ssc, out);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q5k decode error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q5k decode error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q5k decode unknown foreign exception\n"); return -3;
    }
}
