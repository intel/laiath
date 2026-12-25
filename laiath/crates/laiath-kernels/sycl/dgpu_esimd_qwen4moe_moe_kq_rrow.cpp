// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// 12-11 S2 KR-K1a: B70 (dGPU) R-row MoE block of a Q4_K gate/up, Q5_K down, Q8_0 shared-expert layer (qwen4moe layers
// 8-31) for the ragged DFlash2 verify: R = 1..32 token rows of up to 4 sessions in ONE entry call (no host loop over
// rows, sessions or row groups). Route by R (KR-K1a sweep, card 1, single session, warm b2b; this file's kernels vs
// the existing entry at the same R: R 2..5 ratio 1.07-1.11, R 6..20 ratio 0.86-0.98):
//   R = 1      -> laiath_qwen4moe_moe_q4k_decode (the AR m = 1 kernel, 3 submissions);
//   R = 2..5   -> laiath_qwen4moe_moe_q4k_decode_rows_dgpu (the solo verify entry, exact-M path);
//   R = 6..32  -> the three submissions of this file (L1, L2, L3), the same three at every R.
// New symbol only: laiath_qwen4moe_moe_q4k_rrow_dgpu.
//
// Existing entry considered: laiath_qwen4moe_moe_q4k_decode_rows_dgpu (dgpu_esimd_qwen4moe_moe_kq_rows.cpp, the solo
// verify entry, m 2..20). It was not extended by a parameter or a sentinel because its m > 5 path is the KD-MOE row
// group form (launch-2 expert union per group of 8 rows, launch 3 one thread per (output, row) reloading 18 KB of
// act / sha per output): at R = 20 its launch 2 reads the experts the groups share once per group and its launch 3 is
// bound by the per-row dequant and act reloads (KR-K1a probe, card 1: L2 210 us, L3 147 us of 415 us). Changing that
// path would change the solo verify kernel S1 ships; a new symbol keeps it byte-identical.
//
// Row contract: row r of this call equals laiath_qwen4moe_moe_q4k_decode (the AR m = 1 kernel) on row r BIT FOR BIT,
// hence also the solo rows entry on any session's rows (itself bit-equal to m = 1). Every per-row value is computed
// by the same expressions in the same order as the rows kernel's per-row bodies (copied verbatim below); only the
// assignment of work to threads and the sharing of weight loads differ:
// (Structure below = kernel_optimizer S2/perf round 4 node 7, run q4m_s2p_r4_moe_q4k_rrow_r20: R = 20 0.415 -> 0.353 ms.)
//   L1 (x rounding folded in: L1 rounds x inline with the same bf16 rounding; aux WG a writes xr[r] = bf16(x[r])).
//   L1 (router + shared-expert gate/up + top-8), ONE pass over all R rows: NAUX = 4 aux WGs (xr, gate_inp dot and ssc
//      of rows 8a .. 8a + 7), then per row chunk (nch = ceil(R / 8) chunks of cs <= 8 rows) GRR router WGs and GSS
//      shared gate/up WGs; a router / shared thread owns 2 output rows of one K slice, loads their weights once and
//      runs each (row, output) with its own accumulator in the m = 1 order. ONE integer ticket (word 0) over all
//      GRR * nch router WGs: the last one runs the exact top-8 + softmax of every row (rows lid, lid + 16), then
//      publishes the owner-slot list of ALL R rows (the slots s = r * 8 + j whose expert is held by no earlier slot,
//      ascending, then LIST_END) and the listed count U (word TOTW).
//   L2 (routed gate/up + SwiGLU): a persistent grid of L2_NWG work-groups loops over the dense item list (U owner
//      experts x 256 ffn tiles; each distinct expert's gate/up blocks are read once per call); an item computes act
//      for every row holding the expert with the rows kernel's per-row bodies (one covered row: q4k_blk_acc; two or
//      more: the once-dequant tile and chain2, rows in pairs); SLM partials double-buffered by iteration parity. Same
//      KS2 / BPT2 K-split, so every ffn row's reduction tree is the m = 1 one. Its WG 0 resets the ticket words.
//   L3 (routed Q5_K down + combine + shared expert down): thread (row r, tile of T3 = L3_TS = 2 (R <= 8) or
//      L3_T = 4 outputs); per slot j the row's act[j] is loaded once and the T3 rows' scale bytes in one load,
//      applied to the T3 outputs with the m = 1 launch-3 body (per output the same products in the same order, exact
//      int -> float of the 5-bit values, slot order j = 0..7, comb += w * sum(acc)); the rows of one tile are adjacent
//      threads of a 16-thread work-group, so a down row two rows share hits the cache.
// Layouts: x f32 [R][2048]; out f32 [R][2048]. Scratch per row r (caller-owned, device; the rows kernel's layout):
// logits r*256, idx / wgt r*8, act r*4096, sha r*512, ssc r, xr r*2048. Rows >= R are never read or written.
// Only hidden 2048, ffn 512, n_experts 256, k 8, 1 <= m <= 32; any other shape, a null or misaligned pointer returns
// -4 without launching. -1/-2/-3 SYCL / std / foreign exception.
// Deterministic: fixed-order reductions; the only atomic is the integer L1 router ticket (word 0) in this file's own
// device buffer, reset by L2 every call (the work assignment never depends on the arrival order).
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

namespace q4m_moe_kq_rrow_dgpu {

using namespace sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;

constexpr int HIDDEN = 2048, FFN = 512, NEXP = 256, TOPK = 8;
constexpr int R_MAX = 32;    // row cap of one call (R_SERVE_MAX)
constexpr int R_SOLO = 5;    // m <= R_SOLO routes to the existing m = 1 / solo rows entries (file comment)
constexpr int G1 = 8;        // launch-1 row chunk cap (aux WG rows, router / shared chunk rows)
constexpr int NG1_MAX = R_MAX / G1;
constexpr int GTK = 4;       // word 0: launch-1 router ticket; words 1..3 and GTK: unused, still reset by L2 (layout kept)
constexpr int TOTW = 8;      // word: number of listed owner slots U (written by the list builder, read by launch 2)
constexpr int LIST_OFF = 16; // owner-slot list: words 16 .. 16 + R_MAX * TOPK
constexpr int CTR_WORDS = LIST_OFF + R_MAX * TOPK;
constexpr uint32_t LIST_END = 0xFFFFFFFFu;
static_assert(TOTW > GTK && TOTW < LIST_OFF, "owner-count word overlaps");
static_assert(NG1_MAX <= GTK, "group ticket words overlap the cross-group word");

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

// The m = 1 kernel's tunables (the per-row reduction trees must match it).
constexpr int KR = 4, KS1 = 4, RPW = 4, GI = 8;                // launch 1
constexpr int KS2 = 4, RPT = 2, RPW2 = 1;                      // launch 2
constexpr int L3_LWS = 16;
constexpr int L3_T = 4;      // launch-3 outputs per thread, R > 8 (KO round-4 node 7 sweep {2, 4, 8})
constexpr int L3_TS = 2;     // launch-3 outputs per thread, R <= 8

// ============================ launch 1 ============================
constexpr int WG_T1 = RPW * KR;
constexpr int SLR = HIDDEN / KR;
constexpr int SLS = HIDDEN / KS1;
constexpr int GSL = HIDDEN / GI;
static_assert(WG_T1 >= G1 && 2 * WG_T1 >= R_MAX, "list builder: two rows per thread");
static_assert(WG_T1 * 128 == HIDDEN, "launch-1 aux WG writes xr rows at 128 columns per thread");
constexpr int NAUX = NG1_MAX;            // aux work-groups (xr / gate_inp / ssc of G1 rows each)
constexpr int L1_SLM = 4096;
static_assert(WG_T1 * R_MAX * 8 <= L1_SLM && WG_T1 * G1 * 8 <= L1_SLM && L1_SLM >= 64 + R_MAX * 4 + 64, "launch-1 SLM too small");

// Owner-slot list of all R rows (one WG of WG_T1 threads; thread lid owns rows lid and lid + WG_T1 < RC). A slot
// s = r * 8 + j is listed when no slot before it holds the same expert (the launch-2 first-selector owner rule).
// RC (8, 16 or 32, >= R) only sizes the scan.
template <int RC>
ESIMD_INLINE void build_list(int lid, int R, const int* idx_all, uint32_t* lst) {
    constexpr int NH = (RC + WG_T1 - 1) / WG_T1;
    simd<int32_t, RC * TOPK> ids = -1;
#pragma unroll
    for (int r2 = 0; r2 < RC; ++r2) {
        if (r2 < R)
            ids.template select<TOPK, 1>(r2 * TOPK) = block_load<int32_t, TOPK>(
                idx_all + r2 * TOPK, properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>});
    }
    const simd<int32_t, RC * TOPK> iota(0, 1);
    constexpr uint32_t MB = 64;   // SLM masks (one u32 per row)
#pragma unroll
    for (int h = 0; h < NH; ++h) {
        const int r = lid + h * WG_T1;
        uint32_t mask = 0u;
        if (r < R) {
            simd<int32_t, TOPK> row = ids.template select<TOPK, 1>(r * TOPK);
#pragma unroll
            for (int j = 0; j < TOPK; ++j) {
                simd_mask<RC * TOPK> hit = (ids == (int32_t)row[j]) & (iota < (r * TOPK + j));
                mask |= (hit.any() ? 0u : 1u) << j;
            }
        }
        slm_scalar_store<uint32_t>(MB + (uint32_t)r * 4u, mask);
    }
    if constexpr (RC < 16) slm_scalar_store<uint32_t>(MB + (uint32_t)(RC + lid) * 4u, 0u);   // pad to the 16-word load
    barrier();
    simd<uint32_t, (RC < 16 ? 16 : RC)> mv = slm_block_load<uint32_t, (RC < 16 ? 16 : RC)>(MB);
    uint32_t total = 0u;
    uint32_t base[2] = {0u, 0u};
#pragma unroll
    for (int r2 = 0; r2 < RC; ++r2) {
        const uint32_t pc = (uint32_t)__builtin_popcount(mv[r2]);
        total += pc;
        base[0] += (r2 < lid) ? pc : 0u;
        base[1] += (r2 < lid + WG_T1) ? pc : 0u;
    }
#pragma unroll
    for (int h = 0; h < NH; ++h) {
        const int r = lid + h * WG_T1;
        if (r < R) {
            uint32_t mm = mv[r];
            uint32_t k = base[h];
#pragma unroll 1
            while (mm != 0u) {
                const int j = __builtin_ctz(mm);
                mm &= mm - 1u;
                lst[k++] = (uint32_t)(r * TOPK + j);
            }
        }
    }
#pragma unroll 1
    for (uint32_t k = total + (uint32_t)lid; k < (uint32_t)(R * TOPK); k += (uint32_t)WG_T1) lst[k] = LIST_END;
    if (lid == 0) lst[TOTW - LIST_OFF] = total;   // U = distinct experts of the call (the persistent launch-2 loop bound)
}

// Launch-1 work-group `grp`. The rows are cut into nch chunks of cs <= 8 rows (nch = ceil(R / 8), cs = ceil(R / nch));
// a work-group runs one chunk. grp 0 .. NAUX-1 = aux WGs (aux WG a: xr, gate_inp dot and ssc of rows 8a .. 8a + 7),
// then GRR router WGs per chunk (RW_R = 4 * RPR output rows each), then GSS shared gate/up WGs per chunk
// (RW_S = 4 * RPS output rows each). A router / shared thread owns RPR / RPS output rows of one K slice: it loads
// their weight slices once, rounds x of a row once (bf16r) and applies it to all of its output rows with each
// (row, output)'s own accumulator -- the rows kernel's per-row code verbatim (the in-thread chain, the K-slice
// split KR / KS1 and the slice-sum order are unchanged). SLM partial of (thread, chunk row, output t): router
// ((lid * 8 + rl) * RPR + t) * 4 B (one f32), shared ((lid * 8 + rl) * RPS + t) * 8 B (gate, up). One integer
// ticket (word 0) over all router WGs: the last one runs the exact top-8 + softmax of every row (rows lid, lid + 16)
// and builds the owner list.
constexpr int RPR = 2, RPS = 2;   // output rows per router / shared thread (KO round-4 node 7)
constexpr int RW_R = 4 * RPR, GRR = NEXP / RW_R;
constexpr int RW_S = 4 * RPS, GSS = FFN / RW_S;
static_assert(NEXP % RW_R == 0 && FFN % RW_S == 0 && KR == 4 && KS1 == 4 && WG_T1 == 16, "launch-1 thread map");
static_assert(WG_T1 * 8 * (RPR > RPS ? RPR : RPS) * 8 <= L1_SLM, "launch-1 partial SLM");

template <int RC>
ESIMD_INLINE void l1_body(int grp, int lid, int R, int nch, int cs, const float* x, const uint16_t* router_w,
                          const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                          const float* gate_inp, float* logits, float* sha, float* ssc,
                          uint32_t* ctr, int* idx_out, float* wgt_out, uint32_t* lst, float* xr) {
    if (grp < NAUX) {
        const int r0 = grp * G1;
        if (r0 >= R) return;                             // uniform in the WG, before any barrier
        const int M = (R - r0 < G1) ? (R - r0) : G1;
        const float* xa = x + (size_t)r0 * HIDDEN;
#pragma unroll 1
        for (int r = 0; r < M; ++r) {
            const size_t o = (size_t)r * HIDDEN + (size_t)lid * 128;
            simd<float, 64> a = bf16r<64>(block_load<float, 64>(xa + o));
            simd<float, 64> b = bf16r<64>(block_load<float, 64>(xa + o + 64));
            block_store<float, 64>(xr + (size_t)r0 * HIDDEN + o, a);
            block_store<float, 64>(xr + (size_t)r0 * HIDDEN + o + 64, b);
        }
        if (lid < GI) {
            const int c0 = lid * GSL;
            simd<float, 64> wv[GSL / 64];
#pragma unroll
            for (int u = 0; u < GSL / 64; ++u) wv[u] = block_load<float, 64>(gate_inp + c0 + u * 64);
#pragma unroll 1
            for (int r = 0; r < M; ++r) {
                simd<float, 64> xv[GSL / 64];
#pragma unroll
                for (int u = 0; u < GSL / 64; ++u) {
                    xv[u] = bf16r<64>(block_load<float, 64>(xa + (size_t)r * HIDDEN + c0 + u * 64));
                }
                simd<float, 64> acc = 0.0f;
#pragma unroll
                for (int u = 0; u < GSL / 64; ++u) acc += wv[u] * xv[u];
                simd<float, 2> part = 0.0f;
                part[0] = detail::sum<float, float, 64>(acc);
                slm_block_store<float, 2>((uint32_t)(lid * G1 + r) * 8u, part);
            }
        }
        barrier();
        if (lid < M) {
            float v = 0.0f;
#pragma unroll 1
            for (int k = 0; k < GI; ++k) v += slm_block_load<float, 2>((uint32_t)(k * G1 + lid) * 8u)[0];
            ssc[r0 + lid] = 1.0f / (1.0f + esimd_exp1(-v));
        }
        return;
    }
    const int nrouter = GRR * nch;
    const int q = lid / 4;                               // output-row group of the thread (KR == KS1 == 4)
    const int sl = lid % 4;                              // K slice
    if (grp < NAUX + nrouter) {
        const int gi = grp - NAUX;
        const int c = gi / GRR;
        const int g = gi - c * GRR;
        const int r0 = c * cs;
        const int M = (R - r0 < cs) ? (R - r0) : cs;
        const int row0 = g * RW_R + q * RPR;
        const int c0 = sl * SLR;
        simd<uint16_t, 64> wu[RPR][SLR / 64];
#pragma unroll
        for (int t = 0; t < RPR; ++t) {
            const uint16_t* w = router_w + (size_t)(row0 + t) * HIDDEN + c0;
#pragma unroll
            for (int u = 0; u < SLR / 64; ++u) wu[t][u] = block_load<uint16_t, 64>(w + u * 64, properties{alignment<16>});
        }
#pragma unroll 1
        for (int rl = 0; rl < M; ++rl) {
            simd<float, 64> acc[RPR];
#pragma unroll
            for (int t = 0; t < RPR; ++t) acc[t] = 0.0f;
#pragma unroll
            for (int u = 0; u < SLR / 64; ++u) {
                simd<float, 64> xv = bf16r<64>(block_load<float, 64>(x + (size_t)(r0 + rl) * HIDDEN + c0 + u * 64));
#pragma unroll
                for (int t = 0; t < RPR; ++t) {
                    simd<uint32_t, 64> wi = wu[t][u];
                    wi <<= 16;
                    simd<float, 64> wf = wi.template bit_cast_view<float>();
                    acc[t] += wf * xv;
                }
            }
            simd<float, RPR> part;
#pragma unroll
            for (int t = 0; t < RPR; ++t) part[t] = detail::sum<float, float, 64>(acc[t]);
            slm_block_store<float, RPR>((uint32_t)((lid * 8 + rl) * RPR) * 4u, part);
        }
        barrier();
        if (sl == 0) {
#pragma unroll 1
            for (int rl = 0; rl < M; ++rl) {
                simd<float, RPR> s = 0.0f;
#pragma unroll
                for (int k = 0; k < KR; ++k) s += slm_block_load<float, RPR>((uint32_t)(((lid + k) * 8 + rl) * RPR) * 4u);
                block_store<float, RPR>(logits + (size_t)(r0 + rl) * NEXP + row0, s, properties{alignment<RPR * 4>});
            }
            fence<memory_kind::global, fence_flush_op::evict, fence_scope::gpu>();
        }
        barrier();
        if (lid == 0) {
            simd<uint32_t, 1> tk = atomic_update<atomic_op::inc, uint32_t, 1>(ctr, simd<uint32_t, 1>(0), simd_mask<1>(1));
            slm_scalar_store<uint32_t>(0u, tk[0]);
        }
        barrier();
        const uint32_t tk0 = slm_scalar_load<uint32_t>(0u);
        if (tk0 % (uint32_t)nrouter == (uint32_t)(nrouter - 1)) {   // uniform in the WG: the last router WG
            fence<memory_kind::global, fence_flush_op::invalidate, fence_scope::gpu>();
            constexpr int NHT = (RC + WG_T1 - 1) / WG_T1;
#pragma unroll 1
            for (int h = 0; h < NHT; ++h) {
                const int rr = lid + h * WG_T1;
                if (rr < R) {
                    simd<int32_t, 8> si = 0;
                    const float ninf = -std::numeric_limits<float>::infinity();
                    simd<uint32_t, 256> iota;
#pragma unroll
                    for (int u = 0; u < 256; u += 16) iota.template select<16, 1>(u) = simd<uint32_t, 16>(0, 1) + (uint32_t)u;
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
            fence<memory_kind::global, fence_flush_op::evict, fence_scope::gpu>();
            barrier();
            fence<memory_kind::global, fence_flush_op::invalidate, fence_scope::gpu>();
            build_list<RC>(lid, R, idx_out, lst);
        }
        return;
    }
    {
        const int gi = grp - NAUX - nrouter;
        const int c = gi / GSS;
        const int g = gi - c * GSS;
        const int r0 = c * cs;
        const int M = (R - r0 < cs) ? (R - r0) : cs;
        const int i0 = g * RW_S + q * RPS;
        const int c0 = sl * SLS;
        simd<int8_t, 256> gq[RPS][SLS / 256], uq[RPS][SLS / 256];
        simd<float, SLS / 32> gsc[RPS], usc[RPS];
#pragma unroll
        for (int t = 0; t < RPS; ++t) {
            const int i = i0 + t;
            const int8_t* gv = (const int8_t*)sg_v + (size_t)i * HIDDEN + c0;
            const int8_t* uv = (const int8_t*)su_v + (size_t)i * HIDDEN + c0;
#pragma unroll
            for (int cc = 0; cc < SLS / 256; ++cc) {
                gq[t][cc] = block_load<int8_t, 256>(gv + cc * 256, properties{alignment<16>});
                uq[t][cc] = block_load<int8_t, 256>(uv + cc * 256, properties{alignment<16>});
            }
            gsc[t] = convert<float>(block_load<sycl::half, SLS / 32>((const sycl::half*)sg_s + (size_t)i * 64 + sl * (SLS / 32)));
            usc[t] = convert<float>(block_load<sycl::half, SLS / 32>((const sycl::half*)su_s + (size_t)i * 64 + sl * (SLS / 32)));
        }
#pragma unroll 1
        for (int rl = 0; rl < M; ++rl) {
            simd<float, 32> ga[RPS], ua[RPS];
#pragma unroll
            for (int t = 0; t < RPS; ++t) { ga[t] = 0.0f; ua[t] = 0.0f; }
#pragma unroll
            for (int cc = 0; cc < SLS / 256; ++cc) {
                simd<float, 256> xv;
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    xv.template select<64, 1>(u * 64) = bf16r<64>(block_load<float, 64>(x + (size_t)(r0 + rl) * HIDDEN + c0 + cc * 256 + u * 64));
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    simd<float, 32> xb = xv.template select<32, 1>(b * 32);
#pragma unroll
                    for (int t = 0; t < RPS; ++t) {
                        simd<float, 32> gf = simd<float, 32>(gq[t][cc].template select<32, 1>(b * 32));
                        simd<float, 32> uf = simd<float, 32>(uq[t][cc].template select<32, 1>(b * 32));
                        ga[t] += (gf * xb) * (float)gsc[t][cc * 8 + b];
                        ua[t] += (uf * xb) * (float)usc[t][cc * 8 + b];
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < RPS; ++t) {
                simd<float, 2> part;
                part[0] = detail::sum<float, float, 32>(ga[t]);
                part[1] = detail::sum<float, float, 32>(ua[t]);
                slm_block_store<float, 2>((uint32_t)(((lid * 8 + rl) * RPS) + t) * 8u, part);
            }
        }
        barrier();
        if (sl == 0) {
#pragma unroll 1
            for (int rl = 0; rl < M; ++rl) {
#pragma unroll
                for (int t = 0; t < RPS; ++t) {
                    float gs = 0.0f, us = 0.0f;
#pragma unroll
                    for (int k = 0; k < KS1; ++k) {
                        simd<float, 2> p = slm_block_load<float, 2>((uint32_t)((((lid + k) * 8 + rl) * RPS) + t) * 8u);
                        gs += p[0];
                        us += p[1];
                    }
                    sha[(size_t)(r0 + rl) * FFN + i0 + t] = (gs / (1.0f + esimd_exp1(-gs))) * us;
                }
            }
        }
    }
}

template <int RC>
void launch1g(sycl::queue& q, int R, const float* x, const uint16_t* router_w, const void* sg_s, const void* sg_v,
              const void* su_s, const void* su_v, const float* gate_inp, float* logits, float* sha, float* ssc, float* xr,
              uint32_t* ctr, int* idx_out, float* wgt_out) {
    const int nch = (R + G1 - 1) / G1;
    const int cs = (R + nch - 1) / nch;
    const size_t ng = (size_t)NAUX + (size_t)(GRR + GSS) * nch;
    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(ng * WG_T1, (size_t)WG_T1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<L1_SLM>();
            l1_body<RC>((int)it.get_group(0), (int)it.get_local_id(0), R, nch, cs, x, router_w, sg_s, sg_v, su_s, su_v,
                        gate_inp, logits, sha, ssc, ctr, idx_out, wgt_out, ctr + LIST_OFF, xr);
        });
    });
}


// ============================ launch 2 ============================
template <int N>
ESIMD_INLINE simd<float, N> magic_cvt(simd<uint32_t, N> n) {
    simd<uint32_t, N> b = n | 0x4B000000u;
    simd<float, N> f = b.template bit_cast_view<float>();
    return f - 8388608.0f;
}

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

constexpr int BPT2 = 8 / KS2;
constexpr int WG_T2 = RPW2 * KS2;
constexpr int ITEMS_PER_SLOT = FFN / RPT;               // 256
constexpr int WPP = ITEMS_PER_SLOT / RPW2;              // work-groups' worth of items per owner expert
constexpr int L2_NWG = 512;                      // persistent launch-2 grid (work-groups of WG_T2 threads), not sized by R
static_assert(8 % KS2 == 0 && FFN % RPT == 0 && ITEMS_PER_SLOT % RPW2 == 0, "bad L2 grouping");
static_assert(WG_T2 >= NG1_MAX, "launch-2 WG 0 resets ctr words 0 .. NG1_MAX - 1 (word 0 = router ticket) with one thread each");

// G covered rows applied to the once-dequantized tile of one ffn row (the rows kernel's l2_rows; partials as
// (slm_base + c) * 8 B).
template <int G, int BPT, int RC>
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
        simd<float, 2> part;
        part[0] = detail::sum<float, float, 32>(ag[g]);
        part[1] = detail::sum<float, float, 32>(au[g]);
        slm_block_store<float, 2>((uint32_t)(slm_base + cs[g]) * 8u, part);
    }
}

// Launch-2 work-group `grp` (0 .. L2_NWG, persistent): items grp, grp + L2_NWG, ... of the dense item list (U owner
// experts x WPP ffn tiles; item / WPP = list position k, no dead work-groups), ffn rows r0 .. r0 + RPT of the owner's
// expert e, act of every row c >= owner row holding e. SLM partials are double-buffered by iteration parity.
template <int RC>
ESIMD_INLINE void l2_body(int grp, int lid, int R, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc,
                          const uint8_t* gqs, const sycl::half* ud, const sycl::half* udm, const uint8_t* usc,
                          const uint8_t* uqs, const float* xr, const int* idx, float* act, uint32_t* ctr) {
    constexpr int KS = KS2;
    constexpr int BPT = BPT2;
    if (grp == 0 && lid < NG1_MAX) {
        atomic_update<atomic_op::store, uint32_t, 1>(ctr + lid, simd<uint32_t, 1>(0), simd<uint32_t, 1>(0), simd_mask<1>(1));
        if (lid == 0)
            atomic_update<atomic_op::store, uint32_t, 1>(ctr + GTK, simd<uint32_t, 1>(0), simd<uint32_t, 1>(0), simd_mask<1>(1));
    }
    const uint32_t n_items = ctr[TOTW] * (uint32_t)WPP;
    uint32_t par = 0u;
#pragma unroll 1
    for (uint32_t item = (uint32_t)grp; item < n_items; item += (uint32_t)L2_NWG, par ^= 1u) {   // uniform in the WG
    const int k = (int)(item / (uint32_t)WPP);
    const uint32_t sv = ctr[LIST_OFF + k];
    if (sv == LIST_END) break;                           // uniform in the WG (never taken: k < U)
    const int rs = (int)sv;
    const int r0 = ((int)(item - (uint32_t)k * WPP) * RPW2 + lid / KS) * RPT;
    const int sb = (int)par * (WG_T2 * RPT * RC);        // SLM partial buffer (in 8 B units)
    const int r = rs / TOPK;
    simd<int32_t, RC * TOPK> ids = -1;
#pragma unroll
    for (int q8 = 0; q8 < RC / 8; ++q8) {             // rows in chunks of 8 (one 256 B load when full)
        if (R >= q8 * 8 + 8) {
            ids.template select<64, 1>(q8 * 64) = block_load<int32_t, 64>(idx + q8 * 64);
        } else if (R > q8 * 8) {
#pragma unroll
            for (int r2 = 0; r2 < 8; ++r2)
                if (q8 * 8 + r2 < R) ids.template select<TOPK, 1>(q8 * 64 + r2 * TOPK) = block_load<int32_t, TOPK>(idx + q8 * 64 + r2 * TOPK);
        }
    }
    const int e = ids[rs];
    uint32_t cov = 0u;                                   // bit c: row c >= r holds e
#pragma unroll
    for (int c = 0; c < RC; ++c) {
        simd_mask<TOPK> eq = ids.template select<TOPK, 1>(c * TOPK) == e;
        cov |= ((c >= r && eq.any()) ? 1u : 0u) << c;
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
            const size_t blk = ((size_t)e * FFN + (size_t)(r0 + t)) * 8 + (size_t)(b0 + b);
            gq[t][b] = block_load<uint8_t, 128>(gqs + blk * 128, properties{alignment<16>});
            uq[t][b] = block_load<uint8_t, 128>(uqs + blk * 128, properties{alignment<16>});
            gw[t][b] = gather<uint32_t, 4>((const uint32_t*)(gsc + blk * 12), woff, m3);
            uw[t][b] = gather<uint32_t, 4>((const uint32_t*)(usc + blk * 12), woff, m3);
            gdf[t][b] = (float)gd[blk]; gmf[t][b] = (float)gdm[blk];
            udf[t][b] = (float)ud[blk]; umf[t][b] = (float)udm[blk];
        }
    }
    if ((cov & (cov - 1u)) == 0u) {
        // One covered row: the m = 1 per-row body (q4k_blk_acc) verbatim.
        const int c = __builtin_ctz(cov);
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
            simd<float, 2> part;
            part[0] = detail::sum<float, float, 32>(ag);
            part[1] = detail::sum<float, float, 32>(au);
            slm_block_store<float, 2>((uint32_t)(sb + (lid * RPT + t) * RC + c) * 8u, part);
        }
    } else {
#pragma unroll
        for (int t = 0; t < RPT; ++t) {
            simd<float, 256> gdq[BPT], udq[BPT];
#pragma unroll
            for (int b = 0; b < BPT; ++b) {
                simd<float, 8> gds, gdm2, uds, udm2;
                q4k_dsc(gw[t][b], gdf[t][b], gmf[t][b], gds, gdm2);
                q4k_dsc(uw[t][b], udf[t][b], umf[t][b], uds, udm2);
#pragma unroll
                for (int ch = 0; ch < 4; ++ch) {
                    simd<float, 32> lo, hi;
                    q4k_chunk(gq[t][b], ch, gds, gdm2, lo, hi);
                    gdq[b].template select<32, 1>(ch * 64) = lo;
                    gdq[b].template select<32, 1>(ch * 64 + 32) = hi;
                    q4k_chunk(uq[t][b], ch, uds, udm2, lo, hi);
                    udq[b].template select<32, 1>(ch * 64) = lo;
                    udq[b].template select<32, 1>(ch * 64 + 32) = hi;
                }
            }
            uint32_t cv = cov;
#pragma unroll 1
            while (cv != 0u) {
                if (__builtin_popcount(cv) >= 2) {
                    int cs[2];
#pragma unroll
                    for (int g = 0; g < 2; ++g) { cs[g] = __builtin_ctz(cv); cv &= cv - 1u; }
                    l2_rows<2, BPT, RC>(gdq, udq, xr, b0, cs, sb + ((lid * RPT + t) * RC));
                    continue;
                }
                int cs[1];
                cs[0] = __builtin_ctz(cv); cv &= cv - 1u;
                l2_rows<1, BPT, RC>(gdq, udq, xr, b0, cs, sb + ((lid * RPT + t) * RC));
            }
        }
    }
    barrier();
    if (s == 0) {
        uint32_t cv = cov;
#pragma unroll 1
        while (cv != 0u) {
            const int c = __builtin_ctz(cv);
            cv &= cv - 1u;
            simd<int32_t, TOPK> rowc = block_load<int32_t, TOPK>(idx + c * TOPK);
            simd_mask<TOPK> eq = rowc == e;
            const uint32_t cslot = pack_mask(eq);
            const int cfirst = __builtin_ctz(cslot);
            float* actc = act + (size_t)c * TOPK * FFN;
#pragma unroll
            for (int t = 0; t < RPT; ++t) {
                float g = 0.0f, u = 0.0f;
#pragma unroll
                for (int kk = 0; kk < KS; ++kk) {
                    simd<float, 2> p = slm_block_load<float, 2>((uint32_t)(sb + ((lid + kk) * RPT + t) * RC + c) * 8u);
                    g += p[0];
                    u += p[1];
                }
                const float v = (g / (1.0f + esimd_exp1(-g))) * u;
                actc[(size_t)cfirst * FFN + r0 + t] = v;
                if (cslot & (cslot - 1u)) {                // expert repeated in this row (top-8 fallback)
#pragma unroll 1
                    for (int j2 = cfirst + 1; j2 < TOPK; ++j2)
                        if ((cslot >> j2) & 1u) actc[(size_t)j2 * FFN + r0 + t] = v;
                }
            }
        }
    }
    }
}
void launch2(sycl::queue& q, int R, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc, const uint8_t* gqs,
             const sycl::half* ud, const sycl::half* udm, const uint8_t* usc, const uint8_t* uqs,
             const float* xr, const int* idx, float* act, uint32_t* ctr) {
    const size_t n_wg = (size_t)L2_NWG;
    LAIATH_COUNT_SUBMIT();
    auto go = [&](auto rc) {
      constexpr int RC = decltype(rc)::value;
      q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(n_wg * WG_T2, (size_t)WG_T2), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<2 * WG_T2 * RPT * RC * 8>();
            l2_body<RC>((int)it.get_group(0), (int)it.get_local_id(0), R, gd, gdm, gsc, gqs, ud, udm, usc, uqs, xr, idx,
                    act, ctr);
        });
      });
    };
    if (R <= 8) go(std::integral_constant<int, 8>{});
    else if (R <= 16) go(std::integral_constant<int, 16>{});
    else go(std::integral_constant<int, 32>{});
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

template <int C>
ESIMD_INLINE simd<uint16_t, 32> q5_bit(simd<uint16_t, 32> qhb) {
    if constexpr (C >= 4) return (qhb >> (uint16_t)(C - 4)) & (uint16_t)0x10;
    else return (qhb << (uint16_t)(4 - C)) & (uint16_t)0x10;
}
template <int C>
ESIMD_INLINE void q5_dq_c(simd<uint8_t, 32> qs32, simd<uint16_t, 32> qhb, simd<float, 8> dsc, simd<float, 8> dsc16, simd<float, 8> dmn,
                          simd<float, 32>& lo, simd<float, 32>& hi) {
    simd<uint16_t, 32> packed = qs32;
    simd<uint16_t, 32> lo_q = (packed & (uint16_t)0x0F) | q5_bit<2 * C>(qhb);
    simd<uint16_t, 32> hi_q16 = (packed & (uint16_t)0xF0) | ((qhb << (uint16_t)(8 - (2 * C + 1))) & (uint16_t)0x100);
    simd<float, 32> lof = lo_q;
    simd<float, 32> hif = hi_q16;
    lo = lof * (float)dsc[2 * C] - (float)dmn[2 * C];
    hi = hif * (float)dsc16[2 * C + 1] - (float)dmn[2 * C + 1];
}
ESIMD_INLINE void q5_dq(simd<uint8_t, 32> qs32, simd<uint16_t, 32> qhb, int c, simd<float, 8> dsc, simd<float, 8> dsc16, simd<float, 8> dmn,
                        simd<float, 32>& lo, simd<float, 32>& hi) {
    if (c == 0) q5_dq_c<0>(qs32, qhb, dsc, dsc16, dmn, lo, hi);
    else if (c == 1) q5_dq_c<1>(qs32, qhb, dsc, dsc16, dmn, lo, hi);
    else if (c == 2) q5_dq_c<2>(qs32, qhb, dsc, dsc16, dmn, lo, hi);
    else q5_dq_c<3>(qs32, qhb, dsc, dsc16, dmn, lo, hi);
}

constexpr int BLK_PER_ROW_Q5 = FFN / 256;  // 2

// Thread (row rr, outputs i0 .. i0 + T3): the rows kernel's l3_row_m1 per output, with slot j's act loaded once for
// the T3 outputs (loads only; every float expression and its order per output is l3_row_m1's).
template <int T3>
ESIMD_INLINE void l3_tile(int i0, int rr, const sycl::half* d_g, const sycl::half* dmin_g, const uint8_t* scales_g,
                          const uint8_t* qh_g, const uint8_t* qs_g, const void* shd_s, const void* shd_v,
                          const int* idx_b, const float* wgt_b, const float* act_b, const float* sha_b,
                          const float* ssc_b, float* out_b) {
    const int* idx = idx_b + rr * TOPK;
    const float* wgt = wgt_b + rr * TOPK;
    const float* act = act_b + (size_t)rr * TOPK * FFN;
    const float* sha = sha_b + (size_t)rr * FFN;
    const float* ssc = ssc_b + rr;
    float* out = out_b + (size_t)rr * HIDDEN;
    simd<int32_t, 8> eidx = block_load<int32_t, 8>(idx);
    simd<float, 8> wj = block_load<float, 8>(wgt);
    float comb[T3];
#pragma unroll
    for (int t = 0; t < T3; ++t) comb[t] = 0.0f;
#pragma unroll 1
    for (int j = 0; j < TOPK; ++j) {
        const int e = eidx[j];
        const float w = wj[j];
        const float* actj = act + j * FFN;
        simd<float, 256> inb[2];
#pragma unroll
        for (int b = 0; b < 2; ++b)
#pragma unroll
            for (int u = 0; u < 4; ++u)
                inb[b].template select<64, 1>(u * 64) = block_load<float, 64>(actj + b * 256 + u * 64);
        simd<float, 8> dscA[T3][2], dsc16A[T3][2], dmnA[T3][2];
        const size_t blk00 = ((size_t)e * HIDDEN + (size_t)i0) * BLK_PER_ROW_Q5;
        const uint8_t* qhp = qh_g + blk00 * 32;
        const uint8_t* qsp = qs_g + blk00 * 128;
        {
        constexpr int NBK = T3 * BLK_PER_ROW_Q5;
        constexpr int NS = NBK * 4;
        const uint8_t* sp = scales_g + blk00 * 12;
        simd<float, NBK> dd = convert<float>(block_load<sycl::half, NBK>(d_g + blk00, properties{alignment<4>}));
        simd<float, NBK> dm = convert<float>(block_load<sycl::half, NBK>(dmin_g + blk00, properties{alignment<4>}));
        simd<uint8_t, NBK * 12> s;
        // NBK * 12 scale bytes: 128-byte chunks, then one 64 / 32 / 16-byte tail (NBK = 4 / 8 / 16 / 2 blocks)
        constexpr int SB = NBK * 12;
        constexpr int C0 = SB >= 128 ? 128 : 0;
        if constexpr (C0 > 0) s.template select<C0, 1>(0) = block_load<uint8_t, C0>(sp, properties{alignment<8>});
        constexpr int REM = SB - C0;
        static_assert(REM == 0 || REM == 16 || REM == 32 || REM == 48 || REM == 64 || REM == 96, "scale bytes");
        if constexpr (REM == 96) {
            s.template select<64, 1>(C0) = block_load<uint8_t, 64>(sp + C0, properties{alignment<8>});
            s.template select<32, 1>(C0 + 64) = block_load<uint8_t, 32>(sp + C0 + 64, properties{alignment<8>});
        } else if constexpr (REM == 48) {
            s.template select<32, 1>(C0) = block_load<uint8_t, 32>(sp + C0, properties{alignment<8>});
            s.template select<16, 1>(C0 + 32) = block_load<uint8_t, 16>(sp + C0 + 32, properties{alignment<8>});
        } else if constexpr (REM > 0) {
            s.template select<REM, 1>(C0) = block_load<uint8_t, REM>(sp + C0, properties{alignment<8>});
        }
        auto s2 = s.template bit_cast_view<uint8_t, NBK, 12>();
        simd<int32_t, NS> a = simd<uint8_t, NS>(s2.template select<NBK, 1, 4, 1>(0, 0));
        simd<int32_t, NS> c = simd<uint8_t, NS>(s2.template select<NBK, 1, 4, 1>(0, 4));
        simd<int32_t, NS> d = simd<uint8_t, NS>(s2.template select<NBK, 1, 4, 1>(0, 8));
        simd<float, NS> sc_lo = a & 63;
        simd<float, NS> mn_lo = c & 63;
        simd<float, NS> sc_hi = (d & 0x0F) | ((a >> 6) << 4);
        simd<float, NS> mn_hi = (d >> 4) | ((c >> 6) << 4);
        simd<float, NS> ddr = dd.template replicate_vs_w_hs<NBK, 1, 4, 0>(0);
        simd<float, NS> dmr = dm.template replicate_vs_w_hs<NBK, 1, 4, 0>(0);
        simd<float, NS> dsc_lo = sc_lo * ddr;
        simd<float, NS> dsc_hi = sc_hi * ddr;
        simd<float, NS> dmn_lo = mn_lo * dmr;
        simd<float, NS> dmn_hi = mn_hi * dmr;
#pragma unroll
        for (int t = 0; t < T3; ++t)
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int o = (t * 2 + b) * 4;
                dscA[t][b].template select<4, 1>(0) = dsc_lo.template select<4, 1>(o);
                dscA[t][b].template select<4, 1>(4) = dsc_hi.template select<4, 1>(o);
                dmnA[t][b].template select<4, 1>(0) = dmn_lo.template select<4, 1>(o);
                dmnA[t][b].template select<4, 1>(4) = dmn_hi.template select<4, 1>(o);
                dsc16A[t][b] = dscA[t][b] * 0.0625f;
            }
        }
#pragma unroll
        for (int t = 0; t < T3; ++t) {
            simd<float, 32> acc = 0.0f;
            simd<uint8_t, 64> qh = block_load<uint8_t, 64>(qhp + t * 64, properties{alignment<16>});
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                simd<uint8_t, 128> qs = block_load<uint8_t, 128>(qsp + (t * 2 + b) * 128, properties{alignment<16>});
                simd<uint16_t, 32> qhb = qh.template select<32, 1>(b * 32);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    simd<float, 32> lo, hi;
                    q5_dq(qs.template select<32, 1>(c * 32), qhb, c, dscA[t][b], dsc16A[t][b], dmnA[t][b], lo, hi);
                    acc += lo * inb[b].template select<32, 1>(c * 64);
                    acc += hi * inb[b].template select<32, 1>(c * 64 + 32);
                }
            }
            comb[t] += w * detail::sum<float, float, 32>(acc);
        }
    }
    simd<float, 512> sx;
#pragma unroll
    for (int u = 0; u < 8; ++u) sx.template select<64, 1>(u * 64) = block_load<float, 64>(sha + u * 64);
    const float s = ssc[0];
#pragma unroll
    for (int t = 0; t < T3; ++t) {
        const int io = i0 + t;
        simd<float, 32> sacc = 0.0f;
        simd<float, 16> dsc = convert<float>(block_load<sycl::half, 16>((const sycl::half*)shd_s + (size_t)io * 16, properties{alignment<32>}));
        const int8_t* vp = (const int8_t*)shd_v + (size_t)io * FFN;
        simd<int8_t, 256> q0 = block_load<int8_t, 256>(vp, properties{alignment<16>});
        simd<int8_t, 256> q1 = block_load<int8_t, 256>(vp + 256, properties{alignment<16>});
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            sacc += (simd<float, 32>(q0.template select<32, 1>(b * 32)) * sx.template select<32, 1>(b * 32)) * (float)dsc[b];
            sacc += (simd<float, 32>(q1.template select<32, 1>(b * 32)) * sx.template select<32, 1>(256 + b * 32)) * (float)dsc[8 + b];
        }
        out[io] = comb[t] + s * detail::sum<float, float, 32>(sacc);
    }
}

void launch3(sycl::queue& q, int R, const sycl::half* d_g, const sycl::half* dmin_g, const uint8_t* scales_g,
             const uint8_t* qh_g, const uint8_t* qs_g, const void* shd_s, const void* shd_v,
             const int* idx_b, const float* wgt_b, const float* act_b, const float* sha_b, const float* ssc_b,
             float* out_b) {
    LAIATH_COUNT_SUBMIT();
    auto go = [&](auto tw) {
        constexpr int T3 = decltype(tw)::value;
        static_assert(HIDDEN % T3 == 0 && (HIDDEN / T3) % L3_LWS == 0, "launch-3 tiling");
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>((size_t)(HIDDEN / T3) * R, (size_t)L3_LWS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int g = (int)it.get_global_id(0);
                const int tile = g / R;
                const int rr = g - tile * R;
                l3_tile<T3>(tile * T3, rr, d_g, dmin_g, scales_g, qh_g, qs_g, shd_s, shd_v, idx_b, wgt_b, act_b, sha_b,
                            ssc_b, out_b);
            });
        });
    };
    if (R <= 8) go(std::integral_constant<int, L3_TS>{});   // R >= R_SOLO + 1 = 6 here
    else go(std::integral_constant<int, L3_T>{});
}

// This file's ticket words + owner list, one zeroed device allocation per (context, device); L2 resets the tickets.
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
        uint32_t* c = sycl::malloc_device<uint32_t>(CTR_WORDS, q);
        if (!c) return nullptr;
        q.memset(c, 0, CTR_WORDS * sizeof(uint32_t)).wait();
        g_ctr = c;
        g_ctx = new sycl::context(q.get_context());
        g_dev = new sycl::device(q.get_device());
    }
    return g_ctr;
}

} // namespace q4m_moe_kq_rrow_dgpu

#define Q4M_KQ_RR_ARGS const float*, const uint16_t*, const uint16_t*, const uint16_t*, const uint8_t*, \
    const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, \
    const uint8_t*, const uint8_t*, const uint8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, \
    const uint16_t*, const int8_t*, const float*, float*, float*, int32_t*, float*, float*, float*, float*, float*, \
    int, int, int, int
extern "C" int laiath_qwen4moe_moe_q4k_decode(Q4M_KQ_RR_ARGS);
extern "C" int laiath_qwen4moe_moe_q4k_decode_rows_dgpu(Q4M_KQ_RR_ARGS, int);
#undef Q4M_KQ_RR_ARGS

// R-row form of laiath_qwen4moe_moe_q4k_decode for the ragged DFlash2 verify on B70 (1 <= m <= 32; routed by m, see
// the file comment); same argument list as laiath_qwen4moe_moe_q4k_decode_rows_dgpu.
extern "C" LAIATH_API
int laiath_qwen4moe_moe_q4k_rrow_dgpu(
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
    using namespace q4m_moe_kq_rrow_dgpu;
    if (m < 1 || m > R_MAX) return -4;
    if (!x || !router_w_bf16 || !gate_d || !gate_dmin || !gate_scales || !gate_qs || !up_d || !up_dmin
        || !up_scales || !up_qs || !down_d || !down_dmin || !down_scales || !down_qh || !down_qs
        || !sh_gate_sc || !sh_gate_va || !sh_up_sc || !sh_up_va || !sh_down_sc || !sh_down_va
        || !shexp_gate_inp || !out || !logits || !idx || !wgt || !act || !sha || !ssc || !xr) return -4;
    if (hidden != HIDDEN || ffn != FFN || n_experts != NEXP || k != TOPK) return -4;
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
    if (m <= R_SOLO)
        return m == 1
            ? laiath_qwen4moe_moe_q4k_decode(x, router_w_bf16, gate_d, gate_dmin, gate_scales, gate_qs, up_d, up_dmin,
                  up_scales, up_qs, down_d, down_dmin, down_scales, down_qh, down_qs, sh_gate_sc, sh_gate_va, sh_up_sc,
                  sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp, out, logits, idx, wgt, act, sha, ssc, xr, hidden,
                  ffn, n_experts, k)
            : laiath_qwen4moe_moe_q4k_decode_rows_dgpu(x, router_w_bf16, gate_d, gate_dmin, gate_scales, gate_qs, up_d,
                  up_dmin, up_scales, up_qs, down_d, down_dmin, down_scales, down_qh, down_qs, sh_gate_sc, sh_gate_va,
                  sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp, out, logits, idx, wgt, act, sha, ssc, xr,
                  hidden, ffn, n_experts, k, m);
    try {
        sycl::queue& q = get_queue();
        auto H = [](const uint16_t* p) { return reinterpret_cast<const sycl::half*>(p); };
        uint32_t* ctr = file_ctr(q);
        if (!ctr) return -1;
        if (m <= 8) launch1g<8>(q, m, x, router_w_bf16, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, shexp_gate_inp, logits, sha, ssc, xr, ctr, idx, wgt);
        else if (m <= 16) launch1g<16>(q, m, x, router_w_bf16, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, shexp_gate_inp, logits, sha, ssc, xr, ctr, idx, wgt);
        else launch1g<32>(q, m, x, router_w_bf16, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, shexp_gate_inp, logits, sha, ssc, xr, ctr, idx, wgt);
        launch2(q, m, H(gate_d), H(gate_dmin), gate_scales, gate_qs, H(up_d), H(up_dmin), up_scales, up_qs, xr, idx,
                act, ctr);
        launch3(q, m, H(down_d), H(down_dmin), down_scales, down_qh, down_qs, sh_down_sc, sh_down_va, idx, wgt,
                            act, sha, ssc, out);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q4k rrow error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q4k rrow error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q4k rrow unknown foreign exception\n"); return -3;
    }
}
