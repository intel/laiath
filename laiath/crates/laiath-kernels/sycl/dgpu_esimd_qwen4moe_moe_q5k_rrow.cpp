// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// 12-11 S2 KR-K1a: B70 (dGPU) R-row MoE block of a Q5_K gate/up, Q6_K down, Q8_0 shared-expert layer (qwen4moe layers
// 32-39) for the ragged DFlash2 verify: R = 1..32 token rows of up to 4 sessions in ONE entry call (no host loop over
// rows, sessions or row groups). Route by R (KR-K1a sweep, card 1, single session, warm b2b; this file's kernels vs
// the existing entry at the same R: R 2..5 ratio 1.06-1.10, R 6..10 0.96-1.03 (the solo m 6..10 path is the same
// one-union launch 2), R 11..20 0.79-0.88):
//   R = 1       -> laiath_qwen4moe_moe_q5k_decode (the AR m = 1 kernel);
//   R = 2..10   -> laiath_qwen4moe_moe_q5k_decode_rows_dgpu (the solo verify entry);
//   R = 11..32  -> the three submissions of this file (L1, L2, L3), the same three at every R.
// New symbol only: laiath_qwen4moe_moe_q5k_rrow_dgpu.
//
// Existing entry considered: laiath_qwen4moe_moe_q5k_decode_rows_dgpu (dgpu_esimd_qwen4moe_moe_q5k_rows.cpp, m 2..20).
// It was not extended because its m > 10 path is the KD-MOE row-group form (launch 2 shares an expert only inside a
// group of 5 rows, so an expert two groups select is decoded and read once per group) and its cap is 20; changing
// that path changes the solo verify kernel S1 ships, so a new symbol keeps it byte-identical. KR-K1a probe, card 1,
// real layer 35 weights: one call over 5x4 rows 605 us vs the 4 solo calls 531 us.
//
// Row contract: row r of this call equals laiath_qwen4moe_moe_q5k_decode (the AR m = 1 kernel) on row r BIT FOR BIT.
// Every per-row value is computed by the m = 1 per-row expressions in the m = 1 order; only the assignment of work to
// threads differs (S2/perf round 5, KO run q4m_s2p_r5_moe_q5k_rrow_r20, node 7):
//   L1: ONE pass over the router / shared gate-up / gate_inp weights for all R rows: rows in chunks of G1 = 4; a router /
//       shared thread owns RPR = RPS = 2 output rows for the full K, loads each 256-wide K step of them once and applies
//       it to every row of the chunk with its own accumulator per (row, output), the m = 1 chain verbatim (no K split, so
//       no partial sums); one aux thread per row runs the m = 1 gate_inp branch (xr, xs, ssc). ONE integer ticket (ctr
//       word 0) over all router work-groups: the last one resets the word (ctr is zero on exit; words 1.. unused here),
//       runs the exact m = 1 top-8 + softmax of row lid on thread lid (R_MAX == 32 threads) and builds the owner list:
//       the distinct experts in ascending id, each with the ascending list of distinct rows holding it, in a 4 KB device
//       buffer the file owns (one per (context, device), allocated on the first R >= 11 call, fully rewritten every call).
//   L2: a persistent grid of NWG2 = 256 work-groups of LS2 = 32 threads loops over the dense items (owner u, tile of 32
//       ffn rows); U is read from the owner list on the device (no host sync, no idx scan). A thread owns ffn row i of
//       one owner expert e: it decodes e's gate/up row i once and accumulates every covered row. One covered row: the
//       m = 1 per-row body (q5chain, the compiled m = 1 rounding form); two or more: block s decoded once and q5chain
//       per row, the covered rows in chunks of CH (each chunk re-loads block s and re-decodes it: exact integer work).
//       Each row's operation order (s, c4, w) is the m = 1 order, so neither the work distribution nor the chunking
//       changes a value. Block s + 1 (qs, qh) is requested before block s's chains run; the Q5_K qs / qh unpack runs in
//       uint32 lanes (q5_unpack) and the 12-byte K-scale arrays are decoded as dwords (decode_scales): exact integer
//       work, then one u8 -> f32 convert. act[c][j] is written for every slot j of a covered row c holding e.
//   L3 (unchanged): thread (row r, tile of T3 = 4 outputs): per slot j the row's act[j] is loaded once and l3_body's
//       per-output expressions run for the 4 outputs in the m = 1 order (slot j = 0..7, tot += acc * w per output).
// Launch 1 -> 2 -> 3 order (idx, wgt, act, xr, xs, owner list) relies on get_queue() being in-order, as before.
// Layouts and scratch: the rows kernel's (x f32 [R][2048], out f32 [R][2048]; per row r: logits r*256, idx / wgt r*8,
// act r*4096, sha r*512, ssc r, xr r*2048, xs r*64, ctr (u32 words, zero at allocation, left zero by every call; at
// least R words for the delegated R <= 10 path, the host allocates Q4M_MOE_CTR_WORDS = 80)). Rows >= R are never read
// or written. Only hidden 2048, ffn 512, n_experts 256, k 8, 1 <= m <= 32; any other shape, a null or misaligned
// pointer returns -4 without launching. -1 SYCL exception or owner-list allocation failure, -2/-3 std / foreign
// exception. Fixed-order reductions; the only atomic is the integer ticket.
#pragma clang fp contract(off) reassociate(off)
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <vector>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>
#include "ffi.h"

extern sycl::queue& get_queue();

namespace q4m_moe_q5k_rrow_dgpu {

using namespace sycl::ext::intel::esimd;

constexpr int HIDDEN = 2048, FFN = 512, NEXP = 256, TOPK = 8;
constexpr int R_MAX = 32;    // row cap of one call (R_SERVE_MAX)
constexpr int R_SOLO = 10;    // m <= R_SOLO routes to the existing m = 1 / solo rows entries (file comment)
constexpr int CH = 5;        // covered rows per L2 chunk (the rows kernel's M <= 5 register footprint)
constexpr int XS = HIDDEN / 32;  // 64 sub-block sums per row

// m = 1 kernel configuration (L1_W_HINT 2 / L2_W_HINT 2 / L3_W_HINT 0, RPT 1, BPR 1, WG 32, R3 1, WG3 16, EB 1).
constexpr int L1H = 2, L2H = 2, L3H = 0;
constexpr int WG3 = 16;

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
// One pass over the router / shared gate-up / gate_inp weights for ALL R rows (KO S2/perf round 5 node 1). The rows are
// cut into nch = ceil(R / G1) chunks of <= G1 rows. A router thread owns RPR router output rows, a shared thread owns
// RPS shared gate/up output rows, both for the FULL K: each 256-wide K step of its weight rows is loaded ONCE and
// applied to every row of the chunk, with a separate accumulator per (row, output) whose chain is the m = 1 chain
// verbatim (router: acc[64] += w * bf16(x) over the 32 steps of 64 in order, then sum<64>; shared: the Q8_0 per-block
// chain into ga / ua [32], then sum<32>). Because no K split exists, there are no partial sums to merge. Aux threads
// (one per row) run the m = 1 gate_inp branch (xr = bf16(x), xs sub-block sums, ssc). ONE integer ticket (ctr word 0)
// over all router work-groups: the last one runs the exact top-8 + softmax of every row (rows lid, lid + WG1) and
// resets the ticket word to zero, so ctr is zero on exit (words 1 .. R - 1 are no longer used).
constexpr int G1 = 4;                    // rows per launch-1 chunk (accumulators per thread: G1 x RPR / RPS pairs)
constexpr int RPR = 2, RPS = 2;          // output rows per router / shared thread
constexpr int WG1 = 32;                  // threads per launch-1 work-group
constexpr int RW_R = WG1 * RPR, GRR = NEXP / RW_R;    // router outputs per WG, router WGs per chunk
constexpr int RW_S = WG1 * RPS, GSS = FFN / RW_S;     // shared outputs per WG, shared WGs per chunk
constexpr int NAUX = R_MAX / WG1;        // aux work-groups (row = a * WG1 + lid)
constexpr int L1_SLM = 2048;
// Owner list (node 2): file-owned device buffer, fully rewritten every call by the last router WG of launch 1.
//   OW_U: number of distinct experts U; OW_E[u]: expert id of owner u (ascending); OW_CNT[u]: number of distinct rows holding it;
//   OW_OFF[u]: start of its covered rows in OW_ROW (ascending row order). At most R * 8 <= 256 (row, expert) pairs.
constexpr int OW_U = 0, OW_E = 16, OW_CNT = OW_E + 256, OW_OFF = OW_CNT + 256, OW_ROW = OW_OFF + 256, OW_WORDS = OW_ROW + 256;
// launch-1 SLM bytes: [0] ticket result, [IDS_B ..) 256 ints (row-major, first occurrence of an expert in a row else -1),
// [PRE_B ..) 32 per-thread owner counts, [TOT_B ..) 32 per-thread covered-row counts.
constexpr int IDS_B = 256, PRE_B = IDS_B + 1024, TOT_B = PRE_B + 128;
static_assert(NEXP % RW_R == 0 && FFN % RW_S == 0 && R_MAX % WG1 == 0, "launch-1 thread map");
static_assert(R_MAX == WG1, "owner-list builder: thread lid runs the top-8 of row lid (every row in one work-group)");
static_assert(IDS_B >= 4 && TOT_B + 128 <= L1_SLM && R_MAX * TOPK <= 256, "owner-list SLM / capacity");

// m = 1 top-8 + softmax of one row's 256 logits (the base code verbatim).
ESIMD_INLINE simd<int32_t, 8> top8_row(const float* logits, int* idx_out, float* wgt_out) {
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
    return si;
}

// Router output rows row0 .. row0 + RPR - 1 of the chunk rows r0 .. r0 + M - 1.
ESIMD_INLINE void l1_router(int row0, int r0, int M, const float* x, const uint16_t* router_w, float* logits) {
    simd<float, 64> acc[G1][RPR];
#pragma unroll
    for (int rl = 0; rl < G1; ++rl)
#pragma unroll
        for (int t = 0; t < RPR; ++t) acc[rl][t] = 0.0f;
#pragma unroll 1
    for (int o = 0; o < HIDDEN; o += 256) {
        simd<uint16_t, 64> wu[RPR][4];
#pragma unroll
        for (int t = 0; t < RPR; ++t)
#pragma unroll
            for (int u = 0; u < 4; ++u) wu[t][u] = ldw<L1H, uint16_t, 128>(router_w + (size_t)(row0 + t) * HIDDEN + o + u * 64);
#pragma unroll
        for (int rl = 0; rl < G1; ++rl) {
            if (rl < M) {
                simd<float, 64> xv[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) xv[u] = bf16r<64>(block_load<float, 64>(x + (size_t)(r0 + rl) * HIDDEN + o + u * 64));
#pragma unroll
                for (int u = 0; u < 4; ++u) {
#pragma unroll
                    for (int t = 0; t < RPR; ++t) {
                        simd<uint32_t, 64> wi = wu[t][u];
                        wi <<= 16;
                        simd<float, 64> wf = wi.template bit_cast_view<float>();
                        acc[rl][t] += wf * xv[u];
                    }
                }
            }
        }
    }
#pragma unroll
    for (int rl = 0; rl < G1; ++rl) {
        if (rl < M) {
            simd<float, RPR> part;
#pragma unroll
            for (int t = 0; t < RPR; ++t) part[t] = detail::sum<float, float, 64>(acc[rl][t]);
            block_store<float, RPR>(logits + (size_t)(r0 + rl) * NEXP + row0, part, properties{alignment<RPR * 4>});
        }
    }
}

// Shared gate/up output rows i0 .. i0 + RPS - 1 of the chunk rows r0 .. r0 + M - 1.
ESIMD_INLINE void l1_shared(int i0, int r0, int M, bool pf, const float* x, const void* sg_s, const void* sg_v,
                            const void* su_s, const void* su_v, const void* shd_s, const void* shd_v, float* sha) {
    simd<float, 32> ga[G1][RPS], ua[G1][RPS];
#pragma unroll
    for (int rl = 0; rl < G1; ++rl)
#pragma unroll
        for (int t = 0; t < RPS; ++t) { ga[rl][t] = 0.0f; ua[rl][t] = 0.0f; }
#pragma unroll 1
    for (int o = 0; o < HIDDEN; o += 256) {
        simd<int8_t, 256> gq[RPS], uq[RPS];
        simd<float, 8> gsc[RPS], usc[RPS];
#pragma unroll
        for (int t = 0; t < RPS; ++t) {
            gq[t] = ldw<L1H, int8_t, 256>((const int8_t*)sg_v + (size_t)(i0 + t) * HIDDEN + o);
            uq[t] = ldw<L1H, int8_t, 256>((const int8_t*)su_v + (size_t)(i0 + t) * HIDDEN + o);
            gsc[t] = convert<float>(ldw<L1H, sycl::half, 16>((const sycl::half*)sg_s + (size_t)(i0 + t) * 64 + o / 32));
            usc[t] = convert<float>(ldw<L1H, sycl::half, 16>((const sycl::half*)su_s + (size_t)(i0 + t) * 64 + o / 32));
        }
#pragma unroll
        for (int rl = 0; rl < G1; ++rl) {
            if (rl < M) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    simd<float, 64> xu = bf16r<64>(block_load<float, 64>(x + (size_t)(r0 + rl) * HIDDEN + o + u * 64));
#pragma unroll
                    for (int bb = 0; bb < 2; ++bb) {
                        const int b = u * 2 + bb;
                        simd<float, 32> xb = xu.template select<32, 1>(bb * 32);
#pragma unroll
                        for (int t = 0; t < RPS; ++t) {
                            simd<float, 32> gf = simd<float, 32>(gq[t].template select<32, 1>(b * 32));
                            simd<float, 32> uf = simd<float, 32>(uq[t].template select<32, 1>(b * 32));
                            ga[rl][t] += (gf * xb) * (float)gsc[t][b];
                            ua[rl][t] += (uf * xb) * (float)usc[t][b];
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int rl = 0; rl < G1; ++rl) {
        if (rl < M) {
#pragma unroll
            for (int t = 0; t < RPS; ++t) {
                const float g = detail::sum<float, float, 32>(ga[rl][t]);
                const float u = detail::sum<float, float, 32>(ua[rl][t]);
                sha[(size_t)(r0 + rl) * FFN + i0 + t] = (g / (1.0f + esimd_exp1(-g))) * u;
            }
        }
    }
    if (pf) {        // warm the shared down rows for launch 3 (once per call: the first chunk's threads)
#pragma unroll
        for (int t = 0; t < RPS; ++t) {
            const uint32_t* pv = (const uint32_t*)((const int8_t*)shd_v + (size_t)(i0 + t) * 4 * FFN);
#pragma unroll
            for (int u2 = 0; u2 < 8; ++u2)
                prefetch<uint32_t, 64>(pv + u2 * 64, properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
            const uint32_t* ps = (const uint32_t*)((const sycl::half*)shd_s + (size_t)(i0 + t) * 4 * 16);
            prefetch<uint32_t, 32>(ps, properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
        }
    }
}

// The m = 1 gate_inp branch of row r: xr = bf16(x), xs sub-block sums, ssc.
ESIMD_INLINE void l1_aux(int r, const float* x, const float* gate_inp, float* xr, float* xs, float* ssc) {
    x += (size_t)r * HIDDEN; xr += (size_t)r * HIDDEN; xs += (size_t)r * XS;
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
    ssc[r] = 1.0f / (1.0f + esimd_exp1(-v));
}

ESIMD_INLINE void l1_body(int grp, int lid, int R, int nch, const float* x, const uint16_t* router_w,
                          const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                          const float* gate_inp, const void* shd_s, const void* shd_v, float* logits, float* sha,
                          float* ssc, float* xr, uint32_t* ctr, int* idx_out, float* wgt_out, float* xs, int32_t* owner_out) {
    const int nrouter = GRR * nch;
    if (grp < nrouter) {
        const int c = grp / GRR;
        const int g = grp - c * GRR;
        const int r0 = c * G1;
        const int M = (R - r0 < G1) ? (R - r0) : G1;
        l1_router(g * RW_R + lid * RPR, r0, M, x, router_w, logits);
        fence<memory_kind::global, fence_flush_op::evict, fence_scope::gpu>();
        barrier();
        if (lid == 0) {
            simd<uint32_t, 1> tk = atomic_update<atomic_op::inc, uint32_t, 1>(ctr, simd<uint32_t, 1>(0), simd_mask<1>(1));
            slm_scalar_store<uint32_t>(0u, tk[0]);
        }
        barrier();
        if (slm_scalar_load<uint32_t>(0u) == (uint32_t)(nrouter - 1)) {   // uniform in the WG: the last router WG
            if (lid == 0)
                atomic_update<atomic_op::store, uint32_t, 1>(ctr, simd<uint32_t, 1>(0), simd<uint32_t, 1>(0), simd_mask<1>(1));
            fence<memory_kind::global, fence_flush_op::invalidate, fence_scope::gpu>();
            simd<int32_t, 8> si = -1;                  // row lid (R_MAX == WG1): exact top-8 + softmax, idx / wgt written as before
            if (lid < R) si = top8_row(logits + (size_t)lid * NEXP, idx_out + lid * TOPK, wgt_out + lid * TOPK);
#pragma unroll
            for (int j = 1; j < TOPK; ++j)                // keep the first occurrence of an expert inside the row
#pragma unroll
                for (int k = 0; k < j; ++k)
                    if (si[k] == si[j]) si[j] = -1;
            slm_block_store<int32_t, 8>(IDS_B + lid * 32, si);
            barrier();
            simd<int32_t, 256> ids;
#pragma unroll
            for (int u4 = 0; u4 < 4; ++u4) ids.template select<64, 1>(u4 * 64) = slm_block_load<int32_t, 64>(IDS_B + u4 * 256);
            int cnt[8];
            int npres = 0, ncov = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {                  // thread lid owns experts lid * 8 .. lid * 8 + 7
                const int e = lid * 8 + t;
                int c = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    c += __builtin_popcount(pack_mask(ids.template select<32, 1>(k * 32) == e));
                cnt[t] = c;
                npres += (c > 0) ? 1 : 0;
                ncov += c;
            }
            slm_scalar_store<uint32_t>(PRE_B + lid * 4, (uint32_t)npres);
            slm_scalar_store<uint32_t>(TOT_B + lid * 4, (uint32_t)ncov);
            barrier();
            simd<float, 32> pv = convert<float>(slm_block_load<int32_t, 32>(PRE_B));
            simd<float, 32> tv = convert<float>(slm_block_load<int32_t, 32>(TOT_B));
            simd<int32_t, 32> lane(0, 1);
            const simd_mask<32> before = lane < lid;
            simd<float, 32> pb = 0.0f, tb = 0.0f;
            pb.merge(pv, before);
            tb.merge(tv, before);
            int u = (int)detail::sum<float, float, 32>(pb);
            int off = (int)detail::sum<float, float, 32>(tb);
            if (lid == WG1 - 1) owner_out[OW_U] = u + npres;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (cnt[t] > 0) {
                    const int e = lid * 8 + t;
                    owner_out[OW_E + u] = e;
                    owner_out[OW_CNT + u] = cnt[t];
                    owner_out[OW_OFF + u] = off;
                    int w = off;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        uint32_t bits = pack_mask(ids.template select<32, 1>(k * 32) == e);
                        while (bits) {
                            owner_out[OW_ROW + w] = (k * 32 + (int)__builtin_ctz(bits)) >> 3;
                            ++w;
                            bits &= bits - 1u;
                        }
                    }
                    ++u;
                    off += cnt[t];
                }
            }
        }
        return;
    }
    int gi = grp - nrouter;
    if (gi < NAUX) {
        const int r = gi * WG1 + lid;
        if (r < R) l1_aux(r, x, gate_inp, xr, xs, ssc);
        return;
    }
    gi -= NAUX;
    const int c = gi / GSS;
    const int g = gi - c * GSS;
    const int r0 = c * G1;
    const int M = (R - r0 < G1) ? (R - r0) : G1;
    l1_shared(g * RW_S + lid * RPS, r0, M, c == 0, x, sg_s, sg_v, su_s, su_v, shd_s, shd_v, sha);
}

sycl::event launch1n(sycl::queue& q, int m, const float* x, const uint16_t* router_w,
                     const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                     const float* gate_inp, const void* shd_s, const void* shd_v, float* logits, float* sha, float* ssc,
                     float* xr, uint32_t* ctr, int* idx_out, float* wgt_out, float* xs, int32_t* owner_out) {
    const int nch = (m + G1 - 1) / G1;
    const size_t ng = (size_t)(GRR + GSS) * nch + NAUX;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(ng * WG1, (size_t)WG1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<L1_SLM>();
            l1_body((int)it.get_group(0), (int)it.get_local_id(0), m, nch, x, router_w, sg_s, sg_v, su_s, su_v,
                    gate_inp, shd_s, shd_v, logits, sha, ssc, xr, ctr, idx_out, wgt_out, xs, owner_out);
        });
    });
}

// ============================ launch 2 ============================
ESIMD_INLINE void decode_scales(const uint8_t* sp, const sycl::half* dp, const sycl::half* dmp, simd<float, 64>& S, simd<float, 64>& M) {
    // Node 7: the 8 blocks' 12-byte K-scale arrays as 24 dwords (block b = dwords 3b .. 3b + 2); the 16 six-bit values of a
    // block are decoded 4 per dword with mask / shift ops (get_scale_min_k4), the two dwords of a block interleaved so the
    // byte view is already the [block * 8 + sub-block] layout, then one u8 -> f32 convert. The integer decode is exact.
    simd<uint32_t, 24> sw;
    sw.template select<16, 1>(0) = ldw<L2H, uint32_t, 64, 32>(sp);
    sw.template select<8, 1>(16) = ldw<L2H, uint32_t, 32, 32>(sp + 64);
    simd<float, 8> df = convert<float>(ldw<L2H, sycl::half, 16, 16>(dp));
    simd<float, 8> dmf = convert<float>(ldw<L2H, sycl::half, 16, 16>(dmp));
    simd<uint32_t, 8> w0 = sw.template select<8, 3>(0);
    simd<uint32_t, 8> w1 = sw.template select<8, 3>(1);
    simd<uint32_t, 8> w2 = sw.template select<8, 3>(2);
    simd<uint32_t, 16> ps, pm;
    ps.template select<8, 2>(0) = w0 & 0x3F3F3F3Fu;
    ps.template select<8, 2>(1) = (w2 & 0x0F0F0F0Fu) | ((w0 >> 2) & 0x30303030u);
    pm.template select<8, 2>(0) = w1 & 0x3F3F3F3Fu;
    pm.template select<8, 2>(1) = ((w2 >> 4) & 0x0F0F0F0Fu) | ((w1 >> 2) & 0x30303030u);
    simd<uint8_t, 64> sbt = ps.template bit_cast_view<uint8_t>();
    simd<uint8_t, 64> mbt = pm.template bit_cast_view<uint8_t>();
    S = convert<float>(sbt) * df.template replicate_vs_w_hs<8, 1, 8, 0>(0);
    M = convert<float>(mbt) * dmf.template replicate_vs_w_hs<8, 1, 8, 0>(0);
}

namespace xesimd = sycl::ext::intel::experimental::esimd;

// Node 6: exact Q5_K integer unpack of one c4 step in the dword domain (qs / qh read as uint32 words: nibble and high-bit
// merge on 8 dwords, then one byte -> float convert); the float values are the integers 0..31 of the byte-lane decode.
ESIMD_INLINE void q5_unpack(simd<uint8_t, 128> qsb, simd<uint8_t, 32> qhb, int c4, simd<float, 32>& lof, simd<float, 32>& hif) {
    simd<uint32_t, 32> qw = qsb.template bit_cast_view<uint32_t>();
    simd<uint32_t, 8> hw = qhb.template bit_cast_view<uint32_t>();
    simd<uint32_t, 8> W = qw.template select<8, 1>(c4 * 8);
    simd<uint32_t, 8> lp = (W & 0x0F0F0F0Fu) | (((hw >> (2 * c4)) & 0x01010101u) << 4);
    simd<uint32_t, 8> hp = ((W >> 4) & 0x0F0F0F0Fu) | (((hw >> (2 * c4 + 1)) & 0x01010101u) << 4);
    simd<uint8_t, 32> lb = lp.template bit_cast_view<uint8_t>();
    simd<uint8_t, 32> hb = hp.template bit_cast_view<uint8_t>();
    lof = convert<float>(lb);
    hif = convert<float>(hb);
}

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

// Launch-2 shape and load schedule (S2/perf round 5 nodes 2 and 5; swept on the B70: NWG 64..2048, LS 16 / 32 / 64,
// 1 or 2 tiles per item, block-ahead depth 0..8, a next-item L2 prefetch lost 7 %).
constexpr int NWG2 = 256;                // persistent launch-2 work-groups (fixed, independent of R)
constexpr int LS2 = 32;                  // work-items per work-group = ffn rows per tile (one tile per item)
constexpr int PF1 = 1, PFM = 1;          // blocks requested ahead of the one being accumulated: one / several covered rows
constexpr int NT2 = FFN / LS2;           // ffn tiles (items) per owner expert
static_assert(FFN % LS2 == 0 && PF1 >= 0 && PF1 < 8 && PFM >= 0 && PFM < 8, "launch-2 shape");

// One owned ffn row i of owner expert e with its cnt covered rows rows[0 .. cnt) (ascending): the previous launch-2 owning
// thread's body verbatim (the m = 1 per-row body for one covered row, the once-decoded block + q5chain per row for two or
// more, covered rows in chunks of CH), the covered-row list read from the owner list instead of scanned from idx.
template <bool ONE, int PFD>
ESIMD_INLINE void l2_owner(int e, int i, int cnt, const int32_t* rows, const sycl::half* gd, const sycl::half* gdm,
                           const uint8_t* gsc, const uint8_t* gqh, const uint8_t* gqs, const sycl::half* ud,
                           const sycl::half* udm, const uint8_t* usc, const uint8_t* uqh, const uint8_t* uqs,
                           const float* xr, const float* xs, const int* idx_in, float* act) {
    const size_t base = ((size_t)e * FFN + (size_t)i) * 8;
    const uint8_t* qsp[2] = {gqs, uqs};
    const uint8_t* qhp[2] = {gqh, uqh};
    simd<float, 64> S[2], Mn[2];
    decode_scales(gsc + base * 12, gd + base, gdm + base, S[0], Mn[0]);
    decode_scales(usc + base * 12, ud + base, udm + base, S[1], Mn[1]);
#pragma unroll 1
    for (int done = 0; done < cnt; done += CH) {
        simd<uint8_t, 128> qs[8][2];
        simd<uint8_t, 32> qh[8][2];
#pragma unroll
        for (int s0 = 0; s0 < PFD; ++s0) {
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                qs[s0][w] = ldw<L2H, uint8_t, 128>(qsp[w] + (base + s0) * 128);
                qh[s0][w] = ldw<L2H, uint8_t, 32>(qhp[w] + (base + s0) * 32);
            }
        }
        int cs[CH];
        int n = cnt - done;
        if (n > CH) n = CH;
#pragma unroll
        for (int k = 0; k < CH; ++k) cs[k] = (k < n) ? rows[done + k] : 0;
        simd<float, 32> acc[CH][2];
#pragma unroll
        for (int k = 0; k < CH; ++k) {
            acc[k][0] = 0.0f;
            acc[k][1] = 0.0f;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s + PFD < 8) {       // block s + PF requested before block s's chains
#pragma unroll
                for (int w = 0; w < 2; ++w) {
                    qs[s + PFD][w] = ldw<L2H, uint8_t, 128>(qsp[w] + (base + s + PFD) * 128);
                    qh[s + PFD][w] = ldw<L2H, uint8_t, 32>(qhp[w] + (base + s + PFD) * 32);
                }
            }
            if constexpr (ONE) {
                // One covered row: the m = 1 per-row body verbatim.
                const float* xrc = xr + (size_t)cs[0] * HIDDEN;
                simd<float, 256> xv;
#pragma unroll
                for (int u = 0; u < 4; ++u) xv.template select<64, 1>(u * 64) = block_load<float, 64>(xrc + s * 256 + u * 64);
#pragma unroll
                for (int c4 = 0; c4 < 4; ++c4) {
                    simd<float, 32> xlo = xv.template select<32, 1>(c4 * 64);
                    simd<float, 32> xhi = xv.template select<32, 1>(c4 * 64 + 32);
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        simd<float, 32> lof, hif;
                        q5_unpack(qs[s][w], qh[s][w], c4, lof, hif);
                        q5chain(acc[0][w], lof, xlo, (float)S[w][s * 8 + 2 * c4], hif, xhi, (float)S[w][s * 8 + 2 * c4 + 1]);
                    }
                }
            } else {
                // The rows kernel's t263 form: block s decoded once (exact, row independent), q5chain per row.
                simd<float, 256> qf[2];
#pragma unroll
                for (int w = 0; w < 2; ++w) {
#pragma unroll
                    for (int c4 = 0; c4 < 4; ++c4) {
                        simd<float, 32> lof, hif;
                        q5_unpack(qs[s][w], qh[s][w], c4, lof, hif);
                        qf[w].template select<32, 1>(c4 * 64) = lof;
                        qf[w].template select<32, 1>(c4 * 64 + 32) = hif;
                    }
                }
#pragma unroll
                for (int k = 0; k < CH; ++k) {
                    if (k >= n) continue;
                    const float* xrc = xr + (size_t)cs[k] * HIDDEN;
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
                            q5chain(acc[k][w], lof, xlo, (float)S[w][s * 8 + 2 * c4], hif, xhi, (float)S[w][s * 8 + 2 * c4 + 1]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int k = 0; k < CH; ++k) {
            if (k >= n) continue;
            const int c = cs[k];
            const simd<float, 64> xsum = block_load<float, 64>(xs + (size_t)c * XS);
            const float gsum = detail::sum<float, float, 32>(acc[k][0]) - detail::sum<float, float, 64>(Mn[0] * xsum);
            const float usum = detail::sum<float, float, 32>(acc[k][1]) - detail::sum<float, float, 64>(Mn[1] * xsum);
            const float v = (gsum / (1.0f + esimd_exp1(-gsum))) * usum;
            simd<int32_t, TOPK> rid = block_load<int32_t, TOPK>(idx_in + c * TOPK);
            const uint32_t sl = pack_mask(rid == e);
            float* actc = act + (size_t)c * TOPK * FFN + (size_t)i;
#pragma unroll 1
            for (int j2 = 0; j2 < TOPK; ++j2)      // every slot of row c holding e (first + top-8 fallback repeats)
                if ((sl >> j2) & 1u) actc[(size_t)j2 * FFN] = v;
        }
    }
}

// Persistent launch 2: NWG2 work-groups loop over the dense items (owner u, ffn tile t) it = grp, grp + NWG2, ... < U * NT2;
// U is read from the device-built owner list (no host sync, no dead thread, no idx scan). No barrier inside.
ESIMD_INLINE void l2_persistent(int grp, int lid, const int32_t* ob, const sycl::half* gd, const sycl::half* gdm,
                                const uint8_t* gsc, const uint8_t* gqh, const uint8_t* gqs, const sycl::half* ud,
                                const sycl::half* udm, const uint8_t* usc, const uint8_t* uqh, const uint8_t* uqs,
                                const float* xr, const float* xs, const int* idx_in, float* act) {
    const int nitem = ob[OW_U] * NT2;
#pragma unroll 1
    for (int it = grp; it < nitem; it += NWG2) {
        const int u = it / NT2;
        const int i = (it % NT2) * LS2 + lid;
        const int e = ob[OW_E + u];
        const int cnt = ob[OW_CNT + u];
        const int32_t* rows = ob + OW_ROW + ob[OW_OFF + u];
        if (cnt == 1)
            l2_owner<true, PF1>(e, i, cnt, rows, gd, gdm, gsc, gqh, gqs, ud, udm, usc, uqh, uqs, xr, xs, idx_in, act);
        else
            l2_owner<false, PFM>(e, i, cnt, rows, gd, gdm, gsc, gqh, gqs, ud, udm, usc, uqh, uqs, xr, xs, idx_in, act);
    }
}

void launch2r(sycl::queue& q, const int32_t* ob, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc,
              const uint8_t* gqh, const uint8_t* gqs, const sycl::half* ud, const sycl::half* udm, const uint8_t* usc,
              const uint8_t* uqh, const uint8_t* uqs, const float* xr, const float* xs, const int* idx_in, float* act) {
    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)NWG2 * LS2, (size_t)LS2), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            l2_persistent((int)it.get_group(0), (int)it.get_local_id(0), ob, gd, gdm, gsc, gqh, gqs, ud, udm, usc, uqh,
                          uqs, xr, xs, idx_in, act);
        });
    });
}

// ============================ launch 3 ============================
// Launch 3: thread (tile of T3 outputs, row r): per slot the row's act[j] is loaded once and the rows kernel's l3_body
// per-output expressions (Q6_K down row decode, acc += fq * a in (b, hf) order, tot += acc * w, then the Q8_0 shared
// expert and out = comb + ssc * sum(sacc)) run for each of the T3 outputs: each output's chain is l3_body's.
template <int T3>
ESIMD_INLINE void l3_tile(int i0, const uint8_t* ql_g, const uint8_t* qh_g, const int8_t* sc_g, const sycl::half* d_g,
                          const void* shd_s, const void* shd_v, const int* idx, const float* wgt, const float* act,
                          const float* sha, const float* ssc, float* out) {
    simd<int32_t, 8> eidx = block_load<int32_t, 8>(idx);
    simd<float, 8> wj = block_load<float, 8>(wgt);
    simd<float, 32> tot[T3];
#pragma unroll
    for (int o = 0; o < T3; ++o) tot[o] = 0.0f;
#pragma unroll 1
    for (int j0 = 0; j0 < TOPK; ++j0) {
        const int e = eidx[j0];
        const float w = wj[j0];
        const float* actj = act + j0 * FFN;
        simd<float, 32> acc[T3];
#pragma unroll
        for (int o = 0; o < T3; ++o) acc[o] = 0.0f;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const float* ab = actj + b * 256 + hf * 128;
                simd<float, 32> a1 = block_load<float, 32>(ab + 0);
                simd<float, 32> a2 = block_load<float, 32>(ab + 32);
                simd<float, 32> a3 = block_load<float, 32>(ab + 64);
                simd<float, 32> a4 = block_load<float, 32>(ab + 96);
#pragma unroll
                for (int o = 0; o < T3; ++o) {
                    const size_t blk0 = ((size_t)e * HIDDEN + (size_t)(i0 + o)) * 2;
                    simd<uint8_t, 64> ql = ldw<L3H, uint8_t, 64>(ql_g + blk0 * 128 + b * 128 + hf * 64);
                    simd<uint8_t, 32> qhv = ldw<L3H, uint8_t, 32>(qh_g + blk0 * 64 + b * 64 + hf * 32);
                    simd<int8_t, 16> sci = ldw<L3H, int8_t, 16>(sc_g + blk0 * 16 + b * 16);
                    simd<sycl::half, 2> dh = ldw<L3H, sycl::half, 4, 4>(d_g + blk0);
                    simd<float, 2> df = convert<float>(dh);
                    simd<float, 16> scf = convert<float>(simd<int32_t, 16>(sci)) * (float)df[b];
                    simd<uint8_t, 32> qll = ql.template select<32, 1>(0);
                    simd<uint8_t, 32> qlh = ql.template select<32, 1>(32);
                    simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qhv & 0x03) << 4)) - 32);
                    simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qhv >> 2) & 0x03) << 4)) - 32);
                    simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qhv >> 4) & 0x03) << 4)) - 32);
                    simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qhv >> 6) & 0x03) << 4)) - 32);
                    fq1.template select<16, 1>(0) *= (float)scf[hf * 8 + 0]; fq1.template select<16, 1>(16) *= (float)scf[hf * 8 + 1];
                    fq2.template select<16, 1>(0) *= (float)scf[hf * 8 + 2]; fq2.template select<16, 1>(16) *= (float)scf[hf * 8 + 3];
                    fq3.template select<16, 1>(0) *= (float)scf[hf * 8 + 4]; fq3.template select<16, 1>(16) *= (float)scf[hf * 8 + 5];
                    fq4.template select<16, 1>(0) *= (float)scf[hf * 8 + 6]; fq4.template select<16, 1>(16) *= (float)scf[hf * 8 + 7];
                    acc[o] += fq1 * a1;
                    acc[o] += fq2 * a2;
                    acc[o] += fq3 * a3;
                    acc[o] += fq4 * a4;
                }
            }
        }
#pragma unroll
        for (int o = 0; o < T3; ++o) tot[o] += acc[o] * w;
    }
    simd<float, 512> sx;
#pragma unroll
    for (int u = 0; u < 8; ++u) sx.template select<64, 1>(u * 64) = block_load<float, 64>(sha + u * 64);
    const float sscv = ssc[0];
#pragma unroll
    for (int o = 0; o < T3; ++o) {
        const int io = i0 + o;
        simd<float, 16> dsc = convert<float>(ldw<L3H, sycl::half, 32, 32>((const sycl::half*)shd_s + (size_t)io * 16));
        simd<float, 32> sacc = 0.0f;
        const int8_t* vp = (const int8_t*)shd_v + (size_t)io * FFN;
        simd<int8_t, 256> q0 = ldw<L3H, int8_t, 256>(vp);
        simd<int8_t, 256> q1 = ldw<L3H, int8_t, 256>(vp + 256);
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            sacc += (simd<float, 32>(q0.template select<32, 1>(b * 32)) * sx.template select<32, 1>(b * 32)) * (float)dsc[b];
            sacc += (simd<float, 32>(q1.template select<32, 1>(b * 32)) * sx.template select<32, 1>(256 + b * 32)) * (float)dsc[8 + b];
        }
        const float comb = detail::sum<float, float, 32>(tot[o]);
        out[io] = comb + sscv * detail::sum<float, float, 32>(sacc);
    }
}

void launch3r(sycl::queue& q, int R, const uint8_t* ql_g, const uint8_t* qh_g, const int8_t* sc_g, const sycl::half* d_g,
              const void* shd_s, const void* shd_v, const int* idx, const float* wgt, const float* act, const float* sha,
              const float* ssc, float* out) {
    auto go = [&](auto tw) {
        constexpr int T3 = decltype(tw)::value;
        static_assert(HIDDEN % T3 == 0 && (HIDDEN / T3) % WG3 == 0, "launch-3 tiling");
        LAIATH_COUNT_SUBMIT();
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>((size_t)(HIDDEN / T3) * R, (size_t)WG3), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int g = (int)it.get_global_id(0);
                const int tile = g / R;
                const int r = g - tile * R;
                l3_tile<T3>(tile * T3, ql_g, qh_g, sc_g, d_g, shd_s, shd_v, idx + r * TOPK, wgt + r * TOPK,
                                act + (size_t)r * TOPK * FFN, sha + (size_t)r * FFN, ssc + r, out + (size_t)r * HIDDEN);
            });
        });
    };
    go(std::integral_constant<int, 4>{});   // R > R_SOLO: T3 = 4 (KR-K1a sweep: T3 1 / 2 / 4 at R 11..20)
}

// The owner list buffer (OW_WORDS int32, 4 KB): the file's own device scratch, allocated once per (context, device) on the first
// call and kept for the life of the process (never per call). Launch 1 rewrites it completely every call.
int32_t* owner_buf(sycl::queue& q) {
    struct Ent { sycl::context ctx; sycl::device dev; int32_t* p; };
    static std::mutex mu;
    static std::vector<Ent>* tab = new std::vector<Ent>();   // intentionally leaked: no teardown order against the runtime
    std::lock_guard<std::mutex> lk(mu);
    const sycl::context ctx = q.get_context();
    const sycl::device dev = q.get_device();
    for (const Ent& e : *tab)
        if (e.ctx == ctx && e.dev == dev) return e.p;
    int32_t* p = sycl::malloc_device<int32_t>((size_t)OW_WORDS, q);
    if (!p) return nullptr;
    tab->push_back(Ent{ctx, dev, p});
    return p;
}

} // namespace q4m_moe_q5k_rrow_dgpu

#define Q4M_Q5K_RR_ARGS const float*, const uint16_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, \
    const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, \
    const uint8_t*, const int8_t*, const uint16_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, \
    const uint16_t*, const int8_t*, const float*, float*, float*, int32_t*, float*, float*, float*, float*, float*, \
    float*, uint32_t*, int, int, int, int
extern "C" int laiath_qwen4moe_moe_q5k_decode(Q4M_Q5K_RR_ARGS);
extern "C" int laiath_qwen4moe_moe_q5k_decode_rows_dgpu(Q4M_Q5K_RR_ARGS, int);
#undef Q4M_Q5K_RR_ARGS

// R-row form of laiath_qwen4moe_moe_q5k_decode for the ragged DFlash2 verify on B70 (1 <= m <= 32; routed by m, see
// the file comment); same argument list as laiath_qwen4moe_moe_q5k_decode_rows_dgpu. ctr: at least m words.
extern "C" LAIATH_API
int laiath_qwen4moe_moe_q5k_rrow_dgpu(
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
    using namespace q4m_moe_q5k_rrow_dgpu;
    if (m < 1 || m > R_MAX) return -4;
    if (!x || !router_w_bf16 || !gate_d || !gate_dmin || !gate_scales || !gate_qh || !gate_qs || !up_d
        || !up_dmin || !up_scales || !up_qh || !up_qs || !down_ql || !down_qh || !down_scales || !down_d
        || !sh_gate_sc || !sh_gate_va || !sh_up_sc || !sh_up_va || !sh_down_sc || !sh_down_va
        || !shexp_gate_inp || !out || !logits || !idx || !wgt || !act || !sha || !ssc || !xr || !xs || !ctr)
        return -4;
    if (hidden != HIDDEN || ffn != FFN || n_experts != NEXP || k != TOPK) return -4;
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
    if (m <= R_SOLO)
        return m == 1
            ? laiath_qwen4moe_moe_q5k_decode(x, router_w_bf16, gate_d, gate_dmin, gate_scales, gate_qh, gate_qs, up_d,
                  up_dmin, up_scales, up_qh, up_qs, down_ql, down_qh, down_scales, down_d, sh_gate_sc, sh_gate_va,
                  sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp, out, logits, idx, wgt, act, sha, ssc, xr,
                  xs, ctr, hidden, ffn, n_experts, k)
            : laiath_qwen4moe_moe_q5k_decode_rows_dgpu(x, router_w_bf16, gate_d, gate_dmin, gate_scales, gate_qh,
                  gate_qs, up_d, up_dmin, up_scales, up_qh, up_qs, down_ql, down_qh, down_scales, down_d, sh_gate_sc,
                  sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp, out, logits, idx, wgt, act,
                  sha, ssc, xr, xs, ctr, hidden, ffn, n_experts, k, m);
    try {
        sycl::queue& q = get_queue();
        auto H = [](const uint16_t* p) { return reinterpret_cast<const sycl::half*>(p); };
        int32_t* ob = owner_buf(q);
        if (!ob) return -1;
        LAIATH_COUNT_SUBMIT();
        launch1n(q, m, x, router_w_bf16, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, shexp_gate_inp, sh_down_sc,
                 sh_down_va, logits, sha, ssc, xr, ctr, idx, wgt, xs, ob);
        launch2r(q, ob, H(gate_d), H(gate_dmin), gate_scales, gate_qh, gate_qs, H(up_d), H(up_dmin), up_scales, up_qh,
                 up_qs, xr, xs, idx, act);
        launch3r(q, m, down_ql, down_qh, down_scales, H(down_d), sh_down_sc, sh_down_va, idx, wgt, act, sha, ssc, out);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q5k rrow error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q5k rrow error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe q5k rrow unknown foreign exception\n"); return -3;
    }
}

