// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// 12-11 S2 KR-K1a: B70 (dGPU) R-row MoE block of an IQ4_XS gate/up, Q5_K down, Q8_0 shared-expert layer (qwen4moe
// layers 0-7) for the ragged DFlash2 verify: R = 1..32 token rows of up to 4 sessions in ONE entry call (no host loop
// over rows, sessions or row groups). Route by R (KR-K1a sweep, card 1, single session, warm b2b: this file's kernels
// vs the existing entry at the same R, R 2..3 ratio 0.96-0.98 (inside the box noise); S2/perf round 6 node 4, cold
// golden ULT vs the round-5 form of this file: R 4 0.90, R 10 0.88, R 20 0.83, R 32 0.87):
//   R = 1      -> laiath_qwen4moe_moe_iq4xs_decode (the AR m = 1 kernel);
//   R = 2..3   -> laiath_qwen4moe_moe_iq4xs_decode_rows_dgpu (the solo verify entry);
//   R = 4..32  -> the four submissions of this file (L1, top-8, L2, L3), the same four at every R.
// New symbol only: laiath_qwen4moe_moe_iq4xs_rrow_dgpu.
//
// Existing entry considered: laiath_qwen4moe_moe_iq4xs_decode_rows_dgpu (dgpu_esimd_qwen4moe_moe_iq4_rows.cpp, m
// 2..20). It was not extended because its m > 5 path is the KD-MOE row-group form (launch 2 runs the top-8 of the
// group's rows in every work-group and shares an expert only inside a group of 5 rows) and its cap is 20; the top-8 of
// 32 rows in every launch-2 work-group does not fit its one-sub-group-per-row layout. Changing that path changes the
// solo verify kernel S1 ships, so a new symbol keeps it byte-identical.
//
// Row contract: row r of this call equals laiath_qwen4moe_moe_iq4xs_decode (the AR m = 1 kernel) on row r BIT FOR
// BIT. Every per-row value is computed by the solo rows kernel's per-row code (copied verbatim below: the L1 chains,
// top8_row, gate_up_row, the gate_up_rows dequant-once form as gate_up_list, l3_body); only the assignment of work
// differs:
//   L1 (S2/perf round 6 node 3): multi-row single pass. Rows go in chunks of G1 = 4; a thread owns RPR = 2 router
//       rows, or RPS = 2 shared ffn rows (Q8_0 gate and up), or the gate_inp row, for the full K, loads each weight K
//       step once and feeds it to every row of the chunk with its own accumulator per (row, output) in the m = 1 chain
//       order (no K split); one writer per logits / sha / ssc element, rows >= R never read or written.
//   top-8: one work-group of R sub-groups; sub-group r runs top8_row of row r (publish: idx / wgt of row r), as the
//       rows kernel's launch-2 WG 0 (and the offload route's top-8 launch) do. It then builds the owner list of the
//       whole call (S2/perf round 6 node 1): a presence bitmap over the 256 experts and a row mask per expert from SLM
//       integer atomic ORs, owner index = popcount of the bitmap below the expert (ascending expert order), U =
//       popcount of the bitmap; {expert, mask of ALL rows holding it} for u < U plus U itself go to this file's device
//       buffer.
//   L2 (SIMT sg16, S2/perf round 6 node 1; NWG2 = 512 from node 4): persistent grid of NWG2 work-groups of 8
//       sub-groups looping over the dense items (owner u, tile of 8 ffn rows), U read on the device (no host sync, no
//       dead work-groups); one sub-group = one ffn row of the owner expert. One covered row: gate_up_row per slot (the
//       m = 1 body); two or more: gate_up_list, the rows kernel's gate_up_rows form (each step's dequant once, every
//       covered row's fma chain / sum / reduce / swiglu in the m = 1 order) over the covered rows in chunks of CH.
//       Every act[c][slot] has exactly one writer (its expert's owner).
//   L3 (S2/perf round 6 node 2): thread (tile of 4 outputs, row r) runs l3_body<4> (the m = 1 kernel's launch-3 chain
//       per output: act loaded once per slot for the 4 outputs, the Q5_K decode shared per tile: one block_load of the
//       tile's 96 scale bytes decoded 32 wide, q = nibble | qh bit assembled in 16-bit lanes with the high nibble kept
//       x16 and its scale x 1/16 (both exact), one integer -> float convert per value; every float product / sum keeps
//       the m = 1 order).
// Owner list buffer: OWN_WORDS words, one per context / device, malloc_device once under a mutex, never zeroed. Every
// call's top-8 launch writes word 0 (U) and the entries u < U (expert, row mask) before launch 2 reads them; launch 2
// reads only those, so entries u >= U left from an earlier call are never read (the queue is in order: L1 -> top-8 ->
// L2 -> L3 rely on get_queue() being an in-order queue).
// Layouts and scratch: the rows kernel's (x f32 [R][2048], out f32 [R][2048]; per row r: logits r*256, idx / wgt r*8,
// act r*4096, sha r*512, ssc r). Rows >= R are never read or written.
// Only hidden 2048, ffn 512, n_experts 256, k 8, 1 <= m <= 32; any other shape, a null or misaligned pointer returns
// -4 without launching. -1/-2/-3 SYCL / std / foreign exception (-1 also: the owner buffer allocation failed).
// Fixed-order reductions; the only atomics are SLM integer ORs (order independent) in the top-8 launch.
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

namespace q4m_moe_iq4_rrow_dgpu {

using namespace sycl::ext::intel::esimd;

constexpr int HIDDEN = 2048, FFN = 512, NEXP = 256, TOPK = 8;
constexpr int BLK_PER_ROW_Q5 = FFN / 256;  // 2
constexpr int R_MAX = 32;    // row cap of one call (R_SERVE_MAX)
constexpr int R_SOLO = 3;    // m <= R_SOLO routes to the existing m = 1 / solo rows entries (file comment)
constexpr int CH = 5;        // covered rows per L2 chunk (the rows kernel's M <= 5 register footprint)

ESIMD_INLINE float esimd_exp1(float v) {
    simd<float, 8> t(v);
    simd<float, 8> r = exp(t);
    return r[0];
}

// ============================ launch 1 (ESIMD) ============================
// Multi-row single pass (S2/perf round 6 node 3). Rows are processed in chunks of G1; one thread owns RPR router output
// rows (or RPS shared ffn rows of the Q8_0 gate AND up, or the gate_inp row) for the full K = 2048, loads every weight
// K sub-step ONCE and applies it to all G1 rows of its chunk with its own accumulator per (row, output). Each
// accumulator runs the m = 1 chain verbatim (router / gate_inp: 64-lane acc, k order o = 0, 512, ..., sub-step u in
// order, then detail::sum<64>; shared: ga += (gf * xb) * gsc per 32-wide sub-block, sum<32>, swiglu), so every
// logits / sha / ssc element is bit-identical to the m = 1 kernel. One writer per element; rows >= m are never read or
// written (a tail chunk repeats its last valid row for the register tile and skips the stores).
constexpr int G1 = 4;    // rows per L1 chunk
constexpr int RPR = 2;   // router output rows per thread
constexpr int RPS = 2;   // shared ffn rows (gate and up) per thread
constexpr int U1 = 2;    // 64-wide K sub-steps in flight per iteration of the router / gate_inp loop
static_assert(NEXP % RPR == 0 && FFN % RPS == 0 && HIDDEN % (64 * U1) == 0, "L1 tiling");

// NR weight rows (w + r * HIDDEN), G row vectors xr[c]: res[r][c] = the m = 1 dot_f32_2048 of (w row r, x row c).
template <int NR, int G>
ESIMD_INLINE void dot_chunk(const float* w, const float* const (&xr)[G], float (&res)[NR][G]) {
    simd<float, 64> acc[NR][G];
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int c = 0; c < G; ++c) acc[r][c] = 0.0f;
#pragma unroll 1
    for (int o = 0; o < HIDDEN; o += 64 * U1) {
        simd<float, 64> wv[U1][NR], xv[U1][G];
#pragma unroll
        for (int u = 0; u < U1; ++u) {
#pragma unroll
            for (int r = 0; r < NR; ++r) wv[u][r] = block_load<float, 64>(w + (size_t)r * HIDDEN + o + u * 64);
#pragma unroll
            for (int c = 0; c < G; ++c) xv[u][c] = block_load<float, 64>(xr[c] + o + u * 64);
        }
#pragma unroll
        for (int u = 0; u < U1; ++u)
#pragma unroll
            for (int r = 0; r < NR; ++r)
#pragma unroll
                for (int c = 0; c < G; ++c) acc[r][c] += wv[u][r] * xv[u][c];
    }
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int c = 0; c < G; ++c) res[r][c] = detail::sum<float, float, 64>(acc[r][c]);
}

// RPS shared ffn rows i0 .. i0 + RPS - 1 (Q8_0 gate and up, 64 f16 scales per row) for G1 rows: the m = 1 shared body.
ESIMD_INLINE void shared_chunk(int i0, const float* const (&xr)[G1], const void* sg_s, const void* sg_v,
                               const void* su_s, const void* su_v, float* const (&shr)[G1], int g) {
    const int8_t* gv[RPS];
    const int8_t* uv[RPS];
    const sycl::half* gs[RPS];
    const sycl::half* us[RPS];
#pragma unroll
    for (int p = 0; p < RPS; ++p) {
        gv[p] = (const int8_t*)sg_v + (size_t)(i0 + p) * HIDDEN;
        uv[p] = (const int8_t*)su_v + (size_t)(i0 + p) * HIDDEN;
        gs[p] = (const sycl::half*)sg_s + (size_t)(i0 + p) * 64;
        us[p] = (const sycl::half*)su_s + (size_t)(i0 + p) * 64;
    }
    simd<float, 32> ga[RPS][G1], ua[RPS][G1];
#pragma unroll
    for (int p = 0; p < RPS; ++p)
#pragma unroll
        for (int c = 0; c < G1; ++c) { ga[p][c] = 0.0f; ua[p][c] = 0.0f; }
#pragma unroll 1
    for (int o = 0; o < HIDDEN; o += 256) {
        simd<int8_t, 256> gq[RPS], uq[RPS];
        simd<float, 8> gsc[RPS], usc[RPS];
#pragma unroll
        for (int p = 0; p < RPS; ++p) {
            gq[p] = block_load<int8_t, 256>(gv[p] + o, properties{alignment<16>});
            uq[p] = block_load<int8_t, 256>(uv[p] + o, properties{alignment<16>});
            gsc[p] = convert<float>(block_load<sycl::half, 8>(gs[p] + o / 32, properties{alignment<16>}));
            usc[p] = convert<float>(block_load<sycl::half, 8>(us[p] + o / 32, properties{alignment<16>}));
        }
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            simd<float, 32> gf[RPS], uf[RPS];
#pragma unroll
            for (int p = 0; p < RPS; ++p) {
                gf[p] = simd<float, 32>(gq[p].template select<32, 1>(b * 32));
                uf[p] = simd<float, 32>(uq[p].template select<32, 1>(b * 32));
            }
#pragma unroll
            for (int c = 0; c < G1; ++c) {
                simd<float, 32> xb = block_load<float, 32>(xr[c] + o + b * 32);
#pragma unroll
                for (int p = 0; p < RPS; ++p) {
                    ga[p][c] += (gf[p] * xb) * (float)gsc[p][b];
                    ua[p][c] += (uf[p] * xb) * (float)usc[p][b];
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < G1; ++c) {
        if (c < g) {
#pragma unroll
            for (int p = 0; p < RPS; ++p) {
                const float gg = detail::sum<float, float, 32>(ga[p][c]);
                const float uu = detail::sum<float, float, 32>(ua[p][c]);
                shr[c][i0 + p] = (gg / (1.0f + esimd_exp1(-gg))) * uu;
            }
        }
    }
}

// Thread items per row chunk: NRG router groups, NSG shared groups, one gate_inp thread.
constexpr int NRG = NEXP / RPR, NSG = FFN / RPS;
constexpr int L1_ITEMS = NRG + NSG + 1;

sycl::event launch1n(sycl::queue& q, int m, const float* x, const float* router_w,
                     const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                     const float* gate_inp, float* logits, float* sha, float* ssc) {
    const int nch = (m + G1 - 1) / G1;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>((size_t)L1_ITEMS * nch), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int item = (int)id[0] / nch;      // chunks of one weight group are adjacent threads
            const int ch = (int)id[0] - item * nch;
            const int r0 = ch * G1;
            const int g = (m - r0 < G1) ? (m - r0) : G1;
            const float* xr[G1];
            float* lg[G1];
            float* shr[G1];
#pragma unroll
            for (int c = 0; c < G1; ++c) {
                const int rr = (c < g) ? (r0 + c) : (r0 + g - 1);
                xr[c] = x + (size_t)rr * HIDDEN;
                lg[c] = logits + (size_t)rr * NEXP;
                shr[c] = sha + (size_t)rr * FFN;
            }
            if (item < NRG) {
                float res[RPR][G1];
                dot_chunk<RPR, G1>(router_w + (size_t)item * RPR * HIDDEN, xr, res);
#pragma unroll
                for (int c = 0; c < G1; ++c)
                    if (c < g)
#pragma unroll
                        for (int r = 0; r < RPR; ++r) lg[c][item * RPR + r] = res[r][c];
            } else if (item < NRG + NSG) {
                shared_chunk((item - NRG) * RPS, xr, sg_s, sg_v, su_s, su_v, shr, g);
            } else {
                float res[1][G1];
                dot_chunk<1, G1>(gate_inp, xr, res);
#pragma unroll
                for (int c = 0; c < G1; ++c)
                    if (c < g) ssc[r0 + c] = 1.0f / (1.0f + esimd_exp1(-res[0][c]));
            }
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

// The rows kernel's gate_up_rows form over an explicit list of covered rows cs[0..n) (each holding e at one or more
// slots): each step's IQ4_XS dequant (wv) runs once and is applied to every listed row with the m = 1 per-row
// operations in the m = 1 order (fma chain a0 / a1, acc += a0 + a1, sub-group reduce, swiglu), so row c's act is the
// m = 1 value bit for bit; every slot of row c holding ec gets row c's value.
inline void gate_up_list(const sycl::sub_group& sg, int lane, const uint8_t* gate, const uint8_t* up, const float* x,
                         const float* kv, int e, int i, const int* sidx, const int (&cs)[CH], int n, int ec,
                         float* act) {
    const int ib = lane >> 1;
    const int j0 = (lane & 1) * 8;
    const size_t rb = (size_t)(HIDDEN / Q4Q_STEP) * Q4Q_BB;
    constexpr int nsteps = HIDDEN / Q4Q_STEP;
    const size_t wofs = (size_t)e * (size_t)IQ4_STRIDE + (size_t)i * rb;
    const uint8_t* gw = gate + wofs;
    const uint8_t* uw = up + wofs;
    float acc_gate[CH], acc_up[CH];
#pragma unroll
    for (int k = 0; k < CH; ++k) { acc_gate[k] = 0.0f; acc_up[k] = 0.0f; }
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
        for (int k = 0; k < CH; ++k) {
            if (k >= n) continue;
            const float* xc = x + (size_t)cs[k] * HIDDEN;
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
                if (wsel == 0) acc_gate[k] += a0 + a1; else acc_up[k] += a0 + a1;
            }
        }
    }
#pragma unroll
    for (int k = 0; k < CH; ++k) {
        if (k >= n) continue;                        // uniform in the sub-group (n comes from the owner row mask)
        const int c = cs[k];
        const float gsum = sycl::reduce_over_group(sg, acc_gate[k], sycl::plus<float>());
        const float usum = sycl::reduce_over_group(sg, acc_up[k], sycl::plus<float>());
        if (lane == 0) {
            const float v = (gsum / (1.0f + sycl::exp(-gsum))) * usum;
            for (int j2 = 0; j2 < TOPK; ++j2)
                if (sidx[c * TOPK + j2] == ec) act[(size_t)c * TOPK * FFN + (size_t)j2 * FFN + i] = v;
        }
    }
}

// Owner list (this file's device buffer, written by the top-8 launch every call, read by launch 2): word 0 = U (the
// number of distinct experts over all R * 8 (row, slot) pairs); words OWN_E + u = expert id and OWN_M + u = the bit
// mask of ALL rows holding it, for u = 0 .. U - 1 (owners in ascending expert order).
constexpr int OWN_E = 1;
constexpr int OWN_M = 1 + R_MAX * TOPK;
constexpr int OWN_WORDS = 1 + 2 * R_MAX * TOPK;
constexpr int NWG2 = 512;                    // persistent launch-2 work-groups (node 4 sweep 320..1280: 512 best)
constexpr int TILES2 = FFN / Q4Q_SGS;        // ffn-row tiles (one ffn row per sub-group) of one owner
static_assert(R_MAX <= 32, "the owner row mask is one 32-bit word");
static_assert(FFN % Q4Q_SGS == 0 && NEXP % 32 == 0, "launch-2 tiling, expert bitmap words");

// One launch-2 item for ffn row i of owner expert e held by the rows of `cov` (the baseline's per-(row, slot, ffn row)
// body: one covered row runs the m = 1 gate_up_row per slot, two or more run the gate_up_list form in chunks of CH).
// idx of all R rows (top-8 launch) is read from global memory.
inline void l2_row(const sycl::sub_group& sg, int lane, const uint8_t* gate, const uint8_t* up, const float* x,
                   const float* kv, const int* sidx, int e, int i, uint32_t cov, float* act) {
    if ((cov & (cov - 1u)) == 0u) {                   // only one row: the m = 1 body per slot
        const int r = __builtin_ctz(cov);
        for (int j2 = 0; j2 < TOPK; ++j2) {
            if (sidx[r * TOPK + j2] != e) continue;
            gate_up_row(sg, lane, gate, up, x + (size_t)r * HIDDEN, kv, e, i,
                        act + (size_t)r * TOPK * FFN + (size_t)j2 * FFN + i);
        }
        return;
    }
    uint32_t cv = cov;
    while (cv) {
        int cs[CH];
        int n = 0;
#pragma unroll
        for (int k = 0; k < CH; ++k) {
            cs[k] = 0;
            if (cv) { cs[k] = __builtin_ctz(cv); cv &= cv - 1u; n = k + 1; }
        }
        gate_up_list(sg, lane, gate, up, x, kv, e, i, sidx, cs, n, e, act);
    }
}

// Persistent launch 2: NWG2 work-groups loop over the dense items (owner u, tile of Q4Q_SGS ffn rows), U read on the
// device; every act[c][slot] has exactly one writer (the owner of its expert).
struct L2RKernel {
    const uint8_t* gate;
    const uint8_t* up;
    const float* x;
    const int* idx_in;
    const uint32_t* own;
    float* act;
    sycl::local_accessor<float, 1> kv_slm;

    [[sycl::reqd_sub_group_size(Q4Q_SG)]] void operator()(sycl::nd_item<1> it) const {
        float* kv = kv_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        const int lid = (int)it.get_local_id(0);
        auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        const int sgid = (int)sg.get_group_linear_id();
        if (lid < 16) kv[lid] = (float)Q4Q_KVALUES[lid];
        sycl::group_barrier(it.get_group());
        const int n_items = (int)own[0] * TILES2;
#pragma unroll 1
        for (int item = (int)it.get_group(0); item < n_items; item += NWG2) {
            const int u = item / TILES2;
            const int tile = item - u * TILES2;
            l2_row(sg, lane, gate, up, x, kv, idx_in, (int)own[OWN_E + u], tile * Q4Q_SGS + sgid, own[OWN_M + u],
                   act);
        }
    }
};

void launch2r(sycl::queue& q, const void* gate, const void* up, const float* x, const int* idx_in,
              const uint32_t* own, float* act) {
    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> kv_slm(sycl::range<1>(16), h);
        L2RKernel kern{static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up), x, idx_in, own, act,
                       kv_slm};
        h.parallel_for(sycl::nd_range<1>((size_t)NWG2 * (size_t)(Q4Q_SGS * Q4Q_SG), (size_t)(Q4Q_SGS * Q4Q_SG)),
                       kern);
    });
}

// Top-8 launch: one work-group of R sub-groups (R * 16 threads); sub-group r runs top8_row of row r with publish on.
// Then the owner list is built from an expert presence bitmap and per-expert row masks (SLM integer atomics: OR of
// bits, order independent, so the result is deterministic): every (row c, slot) pair p sets bit e = idx[p] of the
// bitmap and bit c of mask[e]; the owner index of expert e is the popcount of the bitmap below e (ascending
// expert order) and U the popcount of the whole bitmap; a thread then writes {e, mask[e]} at its owner index for each
// expert it covers (e = t, t + threads, ...). Word 0 and the entries u < U are written every call before launch 2
// reads them; entries u >= U are stale and never read.
struct TopRKernel {
    const float* logits;
    int* idx_out;
    float* wgt_out;
    uint32_t* own;
    int R;
    sycl::local_accessor<int, 1> slm;

    [[sycl::reqd_sub_group_size(Q4Q_SG)]] void operator()(sycl::nd_item<1> it) const {
        int* sidx = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        uint32_t* smask = reinterpret_cast<uint32_t*>(sidx + R * TOPK);   // [NEXP] rows holding each expert
        uint32_t* spres = smask + NEXP;                                   // [NEXP / 32] presence bitmap
        auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        const int sgid = (int)sg.get_group_linear_id();
        const int t = (int)it.get_local_id(0);
        const int nt = R * Q4Q_SG;
        for (int e = t; e < NEXP; e += nt) smask[e] = 0u;
        if (t < NEXP / 32) spres[t] = 0u;
        top8_row(sg, lane, logits + (size_t)sgid * NEXP, sidx + sgid * TOPK, true,
                 idx_out + sgid * TOPK, wgt_out + sgid * TOPK);
        sycl::group_barrier(it.get_group());
        if (t < R * TOPK) {
            const int e = sidx[t];
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                             sycl::access::address_space::local_space>(smask[e]).fetch_or(1u << (t / TOPK));
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                             sycl::access::address_space::local_space>(spres[e >> 5]).fetch_or(1u << (e & 31));
        }
        sycl::group_barrier(it.get_group());
        uint32_t w[NEXP / 32];
#pragma unroll
        for (int k = 0; k < NEXP / 32; ++k) w[k] = spres[k];
        for (int e = t; e < NEXP; e += nt) {
            const uint32_t bit = 1u << (e & 31);
            if (!(w[e >> 5] & bit)) continue;
            uint32_t u = (uint32_t)sycl::popcount(w[e >> 5] & (bit - 1u));
#pragma unroll
            for (int k = 0; k < NEXP / 32; ++k) u += (k < (e >> 5)) ? (uint32_t)sycl::popcount(w[k]) : 0u;
            own[OWN_E + u] = (uint32_t)e;
            own[OWN_M + u] = smask[e];
        }
        if (t == 0) {
            uint32_t tot = 0u;
#pragma unroll
            for (int k = 0; k < NEXP / 32; ++k) tot += (uint32_t)sycl::popcount(w[k]);
            own[0] = tot;
        }
    }
};

static_assert(TOPK <= Q4Q_SG, "one top-8 thread per (row, slot) pair");

void launch_top8r(sycl::queue& q, int R, const float* logits, int* idx_out, float* wgt_out, uint32_t* own) {
    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> slm(sycl::range<1>((size_t)R * TOPK + NEXP + NEXP / 32), h);
        TopRKernel kern{logits, idx_out, wgt_out, own, R, slm};
        h.parallel_for(sycl::nd_range<1>((size_t)R * Q4Q_SG, (size_t)R * Q4Q_SG), kern);
    });
}

// ============================ launch 3 ============================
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

// Thread (one row, outputs i0 .. i0 + T3): the m = 1 kernel's launch-3 body (RPT = 1 chain) per output, with slot
// j's act loaded once for the T3 outputs and the Q5_K decode shared per tile (loads and exact integer / power-of-two
// steps only; every float expression and its order per output is the m = 1 body's). idx / wgt / act / sha / ssc / out
// are this row's.
template <int T3>
ESIMD_INLINE void l3_body(int i0, const sycl::half* d_g, const sycl::half* dmin_g, const uint8_t* scales_g,
                          const uint8_t* qh_g, const uint8_t* qs_g, const void* shd_s, const void* shd_v,
                          const int* idx, const float* wgt, const float* act, const float* sha, const float* ssc,
                          float* out) {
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



// This file's owner list buffer (OWN_WORDS words), one per (context, device), not zeroed; each call's top-8 launch
// writes word 0 and the entries u < U before launch 2 reads them, and launch 2 never reads the entries u >= U.
inline uint32_t* file_owner(sycl::queue& q) {
    static std::mutex mu;
    static uint32_t* g_buf = nullptr;
    static sycl::context* g_ctx = nullptr;
    static sycl::device* g_dev = nullptr;
    std::lock_guard<std::mutex> lk(mu);
    if (g_ctx && (q.get_context() != *g_ctx || q.get_device() != *g_dev)) {
        delete g_ctx; delete g_dev;
        g_buf = nullptr; g_ctx = nullptr; g_dev = nullptr;
    }
    if (!g_buf) {
        uint32_t* c = sycl::malloc_device<uint32_t>(OWN_WORDS, q);
        if (!c) return nullptr;
        g_buf = c;
        g_ctx = new sycl::context(q.get_context());
        g_dev = new sycl::device(q.get_device());
    }
    return g_buf;
}

// Launch 3: thread (tile of 4 outputs, row r) runs l3_body<4> (the m = 1 kernel's RPT = 4 form).
constexpr int T3 = 4;
static_assert(HIDDEN % T3 == 0, "launch-3 tiling");
void launch3r(sycl::queue& q, int R, const sycl::half* d_g, const sycl::half* dmin_g, const uint8_t* scales_g,
              const uint8_t* qh_g, const uint8_t* qs_g, const void* shd_s, const void* shd_v, const int* idx,
              const float* wgt, const float* act, const float* sha, const float* ssc, float* out) {
    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>((size_t)(HIDDEN / T3) * R), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int g = (int)id[0];
            const int tile = g / R;
            const int r = g - tile * R;
            l3_body<T3>(tile * T3, d_g, dmin_g, scales_g, qh_g, qs_g, shd_s, shd_v, idx + r * TOPK, wgt + r * TOPK,
                        act + (size_t)r * TOPK * FFN, sha + (size_t)r * FFN, ssc + r, out + (size_t)r * HIDDEN);
        });
    });
}

} // namespace q4m_moe_iq4_rrow_dgpu

#define Q4M_IQ4_RR_ARGS const float*, const float*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, \
    const uint8_t*, const uint8_t*, const uint8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, \
    const uint16_t*, const int8_t*, const float*, float*, float*, int32_t*, float*, float*, float*, float*, int, int, \
    int, int
extern "C" int laiath_qwen4moe_moe_iq4xs_decode(Q4M_IQ4_RR_ARGS);
extern "C" int laiath_qwen4moe_moe_iq4xs_decode_rows_dgpu(Q4M_IQ4_RR_ARGS, int);
#undef Q4M_IQ4_RR_ARGS

// R-row form of laiath_qwen4moe_moe_iq4xs_decode for the ragged DFlash2 verify on B70 (1 <= m <= 32; routed by m,
// see the file comment); same argument list as laiath_qwen4moe_moe_iq4xs_decode_rows_dgpu.
extern "C" LAIATH_API
int laiath_qwen4moe_moe_iq4xs_rrow_dgpu(
    const float* x, const float* router_w, const uint8_t* gate_exps, const uint8_t* up_exps,
    const uint16_t* down_d, const uint16_t* down_dmin, const uint8_t* down_scales,
    const uint8_t* down_qh, const uint8_t* down_qs,
    const uint16_t* sh_gate_sc, const int8_t* sh_gate_va, const uint16_t* sh_up_sc, const int8_t* sh_up_va,
    const uint16_t* sh_down_sc, const int8_t* sh_down_va, const float* shexp_gate_inp,
    float* out, float* logits, int32_t* idx, float* wgt, float* act, float* sha, float* ssc,
    int hidden, int ffn, int n_experts, int k, int m)
{
    using namespace q4m_moe_iq4_rrow_dgpu;
    if (m < 1 || m > R_MAX) return -4;
    if (!x || !router_w || !gate_exps || !up_exps || !down_d || !down_dmin || !down_scales || !down_qh
        || !down_qs || !sh_gate_sc || !sh_gate_va || !sh_up_sc || !sh_up_va || !sh_down_sc || !sh_down_va
        || !shexp_gate_inp || !out || !logits || !idx || !wgt || !act || !sha || !ssc) return -4;
    if (hidden != HIDDEN || ffn != FFN || n_experts != NEXP || k != TOPK) return -4;
    const uintptr_t a16 = (uintptr_t)x | (uintptr_t)router_w | (uintptr_t)shexp_gate_inp | (uintptr_t)down_qh
        | (uintptr_t)down_qs | (uintptr_t)sh_gate_va | (uintptr_t)sh_up_va | (uintptr_t)sh_down_va
        | (uintptr_t)idx | (uintptr_t)wgt | (uintptr_t)act | (uintptr_t)sha;
    const uintptr_t a8 = (uintptr_t)gate_exps | (uintptr_t)up_exps | (uintptr_t)down_scales;
    const uintptr_t a4 = (uintptr_t)down_d | (uintptr_t)down_dmin | (uintptr_t)out | (uintptr_t)logits | (uintptr_t)ssc;
    const uintptr_t a32 = (uintptr_t)sh_gate_sc | (uintptr_t)sh_up_sc | (uintptr_t)sh_down_sc;
    if ((a16 & 15) || (a8 & 7) || (a4 & 3) || (a32 & 31)) return -4;
    if (m <= R_SOLO)
        return m == 1
            ? laiath_qwen4moe_moe_iq4xs_decode(x, router_w, gate_exps, up_exps, down_d, down_dmin, down_scales,
                  down_qh, down_qs, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va,
                  shexp_gate_inp, out, logits, idx, wgt, act, sha, ssc, hidden, ffn, n_experts, k)
            : laiath_qwen4moe_moe_iq4xs_decode_rows_dgpu(x, router_w, gate_exps, up_exps, down_d, down_dmin,
                  down_scales, down_qh, down_qs, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va,
                  shexp_gate_inp, out, logits, idx, wgt, act, sha, ssc, hidden, ffn, n_experts, k, m);
    try {
        sycl::queue& q = get_queue();
        auto H = [](const uint16_t* p) { return reinterpret_cast<const sycl::half*>(p); };
        LAIATH_COUNT_SUBMIT();
        launch1n(q, m, x, router_w, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, shexp_gate_inp, logits, sha, ssc);
        uint32_t* own = file_owner(q);
        if (!own) return -1;
        launch_top8r(q, m, logits, idx, wgt, own);
        launch2r(q, gate_exps, up_exps, x, idx, own, act);
        launch3r(q, m, H(down_d), H(down_dmin), down_scales, down_qh, down_qs, sh_down_sc, sh_down_va, idx, wgt, act,
                 sha, ssc, out);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe iq4xs rrow error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe iq4xs rrow error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe iq4xs rrow unknown foreign exception\n"); return -3;
    }
}
