// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ESIMD Q2_0 (ggml type 42) dequant-matvec + MoE grouped GEMM kernels.
//
// Task 11-10-qwen38-flash-next-iq2xs-s1-quality, plan.md section 7 item K1
// (design doc: .trellis/tasks/11-10-qwen38-flash-next-iq2xs-s1-quality/kernels/K1-q2_0.md).
//
// Q2_0 block (llama.cpp ggml-common.h:187, pinned 45c8ea83): 64 elements in
// 18 bytes = { fp16 d; uint8 qs[16]; }.  Element j = (qs[j/4] >> 2*(j%4)) & 3,
// value = (code - 1) * d  (ggml-quants.c:442).  CPU oracle:
// laiath-model/src/dequant_ref.rs::dequant_row(42, ..).
//
// Weights are raw GGUF AOS bytes (row stride = (ncols/64) * 18 B).  Under the
// dgpu_tiered expert offload every expert lives in its own slot, so the MoE
// entry points take one weight pointer per expert/slot.
//
// Existing entry points considered (plan.md section 7 reuse rule):
//   - esimd_dequant_matvec.cpp / esimd_moe_batched.cpp: every Q-format kernel
//     there is specialised on its own block geometry (32-elem Q8_0, 256-elem
//     K-quant super-blocks) and, for the MoE paths, on the SOA plane layout
//     (separate scale / value planes per slot).  Q2_0 is 64-elem AOS with
//     18-byte (2-byte aligned) blocks and one plane per slot; there is no
//     dtype-switch inside those kernels to add a decoder to, so a decoder there
//     would be a new kernel body in a shared file anyway.
//   - esimd_dpas_moe_ggemm_lgrf.cpp / prefill_gemm_quant.cpp: doubleGRF DPAS
//     (separate LGRF DLL) on SOA Q4_0/K-quant, and dequant-to-scratch +
//     oneDNN for dense prefill.  A DPAS Q2_0 path is the perf follow-up
//     (design doc, "Perf follow-up"); not needed for S1 quality.
//   So the Q2_0 kernels are a new TU with new laiath_* symbols only.
//
// Tiling (all entry points share q2_0_tile<ROWS, MT, BF16IN>):
//   one work-item = ROWS (=4) consecutive output rows x MT tokens.
//   Per 64-elem block: the MT input rows are loaded once into registers
//   (MT x 64 f32), each of the ROWS weight blocks is decoded once into
//   4 x SIMD16 f32 (shift s selects elements 4i+s) and FMA'd against the
//   stride-4 register views of every token row.  fp32 accumulate, fixed
//   reduction order, no SLM, no atomics -> deterministic run to run.
//   Register budget (ROWS=4, MT=8): X 32 GRF + acc 32 GRF + ~8 temps,
//   standard 128-GRF mode.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <mutex>
#include "ffi.h"

using namespace sycl::ext::intel::esimd;
namespace q2x = sycl::ext::intel::experimental::esimd;
namespace q2xmx = sycl::ext::intel::esimd::xmx;
using q2_bf16 = sycl::ext::oneapi::bfloat16;

extern sycl::queue& get_queue();

namespace {

constexpr int QK2_0 = 64;
constexpr int Q2_0_BLOCK_BYTES = 18;
// Rows per work-item; every entry point requires nrows % Q2_0_ROWS == 0.
constexpr int Q2_0_ROWS = 4;
// Token tile of the batched (prefill) entry points.
constexpr int Q2_0_MT = 8;

// Compute ROWS x MT dot products of Q2_0 weight rows [row0, row0+ROWS) of the
// matrix at `w` against MT activation rows starting at `xbase` (row stride
// ld_x elements).  Token t >= nvalid re-reads row nvalid-1 (never OOB); the
// caller must not store those results.  Requires nvalid >= 1.
template <int ROWS, int MT, bool BF16IN>
ESIMD_INLINE simd<float, ROWS * MT> q2_0_tile(
    const uint8_t* w, int row0, int nb,
    const void* xbase, int ld_x, int nvalid)
{
    // Negative control target: a non-divisor ROWS / MT must not compile.
    static_assert(ROWS > 0 && (Q2_0_ROWS % ROWS) == 0, "q2_0_tile: ROWS must divide Q2_0_ROWS (4)");
    static_assert(MT > 0 && (Q2_0_MT % MT) == 0, "q2_0_tile: MT must divide Q2_0_MT (8)");

    const size_t row_bytes = (size_t)nb * Q2_0_BLOCK_BYTES;
    simd<float, ROWS * MT * 16> acc = 0.0f;

#pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        simd<float, MT * QK2_0> X;
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            const int tt = t < nvalid ? t : nvalid - 1;
            if constexpr (BF16IN) {
                const uint16_t* xp = (const uint16_t*)xbase + (size_t)tt * ld_x + (size_t)b * QK2_0;
                simd<uint16_t, QK2_0> raw = block_load<uint16_t, QK2_0>(xp);
                simd<uint32_t, QK2_0> u = convert<uint32_t>(raw);
                u = u << 16;
                X.template select<QK2_0, 1>(t * QK2_0) = u.template bit_cast_view<float>();
            } else {
                const float* xp = (const float*)xbase + (size_t)tt * ld_x + (size_t)b * QK2_0;
                X.template select<QK2_0, 1>(t * QK2_0) = block_load<float, QK2_0>(xp);
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const uint8_t* blk = w + (size_t)(row0 + r) * row_bytes + (size_t)b * Q2_0_BLOCK_BYTES;
            const float d = (float)(*(const sycl::half*)blk);
            simd<uint8_t, 16> qs = block_load<uint8_t, 16>(blk + 2, properties{alignment<1>});
            simd<uint16_t, 16> c = convert<uint16_t>(qs);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                // Lane i holds element 4i+s of the block.
                simd<uint16_t, 16> q = (c >> (2 * s)) & 3;
                simd<float, 16> wv = (convert<float>(q) - 1.0f) * d;
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    acc.template select<16, 1>((r * MT + t) * 16) +=
                        wv * X.template select<16, 4>(t * QK2_0 + s);
                }
            }
        }
    }

    simd<float, ROWS * MT> out;
#pragma unroll
    for (int i = 0; i < ROWS * MT; ++i) {
        simd<float, 16> a = acc.template select<16, 1>(i * 16);
        out[i] = reduce<float>(a, std::plus<>());
    }
    return out;
}

// Round-to-nearest-even f32 -> bf16 bits (inputs are finite).
template <int N>
ESIMD_INLINE simd<uint16_t, N> q2_0_f32_to_bf16(simd<float, N> v) {
    simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> lsb = (u >> 16) & 1;
    u = u + 0x7FFFu + lsb;
    return convert<uint16_t>(u >> 16);
}

bool q2_0_shape_ok(int nrows, int ncols) {
    return nrows > 0 && ncols > 0 && (ncols % QK2_0) == 0 && (nrows % Q2_0_ROWS) == 0;
}

// ---------------------------------------------------------------------------
// KD-6 (task 11-10-qwen38-flash-next-iq2xs-s1-perf, kd/KD-6-design.md): DPAS MoE down GEMM.
// One thread = 8 consecutive output rows x up to 16*TT tokens of ONE tile {slot, off, nt} of
// expert-sorted pairs: reads bf16 activation rows off+t (contiguous), writes f32 rows
// out_idx[off+t]. Per 64-element block the 8 rows' 18 bytes are gathered as u16 words (every
// read inside the block); the 2-bit codes become exact bf16 (code - 1) weight tiles; the 4
// k-steps of a block accumulate into a zeroed fp32 tile that is scaled by the row's fp16 d and
// added to the accumulator (weights exact, fixed order -> deterministic). No SLM, no barrier.
// ---------------------------------------------------------------------------
constexpr int Q2D_PW = 12;   // padded u16 words per row (block = 9 words)

template <int TT>
struct Q2_0DownDpasKernel {
    static_assert(TT >= 1 && (4 % TT) == 0, "Q2_0DownDpasKernel: TT (16-token tiles) must divide 4");
    const void* const* w_ptrs;
    const int* tiles;           // n_tiles x {slot, off, nt}
    const uint16_t* in;         // bf16 [n_pairs, ncols]
    const int* out_idx;         // [n_pairs] output row of sorted pair i
    float* out;                 // f32 [*, nrows]
    int nrows, ncols, wg_per_tile;

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        const int lid = (int)item.get_local_id(0);
        const int local = (int)item.get_local_range(0);
        const int wg = (int)item.get_group(0);
        const int ti = wg / wg_per_tile;
        const int n0 = ((wg - ti * wg_per_tile) * local + lid) * 8;   // < nrows by launch shape
        const int slot = tiles[3 * ti + 0];
        const int off = tiles[3 * ti + 1];
        const int nt = tiles[3 * ti + 2];
        if (nt <= 0) return;
        const uint8_t* w = (const uint8_t*)w_ptrs[slot];
        if (w == nullptr) {
#pragma unroll 1
            for (int t = 0; t < nt; ++t)
                block_store<float, 8>(out + (size_t)out_idx[off + t] * nrows + n0, simd<float, 8>(0.0f));
            return;
        }
        const int nb = ncols / QK2_0;
        const uint32_t row_bytes = (uint32_t)nb * Q2_0_BLOCK_BYTES;
        const uint16_t* wbase = (const uint16_t*)(w + (size_t)n0 * row_bytes);
        const uint32_t x_pitch = (uint32_t)ncols * 2u;
        simd<uint32_t, 16> m16(0, 1);
        simd<uint16_t, 128> e128(0, 1);
        const simd<uint16_t, 128> shf = (e128 & 7) * 2;

#pragma unroll 1
        for (int t0 = 0; t0 < nt; t0 += 16 * TT) {
            const int tc = (nt - t0) < 16 * TT ? (nt - t0) : 16 * TT;
            simd<uint32_t, 16 * TT> xoff;
#pragma unroll
            for (int tt = 0; tt < TT; ++tt) {
                int last = tc - 1 - tt * 16;
                last = last < 0 ? 0 : last;
                simd<uint32_t, 16> mm = m16;
                mm.merge(simd<uint32_t, 16>((uint32_t)last), m16 > (uint32_t)last);
                xoff.template select<16, 1>(tt * 16) = ((uint32_t)(off + t0 + tt * 16) + mm) * x_pitch;
            }
            simd<float, 128 * TT> acc(0.0f);
#pragma unroll 1
            for (int b = 0; b < nb; ++b) {
                const uint32_t boff = (uint32_t)b * Q2_0_BLOCK_BYTES;
                simd<uint16_t, 8 * Q2D_PW> bw;
#pragma unroll
                for (int j = 0; j < 8 * Q2D_PW / 32; ++j) {
                    simd<uint32_t, 32> i(32 * j, 1);
                    simd<uint32_t, 32> r = i / Q2D_PW;
                    simd<uint32_t, 32> wi = i - r * Q2D_PW;
                    wi.merge(simd<uint32_t, 32>(8), wi > 8);
                    bw.template select<32, 1>(32 * j) =
                        gather<uint16_t, 32>(wbase, r * row_bytes + wi * 2u + boff);
                }
                simd<uint16_t, 8> dbits = bw.template select<8, Q2D_PW>(0);
                simd<sycl::half, 8> dh = dbits.template bit_cast_view<sycl::half>();
                simd<float, 8> d8 = dh;
                simd<float, 128> d128 = d8.template replicate_vs_w_hs<8, 1, 16, 0>(0);
                simd<float, 128 * TT> blk(0.0f);
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    // elements 16s .. 16s+15 of each row = qs words 2s, 2s+1 (block words 1+2s, 2+2s)
                    simd<uint16_t, 16> ws = bw.template replicate_vs_w_hs<8, Q2D_PW, 2, 1>(1 + 2 * s);
                    simd<uint16_t, 128> wx = ws.template replicate_vs_w_hs<16, 1, 8, 0>(0);
                    simd<uint16_t, 128> code = (wx >> shf) & 3;
                    simd<float, 128> cv = simd<float, 128>(code) - 1.0f;          // exact in bf16
                    simd<uint32_t, 128> cu = cv.template bit_cast_view<uint32_t>();
                    simd<uint16_t, 128> ab = convert<uint16_t>(cu >> 16);
                    simd<q2_bf16, 128> a_t = ab.template bit_cast_view<q2_bf16>();
                    const uint32_t kb = (uint32_t)(b * QK2_0 + s * 16) * 2u;
#pragma unroll
                    for (int tt = 0; tt < TT; ++tt) {
                        if (tt * 16 < tc) {
                            simd<uint32_t, 128> raw = q2x::lsc_gather<uint32_t, 8, q2x::lsc_data_size::u32,
                                q2x::cache_hint::cached, q2x::cache_hint::cached, 16, uint32_t>(
                                (const uint32_t*)in, xoff.template select<16, 1>(tt * 16) + kb);
                            simd<q2_bf16, 256> b_t = raw.template bit_cast_view<q2_bf16>();
                            blk.template select<128, 1>(tt * 128) =
                                q2xmx::dpas<8, 8, float, float, q2_bf16, q2_bf16>(
                                    simd<float, 128>(blk.template select<128, 1>(tt * 128)), b_t, a_t);
                        }
                    }
                }
#pragma unroll
                for (int tt = 0; tt < TT; ++tt) {
                    if (tt * 16 < tc)
                        acc.template select<128, 1>(tt * 128) += blk.template select<128, 1>(tt * 128) * d128;
                }
            }
            // acc[n * 16 + m] = C[token m, row n0 + n]
#pragma unroll
            for (int tt = 0; tt < TT; ++tt) {
#pragma unroll
                for (int m = 0; m < 16; ++m) {
                    if (tt * 16 + m < tc) {
                        const int orow = out_idx[off + t0 + tt * 16 + m];
                        block_store<float, 8>(out + (size_t)orow * nrows + n0,
                                              simd<float, 8>(acc.template select<8, 16>(tt * 128 + m)));
                    }
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------
// KD-12 (task 11-10-qwen38-flash-next-iq2xs-s1-perf, kd/KD-12-design.md): row-tiled scattered
// down matvec, selected inside laiath_esimd_dequant_matvec_q2_0_scattered_m when nrows % 8 == 0
// (same contract). One thread = R (=8) consecutive output rows of ONE slot over all blocks.
// Per 64-element block the 8 rows' 18 bytes are gathered as u16 words (every read inside the
// block, KD-6 Q2D_PW layout); codes become fp32 directly and
//   W[n] . x = sum_b d_nb * (sum_j code_j x_j - sum_j x_j)
// so the (code - 1) offset costs one 8-lane FMA per block (sum x is shared by the 8 rows). The
// next block's words and x are loaded before the current block is computed (software pipeline:
// two blocks of loads in flight per thread). fp32, fixed order, no SLM, no atomics.
// ---------------------------------------------------------------------------
template <int R>
struct Q2_0ScatteredRowTileKernel {
    static_assert(R == 8, "Q2_0ScatteredRowTileKernel: R (rows per thread) must be the 8-row word-gather tile");
    const void* const* w_ptrs;
    const float* input_base;    // slot s at input_base + s * ncols
    float* output_base;         // slot s at output_base + s * nrows
    int nrows, ncols, rg;       // rg = nrows / R

    static ESIMD_INLINE simd<uint16_t, R * Q2D_PW> load_words(const uint16_t* wbase, uint32_t row_bytes,
                                                              uint32_t boff) {
        simd<uint16_t, R * Q2D_PW> bw;
#pragma unroll
        for (int j = 0; j < R * Q2D_PW / 32; ++j) {
            simd<uint32_t, 32> i(32 * j, 1);
            simd<uint32_t, 32> r = i / Q2D_PW;
            simd<uint32_t, 32> wi = i - r * Q2D_PW;
            wi.merge(simd<uint32_t, 32>(8), wi > 8);    // pad words re-read word 8 of the block
            bw.template select<32, 1>(32 * j) = gather<uint16_t, 32>(wbase, r * row_bytes + wi * 2u + boff);
        }
        return bw;
    }

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        const int gid = (int)item.get_global_id(0);
        const int slot = gid / rg;
        const int n0 = (gid - slot * rg) * R;
        float* out = output_base + (size_t)slot * nrows + n0;
        const uint8_t* w = (const uint8_t*)w_ptrs[slot];
        if (w == nullptr) {                     // no SLM / barrier in this kernel: return is safe
            block_store<float, R>(out, simd<float, R>(0.0f));
            return;
        }
        const int nb = ncols / QK2_0;
        const uint32_t row_bytes = (uint32_t)nb * Q2_0_BLOCK_BYTES;
        const uint16_t* wbase = (const uint16_t*)(w + (size_t)n0 * row_bytes);
        const float* x = input_base + (size_t)slot * ncols;
        simd<uint16_t, 128> e128(0, 1);
        const simd<uint16_t, 128> shf = (e128 & 7) * 2;

        simd<float, 128> acc(0.0f);             // acc[r*16 + e]
        simd<float, R> dsx(0.0f);               // sum_b d_rb * sum(x_b)
        simd<uint16_t, R * Q2D_PW> bw = load_words(wbase, row_bytes, 0);
        simd<float, QK2_0> xb = block_load<float, QK2_0>(x);
#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const int bn = (b + 1 < nb) ? b + 1 : b;   // last iteration re-reads its own block
            simd<uint16_t, R * Q2D_PW> bwn = load_words(wbase, row_bytes, (uint32_t)bn * Q2_0_BLOCK_BYTES);
            simd<float, QK2_0> xn = block_load<float, QK2_0>(x + (size_t)bn * QK2_0);

            simd<uint16_t, R> dbits = bw.template select<R, Q2D_PW>(0);
            simd<sycl::half, R> dh = dbits.template bit_cast_view<sycl::half>();
            simd<float, R> d8 = dh;
            simd<float, 128> blk;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                // elements 16s .. 16s+15 of each row = qs words 2s, 2s+1 (block words 1+2s, 2+2s)
                simd<uint16_t, 16> ws = bw.template replicate_vs_w_hs<R, Q2D_PW, 2, 1>(1 + 2 * s);
                simd<uint16_t, 128> wx = ws.template replicate_vs_w_hs<16, 1, 8, 0>(0);
                simd<uint16_t, 128> code = (wx >> shf) & 3;
                simd<float, 128> cf = code;
                simd<float, 128> xr = simd<float, 16>(xb.template select<16, 1>(16 * s)).template replicate<R>();
                if (s == 0) blk = cf * xr;
                else        blk += cf * xr;
            }
            acc += blk * d8.template replicate_vs_w_hs<R, 1, 16, 0>(0);
            simd<float, 32> h1 = xb.template select<32, 1>(0) + xb.template select<32, 1>(32);
            simd<float, 16> h2 = h1.template select<16, 1>(0) + h1.template select<16, 1>(16);
            simd<float, 8> h3 = h2.template select<8, 1>(0) + h2.template select<8, 1>(8);
            simd<float, 4> h4 = h3.template select<4, 1>(0) + h3.template select<4, 1>(4);
            simd<float, 2> h5 = h4.template select<2, 1>(0) + h4.template select<2, 1>(2);
            const float sx = (float)h5[0] + (float)h5[1];
            dsx += d8 * sx;
            bw = bwn;
            xb = xn;
        }
        simd<float, 64> s1 = acc.template select<64, 2>(0) + acc.template select<64, 2>(1);
        simd<float, 32> s2 = s1.template select<32, 2>(0) + s1.template select<32, 2>(1);
        simd<float, 16> s3 = s2.template select<16, 2>(0) + s2.template select<16, 2>(1);
        simd<float, R> rs = s3.template select<R, 2>(0) + s3.template select<R, 2>(1);
        block_store<float, R>(out, rs - dsx);
    }
};

// ---------------------------------------------------------------------------
// KD1 (task 12-11-qwen38-flash-iq2-mtp, scope/kd1-head-moe.md): row-tiled grouped gate/up +
// SwiGLU for Q2_0 experts (the qwen4exp MTP head's Strata-packed fused gate_up, 640 x 2560 per
// half). Imitates Q2_0ScatteredRowTileKernel<8> (same 8-row u16 word gather `load_words`, same
// per-block decomposition W[n] . x = sum_b d_nb * (sum_j code_j x_j - sum_j x_j), same fixed
// reduction order, same one-block software pipeline) for TWO matrices (gate, up) sharing the
// token's x, and the IQ grouped chunk contract {slot, x_row, out_row, nt}:
//   output[(out_row + t) * nrows + n] = silu(Wg[slot][n] . x[x_row + t]) * (Wu[slot][n] . x[x_row + t])
// One thread = 8 consecutive rows of ONE chunk, all blocks, every token t < nt of the chunk in
// turn; each token's result depends only on that token's x (no cross-token reduction), so a row
// is bit-identical whatever m / nt / chunk order the caller uses. fp32, no SLM, no barrier, no
// atomics (a null gate or up pointer writes +0 rows and returns: safe without barriers).
// ---------------------------------------------------------------------------
template <int R>
struct Q2_0GateUpRowTileKernel {
    static_assert(R == 8, "Q2_0GateUpRowTileKernel: R (rows per thread) must be the 8-row word-gather tile");
    const void* const* gate_ptrs;
    const void* const* up_ptrs;
    const int* chunks;          // n_chunks x {slot, x_row, out_row, nt}
    const float* input;         // [*, ncols] f32
    float* output;              // [*, nrows] f32
    int nrows, ncols, rg;       // rg = nrows / R

    // acc[r*16 + e] += d_r * sum_s code_r(16s+e) * x(16s+e) for one block's words bw and x block xb.
    static ESIMD_INLINE void block_acc(simd<float, 128>& acc, simd<float, R>& dsx,
                                       simd<uint16_t, R * Q2D_PW> bw, simd<float, QK2_0> xb,
                                       simd<uint16_t, 128> shf, float sx) {
        simd<uint16_t, R> dbits = bw.template select<R, Q2D_PW>(0);
        simd<sycl::half, R> dh = dbits.template bit_cast_view<sycl::half>();
        simd<float, R> d8 = dh;
        simd<float, 128> blk;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            simd<uint16_t, 16> ws = bw.template replicate_vs_w_hs<R, Q2D_PW, 2, 1>(1 + 2 * s);
            simd<uint16_t, 128> wx = ws.template replicate_vs_w_hs<16, 1, 8, 0>(0);
            simd<uint16_t, 128> code = (wx >> shf) & 3;
            simd<float, 128> cf = code;
            simd<float, 128> xr = simd<float, 16>(xb.template select<16, 1>(16 * s)).template replicate<R>();
            if (s == 0) blk = cf * xr;
            else        blk += cf * xr;
        }
        acc += blk * d8.template replicate_vs_w_hs<R, 1, 16, 0>(0);
        dsx += d8 * sx;
    }

    static ESIMD_INLINE float block_sum(simd<float, QK2_0> xb) {
        simd<float, 32> h1 = xb.template select<32, 1>(0) + xb.template select<32, 1>(32);
        simd<float, 16> h2 = h1.template select<16, 1>(0) + h1.template select<16, 1>(16);
        simd<float, 8> h3 = h2.template select<8, 1>(0) + h2.template select<8, 1>(8);
        simd<float, 4> h4 = h3.template select<4, 1>(0) + h3.template select<4, 1>(4);
        simd<float, 2> h5 = h4.template select<2, 1>(0) + h4.template select<2, 1>(2);
        return (float)h5[0] + (float)h5[1];
    }

    static ESIMD_INLINE simd<float, R> row_sums(simd<float, 128> acc) {
        simd<float, 64> s1 = acc.template select<64, 2>(0) + acc.template select<64, 2>(1);
        simd<float, 32> s2 = s1.template select<32, 2>(0) + s1.template select<32, 2>(1);
        simd<float, 16> s3 = s2.template select<16, 2>(0) + s2.template select<16, 2>(1);
        return s3.template select<R, 2>(0) + s3.template select<R, 2>(1);
    }

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        const int gid = (int)item.get_global_id(0);
        const int ci = gid / rg;
        const int n0 = (gid - ci * rg) * R;
        const int slot = chunks[4 * ci + 0];
        const int x_row = chunks[4 * ci + 1];
        const int out_row = chunks[4 * ci + 2];
        const int nt = chunks[4 * ci + 3];
        if (nt <= 0) return;
        const uint8_t* gw = (const uint8_t*)gate_ptrs[slot];
        const uint8_t* uw = (const uint8_t*)up_ptrs[slot];
        if (gw == nullptr || uw == nullptr) {   // no SLM / barrier in this kernel: return is safe
#pragma unroll 1
            for (int t = 0; t < nt; ++t)
                block_store<float, R>(output + (size_t)(out_row + t) * nrows + n0, simd<float, R>(0.0f));
            return;
        }
        const int nb = ncols / QK2_0;
        const uint32_t row_bytes = (uint32_t)nb * Q2_0_BLOCK_BYTES;
        const uint16_t* gbase = (const uint16_t*)(gw + (size_t)n0 * row_bytes);
        const uint16_t* ubase = (const uint16_t*)(uw + (size_t)n0 * row_bytes);
        simd<uint16_t, 128> e128(0, 1);
        const simd<uint16_t, 128> shf = (e128 & 7) * 2;

#pragma unroll 1
        for (int t = 0; t < nt; ++t) {
            const float* x = input + (size_t)(x_row + t) * ncols;
            simd<float, 128> ag(0.0f), au(0.0f);
            simd<float, R> dg(0.0f), du(0.0f);
            simd<uint16_t, R * Q2D_PW> bg = Q2_0ScatteredRowTileKernel<R>::load_words(gbase, row_bytes, 0);
            simd<uint16_t, R * Q2D_PW> bu = Q2_0ScatteredRowTileKernel<R>::load_words(ubase, row_bytes, 0);
            simd<float, QK2_0> xb = block_load<float, QK2_0>(x);
#pragma unroll 1
            for (int b = 0; b < nb; ++b) {
                const int bn = (b + 1 < nb) ? b + 1 : b;   // last iteration re-reads its own block
                const uint32_t boffn = (uint32_t)bn * Q2_0_BLOCK_BYTES;
                simd<uint16_t, R * Q2D_PW> bgn = Q2_0ScatteredRowTileKernel<R>::load_words(gbase, row_bytes, boffn);
                simd<uint16_t, R * Q2D_PW> bun = Q2_0ScatteredRowTileKernel<R>::load_words(ubase, row_bytes, boffn);
                simd<float, QK2_0> xn = block_load<float, QK2_0>(x + (size_t)bn * QK2_0);
                const float sx = block_sum(xb);
                block_acc(ag, dg, bg, xb, shf, sx);
                block_acc(au, du, bu, xb, shf, sx);
                bg = bgn;
                bu = bun;
                xb = xn;
            }
            simd<float, R> g = row_sums(ag) - dg;
            simd<float, R> u = row_sums(au) - du;
            simd<float, R> h = g / (1.0f + sycl::ext::intel::esimd::exp(-g)) * u;
            block_store<float, R>(output + (size_t)(out_row + t) * nrows + n0, h);
        }
    }
};

// ---------------------------------------------------------------------------
// QD2 (task 12-11-qwen38-flash-iq2-mtp, perf round, hotspot Q2_0ScatteredRowTileKernel): MoE
// down over scattered slots with outputs BIT-EQUAL to Q2_0ScatteredRowTileKernel<8>, for the
// down shape ncols = 640 (NB = 10 blocks per row; nrows % 8 == 0).
//
// Value of output (slot q, row n), fixed by KD-12 and replayed here operation for operation:
// per block b (ascending), lane e of row n: blk = cf_s0 * x(e) then blk += cf_s * x(16s + e) for
// s = 1..3 (cf = 2-bit code as fp32), acc += blk * d_nb, dsx += d_nb * sum_tree(x_b); at the end
// the per-row lane tree (pairs of adjacent lanes, 16 -> 1) minus dsx. Every one of those
// operations is per row and per lane, so the R rows a thread holds (R = 8 as KD-12, or R = 4)
// do not change a row's value; IGC's fp-contract choice for the same source expressions is the
// guard (gpu_q38_qd2_down_router_test.rs proves QD2 == KD-12 bit-exact on this build; re-run it
// after an IGC / compiler-flag change).
// What changes (the cost, not the arithmetic):
//   - the thread's whole weight region (R consecutive rows x 10 blocks = R * 180 contiguous
//     bytes; 180 = 4 * 45 so the region is 4-byte aligned whenever the slot base is) is read
//     with R * 45 / 64-dword LSC block loads issued at once, instead of 3 u16 gathers of 32 per
//     block; a slot base that is only 2-byte aligned takes u16 gathers of the same image;
//   - cross-slot dedup (verify rows, `dedup` != 0): the work-groups of the LOWEST slot holding a
//     weight pointer take every slot with that pointer (each with its own input and output row),
//     the others exit after one pointer scan (their weight loads are L2 hits of the owner's
//     expert). The weights are read once and stay in registers; each slot's value is the
//     single-slot computation above. Null slots never group (write +0).
//   - the 2-bit codes are masked in place and x pre-scaled by 4^-k (one_slot comment: exact).
// Measured (gpu_q38_qd2_down_router_test.rs qd2_rt2_bench, B70 card2): the kernel is not load
// bound; QD2 is ~+8% at verify m = 3 with 24 distinct experts and ~-7% with none shared.
// fp32, fixed order, no SLM, no barrier, no atomics (every early return is barrier-free).
// ---------------------------------------------------------------------------
constexpr int QD2_NB = 10;    // 64-element blocks per row (ncols = 640, the qwen4exp down shape)

// N dwords at a 4-byte aligned p as power-of-two LSC block loads (<= 64 dwords each), written to
// dst[off, off + N) (dst: a dword view of the thread's weight image).
template <int N, class D>
ESIMD_INLINE void qd2_load_dw(D&& dst, int off, const uint32_t* p) {
    constexpr int P = (N >= 64) ? 64 : (N >= 32) ? 32 : (N >= 16) ? 16 : (N >= 8) ? 8 : (N >= 4) ? 4 : (N >= 2) ? 2 : 1;
    dst.template select<P, 1>(off) = block_load<uint32_t, P>(p, properties{alignment<4>});
    if constexpr (N > P) qd2_load_dw<N - P>(dst, off + P, p + P);
}

// N u16 words at a 2-byte aligned p as u16 gathers of 32 / 16 / 8 lanes.
template <int N>
ESIMD_INLINE void qd2_gather_w(simd<uint16_t, N>& dst, const uint16_t* p) {
    constexpr int P = (N >= 32) ? 32 : (N >= 16) ? 16 : 8;
    static_assert(N % 8 == 0, "qd2_gather_w: N must be a multiple of 8");
    simd<uint32_t, P> off(0, 2);
    dst.template select<P, 1>(0) = gather<uint16_t, P>(p, off);
    if constexpr (N > P) {
        simd<uint16_t, N - P> rest;
        qd2_gather_w<N - P>(rest, p + P);
        dst.template select<N - P, 1>(P) = rest;
    }
}

template <int R, int NB>
struct Q2_0DownQd2Kernel {
    static_assert(R == 4 || R == 8, "Q2_0DownQd2Kernel: R (rows per thread) must be 4 or 8");
    static_assert(NB == QD2_NB, "Q2_0DownQd2Kernel: NB (64-element blocks per row) must be 10 (ffn 640)");
    static constexpr int WPR = NB * 9;       // u16 words per row (block = 9 words)
    static constexpr int NW = R * WPR;       // u16 words per thread (R * 90)
    static constexpr int NDW = NW / 2;       // dwords per thread (R * 45)
    static constexpr int L = R * 16;         // accumulator lanes: acc[r * 16 + e]
    static constexpr int NC = NB * QK2_0;    // ncols
    const void* const* w_ptrs;
    const float* input_base;    // slot s at input_base + s * ncols
    float* output_base;         // slot s at output_base + s * nrows
    int nrows, rg, n_slots, dedup;   // rg = nrows / R

    // One slot's R output rows from the register weight image W (KD-12's operations, in order).
    // Cheaper exact form of KD-12's cf * x (the ALU is the limit: KD-12 is ~175 instructions per
    // block): lane e holds code c at bits 2k of its word (k = e & 7); KD-12 shifts it down,
    // masks and converts (cf = c). QD2 masks in place, cf' = float(word & (3 << 2k)) = c * 4^k
    // (exact, < 2^16), and pre-scales x once per block for all R rows, x' = x * 4^-k (exact power-
    // of-two scaling). cf' * x' is the same real number as c * x, so the rounded product and every
    // mad on it are bit-identical (barring x' subnormal, |x| < 2^-112, which a down input never is
    // in practice; the oracle and bit-equality tests run real-magnitude inputs).
    static ESIMD_INLINE void one_slot(simd<uint16_t, NW>& W, const float* x, float* out) {
        simd<uint32_t, L> el(0, 1);
        const simd<uint32_t, L> msk = simd<uint32_t, L>(3u) << ((el & 7u) * 2u);
        simd<uint32_t, 16> e16(0, 1);
        simd<uint32_t, 16> xsc_bits = (127u - 2u * (e16 & 7u)) << 23;
        const simd<float, 16> xsc = xsc_bits.template bit_cast_view<float>();   // 4^-(e & 7)
        simd<float, L> acc(0.0f);
        simd<float, R> dsx(0.0f);
        // The slot's whole input row (640 floats) is loaded up front: no load wait inside the loop.
        simd<float, NC> xall;
#pragma unroll
        for (int b = 0; b < NB; ++b)
            xall.template select<QK2_0, 1>(b * QK2_0) = block_load<float, QK2_0>(x + b * QK2_0);
#pragma unroll 1
        for (int b = 0; b < NB; ++b) {
            simd<float, QK2_0> xb = xall.template select<QK2_0, 1>(b * QK2_0);
            // Block b's 9 words of each of the R rows (KD-12's per-block word image, stride 9).
            simd<uint16_t, R * 9> bw = W.template replicate_vs_w_hs<R, WPR, 9, 1>((uint16_t)(b * 9));
            simd<uint16_t, R> dbits = bw.template select<R, 9>(0);
            simd<sycl::half, R> dh = dbits.template bit_cast_view<sycl::half>();
            simd<float, R> d8 = dh;
            simd<float, L> blk;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                // elements 16s .. 16s+15 of each row = qs words 2s, 2s+1 (block words 1+2s, 2+2s)
                simd<uint16_t, 2 * R> ws = bw.template replicate_vs_w_hs<R, 9, 2, 1>(1 + 2 * s);
                simd<uint32_t, L> wx = ws.template replicate_vs_w_hs<2 * R, 1, 8, 0>(0);
                simd<float, L> cf = wx & msk;                                    // c * 4^k
                simd<float, 16> xs = xb.template select<16, 1>(16 * s) * xsc;    // x * 4^-k
                simd<float, L> xr = xs.template replicate<R>();
                if (s == 0) blk = cf * xr;
                else        blk += cf * xr;
            }
            acc += blk * d8.template replicate_vs_w_hs<R, 1, 16, 0>(0);
            simd<float, 32> h1 = xb.template select<32, 1>(0) + xb.template select<32, 1>(32);
            simd<float, 16> h2 = h1.template select<16, 1>(0) + h1.template select<16, 1>(16);
            simd<float, 8> h3 = h2.template select<8, 1>(0) + h2.template select<8, 1>(8);
            simd<float, 4> h4 = h3.template select<4, 1>(0) + h3.template select<4, 1>(4);
            simd<float, 2> h5 = h4.template select<2, 1>(0) + h4.template select<2, 1>(2);
            const float sx = (float)h5[0] + (float)h5[1];
            dsx += d8 * sx;
        }
        simd<float, L / 2> s1 = acc.template select<L / 2, 2>(0) + acc.template select<L / 2, 2>(1);
        simd<float, L / 4> s2 = s1.template select<L / 4, 2>(0) + s1.template select<L / 4, 2>(1);
        simd<float, L / 8> s3 = s2.template select<L / 8, 2>(0) + s2.template select<L / 8, 2>(1);
        simd<float, R> rs = s3.template select<R, 2>(0) + s3.template select<R, 2>(1);
        block_store<float, R>(out, rs - dsx);
    }

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        const int gid = (int)item.get_global_id(0);
        const int slot = gid / rg;
        const int n0 = (gid - slot * rg) * R;
        const uint8_t* w = (const uint8_t*)w_ptrs[slot];
        if (w == nullptr) {                     // no SLM / barrier in this kernel: return is safe
            block_store<float, R>(output_base + (size_t)slot * nrows + n0, simd<float, R>(0.0f));
            return;
        }
        // Weight loads first (in flight while the dedup scan below waits on its pointer gathers).
        const uint8_t* wbase = w + (size_t)n0 * (size_t)(NB * Q2_0_BLOCK_BYTES);
        simd<uint16_t, NW> W;
        if ((((uintptr_t)wbase) & 3u) == 0) {
            qd2_load_dw<NDW>(W.template bit_cast_view<uint32_t>(), 0, (const uint32_t*)wbase);
        } else {
            qd2_gather_w<NW>(W, (const uint16_t*)wbase);
        }
        // Dedup scan, one pass over the (<= 64, host-checked) slot pointers: a lower slot with the
        // same weights owns this one (exit: its reads were L2 hits of the owner's expert); the
        // higher ones are this thread's followers (bit q of `follow`).
        uint64_t follow = 0;
        if (dedup) {
            const uint64_t wp = (uint64_t)w;
            const uint64_t* pa = (const uint64_t*)w_ptrs;
            simd<uint32_t, 16> lane16(0, 1);
            bool lower = false;
#pragma unroll 1
            for (int q0 = 0; q0 < n_slots; q0 += 16) {
                simd<uint32_t, 16> qi = lane16 + (uint32_t)q0;
                simd_mask<16> in = qi < (uint32_t)n_slots;
                qi.merge(simd<uint32_t, 16>((uint32_t)slot), !in);
                simd<uint64_t, 16> g = gather<uint64_t, 16>(pa, qi * 8u);
                simd_mask<16> eq = (g == wp) & in;
                const uint64_t bits = (uint64_t)pack_mask(eq) << q0;
                const uint64_t below = (slot >= 64) ? ~0ull : ((1ull << slot) - 1ull);
                lower = lower || (bits & below) != 0;
                follow |= bits & ~below & ~(1ull << slot);
            }
            if (lower) return;   // no SLM / barrier in this kernel: return is safe
        }
        one_slot(W, input_base + (size_t)slot * NC, output_base + (size_t)slot * nrows + n0);
#pragma unroll 1
        while (follow != 0ull) {
            const uint32_t lo = (uint32_t)(follow & 0xFFFFFFFFull);
            const int q = (lo != 0u) ? (int)fbl(lo) : 32 + (int)fbl((uint32_t)(follow >> 32));
            one_slot(W, input_base + (size_t)q * NC, output_base + (size_t)q * nrows + n0);
            follow &= follow - 1ull;
        }
    }
};

// ---------------------------------------------------------------------------
// QD3 (task 12-11-qwen38-flash-iq2-mtp, t656, perf/T656-expert-kernel-design.md): MoE down over
// scattered verify slots with outputs BIT-EQUAL to Q2_0ScatteredRowTileKernel<8> (KD-12), ncols = 640.
// QD2's register weight image + cross-slot dedup (the lowest slot holding a weight pointer serves
// every slot with that pointer; the others exit after one pointer scan), plus SHARED DECODE: per
// 64-element block the codes cf' = float(word & (3 << 2k)) (QD2's exact masked form) are formed once
// per expert block and reused by up to SM slots of the group; each slot keeps QD2::one_slot's
// operations in order (blk = cf'*x' (s = 0), blk += cf'*x' (s = 1..3), acc += blk * d, dsx += d * sum_tree(x),
// lane tree minus dsx), so every slot's value is QD2's == KD-12's. Groups of any size are walked in
// passes of SM slots (no cap). A missed (host-resident) expert is read once per launch, not once per
// slot. Measured (t656 bench, B70 card2, U = 27 of 40 slots): 49.7 us vs KD-12 58.6 us, ndiff 0.
// fp32, fixed order, no SLM, no barrier, no atomics (every early return is barrier-free).
// ---------------------------------------------------------------------------
template <int R, int NB, int SM>
struct Q2_0DownQd3Kernel {
    static_assert(R == 8, "Q2_0DownQd3Kernel: R (rows per thread) must be 8 (the measured QD3 tile)");
    static_assert(NB == QD2_NB, "Q2_0DownQd3Kernel: NB (64-element blocks per row) must be 10 (ffn 640)");
    static_assert(SM == 2 || SM == 4, "Q2_0DownQd3Kernel: SM (slots per shared-decode pass) must be 2 or 4");
    static constexpr int WPR = NB * 9;
    static constexpr int NW = R * WPR;
    static constexpr int NDW = NW / 2;
    static constexpr int L = R * 16;
    static constexpr int NC = NB * QK2_0;
    const void* const* w_ptrs;
    const float* input_base;    // slot s at input_base + s * ncols
    float* output_base;         // slot s at output_base + s * nrows
    int nrows, rg, n_slots;     // rg = nrows / R; n_slots <= 64 (host-checked)

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        const int gid = (int)item.get_global_id(0);
        const int slot = gid / rg;
        const int n0 = (gid - slot * rg) * R;
        const uint8_t* w = (const uint8_t*)w_ptrs[slot];
        if (w == nullptr) {                     // null slots never group; no SLM / barrier: safe
            block_store<float, R>(output_base + (size_t)slot * nrows + n0, simd<float, R>(0.0f));
            return;
        }
        const uint8_t* wbase = w + (size_t)n0 * (size_t)(NB * Q2_0_BLOCK_BYTES);
        simd<uint16_t, NW> W;
        if ((((uintptr_t)wbase) & 3u) == 0) {
            qd2_load_dw<NDW>(W.template bit_cast_view<uint32_t>(), 0, (const uint32_t*)wbase);
        } else {
            qd2_gather_w<NW>(W, (const uint16_t*)wbase);
        }
        // Dedup scan (QD2's): bit q of `grp` = slot q holds this weight pointer; a lower one owns it.
        uint64_t grp = 0;
        {
            const uint64_t wp = (uint64_t)w;
            const uint64_t* pa = (const uint64_t*)w_ptrs;
            simd<uint32_t, 16> lane16(0, 1);
            bool lower = false;
#pragma unroll 1
            for (int q0 = 0; q0 < n_slots; q0 += 16) {
                simd<uint32_t, 16> qi = lane16 + (uint32_t)q0;
                simd_mask<16> in = qi < (uint32_t)n_slots;
                qi.merge(simd<uint32_t, 16>((uint32_t)slot), !in);
                simd<uint64_t, 16> g = gather<uint64_t, 16>(pa, qi * 8u);
                simd_mask<16> eq = (g == wp) & in;
                const uint64_t bits = (uint64_t)pack_mask(eq) << q0;
                const uint64_t below = (slot >= 64) ? ~0ull : ((1ull << slot) - 1ull);
                lower = lower || (bits & below) != 0;
                grp |= bits & ~below;
            }
            if (lower) return;   // no SLM / barrier in this kernel: return is safe
            grp |= 1ull << slot;
        }
        simd<uint32_t, L> el(0, 1);
        const simd<uint32_t, L> msk = simd<uint32_t, L>(3u) << ((el & 7u) * 2u);
        simd<uint32_t, 16> e16(0, 1);
        simd<uint32_t, 16> xsc_bits = (127u - 2u * (e16 & 7u)) << 23;
        const simd<float, 16> xsc = xsc_bits.template bit_cast_view<float>();   // 4^-(e & 7)
#pragma unroll 1
        while (grp != 0ull) {
            // Next pass: up to SM slots of the group, ascending.
            simd<int, SM> sl(0);
            int sc = 0;
#pragma unroll
            for (int q = 0; q < SM; ++q) {
                if (grp != 0ull) {
                    const uint32_t lo = (uint32_t)(grp & 0xFFFFFFFFull);
                    const int qq = (lo != 0u) ? (int)fbl(lo) : 32 + (int)fbl((uint32_t)(grp >> 32));
                    sl.template select<1, 1>(q) = qq;
                    ++sc;
                    grp &= grp - 1ull;
                }
            }
            simd<float, SM * L> acc(0.0f);
            simd<float, SM * R> dsx(0.0f);
#pragma unroll 1
            for (int b = 0; b < NB; ++b) {
                simd<uint16_t, R * 9> bw = W.template replicate_vs_w_hs<R, WPR, 9, 1>((uint16_t)(b * 9));
                simd<uint16_t, R> dbits = bw.template select<R, 9>(0);
                simd<sycl::half, R> dh = dbits.template bit_cast_view<sycl::half>();
                simd<float, R> d8 = dh;
                simd<float, 4 * L> cfa;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    simd<uint16_t, 2 * R> ws = bw.template replicate_vs_w_hs<R, 9, 2, 1>(1 + 2 * s);
                    simd<uint32_t, L> wx = ws.template replicate_vs_w_hs<2 * R, 1, 8, 0>(0);
                    simd<float, L> cf = wx & msk;                                    // c * 4^k
                    cfa.template select<L, 1>(s * L) = cf;
                }
                simd<float, L> d8r = d8.template replicate_vs_w_hs<R, 1, 16, 0>(0);
#pragma unroll
                for (int q = 0; q < SM; ++q) {
                    if (q < sc) {
                        const float* x = input_base + (size_t)sl[q] * NC;
                        simd<float, QK2_0> xb = block_load<float, QK2_0>(x + b * QK2_0);
                        simd<float, L> blk;
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            simd<float, 16> xs = xb.template select<16, 1>(16 * s) * xsc;    // x * 4^-k
                            simd<float, L> xr = xs.template replicate<R>();
                            simd<float, L> cf = cfa.template select<L, 1>(s * L);
                            if (s == 0) blk = cf * xr;
                            else        blk += cf * xr;
                        }
                        simd<float, L> a = acc.template select<L, 1>(q * L);
                        a += blk * d8r;
                        acc.template select<L, 1>(q * L) = a;
                        simd<float, 32> h1 = xb.template select<32, 1>(0) + xb.template select<32, 1>(32);
                        simd<float, 16> h2 = h1.template select<16, 1>(0) + h1.template select<16, 1>(16);
                        simd<float, 8> h3 = h2.template select<8, 1>(0) + h2.template select<8, 1>(8);
                        simd<float, 4> h4 = h3.template select<4, 1>(0) + h3.template select<4, 1>(4);
                        simd<float, 2> h5 = h4.template select<2, 1>(0) + h4.template select<2, 1>(2);
                        const float sx = (float)h5[0] + (float)h5[1];
                        simd<float, R> ds = dsx.template select<R, 1>(q * R);
                        ds += d8 * sx;
                        dsx.template select<R, 1>(q * R) = ds;
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < SM; ++q) {
                if (q < sc) {
                    simd<float, L> a = acc.template select<L, 1>(q * L);
                    simd<float, L / 2> s1 = a.template select<L / 2, 2>(0) + a.template select<L / 2, 2>(1);
                    simd<float, L / 4> s2 = s1.template select<L / 4, 2>(0) + s1.template select<L / 4, 2>(1);
                    simd<float, L / 8> s3 = s2.template select<L / 8, 2>(0) + s2.template select<L / 8, 2>(1);
                    simd<float, R> rs = s3.template select<R, 2>(0) + s3.template select<R, 2>(1);
                    simd<float, R> ds = dsx.template select<R, 1>(q * R);
                    block_store<float, R>(output_base + (size_t)sl[q] * nrows + n0, rs - ds);
                }
            }
        }
    }
};

#ifdef LAIATH_Q2_0_NEGCTRL
// Negative-control build (design doc "Verification"): compiling this TU with
// -DLAIATH_Q2_0_NEGCTRL must fail on the ROWS static_assert above (and, KD-6, on TT=3 not
// dividing 4 in Q2_0DownDpasKernel; KD-12, on R=4 not being the 8-row tile; KD1, on R=4 in
// Q2_0GateUpRowTileKernel; QD2, on R=2 (rows) and NB=8 (blocks) in Q2_0DownQd2Kernel; QD3, on
// R=4, NB=8 and SM=3 in Q2_0DownQd3Kernel).
template simd<float, 3 * Q2_0_MT> q2_0_tile<3, Q2_0_MT, false>(
    const uint8_t*, int, int, const void*, int, int);
template struct Q2_0DownDpasKernel<3>;
template struct Q2_0ScatteredRowTileKernel<4>;
template struct Q2_0GateUpRowTileKernel<4>;
template struct Q2_0DownQd2Kernel<2, QD2_NB>;
template struct Q2_0DownQd2Kernel<8, 8>;
template struct Q2_0DownQd3Kernel<4, QD2_NB, 4>;
template struct Q2_0DownQd3Kernel<8, 8, 4>;
template struct Q2_0DownQd3Kernel<8, QD2_NB, 3>;
#endif

} // namespace

// ---------------------------------------------------------------------------
// 1. Decode / dense matvec (QUANT_KERNELS row 42 `matvec`).
//    output[nrows] (f32) = W[nrows, ncols] (Q2_0 AOS) * input[ncols] (f32).
//    Existing entry considered: laiath_esimd_dequant_matvec_q8_0 (32-elem
//    blocks, one row per work-item); see the file header.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q2_0(
    const void* weight, const float* input, float* output,
    int nrows, int ncols)
{
    if (!q2_0_shape_ok(nrows, ncols)) return -4;
    try {
        auto& queue = get_queue();
        const int nb = ncols / QK2_0;
        const int n_items = nrows / Q2_0_ROWS;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(n_items), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int row0 = (int)idx[0] * Q2_0_ROWS;
                simd<float, Q2_0_ROWS> o = q2_0_tile<Q2_0_ROWS, 1, false>(
                    (const uint8_t*)weight, row0, nb, input, ncols, 1);
#pragma unroll
                for (int r = 0; r < Q2_0_ROWS; ++r) output[row0 + r] = o[r];
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q2_0 matvec error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q2_0 matvec error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd q2_0 matvec unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// 2. Batched dense matvec (prefill / verify for ffn_down_shexp).
//    output[m, nrows] (f32) = input[m, ncols] (f32) x W^T.
//    Existing entry considered: quant_matvec_batched's per-token GEMV loop
//    (utils.rs) re-reads W m times; this tiles MT=8 tokens per weight read.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q2_0_m(
    const void* weight, const float* input, float* output,
    int m, int nrows, int ncols)
{
    if (m < 0 || !q2_0_shape_ok(nrows, ncols)) return -4;
    if (m == 0) return 0;
    try {
        auto& queue = get_queue();
        const int nb = ncols / QK2_0;
        const int rg = nrows / Q2_0_ROWS;
        const int tg = (m + Q2_0_MT - 1) / Q2_0_MT;
        const size_t n_items = (size_t)rg * tg;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(n_items), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int tid = (int)idx[0];
                const int row0 = (tid % rg) * Q2_0_ROWS;
                const int t0 = (tid / rg) * Q2_0_MT;
                const int nvalid = (m - t0) < Q2_0_MT ? (m - t0) : Q2_0_MT;
                simd<float, Q2_0_ROWS * Q2_0_MT> o = q2_0_tile<Q2_0_ROWS, Q2_0_MT, false>(
                    (const uint8_t*)weight, row0, nb, input + (size_t)t0 * ncols, ncols, nvalid);
#pragma unroll
                for (int r = 0; r < Q2_0_ROWS; ++r) {
#pragma unroll
                    for (int t = 0; t < Q2_0_MT; ++t) {
                        if (t < nvalid) output[(size_t)(t0 + t) * nrows + row0 + r] = o[r * Q2_0_MT + t];
                    }
                }
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q2_0 matvec_m error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q2_0 matvec_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd q2_0 matvec_m unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// 3. MoE down, scattered slots (decode m=1, MTP verify m>1).
//    slot = tok * n_batch + batch, slot in [0, m * n_batch).
//    W_slot = w_ptrs[slot] (Q2_0 AOS, nrows x ncols); input at
//    input_base + slot*ncols (f32); output at output_base + slot*nrows (f32).
//    A null w_ptrs[slot] writes +0.0 to its nrows outputs and reads neither
//    weight nor input (moe_null_skip_test convention).
//    Existing entry considered:
//    laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch_scattered_m (same
//    slot / output layout, SOA two-plane pointers; Q2_0 has one AOS plane).
//    KD-12 (kd/KD-12-design.md, DA-32): this entry is extended in place, no new
//    symbol: nrows % 8 == 0 runs Q2_0ScatteredRowTileKernel<8> (same contract,
//    incl. the null-slot +0); other shapes, or LAIATH_KD12=0 (read per call), keep the
//    4-row kernel below. A one-shot "KERNEL-TIER" stderr line names the tier taken.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q2_0_scattered_m(
    const void* const* w_ptrs, const float* input_base, float* output_base,
    int nrows, int ncols, int n_batch, int m)
{
    if (n_batch < 0 || m < 0 || !q2_0_shape_ok(nrows, ncols)) return -4;
    if (n_batch == 0 || m == 0) return 0;
    // LAIATH_KD12=0 keeps the 4-row kernel (read per call: one process can compare both,
    // plan §18.17 ULT). One-shot KERNEL-TIER line per outcome = engagement proof.
    const char* kd12_v = std::getenv("LAIATH_KD12");
    const bool kd12_env = !(kd12_v != nullptr && *kd12_v != '\0' && std::atoi(kd12_v) == 0);
    const bool fast = kd12_env && (nrows % 8) == 0;
    // QD2 (task 12-11-qwen38-flash-iq2-mtp perf round): bit-equal to KD-12 at ncols = 640, with
    // cross-slot dedup for verify rows. Default OFF (KD-12; measured slower than KD-12 with RT2 on);
    // LAIATH_QD2=1 opts in (read per call);
    // LAIATH_QD2_R = 4 or 8 rows per thread (launch shape only, outputs identical; default 8).
    const char* qd2_v = std::getenv("LAIATH_QD2");
    const bool qd2 = fast && ncols == QD2_NB * QK2_0 &&
                     (qd2_v != nullptr && *qd2_v != '\0' && std::atoi(qd2_v) != 0);
    // QD3 (t656): bit-equal to KD-12 at ncols = 640 for verify-row calls (cross-slot dedup + shared
    // decode). Default ON for those calls; LAIATH_QD3=0 (read per call) keeps KD-12; an explicit
    // LAIATH_QD2=1 takes precedence (QD2 tests). Decode calls (m == 1, n_batch > 1) stay on KD-12.
    const int n_slots_all = m * n_batch;
    const bool qd3 = fast && !qd2 && ncols == QD2_NB * QK2_0 && (m > 1 || n_batch == 1) && n_slots_all > 1 &&
                     n_slots_all <= 64 && (nrows % 128) == 0 && [] {
                         const char* v = std::getenv("LAIATH_QD3");
                         return !(v != nullptr && *v != '\0' && std::atoi(v) == 0);
                     }();
    static std::once_flag tier_fast, tier_fb;
    if (qd3) {
        static std::once_flag tier_qd3;
        std::call_once(tier_qd3, [] {
            std::fprintf(stderr, "[laiath] KERNEL-TIER op=moe_down_q2_0_scattered tier=fast kernel=qd3_shared\n");
        });
        try {
            auto& queue = get_queue();
            constexpr int R3 = 8, LOCAL3 = 16;   // measured tile: 8 rows / thread, 16 threads / work-group
            const int rg = nrows / R3;           // nrows % 128 == 0 -> LOCAL3 divides rg
            Q2_0DownQd3Kernel<R3, QD2_NB, 4> k{w_ptrs, input_base, output_base, nrows, rg, n_slots_all};
            queue.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)n_slots_all * rg), sycl::range<1>(LOCAL3)), k);
            });
            return 0;
        } catch (const sycl::exception& e) {
            std::fprintf(stderr, "[LAIATH] esimd q2_0 scattered_m qd3 error: %s\n", e.what());
            return -1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[LAIATH] esimd q2_0 scattered_m qd3 error: %s\n", e.what());
            return -2;
        } catch (...) {
            std::fprintf(stderr, "[LAIATH] esimd q2_0 scattered_m qd3 unknown foreign exception\n");
            return -3;
        }
    }
    if (fast && !qd2) {
        std::call_once(tier_fast, [] {
            std::fprintf(stderr, "[laiath] KERNEL-TIER op=moe_down_q2_0_scattered tier=fast kernel=kd12_rowtile\n");
        });
    } else if (!fast) {
        std::call_once(tier_fb, [&] {
            std::fprintf(stderr, "[laiath] KERNEL-TIER op=moe_down_q2_0_scattered tier=fallback reason=%s nrows=%d\n",
                         kd12_env ? "nrows%8" : "LAIATH_KD12=0", nrows);
        });
    }
    try {
        auto& queue = get_queue();
        const int nb = ncols / QK2_0;
        if (qd2) {
            const char* r_v = std::getenv("LAIATH_QD2_R");
            const int R = (r_v != nullptr && std::atoi(r_v) == 4) ? 4 : 8;
            const int n_slots = m * n_batch;
            // Verify rows (one token per slot group, or m > 1) may repeat an expert across slots;
            // a decode call (m == 1, n_batch == k distinct experts) skips the scan.
            const int dedup = ((m > 1 || n_batch == 1) && n_slots > 1 && n_slots <= 64) ? 1 : 0;
            const int rg = nrows / R;
            int local = 32;
            while (rg % local != 0) local >>= 1;
            const size_t n_thr = (size_t)n_slots * rg;
            static std::once_flag tier_qd2;
            std::call_once(tier_qd2, [] {
                std::fprintf(stderr, "[laiath] KERNEL-TIER op=moe_down_q2_0_scattered tier=fast kernel=qd2\n");
            });
            if (R == 4) {
                Q2_0DownQd2Kernel<4, QD2_NB> k{w_ptrs, input_base, output_base, nrows, rg, n_slots, dedup};
                queue.submit([&](sycl::handler& h) {
                    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_thr), sycl::range<1>((size_t)local)), k);
                });
            } else {
                Q2_0DownQd2Kernel<8, QD2_NB> k{w_ptrs, input_base, output_base, nrows, rg, n_slots, dedup};
                queue.submit([&](sycl::handler& h) {
                    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_thr), sycl::range<1>((size_t)local)), k);
                });
            }
            return 0;
        }
        if (fast) {
            const int rg8 = nrows / 8;
            int local = 32;
            while (rg8 % local != 0) local >>= 1;
            const size_t n_thr = (size_t)m * n_batch * rg8;
            Q2_0ScatteredRowTileKernel<8> k{w_ptrs, input_base, output_base, nrows, ncols, rg8};
            queue.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_thr), sycl::range<1>((size_t)local)), k);
            });
            return 0;
        }
        const int rg = nrows / Q2_0_ROWS;
        const size_t n_items = (size_t)m * n_batch * rg;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(n_items), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const size_t tid = idx[0];
                const int slot = (int)(tid / rg);
                const int row0 = (int)(tid % rg) * Q2_0_ROWS;
                float* out = output_base + (size_t)slot * nrows + row0;
                const uint8_t* w = (const uint8_t*)w_ptrs[slot];
                if (w == nullptr) {
#pragma unroll
                    for (int r = 0; r < Q2_0_ROWS; ++r) out[r] = 0.0f;
                    return;
                }
                simd<float, Q2_0_ROWS> o = q2_0_tile<Q2_0_ROWS, 1, false>(
                    w, row0, nb, input_base + (size_t)slot * ncols, ncols, 1);
#pragma unroll
                for (int r = 0; r < Q2_0_ROWS; ++r) out[r] = o[r];
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q2_0 scattered_m error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q2_0 scattered_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd q2_0 scattered_m unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// 4. MoE down, prefill grouped GEMM over expert chunks (bf16 in / bf16 out).
//    chunks[3*c .. 3*c+2] = (eid, t0, nt): rows [t0, t0+nt) of the gathered
//    activation buffer input_bf16[*, ncols] are routed to expert eid; the
//    result rows go to output_bf16[t0 .. t0+nt, nrows].
//    Expert weights: w_ptrs[eid] when w_ptrs != nullptr (offload slot table),
//    else w_base + eid * expert_stride_bytes (resident packed tensor).  A null
//    expert pointer writes +0.0 rows and reads nothing.
//    Any nt >= 1 is handled (the work-item walks MT=8 token tiles); callers
//    may still split at 16 like the other chunked kernels.
//    Existing entry considered: laiath_esimd_dpas_ggemm_q4_0_soa_chunked_lgrf
//    and laiath_esimd_ggemv_q4_k_soa_bf16io_chunked (same chunk triples and
//    bf16 I/O, SOA single-tensor weights, fixed M_TILE=16 per chunk).
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_esimd_ggemm_q2_0_bf16io_chunked(
    const int* chunks, int num_chunks,
    const void* const* w_ptrs, const void* w_base, int64_t expert_stride_bytes,
    const uint16_t* input_bf16, uint16_t* output_bf16,
    int nrows, int ncols)
{
    if (num_chunks < 0 || !q2_0_shape_ok(nrows, ncols)) return -4;
    if (w_ptrs == nullptr && w_base == nullptr) return -4;
    if (num_chunks == 0) return 0;
    try {
        auto& queue = get_queue();
        const int nb = ncols / QK2_0;
        const int rg = nrows / Q2_0_ROWS;
        const size_t n_items = (size_t)num_chunks * rg;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(n_items), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const size_t tid = idx[0];
                const int c = (int)(tid / rg);
                const int row0 = (int)(tid % rg) * Q2_0_ROWS;
                const int eid = chunks[3 * c + 0];
                const int t0 = chunks[3 * c + 1];
                const int nt = chunks[3 * c + 2];
                if (nt <= 0) return;
                const uint8_t* w = w_ptrs != nullptr
                    ? (const uint8_t*)w_ptrs[eid]
                    : (const uint8_t*)w_base + (size_t)eid * (size_t)expert_stride_bytes;
                if (w == nullptr) {
#pragma unroll 1
                    for (int t = 0; t < nt; ++t) {
#pragma unroll
                        for (int r = 0; r < Q2_0_ROWS; ++r)
                            output_bf16[(size_t)(t0 + t) * nrows + row0 + r] = 0;
                    }
                    return;
                }
#pragma unroll 1
                for (int tt = 0; tt < nt; tt += Q2_0_MT) {
                    const int nvalid = (nt - tt) < Q2_0_MT ? (nt - tt) : Q2_0_MT;
                    const size_t trow = (size_t)t0 + tt;
                    simd<float, Q2_0_ROWS * Q2_0_MT> o = q2_0_tile<Q2_0_ROWS, Q2_0_MT, true>(
                        w, row0, nb, input_bf16 + trow * ncols, ncols, nvalid);
                    simd<uint16_t, Q2_0_ROWS * Q2_0_MT> ob = q2_0_f32_to_bf16<Q2_0_ROWS * Q2_0_MT>(o);
#pragma unroll
                    for (int r = 0; r < Q2_0_ROWS; ++r) {
#pragma unroll
                        for (int t = 0; t < Q2_0_MT; ++t) {
                            if (t < nvalid)
                                output_bf16[(trow + t) * nrows + row0 + r] = ob[r * Q2_0_MT + t];
                        }
                    }
                }
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q2_0 ggemm chunked error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q2_0 ggemm chunked error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd q2_0 ggemm chunked unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// 5. KD-6 (kd/KD-6-design.md): MoE down, prefill DPAS grouped GEMM, bf16 in / f32 scattered out.
//    For each tile c = tiles[3c..3c+3] = {slot, off, nt} and t < nt:
//      out[out_idx[off+t] * nrows + n] = W[slot][n] . in[off+t]   (fp32 accumulate)
//    A null w_ptrs[slot] writes +0 rows. Any nt is fully written. Requires nrows % 8 == 0,
//    ncols % 64 == 0, every input byte offset (off+t) * ncols * 2 < 2^32, matrices 2-byte aligned.
//    Existing entries considered: laiath_esimd_dequant_matvec_q2_0_scattered_m (per-pair f32
//    input, one pointer per pair: the per-token GEMV this replaces) and
//    laiath_esimd_ggemm_q2_0_bf16io_chunked (same chunk idea, but vector-FMA and bf16 output to
//    contiguous rows; the prefill combine needs fp32 rows at the pair index, and changing that
//    entry's output contract would break its callers/tests). New symbol, shared Q2_0 geometry.
//    For nrows % 16 == 0, ncols >= 128 and a 64-byte aligned input (the q4e expert down 2560 x 640
//    on the gu_bf16 buffer base) the 16-row-tile kernel in the LGRF DLL runs
//    (esimd_moe_down_q2_0_dpas_lgrf.cpp, 256 GRF, bit-identical to Q2_0DownDpasKernel<4>); a missing
//    LGRF symbol returns -5. Other calls keep Q2_0DownDpasKernel<4>.
// ---------------------------------------------------------------------------
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {
// KD-6 down 16-row kernel (256 GRF) in the LGRF DLL: its spir64 image is linked from the TU objects
// directly, so the B70 JIT honours the kernel's grf_size<256> property. Resolved once.
typedef int (*Q2DownDpas16Fn)(void* queue, const void* const* w_ptrs, const int* tiles, int n_tiles,
                              const void* in_bf16, const int* out_idx, float* output, int nrows, int ncols);
Q2DownDpas16Fn q2_down_dpas16_fn() {
    static Q2DownDpas16Fn f = [] {
        const char* name = "laiath_esimd_moe_down_q2_0_dpas_lgrf";
#if defined(_WIN32)
        HMODULE h = GetModuleHandleA("laiath_kernels_lgrf.dll");
        if (h) return reinterpret_cast<Q2DownDpas16Fn>(GetProcAddress(h, name));
        h = LoadLibraryA("laiath_kernels_lgrf.dll");
        if (!h) return static_cast<Q2DownDpas16Fn>(nullptr);
        FARPROC sym = GetProcAddress(h, name);
        if (!sym) { FreeLibrary(h); return static_cast<Q2DownDpas16Fn>(nullptr); }
        static HMODULE keep = h;   // the symbol lives in h: keep it loaded for the process lifetime
        (void)keep;
        return reinterpret_cast<Q2DownDpas16Fn>(sym);
#else
        void* p = dlsym(RTLD_DEFAULT, name);
        if (!p) {
            void* h = dlopen("liblaiath_kernels_lgrf.so", RTLD_NOW | RTLD_GLOBAL);
            if (h) {
                p = dlsym(h, name);
                if (!p) {
                    dlclose(h);    // symbol missing: release the handle opened here
                } else {
                    static void* keep = h;   // the symbol lives in h: keep it loaded for the process lifetime
                    (void)keep;
                }
            }
        }
        return reinterpret_cast<Q2DownDpas16Fn>(p);
#endif
    }();
    return f;
}
}  // namespace

extern "C" LAIATH_API
int laiath_esimd_moe_down_q2_0_dpas(
    const void* const* w_ptrs, const int* tiles, int n_tiles,
    const void* in_bf16, const int* out_idx, float* output,
    int nrows, int ncols)
{
    if (n_tiles <= 0) return 0;
    if (nrows <= 0 || (nrows % 8) != 0 || ncols <= 0 || (ncols % QK2_0) != 0 ||
        w_ptrs == nullptr || tiles == nullptr || in_bf16 == nullptr || out_idx == nullptr ||
        output == nullptr) {
        std::fprintf(stderr, "[LAIATH] esimd q2_0 down dpas: bad args nrows=%d ncols=%d\n", nrows, ncols);
        return -4;
    }
    try {
        auto& queue = get_queue();
        if ((nrows % 16) == 0 && ncols >= 2 * QK2_0 && (reinterpret_cast<uintptr_t>(in_bf16) & 63u) == 0) {
            Q2DownDpas16Fn f = q2_down_dpas16_fn();
            if (f == nullptr) {
                std::fprintf(stderr, "[LAIATH] esimd q2_0 down dpas: laiath_esimd_moe_down_q2_0_dpas_lgrf "
                                     "not found (LGRF kernel library not loaded)\n");
                return -5;
            }
            return f(static_cast<void*>(&queue), w_ptrs, tiles, n_tiles, in_bf16, out_idx, output, nrows, ncols);
        }
        const int row_groups = nrows / 8;
        int local = 1;
        for (int l = 16; l > 1; l >>= 1)
            if (row_groups % l == 0) { local = l; break; }
        const int wg_per_tile = row_groups / local;
        const size_t groups = (size_t)n_tiles * (size_t)wg_per_tile;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(groups * local, local),
                           Q2_0DownDpasKernel<4>{w_ptrs, tiles, (const uint16_t*)in_bf16, out_idx, output,
                                                 nrows, ncols, wg_per_tile});
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q2_0 down dpas error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q2_0 down dpas error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd q2_0 down dpas unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// 6. KD1 (task 12-11-qwen38-flash-iq2-mtp, scope/kd1-head-moe.md): routed gate/up + SwiGLU for
//    Q2_0 experts, decode (chunks {i, 0, i, 1}), MTP verify / draft rows (chunks {i, t, t*k+i, 1}
//    or {i, t0, out0, nt}) and prefill (chunks {e, t0, t0, nt}). Reached ONLY through
//    laiath_esimd_moe_gate_up_swiglu_iq_grouped(dtype = 42, ...) (esimd_dequant_iq2.cpp): same
//    chunk contract, same f32 output, so the qwen4exp decode caller (qwen4exp_moe.rs
//    expert_kernels) takes a Q2_0 gate dtype with no host change. Not exported (no LAIATH_API).
//    Existing entries considered: laiath_esimd_dequant_matvec_q2_0_scattered_m (per-slot input
//    rows, no SwiGLU: the fused gate_up would need a k-fold copy of x plus a split-half SwiGLU
//    launch) and the IQ kernels behind the same symbol (256-element codebook blocks).
//    A fused gate_up tensor [E, 2*ffn, ncols] needs no stride parameter: up_ptrs[slot] =
//    gate_ptrs[slot] + ffn * (ncols / 64) * 18 is a plain [ffn, ncols] matrix.
//    Requires nrows % 8 == 0, ncols % 64 == 0, matrices 2-byte aligned; -4 otherwise.
//    One-shot KERNEL-TIER line = engagement proof.
// ---------------------------------------------------------------------------
extern "C"
int laiath_internal_moe_gate_up_swiglu_q2_0_grouped(
    const void* const* gate_ptrs, const void* const* up_ptrs, const int* chunks, int n_chunks,
    const float* input, float* output, int nrows, int ncols)
{
    if (n_chunks <= 0 || nrows <= 0) return 0;
    if ((nrows % 8) != 0 || ncols <= 0 || (ncols % QK2_0) != 0 || gate_ptrs == nullptr ||
        up_ptrs == nullptr || chunks == nullptr || input == nullptr || output == nullptr) {
        std::fprintf(stderr, "[LAIATH] q2_0 grouped gate/up: bad args nrows=%d ncols=%d\n", nrows, ncols);
        return -4;
    }
    static std::once_flag tier_once;
    std::call_once(tier_once, [] {
        std::fprintf(stderr, "[laiath] KERNEL-TIER op=moe_gate_up_q2_0_grouped tier=fast kernel=kd1_rowtile\n");
    });
    try {
        auto& queue = get_queue();
        const int rg8 = nrows / 8;
        int local = 32;
        while (rg8 % local != 0) local >>= 1;
        const size_t n_thr = (size_t)n_chunks * rg8;
        Q2_0GateUpRowTileKernel<8> k{gate_ptrs, up_ptrs, chunks, input, output, nrows, ncols, rg8};
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_thr), sycl::range<1>((size_t)local)), k);
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q2_0 grouped gate/up error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q2_0 grouped gate/up error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q2_0 grouped gate/up unknown foreign exception\n");
        return -3;
    }
}
