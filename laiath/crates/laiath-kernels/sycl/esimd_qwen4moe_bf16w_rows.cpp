// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// KD-MV (task 12-09-qwen4-35b-a3b-concurrent-decode-s1-quality, wp/KD-MV.md, plan.md 30.2 / 30.5):
// R-row BF16-weight matvec of the qwen4moe batched body PLE key / value projections, ONE launch for any
// R >= 1, per row BIT-EQUAL to one m = 1 decode matvec (`quant_matvec` dtype 30 ->
// laiath_bf16w_matvec_f32io_m(w, x_r, y_r, 1, nrows, ncols), sycl/esimd_bf16w_matvec.cpp #1).
//
//   output[r, n] (f32) = sum_k W[n, k] * round_bf16(input[r, k])   for r in [0, rows), n in [0, nrows)
//   W bf16 row-major [nrows, ncols] (raw GGUF bytes), input f32 [rows, ncols], output f32 [rows, nrows].
//
// Entry points considered (brief Contracts):
//   - quant_matvec (m = 1, laiath_bf16w_matvec_f32io_m): the oracle; called per row it costs R launches.
//   - quant_matvec_batched_g(DTYPE_BF16, .., grain = IQ_GEMM_GRAIN) -> laiath_bf16w_gemm_f32io(grain 256):
//     RNE staging + oneDNN bf16 GEMM tiles. U1 (`q4m_rows_ple_mv_vs_decode`, MV-INVARIANT lines) measured
//     it NOT bit-equal to the m = 1 matvec on both PLE shapes (a different reduction order), so it cannot
//     serve the per-row-bit-equal contract.
//   - laiath_bf16w_matvec_f32io_m(m = R): same per-token arithmetic as m = 1, but capped at m <= 8 (R up to
//     20 would need ceil(R/8) launches). Not edited (neighbour rule: its bytes are the decode bytes).
//
// Kernel: the decode kernel body (bf16w_mv_launch<MT> of esimd_bf16w_matvec.cpp) with a second grid
// dimension over token blocks of MT rows: group (g, b) computes rows [b*MT, b*MT + MT) of output rows
// [g*16/G, (g+1)*16/G). Per token the operations and their order are those of MT = 1: the same K split G
// (bf16w_pick_g, copied below; must stay equal to the decode TU's), the same 64-element chunk walk, the
// same lane-wise ((p0 + p1) + p2) + p3 accumulate, the same 16-lane reduce, the same index-order SLM sum.
// build.rs compiles every SYCL TU with -fno-associative-math -fno-reciprocal-math -ffp-contract=off, so
// the source order is the executed order and MT / the token offset change nothing per token.
// Token blocks are the fastest-varying group index, so the ceil(R/MT) groups sharing a weight slice run
// adjacently (weight re-reads hit L3). Deterministic: no atomics, fixed reduction order.
// MT: R == 1 -> 1, R == 2 -> 2, R <= 4 -> 4, else 8 (one launch for every R).
// Register budget (MT = 8): acc 8 GRF + W 4 GRF + one X chunk 4 GRF + temps; 128-GRF mode.
// Contract: rows >= 1, nrows >= 1, ncols >= 64 and ncols % 64 == 0, non-null pointers; else -4, nothing
// launched. Output row r written only at [r*nrows, (r+1)*nrows); rows past `rows` are never written.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdio>
#include <cstdint>
#include <functional>
#include "ffi.h"

using namespace sycl::ext::intel::esimd;

extern sycl::queue& get_queue();

namespace q4m_bf16w_rows {

constexpr int CHUNK = 64;    // = BF16W_CHUNK
constexpr int WG = 16;       // = BF16W_WG
constexpr int MAX_MT = 8;    // = BF16W_MAX_MT

template <int MT> class q4m_bf16w_rows_k;

template <int N>
ESIMD_INLINE simd<float, N> round_bf16(simd<float, N> v) {
    simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> lsb = (u >> 16) & 1;
    u = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
    return u.template bit_cast_view<float>();
}

// = bf16w_pick_g (esimd_bf16w_matvec.cpp): the decode K split for (nrows, ncols).
int pick_g(int nrows, int ncols) {
    int G = 1;
    while (G < WG && (long long)nrows * G < 8192 &&
           ncols % (2 * G * CHUNK) == 0 && ncols / (2 * G) >= 256)
        G *= 2;
    return G;
}

template <int MT>
void launch(sycl::queue& q, const uint16_t* w, const float* x, float* y,
            int rows, int nrows, int ncols, int G)
{
    // Negative control target: MT must be a power of two <= MAX_MT.
    static_assert(MT > 0 && MT <= MAX_MT && (MT & (MT - 1)) == 0,
                  "q4m_bf16w_rows: MT must be a power of two <= 8");

    const int rows_per_wg = WG / G;
    const int n_wg = (nrows + rows_per_wg - 1) / rows_per_wg;
    const int n_tb = (rows + MT - 1) / MT;
    const int kslice = ncols / G;
    const int nchunk = kslice / CHUNK;

    q.submit([&](sycl::handler& h) {
        h.parallel_for<q4m_bf16w_rows_k<MT>>(
            sycl::nd_range<2>(sycl::range<2>((size_t)n_wg * WG, (size_t)n_tb), sycl::range<2>(WG, 1)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            slm_init<WG * MAX_MT * sizeof(float)>();
            const int lid = (int)it.get_local_id(0);
            const int kg = lid % G;
            const int row = (int)it.get_group(0) * rows_per_wg + lid / G;
            const int rowc = row < nrows ? row : nrows - 1;   // clamp; never stored
            const int t0 = (int)it.get_group(1) * MT;         // first token of this block (< rows)
            const size_t k0 = (size_t)kg * kslice;
            const uint16_t* wp = w + (size_t)rowc * ncols + k0;

            simd<float, MT * 16> acc = 0.0f;
#pragma unroll 1
            for (int c = 0; c < nchunk; ++c) {
                const size_t off = (size_t)c * CHUNK;
                simd<uint16_t, CHUNK> wr = block_load<uint16_t, CHUNK>(wp + off);
                simd<uint32_t, CHUNK> wu = convert<uint32_t>(wr) << 16;
                simd<float, CHUNK> wf = wu.template bit_cast_view<float>();
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    const int tt = (t0 + t) < rows ? (t0 + t) : rows - 1;   // clamp; never stored
                    simd<float, CHUNK> xv = round_bf16<CHUNK>(
                        block_load<float, CHUNK>(x + (size_t)tt * ncols + k0 + off));
                    simd<float, CHUNK> p = wf * xv;
                    acc.template select<16, 1>(t * 16) +=
                        p.template select<16, 1>(0) + p.template select<16, 1>(16) +
                        p.template select<16, 1>(32) + p.template select<16, 1>(48);
                }
            }

            simd<float, MAX_MT> part = 0.0f;
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                simd<float, 16> a = acc.template select<16, 1>(t * 16);
                part[t] = reduce<float>(a, std::plus<>());
            }

            if (G == 1) {
                if (row < nrows) {
#pragma unroll
                    for (int t = 0; t < MT; ++t)
                        if (t0 + t < rows) y[(size_t)(t0 + t) * nrows + row] = part[t];
                }
                return;
            }
            // Every work-item reaches the barrier (clamped rows included).
            slm_block_store<float, MAX_MT>((uint32_t)(lid * MAX_MT * sizeof(float)), part);
            barrier();
            if (kg == 0 && row < nrows) {
                simd<float, MAX_MT> sum = slm_block_load<float, MAX_MT>(
                    (uint32_t)(lid * MAX_MT * sizeof(float)));
                for (int g = 1; g < G; ++g)
                    sum += slm_block_load<float, MAX_MT>(
                        (uint32_t)((lid + g) * MAX_MT * sizeof(float)));
#pragma unroll
                for (int t = 0; t < MT; ++t)
                    if (t0 + t < rows) y[(size_t)(t0 + t) * nrows + row] = sum[t];
            }
        });
    });
}

#ifdef LAIATH_Q4M_BF16W_ROWS_NEGCTRL
// Negative-control build: -DLAIATH_Q4M_BF16W_ROWS_NEGCTRL must fail on the MT static_assert (MT = 3).
template void launch<3>(sycl::queue&, const uint16_t*, const float*, float*, int, int, int, int);
#endif

} // namespace q4m_bf16w_rows

extern "C" LAIATH_API
int laiath_q4m_bf16w_matvec_rows_f32io(const void* weight, const float* input, float* output,
                                       int rows, int nrows, int ncols)
{
    using namespace q4m_bf16w_rows;
    if (!weight || !input || !output || rows < 1 || nrows < 1 || ncols < CHUNK || (ncols % CHUNK) != 0)
        return -4;
    try {
        auto& q = get_queue();
        const int G = pick_g(nrows, ncols);
        const uint16_t* w = (const uint16_t*)weight;
        if (rows == 1)      launch<1>(q, w, input, output, rows, nrows, ncols, G);
        else if (rows == 2) launch<2>(q, w, input, output, rows, nrows, ncols, G);
        else if (rows <= 4) launch<4>(q, w, input, output, rows, nrows, ncols, G);
        else                launch<8>(q, w, input, output, rows, nrows, ncols, G);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4m_bf16w_matvec_rows error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4m_bf16w_matvec_rows error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4m_bf16w_matvec_rows unknown foreign exception\n");
        return -3;
    }
}
