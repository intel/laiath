// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// gdn_matvec_f32w_ab_fused.cpp
//
// A single-dispatch fuse of the GDN alpha+beta projection
// `laiath_matvec_f32w_bf16io_m_ab` (element_wise_int4.cpp:1141), now the
// default at the 5 production call sites listed below.
//
// MOTIVATION (VTune GPU Hotspots, Qwen3.8-27B MTP decode @16K, decode-loop-only
// device time): the `_ab` entry point is ~10.5% of decode GPU time with
// Active% 48-51 / Stalled% 46-51.  Its ESIMD arm is gated on
// `ncols >= 2048 && ncols % 2048 == 0`; the production shape is
// nrows = n_v_heads = 48, ncols = hidden_size = 5120, and 5120 % 2048 == 1024,
// so the ESIMD arm is NEVER taken for this model.  Every call lands in the
// scalar sub-group FALLBACK, which issues TWO `q.submit()`s (one per matrix).
// (`tests/gdn_f32w_bf16io_harness.rs::correctness_f32w_bf16io_m_ab_qwen38_shape`
// already documents this same fact independently.)
//
// The fallback is doubly inefficient at this shape:
//   (a) two dispatches instead of one -> 2x fixed launch overhead, and each
//       dispatch is only m*nrows = 3*48 = 144 work-groups of one SIMD16
//       sub-group each, i.e. 144 EU threads -- far below what the machine can
//       hold resident, so the memory latency of the 960 KB f32 weight stream
//       is never hidden;
//   (b) the inner loop is scalar (`row_ptr[j]`, stride WARP_SIZE) -- 320
//       iterations of a 64 B/sub-group load -- instead of ESIMD block_load.
//
// This file addresses (a) ONLY, with a single variant that IS wired into
// production (5 call sites, listed at the bottom of this comment).  Addressing
// (b) as well would need an ESIMD rewrite that reassociates the f32 dot
// product, i.e. an explicit accuracy sign-off rather than a bit-identity gate;
// that is deliberately out of scope here.
//
//   V1  laiath_matvec_f32w_bf16io_m_ab_fused1
//       Fixes (a) ONLY.  A single dispatch over a 2*nrows row-group axis,
//       `which = g/nrows` selecting alpha vs beta -- exactly the index trick
//       the ESIMD `_ab` arm already uses.  The per-output instruction
//       sequence (per-lane serial f32 accumulate over j = tid, tid+16, ...;
//       4-step permute_group_by_xor butterfly; single static_cast<bfloat16>)
//       is COPIED VERBATIM from the fallback.  Only the group-id -> (t, row,
//       which) mapping changed, so V1 is BIT-IDENTICAL to the baseline by
//       construction, and is asserted so in
//       `tests/gdn_ab_fused_bit_identity_test.rs`.
//
// `laiath_matvec_f32w_bf16io_m_ab` in element_wise_int4.cpp is untouched.
// V1 IS now wired at layers/gdn.rs:341 (seq=1, m=1), layers/gdn.rs:1498,
// layers/gdn.rs:2282, forward/qwen/verify.rs:579 and
// forward/qwen/batched_decode.rs:381; because those call sites also serve the
// hidden_size=2048 incumbent, V1 delegates back to the baseline for
// `ncols % 2048 == 0` (see the guard at the top of its body).
// ============================================================================

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include "ffi.h"

extern sycl::queue& get_queue();

// Baseline entry point (element_wise_int4.cpp:1141), same DLL. V1 delegates to
// it for `ncols % 2048 == 0` shapes so that the ALREADY-SHIPPING ESIMD arm
// (`laiath_matvec_f32w_bf16io_m_esimd_k32_ab`, K_SPLIT=32/VL=64) is preserved
// -- see the dispatch note in the V1 body for why this is not optional.
extern "C" LAIATH_API
int laiath_matvec_f32w_bf16io_m_ab(
    const float* alpha_weight, const float* beta_weight,
    const uint16_t* input,
    uint16_t* alpha_out, uint16_t* beta_out,
    int nrows, int ncols, int m);

namespace {
constexpr int AB_WARP_SIZE = 16;   // same as element_wise_int4.cpp's WARP_SIZE
}

// ---------------------------------------------------------------------------
// V1: bit-identical single-dispatch fuse of the scalar sub-group fallback.
//
// Baseline grid (x2 submits): nd_range<2>({m, nrows*16}, {1, 16}).
// Fused  grid (x1 submit)   : nd_range<2>({m, 2*nrows*16}, {1, 16}),
//                             which = group(1)/nrows, row = group(1)%nrows.
//
// Work-group shape (1,16) and reqd_sub_group_size(16) are unchanged, so each
// work-group is still exactly one sub-group with lane == local_id(1), and the
// butterfly reduction sees the identical lane topology.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_matvec_f32w_bf16io_m_ab_fused1(
    const float* alpha_weight, const float* beta_weight,
    const uint16_t* input,
    uint16_t* alpha_out, uint16_t* beta_out,
    int nrows, int ncols, int m)
{
    using bfloat16 = sycl::ext::oneapi::bfloat16;
    if (nrows <= 0 || ncols <= 0 || m <= 0) return -4;
    // DISPATCH PARITY (required once this entry point replaces the baseline at
    // production call sites): the baseline `laiath_matvec_f32w_bf16io_m_ab`
    // takes its ESIMD arm whenever `ncols >= 2048 && ncols % 2048 == 0`. V1
    // reproduces only the baseline's SCALAR fallback, so answering such a
    // shape here would silently downgrade a shipping ESIMD kernel to a
    // 16-lane scalar one AND change its bit pattern. The incumbent GDN model
    // (hidden_size = 2048, n_v_heads = 32, f32 ssm_alpha/ssm_beta) is exactly
    // that case, so delegate and keep V1's win scoped to the shapes the ESIMD
    // arm cannot serve (notably Qwen3.8-27B's ncols = 5120).
    if (ncols >= 2048 && (ncols % 2048) == 0) {
        return laiath_matvec_f32w_bf16io_m_ab(
            alpha_weight, beta_weight, input, alpha_out, beta_out,
            nrows, ncols, m);
    }
    try {
        auto& q = get_queue();
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>(m, (size_t)2 * nrows * AB_WARP_SIZE),
                    sycl::range<2>(1, AB_WARP_SIZE)),
                [=](sycl::nd_item<2> item) [[intel::reqd_sub_group_size(16)]] {
                    const int t         = (int)item.get_group(0);
                    const int row_group = (int)item.get_group(1);
                    const int which     = row_group / nrows;   // 0 = alpha, 1 = beta
                    const int row       = row_group % nrows;
                    const int tid       = (int)item.get_local_id(1);
                    auto sg = item.get_sub_group();

                    const float* wt_base = (which == 0) ? alpha_weight : beta_weight;
                    uint16_t*    out_bf  = (which == 0) ? alpha_out    : beta_out;

                    const float*    row_ptr = wt_base + (size_t)row * ncols;
                    const uint16_t* in_ptr  = input   + (size_t)t   * ncols;

                    // --- verbatim from the baseline fallback body ---
                    float sum = 0.0f;
                    for (int j = tid; j < ncols; j += AB_WARP_SIZE) {
                        float x = static_cast<float>(sycl::bit_cast<bfloat16>(in_ptr[j]));
                        sum += row_ptr[j] * x;
                    }
                    for (int offset = AB_WARP_SIZE / 2; offset > 0; offset >>= 1) {
                        sum += sycl::permute_group_by_xor(sg, sum, offset);
                    }
                    if (tid == 0) {
                        out_bf[(size_t)t * nrows + row] =
                            sycl::bit_cast<uint16_t>(static_cast<bfloat16>(sum));
                    }
                    // --- end verbatim ---
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32w_bf16io_m_ab_fused1 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32w_bf16io_m_ab_fused1 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] matvec_f32w_bf16io_m_ab_fused1 unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// laiath_matvec_f32w_bf16io_m_ab_prefill: the prefill-row form of fused1
// (S2 perf round 2, plan C-AB-PREFILL). Same signature, same outputs, BIT-
// IDENTICAL to fused1 for every (nrows, ncols, m) fused1 accepts.
//
// Why fused1 is slow at prefill rows: its grid is one SIMD16 sub-group per
// output (t, row, which), so at m = 4096 every one of the 96 weight rows is
// re-read 4096 times and every input token 96 times, one 4-byte (2-byte)
// scalar load per lane per FMA (~25.5 ms per 4096-row call at 48 x 5120).
//
// Register tile: ONE sub-group computes AB_PF_R row-groups x AB_PF_T tokens
// (R = 8 row-groups on fused1's combined 2*nrows axis, T = 8 tokens), so each
// weight load serves T outputs and each input load serves R outputs.
//
// Bit identity (the contract): each
// output's arithmetic is fused1's, operation for operation:
//   * lane l (l = local id in a 16-lane sub-group) accumulates
//     `acc += w[j] * x[j]` serially over j = l, l+16, ... ascending, starting
//     from 0.0f -- the SAME source expression as fused1's loop, compiled in
//     the same TU with the same flags, so the compiler forms the same
//     contraction (FMA or separate mul+add) for both. Each accumulator is its
//     own serial chain; the tile only interleaves INDEPENDENT chains, it never
//     splits or reorders one chain (no ncols split, no partial sums).
//   * the same 4-step permute_group_by_xor butterfly at offsets 8, 4, 2, 1
//     (`acc += permute(acc, off)`), then lane 0's value is cast once (RNE) to
//     bf16, as fused1 does.
// FMA contraction: the TU is built with icpx's default fp-model (fast,
// contract on), and fused1's compiled loop IS contracted to FMA: the identity
// test `gdn_ab_prefill_vs_fused1_qwen38` emulates fused1 on the CPU both ways
// at (48, 5120, m 644) and on LNL got fma_match=61824/61824 vs
// mul_add_match=61810/61824 (it prints both counts on every run; an ISA dump
// via ocloc disasm was not readable on this box). The new loop uses the
// identical expression and so contracts the same way; the GPU byte-equality
// grid (V47, on the AOT ptl image too) is the arbiter, not this note.
//
// Small m (token tile T = 8): below AB_PF_MIN_M = T rows the entry calls
// fused1 itself. With fewer than T tokens the tile computes clamped duplicate
// tokens and its grid is ceil(m/T) x ceil(2*nrows/R) = 12 sub-groups at
// 48 heads, so fused1's m x 96 grid is faster there (LNL, indicative:
// m 1..4 tile/fused1 = 1.52-1.56, m 7 = 0.99, m 8 = 0.98, m 16 = 0.69). From
// m = T up the tile is used; R = 8 x T = 8 (64 accumulators per lane) was the
// best of the tiles tried on LNL (4x4, 4x8, 8x4, 2x8, 4x16 slower; 12x8 and
// 8x16 exceed the register file and spill, 3-30x slower).
//
// Existing entry considered: fused1 itself. Extending it in place would need
// an m threshold inside fused1 to keep decode / verify (m 1..16, the grid
// tuned for m = 3) on today's code -- a runtime-policy constant with no
// measured source placed on the decode path. A separate entry selected by its
// call site (only gdn_forward_prefill_bf16, WP-E3) keeps decode/verify
// on fused1 untouched; its own small-m threshold only affects prefill.
//
// Shapes: no hidden-size gate. `ncols >= 2048 && ncols % 2048 == 0`
// delegates to `laiath_matvec_f32w_bf16io_m_ab` exactly as fused1 does; any
// other (nrows, ncols) runs the tile with clamped (in-bounds) loads for the
// ragged row / token tails and guarded stores, so a tail lane computes a
// duplicate it never writes.
// ---------------------------------------------------------------------------
namespace {
constexpr int AB_PF_R = 8;        // row-groups (of the 2*nrows axis) per sub-group
constexpr int AB_PF_T = 8;        // tokens per sub-group (token tile T)
constexpr int AB_PF_MIN_M = AB_PF_T;  // m below this -> fused1 itself

template <int R, int T>
void ab_prefill_tiled(sycl::queue& q,
                      const float* alpha_weight, const float* beta_weight,
                      const uint16_t* input,
                      uint16_t* alpha_out, uint16_t* beta_out,
                      int nrows, int ncols, int m)
{
    static_assert(R > 0 && T > 0, "empty tile");
    // 64 f32 accumulators per lane is the measured register budget: 12x8 and
    // 8x16 spill under the default 128-GRF mode (LNL, 3-30x slower).
    static_assert(R * T <= 64, "accumulator tile exceeds the 128-GRF budget");
    using bfloat16 = sycl::ext::oneapi::bfloat16;
    const int n_rg = 2 * nrows;
    const int n_rt = (n_rg + R - 1) / R;
    const int n_tt = (m + T - 1) / T;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(
                sycl::range<2>((size_t)n_tt, (size_t)n_rt * AB_WARP_SIZE),
                sycl::range<2>(1, AB_WARP_SIZE)),
            [=](sycl::nd_item<2> item) [[intel::reqd_sub_group_size(16)]] {
                const int tt  = (int)item.get_group(0);
                const int rt  = (int)item.get_group(1);
                const int tid = (int)item.get_local_id(1);
                auto sg = item.get_sub_group();

                // Row-group r of this tile -> weight row base. A row-group past
                // the end is clamped to the last valid one (in-bounds loads,
                // result discarded at the store guard).
                size_t w_off[R];
                const float* w_base[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int rg = rt * R + r;
                    rg = rg < n_rg ? rg : n_rg - 1;
                    const int which = rg / nrows;
                    const int row   = rg % nrows;
                    w_base[r] = (which == 0) ? alpha_weight : beta_weight;
                    w_off[r]  = (size_t)row * ncols;
                }
                size_t x_off[T];
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    int tok = tt * T + t;
                    tok = tok < m ? tok : m - 1;
                    x_off[t] = (size_t)tok * ncols;
                }

                float acc[R][T];
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int t = 0; t < T; ++t) acc[r][t] = 0.0f;

                for (int j = tid; j < ncols; j += AB_WARP_SIZE) {
                    float w[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) w[r] = w_base[r][w_off[r] + j];
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        const float x = static_cast<float>(
                            sycl::bit_cast<bfloat16>(input[x_off[t] + j]));
#pragma unroll
                        for (int r = 0; r < R; ++r) acc[r][t] += w[r] * x;
                    }
                }

#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int t = 0; t < T; ++t)
                        for (int offset = AB_WARP_SIZE / 2; offset > 0; offset >>= 1)
                            acc[r][t] += sycl::permute_group_by_xor(sg, acc[r][t], offset);

                if (tid == 0) {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int rg = rt * R + r;
                        if (rg >= n_rg) continue;
                        const int which = rg / nrows;
                        const int row   = rg % nrows;
                        uint16_t* out_bf = (which == 0) ? alpha_out : beta_out;
#pragma unroll
                        for (int t = 0; t < T; ++t) {
                            const int tok = tt * T + t;
                            if (tok >= m) continue;
                            out_bf[(size_t)tok * nrows + row] =
                                sycl::bit_cast<uint16_t>(static_cast<bfloat16>(acc[r][t]));
                        }
                    }
                }
            });
    });
}
} // namespace

extern "C" LAIATH_API
int laiath_matvec_f32w_bf16io_m_ab_prefill(
    const float* alpha_weight, const float* beta_weight,
    const uint16_t* input,
    uint16_t* alpha_out, uint16_t* beta_out,
    int nrows, int ncols, int m)
{
    if (nrows <= 0 || ncols <= 0 || m <= 0) return -4;
    // Same delegation as fused1 (:103): keeps the hidden-2048 GDN models on
    // the baseline's shipping ESIMD arm, bytes unchanged.
    if (ncols >= 2048 && (ncols % 2048) == 0) {
        return laiath_matvec_f32w_bf16io_m_ab(
            alpha_weight, beta_weight, input, alpha_out, beta_out,
            nrows, ncols, m);
    }
    if (m < AB_PF_MIN_M) {
        return laiath_matvec_f32w_bf16io_m_ab_fused1(
            alpha_weight, beta_weight, input, alpha_out, beta_out,
            nrows, ncols, m);
    }
    try {
        auto& q = get_queue();
        ab_prefill_tiled<AB_PF_R, AB_PF_T>(q, alpha_weight, beta_weight, input,
                                          alpha_out, beta_out, nrows, ncols, m);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32w_bf16io_m_ab_prefill error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32w_bf16io_m_ab_prefill error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] matvec_f32w_bf16io_m_ab_prefill unknown foreign exception\n");
        return -3;
    }
}
