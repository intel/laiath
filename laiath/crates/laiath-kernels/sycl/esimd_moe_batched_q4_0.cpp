// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ESIMD Q4_0 MoE batched kernels for Intel Xe2 iGPU.
// Contains only Q4_0 MoE kernels; Q4_K and Q5_K kernels remain in the
// original esimd_moe_batched.cpp on the mergeback branch (no symbol
// collisions — all exported symbols here are laiath_esimd_*_q4_0*).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include "ffi.h"

using namespace sycl::ext::intel::esimd;
using sycl::ext::oneapi::bfloat16;

// bf16 helpers for MoE kernels (TU-local, no linker collision with the Q4_K file).
template<int N>
inline simd<float, N> moe_bf16_load(const uint16_t* ptr) {
    simd<float, N> result;
    for (int c = 0; c < N / 64; c++) {
        simd<uint16_t, 64> raw = block_load<uint16_t, 64>(ptr + c * 64);
        simd<uint32_t, 64> bits = raw;
        bits = bits << 16;
        result.template select<64, 1>(c * 64) = bits.template bit_cast_view<float>();
    }
    return result;
}

extern sycl::queue& get_queue();

static constexpr int QK4_0 = 32;
static constexpr int Q4_0_BLOCK_BYTES = 18;  // fp16 d + 16 nibble bytes

// ESIMD Q4_0 dot product for one 32-element block.
//   block = { fp16 d; u8 qs[16]; }  -- qs[i] lo = weight[i], hi = weight[i+16]
//   weight_k = (nibble_k - 8) * d
static inline float esimd_q4_0_dot(
    const uint8_t* blk, const float* input, int col_base)
{
    float d = (float)(*(const sycl::half*)(blk));
    const uint8_t* qs = blk + 2;

    simd<uint8_t, 16> packed = block_load<uint8_t, 16>(
        qs, properties{alignment<1>});

    simd<float, 16> lo = convert<float>(simd<int32_t, 16>(packed & 0x0F)) - 8.0f;
    simd<float, 16> hi = convert<float>(simd<int32_t, 16>((packed >> 4) & 0x0F)) - 8.0f;
    lo = lo * d;
    hi = hi * d;

    simd<float, 16> in_lo = block_load<float, 16>(input + col_base);
    simd<float, 16> in_hi = block_load<float, 16>(input + col_base + 16);

    float sum = 0.0f;
    sum += detail::sum<float, float, 16>(lo * in_lo);
    sum += detail::sum<float, float, 16>(hi * in_hi);
    return sum;
}

// ============================================================================
// ESIMD Q4_0 MoE gate+up+SwiGLU fused (batched over n_batch selected experts)
// ============================================================================
// Matches the Q4_K batched signature so the dispatch in element_wise.cpp can
// call it with the existing argument set. All selected experts share the same
// input activation vector (single-token decode).
//
//   gate_base, up_base : [n_experts_total][rows_per_batch][blocks_per_row * 18]
//   expert_indices     : device ptr [n_batch]
//   gate_stride, up_stride : bytes per expert
//   rows_per_batch     : intermediate_size (e.g. 512)
//   ncols              : hidden_size       (e.g. 2048)
//   n_batch            : n_used experts    (typically 8)
extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_swiglu_q4_0_batched(
    const void* gate_base, const void* up_base,
    const int* expert_indices,
    long long gate_stride, long long up_stride,
    const float* input, float* output,
    int rows_per_batch, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        int total_rows     = n_batch * rows_per_batch;
        int blocks_per_row = ncols / QK4_0;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_rows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int global_row = (int)idx[0];
                    int batch      = global_row / rows_per_batch;
                    int local_row  = global_row % rows_per_batch;
                    int eidx       = expert_indices[batch];

                    const uint8_t* gate_row = (const uint8_t*)gate_base
                        + (long long)eidx * gate_stride
                        + (long long)local_row * blocks_per_row * Q4_0_BLOCK_BYTES;
                    const uint8_t* up_row = (const uint8_t*)up_base
                        + (long long)eidx * up_stride
                        + (long long)local_row * blocks_per_row * Q4_0_BLOCK_BYTES;

                    float gate_sum = 0.0f;
                    float up_sum   = 0.0f;

                    for (int b = 0; b < blocks_per_row; b++) {
                        int col = b * QK4_0;
                        gate_sum += esimd_q4_0_dot(gate_row + b * Q4_0_BLOCK_BYTES, input, col);
                        up_sum   += esimd_q4_0_dot(up_row   + b * Q4_0_BLOCK_BYTES, input, col);
                    }

                    float silu_gate = gate_sum / (1.0f + sycl::exp(-gate_sum));
                    output[global_row] = silu_gate * up_sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_q4_0 gate_up error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_q4_0 gate_up error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_q4_0 gate_up unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD Q4_0 MoE down projection (per-batch input stride)
// ============================================================================
// Each batch (expert) reads its own activation slice input_base + batch*ncols.
//
//   weight_base   : [n_experts_total][nrows][blocks_per_row * 18]
//   expert_indices: device ptr [n_batch]
//   weight_stride : bytes per expert
//   input_base    : [n_batch][ncols]
//   output_base   : [n_batch][nrows]
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_0_batched(
    const void* weight_base, const int* expert_indices,
    long long weight_stride,
    const float* input_base, float* output_base,
    int nrows, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        int total_rows     = n_batch * nrows;
        int blocks_per_row = ncols / QK4_0;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_rows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int global_row = (int)idx[0];
                    int batch      = global_row / nrows;
                    int local_row  = global_row % nrows;
                    int eidx       = expert_indices[batch];

                    const uint8_t* row = (const uint8_t*)weight_base
                        + (long long)eidx * weight_stride
                        + (long long)local_row * blocks_per_row * Q4_0_BLOCK_BYTES;

                    const float* input = input_base + batch * ncols;

                    float sum = 0.0f;
                    for (int b = 0; b < blocks_per_row; b++) {
                        sum += esimd_q4_0_dot(row + b * Q4_0_BLOCK_BYTES, input, b * QK4_0);
                    }
                    output_base[global_row] = sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q4_0_batched error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q4_0_batched error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q4_0_batched unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD Q4_0 SOA — batched MoE kernels
//
// Weights stored in SOA:
//   scales: fp16 [n_experts, rows_per_batch, blocks_per_row]
//   qs    : u8   [n_experts, rows_per_batch, blocks_per_row * 16]
// Per-expert stride for scales: rows_per_batch * blocks_per_row * 2 bytes
// Per-expert stride for qs    : rows_per_batch * blocks_per_row * 16 bytes
// expert_indices[n_batch] picks which expert each batched row belongs to.
//
// gate_up fused variant: all selected experts share the same input vector.
// down variant: each batch reads its own activation at input_base + batch*ncols.
// ============================================================================

template<int ROWS, int VL, int K_SPLIT>
static inline void submit_moe_gate_up_q4_0_soa(
    sycl::queue& queue,
    const sycl::half* gate_sc, const uint8_t* gate_qs,
    const sycl::half* up_sc,   const uint8_t* up_qs,
    const int* expert_indices,
    const float* input, float* output,
    int rows_per_batch, int ncols, int n_batch)
{
    constexpr int BLOCKS_PER_ITER = VL / 32;

    const int blocks_per_row = ncols / 32;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int total_rows     = n_batch * rows_per_batch;
    const int num_groups     = (total_rows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    const int global_size    = num_groups * local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = ROWS * K_SPLIT * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id = (int)it.get_local_id(0);
                const int group_id = (int)it.get_group(0);
                const int global_row_start = group_id * ROWS;
                if (global_row_start >= total_rows) return;

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                const int global_row = global_row_start + row_tid;
                if (global_row >= total_rows) return;

                const int batch     = global_row / rows_per_batch;
                const int local_row = global_row % rows_per_batch;
                const int eidx      = expert_indices[batch];

                simd<float, 8> gate_acc = 0.0f;
                simd<float, 8> up_acc   = 0.0f;
                int acc_idx = 0;

                const int k_start = k_tid * K_PER_THREAD;
                const int k_end   = k_start + K_PER_THREAD;

                for (int k_base = k_start; k_base < k_end; k_base += VL) {
                    const int blk_base = k_base / 32;

                    // Load VL-wide input (shared by gate and up)
                    simd<float, VL> in_f;
                    #pragma unroll
                    for (int c = 0; c < VL / 64; c++) {
                        in_f.template select<64, 1>(c * 64) =
                            block_load<float, 64>(input + k_base + c * 64);
                    }

                    // Expert offsets
                    const size_t sc_row_off = (size_t)eidx * rows_per_batch * blocks_per_row
                                            + (size_t)local_row * blocks_per_row
                                            + blk_base;
                    const size_t qs_row_off = (size_t)eidx * rows_per_batch * blocks_per_row * 16
                                            + (size_t)local_row * blocks_per_row * 16
                                            + blk_base * 16;

                    // Gate nibbles + scales
                    simd<uint8_t, VL/2> gp = block_load<uint8_t, VL/2>(gate_qs + qs_row_off);
                    simd<sycl::half, BLOCKS_PER_ITER> gs = block_load<sycl::half, BLOCKS_PER_ITER>(
                        gate_sc + sc_row_off);

                    // Up nibbles + scales
                    simd<uint8_t, VL/2> up_p = block_load<uint8_t, VL/2>(up_qs + qs_row_off);
                    simd<sycl::half, BLOCKS_PER_ITER> us = block_load<sycl::half, BLOCKS_PER_ITER>(
                        up_sc + sc_row_off);

                    simd<float, VL> gate_w, up_w;
                    #pragma unroll
                    for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                        sycl::half gh = gs[b];
                        sycl::half uh = us[b];
                        float gd = (float)gh;
                        float ud = (float)uh;
                        auto gp_b = gp.template select<16, 1>(b * 16);
                        auto up_b = up_p.template select<16, 1>(b * 16);
                        simd<float, 16> g_lo = convert<float>(simd<int32_t, 16>(gp_b & 0x0F)) - 8.0f;
                        simd<float, 16> g_hi = convert<float>(simd<int32_t, 16>((gp_b >> 4) & 0x0F)) - 8.0f;
                        simd<float, 16> u_lo = convert<float>(simd<int32_t, 16>(up_b & 0x0F)) - 8.0f;
                        simd<float, 16> u_hi = convert<float>(simd<int32_t, 16>((up_b >> 4) & 0x0F)) - 8.0f;
                        g_lo = g_lo * gd; g_hi = g_hi * gd;
                        u_lo = u_lo * ud; u_hi = u_hi * ud;
                        gate_w.template select<16, 1>(b * 32 + 0)  = g_lo;
                        gate_w.template select<16, 1>(b * 32 + 16) = g_hi;
                        up_w.template  select<16, 1>(b * 32 + 0)  = u_lo;
                        up_w.template  select<16, 1>(b * 32 + 16) = u_hi;
                    }

                    float g_dot = reduce<float>(in_f * gate_w, std::plus<>());
                    float u_dot = reduce<float>(in_f * up_w,   std::plus<>());
                    gate_acc[acc_idx] += g_dot;
                    up_acc[acc_idx]   += u_dot;
                    acc_idx = (acc_idx + 1) & 0x7;
                }

                float gate_sum = reduce<float>(gate_acc, std::plus<>());
                float up_sum   = reduce<float>(up_acc,   std::plus<>());

                // SLM: store [gate_sum, up_sum] pair per (row_tid, k_tid). Two floats.
                uint32_t slm_off = (row_tid * K_SPLIT + k_tid) * 2 * sizeof(float);
                simd<float, 2> pair;
                pair[0] = gate_sum;
                pair[1] = up_sum;
                slm_block_store<float, 2>(slm_off, pair);
                // If K_SPLIT > 1 we need the SLM pairs to live at per-slot offset;
                // above matches. Adjust SLM_SIZE if K_SPLIT > 1.
            });
    });
}

// Unfortunately the above submit_moe_gate_up_q4_0_soa lambda uses an SLM layout
// that assumes 2 floats per slot — but slm_init was ROWS*K_SPLIT*4 bytes (not 8).
// To keep the kernel simple and avoid barrier races, we use a single-thread
// per-row variant: K_SPLIT = 1 for the batched MoE path. This still gives a
// substantial speedup over AOS while keeping the SLM layout trivial.

template<int ROWS, int VL, typename InputT = float, typename OutputT = float>
static inline void submit_moe_gate_up_q4_0_soa_k1(
    sycl::queue& queue,
    const sycl::half* gate_sc, const uint8_t* gate_qs,
    const sycl::half* up_sc,   const uint8_t* up_qs,
    const int* expert_indices,
    const InputT* input, OutputT* output,
    int rows_per_batch, int ncols, int n_batch)
{
    constexpr bool bf16_in = std::is_same_v<InputT, uint16_t>;
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    constexpr int BLOCKS_PER_ITER = VL / 32;

    const int blocks_per_row = ncols / 32;
    const int total_rows     = n_batch * rows_per_batch;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::range<1>(total_rows),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int global_row = (int)idx[0];
                const int batch      = global_row / rows_per_batch;
                const int local_row  = global_row % rows_per_batch;
                const int eidx       = expert_indices[batch];

                simd<float, 8> gate_acc = 0.0f;
                simd<float, 8> up_acc   = 0.0f;
                int acc_idx = 0;

                const size_t sc_row_off = (size_t)eidx * rows_per_batch * blocks_per_row
                                        + (size_t)local_row * blocks_per_row;
                const size_t qs_row_off = (size_t)eidx * rows_per_batch * blocks_per_row * 16
                                        + (size_t)local_row * blocks_per_row * 16;

                for (int k_base = 0; k_base < ncols; k_base += VL) {
                    const int blk_base = k_base / 32;

                    simd<float, VL> in_f;
                    if constexpr (bf16_in) {
                        in_f = moe_bf16_load<VL>((const uint16_t*)input + k_base);
                    } else {
                        #pragma unroll
                        for (int c = 0; c < VL / 64; c++) {
                            in_f.template select<64, 1>(c * 64) =
                                block_load<float, 64>((const float*)input + k_base + c * 64);
                        }
                    }

                    simd<uint8_t, VL/2> gp  = block_load<uint8_t, VL/2>(gate_qs + qs_row_off + blk_base * 16);
                    simd<uint8_t, VL/2> up_p = block_load<uint8_t, VL/2>(up_qs   + qs_row_off + blk_base * 16);
                    simd<sycl::half, BLOCKS_PER_ITER> gs =
                        block_load<sycl::half, BLOCKS_PER_ITER>(gate_sc + sc_row_off + blk_base);
                    simd<sycl::half, BLOCKS_PER_ITER> us =
                        block_load<sycl::half, BLOCKS_PER_ITER>(up_sc   + sc_row_off + blk_base);

                    simd<float, VL> gate_w, up_w;
                    #pragma unroll
                    for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                        sycl::half gh = gs[b]; float gd = (float)gh;
                        sycl::half uh = us[b]; float ud = (float)uh;
                        auto gp_b = gp.template select<16, 1>(b * 16);
                        auto up_b = up_p.template select<16, 1>(b * 16);
                        simd<float, 16> g_lo = convert<float>(simd<int32_t, 16>(gp_b & 0x0F)) - 8.0f;
                        simd<float, 16> g_hi = convert<float>(simd<int32_t, 16>((gp_b >> 4) & 0x0F)) - 8.0f;
                        simd<float, 16> u_lo = convert<float>(simd<int32_t, 16>(up_b & 0x0F)) - 8.0f;
                        simd<float, 16> u_hi = convert<float>(simd<int32_t, 16>((up_b >> 4) & 0x0F)) - 8.0f;
                        g_lo = g_lo * gd; g_hi = g_hi * gd;
                        u_lo = u_lo * ud; u_hi = u_hi * ud;
                        gate_w.template select<16, 1>(b * 32 + 0)  = g_lo;
                        gate_w.template select<16, 1>(b * 32 + 16) = g_hi;
                        up_w.template  select<16, 1>(b * 32 + 0)  = u_lo;
                        up_w.template  select<16, 1>(b * 32 + 16) = u_hi;
                    }

                    gate_acc[acc_idx] += reduce<float>(in_f * gate_w, std::plus<>());
                    up_acc[acc_idx]   += reduce<float>(in_f * up_w,   std::plus<>());
                    acc_idx = (acc_idx + 1) & 0x7;
                }

                float gate_sum = reduce<float>(gate_acc, std::plus<>());
                float up_sum   = reduce<float>(up_acc,   std::plus<>());
                float silu_gate = gate_sum / (1.0f + sycl::exp(-gate_sum));
                float result = silu_gate * up_sum;
                if constexpr (bf16_out) {
                    ((uint16_t*)output)[global_row] = sycl::bit_cast<uint16_t>(static_cast<bfloat16>(result));
                } else {
                    ((float*)output)[global_row] = result;
                }
            });
    });
}

// Rows-per-thread variant for MoE gate+up+SwiGLU SOA.
// All rows in this MoE op share the SAME input activation (single-token decode —
// input is broadcast across all selected experts and all per-expert rows), so we
// can load input once per k-iteration and reuse it across ROWS output rows.
// Requires rows_per_batch % ROWS == 0 so all ROWS rows in a group share the same
// (batch, expert) — keeps expert-index lookup out of the hot loop.
template<int ROWS, int VL>
static inline void submit_moe_gate_up_q4_0_soa_rows(
    sycl::queue& queue,
    const sycl::half* gate_sc, const uint8_t* gate_qs,
    const sycl::half* up_sc,   const uint8_t* up_qs,
    const int* expert_indices,
    const float* input, float* output,
    int rows_per_batch, int ncols, int n_batch)
{
    constexpr int BLOCKS_PER_ITER = VL / 32;

    const int blocks_per_row = ncols / 32;
    const int total_rows     = n_batch * rows_per_batch;
    const int num_groups     = total_rows / ROWS;   // caller guarantees divisibility

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::range<1>(num_groups),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int row_start = (int)idx[0] * ROWS;
                const int batch           = row_start / rows_per_batch;
                const int local_row_start = row_start % rows_per_batch;
                const int eidx            = expert_indices[batch];

                float gate_sums[ROWS];
                float up_sums[ROWS];
                #pragma unroll
                for (int r = 0; r < ROWS; r++) { gate_sums[r] = 0.0f; up_sums[r] = 0.0f; }

                const size_t sc_base = (size_t)eidx * rows_per_batch * blocks_per_row
                                     + (size_t)local_row_start * blocks_per_row;
                const size_t qs_base = (size_t)eidx * rows_per_batch * blocks_per_row * 16
                                     + (size_t)local_row_start * blocks_per_row * 16;
                const int sc_row_stride = blocks_per_row;
                const int qs_row_stride = blocks_per_row * 16;

                for (int k_base = 0; k_base < ncols; k_base += VL) {
                    const int blk_base = k_base / 32;

                    // Load input once for this VL slice (shared by all ROWS rows).
                    simd<float, VL> in_f;
                    #pragma unroll
                    for (int c = 0; c < VL / 64; c++) {
                        in_f.template select<64, 1>(c * 64) =
                            block_load<float, 64>(input + k_base + c * 64);
                    }

                    #pragma unroll
                    for (int r = 0; r < ROWS; r++) {
                        simd<uint8_t, VL/2> gp = block_load<uint8_t, VL/2>(
                            gate_qs + qs_base + (size_t)r * qs_row_stride + blk_base * 16);
                        simd<uint8_t, VL/2> up_p = block_load<uint8_t, VL/2>(
                            up_qs   + qs_base + (size_t)r * qs_row_stride + blk_base * 16);
                        simd<sycl::half, BLOCKS_PER_ITER> gs = block_load<sycl::half, BLOCKS_PER_ITER>(
                            gate_sc + sc_base + (size_t)r * sc_row_stride + blk_base);
                        simd<sycl::half, BLOCKS_PER_ITER> us = block_load<sycl::half, BLOCKS_PER_ITER>(
                            up_sc   + sc_base + (size_t)r * sc_row_stride + blk_base);

                        simd<float, VL> gate_w, up_w;
                        #pragma unroll
                        for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                            sycl::half gh = gs[b]; float gd = (float)gh;
                            sycl::half uh = us[b]; float ud = (float)uh;
                            auto gp_b = gp.template select<16, 1>(b * 16);
                            auto up_b = up_p.template select<16, 1>(b * 16);
                            simd<float, 16> g_lo = convert<float>(simd<int32_t, 16>(gp_b & 0x0F)) - 8.0f;
                            simd<float, 16> g_hi = convert<float>(simd<int32_t, 16>((gp_b >> 4) & 0x0F)) - 8.0f;
                            simd<float, 16> u_lo = convert<float>(simd<int32_t, 16>(up_b & 0x0F)) - 8.0f;
                            simd<float, 16> u_hi = convert<float>(simd<int32_t, 16>((up_b >> 4) & 0x0F)) - 8.0f;
                            g_lo = g_lo * gd; g_hi = g_hi * gd;
                            u_lo = u_lo * ud; u_hi = u_hi * ud;
                            gate_w.template select<16, 1>(b * 32 + 0)  = g_lo;
                            gate_w.template select<16, 1>(b * 32 + 16) = g_hi;
                            up_w.template  select<16, 1>(b * 32 + 0)  = u_lo;
                            up_w.template  select<16, 1>(b * 32 + 16) = u_hi;
                        }

                        gate_sums[r] += reduce<float>(in_f * gate_w, std::plus<>());
                        up_sums[r]   += reduce<float>(in_f * up_w,   std::plus<>());
                    }
                }

                #pragma unroll
                for (int r = 0; r < ROWS; r++) {
                    float g = gate_sums[r];
                    float u = up_sums[r];
                    float silu_gate = g / (1.0f + sycl::exp(-g));
                    output[row_start + r] = silu_gate * u;
                }
            });
    });
}

extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_swiglu_q4_0_soa_batched(
    const void* gate_scales, const void* gate_qs,
    const void* up_scales,   const void* up_qs,
    const int* expert_indices,
    const float* input, float* output,
    int rows_per_batch, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        const sycl::half* gsc = (const sycl::half*)gate_scales;
        const uint8_t*    gqs = (const uint8_t*)gate_qs;
        const sycl::half* usc = (const sycl::half*)up_scales;
        const uint8_t*    uqs = (const uint8_t*)up_qs;

        // Cold-DRAM ULT at [rpb=512, ncols=2048, n_batch=8] (q4_0_moe_bw.exe):
        //   K1 VL=512 (prior)        : 93.5  GB/s (71.9% nom / 81.3% real-115)
        //   K1 VL=256                : 101.1 GB/s (77.8% nom / 87.9% real-115)  ← picked
        //   Rows=2 VL=512            : 101.3 GB/s (77.9% nom)
        //   Rows=4 VL=512            : 101.2 GB/s (77.8% nom)
        //   Rows=8 VL=512            :  88.4 GB/s (68.0% nom)   (register spill)
        // Live TPS delta vs VL=512 is within noise (~±0.3 tok/s across 5 runs), but
        // VL=256 has tighter variance and matches ULT signal. Rows>1 kernels were
        // also tested but live unitrace timing showed no win — the activation
        // (single 2 KB) is tiny vs weights (~9 MB) so shared-input reuse across
        // ROWS threads buys nothing; the template stays compiled as reference.
        if (ncols >= 256 && (ncols % 256) == 0) {
            submit_moe_gate_up_q4_0_soa_k1<1, 256>(
                queue, gsc, gqs, usc, uqs,
                expert_indices, input, output,
                rows_per_batch, ncols, n_batch);
        } else {
            std::fprintf(stderr,
                "[LAIATH] moe_gate_up_q4_0_soa_batched: unsupported ncols=%d\n", ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_gate_up_q4_0_soa_batched error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_gate_up_q4_0_soa_batched error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_gate_up_q4_0_soa_batched unknown foreign exception\n");
        return -3;
    }
}

// bf16 I/O variant of gate+up+swiglu
extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_swiglu_q4_0_soa_batched_bf16(
    const void* gate_scales, const void* gate_qs,
    const void* up_scales,   const void* up_qs,
    const int* expert_indices,
    const uint16_t* input, uint16_t* output,
    int rows_per_batch, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        const sycl::half* gsc = (const sycl::half*)gate_scales;
        const uint8_t*    gqs = (const uint8_t*)gate_qs;
        const sycl::half* usc = (const sycl::half*)up_scales;
        const uint8_t*    uqs = (const uint8_t*)up_qs;
        // ULT sweep @ rpb=512/ncols=2048/n_batch=8 (moe_bf16_bw_sweep.cpp):
        //   K1 VL=256 bf16:  94.5 GB/s (72.7% nom) — +4.1% vs f32 VL=256
        //   K1 VL=512 bf16: 102.2 GB/s (78.6% nom) — -0.2% vs f32 VL=256 (MATCH)
        // bf16 prefers VL=512 because the bf16_load shift overhead amortizes
        // better over a longer k-loop iteration (fewer loop iterations).
        if (ncols >= 512 && (ncols % 512) == 0) {
            submit_moe_gate_up_q4_0_soa_k1<1, 512, uint16_t, uint16_t>(
                queue, gsc, gqs, usc, uqs,
                expert_indices, input, output,
                rows_per_batch, ncols, n_batch);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_moe_gate_up_q4_0_soa_k1<1, 256, uint16_t, uint16_t>(
                queue, gsc, gqs, usc, uqs,
                expert_indices, input, output,
                rows_per_batch, ncols, n_batch);
        } else {
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_gate_up_soa_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_gate_up_soa_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_gate_up_soa_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Fused MoE gate+up+SwiGLU PLUS shared-expert dot_sigmoid scalar.
//
// Extension of `submit_moe_gate_up_q4_0_soa_k1<1, VL, uint16_t, uint16_t>` that
// appends one extra ESIMD thread (dispatch with total_rows+1 work items). The
// extra thread computes:
//   s_scalar[0] = 1 / (1 + exp(-Σ gate_inp_shexp[j] * bf16_to_f32(input[j])))
// over the same bf16 input activation that feeds the gate+up+swiglu rows.
// Replaces the standalone `laiath_esimd_dot_sigmoid_bf16` call. Saves one
// kernel launch (~3 µs) and one re-read of input_bf16 (~4 KB from L1).
//
// Design note: since `submit_moe_gate_up_q4_0_soa_k1` uses `parallel_for(
// range<1>(total_rows))` with no explicit work-group grouping, every work
// item is a single ESIMD thread. We keep that structure and branch on
// `global_row == total_rows` for the dot_sigmoid thread. The body mirrors
// `laiath_esimd_dot_sigmoid_bf16` in esimd_elementwise.cpp.
// ============================================================================
template<int VL>
static inline void submit_moe_gate_up_dot_sigmoid_q4_0_soa_bf16(
    sycl::queue& queue,
    const sycl::half* gate_sc, const uint8_t* gate_qs,
    const sycl::half* up_sc,   const uint8_t* up_qs,
    const int* expert_indices,
    const uint16_t* input, uint16_t* output,
    const float* gate_inp_shexp, float* s_scalar,
    int rows_per_batch, int ncols, int n_batch)
{
    constexpr int BLOCKS_PER_ITER = VL / 32;
    constexpr int DOT_VL = 64; // match laiath_esimd_dot_sigmoid_bf16

    const int blocks_per_row = ncols / 32;
    const int total_rows     = n_batch * rows_per_batch;
    // Dispatch one extra work item for the dot_sigmoid thread.
    const int total_work     = total_rows + 1;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::range<1>(total_work),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int global_row = (int)idx[0];

                if (global_row == total_rows) {
                    // --- Extra thread: dot_sigmoid branch ------------------
                    // Mirrors laiath_esimd_dot_sigmoid_bf16 exactly:
                    // block_load<float, 64> + block_load<uint16_t, 64> +
                    // bit-shift, 8 rotating accumulators, single thread.
                    simd<float, 8> partial_sums = 0.0f;
                    int acc_idx = 0;

                    int base = 0;
                    for (; base + DOT_VL <= ncols; base += DOT_VL) {
                        simd<float, DOT_VL> w = block_load<float, DOT_VL>(gate_inp_shexp + base);
                        simd<uint16_t, DOT_VL> raw = block_load<uint16_t, DOT_VL>(input + base);
                        simd<uint32_t, DOT_VL> bits = raw;
                        bits = bits << 16;
                        simd<float, DOT_VL> x = bits.template bit_cast_view<float>();
                        float dot = reduce<float>(w * x, std::plus<>());
                        partial_sums[acc_idx] += dot;
                        acc_idx = (acc_idx + 1) & 0x7;
                    }
                    float sum = reduce<float>(partial_sums, std::plus<>());
                    // Tail (should be empty for ncols multiple of 64).
                    for (int i = base; i < ncols; i++) {
                        float xv = static_cast<float>(sycl::bit_cast<bfloat16>(input[i]));
                        sum += gate_inp_shexp[i] * xv;
                    }
                    s_scalar[0] = 1.0f / (1.0f + sycl::exp(-sum));
                    return;
                }

                // --- Gate+up+SwiGLU row (same as submit_moe_gate_up_q4_0_soa_k1
                //     with ROWS=1, bf16_in=true, bf16_out=true) ----------------
                const int batch     = global_row / rows_per_batch;
                const int local_row = global_row % rows_per_batch;
                const int eidx      = expert_indices[batch];

                simd<float, 8> gate_acc = 0.0f;
                simd<float, 8> up_acc   = 0.0f;
                int acc_idx = 0;

                const size_t sc_row_off = (size_t)eidx * rows_per_batch * blocks_per_row
                                        + (size_t)local_row * blocks_per_row;
                const size_t qs_row_off = (size_t)eidx * rows_per_batch * blocks_per_row * 16
                                        + (size_t)local_row * blocks_per_row * 16;

                for (int k_base = 0; k_base < ncols; k_base += VL) {
                    const int blk_base = k_base / 32;

                    simd<float, VL> in_f = moe_bf16_load<VL>(input + k_base);

                    simd<uint8_t, VL/2> gp  = block_load<uint8_t, VL/2>(gate_qs + qs_row_off + blk_base * 16);
                    simd<uint8_t, VL/2> up_p = block_load<uint8_t, VL/2>(up_qs   + qs_row_off + blk_base * 16);
                    simd<sycl::half, BLOCKS_PER_ITER> gs =
                        block_load<sycl::half, BLOCKS_PER_ITER>(gate_sc + sc_row_off + blk_base);
                    simd<sycl::half, BLOCKS_PER_ITER> us =
                        block_load<sycl::half, BLOCKS_PER_ITER>(up_sc   + sc_row_off + blk_base);

                    simd<float, VL> gate_w, up_w;
                    #pragma unroll
                    for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                        sycl::half gh = gs[b]; float gd = (float)gh;
                        sycl::half uh = us[b]; float ud = (float)uh;
                        auto gp_b = gp.template select<16, 1>(b * 16);
                        auto up_b = up_p.template select<16, 1>(b * 16);
                        simd<float, 16> g_lo = convert<float>(simd<int32_t, 16>(gp_b & 0x0F)) - 8.0f;
                        simd<float, 16> g_hi = convert<float>(simd<int32_t, 16>((gp_b >> 4) & 0x0F)) - 8.0f;
                        simd<float, 16> u_lo = convert<float>(simd<int32_t, 16>(up_b & 0x0F)) - 8.0f;
                        simd<float, 16> u_hi = convert<float>(simd<int32_t, 16>((up_b >> 4) & 0x0F)) - 8.0f;
                        g_lo = g_lo * gd; g_hi = g_hi * gd;
                        u_lo = u_lo * ud; u_hi = u_hi * ud;
                        gate_w.template select<16, 1>(b * 32 + 0)  = g_lo;
                        gate_w.template select<16, 1>(b * 32 + 16) = g_hi;
                        up_w.template  select<16, 1>(b * 32 + 0)  = u_lo;
                        up_w.template  select<16, 1>(b * 32 + 16) = u_hi;
                    }

                    gate_acc[acc_idx] += reduce<float>(in_f * gate_w, std::plus<>());
                    up_acc[acc_idx]   += reduce<float>(in_f * up_w,   std::plus<>());
                    acc_idx = (acc_idx + 1) & 0x7;
                }

                float gate_sum = reduce<float>(gate_acc, std::plus<>());
                float up_sum   = reduce<float>(up_acc,   std::plus<>());
                float silu_gate = gate_sum / (1.0f + sycl::exp(-gate_sum));
                float result = silu_gate * up_sum;
                output[global_row] = sycl::bit_cast<uint16_t>(static_cast<bfloat16>(result));
            });
    });
}

extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_swiglu_dot_sigmoid_q4_0_soa_bf16(
    const void* gate_scales, const void* gate_qs,
    const void* up_scales,   const void* up_qs,
    const int* expert_indices,
    const uint16_t* input, uint16_t* output,
    const float* gate_inp_shexp, float* s_scalar,
    int rows_per_batch, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        const sycl::half* gsc = (const sycl::half*)gate_scales;
        const uint8_t*    gqs = (const uint8_t*)gate_qs;
        const sycl::half* usc = (const sycl::half*)up_scales;
        const uint8_t*    uqs = (const uint8_t*)up_qs;
        // Same VL selection as the non-fused bf16 variant.
        if (ncols >= 512 && (ncols % 512) == 0) {
            submit_moe_gate_up_dot_sigmoid_q4_0_soa_bf16<512>(
                queue, gsc, gqs, usc, uqs,
                expert_indices, input, output,
                gate_inp_shexp, s_scalar,
                rows_per_batch, ncols, n_batch);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_moe_gate_up_dot_sigmoid_q4_0_soa_bf16<256>(
                queue, gsc, gqs, usc, uqs,
                expert_indices, input, output,
                gate_inp_shexp, s_scalar,
                rows_per_batch, ncols, n_batch);
        } else {
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] moe_gate_up_dot_sigmoid_soa_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] moe_gate_up_dot_sigmoid_soa_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_gate_up_dot_sigmoid_soa_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// M-batched variant: same math as above for M input tokens in ONE dispatch.
// Weight is streamed ONCE per (expert, row) tile and fanned out to M tokens.
//
// Inputs:
//   input_bf16:  [M, ncols]    bf16 row-major
//   output_bf16: [M, rows_per_batch] bf16  (gate+up+SwiGLU result per row)
//   s_scalar:    [M]           f32  (sigmoid dot per token)
//   gate_inp_shexp: [ncols]    f32  (shared-expert dot weight, reused)
//
// Dispatch: one work item per (token, row). Extra M work items at the tail
// compute s_scalar[t] via dot_sigmoid(gate_inp_shexp, input[t, :]).
// ============================================================================
template<int VL>
static inline void submit_moe_gate_up_dot_sigmoid_q4_0_soa_bf16_m(
    sycl::queue& queue,
    const sycl::half* gate_sc, const uint8_t* gate_qs,
    const sycl::half* up_sc,   const uint8_t* up_qs,
    const uint16_t* input_bf16, uint16_t* output_bf16,
    const float* gate_inp_shexp, float* s_scalar,
    int rows_per_batch, int ncols, int m)
{
    constexpr int BLOCKS_PER_ITER = VL / 32;
    constexpr int DOT_VL = 64;

    const int blocks_per_row = ncols / 32;
    const int total_rows_per_tok = rows_per_batch;  // single shared expert, n_batch=1
    const int total_row_work = m * total_rows_per_tok;
    // Extra M work items for per-token dot_sigmoid (s_scalar).
    const int total_work = total_row_work + m;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::range<1>(total_work),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                using sycl::ext::oneapi::bfloat16;
                const int gid = (int)idx[0];

                if (gid >= total_row_work) {
                    // --- Per-token dot_sigmoid: s_scalar[t] = sigmoid(gate_inp.input[t]) ---
                    const int tok = gid - total_row_work;
                    const bfloat16* in_bf = reinterpret_cast<const bfloat16*>(
                        input_bf16 + (size_t)tok * ncols);
                    simd<float, 8> partial_sums = 0.0f;
                    int acc_idx = 0;
                    int base = 0;
                    for (; base + DOT_VL <= ncols; base += DOT_VL) {
                        simd<float, DOT_VL> w = block_load<float, DOT_VL>(
                            gate_inp_shexp + base);
                        simd<float, DOT_VL> x = block_load<bfloat16, DOT_VL>(
                            in_bf + base);
                        float dot = reduce<float>(w * x, std::plus<>());
                        partial_sums[acc_idx] += dot;
                        acc_idx = (acc_idx + 1) & 0x7;
                    }
                    float sum = reduce<float>(partial_sums, std::plus<>());
                    for (int i = base; i < ncols; i++) {
                        float xv = static_cast<float>(sycl::bit_cast<bfloat16>(
                            input_bf16[(size_t)tok * ncols + i]));
                        sum += gate_inp_shexp[i] * xv;
                    }
                    s_scalar[tok] = 1.0f / (1.0f + sycl::exp(-sum));
                    return;
                }

                // --- Gate+up+SwiGLU row for (token, local_row). ---
                const int tok       = gid / total_rows_per_tok;
                const int local_row = gid % total_rows_per_tok;

                // Shared expert has a single weight slab — no expert index.
                const size_t sc_row_off = (size_t)local_row * blocks_per_row;
                const size_t qs_row_off = (size_t)local_row * blocks_per_row * 16;

                simd<float, 8> gate_acc = 0.0f;
                simd<float, 8> up_acc   = 0.0f;
                int acc_idx = 0;

                const size_t in_tok_off = (size_t)tok * ncols;
                const bfloat16* in_bf =
                    reinterpret_cast<const bfloat16*>(input_bf16 + in_tok_off);

                for (int k_base = 0; k_base < ncols; k_base += VL) {
                    const int blk_base = k_base / 32;

                    // Input load (native bf16 auto-convert).
                    simd<float, VL> in_f;
                    #pragma unroll
                    for (int c = 0; c < VL / 64; c++) {
                        in_f.template select<64, 1>(c * 64) =
                            block_load<bfloat16, 64>(in_bf + k_base + c * 64);
                    }

                    simd<uint8_t, VL/2> gp =
                        block_load<uint8_t, VL/2>(gate_qs + qs_row_off + blk_base * 16);
                    simd<uint8_t, VL/2> up_p =
                        block_load<uint8_t, VL/2>(up_qs   + qs_row_off + blk_base * 16);
                    simd<sycl::half, BLOCKS_PER_ITER> gs =
                        block_load<sycl::half, BLOCKS_PER_ITER>(gate_sc + sc_row_off + blk_base);
                    simd<sycl::half, BLOCKS_PER_ITER> us =
                        block_load<sycl::half, BLOCKS_PER_ITER>(up_sc   + sc_row_off + blk_base);

                    simd<float, VL> gate_w, up_w;
                    #pragma unroll
                    for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                        sycl::half gh = gs[b]; float gd = (float)gh;
                        sycl::half uh = us[b]; float ud = (float)uh;
                        auto gp_b = gp.template select<16, 1>(b * 16);
                        auto up_b = up_p.template select<16, 1>(b * 16);
                        simd<float, 16> g_lo = convert<float>(simd<int32_t, 16>(gp_b & 0x0F)) - 8.0f;
                        simd<float, 16> g_hi = convert<float>(simd<int32_t, 16>((gp_b >> 4) & 0x0F)) - 8.0f;
                        simd<float, 16> u_lo = convert<float>(simd<int32_t, 16>(up_b & 0x0F)) - 8.0f;
                        simd<float, 16> u_hi = convert<float>(simd<int32_t, 16>((up_b >> 4) & 0x0F)) - 8.0f;
                        g_lo = g_lo * gd; g_hi = g_hi * gd;
                        u_lo = u_lo * ud; u_hi = u_hi * ud;
                        gate_w.template select<16, 1>(b * 32 + 0)  = g_lo;
                        gate_w.template select<16, 1>(b * 32 + 16) = g_hi;
                        up_w.template  select<16, 1>(b * 32 + 0)   = u_lo;
                        up_w.template  select<16, 1>(b * 32 + 16)  = u_hi;
                    }

                    gate_acc[acc_idx] += reduce<float>(in_f * gate_w, std::plus<>());
                    up_acc[acc_idx]   += reduce<float>(in_f * up_w,   std::plus<>());
                    acc_idx = (acc_idx + 1) & 0x7;
                }

                float gate_sum = reduce<float>(gate_acc, std::plus<>());
                float up_sum   = reduce<float>(up_acc,   std::plus<>());
                float silu_gate = gate_sum / (1.0f + sycl::exp(-gate_sum));
                float result = silu_gate * up_sum;
                size_t out_off = (size_t)tok * total_rows_per_tok + local_row;
                output_bf16[out_off] =
                    sycl::bit_cast<uint16_t>(static_cast<bfloat16>(result));
            });
    });
}

extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_swiglu_dot_sigmoid_q4_0_soa_bf16_m(
    const void* gate_scales, const void* gate_qs,
    const void* up_scales,   const void* up_qs,
    const uint16_t* input,      // [m, ncols]
    uint16_t* output,           // [m, rows_per_batch]
    const float* gate_inp_shexp,
    float* s_scalar,            // [m]
    int rows_per_batch, int ncols, int m)
{
    try {
        auto& queue = get_queue();
        const sycl::half* gsc = (const sycl::half*)gate_scales;
        const uint8_t*    gqs = (const uint8_t*)gate_qs;
        const sycl::half* usc = (const sycl::half*)up_scales;
        const uint8_t*    uqs = (const uint8_t*)up_qs;
        if (ncols >= 512 && (ncols % 512) == 0) {
            submit_moe_gate_up_dot_sigmoid_q4_0_soa_bf16_m<512>(
                queue, gsc, gqs, usc, uqs, input, output,
                gate_inp_shexp, s_scalar, rows_per_batch, ncols, m);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_moe_gate_up_dot_sigmoid_q4_0_soa_bf16_m<256>(
                queue, gsc, gqs, usc, uqs, input, output,
                gate_inp_shexp, s_scalar, rows_per_batch, ncols, m);
        } else {
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] moe_gate_up_dot_sigmoid_soa_bf16_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] moe_gate_up_dot_sigmoid_soa_bf16_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_gate_up_dot_sigmoid_soa_bf16_m unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Q4_0 SOA batched per-batch down kernel: each expert reads its own activation
// input + batch*ncols, writes to output + batch*nrows.
// ============================================================================

template<int VL>
static inline void submit_moe_down_q4_0_soa(
    sycl::queue& queue,
    const sycl::half* scales, const uint8_t* qs,
    const int* expert_indices,
    const float* input_base, float* output_base,
    int nrows, int ncols, int n_batch)
{
    constexpr int BLOCKS_PER_ITER = VL / 32;

    const int blocks_per_row = ncols / 32;
    const int total_rows     = n_batch * nrows;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::range<1>(total_rows),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int global_row = (int)idx[0];
                const int batch      = global_row / nrows;
                const int local_row  = global_row % nrows;
                const int eidx       = expert_indices[batch];

                const float* input = input_base + batch * ncols;

                simd<float, 8> partial = 0.0f;
                int acc_idx = 0;

                const size_t sc_row_off = (size_t)eidx * nrows * blocks_per_row
                                        + (size_t)local_row * blocks_per_row;
                const size_t qs_row_off = (size_t)eidx * nrows * blocks_per_row * 16
                                        + (size_t)local_row * blocks_per_row * 16;

                for (int k_base = 0; k_base < ncols; k_base += VL) {
                    const int blk_base = k_base / 32;
                    simd<float, VL> in_f;
                    #pragma unroll
                    for (int c = 0; c < VL / 64; c++) {
                        in_f.template select<64, 1>(c * 64) =
                            block_load<float, 64>(input + k_base + c * 64);
                    }
                    simd<uint8_t, VL/2> p = block_load<uint8_t, VL/2>(qs + qs_row_off + blk_base * 16);
                    simd<sycl::half, BLOCKS_PER_ITER> s =
                        block_load<sycl::half, BLOCKS_PER_ITER>(scales + sc_row_off + blk_base);

                    simd<float, VL> w_f;
                    #pragma unroll
                    for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                        sycl::half sh = s[b]; float d = (float)sh;
                        auto pb = p.template select<16, 1>(b * 16);
                        simd<float, 16> lo = convert<float>(simd<int32_t, 16>(pb & 0x0F)) - 8.0f;
                        simd<float, 16> hi = convert<float>(simd<int32_t, 16>((pb >> 4) & 0x0F)) - 8.0f;
                        lo = lo * d; hi = hi * d;
                        w_f.template select<16, 1>(b * 32 + 0)  = lo;
                        w_f.template select<16, 1>(b * 32 + 16) = hi;
                    }

                    partial[acc_idx] += reduce<float>(in_f * w_f, std::plus<>());
                    acc_idx = (acc_idx + 1) & 0x7;
                }
                output_base[global_row] = reduce<float>(partial, std::plus<>());
            });
    });
}

// Rows-per-thread variant for MoE down SOA. Within a single batch the input
// activation is shared, so ROWS adjacent rows (within the same batch) can reuse
// one input load per k-iteration. Requires nrows % ROWS == 0.
template<int ROWS, int VL, typename InputT = float, typename OutputT = float>
static inline void submit_moe_down_q4_0_soa_rows(
    sycl::queue& queue,
    const sycl::half* scales, const uint8_t* qs,
    const int* expert_indices,
    const InputT* input_base, OutputT* output_base,
    int nrows, int ncols, int n_batch)
{
    constexpr bool bf16_in = std::is_same_v<InputT, uint16_t>;
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    constexpr int BLOCKS_PER_ITER = VL / 32;

    const int blocks_per_row = ncols / 32;
    const int total_rows     = n_batch * nrows;
    const int num_groups     = total_rows / ROWS;   // caller guarantees divisibility

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::range<1>(num_groups),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int row_start       = (int)idx[0] * ROWS;
                const int batch           = row_start / nrows;
                const int local_row_start = row_start % nrows;
                const int eidx            = expert_indices[batch];

                const InputT* input = input_base + batch * ncols;

                float sums[ROWS];
                #pragma unroll
                for (int r = 0; r < ROWS; r++) sums[r] = 0.0f;

                const size_t sc_base = (size_t)eidx * nrows * blocks_per_row
                                     + (size_t)local_row_start * blocks_per_row;
                const size_t qs_base = (size_t)eidx * nrows * blocks_per_row * 16
                                     + (size_t)local_row_start * blocks_per_row * 16;
                const int sc_row_stride = blocks_per_row;
                const int qs_row_stride = blocks_per_row * 16;

                for (int k_base = 0; k_base < ncols; k_base += VL) {
                    const int blk_base = k_base / 32;

                    simd<float, VL> in_f;
                    if constexpr (bf16_in) {
                        in_f = moe_bf16_load<VL>((const uint16_t*)input + k_base);
                    } else {
                        #pragma unroll
                        for (int c = 0; c < VL / 64; c++) {
                            in_f.template select<64, 1>(c * 64) =
                                block_load<float, 64>((const float*)input + k_base + c * 64);
                        }
                    }

                    #pragma unroll
                    for (int r = 0; r < ROWS; r++) {
                        simd<uint8_t, VL/2> p = block_load<uint8_t, VL/2>(
                            qs + qs_base + (size_t)r * qs_row_stride + blk_base * 16);
                        simd<sycl::half, BLOCKS_PER_ITER> s = block_load<sycl::half, BLOCKS_PER_ITER>(
                            scales + sc_base + (size_t)r * sc_row_stride + blk_base);

                        simd<float, VL> w_f;
                        #pragma unroll
                        for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                            sycl::half sh = s[b]; float d = (float)sh;
                            auto pb = p.template select<16, 1>(b * 16);
                            simd<float, 16> lo = convert<float>(simd<int32_t, 16>(pb & 0x0F)) - 8.0f;
                            simd<float, 16> hi = convert<float>(simd<int32_t, 16>((pb >> 4) & 0x0F)) - 8.0f;
                            lo = lo * d; hi = hi * d;
                            w_f.template select<16, 1>(b * 32 + 0)  = lo;
                            w_f.template select<16, 1>(b * 32 + 16) = hi;
                        }

                        sums[r] += reduce<float>(in_f * w_f, std::plus<>());
                    }
                }

                #pragma unroll
                for (int r = 0; r < ROWS; r++) {
                    if constexpr (bf16_out) {
                        ((uint16_t*)output_base)[row_start + r] =
                            sycl::bit_cast<uint16_t>(static_cast<bfloat16>(sums[r]));
                    } else {
                        ((float*)output_base)[row_start + r] = sums[r];
                    }
                }
            });
    });
}

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_0_soa_batched(
    const void* scales, const void* qs,
    const int* expert_indices,
    const float* input_base, float* output_base,
    int nrows, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        const sycl::half* sc  = (const sycl::half*)scales;
        const uint8_t*    qsp = (const uint8_t*)qs;

        const bool can_rows4 = (nrows % 4) == 0;
        if (can_rows4 && ncols >= 512 && (ncols % 512) == 0) {
            submit_moe_down_q4_0_soa_rows<4, 512>(queue, sc, qsp,
                expert_indices, input_base, output_base, nrows, ncols, n_batch);
        } else if (can_rows4 && ncols >= 256 && (ncols % 256) == 0) {
            submit_moe_down_q4_0_soa_rows<4, 256>(queue, sc, qsp,
                expert_indices, input_base, output_base, nrows, ncols, n_batch);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_moe_down_q4_0_soa<512>(queue, sc, qsp,
                expert_indices, input_base, output_base, nrows, ncols, n_batch);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_moe_down_q4_0_soa<256>(queue, sc, qsp,
                expert_indices, input_base, output_base, nrows, ncols, n_batch);
        } else {
            std::fprintf(stderr,
                "[LAIATH] moe_down_q4_0_soa_batched: unsupported ncols=%d\n", ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_down_q4_0_soa_batched error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_down_q4_0_soa_batched error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_down_q4_0_soa_batched unknown foreign exception\n");
        return -3;
    }
}

// bf16 I/O variant of down batched
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_0_soa_batched_bf16(
    const void* scales, const void* qs,
    const int* expert_indices,
    const uint16_t* input_base, uint16_t* output_base,
    int nrows, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        const sycl::half* sc  = (const sycl::half*)scales;
        const uint8_t*    qsp = (const uint8_t*)qs;

        const bool can_rows4 = (nrows % 4) == 0;
        if (can_rows4 && ncols >= 512 && (ncols % 512) == 0) {
            submit_moe_down_q4_0_soa_rows<4, 512, uint16_t, uint16_t>(queue, sc, qsp,
                expert_indices, input_base, output_base, nrows, ncols, n_batch);
        } else if (can_rows4 && ncols >= 256 && (ncols % 256) == 0) {
            submit_moe_down_q4_0_soa_rows<4, 256, uint16_t, uint16_t>(queue, sc, qsp,
                expert_indices, input_base, output_base, nrows, ncols, n_batch);
        } else {
            std::fprintf(stderr,
                "[LAIATH] moe_down_soa_bf16: unsupported ncols=%d\n", ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_down_soa_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_down_soa_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_down_soa_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Design A: 2D (token × expert_row) grid variants of the Q4_0 SOA batched MoE
// kernels. Per-(t, e, row) math is bit-identical to the single-token kernels
// (submit_moe_gate_up_q4_0_soa_k1 / submit_moe_down_q4_0_soa_rows), with an
// extra outer token dim on the workgroup range. No in-kernel token loop; the
// EU array runs (M × n_used × rows_per_batch) work items in parallel. When
// two work items on the same subslice map to the same expert they share the
// expert's Q4_0 pages in L3 — this is where the BW amortization comes from.
//
// Input/output shapes at M tokens:
//   expert_indices[M, n_batch]
//   gate/up: input_bf16 [M, ncols],
//            output_bf16 [M, n_batch * rows_per_batch]  (== [M, n_used*inter])
//   down:    input_base [M, n_batch * ncols_in],
//            output_base [M, n_batch * nrows]           (== [M, n_used*hidden])
// Caller (laiath_moe_fused_m) builds expert_indices as [M, n_batch] and
// lays out batch_act/batch_down buffers with a [M, ...] stride.
// ============================================================================

template<int ROWS, int VL, typename InputT = float, typename OutputT = float>
static inline void submit_moe_gate_up_q4_0_soa_k1_m(
    sycl::queue& queue,
    const sycl::half* gate_sc, const uint8_t* gate_qs,
    const sycl::half* up_sc,   const uint8_t* up_qs,
    const int* expert_indices,   // [m * n_batch] flat
    const InputT* input,         // [m * ncols]
    OutputT* output,             // [m * n_batch * rows_per_batch]
    int rows_per_batch, int ncols, int n_batch, int m)
{
    constexpr bool bf16_in = std::is_same_v<InputT, uint16_t>;
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    constexpr int BLOCKS_PER_ITER = VL / 32;

    const int blocks_per_row      = ncols / 32;
    const int total_rows_per_tok  = n_batch * rows_per_batch;
    const int total_work          = m * total_rows_per_tok;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::range<1>(total_work),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int gw        = (int)idx[0];
                const int tok       = gw / total_rows_per_tok;
                const int within    = gw % total_rows_per_tok;
                const int batch     = within / rows_per_batch;
                const int local_row = within % rows_per_batch;
                const int eidx      = expert_indices[tok * n_batch + batch];

                simd<float, 8> gate_acc = 0.0f;
                simd<float, 8> up_acc   = 0.0f;
                int acc_idx = 0;

                const size_t sc_row_off = (size_t)eidx * rows_per_batch * blocks_per_row
                                        + (size_t)local_row * blocks_per_row;
                const size_t qs_row_off = (size_t)eidx * rows_per_batch * blocks_per_row * 16
                                        + (size_t)local_row * blocks_per_row * 16;
                const size_t in_tok_off = (size_t)tok * ncols;

                for (int k_base = 0; k_base < ncols; k_base += VL) {
                    const int blk_base = k_base / 32;

                    simd<float, VL> in_f;
                    if constexpr (bf16_in) {
                        in_f = moe_bf16_load<VL>((const uint16_t*)input + in_tok_off + k_base);
                    } else {
                        #pragma unroll
                        for (int c = 0; c < VL / 64; c++) {
                            in_f.template select<64, 1>(c * 64) =
                                block_load<float, 64>((const float*)input + in_tok_off + k_base + c * 64);
                        }
                    }

                    simd<uint8_t, VL/2> gp  = block_load<uint8_t, VL/2>(gate_qs + qs_row_off + blk_base * 16);
                    simd<uint8_t, VL/2> up_p = block_load<uint8_t, VL/2>(up_qs   + qs_row_off + blk_base * 16);
                    simd<sycl::half, BLOCKS_PER_ITER> gs =
                        block_load<sycl::half, BLOCKS_PER_ITER>(gate_sc + sc_row_off + blk_base);
                    simd<sycl::half, BLOCKS_PER_ITER> us =
                        block_load<sycl::half, BLOCKS_PER_ITER>(up_sc   + sc_row_off + blk_base);

                    simd<float, VL> gate_w, up_w;
                    #pragma unroll
                    for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                        sycl::half gh = gs[b]; float gd = (float)gh;
                        sycl::half uh = us[b]; float ud = (float)uh;
                        auto gp_b = gp.template select<16, 1>(b * 16);
                        auto up_b = up_p.template select<16, 1>(b * 16);
                        simd<float, 16> g_lo = convert<float>(simd<int32_t, 16>(gp_b & 0x0F)) - 8.0f;
                        simd<float, 16> g_hi = convert<float>(simd<int32_t, 16>((gp_b >> 4) & 0x0F)) - 8.0f;
                        simd<float, 16> u_lo = convert<float>(simd<int32_t, 16>(up_b & 0x0F)) - 8.0f;
                        simd<float, 16> u_hi = convert<float>(simd<int32_t, 16>((up_b >> 4) & 0x0F)) - 8.0f;
                        g_lo = g_lo * gd; g_hi = g_hi * gd;
                        u_lo = u_lo * ud; u_hi = u_hi * ud;
                        gate_w.template select<16, 1>(b * 32 + 0)  = g_lo;
                        gate_w.template select<16, 1>(b * 32 + 16) = g_hi;
                        up_w.template  select<16, 1>(b * 32 + 0)  = u_lo;
                        up_w.template  select<16, 1>(b * 32 + 16) = u_hi;
                    }

                    gate_acc[acc_idx] += reduce<float>(in_f * gate_w, std::plus<>());
                    up_acc[acc_idx]   += reduce<float>(in_f * up_w,   std::plus<>());
                    acc_idx = (acc_idx + 1) & 0x7;
                }

                float gate_sum = reduce<float>(gate_acc, std::plus<>());
                float up_sum   = reduce<float>(up_acc,   std::plus<>());
                float silu_gate = gate_sum / (1.0f + sycl::exp(-gate_sum));
                float result = silu_gate * up_sum;
                const size_t out_off = (size_t)tok * total_rows_per_tok + within;
                if constexpr (bf16_out) {
                    ((uint16_t*)output)[out_off] = sycl::bit_cast<uint16_t>(static_cast<bfloat16>(result));
                } else {
                    ((float*)output)[out_off] = result;
                }
            });
    });
}

template<int ROWS, int VL, typename InputT = float, typename OutputT = float>
static inline void submit_moe_down_q4_0_soa_rows_m(
    sycl::queue& queue,
    const sycl::half* scales, const uint8_t* qs,
    const int* expert_indices,   // [m * n_batch]
    const InputT* input_base,    // [m * n_batch * ncols]
    OutputT* output_base,        // [m * n_batch * nrows]
    int nrows, int ncols, int n_batch, int m)
{
    constexpr bool bf16_in = std::is_same_v<InputT, uint16_t>;
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    constexpr int BLOCKS_PER_ITER = VL / 32;

    const int blocks_per_row     = ncols / 32;
    const int total_rows_per_tok = n_batch * nrows;
    const int num_groups_per_tok = total_rows_per_tok / ROWS;
    const int total_groups       = m * num_groups_per_tok;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::range<1>(total_groups),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int gid             = (int)idx[0];
                const int tok             = gid / num_groups_per_tok;
                const int grp_within      = gid % num_groups_per_tok;
                const int row_start       = grp_within * ROWS;
                const int batch           = row_start / nrows;
                const int local_row_start = row_start % nrows;
                const int eidx            = expert_indices[tok * n_batch + batch];

                // Per-token per-batch input stride.
                const InputT* input = input_base + ((size_t)tok * n_batch + batch) * ncols;

                float sums[ROWS];
                #pragma unroll
                for (int r = 0; r < ROWS; r++) sums[r] = 0.0f;

                const size_t sc_base = (size_t)eidx * nrows * blocks_per_row
                                     + (size_t)local_row_start * blocks_per_row;
                const size_t qs_base = (size_t)eidx * nrows * blocks_per_row * 16
                                     + (size_t)local_row_start * blocks_per_row * 16;
                const int sc_row_stride = blocks_per_row;
                const int qs_row_stride = blocks_per_row * 16;

                for (int k_base = 0; k_base < ncols; k_base += VL) {
                    const int blk_base = k_base / 32;

                    simd<float, VL> in_f;
                    if constexpr (bf16_in) {
                        in_f = moe_bf16_load<VL>((const uint16_t*)input + k_base);
                    } else {
                        #pragma unroll
                        for (int c = 0; c < VL / 64; c++) {
                            in_f.template select<64, 1>(c * 64) =
                                block_load<float, 64>((const float*)input + k_base + c * 64);
                        }
                    }

                    #pragma unroll
                    for (int r = 0; r < ROWS; r++) {
                        simd<uint8_t, VL/2> p = block_load<uint8_t, VL/2>(
                            qs + qs_base + (size_t)r * qs_row_stride + blk_base * 16);
                        simd<sycl::half, BLOCKS_PER_ITER> s = block_load<sycl::half, BLOCKS_PER_ITER>(
                            scales + sc_base + (size_t)r * sc_row_stride + blk_base);

                        simd<float, VL> w_f;
                        #pragma unroll
                        for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                            sycl::half sh = s[b]; float d = (float)sh;
                            auto pb = p.template select<16, 1>(b * 16);
                            simd<float, 16> lo = convert<float>(simd<int32_t, 16>(pb & 0x0F)) - 8.0f;
                            simd<float, 16> hi = convert<float>(simd<int32_t, 16>((pb >> 4) & 0x0F)) - 8.0f;
                            lo = lo * d; hi = hi * d;
                            w_f.template select<16, 1>(b * 32 + 0)  = lo;
                            w_f.template select<16, 1>(b * 32 + 16) = hi;
                        }

                        sums[r] += reduce<float>(in_f * w_f, std::plus<>());
                    }
                }

                const size_t out_base = (size_t)tok * total_rows_per_tok + row_start;
                #pragma unroll
                for (int r = 0; r < ROWS; r++) {
                    if constexpr (bf16_out) {
                        ((uint16_t*)output_base)[out_base + r] =
                            sycl::bit_cast<uint16_t>(static_cast<bfloat16>(sums[r]));
                    } else {
                        ((float*)output_base)[out_base + r] = sums[r];
                    }
                }
            });
    });
}

// ============================================================================
// Public FFI — M-batched gate+up+SwiGLU (bf16 I/O, Q4_0 SOA).
// Same math as laiath_esimd_moe_gate_up_swiglu_q4_0_soa_batched_bf16 called M
// times, in a single kernel launch. Expert indices lay out as [M, n_batch].
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_swiglu_q4_0_soa_batched_bf16_m(
    const void* gate_scales, const void* gate_qs,
    const void* up_scales,   const void* up_qs,
    const int* expert_indices,     // [m * n_batch]
    const uint16_t* input,         // [m * ncols]
    uint16_t* output,              // [m * n_batch * rows_per_batch]
    int rows_per_batch, int ncols, int n_batch, int m)
{
    try {
        auto& queue = get_queue();
        const sycl::half* gsc = (const sycl::half*)gate_scales;
        const uint8_t*    gqs = (const uint8_t*)gate_qs;
        const sycl::half* usc = (const sycl::half*)up_scales;
        const uint8_t*    uqs = (const uint8_t*)up_qs;

        if (ncols >= 512 && (ncols % 512) == 0) {
            submit_moe_gate_up_q4_0_soa_k1_m<1, 512, uint16_t, uint16_t>(
                queue, gsc, gqs, usc, uqs,
                expert_indices, input, output,
                rows_per_batch, ncols, n_batch, m);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_moe_gate_up_q4_0_soa_k1_m<1, 256, uint16_t, uint16_t>(
                queue, gsc, gqs, usc, uqs,
                expert_indices, input, output,
                rows_per_batch, ncols, n_batch, m);
        } else {
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_gate_up_soa_bf16_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_gate_up_soa_bf16_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_gate_up_soa_bf16_m unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Public FFI — M-batched down projection (bf16 I/O, Q4_0 SOA).
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_0_soa_batched_bf16_m(
    const void* scales, const void* qs,
    const int* expert_indices,     // [m * n_batch]
    const uint16_t* input_base,    // [m * n_batch * ncols]
    uint16_t* output_base,         // [m * n_batch * nrows]
    int nrows, int ncols, int n_batch, int m)
{
    try {
        auto& queue = get_queue();
        const sycl::half* sc  = (const sycl::half*)scales;
        const uint8_t*    qsp = (const uint8_t*)qs;

        const bool can_rows4 = (nrows % 4) == 0;
        if (can_rows4 && ncols >= 512 && (ncols % 512) == 0) {
            submit_moe_down_q4_0_soa_rows_m<4, 512, uint16_t, uint16_t>(queue, sc, qsp,
                expert_indices, input_base, output_base, nrows, ncols, n_batch, m);
        } else if (can_rows4 && ncols >= 256 && (ncols % 256) == 0) {
            submit_moe_down_q4_0_soa_rows_m<4, 256, uint16_t, uint16_t>(queue, sc, qsp,
                expert_indices, input_base, output_base, nrows, ncols, n_batch, m);
        } else {
            std::fprintf(stderr,
                "[LAIATH] moe_down_soa_bf16_m: unsupported ncols=%d\n", ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_down_soa_bf16_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_down_soa_bf16_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_down_soa_bf16_m unknown foreign exception\n");
        return -3;
    }
}
