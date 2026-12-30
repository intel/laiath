// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ESIMD MoE batched kernels: Q4_K gate+up+swiglu fused, Q5_K/Q6_K/Q4_K down projection.
//
// Replaces the SYCL sub-group (SIMD=16) batched kernels with ESIMD block_load
// + SIMD dequant following the xe2-esimd-gemv pattern.
//
// Q4_K block (256 elements, 144 bytes):
//   d(fp16) + dmin(fp16) + scales(12 bytes, packed 6-bit) + qs(128 bytes, nibbles)
//   weight = nibble * d * scale - dmin * min
//
// Q5_K block (256 elements, 176 bytes):
//   d(fp16) + dmin(fp16) + scales(12) + qh(32) + qs(128)
//   weight = (nibble | (high_bit << 4)) * d * scale - dmin * min
//
// Q6_K block (256 elements, 210 bytes):
//   ql(128) + qh(64) + scales:i8(16) + d(fp16)
//   weight = ((ql_lo | (qh_bits << 4)) - 32) * d * scale
//   16 sub-blocks of 16 weights; NO dmin; signed int8 scales.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include <utility>
#include "ffi.h"

using namespace sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

extern sycl::queue& get_queue();

static constexpr int QK_K = 256;
static constexpr int Q4K_BLOCK_BYTES = 144;
static constexpr int Q5K_BLOCK_BYTES = 176;
static constexpr int Q6K_BLOCK_BYTES = 210;

// Decode Q4_K scales (same logic, scalar — only 8 values per block)
static inline void decode_q4k_scales(const uint8_t* scales, float sc[8], float mn[8]) {
    for (int j = 0; j < 4; j++) {
        sc[j] = (float)(scales[j] & 63);
        mn[j] = (float)(scales[j + 4] & 63);
    }
    for (int j = 4; j < 8; j++) {
        int j4 = j - 4;
        sc[j] = (float)((scales[j + 4] & 0x0F) | ((scales[j4] >> 6) << 4));
        mn[j] = (float)((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

// ESIMD Q4_K dot product for one block (256 elements)
// Returns dot(dequant(block), input_slice)
// Templated on InputT: float (default, backward-compatible) or bf16.
// When InputT=bf16, block_load<bf16, 32> returns simd<float, 32> via
// hardware auto-upcast on Intel ESIMD — no manual conversion needed.
template<typename InputT = float>
static inline float esimd_q4k_dot(
    const uint8_t* blk, const InputT* input, int col_base)
{
    float d = (float)(*(const sycl::half*)(blk));
    float dmin = (float)(*(const sycl::half*)(blk + 2));
    const uint8_t* scales = blk + 4;
    const uint8_t* qs = blk + 16;

    float sc[8], mn[8];
    decode_q4k_scales(scales, sc, mn);

    float sum = 0.0f;

    // 4 chunks of 32 qs bytes, each covering 64 elements (lo+hi nibble)
    #pragma unroll
    for (int chunk = 0; chunk < 4; chunk++) {
        int is_lo = 2 * chunk;
        int is_hi = 2 * chunk + 1;
        float d_sc_lo = d * sc[is_lo], d_mn_lo = dmin * mn[is_lo];
        float d_sc_hi = d * sc[is_hi], d_mn_hi = dmin * mn[is_hi];

        // Load 32 packed bytes (64 nibbles)
        simd<uint8_t, 32> packed = block_load<uint8_t, 32>(
            qs + chunk * 32, properties{alignment<1>});

        // Extract nibbles
        simd<float, 32> lo = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        simd<float, 32> hi = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));

        // Dequant: w_lo = nibble * d * scale - dmin * min
        lo = lo * d_sc_lo - d_mn_lo;
        hi = hi * d_sc_hi - d_mn_hi;

        // Load input for both sub-blocks (64 elements).
        // block_load<bf16, 32> returns simd<float, 32> (hw auto-upcast).
        // block_load<float, 32> returns simd<float, 32> (unchanged).
        simd<float, 32> in_lo = block_load<InputT, 32>(input + col_base + is_lo * 32);
        simd<float, 32> in_hi = block_load<InputT, 32>(input + col_base + is_hi * 32);

        sum += detail::sum<float, float, 32>(lo * in_lo);
        sum += detail::sum<float, float, 32>(hi * in_hi);
    }

    return sum;
}

// ============================================================================
// ESIMD MoE gate+up+SwiGLU fused (Q4_K batched)
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_swiglu_q4k_batched(
    const void* gate_base, const void* up_base,
    const int* expert_indices,
    long long gate_stride, long long up_stride,
    const float* input, float* output,
    int rows_per_batch, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        int total_rows = n_batch * rows_per_batch;
        int blocks_per_row = ncols / QK_K;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_rows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int global_row = (int)idx[0];
                    int batch = global_row / rows_per_batch;
                    int local_row = global_row % rows_per_batch;
                    int eidx = expert_indices[batch];

                    const uint8_t* gate_row = (const uint8_t*)gate_base
                        + (long long)eidx * gate_stride
                        + (long long)local_row * blocks_per_row * Q4K_BLOCK_BYTES;
                    const uint8_t* up_row = (const uint8_t*)up_base
                        + (long long)eidx * up_stride
                        + (long long)local_row * blocks_per_row * Q4K_BLOCK_BYTES;

                    float gate_sum = 0.0f;
                    float up_sum = 0.0f;

                    for (int b = 0; b < blocks_per_row; b++) {
                        int col = b * QK_K;
                        gate_sum += esimd_q4k_dot(gate_row + b * Q4K_BLOCK_BYTES, input, col);
                        up_sum += esimd_q4k_dot(up_row + b * Q4K_BLOCK_BYTES, input, col);
                    }

                    // SwiGLU: silu(gate) * up
                    float silu_gate = gate_sum / (1.0f + sycl::exp(-gate_sum));
                    output[global_row] = silu_gate * up_sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_gate_up error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_gate_up error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_gate_up unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// bf16-input variant of Q4_K AOS gate+up+SwiGLU batched.
// Input is bf16 (uint16_t*), cast to bf16 for hardware auto-upcast via
// esimd_q4k_dot<bf16>. Output stays f32 (SwiGLU accumulation in f32).
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_swiglu_q4k_batched_bf16in(
    const void* gate_base, const void* up_base,
    const int* expert_indices,
    long long gate_stride, long long up_stride,
    const uint16_t* input, float* output,
    int rows_per_batch, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        int total_rows = n_batch * rows_per_batch;
        int blocks_per_row = ncols / QK_K;
        const bf16* in_bf = reinterpret_cast<const bf16*>(input);

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_rows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int global_row = (int)idx[0];
                    int batch = global_row / rows_per_batch;
                    int local_row = global_row % rows_per_batch;
                    int eidx = expert_indices[batch];

                    const uint8_t* gate_row = (const uint8_t*)gate_base
                        + (long long)eidx * gate_stride
                        + (long long)local_row * blocks_per_row * Q4K_BLOCK_BYTES;
                    const uint8_t* up_row = (const uint8_t*)up_base
                        + (long long)eidx * up_stride
                        + (long long)local_row * blocks_per_row * Q4K_BLOCK_BYTES;

                    float gate_sum = 0.0f;
                    float up_sum = 0.0f;

                    for (int b = 0; b < blocks_per_row; b++) {
                        int col = b * QK_K;
                        gate_sum += esimd_q4k_dot<bf16>(gate_row + b * Q4K_BLOCK_BYTES, in_bf, col);
                        up_sum += esimd_q4k_dot<bf16>(up_row + b * Q4K_BLOCK_BYTES, in_bf, col);
                    }

                    // SwiGLU: silu(gate) * up
                    float silu_gate = gate_sum / (1.0f + sycl::exp(-gate_sum));
                    output[global_row] = silu_gate * up_sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_gate_up_bf16in error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_gate_up_bf16in error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_gate_up_bf16in unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD Q5_K batched matvec for MoE down projection
// ============================================================================

// Q5_K block: d(2) + dmin(2) + scales(12) + qh(32) + qs(128) = 176 bytes
// Templated on InputT: float (default, backward-compatible) or bf16.
// When InputT=bf16, block_load<bf16, 32> returns simd<float, 32> via
// hardware auto-upcast on Intel ESIMD — no manual conversion needed.
template<typename InputT = float>
static inline float esimd_q5k_dot(
    const uint8_t* blk, const InputT* input, int col_base)
{
    float d = (float)(*(const sycl::half*)(blk));
    float dmin = (float)(*(const sycl::half*)(blk + 2));
    const uint8_t* scales = blk + 4;
    const uint8_t* qh = blk + 16;   // 32 bytes of high bits
    const uint8_t* qs = blk + 48;   // 128 bytes of low nibbles

    float sc[8], mn[8];
    decode_q4k_scales(scales, sc, mn);  // Same scale format as Q4_K

    float sum = 0.0f;

    #pragma unroll
    for (int chunk = 0; chunk < 4; chunk++) {
        int is_lo = 2 * chunk;
        int is_hi = 2 * chunk + 1;
        float d_sc_lo = d * sc[is_lo], d_mn_lo = dmin * mn[is_lo];
        float d_sc_hi = d * sc[is_hi], d_mn_hi = dmin * mn[is_hi];

        simd<uint8_t, 32> packed = block_load<uint8_t, 32>(
            qs + chunk * 32, properties{alignment<1>});

        // Q5_K: 5-bit = 4-bit nibble + 1 high bit from qh
        // Bit positions: chunk 0 → bits 0,1; chunk 1 → bits 2,3; etc.
        simd<uint8_t, 32> qh_bytes = block_load<uint8_t, 32>(
            qh, properties{alignment<1>});

        // Extract high bit: lo uses bit (chunk*2), hi uses bit (chunk*2+1)
        simd<int32_t, 32> qh_lo_bit = (qh_bytes >> (chunk * 2)) & 0x01;
        simd<int32_t, 32> qh_hi_bit = (qh_bytes >> (chunk * 2 + 1)) & 0x01;

        // 5-bit: (lo_nibble + 16*high_bit) * d_scale - dmin*min
        simd<float, 32> lo_f = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        simd<float, 32> hi_f = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
        simd<float, 32> qh_lo_f = convert<float>(qh_lo_bit) * 16.0f;
        simd<float, 32> qh_hi_f = convert<float>(qh_hi_bit) * 16.0f;

        simd<float, 32> lo = (lo_f + qh_lo_f) * d_sc_lo - d_mn_lo;
        simd<float, 32> hi = (hi_f + qh_hi_f) * d_sc_hi - d_mn_hi;

        // block_load<bf16, 32> returns simd<float, 32> (hw auto-upcast).
        // block_load<float, 32> returns simd<float, 32> (unchanged).
        simd<float, 32> in_lo = block_load<InputT, 32>(input + col_base + is_lo * 32);
        simd<float, 32> in_hi = block_load<InputT, 32>(input + col_base + is_hi * 32);

        sum += detail::sum<float, float, 32>(lo * in_lo);
        sum += detail::sum<float, float, 32>(hi * in_hi);
    }

    return sum;
}

// ============================================================================
// ESIMD Q4_K SOA dot product — reads from split (d, dmin, scales, qs) arrays
// ============================================================================
// Each block's qs are now contiguous (128 bytes), enabling a single aligned
// block_load<uint8_t, 128> per block instead of loading within a 144-byte stride.
// Templated on InputT: float (default, backward-compatible) or bf16.
// When InputT=bf16, block_load<bf16, 32> returns simd<float, 32> via
// hardware auto-upcast on Intel ESIMD — no manual conversion needed.
template<typename InputT = float>
static inline float esimd_q4k_dot_soa(
    const sycl::half* d_ptr,
    const sycl::half* dmin_ptr,
    const uint8_t*    scales_ptr,
    const uint8_t*    qs_ptr,
    const InputT*     input,
    int               col_base)
{
    float d    = (float)(*d_ptr);
    float dmin = (float)(*dmin_ptr);

    float sc[8], mn[8];
    decode_q4k_scales(scales_ptr, sc, mn);

    float sum = 0.0f;

    // 4 chunks × 32 bytes nibbles = 128 bytes total per block.
    // qs for consecutive blocks are contiguous, so chunk offsets are simply
    // chunk*32 within the 128-byte qs region for this block.
    #pragma unroll
    for (int chunk = 0; chunk < 4; chunk++) {
        int is_lo = 2 * chunk;
        int is_hi = 2 * chunk + 1;
        float d_sc_lo = d * sc[is_lo], d_mn_lo = dmin * mn[is_lo];
        float d_sc_hi = d * sc[is_hi], d_mn_hi = dmin * mn[is_hi];

        // Aligned 32-byte load from contiguous qs region.
        simd<uint8_t, 32> packed = block_load<uint8_t, 32>(
            qs_ptr + chunk * 32, properties{alignment<32>});

        simd<float, 32> lo = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        simd<float, 32> hi = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));

        lo = lo * d_sc_lo - d_mn_lo;
        hi = hi * d_sc_hi - d_mn_hi;

        // block_load<bf16, 32> returns simd<float, 32> (hw auto-upcast).
        // block_load<float, 32> returns simd<float, 32> (unchanged).
        simd<float, 32> in_lo = block_load<InputT, 32>(input + col_base + is_lo * 32);
        simd<float, 32> in_hi = block_load<InputT, 32>(input + col_base + is_hi * 32);

        sum += detail::sum<float, float, 32>(lo * in_lo);
        sum += detail::sum<float, float, 32>(hi * in_hi);
    }

    return sum;
}

// ============================================================================
// Fused Q4_K SOA dot: computes gate_dot and up_dot for the SAME input block,
// sharing the 256-element bf16 input load across both dot products. This
// amortizes the input bandwidth (the activation vector is small enough to
// stay in registers, but was being re-fetched by the compiler when each
// dot was a separate helper call).
//
// Accumulation strategy: FMA into persistent simd<float, 32> accumulators
// (gate_acc, up_acc) passed by reference across block iterations. Final
// reduction happens once after all blocks are done, instead of 4 tree-reduces
// per chunk × 4 chunks × N blocks per thread.
//
// Order of operations per chunk:
//   1. Load gate qs and up qs (weights, DRAM).
//   2. Load 64 bf16 input elements (L1-cacheable, shared).
//   3. Decode both weights, FMA into two wide accumulators.
// ============================================================================
template<typename InputT = float>
static inline void esimd_q4k_dot_soa_fused(
    const sycl::half* gd_ptr,    const sycl::half* gdmin_ptr,
    const uint8_t*    gsc_ptr,   const uint8_t*    gqs_ptr,
    const sycl::half* ud_ptr,    const sycl::half* udmin_ptr,
    const uint8_t*    usc_ptr,   const uint8_t*    uqs_ptr,
    const InputT*     input,
    int               col_base,
    simd<float, 32>&  gate_acc,
    simd<float, 32>&  up_acc)
{
    float gd    = (float)(*gd_ptr);
    float gdmin = (float)(*gdmin_ptr);
    float ud    = (float)(*ud_ptr);
    float udmin = (float)(*udmin_ptr);

    float gsc[8], gmn[8], usc[8], umn[8];
    decode_q4k_scales(gsc_ptr, gsc, gmn);
    decode_q4k_scales(usc_ptr, usc, umn);

    simd<float, 32> g = gate_acc;
    simd<float, 32> u = up_acc;

    #pragma unroll
    for (int chunk = 0; chunk < 4; chunk++) {
        int is_lo = 2 * chunk;
        int is_hi = 2 * chunk + 1;

        float g_d_sc_lo = gd * gsc[is_lo], g_d_mn_lo = gdmin * gmn[is_lo];
        float g_d_sc_hi = gd * gsc[is_hi], g_d_mn_hi = gdmin * gmn[is_hi];
        float u_d_sc_lo = ud * usc[is_lo], u_d_mn_lo = udmin * umn[is_lo];
        float u_d_sc_hi = ud * usc[is_hi], u_d_mn_hi = udmin * umn[is_hi];

        // Weight loads (DRAM): 32 bytes gate + 32 bytes up per chunk.
        simd<uint8_t, 32> gpacked = block_load<uint8_t, 32>(
            gqs_ptr + chunk * 32, properties{alignment<32>});
        simd<uint8_t, 32> upacked = block_load<uint8_t, 32>(
            uqs_ptr + chunk * 32, properties{alignment<32>});

        // Input loads (shared across gate/up). bf16 auto-upcast to float on load.
        simd<float, 32> in_lo = block_load<InputT, 32>(input + col_base + is_lo * 32);
        simd<float, 32> in_hi = block_load<InputT, 32>(input + col_base + is_hi * 32);

        // Dequant gate.
        simd<float, 32> g_lo = convert<float>(simd<int32_t, 32>(gpacked & 0x0F));
        simd<float, 32> g_hi = convert<float>(simd<int32_t, 32>((gpacked >> 4) & 0x0F));
        g_lo = g_lo * g_d_sc_lo - g_d_mn_lo;
        g_hi = g_hi * g_d_sc_hi - g_d_mn_hi;

        // Dequant up.
        simd<float, 32> u_lo = convert<float>(simd<int32_t, 32>(upacked & 0x0F));
        simd<float, 32> u_hi = convert<float>(simd<int32_t, 32>((upacked >> 4) & 0x0F));
        u_lo = u_lo * u_d_sc_lo - u_d_mn_lo;
        u_hi = u_hi * u_d_sc_hi - u_d_mn_hi;

        // FMA into persistent accumulators (no scalar reduction in hot loop).
        g += g_lo * in_lo;
        g += g_hi * in_hi;
        u += u_lo * in_lo;
        u += u_hi * in_hi;
    }

    gate_acc = g;
    up_acc   = u;
}


// ============================================================================
// Fused gate+up+SwiGLU SOA variant — accepts separate gate and up SOA arrays
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused(
    // gate SOA
    const void* gate_d,      const void* gate_dmin,
    const void* gate_scales, const void* gate_qs,
    // up SOA
    const void* up_d,        const void* up_dmin,
    const void* up_scales,   const void* up_qs,
    const int*  expert_indices,
    const float* input, float* output,
    int rows_per_batch, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        int total_rows     = n_batch * rows_per_batch;
        int blocks_per_row = ncols / QK_K;

        const sycl::half* gd     = (const sycl::half*)gate_d;
        const sycl::half* gdmin  = (const sycl::half*)gate_dmin;
        const uint8_t*    gsc    = (const uint8_t*)gate_scales;
        const uint8_t*    gqs    = (const uint8_t*)gate_qs;

        const sycl::half* ud     = (const sycl::half*)up_d;
        const sycl::half* udmin  = (const sycl::half*)up_dmin;
        const uint8_t*    usc    = (const uint8_t*)up_scales;
        const uint8_t*    uqs    = (const uint8_t*)up_qs;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_rows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int global_row = (int)idx[0];
                    int batch      = global_row / rows_per_batch;
                    int local_row  = global_row % rows_per_batch;
                    int eidx       = expert_indices[batch];

                    int row_blk_base = (eidx * rows_per_batch + local_row) * blocks_per_row;
                    // All selected experts share the same input activation vector
                    // (single token decode — same hidden state for every expert).

                    float gate_sum = 0.0f;
                    float up_sum   = 0.0f;

                    #pragma unroll 1
                    for (int b = 0; b < blocks_per_row; b++) {
                        int blk = row_blk_base + b;
                        int col = b * QK_K;

                        gate_sum += esimd_q4k_dot_soa(
                            gd    + blk,
                            gdmin + blk,
                            gsc   + blk * 12,
                            gqs   + blk * 128,
                            input, col);

                        up_sum += esimd_q4k_dot_soa(
                            ud    + blk,
                            udmin + blk,
                            usc   + blk * 12,
                            uqs   + blk * 128,
                            input, col);
                    }

                    // SwiGLU: silu(gate) * up
                    float silu_gate = gate_sum / (1.0f + sycl::exp(-gate_sum));
                    output[global_row] = silu_gate * up_sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_fused error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_fused error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_fused unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Scattered variant: per-expert SOA plane pointer arrays (instead of a
// single contiguous buffer + expert_indices). Used when each selected
// expert's SOA planes reside at different VRAM addresses (e.g. SSD-offload
// ExpertCache slots).  Kernel compute pattern is identical to the fused
// variant above — only the pointer resolution changes.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered(
    const void* const* gate_d_ptrs,      const void* const* gate_dmin_ptrs,
    const void* const* gate_scales_ptrs, const void* const* gate_qs_ptrs,
    const void* const* up_d_ptrs,        const void* const* up_dmin_ptrs,
    const void* const* up_scales_ptrs,   const void* const* up_qs_ptrs,
    const float* input, float* output,
    int rows_per_batch, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        int total_rows     = n_batch * rows_per_batch;
        int blocks_per_row = ncols / QK_K;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_rows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int global_row = (int)idx[0];
                    int batch      = global_row / rows_per_batch;
                    int local_row  = global_row % rows_per_batch;

                    const sycl::half* gd    = (const sycl::half*)gate_d_ptrs[batch];
                    const sycl::half* gdmin = (const sycl::half*)gate_dmin_ptrs[batch];
                    const uint8_t*    gsc   = (const uint8_t*)gate_scales_ptrs[batch];
                    const uint8_t*    gqs   = (const uint8_t*)gate_qs_ptrs[batch];

                    const sycl::half* ud    = (const sycl::half*)up_d_ptrs[batch];
                    const sycl::half* udmin = (const sycl::half*)up_dmin_ptrs[batch];
                    const uint8_t*    usc   = (const uint8_t*)up_scales_ptrs[batch];
                    const uint8_t*    uqs   = (const uint8_t*)up_qs_ptrs[batch];

                    int row_blk_base = local_row * blocks_per_row;

                    // Fused: reads input ONCE, FMAs into both gate_acc & up_acc.
                    simd<float, 32> gate_acc = 0.0f;
                    simd<float, 32> up_acc   = 0.0f;

                    #pragma unroll 1
                    for (int b = 0; b < blocks_per_row; b++) {
                        int blk = row_blk_base + b;
                        int col = b * QK_K;
                        esimd_q4k_dot_soa_fused<float>(
                            gd    + blk, gdmin + blk,
                            gsc   + blk * 12, gqs   + blk * 128,
                            ud    + blk, udmin + blk,
                            usc   + blk * 12, uqs   + blk * 128,
                            input, col, gate_acc, up_acc);
                    }
                    float gate_sum = detail::sum<float, float, 32>(gate_acc);
                    float up_sum   = detail::sum<float, float, 32>(up_acc);

                    float silu_gate = gate_sum / (1.0f + sycl::exp(-gate_sum));
                    output[global_row] = silu_gate * up_sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_fused_scattered error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_fused_scattered error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_fused_scattered unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Multi-M variant of scattered Q4_K SOA fused gate+up+SwiGLU (SSD-offload).
// Identical compute to the single-token variant above; adds an outer token
// dimension m and indexes ptr arrays by tok*n_batch+batch instead of batch.
// Matches the _ksplit_m decomposition: tok = group_id / rows_per_tok.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered_m(
    const void* const* gate_d_ptrs,      const void* const* gate_dmin_ptrs,
    const void* const* gate_scales_ptrs, const void* const* gate_qs_ptrs,
    const void* const* up_d_ptrs,        const void* const* up_dmin_ptrs,
    const void* const* up_scales_ptrs,   const void* const* up_qs_ptrs,
    const float* input, float* output,
    int rows_per_batch, int ncols, int n_batch, int m)
{
    try {
        auto& queue = get_queue();
        int rows_per_tok   = n_batch * rows_per_batch;
        int total_rows     = m * rows_per_tok;
        int blocks_per_row = ncols / QK_K;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_rows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int global_row = (int)idx[0];
                    int tok        = global_row / rows_per_tok;
                    int within     = global_row % rows_per_tok;
                    int batch      = within / rows_per_batch;
                    int local_row  = within % rows_per_batch;

                    int slot = tok * n_batch + batch;

                    const sycl::half* gd    = (const sycl::half*)gate_d_ptrs[slot];
                    const sycl::half* gdmin = (const sycl::half*)gate_dmin_ptrs[slot];
                    const uint8_t*    gsc   = (const uint8_t*)gate_scales_ptrs[slot];
                    const uint8_t*    gqs   = (const uint8_t*)gate_qs_ptrs[slot];

                    const sycl::half* ud    = (const sycl::half*)up_d_ptrs[slot];
                    const sycl::half* udmin = (const sycl::half*)up_dmin_ptrs[slot];
                    const uint8_t*    usc   = (const uint8_t*)up_scales_ptrs[slot];
                    const uint8_t*    uqs   = (const uint8_t*)up_qs_ptrs[slot];

                    // CPU-handled slot (laiath_moe_cpu_export nulled its planes,
                    // plan §C2): no weight/input read; row is never consumed by
                    // down (which zeroes the slot) — write 0 so it is defined.
                    if (gd == nullptr) { output[global_row] = 0.0f; return; }

                    int row_blk_base = local_row * blocks_per_row;

                    // Per-token input offset
                    const float* tok_in = input + (size_t)tok * ncols;

                    // Fused: reads input ONCE, FMAs into both gate_acc & up_acc.
                    simd<float, 32> gate_acc = 0.0f;
                    simd<float, 32> up_acc   = 0.0f;

                    #pragma unroll 1
                    for (int b = 0; b < blocks_per_row; b++) {
                        int blk = row_blk_base + b;
                        int col = b * QK_K;
                        esimd_q4k_dot_soa_fused<float>(
                            gd    + blk, gdmin + blk,
                            gsc   + blk * 12, gqs   + blk * 128,
                            ud    + blk, udmin + blk,
                            usc   + blk * 12, uqs   + blk * 128,
                            tok_in, col, gate_acc, up_acc);
                    }
                    float gate_sum = detail::sum<float, float, 32>(gate_acc);
                    float up_sum   = detail::sum<float, float, 32>(up_acc);

                    float silu_gate = gate_sum / (1.0f + sycl::exp(-gate_sum));
                    output[global_row] = silu_gate * up_sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_fused_scattered_m error: %s\n", e.what());
        return -1;
    }
}

// ============================================================================
// bf16-input variant of Q4_K SOA fused gate+up+SwiGLU.
// Input is bf16 (uint16_t*), cast to bf16 for hardware auto-upcast via
// esimd_q4k_dot_soa<bf16>. Output stays f32 (SwiGLU accumulation in f32).
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in(
    // gate SOA
    const void* gate_d,      const void* gate_dmin,
    const void* gate_scales, const void* gate_qs,
    // up SOA
    const void* up_d,        const void* up_dmin,
    const void* up_scales,   const void* up_qs,
    const int*  expert_indices,
    const uint16_t* input, float* output,
    int rows_per_batch, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        int total_rows     = n_batch * rows_per_batch;
        int blocks_per_row = ncols / QK_K;

        const sycl::half* gd     = (const sycl::half*)gate_d;
        const sycl::half* gdmin  = (const sycl::half*)gate_dmin;
        const uint8_t*    gsc    = (const uint8_t*)gate_scales;
        const uint8_t*    gqs    = (const uint8_t*)gate_qs;

        const sycl::half* ud     = (const sycl::half*)up_d;
        const sycl::half* udmin  = (const sycl::half*)up_dmin;
        const uint8_t*    usc    = (const uint8_t*)up_scales;
        const uint8_t*    uqs    = (const uint8_t*)up_qs;

        const bf16* in_bf = reinterpret_cast<const bf16*>(input);

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_rows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int global_row = (int)idx[0];
                    int batch      = global_row / rows_per_batch;
                    int local_row  = global_row % rows_per_batch;
                    int eidx       = expert_indices[batch];

                    int row_blk_base = (eidx * rows_per_batch + local_row) * blocks_per_row;

                    float gate_sum = 0.0f;
                    float up_sum   = 0.0f;

                    #pragma unroll 1
                    for (int b = 0; b < blocks_per_row; b++) {
                        int blk = row_blk_base + b;
                        int col = b * QK_K;

                        gate_sum += esimd_q4k_dot_soa<bf16>(
                            gd    + blk,
                            gdmin + blk,
                            gsc   + blk * 12,
                            gqs   + blk * 128,
                            in_bf, col);

                        up_sum += esimd_q4k_dot_soa<bf16>(
                            ud    + blk,
                            udmin + blk,
                            usc   + blk * 12,
                            uqs   + blk * 128,
                            in_bf, col);
                    }

                    // SwiGLU: silu(gate) * up
                    float silu_gate = gate_sum / (1.0f + sycl::exp(-gate_sum));
                    output[global_row] = silu_gate * up_sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_fused_bf16in error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_fused_bf16in error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_fused_bf16in unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// K_SPLIT variant of Q4_K SOA fused gate+up+SwiGLU (bf16 input).
//
// Multiple threads collaborate on each output row via SLM reduction. Each
// thread processes blocks_per_row/K_SPLIT blocks. At ncols=2048 blocks_per_row=8,
// so K_SPLIT=2 -> 4 blocks/thread; K_SPLIT=4 -> 2 blocks/thread.
//
// SLM: [K_SPLIT * 2] floats (gate_partial + up_partial per k_tid).
//
// Dispatch picks the largest K_SPLIT that evenly divides blocks_per_row, up
// to K_SPLIT=4; falls back to K_SPLIT=2 / K_SPLIT=1 for smaller shapes.
// ============================================================================
template<int K_SPLIT>
static inline void submit_q4k_soa_fused_bf16in_ksplit(
    sycl::queue&       queue,
    const sycl::half*  gd,    const sycl::half* gdmin,
    const uint8_t*     gsc,   const uint8_t*    gqs,
    const sycl::half*  ud,    const sycl::half* udmin,
    const uint8_t*     usc,   const uint8_t*    uqs,
    const int*         expert_indices,
    const bf16*        in_bf, float*            output,
    int rows_per_batch, int ncols, int n_batch)
{
    int total_rows     = n_batch * rows_per_batch;
    int blocks_per_row = ncols / QK_K;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(total_rows * K_SPLIT, K_SPLIT),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = K_SPLIT * 2 * (int)sizeof(float);
                slm_init(SLM_SIZE);

                int group_id = (int)it.get_group(0);
                int k_tid    = (int)it.get_local_id(0);

                int batch     = group_id / rows_per_batch;
                int local_row = group_id % rows_per_batch;
                int eidx      = expert_indices[batch];

                int row_blk_base = (eidx * rows_per_batch + local_row) * blocks_per_row;

                int blocks_per_k = blocks_per_row / K_SPLIT;
                int blk_start = k_tid * blocks_per_k;
                int blk_end   = blk_start + blocks_per_k;

                simd<float, 32> gate_acc = 0.0f;
                simd<float, 32> up_acc   = 0.0f;

                #pragma unroll
                for (int b = blk_start; b < blk_end; b++) {
                    int blk = row_blk_base + b;
                    int col = b * QK_K;

                    esimd_q4k_dot_soa_fused<bf16>(
                        gd    + blk, gdmin + blk,
                        gsc   + blk * 12, gqs + blk * 128,
                        ud    + blk, udmin + blk,
                        usc   + blk * 12, uqs + blk * 128,
                        in_bf, col,
                        gate_acc, up_acc);
                }

                // Single tree-reduce per accumulator (amortized over all
                // blocks & chunks — previously 16 reductions per thread).
                float gate_sum = detail::sum<float, float, 32>(gate_acc);
                float up_sum   = detail::sum<float, float, 32>(up_acc);

                // Store partials to SLM.
                uint32_t slm_off_gate = (k_tid * 2)     * (uint32_t)sizeof(float);
                uint32_t slm_off_up   = (k_tid * 2 + 1) * (uint32_t)sizeof(float);
                simd<float, 1> sg = gate_sum;
                slm_block_store<float, 1>(slm_off_gate, sg);
                simd<float, 1> su = up_sum;
                slm_block_store<float, 1>(slm_off_up, su);
                barrier();

                if (k_tid == 0) {
                    simd<float, K_SPLIT * 2> all =
                        slm_block_load<float, K_SPLIT * 2>(0);
                    float g = 0.0f, u = 0.0f;
                    #pragma unroll
                    for (int t = 0; t < K_SPLIT; t++) {
                        g += all[t * 2];
                        u += all[t * 2 + 1];
                    }
                    float silu_gate = g / (1.0f + sycl::exp(-g));
                    output[group_id] = silu_gate * u;
                }
            });
    });
}

// R2R batch-invariance fix: decode-order m-row form of the
// kernel above. `n_batch` counts (token, expert slot) pairs, token-major
// (expert_indices [m * n_per_tok], output [m * n_per_tok * rows_per_batch]);
// batch b reads token b / n_per_tok's input row. Per output row the body is
// `submit_q4k_soa_fused_bf16in_ksplit<K_SPLIT>`'s body token for token, so row
// (t, e, r) is bit-equal to the seq=1 decode kernel on token t. The `_ksplit_m`
// kernel is NOT this order (K_SPLIT=1: one accumulator over all 8 blocks).
template<int K_SPLIT>
static inline void submit_q4k_soa_fused_bf16in_ksplit_decode_order_m(
    sycl::queue&       queue,
    const sycl::half*  gd,    const sycl::half* gdmin,
    const uint8_t*     gsc,   const uint8_t*    gqs,
    const sycl::half*  ud,    const sycl::half* udmin,
    const uint8_t*     usc,   const uint8_t*    uqs,
    const int*         expert_indices,
    const bf16*        in_bf, float*            output,
    int rows_per_batch, int ncols, int n_batch, int n_per_tok)
{
    int total_rows     = n_batch * rows_per_batch;
    int blocks_per_row = ncols / QK_K;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(total_rows * K_SPLIT, K_SPLIT),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = K_SPLIT * 2 * (int)sizeof(float);
                slm_init(SLM_SIZE);

                int group_id = (int)it.get_group(0);
                int k_tid    = (int)it.get_local_id(0);

                int batch     = group_id / rows_per_batch;
                int local_row = group_id % rows_per_batch;
                int eidx      = expert_indices[batch];
                const bf16* tok_in = in_bf + (size_t)(batch / n_per_tok) * ncols;

                int row_blk_base = (eidx * rows_per_batch + local_row) * blocks_per_row;

                int blocks_per_k = blocks_per_row / K_SPLIT;
                int blk_start = k_tid * blocks_per_k;
                int blk_end   = blk_start + blocks_per_k;

                simd<float, 32> gate_acc = 0.0f;
                simd<float, 32> up_acc   = 0.0f;

                #pragma unroll
                for (int b = blk_start; b < blk_end; b++) {
                    int blk = row_blk_base + b;
                    int col = b * QK_K;

                    esimd_q4k_dot_soa_fused<bf16>(
                        gd    + blk, gdmin + blk,
                        gsc   + blk * 12, gqs + blk * 128,
                        ud    + blk, udmin + blk,
                        usc   + blk * 12, uqs + blk * 128,
                        tok_in, col,
                        gate_acc, up_acc);
                }

                float gate_sum = detail::sum<float, float, 32>(gate_acc);
                float up_sum   = detail::sum<float, float, 32>(up_acc);

                uint32_t slm_off_gate = (k_tid * 2)     * (uint32_t)sizeof(float);
                uint32_t slm_off_up   = (k_tid * 2 + 1) * (uint32_t)sizeof(float);
                simd<float, 1> sg = gate_sum;
                slm_block_store<float, 1>(slm_off_gate, sg);
                simd<float, 1> su = up_sum;
                slm_block_store<float, 1>(slm_off_up, su);
                barrier();

                if (k_tid == 0) {
                    simd<float, K_SPLIT * 2> all =
                        slm_block_load<float, K_SPLIT * 2>(0);
                    float g = 0.0f, u = 0.0f;
                    #pragma unroll
                    for (int t = 0; t < K_SPLIT; t++) {
                        g += all[t * 2];
                        u += all[t * 2 + 1];
                    }
                    float silu_gate = g / (1.0f + sycl::exp(-g));
                    output[group_id] = silu_gate * u;
                }
            });
    });
}

// Public FFI: decode-order m-row Q4_K SOA fused gate+up+SwiGLU, bf16 input
// [m, ncols], expert_indices [m * n_used], output f32 [m * n_used * rows].
// K_SPLIT chosen exactly as `laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit`.
extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit_decode_order_m(
    const void* gate_d,      const void* gate_dmin,
    const void* gate_scales, const void* gate_qs,
    const void* up_d,        const void* up_dmin,
    const void* up_scales,   const void* up_qs,
    const int*  expert_indices,
    const uint16_t* input, float* output,
    int rows_per_batch, int ncols, int n_used, int m)
{
    try {
        if (m <= 0 || n_used <= 0) return -1;
        auto& queue = get_queue();
        int blocks_per_row = ncols / QK_K;
        const sycl::half* gd     = (const sycl::half*)gate_d;
        const sycl::half* gdmin  = (const sycl::half*)gate_dmin;
        const uint8_t*    gsc    = (const uint8_t*)gate_scales;
        const uint8_t*    gqs    = (const uint8_t*)gate_qs;
        const sycl::half* ud     = (const sycl::half*)up_d;
        const sycl::half* udmin  = (const sycl::half*)up_dmin;
        const uint8_t*    usc    = (const uint8_t*)up_scales;
        const uint8_t*    uqs    = (const uint8_t*)up_qs;
        const bf16* in_bf = reinterpret_cast<const bf16*>(input);
        if (blocks_per_row >= 2 && (blocks_per_row % 2) == 0) {
            submit_q4k_soa_fused_bf16in_ksplit_decode_order_m<2>(
                queue, gd, gdmin, gsc, gqs, ud, udmin, usc, uqs,
                expert_indices, in_bf, output,
                rows_per_batch, ncols, m * n_used, n_used);
        } else {
            submit_q4k_soa_fused_bf16in_ksplit_decode_order_m<1>(
                queue, gd, gdmin, gsc, gqs, ud, udmin, usc, uqs,
                expert_indices, in_bf, output,
                rows_per_batch, ncols, m * n_used, n_used);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4k_gate_up_ksplit_decode_order_m error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4k_gate_up_ksplit_decode_order_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4k_gate_up_ksplit_decode_order_m unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ROWS-tiled Q4_K SOA fused gate+up (bf16 input): shared per-row dot helper.
// (The SwiGLU ROWS x K_SPLIT sweep kernel that first used it was removed; the
// GeGLU fused-buffer kernel below still uses the helper.)
//
// Follows the `moe-decode` skill ROWS batching pattern (skill says
// ROWS=4 for up/gate is optimal): one thread owns ROWS output rows, all
// sharing a single bf16 input-block load across all ROWS dequant_dot calls.
// Per-row weights (gate AND up) vary, but the activation vector is the same
// for every row of the same expert.
//
// ROWS × K_SPLIT must be <= 32. For Qwen3.6 MoE decode
// (rows_per_batch=512, ncols=2048, blocks_per_row=8, n_batch=8):
//   baseline  : ROWS=1 K_SPLIT=2 → 4096 WGs × 2 threads = 8192 threads
//   ROWS=4 K=1: ROWS=4 K_SPLIT=1 →  1024 WGs × 1 thread  = 1024 threads  ← skill recommended
//   ROWS=4 K=2: ROWS=4 K_SPLIT=2 →   512 WGs × 2 threads = 1024 threads
//   ROWS=2 K=2: ROWS=2 K_SPLIT=2 →  1024 WGs × 2 threads = 2048 threads
//   ROWS=8 K=1: ROWS=8 K_SPLIT=1 →   512 WGs × 1 thread  =  512 threads (under B390 768)
//
// Row layout: row index = group_id * ROWS + row_tid.
// K-split layout: k_tid spans blocks_per_row/K_SPLIT blocks.
// ============================================================================

// Per-block dot helper that takes a PRELOADED input chunk and updates
// (gate_acc, up_acc) for ONE weight row. Input reuse across ROWS happens
// outside this helper by loading input once into `in_lo[4]` and `in_hi[4]`
// registers (4 chunks × 32 bf16-upcast-float = 128 elements of input per row).
static inline void esimd_q4k_dot_row_onein(
    const sycl::half* gd_ptr,    const sycl::half* gdmin_ptr,
    const uint8_t*    gsc_ptr,   const uint8_t*    gqs_ptr,
    const sycl::half* ud_ptr,    const sycl::half* udmin_ptr,
    const uint8_t*    usc_ptr,   const uint8_t*    uqs_ptr,
    const simd<float, 32>& in_lo0, const simd<float, 32>& in_hi0,
    const simd<float, 32>& in_lo1, const simd<float, 32>& in_hi1,
    const simd<float, 32>& in_lo2, const simd<float, 32>& in_hi2,
    const simd<float, 32>& in_lo3, const simd<float, 32>& in_hi3,
    simd<float, 32>&  gate_acc,
    simd<float, 32>&  up_acc)
{
    float gd    = (float)(*gd_ptr);
    float gdmin = (float)(*gdmin_ptr);
    float ud    = (float)(*ud_ptr);
    float udmin = (float)(*udmin_ptr);

    float gsc[8], gmn[8], usc[8], umn[8];
    decode_q4k_scales(gsc_ptr, gsc, gmn);
    decode_q4k_scales(usc_ptr, usc, umn);

    simd<float, 32> g = gate_acc;
    simd<float, 32> u = up_acc;

    // Unroll over 4 chunks; input preloaded (one copy for 1..ROWS rows).
    auto chunk = [&](int c, const simd<float, 32>& in_lo, const simd<float, 32>& in_hi) {
        int is_lo = 2 * c, is_hi = 2 * c + 1;
        float g_d_sc_lo = gd * gsc[is_lo], g_d_mn_lo = gdmin * gmn[is_lo];
        float g_d_sc_hi = gd * gsc[is_hi], g_d_mn_hi = gdmin * gmn[is_hi];
        float u_d_sc_lo = ud * usc[is_lo], u_d_mn_lo = udmin * umn[is_lo];
        float u_d_sc_hi = ud * usc[is_hi], u_d_mn_hi = udmin * umn[is_hi];
        simd<uint8_t, 32> gpacked = block_load<uint8_t, 32>(gqs_ptr + c * 32, properties{alignment<32>});
        simd<uint8_t, 32> upacked = block_load<uint8_t, 32>(uqs_ptr + c * 32, properties{alignment<32>});
        simd<float, 32> g_lo = convert<float>(simd<int32_t, 32>(gpacked & 0x0F));
        simd<float, 32> g_hi = convert<float>(simd<int32_t, 32>((gpacked >> 4) & 0x0F));
        simd<float, 32> u_lo = convert<float>(simd<int32_t, 32>(upacked & 0x0F));
        simd<float, 32> u_hi = convert<float>(simd<int32_t, 32>((upacked >> 4) & 0x0F));
        g_lo = g_lo * g_d_sc_lo - g_d_mn_lo;  g_hi = g_hi * g_d_sc_hi - g_d_mn_hi;
        u_lo = u_lo * u_d_sc_lo - u_d_mn_lo;  u_hi = u_hi * u_d_sc_hi - u_d_mn_hi;
        g += g_lo * in_lo;  g += g_hi * in_hi;
        u += u_lo * in_lo;  u += u_hi * in_hi;
    };
    chunk(0, in_lo0, in_hi0);
    chunk(1, in_lo1, in_hi1);
    chunk(2, in_lo2, in_hi2);
    chunk(3, in_lo3, in_hi3);

    gate_acc = g;
    up_acc   = u;
}

extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit(
    // gate SOA
    const void* gate_d,      const void* gate_dmin,
    const void* gate_scales, const void* gate_qs,
    // up SOA
    const void* up_d,        const void* up_dmin,
    const void* up_scales,   const void* up_qs,
    const int*  expert_indices,
    const uint16_t* input, float* output,
    int rows_per_batch, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        int blocks_per_row = ncols / QK_K;

        const sycl::half* gd     = (const sycl::half*)gate_d;
        const sycl::half* gdmin  = (const sycl::half*)gate_dmin;
        const uint8_t*    gsc    = (const uint8_t*)gate_scales;
        const uint8_t*    gqs    = (const uint8_t*)gate_qs;

        const sycl::half* ud     = (const sycl::half*)up_d;
        const sycl::half* udmin  = (const sycl::half*)up_dmin;
        const uint8_t*    usc    = (const uint8_t*)up_scales;
        const uint8_t*    uqs    = (const uint8_t*)up_qs;

        const bf16* in_bf = reinterpret_cast<const bf16*>(input);

        // K_SPLIT tuning (measured on BMG iGPU, production shape ncols=2048,
        // blocks_per_row=8):
        //   K_SPLIT=1  -> 78.7 GB/s (too little parallelism, 4096 total threads)
        //   K_SPLIT=2  -> 84.0 GB/s (sweet spot)
        //   K_SPLIT=4  -> 79.3 GB/s (SLM/barrier overhead outweighs per-thread reduction)
        if (blocks_per_row >= 2 && (blocks_per_row % 2) == 0) {
            submit_q4k_soa_fused_bf16in_ksplit<2>(
                queue, gd, gdmin, gsc, gqs, ud, udmin, usc, uqs,
                expert_indices, in_bf, output,
                rows_per_batch, ncols, n_batch);
        } else {
            submit_q4k_soa_fused_bf16in_ksplit<1>(
                queue, gd, gdmin, gsc, gqs, ud, udmin, usc, uqs,
                expert_indices, in_bf, output,
                rows_per_batch, ncols, n_batch);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_fused_bf16in_ksplit error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_fused_bf16in_ksplit error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_fused_bf16in_ksplit unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ROWS-tiled variant of Q4_K FUSED SOA gate+up+GeGLU (bf16 input), for
// Gemma 4's single fused gate+up weight buffer (`ffn_gate_up_exps.weight`).
//
// ROWS-tiling / shared-input-load structure (reuses
// `esimd_q4k_dot_row_onein` UNCHANGED); compared with the separate gate/up
// buffer layout it differs in two ways:
//   1. Fused single-buffer addressing: gate and up rows both come from the
//      SAME (fd, fdmin, fsc, fqs) SOA arrays, at row-block offsets
//      `gate_blk`/`up_blk` computed via the fused-layout convention (see
//      `laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in` above:
//      gate row = eidx*rows_full + local_row, up row = eidx*rows_full +
//      rows_half + local_row).
//   2. GeGLU activation (gelu_tanh(gate) * up) instead of SwiGLU
//      (silu(gate) * up) — activation math copied verbatim from that same
//      kernel.
//
// K_SPLIT is fixed at 1 for this kernel: K_SPLIT=2 has a confirmed
// correctness bug for Gemma's blocks_per_row=11 (blocks_per_k =
// blocks_per_row/K_SPLIT truncates 11/2=5, silently dropping block index
// 10). The template keeps K_SPLIT as a parameter for structural symmetry
// with the SwiGLU twin, but only K_SPLIT=1 is instantiated below, and the
// static_assert forbids any other value.
//
// Row/group math assumes `rows_half % ROWS == 0` so that no group of ROWS
// consecutive local rows ever straddles two experts (true for Gemma 4:
// rows_half=704, 704%4==0). This is NOT checked in the template itself —
// the FFI wrapper below validates it at runtime before dispatch.
// ============================================================================
template<int ROWS, int K_SPLIT>
static inline void submit_geglu_q4k_fused_soa_bf16in_rows_ksplit(
    sycl::queue&       queue,
    const sycl::half*  fd,    const sycl::half* fdmin,
    const uint8_t*     fsc,   const uint8_t*    fqs,
    const int*         expert_indices,
    const bf16*        in_bf, float*            output,
    int rows_half, int ncols, int n_batch)
{
    static_assert(K_SPLIT == 1, "GeGLU rows-tiled kernel only supports K_SPLIT=1 (K_SPLIT=2 truncates blocks_per_row=11 for Gemma)");
    static_assert(ROWS * K_SPLIT <= 32, "ROWS * K_SPLIT must fit WG thread cap");
    static_assert(ROWS >= 1 && ROWS <= 16, "ROWS in [1,16]");

    const int rows_full      = 2 * rows_half;
    const int total_rows     = n_batch * rows_half;
    const int blocks_per_row = ncols / QK_K;
    const int num_groups     = total_rows / ROWS;

    constexpr float K_SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float K_GELU_C         = 0.044715f;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(num_groups * K_SPLIT, K_SPLIT),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                int group_id = (int)it.get_group(0);

                // First row of this group's ROWS tile, and the batch that contains it.
                int row_base   = group_id * ROWS;
                int batch      = row_base / rows_half;
                int local_row0 = row_base % rows_half;
                int eidx       = expert_indices[batch];

                // Per-batch input row (each batch slot reads its own
                // activation) — matches the naive fused GeGLU kernel's
                // `in_bf_b` convention.
                const bf16* in_bf_b = in_bf + (size_t)batch * ncols;

                // Per-row accumulators (all in registers; one tree-reduce per row at end).
                simd<float, 32> gate_acc[ROWS];
                simd<float, 32> up_acc[ROWS];
                #pragma unroll
                for (int r = 0; r < ROWS; r++) { gate_acc[r] = 0.0f; up_acc[r] = 0.0f; }

                // Main loop: for each block, load input once (4 chunks x 2
                // halves = 8x simd<float,32>), then dot with all ROWS rows'
                // gate and up weights (fused single buffer).
                #pragma unroll
                for (int b = 0; b < blocks_per_row; b++) {
                    int col = b * QK_K;
                    simd<float, 32> in_lo0 = block_load<bf16, 32>(in_bf_b + col + 0*32);
                    simd<float, 32> in_hi0 = block_load<bf16, 32>(in_bf_b + col + 1*32);
                    simd<float, 32> in_lo1 = block_load<bf16, 32>(in_bf_b + col + 2*32);
                    simd<float, 32> in_hi1 = block_load<bf16, 32>(in_bf_b + col + 3*32);
                    simd<float, 32> in_lo2 = block_load<bf16, 32>(in_bf_b + col + 4*32);
                    simd<float, 32> in_hi2 = block_load<bf16, 32>(in_bf_b + col + 5*32);
                    simd<float, 32> in_lo3 = block_load<bf16, 32>(in_bf_b + col + 6*32);
                    simd<float, 32> in_hi3 = block_load<bf16, 32>(in_bf_b + col + 7*32);

                    #pragma unroll
                    for (int r = 0; r < ROWS; r++) {
                        int local_row = local_row0 + r;
                        int gate_blk = (eidx * rows_full + local_row) * blocks_per_row + b;
                        int up_blk   = (eidx * rows_full + rows_half + local_row) * blocks_per_row + b;
                        esimd_q4k_dot_row_onein(
                            fd + gate_blk, fdmin + gate_blk,
                            fsc + gate_blk * 12, fqs + gate_blk * 128,
                            fd + up_blk,   fdmin + up_blk,
                            fsc + up_blk * 12,   fqs + up_blk * 128,
                            in_lo0, in_hi0, in_lo1, in_hi1,
                            in_lo2, in_hi2, in_lo3, in_hi3,
                            gate_acc[r], up_acc[r]);
                    }
                }

                // Tree-reduce per row, then GeGLU (no SLM/barrier needed —
                // K_SPLIT==1, single thread owns the full K dim).
                #pragma unroll
                for (int r = 0; r < ROWS; r++) {
                    float gate = detail::sum<float, float, 32>(gate_acc[r]);
                    float up   = detail::sum<float, float, 32>(up_acc[r]);

                    float arg = K_SQRT_2_OVER_PI * (gate + K_GELU_C * gate * gate * gate);
                    float ax = arg < 0.0f ? -arg : arg;
                    if (ax > 20.0f) ax = 20.0f;
                    float ev = sycl::exp(2.0f * ax);
                    float t  = 1.0f - 2.0f / (ev + 1.0f);
                    float th = arg < 0.0f ? -t : t;
                    float gelu_gate = 0.5f * gate * (1.0f + th);

                    output[row_base + r] = gelu_gate * up;
                }
            });
    });
}

extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in_rows4(
    // Single fused gate+up SOA stream (4 pointers, NOT 8 like the SwiGLU twin).
    const void* fused_d,      const void* fused_dmin,
    const void* fused_scales, const void* fused_qs,
    const int*  expert_indices,
    const uint16_t* input,        // [n_batch, ncols] bf16
    float*          output,       // [n_batch * rows_half] f32
    int rows_half,                // = intermediate = 704
    int ncols,                    // = hidden = 2816
    int n_batch)
{
    try {
        if (rows_half % 4 != 0) {
            std::fprintf(stderr,
                "[LAIATH] esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in_rows4: "
                "rows_half=%d not divisible by ROWS=4 (a group would straddle two experts)\n",
                rows_half);
            return -1;
        }

        auto& queue = get_queue();
        const sycl::half* fd     = (const sycl::half*)fused_d;
        const sycl::half* fdmin  = (const sycl::half*)fused_dmin;
        const uint8_t*    fsc    = (const uint8_t*)fused_scales;
        const uint8_t*    fqs    = (const uint8_t*)fused_qs;

        const bf16* in_bf = reinterpret_cast<const bf16*>(input);

        submit_geglu_q4k_fused_soa_bf16in_rows_ksplit<4, 1>(
            queue, fd, fdmin, fsc, fqs,
            expert_indices, in_bf, output,
            rows_half, ncols, n_batch);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in_rows4 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in_rows4 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in_rows4 unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q5_k_batched(
    const void* weight_base, const int* expert_indices,
    long long weight_stride,
    const float* input_base, float* output_base,
    int nrows, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        int total_rows = n_batch * nrows;
        int blocks_per_row = ncols / QK_K;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_rows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int global_row = (int)idx[0];
                    int batch = global_row / nrows;
                    int local_row = global_row % nrows;
                    int eidx = expert_indices[batch];

                    const uint8_t* weight_row = (const uint8_t*)weight_base
                        + (long long)eidx * weight_stride
                        + (long long)local_row * blocks_per_row * Q5K_BLOCK_BYTES;

                    // Per-batch input (each expert reads its own activation)
                    const float* input = input_base + batch * ncols;

                    float sum = 0.0f;
                    for (int b = 0; b < blocks_per_row; b++) {
                        sum += esimd_q5k_dot(weight_row + b * Q5K_BLOCK_BYTES, input, b * QK_K);
                    }

                    output_base[global_row] = sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k_batched error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k_batched error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k_batched unknown foreign exception\n");
        return -3;
    }
}


// ESIMD Q5_K dense matvec — single weight matrix, no batching.
//
// Added for Qwen3.6's FA attn_output (Q5_K, shape [2048, 4096]).
// Mirrors laiath_esimd_dequant_matvec_q5_k_batched with n_batch=1 removed.
// Uses esimd_q5k_dot which issues ESIMD block_load<uint8_t/float, 32> per block.
// ESIMD path is fast enough to complete before the caller's DeviceArena is freed
// (fixing the async-lifetime page fault that the scalar Q5_K kernel triggered).
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q5_k(
    const void* weight, const float* input, float* output,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        int blocks_per_row = ncols / QK_K;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(nrows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int row = (int)idx[0];
                    const uint8_t* row_ptr = (const uint8_t*)weight
                        + (size_t)row * blocks_per_row * Q5K_BLOCK_BYTES;
                    float sum = 0.0f;
                    for (int b = 0; b < blocks_per_row; b++) {
                        sum += esimd_q5k_dot(row_ptr + b * Q5K_BLOCK_BYTES, input, b * QK_K);
                    }
                    output[row] = sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD Q6_K AOS dot product for one block (256 elements).
//
// Q6_K block layout (210 bytes, per K-080 (deleted, no replacement -- see issue #1177) §5):
//   [0..127]    ql  : 128 bytes (lower 4 bits of each 6-bit weight)
//   [128..191]  qh  : 64 bytes  (upper 2 bits, 4 weights packed per byte)
//   [192..207]  scales : 16 bytes (signed int8, 16 sub-blocks × 1 B)
//   [208..209]  d   : fp16 super-block scale
//
// Dequant per weight: q = (ql_lo | ((qh_bits & 3) << 4)) - 32
//                     w = d * scale[sub_block] * q
//
// 16 sub-blocks of 16 weights each. Two 128-weight chunks (chunk 0: elements
// 0..127, chunk 1: elements 128..255). Each chunk uses 64 ql bytes + 32 qh
// bytes + 8 scale bytes.
//
// Templated on InputT: float (default) or bf16 for hardware auto-upcast.
// ============================================================================
template<typename InputT = float>
static inline float esimd_q6k_dot(
    const uint8_t* blk, const InputT* input, int col_base)
{
    const uint8_t* ql = blk;        // [0..127]
    const uint8_t* qh = blk + 128;  // [128..191]
    const int8_t*  sc = (const int8_t*)(blk + 192); // [192..207] SIGNED
    float d = (float)(*(const sycl::half*)(blk + 208));

    float sum = 0.0f;

    // Chunk 0: elements 0..127
    // ql_a = ql[0..63], qh_a = qh[0..31], sc[0..7]
    {
        simd<uint8_t, 64> ql_a = block_load<uint8_t, 64>(ql, properties{alignment<1>});
        simd<uint8_t, 32> qh_v = block_load<uint8_t, 32>(qh, properties{alignment<1>});

        simd<uint8_t, 32> ql_lo = ql_a.select<32, 1>(0);
        simd<uint8_t, 32> ql_hi = ql_a.select<32, 1>(32);

        // 6-bit reconstruction: lo4 | (hi2 << 4) - 32
        simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
        simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
        simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
        simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

        // Apply signed sub-block scales. 16 sub-blocks of 16 weights:
        // fq1[0..15] -> sc[0], fq1[16..31] -> sc[1], etc.
        fq1.select<16,1>(0)  *= d * (float)sc[0]; fq1.select<16,1>(16) *= d * (float)sc[1];
        fq2.select<16,1>(0)  *= d * (float)sc[2]; fq2.select<16,1>(16) *= d * (float)sc[3];
        fq3.select<16,1>(0)  *= d * (float)sc[4]; fq3.select<16,1>(16) *= d * (float)sc[5];
        fq4.select<16,1>(0)  *= d * (float)sc[6]; fq4.select<16,1>(16) *= d * (float)sc[7];

        // Input load (block_load<bf16, 32> returns simd<float, 32> via hw auto-upcast).
        simd<float, 32> in0 = block_load<InputT, 32>(input + col_base + 0);
        simd<float, 32> in1 = block_load<InputT, 32>(input + col_base + 32);
        simd<float, 32> in2 = block_load<InputT, 32>(input + col_base + 64);
        simd<float, 32> in3 = block_load<InputT, 32>(input + col_base + 96);

        sum += detail::sum<float, float, 32>(fq1 * in0);
        sum += detail::sum<float, float, 32>(fq2 * in1);
        sum += detail::sum<float, float, 32>(fq3 * in2);
        sum += detail::sum<float, float, 32>(fq4 * in3);
    }

    // Chunk 1: elements 128..255
    // ql_b = ql[64..127], qh_b = qh[32..63], sc[8..15]
    {
        simd<uint8_t, 64> ql_b = block_load<uint8_t, 64>(ql + 64, properties{alignment<1>});
        simd<uint8_t, 32> qh_v = block_load<uint8_t, 32>(qh + 32, properties{alignment<1>});

        simd<uint8_t, 32> ql_lo = ql_b.select<32, 1>(0);
        simd<uint8_t, 32> ql_hi = ql_b.select<32, 1>(32);

        simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
        simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
        simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
        simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

        fq1.select<16,1>(0)  *= d * (float)sc[8];  fq1.select<16,1>(16) *= d * (float)sc[9];
        fq2.select<16,1>(0)  *= d * (float)sc[10]; fq2.select<16,1>(16) *= d * (float)sc[11];
        fq3.select<16,1>(0)  *= d * (float)sc[12]; fq3.select<16,1>(16) *= d * (float)sc[13];
        fq4.select<16,1>(0)  *= d * (float)sc[14]; fq4.select<16,1>(16) *= d * (float)sc[15];

        simd<float, 32> in0 = block_load<InputT, 32>(input + col_base + 128);
        simd<float, 32> in1 = block_load<InputT, 32>(input + col_base + 160);
        simd<float, 32> in2 = block_load<InputT, 32>(input + col_base + 192);
        simd<float, 32> in3 = block_load<InputT, 32>(input + col_base + 224);

        sum += detail::sum<float, float, 32>(fq1 * in0);
        sum += detail::sum<float, float, 32>(fq2 * in1);
        sum += detail::sum<float, float, 32>(fq3 * in2);
        sum += detail::sum<float, float, 32>(fq4 * in3);
    }

    return sum;
}

// ============================================================================
// ESIMD Q6_K AOS batched matvec for MoE down projection (per-batch input).
//
// Replaces the scalar sub-group `laiath_dequant_matvec_q6_k_batched` with
// ESIMD block_load + SIMD dequant for 2-3x higher bandwidth utilization.
// Each thread handles one (batch, row) pair. Input is per-batch:
//   input_base[batch * ncols .. (batch+1) * ncols].
//
// Down-proj shape: nrows=2048 (hidden_size), ncols=512 (intermediate) = 2
// blocks per row. n_batch=8 (n_experts_used) -> total_rows = 16384.
//
// Follows the same batched dispatch pattern as the existing
// `laiath_esimd_dequant_matvec_q5_k_batched` (per-batch input variant).
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q6_k_batched_perbatch(
    const void* weight_base,
    const int* expert_indices,
    long long weight_stride,
    const float* input_base,    // [n_batch, ncols] per-batch input
    float* output_base,         // [n_batch * nrows] output
    int nrows, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        int total_rows = n_batch * nrows;
        int blocks_per_row = ncols / QK_K;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_rows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int global_row = (int)idx[0];
                    int batch = global_row / nrows;
                    int local_row = global_row % nrows;
                    int eidx = expert_indices[batch];

                    const uint8_t* weight_row = (const uint8_t*)weight_base
                        + (long long)eidx * weight_stride
                        + (long long)local_row * blocks_per_row * Q6K_BLOCK_BYTES;

                    // Per-batch input: each expert reads its own activation.
                    const float* input = input_base + batch * ncols;

                    float sum = 0.0f;
                    for (int b = 0; b < blocks_per_row; b++) {
                        sum += esimd_q6k_dot(weight_row + b * Q6K_BLOCK_BYTES, input, b * QK_K);
                    }

                    output_base[global_row] = sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q6k_batched_perbatch error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q6k_batched_perbatch error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q6k_batched_perbatch unknown foreign exception\n");
        return -3;
    }
}


// ============================================================================
// ESIMD Q4_K AOS batched matvec for MoE down projection (per-batch input).
//
// Replaces the scalar sub-group `laiath_dequant_matvec_q4_k_batched_perbatch`
// with ESIMD block_load + SIMD dequant for 2-3x higher bandwidth utilization.
// Uses the existing `esimd_q4k_dot` template (defined above for gate+up SOA)
// with f32 input type for the AOS per-batch pattern.
//
// Down-proj shape: nrows=2048 (hidden_size), ncols=512 (intermediate) = 2
// blocks per row. n_batch=8 (n_experts_used) -> total_rows = 16384.
//
// IMPORTANT: this is the PER-BATCH variant where each expert reads its OWN
// activation from input_base[batch * ncols]. The shared-input variant
// `laiath_dequant_matvec_q4_k_batched` (where every expert reads the SAME
// input) is for gate/up only. Using the shared variant for down was the root
// cause of the Qwen3.6 blk.5+ cosine loss (see dequant_matvec.cpp:735).
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_k_batched_perbatch(
    const void* weight_base,
    const int* expert_indices,
    long long weight_stride,
    const float* input_base,    // [n_batch, ncols] per-batch input
    float* output_base,         // [n_batch * nrows] output
    int nrows, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        int total_rows = n_batch * nrows;
        int blocks_per_row = ncols / QK_K;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_rows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int global_row = (int)idx[0];
                    int batch = global_row / nrows;
                    int local_row = global_row % nrows;
                    int eidx = expert_indices[batch];

                    const uint8_t* weight_row = (const uint8_t*)weight_base
                        + (long long)eidx * weight_stride
                        + (long long)local_row * blocks_per_row * Q4K_BLOCK_BYTES;

                    // Per-batch input: each expert reads its own activation.
                    const float* input = input_base + batch * ncols;

                    float sum = 0.0f;
                    for (int b = 0; b < blocks_per_row; b++) {
                        sum += esimd_q4k_dot(weight_row + b * Q4K_BLOCK_BYTES, input, b * QK_K);
                    }

                    output_base[global_row] = sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_batched_perbatch error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_batched_perbatch error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_batched_perbatch unknown foreign exception\n");
        return -3;
    }
}


// ============================================================================
// Fused shared-expert (shexp) SOA bf16in kernels for Q8_0 and Q6_K.
//
// Q4_K_M has 20 Q8_0 + 20 Q6_K shexp layers (gate/up/down trio). The Q4_0-
// pure model uses fused shexp kernels that collapse the gate+up+SwiGLU chain
// AND dot_sigmoid into ONE kernel launch, and the down+scaled_accum into
// another ONE launch (2-launch pattern total):
//   Launch 1: gate+up+SwiGLU + dot_sigmoid (rows+1 threads)
//   Launch 2: down + scaled_accum_bf16
//
// These four kernels provide the same 2-launch pattern for Q8_0/Q6_K SOA:
//   Kernel 1: Q8_0 SOA fused gate+up+SwiGLU+dot_sigmoid (bf16 input, f32 output)
//   Kernel 2: Q6_K SOA fused gate+up+SwiGLU+dot_sigmoid (bf16 input, f32 output)
//   Kernel 3: Q8_0 SOA down + scaled_accum_bf16 (f32 input, bf16 accum)
//   Kernel 4: Q6_K SOA down + scaled_accum_bf16 (f32 input, bf16 accum)
//
// Kernels 1+2 use sycl::range<1>(rows + 1): threads [0..rows) compute the
// gate+up+SwiGLU per output row, and one extra thread at index `rows`
// computes the dot_sigmoid reduction (matching the Q4_0
// laiath_esimd_moe_gate_up_swiglu_dot_sigmoid_q4_0_soa_bf16 pattern).
// Kernels 3+4 use sycl::range<1>(nrows) unchanged.
//
// Q8_0 SOA layout: scales (fp16, 2B per 32-elem block), values (int8, 32B)
// Q6_K SOA layout: ql (128B), qh (64B), scales (i8[16] SIGNED), d (fp16)
// ============================================================================

// --- Kernel 1: Q8_0 SOA fused gate+up+SwiGLU + dot_sigmoid (bf16 input) ---
//
// For thread [0..rows):
//   gate_sum = dot(gate_row_r, input_bf16)
//   up_sum   = dot(up_row_r,   input_bf16)
//   output[r] = silu(gate_sum) * up_sum
// For thread rows (extra thread):
//   scalar[0] = sigmoid(dot(gate_inp_shexp, input_bf16))
//
// Matches the Q4_0 2-launch pattern: fuses the standalone dot_sigmoid_bf16
// call into the same kernel, using total_rows+1 work items. The extra thread
// shares the bf16 input activation read with the gate/up rows and writes
// scalar[0] for the downstream down+scaled_accum kernel.
extern "C" LAIATH_API
int laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in(
    const void* gate_scales_base, const void* gate_values_base,
    const void* up_scales_base,   const void* up_values_base,
    const uint16_t* input,
    float* output,
    const float* gate_inp_shexp,
    float* scalar,
    int rows, int ncols)
{
    try {
        auto& queue = get_queue();
        const sycl::half* gate_sc = (const sycl::half*)gate_scales_base;
        const int8_t*     gate_vl = (const int8_t*)gate_values_base;
        const sycl::half* up_sc   = (const sycl::half*)up_scales_base;
        const int8_t*     up_vl   = (const int8_t*)up_values_base;

        static constexpr int QK = 32;
        static constexpr int DOT_VL = 64;
        const int bpr = ncols / QK;

        // Task 4 opt: RPT=2 row batching. Each thread reads `input` ONCE and
        // computes (gate, up) × RPT=2 rows = 4 matvecs per input-load, cutting
        // input-load traffic by 2x and halving thread count (1024 -> 513),
        // closer to B390's 768 HW thread budget.
        // Fall back to RPT=1 when rows is odd. Set LAIATH_SHEXP_RPT=1 to force
        // RPT=1 path for A/B testing.
        static int shexp_rpt_cached = -1;
        if (shexp_rpt_cached < 0) {
            const char* s = std::getenv("LAIATH_SHEXP_RPT");
            shexp_rpt_cached = (s && *s == '1') ? 1 : 2;
        }
        const bool use_rpt2 = ((rows & 1) == 0) && (shexp_rpt_cached == 2);
        if (use_rpt2) {
            const int n_row_threads = rows / 2;
            const int total_work = n_row_threads + 1;
            queue.submit([&](sycl::handler& h) {
                h.parallel_for(
                    sycl::range<1>(total_work),
                    [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                        const int gid = (int)idx[0];
                        if (gid == n_row_threads) {
                            // Extra thread: dot_sigmoid (same as RPT=1 path).
                            simd<float, 8> partial_sums = 0.0f;
                            int acc_idx = 0;
                            int base = 0;
                            for (; base + DOT_VL <= ncols; base += DOT_VL) {
                                simd<float, DOT_VL> w = block_load<float, DOT_VL>(
                                    gate_inp_shexp + base);
                                simd<uint16_t, DOT_VL> raw = block_load<uint16_t, DOT_VL>(
                                    input + base);
                                simd<uint32_t, DOT_VL> bits = raw;
                                bits = bits << 16;
                                simd<float, DOT_VL> x = bits.template bit_cast_view<float>();
                                float dot = reduce<float>(w * x, std::plus<>());
                                partial_sums[acc_idx] += dot;
                                acc_idx = (acc_idx + 1) & 0x7;
                            }
                            float sum = reduce<float>(partial_sums, std::plus<>());
                            for (int i = base; i < ncols; i++) {
                                float xv = static_cast<float>(sycl::bit_cast<bf16>(input[i]));
                                sum += gate_inp_shexp[i] * xv;
                            }
                            scalar[0] = 1.0f / (1.0f + sycl::exp(-sum));
                            return;
                        }
                        const int row0 = gid * 2;
                        const int row1 = row0 + 1;
                        simd<float, 32> g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
                        const size_t sc0 = (size_t)row0 * bpr;
                        const size_t sc1 = (size_t)row1 * bpr;
                        const size_t vl0 = sc0 * QK;
                        const size_t vl1 = sc1 * QK;
                        for (int b = 0; b < bpr; b++) {
                            int col = b * QK;
                            const bf16* in_bf = reinterpret_cast<const bf16*>(input + col);
                            simd<float, 32> in_f = block_load<bf16, 32>(in_bf);
                            float gd0 = (float)(gate_sc[sc0 + b]);
                            float gd1 = (float)(gate_sc[sc1 + b]);
                            float ud0 = (float)(up_sc[sc0 + b]);
                            float ud1 = (float)(up_sc[sc1 + b]);
                            simd<int8_t, 32> gq0 = block_load<int8_t, 32>(
                                gate_vl + vl0 + b * QK, properties{alignment<1>});
                            simd<int8_t, 32> gq1 = block_load<int8_t, 32>(
                                gate_vl + vl1 + b * QK, properties{alignment<1>});
                            simd<int8_t, 32> uq0 = block_load<int8_t, 32>(
                                up_vl + vl0 + b * QK, properties{alignment<1>});
                            simd<int8_t, 32> uq1 = block_load<int8_t, 32>(
                                up_vl + vl1 + b * QK, properties{alignment<1>});
                            g0 += (convert<float>(gq0) * gd0) * in_f;
                            g1 += (convert<float>(gq1) * gd1) * in_f;
                            u0 += (convert<float>(uq0) * ud0) * in_f;
                            u1 += (convert<float>(uq1) * ud1) * in_f;
                        }
                        float gs0 = detail::sum<float, float, 32>(g0);
                        float gs1 = detail::sum<float, float, 32>(g1);
                        float us0 = detail::sum<float, float, 32>(u0);
                        float us1 = detail::sum<float, float, 32>(u1);
                        output[row0] = (gs0 / (1.0f + sycl::exp(-gs0))) * us0;
                        output[row1] = (gs1 / (1.0f + sycl::exp(-gs1))) * us1;
                    });
            });
            return 0;
        }

        const int total_work = rows + 1;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_work),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    const int gid = (int)idx[0];

                    if (gid == rows) {
                        // --- Extra thread: dot_sigmoid ---
                        // Mirrors laiath_esimd_dot_sigmoid_bf16: block_load<float, 64>
                        // for gate_inp_shexp (f32 weight) + block_load<uint16_t, 64>
                        // bit-shift for input (bf16), 8 rotating accumulators.
                        simd<float, 8> partial_sums = 0.0f;
                        int acc_idx = 0;
                        int base = 0;
                        for (; base + DOT_VL <= ncols; base += DOT_VL) {
                            simd<float, DOT_VL> w = block_load<float, DOT_VL>(
                                gate_inp_shexp + base);
                            simd<uint16_t, DOT_VL> raw = block_load<uint16_t, DOT_VL>(
                                input + base);
                            simd<uint32_t, DOT_VL> bits = raw;
                            bits = bits << 16;
                            simd<float, DOT_VL> x = bits.template bit_cast_view<float>();
                            float dot = reduce<float>(w * x, std::plus<>());
                            partial_sums[acc_idx] += dot;
                            acc_idx = (acc_idx + 1) & 0x7;
                        }
                        float sum = reduce<float>(partial_sums, std::plus<>());
                        for (int i = base; i < ncols; i++) {
                            float xv = static_cast<float>(sycl::bit_cast<bf16>(input[i]));
                            sum += gate_inp_shexp[i] * xv;
                        }
                        scalar[0] = 1.0f / (1.0f + sycl::exp(-sum));
                        return;
                    }

                    // --- Gate+up+SwiGLU row (same as non-fused version) ---
                    const int row = gid;

                    // Vector accumulators: FMA into simd<32>, reduce once at the end.
                    // Previously used 8-slot rotating scalar accumulators with one
                    // cross-lane reduction per block; now just one reduction per
                    // direction per output row.
                    simd<float, 32> gate_acc = 0.0f;
                    simd<float, 32> up_acc   = 0.0f;

                    const size_t sc_off = (size_t)row * bpr;
                    const size_t vl_off = (size_t)row * bpr * QK;

                    for (int b = 0; b < bpr; b++) {
                        int col = b * QK;

                        // Load bf16 input (32 elements) via native auto-upcast.
                        const bf16* in_bf = reinterpret_cast<const bf16*>(input + col);
                        simd<float, 32> in_f = block_load<bf16, 32>(in_bf);

                        // Gate: Q8_0 SOA dequant
                        float gd = (float)(gate_sc[sc_off + b]);
                        simd<int8_t, 32> gq = block_load<int8_t, 32>(
                            gate_vl + vl_off + b * QK, properties{alignment<1>});
                        simd<float, 32> gw = convert<float>(gq) * gd;

                        // Up: Q8_0 SOA dequant
                        float ud = (float)(up_sc[sc_off + b]);
                        simd<int8_t, 32> uq = block_load<int8_t, 32>(
                            up_vl + vl_off + b * QK, properties{alignment<1>});
                        simd<float, 32> uw = convert<float>(uq) * ud;

                        gate_acc += gw * in_f;
                        up_acc   += uw * in_f;
                    }

                    float gate_sum = detail::sum<float, float, 32>(gate_acc);
                    float up_sum   = detail::sum<float, float, 32>(up_acc);
                    float silu_gate = gate_sum / (1.0f + sycl::exp(-gate_sum));
                    output[row] = silu_gate * up_sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in unknown foreign exception\n");
        return -3;
    }
}

// --- Kernel 2: Q6_K SOA fused gate+up+SwiGLU + dot_sigmoid (bf16 input) ---
//
// Same structure as Kernel 1 but with Q6_K 6-bit dequant per 256-element block.
// Gate and up share the bf16 input load per block for amortization.
// Extra thread at index `rows` computes dot_sigmoid (same pattern as Q8_0).
extern "C" LAIATH_API
int laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in(
    const void* gate_ql_base, const void* gate_qh_base,
    const void* gate_scales_base, const void* gate_d_base,
    const void* up_ql_base, const void* up_qh_base,
    const void* up_scales_base, const void* up_d_base,
    const uint16_t* input,
    float* output,
    const float* gate_inp_shexp,
    float* scalar,
    int rows, int ncols)
{
    try {
        auto& queue = get_queue();
        const uint8_t*    g_ql = (const uint8_t*)gate_ql_base;
        const uint8_t*    g_qh = (const uint8_t*)gate_qh_base;
        const int8_t*     g_sc = (const int8_t*)gate_scales_base;
        const sycl::half* g_d  = (const sycl::half*)gate_d_base;
        const uint8_t*    u_ql = (const uint8_t*)up_ql_base;
        const uint8_t*    u_qh = (const uint8_t*)up_qh_base;
        const int8_t*     u_sc = (const int8_t*)up_scales_base;
        const sycl::half* u_d  = (const sycl::half*)up_d_base;

        static constexpr int DOT_VL = 64;
        const int bpr = ncols / QK_K;
        const int total_work = rows + 1;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_work),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    const int gid = (int)idx[0];

                    if (gid == rows) {
                        // --- Extra thread: dot_sigmoid ---
                        simd<float, 8> partial_sums = 0.0f;
                        int acc_idx = 0;
                        int base = 0;
                        for (; base + DOT_VL <= ncols; base += DOT_VL) {
                            simd<float, DOT_VL> w = block_load<float, DOT_VL>(
                                gate_inp_shexp + base);
                            simd<uint16_t, DOT_VL> raw = block_load<uint16_t, DOT_VL>(
                                input + base);
                            simd<uint32_t, DOT_VL> bits = raw;
                            bits = bits << 16;
                            simd<float, DOT_VL> x = bits.template bit_cast_view<float>();
                            float dot = reduce<float>(w * x, std::plus<>());
                            partial_sums[acc_idx] += dot;
                            acc_idx = (acc_idx + 1) & 0x7;
                        }
                        float sum = reduce<float>(partial_sums, std::plus<>());
                        for (int i = base; i < ncols; i++) {
                            float xv = static_cast<float>(sycl::bit_cast<bf16>(input[i]));
                            sum += gate_inp_shexp[i] * xv;
                        }
                        scalar[0] = 1.0f / (1.0f + sycl::exp(-sum));
                        return;
                    }

                    // --- Gate+up+SwiGLU row (same as non-fused version) ---
                    const int row = gid;

                    // Vector accumulators: sum FMAs into simd<32> then reduce once
                    // at the end of the block loop. Mirrors the T1 "tree-reduce once"
                    // pattern from esimd_q4k_dot_soa_fused (reduces FPU pressure from
                    // 16 cross-lane reductions per block to 1 per output row).
                    simd<float, 32> gate_acc = 0.0f;
                    simd<float, 32> up_acc   = 0.0f;

                    for (int b = 0; b < bpr; b++) {
                        const size_t blk = (size_t)row * bpr + b;
                        int col = b * QK_K;

                        // Load 256 bf16 input elements (shared between gate and up).
                        const bf16* in_bf = reinterpret_cast<const bf16*>(input + col);
                        simd<float, 64> x0 = block_load<bf16, 64>(in_bf + 0 * 64);
                        simd<float, 64> x1 = block_load<bf16, 64>(in_bf + 1 * 64);
                        simd<float, 64> x2 = block_load<bf16, 64>(in_bf + 2 * 64);
                        simd<float, 64> x3 = block_load<bf16, 64>(in_bf + 3 * 64);

                        // --- Gate Q6_K dequant + dot ---
                        {
                            const uint8_t* ql_p = g_ql + blk * 128;
                            const uint8_t* qh_p = g_qh + blk * 64;
                            const int8_t*  sc_p = g_sc + blk * 16;
                            float d = (float)(g_d[blk]);
                            simd<uint8_t, 64> ql_a = block_load<uint8_t, 64>(ql_p + 0);
                            simd<uint8_t, 64> ql_b = block_load<uint8_t, 64>(ql_p + 64);
                            simd<uint8_t, 64> qhv  = block_load<uint8_t, 64>(qh_p);
                            // Chunk 0 (elements 0..127)
                            {
                                simd<uint8_t, 32> qll = ql_a.select<32, 1>(0);
                                simd<uint8_t, 32> qlh = ql_a.select<32, 1>(32);
                                simd<uint8_t, 32> qhc = qhv.select<32, 1>(0);
                                simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qhc & 0x03) << 4)) - 32);
                                simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qhc >> 2) & 0x03) << 4)) - 32);
                                simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qhc >> 4) & 0x03) << 4)) - 32);
                                simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qhc >> 6) & 0x03) << 4)) - 32);
                                fq1.select<16,1>(0) *= d*(float)sc_p[0]; fq1.select<16,1>(16) *= d*(float)sc_p[1];
                                fq2.select<16,1>(0) *= d*(float)sc_p[2]; fq2.select<16,1>(16) *= d*(float)sc_p[3];
                                fq3.select<16,1>(0) *= d*(float)sc_p[4]; fq3.select<16,1>(16) *= d*(float)sc_p[5];
                                fq4.select<16,1>(0) *= d*(float)sc_p[6]; fq4.select<16,1>(16) *= d*(float)sc_p[7];
                                gate_acc += fq1 * x0.select<32,1>(0);
                                gate_acc += fq2 * x0.select<32,1>(32);
                                gate_acc += fq3 * x1.select<32,1>(0);
                                gate_acc += fq4 * x1.select<32,1>(32);
                            }
                            // Chunk 1 (elements 128..255)
                            {
                                simd<uint8_t, 32> qll = ql_b.select<32, 1>(0);
                                simd<uint8_t, 32> qlh = ql_b.select<32, 1>(32);
                                simd<uint8_t, 32> qhc = qhv.select<32, 1>(32);
                                simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qhc & 0x03) << 4)) - 32);
                                simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qhc >> 2) & 0x03) << 4)) - 32);
                                simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qhc >> 4) & 0x03) << 4)) - 32);
                                simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qhc >> 6) & 0x03) << 4)) - 32);
                                fq1.select<16,1>(0) *= d*(float)sc_p[8];  fq1.select<16,1>(16) *= d*(float)sc_p[9];
                                fq2.select<16,1>(0) *= d*(float)sc_p[10]; fq2.select<16,1>(16) *= d*(float)sc_p[11];
                                fq3.select<16,1>(0) *= d*(float)sc_p[12]; fq3.select<16,1>(16) *= d*(float)sc_p[13];
                                fq4.select<16,1>(0) *= d*(float)sc_p[14]; fq4.select<16,1>(16) *= d*(float)sc_p[15];
                                gate_acc += fq1 * x2.select<32,1>(0);
                                gate_acc += fq2 * x2.select<32,1>(32);
                                gate_acc += fq3 * x3.select<32,1>(0);
                                gate_acc += fq4 * x3.select<32,1>(32);
                            }
                        }
                        // --- Up Q6_K dequant + dot (reuses same x0..x3 input) ---
                        {
                            const uint8_t* ql_p = u_ql + blk * 128;
                            const uint8_t* qh_p = u_qh + blk * 64;
                            const int8_t*  sc_p = u_sc + blk * 16;
                            float d = (float)(u_d[blk]);
                            simd<uint8_t, 64> ql_a = block_load<uint8_t, 64>(ql_p + 0);
                            simd<uint8_t, 64> ql_b = block_load<uint8_t, 64>(ql_p + 64);
                            simd<uint8_t, 64> qhv  = block_load<uint8_t, 64>(qh_p);
                            // Chunk 0
                            {
                                simd<uint8_t, 32> qll = ql_a.select<32, 1>(0);
                                simd<uint8_t, 32> qlh = ql_a.select<32, 1>(32);
                                simd<uint8_t, 32> qhc = qhv.select<32, 1>(0);
                                simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qhc & 0x03) << 4)) - 32);
                                simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qhc >> 2) & 0x03) << 4)) - 32);
                                simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qhc >> 4) & 0x03) << 4)) - 32);
                                simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qhc >> 6) & 0x03) << 4)) - 32);
                                fq1.select<16,1>(0) *= d*(float)sc_p[0]; fq1.select<16,1>(16) *= d*(float)sc_p[1];
                                fq2.select<16,1>(0) *= d*(float)sc_p[2]; fq2.select<16,1>(16) *= d*(float)sc_p[3];
                                fq3.select<16,1>(0) *= d*(float)sc_p[4]; fq3.select<16,1>(16) *= d*(float)sc_p[5];
                                fq4.select<16,1>(0) *= d*(float)sc_p[6]; fq4.select<16,1>(16) *= d*(float)sc_p[7];
                                up_acc += fq1 * x0.select<32,1>(0);
                                up_acc += fq2 * x0.select<32,1>(32);
                                up_acc += fq3 * x1.select<32,1>(0);
                                up_acc += fq4 * x1.select<32,1>(32);
                            }
                            // Chunk 1
                            {
                                simd<uint8_t, 32> qll = ql_b.select<32, 1>(0);
                                simd<uint8_t, 32> qlh = ql_b.select<32, 1>(32);
                                simd<uint8_t, 32> qhc = qhv.select<32, 1>(32);
                                simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qhc & 0x03) << 4)) - 32);
                                simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qhc >> 2) & 0x03) << 4)) - 32);
                                simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qhc >> 4) & 0x03) << 4)) - 32);
                                simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qhc >> 6) & 0x03) << 4)) - 32);
                                fq1.select<16,1>(0) *= d*(float)sc_p[8];  fq1.select<16,1>(16) *= d*(float)sc_p[9];
                                fq2.select<16,1>(0) *= d*(float)sc_p[10]; fq2.select<16,1>(16) *= d*(float)sc_p[11];
                                fq3.select<16,1>(0) *= d*(float)sc_p[12]; fq3.select<16,1>(16) *= d*(float)sc_p[13];
                                fq4.select<16,1>(0) *= d*(float)sc_p[14]; fq4.select<16,1>(16) *= d*(float)sc_p[15];
                                up_acc += fq1 * x2.select<32,1>(0);
                                up_acc += fq2 * x2.select<32,1>(32);
                                up_acc += fq3 * x3.select<32,1>(0);
                                up_acc += fq4 * x3.select<32,1>(32);
                            }
                        }
                    }

                    float gate_sum = detail::sum<float, float, 32>(gate_acc);
                    float up_sum   = detail::sum<float, float, 32>(up_acc);
                    float silu_gate = gate_sum / (1.0f + sycl::exp(-gate_sum));
                    output[row] = silu_gate * up_sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in unknown foreign exception\n");
        return -3;
    }
}

// --- Kernel 2b: Q4_K SOA fused gate+up+SwiGLU + dot_sigmoid (bf16 input) ---
//
// Same thread-grid / dot_sigmoid / SwiGLU epilogue as Kernel 2 (Q6_K twin
// above), but the per-block gate+up dequant is Q4_K's affine form
// (nibble * d * sc - dmin * mn), computed via the existing
// esimd_q4k_dot_soa_fused<bf16> helper (shared bf16 input load, persistent
// simd<32> accumulators, single reduce per row after the block loop).
extern "C" LAIATH_API
int laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in(
    const void* gate_d_base,      const void* gate_dmin_base,
    const void* gate_scales_base, const void* gate_qs_base,
    const void* up_d_base,        const void* up_dmin_base,
    const void* up_scales_base,   const void* up_qs_base,
    const uint16_t* input,
    float* output,
    const float* gate_inp_shexp,
    float* scalar,
    int rows, int ncols)
{
    try {
        auto& queue = get_queue();
        const sycl::half* gd    = (const sycl::half*)gate_d_base;
        const sycl::half* gdmin = (const sycl::half*)gate_dmin_base;
        const uint8_t*    gsc   = (const uint8_t*)gate_scales_base;
        const uint8_t*    gqs   = (const uint8_t*)gate_qs_base;
        const sycl::half* ud    = (const sycl::half*)up_d_base;
        const sycl::half* udmin = (const sycl::half*)up_dmin_base;
        const uint8_t*    usc   = (const uint8_t*)up_scales_base;
        const uint8_t*    uqs   = (const uint8_t*)up_qs_base;

        static constexpr int DOT_VL = 64;
        const int bpr = ncols / QK_K;
        const int total_work = rows + 1;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_work),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    const int gid = (int)idx[0];

                    if (gid == rows) {
                        // --- Extra thread: dot_sigmoid (verbatim from Q6_K twin) ---
                        simd<float, 8> partial_sums = 0.0f;
                        int acc_idx = 0;
                        int base = 0;
                        for (; base + DOT_VL <= ncols; base += DOT_VL) {
                            simd<float, DOT_VL> w = block_load<float, DOT_VL>(
                                gate_inp_shexp + base);
                            simd<uint16_t, DOT_VL> raw = block_load<uint16_t, DOT_VL>(
                                input + base);
                            simd<uint32_t, DOT_VL> bits = raw;
                            bits = bits << 16;
                            simd<float, DOT_VL> x = bits.template bit_cast_view<float>();
                            float dot = reduce<float>(w * x, std::plus<>());
                            partial_sums[acc_idx] += dot;
                            acc_idx = (acc_idx + 1) & 0x7;
                        }
                        float sum = reduce<float>(partial_sums, std::plus<>());
                        for (int i = base; i < ncols; i++) {
                            float xv = static_cast<float>(sycl::bit_cast<bf16>(input[i]));
                            sum += gate_inp_shexp[i] * xv;
                        }
                        scalar[0] = 1.0f / (1.0f + sycl::exp(-sum));
                        return;
                    }

                    // --- Gate+up+SwiGLU row: per-block esimd_q4k_dot_soa_fused<bf16> ---
                    const int row = gid;
                    const bf16* in_bf = reinterpret_cast<const bf16*>(input);

                    simd<float, 32> gate_acc = 0.0f;
                    simd<float, 32> up_acc   = 0.0f;

                    const size_t blk_base = (size_t)row * bpr;

                    for (int b = 0; b < bpr; b++) {
                        const size_t blk = blk_base + b;
                        int col = b * QK_K;

                        esimd_q4k_dot_soa_fused<bf16>(
                            gd    + blk, gdmin + blk,
                            gsc   + blk * 12, gqs + blk * 128,
                            ud    + blk, udmin + blk,
                            usc   + blk * 12, uqs + blk * 128,
                            in_bf, col,
                            gate_acc, up_acc);
                    }

                    float gate_sum = detail::sum<float, float, 32>(gate_acc);
                    float up_sum   = detail::sum<float, float, 32>(up_acc);
                    float silu_gate = gate_sum / (1.0f + sycl::exp(-gate_sum));
                    output[row] = silu_gate * up_sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in error: %s\n", e.what());
        return -1;
    }
}

// --- Kernel 3: Q8_0 SOA down + scaled_accum_bf16 (f32 input, bf16 accum) ---
//
// For each output row n:
//   dot_val = dot(down_row_n, input_f32)
//   accum_bf16[n] = bf16(bf16_to_f32(accum_bf16[n]) + scalar[0] * dot_val)
//
// RTE rounding matches laiath_esimd_dequant_matvec_q4_0_soa_bf16in_scaled_accum_bf16.
extern "C" LAIATH_API
int laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16(
    const void* down_scales_base, const void* down_values_base,
    const float* input,
    uint16_t* accum_bf16,
    const float* scalar,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const sycl::half* dsc = (const sycl::half*)down_scales_base;
        const int8_t*     dvl = (const int8_t*)down_values_base;

        static constexpr int QK = 32;
        const int bpr = ncols / QK;

        // K_SPLIT=2: two threads cooperate on one output row; each handles
        // bpr/2 blocks (= 8 at production shape ncols=512, bpr=16). This
        // doubles thread count to 4096 to improve EU occupancy. K_SPLIT=4
        // was measured 87.8 GB/s (worse than K_SPLIT=2 at 91.5 GB/s) — barrier
        // overhead grows faster than the occupancy gain.
        const bool use_ksplit2 = (bpr >= 2 && (bpr & 1) == 0);
        if (use_ksplit2) {
            constexpr int K_SPLIT = 2;
            queue.submit([&](sycl::handler& h) {
                h.parallel_for(
                    sycl::nd_range<1>(nrows * K_SPLIT, K_SPLIT),
                    [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                        constexpr int SLM_SIZE = K_SPLIT * (int)sizeof(float);
                        slm_init(SLM_SIZE);

                        const int row   = (int)it.get_group(0);
                        const int k_tid = (int)it.get_local_id(0);
                        const int blocks_per_k = bpr / K_SPLIT;
                        const int blk_start = k_tid * blocks_per_k;
                        const int blk_end   = blk_start + blocks_per_k;

                        simd<float, 32> dot_acc = 0.0f;

                        const size_t sc_off = (size_t)row * bpr;
                        const size_t vl_off = (size_t)row * bpr * QK;

                        for (int b = blk_start; b < blk_end; b++) {
                            int col = b * QK;

                            simd<float, 32> in_f = block_load<float, 32>(input + col);

                            float d = (float)(dsc[sc_off + b]);
                            simd<int8_t, 32> qv = block_load<int8_t, 32>(
                                dvl + vl_off + b * QK, properties{alignment<1>});
                            simd<float, 32> w = convert<float>(qv) * d;

                            dot_acc += w * in_f;
                        }

                        float dot_partial = detail::sum<float, float, 32>(dot_acc);
                        uint32_t slm_off = k_tid * (uint32_t)sizeof(float);
                        simd<float, 1> sp = dot_partial;
                        slm_block_store<float, 1>(slm_off, sp);
                        barrier();

                        if (k_tid == 0) {
                            simd<float, K_SPLIT> all = slm_block_load<float, K_SPLIT>(0);
                            float dot_val = 0.0f;
                            #pragma unroll
                            for (int t = 0; t < K_SPLIT; t++) dot_val += all[t];

                            using sycl::ext::oneapi::bfloat16;
                            float s = scalar[0];
                            uint16_t prev_bits = accum_bf16[row];
                            float prev = static_cast<float>(sycl::bit_cast<bfloat16>(prev_bits));
                            float result = prev + s * dot_val;
                            uint32_t rbits = sycl::bit_cast<uint32_t>(result);
                            uint32_t rounding = ((rbits >> 16) & 1u) + 0x7FFFu;
                            rbits = rbits + rounding;
                            accum_bf16[row] = (uint16_t)(rbits >> 16);
                        }
                    });
            });
            return 0;
        }

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(nrows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    const int row = (int)idx[0];
                    simd<float, 32> dot_acc = 0.0f;

                    const size_t sc_off = (size_t)row * bpr;
                    const size_t vl_off = (size_t)row * bpr * QK;

                    for (int b = 0; b < bpr; b++) {
                        int col = b * QK;

                        simd<float, 32> in_f = block_load<float, 32>(input + col);

                        float d = (float)(dsc[sc_off + b]);
                        simd<int8_t, 32> qv = block_load<int8_t, 32>(
                            dvl + vl_off + b * QK, properties{alignment<1>});
                        simd<float, 32> w = convert<float>(qv) * d;

                        dot_acc += w * in_f;
                    }

                    float dot_val = detail::sum<float, float, 32>(dot_acc);

                    using sycl::ext::oneapi::bfloat16;
                    float s = scalar[0];
                    uint16_t prev_bits = accum_bf16[row];
                    float prev = static_cast<float>(sycl::bit_cast<bfloat16>(prev_bits));
                    float result = prev + s * dot_val;
                    uint32_t rbits = sycl::bit_cast<uint32_t>(result);
                    uint32_t rounding = ((rbits >> 16) & 1u) + 0x7FFFu;
                    rbits = rbits + rounding;
                    accum_bf16[row] = (uint16_t)(rbits >> 16);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_down_scaled_accum_q8_0_soa_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_down_scaled_accum_q8_0_soa_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_down_scaled_accum_q8_0_soa_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// R2R batch-invariance fix: decode-order m-row Q8_0 shared-expert
// kernels. ONE launch for m tokens each; token t's output is bit-equal to the
// 1-row kernel above run on token t alone (the seq=1 decode MoE). Each lambda
// body is the 1-row body token for token -- the same branch the 1-row FFI takes
// (gate_up: RPT=2 when rows is even and LAIATH_SHEXP_RPT != 1, else RPT=1;
// down: K_SPLIT=2 when bpr is even, else one thread per row) -- with a token
// grid dimension (outermost) and the token offset into input / output /
// scalar / accum. The `_m` kernels are NOT this order (RPT=1 row bodies and a
// one-thread down row instead of the K_SPLIT=2 SLM pair).
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in_decode_order_m(
    const void* gate_scales_base, const void* gate_values_base,
    const void* up_scales_base,   const void* up_values_base,
    const uint16_t* input,       // [m, ncols] bf16
    float* output,               // [m, rows] f32
    const float* gate_inp_shexp, // [ncols] f32, shared
    float* scalar,               // [m] f32
    int rows, int ncols, int m)
{
    try {
        if (m <= 0) return -1;
        auto& queue = get_queue();
        const sycl::half* gate_sc = (const sycl::half*)gate_scales_base;
        const int8_t*     gate_vl = (const int8_t*)gate_values_base;
        const sycl::half* up_sc   = (const sycl::half*)up_scales_base;
        const int8_t*     up_vl   = (const int8_t*)up_values_base;

        static constexpr int QK = 32;
        static constexpr int DOT_VL = 64;
        const int bpr = ncols / QK;

        // Same branch decision as the 1-row FFI (same env, same parity test).
        static int shexp_rpt_cached = -1;
        if (shexp_rpt_cached < 0) {
            const char* s = std::getenv("LAIATH_SHEXP_RPT");
            shexp_rpt_cached = (s && *s == '1') ? 1 : 2;
        }
        const bool use_rpt2 = ((rows & 1) == 0) && (shexp_rpt_cached == 2);
        if (use_rpt2) {
            const int n_row_threads = rows / 2;
            const int per_tok = n_row_threads + 1;
            queue.submit([&](sycl::handler& h) {
                h.parallel_for(
                    sycl::range<1>((size_t)m * per_tok),
                    [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                        const int gall = (int)idx[0];
                        const int tok  = gall / per_tok;
                        const int gid  = gall % per_tok;
                        const uint16_t* in_t  = input + (size_t)tok * ncols;
                        float*          out_t = output + (size_t)tok * rows;
                        if (gid == n_row_threads) {
                            simd<float, 8> partial_sums = 0.0f;
                            int acc_idx = 0;
                            int base = 0;
                            for (; base + DOT_VL <= ncols; base += DOT_VL) {
                                simd<float, DOT_VL> w = block_load<float, DOT_VL>(
                                    gate_inp_shexp + base);
                                simd<uint16_t, DOT_VL> raw = block_load<uint16_t, DOT_VL>(
                                    in_t + base);
                                simd<uint32_t, DOT_VL> bits = raw;
                                bits = bits << 16;
                                simd<float, DOT_VL> x = bits.template bit_cast_view<float>();
                                float dot = reduce<float>(w * x, std::plus<>());
                                partial_sums[acc_idx] += dot;
                                acc_idx = (acc_idx + 1) & 0x7;
                            }
                            float sum = reduce<float>(partial_sums, std::plus<>());
                            for (int i = base; i < ncols; i++) {
                                float xv = static_cast<float>(sycl::bit_cast<bf16>(in_t[i]));
                                sum += gate_inp_shexp[i] * xv;
                            }
                            scalar[tok] = 1.0f / (1.0f + sycl::exp(-sum));
                            return;
                        }
                        const int row0 = gid * 2;
                        const int row1 = row0 + 1;
                        simd<float, 32> g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
                        const size_t sc0 = (size_t)row0 * bpr;
                        const size_t sc1 = (size_t)row1 * bpr;
                        const size_t vl0 = sc0 * QK;
                        const size_t vl1 = sc1 * QK;
                        for (int b = 0; b < bpr; b++) {
                            int col = b * QK;
                            const bf16* in_bf = reinterpret_cast<const bf16*>(in_t + col);
                            simd<float, 32> in_f = block_load<bf16, 32>(in_bf);
                            float gd0 = (float)(gate_sc[sc0 + b]);
                            float gd1 = (float)(gate_sc[sc1 + b]);
                            float ud0 = (float)(up_sc[sc0 + b]);
                            float ud1 = (float)(up_sc[sc1 + b]);
                            simd<int8_t, 32> gq0 = block_load<int8_t, 32>(
                                gate_vl + vl0 + b * QK, properties{alignment<1>});
                            simd<int8_t, 32> gq1 = block_load<int8_t, 32>(
                                gate_vl + vl1 + b * QK, properties{alignment<1>});
                            simd<int8_t, 32> uq0 = block_load<int8_t, 32>(
                                up_vl + vl0 + b * QK, properties{alignment<1>});
                            simd<int8_t, 32> uq1 = block_load<int8_t, 32>(
                                up_vl + vl1 + b * QK, properties{alignment<1>});
                            g0 += (convert<float>(gq0) * gd0) * in_f;
                            g1 += (convert<float>(gq1) * gd1) * in_f;
                            u0 += (convert<float>(uq0) * ud0) * in_f;
                            u1 += (convert<float>(uq1) * ud1) * in_f;
                        }
                        float gs0 = detail::sum<float, float, 32>(g0);
                        float gs1 = detail::sum<float, float, 32>(g1);
                        float us0 = detail::sum<float, float, 32>(u0);
                        float us1 = detail::sum<float, float, 32>(u1);
                        out_t[row0] = (gs0 / (1.0f + sycl::exp(-gs0))) * us0;
                        out_t[row1] = (gs1 / (1.0f + sycl::exp(-gs1))) * us1;
                    });
            });
            return 0;
        }

        const int per_tok = rows + 1;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>((size_t)m * per_tok),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    const int gall = (int)idx[0];
                    const int tok  = gall / per_tok;
                    const int gid  = gall % per_tok;
                    const uint16_t* in_t  = input + (size_t)tok * ncols;
                    float*          out_t = output + (size_t)tok * rows;

                    if (gid == rows) {
                        simd<float, 8> partial_sums = 0.0f;
                        int acc_idx = 0;
                        int base = 0;
                        for (; base + DOT_VL <= ncols; base += DOT_VL) {
                            simd<float, DOT_VL> w = block_load<float, DOT_VL>(
                                gate_inp_shexp + base);
                            simd<uint16_t, DOT_VL> raw = block_load<uint16_t, DOT_VL>(
                                in_t + base);
                            simd<uint32_t, DOT_VL> bits = raw;
                            bits = bits << 16;
                            simd<float, DOT_VL> x = bits.template bit_cast_view<float>();
                            float dot = reduce<float>(w * x, std::plus<>());
                            partial_sums[acc_idx] += dot;
                            acc_idx = (acc_idx + 1) & 0x7;
                        }
                        float sum = reduce<float>(partial_sums, std::plus<>());
                        for (int i = base; i < ncols; i++) {
                            float xv = static_cast<float>(sycl::bit_cast<bf16>(in_t[i]));
                            sum += gate_inp_shexp[i] * xv;
                        }
                        scalar[tok] = 1.0f / (1.0f + sycl::exp(-sum));
                        return;
                    }

                    const int row = gid;
                    simd<float, 32> gate_acc = 0.0f;
                    simd<float, 32> up_acc   = 0.0f;
                    const size_t sc_off = (size_t)row * bpr;
                    const size_t vl_off = (size_t)row * bpr * QK;
                    for (int b = 0; b < bpr; b++) {
                        int col = b * QK;
                        const bf16* in_bf = reinterpret_cast<const bf16*>(in_t + col);
                        simd<float, 32> in_f = block_load<bf16, 32>(in_bf);
                        float gd = (float)(gate_sc[sc_off + b]);
                        simd<int8_t, 32> gq = block_load<int8_t, 32>(
                            gate_vl + vl_off + b * QK, properties{alignment<1>});
                        simd<float, 32> gw = convert<float>(gq) * gd;
                        float ud = (float)(up_sc[sc_off + b]);
                        simd<int8_t, 32> uq = block_load<int8_t, 32>(
                            up_vl + vl_off + b * QK, properties{alignment<1>});
                        simd<float, 32> uw = convert<float>(uq) * ud;
                        gate_acc += gw * in_f;
                        up_acc   += uw * in_f;
                    }
                    float gate_sum = detail::sum<float, float, 32>(gate_acc);
                    float up_sum   = detail::sum<float, float, 32>(up_acc);
                    float silu_gate = gate_sum / (1.0f + sycl::exp(-gate_sum));
                    out_t[row] = silu_gate * up_sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_gate_up_q8_0_decode_order_m error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_gate_up_q8_0_decode_order_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_gate_up_q8_0_decode_order_m unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16_decode_order_m(
    const void* down_scales_base, const void* down_values_base,
    const float* input,         // [m, ncols] f32
    uint16_t* accum_bf16,       // [m, nrows] bf16 read-modify-write
    const float* scalar,        // [m] f32
    int nrows, int ncols, int m)
{
    try {
        if (m <= 0) return -1;
        auto& queue = get_queue();
        const sycl::half* dsc = (const sycl::half*)down_scales_base;
        const int8_t*     dvl = (const int8_t*)down_values_base;

        static constexpr int QK = 32;
        const int bpr = ncols / QK;

        const bool use_ksplit2 = (bpr >= 2 && (bpr & 1) == 0);
        if (use_ksplit2) {
            constexpr int K_SPLIT = 2;
            queue.submit([&](sycl::handler& h) {
                h.parallel_for(
                    sycl::nd_range<1>((size_t)m * nrows * K_SPLIT, K_SPLIT),
                    [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                        constexpr int SLM_SIZE = K_SPLIT * (int)sizeof(float);
                        slm_init(SLM_SIZE);

                        const int gall  = (int)it.get_group(0);
                        const int tok   = gall / nrows;
                        const int row   = gall % nrows;
                        const int k_tid = (int)it.get_local_id(0);
                        const int blocks_per_k = bpr / K_SPLIT;
                        const int blk_start = k_tid * blocks_per_k;
                        const int blk_end   = blk_start + blocks_per_k;
                        const float* in_t   = input + (size_t)tok * ncols;
                        uint16_t*    acc_t  = accum_bf16 + (size_t)tok * nrows;

                        simd<float, 32> dot_acc = 0.0f;

                        const size_t sc_off = (size_t)row * bpr;
                        const size_t vl_off = (size_t)row * bpr * QK;

                        for (int b = blk_start; b < blk_end; b++) {
                            int col = b * QK;

                            simd<float, 32> in_f = block_load<float, 32>(in_t + col);

                            float d = (float)(dsc[sc_off + b]);
                            simd<int8_t, 32> qv = block_load<int8_t, 32>(
                                dvl + vl_off + b * QK, properties{alignment<1>});
                            simd<float, 32> w = convert<float>(qv) * d;

                            dot_acc += w * in_f;
                        }

                        float dot_partial = detail::sum<float, float, 32>(dot_acc);
                        uint32_t slm_off = k_tid * (uint32_t)sizeof(float);
                        simd<float, 1> sp = dot_partial;
                        slm_block_store<float, 1>(slm_off, sp);
                        barrier();

                        if (k_tid == 0) {
                            simd<float, K_SPLIT> all = slm_block_load<float, K_SPLIT>(0);
                            float dot_val = 0.0f;
                            #pragma unroll
                            for (int t = 0; t < K_SPLIT; t++) dot_val += all[t];

                            using sycl::ext::oneapi::bfloat16;
                            float s = scalar[tok];
                            uint16_t prev_bits = acc_t[row];
                            float prev = static_cast<float>(sycl::bit_cast<bfloat16>(prev_bits));
                            float result = prev + s * dot_val;
                            uint32_t rbits = sycl::bit_cast<uint32_t>(result);
                            uint32_t rounding = ((rbits >> 16) & 1u) + 0x7FFFu;
                            rbits = rbits + rounding;
                            acc_t[row] = (uint16_t)(rbits >> 16);
                        }
                    });
            });
            return 0;
        }

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>((size_t)m * nrows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    const int gall = (int)idx[0];
                    const int tok  = gall / nrows;
                    const int row  = gall % nrows;
                    const float* in_t  = input + (size_t)tok * ncols;
                    uint16_t*    acc_t = accum_bf16 + (size_t)tok * nrows;
                    simd<float, 32> dot_acc = 0.0f;

                    const size_t sc_off = (size_t)row * bpr;
                    const size_t vl_off = (size_t)row * bpr * QK;

                    for (int b = 0; b < bpr; b++) {
                        int col = b * QK;
                        simd<float, 32> in_f = block_load<float, 32>(in_t + col);
                        float d = (float)(dsc[sc_off + b]);
                        simd<int8_t, 32> qv = block_load<int8_t, 32>(
                            dvl + vl_off + b * QK, properties{alignment<1>});
                        simd<float, 32> w = convert<float>(qv) * d;
                        dot_acc += w * in_f;
                    }

                    float dot_val = detail::sum<float, float, 32>(dot_acc);

                    using sycl::ext::oneapi::bfloat16;
                    float s = scalar[tok];
                    uint16_t prev_bits = acc_t[row];
                    float prev = static_cast<float>(sycl::bit_cast<bfloat16>(prev_bits));
                    float result = prev + s * dot_val;
                    uint32_t rbits = sycl::bit_cast<uint32_t>(result);
                    uint32_t rounding = ((rbits >> 16) & 1u) + 0x7FFFu;
                    rbits = rbits + rounding;
                    acc_t[row] = (uint16_t)(rbits >> 16);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_down_q8_0_decode_order_m error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_down_q8_0_decode_order_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_down_q8_0_decode_order_m unknown foreign exception\n");
        return -3;
    }
}

// --- Kernel 4: Q6_K SOA down + scaled_accum_bf16 (f32 input, bf16 accum) ---
//
// Same pattern as Kernel 3 but with Q6_K 6-bit dequant per 256-element block.
extern "C" LAIATH_API
int laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16(
    const void* down_ql_base, const void* down_qh_base,
    const void* down_scales_base, const void* down_d_base,
    const float* input,
    uint16_t* accum_bf16,
    const float* scalar,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const uint8_t*    dql = (const uint8_t*)down_ql_base;
        const uint8_t*    dqh = (const uint8_t*)down_qh_base;
        const int8_t*     dsc = (const int8_t*)down_scales_base;
        const sycl::half* dd  = (const sycl::half*)down_d_base;

        const int bpr = ncols / QK_K;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(nrows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    const int row = (int)idx[0];

                    // Vector accumulator: FMA into simd<32>, reduce once at the end.
                    // Removes 8 cross-lane reductions per block (was detail::sum per
                    // fq*x term; now one detail::sum per output row).
                    simd<float, 32> dot_acc = 0.0f;

                    for (int b = 0; b < bpr; b++) {
                        const size_t blk = (size_t)row * bpr + b;
                        int col = b * QK_K;

                        simd<float, 64> x0 = block_load<float, 64>(input + col + 0*64);
                        simd<float, 64> x1 = block_load<float, 64>(input + col + 1*64);
                        simd<float, 64> x2 = block_load<float, 64>(input + col + 2*64);
                        simd<float, 64> x3 = block_load<float, 64>(input + col + 3*64);

                        const uint8_t* ql_p = dql + blk * 128;
                        const uint8_t* qh_p = dqh + blk * 64;
                        const int8_t*  sc_p = dsc + blk * 16;
                        float d = (float)(dd[blk]);

                        simd<uint8_t, 64> ql_a = block_load<uint8_t, 64>(ql_p + 0);
                        simd<uint8_t, 64> ql_b = block_load<uint8_t, 64>(ql_p + 64);
                        simd<uint8_t, 64> qhv  = block_load<uint8_t, 64>(qh_p);

                        // Chunk 0 (elements 0..127)
                        {
                            simd<uint8_t, 32> qll = ql_a.select<32,1>(0);
                            simd<uint8_t, 32> qlh = ql_a.select<32,1>(32);
                            simd<uint8_t, 32> qhc = qhv.select<32,1>(0);
                            simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qhc & 0x03) << 4)) - 32);
                            simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qhc >> 2) & 0x03) << 4)) - 32);
                            simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qhc >> 4) & 0x03) << 4)) - 32);
                            simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qhc >> 6) & 0x03) << 4)) - 32);
                            fq1.select<16,1>(0) *= d*(float)sc_p[0]; fq1.select<16,1>(16) *= d*(float)sc_p[1];
                            fq2.select<16,1>(0) *= d*(float)sc_p[2]; fq2.select<16,1>(16) *= d*(float)sc_p[3];
                            fq3.select<16,1>(0) *= d*(float)sc_p[4]; fq3.select<16,1>(16) *= d*(float)sc_p[5];
                            fq4.select<16,1>(0) *= d*(float)sc_p[6]; fq4.select<16,1>(16) *= d*(float)sc_p[7];
                            dot_acc += fq1 * x0.select<32,1>(0);
                            dot_acc += fq2 * x0.select<32,1>(32);
                            dot_acc += fq3 * x1.select<32,1>(0);
                            dot_acc += fq4 * x1.select<32,1>(32);
                        }
                        // Chunk 1 (elements 128..255)
                        {
                            simd<uint8_t, 32> qll = ql_b.select<32,1>(0);
                            simd<uint8_t, 32> qlh = ql_b.select<32,1>(32);
                            simd<uint8_t, 32> qhc = qhv.select<32,1>(32);
                            simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qhc & 0x03) << 4)) - 32);
                            simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qhc >> 2) & 0x03) << 4)) - 32);
                            simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qhc >> 4) & 0x03) << 4)) - 32);
                            simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qhc >> 6) & 0x03) << 4)) - 32);
                            fq1.select<16,1>(0) *= d*(float)sc_p[8];  fq1.select<16,1>(16) *= d*(float)sc_p[9];
                            fq2.select<16,1>(0) *= d*(float)sc_p[10]; fq2.select<16,1>(16) *= d*(float)sc_p[11];
                            fq3.select<16,1>(0) *= d*(float)sc_p[12]; fq3.select<16,1>(16) *= d*(float)sc_p[13];
                            fq4.select<16,1>(0) *= d*(float)sc_p[14]; fq4.select<16,1>(16) *= d*(float)sc_p[15];
                            dot_acc += fq1 * x2.select<32,1>(0);
                            dot_acc += fq2 * x2.select<32,1>(32);
                            dot_acc += fq3 * x3.select<32,1>(0);
                            dot_acc += fq4 * x3.select<32,1>(32);
                        }
                    }

                    float dot_sum = detail::sum<float, float, 32>(dot_acc);
                    using sycl::ext::oneapi::bfloat16;
                    float s = scalar[0];
                    uint16_t prev_bits = accum_bf16[row];
                    float prev = static_cast<float>(sycl::bit_cast<bfloat16>(prev_bits));
                    float result = prev + s * dot_sum;
                    uint32_t rbits = sycl::bit_cast<uint32_t>(result);
                    uint32_t rounding = ((rbits >> 16) & 1u) + 0x7FFFu;
                    rbits = rbits + rounding;
                    accum_bf16[row] = (uint16_t)(rbits >> 16);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_down_scaled_accum_q6_k_soa_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_down_scaled_accum_q6_k_soa_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_down_scaled_accum_q6_k_soa_bf16 unknown foreign exception\n");
        return -3;
    }
}

// --- Kernel 4b: Q4_K SOA down + scaled_accum_bf16 (f32 input, bf16 accum) ---
//
// Same pattern as Kernel 4 (Q6_K down) but Q4_K affine dequant per 256-element
// block. Plane order is (d, dmin, scales, qs) to match the existing Q4_K
// gate+up / routed kernels — do NOT use the Q6_K (ql, qh, scales, d) order.
// Inner per-block body is the exact chunk loop from
// laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch.
extern "C" LAIATH_API
int laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16(
    const void* down_d_base,      const void* down_dmin_base,
    const void* down_scales_base, const void* down_qs_base,
    const float* input,
    uint16_t* accum_bf16,
    const float* scalar,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const sycl::half* d_g      = (const sycl::half*)down_d_base;
        const sycl::half* dmin_g   = (const sycl::half*)down_dmin_base;
        const uint8_t*     scales_g = (const uint8_t*)down_scales_base;
        const uint8_t*     qs_g     = (const uint8_t*)down_qs_base;

        const int bpr = ncols / QK_K;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(nrows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    const int row = (int)idx[0];

                    simd<float, 32> acc = 0.0f;

                    for (int b = 0; b < bpr; b++) {
                        const size_t blk = (size_t)row * bpr + b;
                        int col_base = b * QK_K;

                        float d    = (float)(d_g[blk]);
                        float dmin = (float)(dmin_g[blk]);
                        float sc[8], mn[8];
                        decode_q4k_scales(scales_g + blk * 12, sc, mn);
                        const uint8_t* qs_p = qs_g + blk * 128;

                        #pragma unroll
                        for (int chunk = 0; chunk < 4; chunk++) {
                            int is_lo = 2 * chunk, is_hi = 2 * chunk + 1;
                            float d_sc_lo = d*sc[is_lo], d_mn_lo = dmin*mn[is_lo];
                            float d_sc_hi = d*sc[is_hi], d_mn_hi = dmin*mn[is_hi];
                            simd<uint8_t,32> packed = block_load<uint8_t,32>(qs_p + chunk*32, properties{alignment<32>});
                            simd<float,32> lo = convert<float>(simd<int32_t,32>(packed & 0x0F));
                            simd<float,32> hi = convert<float>(simd<int32_t,32>((packed >> 4) & 0x0F));
                            lo = lo * d_sc_lo - d_mn_lo;   // affine — the dmin term MUST be here
                            hi = hi * d_sc_hi - d_mn_hi;
                            simd<float,32> in_lo = block_load<float,32>(input + col_base + is_lo*32);
                            simd<float,32> in_hi = block_load<float,32>(input + col_base + is_hi*32);
                            acc += lo * in_lo;
                            acc += hi * in_hi;
                        }
                    }

                    float dot_sum = detail::sum<float, float, 32>(acc);
                    using sycl::ext::oneapi::bfloat16;
                    float s = scalar[0];
                    uint16_t prev_bits = accum_bf16[row];
                    float prev = static_cast<float>(sycl::bit_cast<bfloat16>(prev_bits));
                    float result = prev + s * dot_sum;
                    uint32_t rbits = sycl::bit_cast<uint32_t>(result);
                    uint32_t rounding = ((rbits >> 16) & 1u) + 0x7FFFu;
                    rbits = rbits + rounding;
                    accum_bf16[row] = (uint16_t)(rbits >> 16);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_down_scaled_accum_q4_k_soa_bf16 error: %s\n", e.what());
        return -1;
    }
}

// ============================================================================
// SOA batched down-projection kernels for MoE routed experts.
//
// These are the SOA equivalents of the AOS per-batch down kernels
// (`laiath_esimd_dequant_matvec_q{4,6}_k_batched_perbatch`) above. The SOA
// layout enables aligned `block_load` for the weight fields (qs, scales, d, ...)
// instead of striding through the packed 144/210-byte AOS blocks. Each thread
// handles one (batch, row) pair. Input is PER-BATCH: each expert reads its own
// SwiGLU activation from `input_base[batch * ncols .. (batch+1) * ncols]`.
//
// Down-proj shape: nrows=hidden_size(2048), ncols=intermediate(512) = 2 blocks
// per row (QK_K=256). n_batch=8 (n_experts_used) -> total_rows = 16384.
//
// SOA field indexing: all fields are laid out as [expert][row][block] contiguous.
// Per-expert block offset for row `local_row`, block `b`:
//   blk = (eidx * nrows + local_row) * blocks_per_row + b
// ============================================================================

// --- Q4_K SOA batched down (per-batch f32 input) ---
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch(
    const void* d_base,      const void* dmin_base,
    const void* scales_base, const void* qs_base,
    const int*  expert_indices,
    const float* input_base,    // [n_batch, ncols] per-batch input
    float* output_base,         // [n_batch * nrows] output
    int nrows, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        int blocks_per_row = ncols / QK_K;

        const sycl::half* d_g      = (const sycl::half*)d_base;
        const sycl::half* dmin_g   = (const sycl::half*)dmin_base;
        const uint8_t*    scales_g = (const uint8_t*)scales_base;
        const uint8_t*    qs_g     = (const uint8_t*)qs_base;

        // Multi-row: each thread handles RPT=8 consecutive rows. At the
        // production 8-expert × 2048-row shape that's 2048 threads total,
        // matching BMG EU count and amortising launch overhead across 8
        // rows of q4_k dequant work.
        constexpr int RPT = 8;
        int total_rows = n_batch * nrows;
        int n_threads  = (total_rows + RPT - 1) / RPT;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(n_threads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int tid = (int)idx[0];
                    int row_start = tid * RPT;

                    #pragma unroll
                    for (int r = 0; r < RPT; r++) {
                        int global_row = row_start + r;
                        if (global_row >= total_rows) break;

                        int batch     = global_row / nrows;
                        int local_row = global_row % nrows;
                        int eidx      = expert_indices[batch];

                        int row_blk_base = (eidx * nrows + local_row) * blocks_per_row;
                        const float* input = input_base + batch * ncols;

                        // Persistent simd<float, 32> accumulator across all
                        // blocks. Same pattern as the q6_k variant above
                        // (commit 89fd7cc8) and T2's shexp q4/q6_k wins.
                        // Removes 8 per-block detail::sum<32> reductions,
                        // running just one final tree-reduce per output row.
                        simd<float, 32> acc = 0.0f;

                        #pragma unroll 1
                        for (int b = 0; b < blocks_per_row; b++) {
                            int blk = row_blk_base + b;
                            int col_base = b * QK_K;

                            float d    = (float)(d_g[blk]);
                            float dmin = (float)(dmin_g[blk]);
                            float sc[8], mn[8];
                            decode_q4k_scales(scales_g + blk * 12, sc, mn);
                            const uint8_t* qs_p = qs_g + blk * 128;

                            #pragma unroll
                            for (int chunk = 0; chunk < 4; chunk++) {
                                int is_lo = 2 * chunk;
                                int is_hi = 2 * chunk + 1;
                                float d_sc_lo = d * sc[is_lo], d_mn_lo = dmin * mn[is_lo];
                                float d_sc_hi = d * sc[is_hi], d_mn_hi = dmin * mn[is_hi];

                                simd<uint8_t, 32> packed = block_load<uint8_t, 32>(
                                    qs_p + chunk * 32, properties{alignment<32>});
                                simd<float, 32> lo = convert<float>(simd<int32_t, 32>(packed & 0x0F));
                                simd<float, 32> hi = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
                                lo = lo * d_sc_lo - d_mn_lo;
                                hi = hi * d_sc_hi - d_mn_hi;

                                simd<float, 32> in_lo = block_load<float, 32>(input + col_base + is_lo * 32);
                                simd<float, 32> in_hi = block_load<float, 32>(input + col_base + is_hi * 32);

                                acc += lo * in_lo;
                                acc += hi * in_hi;
                            }
                        }

                        output_base[global_row] = detail::sum<float, float, 32>(acc);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_batched_perbatch error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_batched_perbatch error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_batched_perbatch unknown foreign exception\n");
        return -3;
    }
}

// --- Q6_K SOA batched down (per-batch f32 input) ---
//
// Q6_K SOA fields per block (from split_q6k_to_soa):
//   ql:     128 bytes (low 4 bits)
//   qh:     64 bytes  (high 2 bits)
//   scales: 16 bytes  (signed int8, 16 sub-blocks)
//   d:      2 bytes   (fp16 super-block scale)
//
// Uses the same esimd_q6k_dot pattern as the AOS version but reads from
// split SOA arrays instead of the packed 210-byte blocks.
static inline float esimd_q6k_dot_soa(
    const uint8_t* ql_ptr,      // 128 bytes for this block
    const uint8_t* qh_ptr,      // 64 bytes for this block
    const int8_t*  scales_ptr,  // 16 bytes for this block (SIGNED)
    const sycl::half* d_ptr,    // 1 fp16 for this block
    const float* input,
    int col_base)
{
    float d = (float)(*d_ptr);
    float sum = 0.0f;

    // Chunk 0: elements 0..127
    {
        simd<uint8_t, 64> ql_a = block_load<uint8_t, 64>(ql_ptr, properties{alignment<1>});
        simd<uint8_t, 32> qh_v = block_load<uint8_t, 32>(qh_ptr, properties{alignment<1>});

        simd<uint8_t, 32> qll = ql_a.select<32, 1>(0);
        simd<uint8_t, 32> qlh = ql_a.select<32, 1>(32);

        simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
        simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
        simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
        simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

        fq1.select<16,1>(0)  *= d * (float)scales_ptr[0]; fq1.select<16,1>(16) *= d * (float)scales_ptr[1];
        fq2.select<16,1>(0)  *= d * (float)scales_ptr[2]; fq2.select<16,1>(16) *= d * (float)scales_ptr[3];
        fq3.select<16,1>(0)  *= d * (float)scales_ptr[4]; fq3.select<16,1>(16) *= d * (float)scales_ptr[5];
        fq4.select<16,1>(0)  *= d * (float)scales_ptr[6]; fq4.select<16,1>(16) *= d * (float)scales_ptr[7];

        simd<float, 32> in0 = block_load<float, 32>(input + col_base + 0);
        simd<float, 32> in1 = block_load<float, 32>(input + col_base + 32);
        simd<float, 32> in2 = block_load<float, 32>(input + col_base + 64);
        simd<float, 32> in3 = block_load<float, 32>(input + col_base + 96);

        sum += detail::sum<float, float, 32>(fq1 * in0);
        sum += detail::sum<float, float, 32>(fq2 * in1);
        sum += detail::sum<float, float, 32>(fq3 * in2);
        sum += detail::sum<float, float, 32>(fq4 * in3);
    }

    // Chunk 1: elements 128..255
    {
        simd<uint8_t, 64> ql_b = block_load<uint8_t, 64>(ql_ptr + 64, properties{alignment<1>});
        simd<uint8_t, 32> qh_v = block_load<uint8_t, 32>(qh_ptr + 32, properties{alignment<1>});

        simd<uint8_t, 32> qll = ql_b.select<32, 1>(0);
        simd<uint8_t, 32> qlh = ql_b.select<32, 1>(32);

        simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
        simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
        simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
        simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

        fq1.select<16,1>(0)  *= d * (float)scales_ptr[8];  fq1.select<16,1>(16) *= d * (float)scales_ptr[9];
        fq2.select<16,1>(0)  *= d * (float)scales_ptr[10]; fq2.select<16,1>(16) *= d * (float)scales_ptr[11];
        fq3.select<16,1>(0)  *= d * (float)scales_ptr[12]; fq3.select<16,1>(16) *= d * (float)scales_ptr[13];
        fq4.select<16,1>(0)  *= d * (float)scales_ptr[14]; fq4.select<16,1>(16) *= d * (float)scales_ptr[15];

        simd<float, 32> in0 = block_load<float, 32>(input + col_base + 128);
        simd<float, 32> in1 = block_load<float, 32>(input + col_base + 160);
        simd<float, 32> in2 = block_load<float, 32>(input + col_base + 192);
        simd<float, 32> in3 = block_load<float, 32>(input + col_base + 224);

        sum += detail::sum<float, float, 32>(fq1 * in0);
        sum += detail::sum<float, float, 32>(fq2 * in1);
        sum += detail::sum<float, float, 32>(fq3 * in2);
        sum += detail::sum<float, float, 32>(fq4 * in3);
    }

    return sum;
}

// ============================================================================
// Multi-M variants of the fused shexp SOA bf16in kernels.
//
// Pattern follows Q4_0's `submit_moe_gate_up_dot_sigmoid_q4_0_soa_bf16_m`:
//   - Launch `m * (rows + 1)` threads for gate+up+SwiGLU+dot_sigmoid variants.
//   - Launch `m * nrows` threads for down+scaled_accum variants.
//   - Input is [m, ncols] bf16 contiguous; output is [m, rows] f32 contiguous.
//   - gate_inp_shexp weight is shared across all M tokens.
//   - scalar is per-token: [m] f32.
//   - Each thread computes for one (token, row) pair.
// ============================================================================

// --- Kernel 1_m: Q8_0 SOA fused gate+up+SwiGLU + dot_sigmoid, multi-M ---
extern "C" LAIATH_API
int laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in_m(
    const void* gate_scales_base, const void* gate_values_base,
    const void* up_scales_base,   const void* up_values_base,
    const uint16_t* input,       // [m, ncols] bf16 contiguous
    float* output,               // [m, rows] f32 contiguous
    const float* gate_inp_shexp, // [ncols] f32, shared across M
    float* scalar,               // [m] f32, one sigmoid scalar per token
    int rows, int ncols, int m)
{
    try {
        auto& queue = get_queue();
        const sycl::half* gate_sc = (const sycl::half*)gate_scales_base;
        const int8_t*     gate_vl = (const int8_t*)gate_values_base;
        const sycl::half* up_sc   = (const sycl::half*)up_scales_base;
        const int8_t*     up_vl   = (const int8_t*)up_values_base;

        static constexpr int QK = 32;
        static constexpr int DOT_VL = 64;
        const int bpr = ncols / QK;
        // m * rows threads for gate+up+SwiGLU, m threads for dot_sigmoid
        const int total_row_work = m * rows;
        const int total_work = total_row_work + m;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_work),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    const int gid = (int)idx[0];

                    if (gid >= total_row_work) {
                        // --- Per-token dot_sigmoid: scalar[tok] ---
                        const int tok = gid - total_row_work;
                        const bf16* in_bf = reinterpret_cast<const bf16*>(
                            input + (size_t)tok * ncols);
                        simd<float, 8> partial_sums = 0.0f;
                        int acc_idx = 0;
                        int base = 0;
                        for (; base + DOT_VL <= ncols; base += DOT_VL) {
                            simd<float, DOT_VL> w = block_load<float, DOT_VL>(
                                gate_inp_shexp + base);
                            simd<float, DOT_VL> x = block_load<bf16, DOT_VL>(
                                in_bf + base);
                            float dot = reduce<float>(w * x, std::plus<>());
                            partial_sums[acc_idx] += dot;
                            acc_idx = (acc_idx + 1) & 0x7;
                        }
                        float sum = reduce<float>(partial_sums, std::plus<>());
                        for (int i = base; i < ncols; i++) {
                            float xv = static_cast<float>(sycl::bit_cast<bf16>(input[(size_t)tok * ncols + i]));
                            sum += gate_inp_shexp[i] * xv;
                        }
                        scalar[tok] = 1.0f / (1.0f + sycl::exp(-sum));
                        return;
                    }

                    // --- Gate+up+SwiGLU row for (token, local_row) ---
                    // Mirrors seq=1 opt (commit ab1d7ca4): persistent simd<32>
                    // accumulators across blocks, tree-reduce once per row.
                    const int tok = gid / rows;
                    const int row = gid % rows;

                    simd<float, 32> gate_acc = 0.0f;
                    simd<float, 32> up_acc   = 0.0f;

                    const size_t sc_off = (size_t)row * bpr;
                    const size_t vl_off = (size_t)row * bpr * QK;

                    const bf16* in_bf = reinterpret_cast<const bf16*>(
                        input + (size_t)tok * ncols);

                    for (int b = 0; b < bpr; b++) {
                        int col = b * QK;
                        simd<float, 32> in_f = block_load<bf16, 32>(in_bf + col);

                        float gd = (float)(gate_sc[sc_off + b]);
                        simd<int8_t, 32> gq = block_load<int8_t, 32>(
                            gate_vl + vl_off + b * QK, properties{alignment<1>});
                        simd<float, 32> gw = convert<float>(gq) * gd;

                        float ud = (float)(up_sc[sc_off + b]);
                        simd<int8_t, 32> uq = block_load<int8_t, 32>(
                            up_vl + vl_off + b * QK, properties{alignment<1>});
                        simd<float, 32> uw = convert<float>(uq) * ud;

                        gate_acc += gw * in_f;
                        up_acc   += uw * in_f;
                    }

                    float gate_sum = detail::sum<float, float, 32>(gate_acc);
                    float up_sum   = detail::sum<float, float, 32>(up_acc);
                    float silu_gate = gate_sum / (1.0f + sycl::exp(-gate_sum));
                    output[(size_t)tok * rows + row] = silu_gate * up_sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in_m unknown foreign exception\n");
        return -3;
    }
}

// --- Kernel 2_m: Q6_K SOA fused gate+up+SwiGLU + dot_sigmoid, multi-M ---
extern "C" LAIATH_API
int laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in_m(
    const void* gate_ql_base, const void* gate_qh_base,
    const void* gate_scales_base, const void* gate_d_base,
    const void* up_ql_base, const void* up_qh_base,
    const void* up_scales_base, const void* up_d_base,
    const uint16_t* input,       // [m, ncols] bf16 contiguous
    float* output,               // [m, rows] f32 contiguous
    const float* gate_inp_shexp, // [ncols] f32, shared across M
    float* scalar,               // [m] f32, one sigmoid scalar per token
    int rows, int ncols, int m)
{
    try {
        auto& queue = get_queue();
        const uint8_t*    g_ql = (const uint8_t*)gate_ql_base;
        const uint8_t*    g_qh = (const uint8_t*)gate_qh_base;
        const int8_t*     g_sc = (const int8_t*)gate_scales_base;
        const sycl::half* g_d  = (const sycl::half*)gate_d_base;
        const uint8_t*    u_ql = (const uint8_t*)up_ql_base;
        const uint8_t*    u_qh = (const uint8_t*)up_qh_base;
        const int8_t*     u_sc = (const int8_t*)up_scales_base;
        const sycl::half* u_d  = (const sycl::half*)up_d_base;

        static constexpr int DOT_VL = 64;
        const int bpr = ncols / QK_K;
        const int total_row_work = m * rows;
        const int total_work = total_row_work + m;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_work),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    const int gid = (int)idx[0];

                    if (gid >= total_row_work) {
                        // --- Per-token dot_sigmoid ---
                        const int tok = gid - total_row_work;
                        const bf16* in_bf = reinterpret_cast<const bf16*>(
                            input + (size_t)tok * ncols);
                        simd<float, 8> partial_sums = 0.0f;
                        int acc_idx = 0;
                        int base = 0;
                        for (; base + DOT_VL <= ncols; base += DOT_VL) {
                            simd<float, DOT_VL> w = block_load<float, DOT_VL>(
                                gate_inp_shexp + base);
                            simd<float, DOT_VL> x = block_load<bf16, DOT_VL>(
                                in_bf + base);
                            float dot = reduce<float>(w * x, std::plus<>());
                            partial_sums[acc_idx] += dot;
                            acc_idx = (acc_idx + 1) & 0x7;
                        }
                        float sum = reduce<float>(partial_sums, std::plus<>());
                        for (int i = base; i < ncols; i++) {
                            float xv = static_cast<float>(sycl::bit_cast<bf16>(input[(size_t)tok * ncols + i]));
                            sum += gate_inp_shexp[i] * xv;
                        }
                        scalar[tok] = 1.0f / (1.0f + sycl::exp(-sum));
                        return;
                    }

                    // --- Gate+up+SwiGLU row for (token, local_row) ---
                    // Mirrors seq=1 opt (commit c089789b): persistent
                    // simd<32> accumulators across blocks, one reduce per row.
                    const int tok = gid / rows;
                    const int row = gid % rows;

                    simd<float, 32> gate_acc = 0.0f;
                    simd<float, 32> up_acc   = 0.0f;

                    const bf16* in_bf = reinterpret_cast<const bf16*>(
                        input + (size_t)tok * ncols);

                    for (int b = 0; b < bpr; b++) {
                        const size_t blk = (size_t)row * bpr + b;
                        int col = b * QK_K;

                        simd<float, 64> x0 = block_load<bf16, 64>(in_bf + col + 0 * 64);
                        simd<float, 64> x1 = block_load<bf16, 64>(in_bf + col + 1 * 64);
                        simd<float, 64> x2 = block_load<bf16, 64>(in_bf + col + 2 * 64);
                        simd<float, 64> x3 = block_load<bf16, 64>(in_bf + col + 3 * 64);

                        // --- Gate Q6_K dequant + FMA ---
                        {
                            const uint8_t* ql_p = g_ql + blk * 128;
                            const uint8_t* qh_p = g_qh + blk * 64;
                            const int8_t*  sc_p = g_sc + blk * 16;
                            float d = (float)(g_d[blk]);
                            simd<uint8_t, 64> ql_a = block_load<uint8_t, 64>(ql_p + 0);
                            simd<uint8_t, 64> ql_b = block_load<uint8_t, 64>(ql_p + 64);
                            simd<uint8_t, 64> qhv  = block_load<uint8_t, 64>(qh_p);
                            {
                                simd<uint8_t, 32> qll = ql_a.select<32, 1>(0);
                                simd<uint8_t, 32> qlh = ql_a.select<32, 1>(32);
                                simd<uint8_t, 32> qhc = qhv.select<32, 1>(0);
                                simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qhc & 0x03) << 4)) - 32);
                                simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qhc >> 2) & 0x03) << 4)) - 32);
                                simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qhc >> 4) & 0x03) << 4)) - 32);
                                simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qhc >> 6) & 0x03) << 4)) - 32);
                                fq1.select<16,1>(0) *= d*(float)sc_p[0]; fq1.select<16,1>(16) *= d*(float)sc_p[1];
                                fq2.select<16,1>(0) *= d*(float)sc_p[2]; fq2.select<16,1>(16) *= d*(float)sc_p[3];
                                fq3.select<16,1>(0) *= d*(float)sc_p[4]; fq3.select<16,1>(16) *= d*(float)sc_p[5];
                                fq4.select<16,1>(0) *= d*(float)sc_p[6]; fq4.select<16,1>(16) *= d*(float)sc_p[7];
                                gate_acc += fq1 * x0.select<32,1>(0);
                                gate_acc += fq2 * x0.select<32,1>(32);
                                gate_acc += fq3 * x1.select<32,1>(0);
                                gate_acc += fq4 * x1.select<32,1>(32);
                            }
                            {
                                simd<uint8_t, 32> qll = ql_b.select<32, 1>(0);
                                simd<uint8_t, 32> qlh = ql_b.select<32, 1>(32);
                                simd<uint8_t, 32> qhc = qhv.select<32, 1>(32);
                                simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qhc & 0x03) << 4)) - 32);
                                simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qhc >> 2) & 0x03) << 4)) - 32);
                                simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qhc >> 4) & 0x03) << 4)) - 32);
                                simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qhc >> 6) & 0x03) << 4)) - 32);
                                fq1.select<16,1>(0) *= d*(float)sc_p[8];  fq1.select<16,1>(16) *= d*(float)sc_p[9];
                                fq2.select<16,1>(0) *= d*(float)sc_p[10]; fq2.select<16,1>(16) *= d*(float)sc_p[11];
                                fq3.select<16,1>(0) *= d*(float)sc_p[12]; fq3.select<16,1>(16) *= d*(float)sc_p[13];
                                fq4.select<16,1>(0) *= d*(float)sc_p[14]; fq4.select<16,1>(16) *= d*(float)sc_p[15];
                                gate_acc += fq1 * x2.select<32,1>(0);
                                gate_acc += fq2 * x2.select<32,1>(32);
                                gate_acc += fq3 * x3.select<32,1>(0);
                                gate_acc += fq4 * x3.select<32,1>(32);
                            }
                        }
                        // --- Up Q6_K dequant + FMA ---
                        {
                            const uint8_t* ql_p = u_ql + blk * 128;
                            const uint8_t* qh_p = u_qh + blk * 64;
                            const int8_t*  sc_p = u_sc + blk * 16;
                            float d = (float)(u_d[blk]);
                            simd<uint8_t, 64> ql_a = block_load<uint8_t, 64>(ql_p + 0);
                            simd<uint8_t, 64> ql_b = block_load<uint8_t, 64>(ql_p + 64);
                            simd<uint8_t, 64> qhv  = block_load<uint8_t, 64>(qh_p);
                            {
                                simd<uint8_t, 32> qll = ql_a.select<32, 1>(0);
                                simd<uint8_t, 32> qlh = ql_a.select<32, 1>(32);
                                simd<uint8_t, 32> qhc = qhv.select<32, 1>(0);
                                simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qhc & 0x03) << 4)) - 32);
                                simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qhc >> 2) & 0x03) << 4)) - 32);
                                simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qhc >> 4) & 0x03) << 4)) - 32);
                                simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qhc >> 6) & 0x03) << 4)) - 32);
                                fq1.select<16,1>(0) *= d*(float)sc_p[0]; fq1.select<16,1>(16) *= d*(float)sc_p[1];
                                fq2.select<16,1>(0) *= d*(float)sc_p[2]; fq2.select<16,1>(16) *= d*(float)sc_p[3];
                                fq3.select<16,1>(0) *= d*(float)sc_p[4]; fq3.select<16,1>(16) *= d*(float)sc_p[5];
                                fq4.select<16,1>(0) *= d*(float)sc_p[6]; fq4.select<16,1>(16) *= d*(float)sc_p[7];
                                up_acc += fq1 * x0.select<32,1>(0);
                                up_acc += fq2 * x0.select<32,1>(32);
                                up_acc += fq3 * x1.select<32,1>(0);
                                up_acc += fq4 * x1.select<32,1>(32);
                            }
                            {
                                simd<uint8_t, 32> qll = ql_b.select<32, 1>(0);
                                simd<uint8_t, 32> qlh = ql_b.select<32, 1>(32);
                                simd<uint8_t, 32> qhc = qhv.select<32, 1>(32);
                                simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qhc & 0x03) << 4)) - 32);
                                simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qhc >> 2) & 0x03) << 4)) - 32);
                                simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qhc >> 4) & 0x03) << 4)) - 32);
                                simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qhc >> 6) & 0x03) << 4)) - 32);
                                fq1.select<16,1>(0) *= d*(float)sc_p[8];  fq1.select<16,1>(16) *= d*(float)sc_p[9];
                                fq2.select<16,1>(0) *= d*(float)sc_p[10]; fq2.select<16,1>(16) *= d*(float)sc_p[11];
                                fq3.select<16,1>(0) *= d*(float)sc_p[12]; fq3.select<16,1>(16) *= d*(float)sc_p[13];
                                fq4.select<16,1>(0) *= d*(float)sc_p[14]; fq4.select<16,1>(16) *= d*(float)sc_p[15];
                                up_acc += fq1 * x2.select<32,1>(0);
                                up_acc += fq2 * x2.select<32,1>(32);
                                up_acc += fq3 * x3.select<32,1>(0);
                                up_acc += fq4 * x3.select<32,1>(32);
                            }
                        }
                    }

                    float gate_sum = detail::sum<float, float, 32>(gate_acc);
                    float up_sum   = detail::sum<float, float, 32>(up_acc);
                    float silu_gate = gate_sum / (1.0f + sycl::exp(-gate_sum));
                    output[(size_t)tok * rows + row] = silu_gate * up_sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in_m unknown foreign exception\n");
        return -3;
    }
}

// --- Kernel 3_m: Q8_0 SOA down + scaled_accum_bf16, multi-M ---
extern "C" LAIATH_API
int laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16_m(
    const void* down_scales_base, const void* down_values_base,
    const float* input,         // [m, ncols] f32 (SwiGLU output per token)
    uint16_t* accum_bf16,       // [m, nrows] bf16 read-modify-write per token
    const float* scalar,        // [m] f32, one per token
    int nrows, int ncols, int m)
{
    try {
        auto& queue = get_queue();
        const sycl::half* dsc = (const sycl::half*)down_scales_base;
        const int8_t*     dvl = (const int8_t*)down_values_base;

        static constexpr int QK = 32;
        const int bpr = ncols / QK;
        const int total_work = m * nrows;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_work),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    const int gid = (int)idx[0];
                    const int tok = gid / nrows;
                    const int row = gid % nrows;

                    // Mirrors seq=1 opts (commits f10d82c2 + c0b1e8d1): persistent
                    // simd<32> accumulator across blocks, one reduce at end.
                    simd<float, 32> acc = 0.0f;

                    const size_t sc_off = (size_t)row * bpr;
                    const size_t vl_off = (size_t)row * bpr * QK;
                    const float* in_ptr = input + (size_t)tok * ncols;

                    for (int b = 0; b < bpr; b++) {
                        int col = b * QK;

                        simd<float, 32> in_f = block_load<float, 32>(in_ptr + col);

                        float d = (float)(dsc[sc_off + b]);
                        simd<int8_t, 32> qv = block_load<int8_t, 32>(
                            dvl + vl_off + b * QK, properties{alignment<1>});
                        simd<float, 32> w = convert<float>(qv) * d;

                        acc += w * in_f;
                    }

                    float dot_val = detail::sum<float, float, 32>(acc);

                    using sycl::ext::oneapi::bfloat16;
                    float s = scalar[tok];
                    size_t acc_off = (size_t)tok * nrows + row;
                    uint16_t prev_bits = accum_bf16[acc_off];
                    float prev = static_cast<float>(sycl::bit_cast<bfloat16>(prev_bits));
                    float result = prev + s * dot_val;
                    uint32_t rbits = sycl::bit_cast<uint32_t>(result);
                    uint32_t rounding = ((rbits >> 16) & 1u) + 0x7FFFu;
                    rbits = rbits + rounding;
                    accum_bf16[acc_off] = (uint16_t)(rbits >> 16);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_down_scaled_accum_q8_0_soa_bf16_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_down_scaled_accum_q8_0_soa_bf16_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_down_scaled_accum_q8_0_soa_bf16_m unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// WP-P6: weight-reuse multi-M shexp kernels (Q4_K gate_up; Q6_K / Q4_K down).
//
// The pre-WP-P6 `_m` kernels ran ONE thread per (token, row), so each of the M
// tokens re-reads the full weight row and every row re-reads the activations.
// Here one thread owns a TR-row x TM-token tile: each weight block is loaded +
// dequantized once and applied to all TM tokens, and each activation chunk is
// loaded once and applied to all TR rows. Grid = (rows/TR) * ceil(m/TM) (+ m
// dot_sigmoid threads for gate_up); the token tiles of one row group are
// adjacent in gid so they hit the same weight cache lines.
//
// Byte-identity with the pre-WP-P6 kernels (proven by a byte-equality test
// before they were removed): per (token, row) the arithmetic is the same
// expression sequence in the same order -- same per-chunk dequant
// expressions, same block order, one simd<float,32> accumulator per
// (row, token) fed in the same order, one detail::sum at the end, same
// SwiGLU / bf16 RNE epilogues. Only the loop nest and load shapes change
// (whole-block qs loads, scales as 3 dwords, block b+1 loaded while block b
// computes). Token tail (m % TM): idle slots re-read the last valid token
// (keeps the token loop branch-free) and are never stored, so no load or
// store touches a token >= m. TR > 1 is only launched when TR divides rows.
// ============================================================================

// Tile choice, measured with shexp_fused_harness bench_shexp_m (B390):
//   m <= 8: TM = smallest of {2,4,6,8} >= m (no idle token slots), TR = 1
//           (TR = 2 was not faster at m = 6: fewer threads).
//   m >  8: gate_up TM = 6 (more threads; 40 vs 46 us at m = 16),
//           down TM = 8, TR = 2 (29 vs 31 us at m = 16).
static inline int shexp_m_tm(int m) {
    return m <= 2 ? 2 : (m <= 4 ? 4 : (m <= 6 ? 6 : 8));
}

#define SHEXP_M_DISPATCH_TM(TM_, FN, ...)                \
    switch (TM_) {                                       \
        case 2:  FN<2, 1>(__VA_ARGS__); break;           \
        case 4:  FN<4, 1>(__VA_ARGS__); break;           \
        case 6:  FN<6, 1>(__VA_ARGS__); break;           \
        default: FN<8, 1>(__VA_ARGS__); break;           \
    }

// Q4_K 12-byte packed scales of one block, loaded as 3 dwords (blk*12 is
// dword-aligned) instead of 12 scalar byte loads, then decoded with the exact
// integer formulas of decode_q4k_scales (so the float values are identical).
static inline void decode_q4k_scales_w(uint32_t w0, uint32_t w1, uint32_t w2,
                                       float sc[8], float mn[8]) {
    uint8_t s[12];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        s[j]     = (uint8_t)(w0 >> (8 * j));
        s[j + 4] = (uint8_t)(w1 >> (8 * j));
        s[j + 8] = (uint8_t)(w2 >> (8 * j));
    }
    decode_q4k_scales(s, sc, mn);
}

// Raw (undecoded) gate+up Q4_K block data for TR rows.
template <int TR>
struct ShexpQ4kGuBlk {
    simd<uint8_t, 128 * TR> gq, uq;
    float gd[TR], gdm[TR], ud[TR], udm[TR];
    uint32_t gs[TR][3], us[TR][3];
};

template <int TR>
static inline void shexp_q4k_gu_load_blk(
    ShexpQ4kGuBlk<TR>& o,
    const sycl::half* gd, const sycl::half* gdmin, const uint8_t* gsc, const uint8_t* gqs,
    const sycl::half* ud, const sycl::half* udmin, const uint8_t* usc, const uint8_t* uqs,
    int row0, int bpr, int bb)
{
    #pragma unroll
    for (int r = 0; r < TR; r++) {
        const size_t blk = (size_t)(row0 + r) * bpr + bb;
        o.gq.template select<128, 1>(r * 128) =
            block_load<uint8_t, 128>(gqs + blk * 128, properties{alignment<32>});
        o.uq.template select<128, 1>(r * 128) =
            block_load<uint8_t, 128>(uqs + blk * 128, properties{alignment<32>});
        o.gd[r]  = (float)(gd[blk]);
        o.gdm[r] = (float)(gdmin[blk]);
        o.ud[r]  = (float)(ud[blk]);
        o.udm[r] = (float)(udmin[blk]);
        const uint32_t* gs32 = reinterpret_cast<const uint32_t*>(gsc + blk * 12);
        const uint32_t* us32 = reinterpret_cast<const uint32_t*>(usc + blk * 12);
        o.gs[r][0] = gs32[0]; o.gs[r][1] = gs32[1]; o.gs[r][2] = gs32[2];
        o.us[r][0] = us32[0]; o.us[r][1] = us32[1]; o.us[r][2] = us32[2];
    }
}

template <int TM, int TR>
static void shexp_gate_up_q4k_m_reuse(
    sycl::queue& queue,
    const sycl::half* gd, const sycl::half* gdmin, const uint8_t* gsc, const uint8_t* gqs,
    const sycl::half* ud, const sycl::half* udmin, const uint8_t* usc, const uint8_t* uqs,
    const uint16_t* input, float* output, const float* gate_inp_shexp, float* scalar,
    int rows, int ncols, int m)
{
    static constexpr int DOT_VL = 64;
    const int bpr = ncols / QK_K;
    const int ngroups = (m + TM - 1) / TM;
    const int total_row_work = (rows / TR) * ngroups;
    const int total_work = total_row_work + m;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::range<1>(total_work),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int gid = (int)idx[0];

                if (gid >= total_row_work) {
                    // --- Per-token dot_sigmoid (verbatim from the pre-WP-P6 kernel) ---
                    const int tok = gid - total_row_work;
                    const bf16* in_bf = reinterpret_cast<const bf16*>(
                        input + (size_t)tok * ncols);
                    simd<float, 8> partial_sums = 0.0f;
                    int acc_idx = 0;
                    int base = 0;
                    for (; base + DOT_VL <= ncols; base += DOT_VL) {
                        simd<float, DOT_VL> w = block_load<float, DOT_VL>(
                            gate_inp_shexp + base);
                        simd<float, DOT_VL> x = block_load<bf16, DOT_VL>(
                            in_bf + base);
                        float dot = reduce<float>(w * x, std::plus<>());
                        partial_sums[acc_idx] += dot;
                        acc_idx = (acc_idx + 1) & 0x7;
                    }
                    float sum = reduce<float>(partial_sums, std::plus<>());
                    for (int i = base; i < ncols; i++) {
                        float xv = static_cast<float>(sycl::bit_cast<bf16>(input[(size_t)tok * ncols + i]));
                        sum += gate_inp_shexp[i] * xv;
                    }
                    scalar[tok] = 1.0f / (1.0f + sycl::exp(-sum));
                    return;
                }

                const int rg   = gid / ngroups;
                const int row0 = rg * TR;
                const int tok0 = (gid - rg * ngroups) * TM;
                const int nt   = (m - tok0) < TM ? (m - tok0) : TM;

                const bf16* in_bf = reinterpret_cast<const bf16*>(
                    input + (size_t)tok0 * ncols);

                // acc index (r * TM + t) * 32
                simd<float, 32 * TM * TR> gate_acc = 0.0f;
                simd<float, 32 * TM * TR> up_acc   = 0.0f;

                // Raw per-block weight data, software-pipelined one block
                // ahead: block b+1 is loaded before block b is computed.
                ShexpQ4kGuBlk<TR> nx;
                shexp_q4k_gu_load_blk<TR>(nx, gd, gdmin, gsc, gqs, ud, udmin, usc, uqs, row0, bpr, 0);

                for (int b = 0; b < bpr; b++) {
                    const int col = b * QK_K;

                    // Take block b, then issue block b+1's loads (the last
                    // iteration re-loads block b: cached, in bounds).
                    ShexpQ4kGuBlk<TR> cu = nx;
                    shexp_q4k_gu_load_blk<TR>(nx, gd, gdmin, gsc, gqs, ud, udmin, usc, uqs,
                                              row0, bpr, b + 1 < bpr ? b + 1 : b);
                    simd<uint8_t, 128 * TR> gq_all = cu.gq, uq_all = cu.uq;
                    float gdv[TR], gdminv[TR], udv[TR], udminv[TR];
                    #pragma unroll
                    for (int r = 0; r < TR; r++) {
                        gdv[r] = cu.gd[r]; gdminv[r] = cu.gdm[r];
                        udv[r] = cu.ud[r]; udminv[r] = cu.udm[r];
                    }

                    // Per-row block dequant params (same expressions as
                    // esimd_q4k_dot_soa_fused).
                    float gscv[TR][8], gmnv[TR][8], uscv[TR][8], umnv[TR][8];
                    #pragma unroll
                    for (int r = 0; r < TR; r++) {
                        decode_q4k_scales_w(cu.gs[r][0], cu.gs[r][1], cu.gs[r][2], gscv[r], gmnv[r]);
                        decode_q4k_scales_w(cu.us[r][0], cu.us[r][1], cu.us[r][2], uscv[r], umnv[r]);
                    }

                    #pragma unroll
                    for (int chunk = 0; chunk < 4; chunk++) {
                        int is_lo = 2 * chunk;
                        int is_hi = 2 * chunk + 1;

                        simd<float, 32 * TR> g_lo_all, g_hi_all, u_lo_all, u_hi_all;
                        #pragma unroll
                        for (int r = 0; r < TR; r++) {
                            float g_d_sc_lo = gdv[r] * gscv[r][is_lo], g_d_mn_lo = gdminv[r] * gmnv[r][is_lo];
                            float g_d_sc_hi = gdv[r] * gscv[r][is_hi], g_d_mn_hi = gdminv[r] * gmnv[r][is_hi];
                            float u_d_sc_lo = udv[r] * uscv[r][is_lo], u_d_mn_lo = udminv[r] * umnv[r][is_lo];
                            float u_d_sc_hi = udv[r] * uscv[r][is_hi], u_d_mn_hi = udminv[r] * umnv[r][is_hi];

                            simd<uint8_t, 32> gpacked = gq_all.template select<32, 1>(r * 128 + chunk * 32);
                            simd<uint8_t, 32> upacked = uq_all.template select<32, 1>(r * 128 + chunk * 32);

                            simd<float, 32> g_lo = convert<float>(simd<int32_t, 32>(gpacked & 0x0F));
                            simd<float, 32> g_hi = convert<float>(simd<int32_t, 32>((gpacked >> 4) & 0x0F));
                            g_lo = g_lo * g_d_sc_lo - g_d_mn_lo;
                            g_hi = g_hi * g_d_sc_hi - g_d_mn_hi;

                            simd<float, 32> u_lo = convert<float>(simd<int32_t, 32>(upacked & 0x0F));
                            simd<float, 32> u_hi = convert<float>(simd<int32_t, 32>((upacked >> 4) & 0x0F));
                            u_lo = u_lo * u_d_sc_lo - u_d_mn_lo;
                            u_hi = u_hi * u_d_sc_hi - u_d_mn_hi;

                            g_lo_all.template select<32, 1>(r * 32) = g_lo;
                            g_hi_all.template select<32, 1>(r * 32) = g_hi;
                            u_lo_all.template select<32, 1>(r * 32) = u_lo;
                            u_hi_all.template select<32, 1>(r * 32) = u_hi;
                        }

                        #pragma unroll
                        for (int t = 0; t < TM; t++) {
                            {
                                const int tt = t < nt ? t : nt - 1;  // tail: re-read, never stored
                                const bf16* xin = in_bf + (size_t)tt * ncols + col;
                                simd<float, 32> in_lo = block_load<bf16, 32>(xin + is_lo * 32);
                                simd<float, 32> in_hi = block_load<bf16, 32>(xin + is_hi * 32);
                                #pragma unroll
                                for (int r = 0; r < TR; r++) {
                                    const int ai = (r * TM + t) * 32;
                                    simd<float, 32> g_lo = g_lo_all.template select<32, 1>(r * 32);
                                    simd<float, 32> g_hi = g_hi_all.template select<32, 1>(r * 32);
                                    simd<float, 32> u_lo = u_lo_all.template select<32, 1>(r * 32);
                                    simd<float, 32> u_hi = u_hi_all.template select<32, 1>(r * 32);
                                    simd<float, 32> g = gate_acc.template select<32, 1>(ai);
                                    simd<float, 32> u = up_acc.template select<32, 1>(ai);
                                    g += g_lo * in_lo;
                                    g += g_hi * in_hi;
                                    u += u_lo * in_lo;
                                    u += u_hi * in_hi;
                                    gate_acc.template select<32, 1>(ai) = g;
                                    up_acc.template select<32, 1>(ai)   = u;
                                }
                            }
                        }
                    }
                }

                #pragma unroll
                for (int t = 0; t < TM; t++) {
                    if (t < nt) {
                        #pragma unroll
                        for (int r = 0; r < TR; r++) {
                            const int ai = (r * TM + t) * 32;
                            simd<float, 32> g = gate_acc.template select<32, 1>(ai);
                            simd<float, 32> u = up_acc.template select<32, 1>(ai);
                            float gate_sum = detail::sum<float, float, 32>(g);
                            float up_sum   = detail::sum<float, float, 32>(u);
                            float silu_gate = gate_sum / (1.0f + sycl::exp(-gate_sum));
                            output[(size_t)(tok0 + t) * rows + row0 + r] = silu_gate * up_sum;
                        }
                    }
                }
            });
    });
}

extern "C" LAIATH_API
int laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in_m(
    const void* gate_d_base,      const void* gate_dmin_base,
    const void* gate_scales_base, const void* gate_qs_base,
    const void* up_d_base,        const void* up_dmin_base,
    const void* up_scales_base,   const void* up_qs_base,
    const uint16_t* input,       // [m, ncols] bf16 contiguous
    float* output,               // [m, rows] f32 contiguous
    const float* gate_inp_shexp, // [ncols] f32, shared across M
    float* scalar,               // [m] f32, one sigmoid scalar per token
    int rows, int ncols, int m)
{
    try {
        auto& queue = get_queue();
        const sycl::half* gd    = (const sycl::half*)gate_d_base;
        const sycl::half* gdmin = (const sycl::half*)gate_dmin_base;
        const uint8_t*    gsc   = (const uint8_t*)gate_scales_base;
        const uint8_t*    gqs   = (const uint8_t*)gate_qs_base;
        const sycl::half* ud    = (const sycl::half*)up_d_base;
        const sycl::half* udmin = (const sycl::half*)up_dmin_base;
        const uint8_t*    usc   = (const uint8_t*)up_scales_base;
        const uint8_t*    uqs   = (const uint8_t*)up_qs_base;
        if (m <= 0) return 0;
        SHEXP_M_DISPATCH_TM(m <= 8 ? shexp_m_tm(m) : 6, shexp_gate_up_q4k_m_reuse,
                         queue, gd, gdmin, gsc, gqs, ud, udmin, usc, uqs,
                         input, output, gate_inp_shexp, scalar, rows, ncols, m);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in_m (reuse) error: %s\n", e.what());
        return -1;
    }
}

// bf16 RNE scaled-accumulate epilogue, verbatim from the pre-WP-P6 down kernels.
static inline void shexp_down_accum_bf16(
    uint16_t* accum_bf16, size_t acc_off, float s, float dot_sum)
{
    using sycl::ext::oneapi::bfloat16;
    uint16_t prev_bits = accum_bf16[acc_off];
    float prev = static_cast<float>(sycl::bit_cast<bfloat16>(prev_bits));
    float result = prev + s * dot_sum;
    uint32_t rbits = sycl::bit_cast<uint32_t>(result);
    uint32_t rounding = ((rbits >> 16) & 1u) + 0x7FFFu;
    rbits = rbits + rounding;
    accum_bf16[acc_off] = (uint16_t)(rbits >> 16);
}

template <int TM, int TR>
static void shexp_down_q6k_m_reuse(
    sycl::queue& queue,
    const uint8_t* dql, const uint8_t* dqh, const int8_t* dsc, const sycl::half* dd,
    const float* input, uint16_t* accum_bf16, const float* scalar,
    int nrows, int ncols, int m)
{
    const int bpr = ncols / QK_K;
    const int ngroups = (m + TM - 1) / TM;
    const int total_work = (nrows / TR) * ngroups;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::range<1>(total_work),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int gid  = (int)idx[0];
                const int rg   = gid / ngroups;
                const int row0 = rg * TR;
                const int tok0 = (gid - rg * ngroups) * TM;
                const int nt   = (m - tok0) < TM ? (m - tok0) : TM;

                simd<float, 32 * TM * TR> acc = 0.0f;
                const float* in_base = input + (size_t)tok0 * ncols;

                for (int b = 0; b < bpr; b++) {
                    const int col = b * QK_K;

                    simd<uint8_t, 128 * TR> ql_all;
                    simd<uint8_t, 64 * TR>  qh_all;
                    float dv[TR];
                    #pragma unroll
                    for (int r = 0; r < TR; r++) {
                        const size_t blk = (size_t)(row0 + r) * bpr + b;
                        ql_all.template select<64, 1>(r * 128) = block_load<uint8_t, 64>(dql + blk * 128 + 0);
                        ql_all.template select<64, 1>(r * 128 + 64) = block_load<uint8_t, 64>(dql + blk * 128 + 64);
                        qh_all.template select<64, 1>(r * 64) = block_load<uint8_t, 64>(dqh + blk * 64);
                        dv[r] = (float)(dd[blk]);
                    }

                    #pragma unroll
                    for (int hc = 0; hc < 2; hc++) {
                        simd<float, 32 * TR> f1, f2, f3, f4;
                        #pragma unroll
                        for (int r = 0; r < TR; r++) {
                            const size_t blk = (size_t)(row0 + r) * bpr + b;
                            const int8_t* sc_p = dsc + blk * 16;
                            const float d = dv[r];
                            simd<uint8_t, 32> qll = ql_all.template select<32,1>(r * 128 + hc * 64);
                            simd<uint8_t, 32> qlh = ql_all.template select<32,1>(r * 128 + hc * 64 + 32);
                            simd<uint8_t, 32> qhc = qh_all.template select<32,1>(r * 64 + hc * 32);
                            const int s0 = hc * 8;
                            simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qhc & 0x03) << 4)) - 32);
                            simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qhc >> 2) & 0x03) << 4)) - 32);
                            simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qhc >> 4) & 0x03) << 4)) - 32);
                            simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qhc >> 6) & 0x03) << 4)) - 32);
                            fq1.select<16,1>(0) *= d*(float)sc_p[s0+0]; fq1.select<16,1>(16) *= d*(float)sc_p[s0+1];
                            fq2.select<16,1>(0) *= d*(float)sc_p[s0+2]; fq2.select<16,1>(16) *= d*(float)sc_p[s0+3];
                            fq3.select<16,1>(0) *= d*(float)sc_p[s0+4]; fq3.select<16,1>(16) *= d*(float)sc_p[s0+5];
                            fq4.select<16,1>(0) *= d*(float)sc_p[s0+6]; fq4.select<16,1>(16) *= d*(float)sc_p[s0+7];
                            f1.template select<32, 1>(r * 32) = fq1;
                            f2.template select<32, 1>(r * 32) = fq2;
                            f3.template select<32, 1>(r * 32) = fq3;
                            f4.template select<32, 1>(r * 32) = fq4;
                        }

                        #pragma unroll
                        for (int t = 0; t < TM; t++) {
                            {
                                const int tt = t < nt ? t : nt - 1;  // tail: re-read, never stored
                                const float* xp = in_base + (size_t)tt * ncols + col + hc * 128;
                                simd<float, 32> x0 = block_load<float, 32>(xp + 0);
                                simd<float, 32> x1 = block_load<float, 32>(xp + 32);
                                simd<float, 32> x2 = block_load<float, 32>(xp + 64);
                                simd<float, 32> x3 = block_load<float, 32>(xp + 96);
                                #pragma unroll
                                for (int r = 0; r < TR; r++) {
                                    const int ai = (r * TM + t) * 32;
                                    simd<float, 32> fq1 = f1.template select<32, 1>(r * 32);
                                    simd<float, 32> fq2 = f2.template select<32, 1>(r * 32);
                                    simd<float, 32> fq3 = f3.template select<32, 1>(r * 32);
                                    simd<float, 32> fq4 = f4.template select<32, 1>(r * 32);
                                    simd<float, 32> a = acc.template select<32, 1>(ai);
                                    a += fq1 * x0;
                                    a += fq2 * x1;
                                    a += fq3 * x2;
                                    a += fq4 * x3;
                                    acc.template select<32, 1>(ai) = a;
                                }
                            }
                        }
                    }
                }

                #pragma unroll
                for (int t = 0; t < TM; t++) {
                    if (t < nt) {
                        const int tok = tok0 + t;
                        const float s = scalar[tok];
                        #pragma unroll
                        for (int r = 0; r < TR; r++) {
                            simd<float, 32> a = acc.template select<32, 1>((r * TM + t) * 32);
                            float dot_sum = detail::sum<float, float, 32>(a);
                            shexp_down_accum_bf16(accum_bf16, (size_t)tok * nrows + row0 + r,
                                                  s, dot_sum);
                        }
                    }
                }
            });
    });
}

extern "C" LAIATH_API
int laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16_m(
    const void* down_ql_base, const void* down_qh_base,
    const void* down_scales_base, const void* down_d_base,
    const float* input,         // [m, ncols] f32 (SwiGLU output per token)
    uint16_t* accum_bf16,       // [m, nrows] bf16 read-modify-write per token
    const float* scalar,        // [m] f32, one per token
    int nrows, int ncols, int m)
{
    try {
        auto& queue = get_queue();
        const uint8_t*    dql = (const uint8_t*)down_ql_base;
        const uint8_t*    dqh = (const uint8_t*)down_qh_base;
        const int8_t*     dsc = (const int8_t*)down_scales_base;
        const sycl::half* dd  = (const sycl::half*)down_d_base;
        if (m <= 0) return 0;
        if (m > 8 && nrows % 2 == 0) {
            shexp_down_q6k_m_reuse<8, 2>(queue, dql, dqh, dsc, dd, input, accum_bf16, scalar, nrows, ncols, m);
        } else {
            SHEXP_M_DISPATCH_TM(shexp_m_tm(m), shexp_down_q6k_m_reuse,
                                queue, dql, dqh, dsc, dd, input, accum_bf16, scalar, nrows, ncols, m);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_down_scaled_accum_q6_k_soa_bf16_m (reuse) error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_down_scaled_accum_q6_k_soa_bf16_m (reuse) error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_down_scaled_accum_q6_k_soa_bf16_m (reuse) unknown foreign exception\n");
        return -3;
    }
}

template <int TM, int TR>
static void shexp_down_q4k_m_reuse(
    sycl::queue& queue,
    const sycl::half* d_g, const sycl::half* dmin_g, const uint8_t* scales_g, const uint8_t* qs_g,
    const float* input, uint16_t* accum_bf16, const float* scalar,
    int nrows, int ncols, int m)
{
    const int bpr = ncols / QK_K;
    const int ngroups = (m + TM - 1) / TM;
    const int total_work = (nrows / TR) * ngroups;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::range<1>(total_work),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int gid  = (int)idx[0];
                const int rg   = gid / ngroups;
                const int row0 = rg * TR;
                const int tok0 = (gid - rg * ngroups) * TM;
                const int nt   = (m - tok0) < TM ? (m - tok0) : TM;

                simd<float, 32 * TM * TR> acc = 0.0f;
                const float* in_base = input + (size_t)tok0 * ncols;

                for (int b = 0; b < bpr; b++) {
                    const int col_base = b * QK_K;

                    float dv[TR], dminv[TR], sc[TR][8], mn[TR][8];
                    simd<uint8_t, 128 * TR> qs_all;
                    #pragma unroll
                    for (int r = 0; r < TR; r++) {
                        const size_t blk = (size_t)(row0 + r) * bpr + b;
                        dv[r]    = (float)(d_g[blk]);
                        dminv[r] = (float)(dmin_g[blk]);
                        decode_q4k_scales(scales_g + blk * 12, sc[r], mn[r]);
                        qs_all.template select<128, 1>(r * 128) =
                            block_load<uint8_t, 128>(qs_g + blk * 128, properties{alignment<32>});
                    }

                    #pragma unroll
                    for (int chunk = 0; chunk < 4; chunk++) {
                        int is_lo = 2 * chunk, is_hi = 2 * chunk + 1;
                        simd<float, 32 * TR> lo_all, hi_all;
                        #pragma unroll
                        for (int r = 0; r < TR; r++) {
                            const float d = dv[r], dmin = dminv[r];
                            float d_sc_lo = d*sc[r][is_lo], d_mn_lo = dmin*mn[r][is_lo];
                            float d_sc_hi = d*sc[r][is_hi], d_mn_hi = dmin*mn[r][is_hi];
                            simd<uint8_t,32> packed = qs_all.template select<32, 1>(r * 128 + chunk * 32);
                            simd<float,32> lo = convert<float>(simd<int32_t,32>(packed & 0x0F));
                            simd<float,32> hi = convert<float>(simd<int32_t,32>((packed >> 4) & 0x0F));
                            lo = lo * d_sc_lo - d_mn_lo;   // affine -- the dmin term MUST be here
                            hi = hi * d_sc_hi - d_mn_hi;
                            lo_all.template select<32, 1>(r * 32) = lo;
                            hi_all.template select<32, 1>(r * 32) = hi;
                        }

                        #pragma unroll
                        for (int t = 0; t < TM; t++) {
                            {
                                const int tt = t < nt ? t : nt - 1;  // tail: re-read, never stored
                                const float* xp = in_base + (size_t)tt * ncols + col_base;
                                simd<float,32> in_lo = block_load<float,32>(xp + is_lo*32);
                                simd<float,32> in_hi = block_load<float,32>(xp + is_hi*32);
                                #pragma unroll
                                for (int r = 0; r < TR; r++) {
                                    const int ai = (r * TM + t) * 32;
                                    simd<float, 32> lo = lo_all.template select<32, 1>(r * 32);
                                    simd<float, 32> hi = hi_all.template select<32, 1>(r * 32);
                                    simd<float, 32> a = acc.template select<32, 1>(ai);
                                    a += lo * in_lo;
                                    a += hi * in_hi;
                                    acc.template select<32, 1>(ai) = a;
                                }
                            }
                        }
                    }
                }

                #pragma unroll
                for (int t = 0; t < TM; t++) {
                    if (t < nt) {
                        const int tok = tok0 + t;
                        const float s = scalar[tok];
                        #pragma unroll
                        for (int r = 0; r < TR; r++) {
                            simd<float, 32> a = acc.template select<32, 1>((r * TM + t) * 32);
                            float dot_sum = detail::sum<float, float, 32>(a);
                            shexp_down_accum_bf16(accum_bf16, (size_t)tok * nrows + row0 + r,
                                                  s, dot_sum);
                        }
                    }
                }
            });
    });
}

extern "C" LAIATH_API
int laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16_m(
    const void* down_d_base,      const void* down_dmin_base,
    const void* down_scales_base, const void* down_qs_base,
    const float* input,         // [m, ncols] f32 (SwiGLU output per token)
    uint16_t* accum_bf16,       // [m, nrows] bf16 read-modify-write per token
    const float* scalar,        // [m] f32, one per token
    int nrows, int ncols, int m)
{
    try {
        auto& queue = get_queue();
        const sycl::half* d_g      = (const sycl::half*)down_d_base;
        const sycl::half* dmin_g   = (const sycl::half*)down_dmin_base;
        const uint8_t*     scales_g = (const uint8_t*)down_scales_base;
        const uint8_t*     qs_g     = (const uint8_t*)down_qs_base;
        if (m <= 0) return 0;
        if (m > 8 && nrows % 2 == 0) {
            shexp_down_q4k_m_reuse<8, 2>(queue, d_g, dmin_g, scales_g, qs_g, input, accum_bf16, scalar, nrows, ncols, m);
        } else {
            SHEXP_M_DISPATCH_TM(shexp_m_tm(m), shexp_down_q4k_m_reuse,
                                queue, d_g, dmin_g, scales_g, qs_g, input, accum_bf16, scalar, nrows, ncols, m);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_shexp_down_scaled_accum_q4_k_soa_bf16_m (reuse) error: %s\n", e.what());
        return -1;
    }
}

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch(
    const void* ql_base,     const void* qh_base,
    const void* scales_base, const void* d_base,
    const int*  expert_indices,
    const float* input_base,    // [n_batch, ncols] per-batch input
    float* output_base,         // [n_batch * nrows] output
    int nrows, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        int total_rows     = n_batch * nrows;
        int blocks_per_row = ncols / QK_K;

        const uint8_t*    ql_g = (const uint8_t*)ql_base;
        const uint8_t*    qh_g = (const uint8_t*)qh_base;
        const int8_t*     sc_g = (const int8_t*)scales_base;
        const sycl::half* d_g  = (const sycl::half*)d_base;

        // Multi-row: RPT=4 rows per thread to amortize launch overhead
        // for small blocks_per_row (e.g. 2 for ncols=512). For q6_k RPT=8
        // regresses due to the heavier dequant register pressure per row.
        constexpr int RPT = 4;
        int n_threads = (total_rows + RPT - 1) / RPT;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(n_threads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int tid = (int)idx[0];
                    int row_start = tid * RPT;

                    #pragma unroll
                    for (int r = 0; r < RPT; r++) {
                        int global_row = row_start + r;
                        if (global_row >= total_rows) break;

                        int batch      = global_row / nrows;
                        int local_row  = global_row % nrows;
                        int eidx       = expert_indices[batch];

                        int row_blk_base = (eidx * nrows + local_row) * blocks_per_row;
                        const float* input = input_base + batch * ncols;

                        // Persistent simd<float, 32> accumulator across all
                        // blocks of this row. Pattern mirrors T2's
                        // shexp-q6k vector-acc optimization (commit
                        // 76205582 and siblings). Removes per-block
                        // detail::sum<float,32> reductions — 8 reductions
                        // per block × bpr blocks replaced by 1 final
                        // reduce per row.
                        simd<float, 32> acc = 0.0f;

                        #pragma unroll 1
                        for (int b = 0; b < blocks_per_row; b++) {
                            int blk = row_blk_base + b;
                            int col_base = b * QK_K;
                            float d = (float)(d_g[blk]);
                            const uint8_t* ql_ptr = ql_g + blk * 128;
                            const uint8_t* qh_ptr = qh_g + blk * 64;
                            const int8_t*  sc_p   = sc_g + blk * 16;

                            // Chunk 0: elements 0..127
                            {
                                simd<uint8_t, 64> ql_a =
                                    block_load<uint8_t, 64>(ql_ptr, properties{alignment<1>});
                                simd<uint8_t, 32> qh_v =
                                    block_load<uint8_t, 32>(qh_ptr, properties{alignment<1>});

                                simd<uint8_t, 32> qll = ql_a.select<32, 1>(0);
                                simd<uint8_t, 32> qlh = ql_a.select<32, 1>(32);

                                simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
                                simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
                                simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
                                simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

                                fq1.select<16,1>(0)  *= d * (float)sc_p[0]; fq1.select<16,1>(16) *= d * (float)sc_p[1];
                                fq2.select<16,1>(0)  *= d * (float)sc_p[2]; fq2.select<16,1>(16) *= d * (float)sc_p[3];
                                fq3.select<16,1>(0)  *= d * (float)sc_p[4]; fq3.select<16,1>(16) *= d * (float)sc_p[5];
                                fq4.select<16,1>(0)  *= d * (float)sc_p[6]; fq4.select<16,1>(16) *= d * (float)sc_p[7];

                                simd<float, 32> in0 = block_load<float, 32>(input + col_base + 0);
                                simd<float, 32> in1 = block_load<float, 32>(input + col_base + 32);
                                simd<float, 32> in2 = block_load<float, 32>(input + col_base + 64);
                                simd<float, 32> in3 = block_load<float, 32>(input + col_base + 96);

                                acc += fq1 * in0;
                                acc += fq2 * in1;
                                acc += fq3 * in2;
                                acc += fq4 * in3;
                            }

                            // Chunk 1: elements 128..255
                            {
                                simd<uint8_t, 64> ql_b =
                                    block_load<uint8_t, 64>(ql_ptr + 64, properties{alignment<1>});
                                simd<uint8_t, 32> qh_v =
                                    block_load<uint8_t, 32>(qh_ptr + 32, properties{alignment<1>});

                                simd<uint8_t, 32> qll = ql_b.select<32, 1>(0);
                                simd<uint8_t, 32> qlh = ql_b.select<32, 1>(32);

                                simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
                                simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
                                simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
                                simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

                                fq1.select<16,1>(0)  *= d * (float)sc_p[8];  fq1.select<16,1>(16) *= d * (float)sc_p[9];
                                fq2.select<16,1>(0)  *= d * (float)sc_p[10]; fq2.select<16,1>(16) *= d * (float)sc_p[11];
                                fq3.select<16,1>(0)  *= d * (float)sc_p[12]; fq3.select<16,1>(16) *= d * (float)sc_p[13];
                                fq4.select<16,1>(0)  *= d * (float)sc_p[14]; fq4.select<16,1>(16) *= d * (float)sc_p[15];

                                simd<float, 32> in0 = block_load<float, 32>(input + col_base + 128);
                                simd<float, 32> in1 = block_load<float, 32>(input + col_base + 160);
                                simd<float, 32> in2 = block_load<float, 32>(input + col_base + 192);
                                simd<float, 32> in3 = block_load<float, 32>(input + col_base + 224);

                                acc += fq1 * in0;
                                acc += fq2 * in1;
                                acc += fq3 * in2;
                                acc += fq4 * in3;
                            }
                        }

                        // One final tree reduce per row (was 8 × bpr = 16 for bpr=2).
                        float sum = detail::sum<float, float, 32>(acc);
                        output_base[global_row] = sum;
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q6k_soa_batched_perbatch error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q6k_soa_batched_perbatch error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q6k_soa_batched_perbatch unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Q5_K SOA batched-per-expert MoE down (f32 input, seq=1).
//
// Mirrors `laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch` exactly
// but uses the 5-view Q5_K SOA layout (d, dmin, scales, qh, qs).
// Required for UD-Q4_K_M where ffn_down_exps shipped as Q5_K instead of
// the Q6_K used by the original unsloth-free Q4_K_M. Without this kernel,
// the fused MoE dispatch cannot route Q5_K routed-down through a SOA
// path — it would have to fall through to an AOS loop against data
// freed at weight-dedup time, yielding UR_RESULT_ERROR_DEVICE_LOST.
//
// Dequant math: same as `esimd_q5k_dot_soa` (line ~3148). 5-bit value =
// low-nibble (qs) + 16 × high-bit (qh). Scales and mins share the Q4_K
// 6-bit packed format (decode_q4k_scales).
// ============================================================================
// Template body for Q5_K SOA batched MoE down.
// PRESHUFFLED=false: legacy path — reads 32 qh bytes verbatim and extracts
//                    bit planes at stride 2 across the byte.
// PRESHUFFLED=true:  post-shuffle path (gemv-gguf-quant Stage 2) — reads two
//                    contiguous 32-bit qh values per chunk and spreads them
//                    to simd<int32,32> via SIMD block_load.
// RPT: rows-per-thread (1, 2, 4, 8). RPT=4 was the previous default.
// Production toggles via `LAIATH_Q5K_SHUFFLE` env var; Q5kSoaExperts converter
// also reads the env var and emits the matching qh layout on the device.
template<bool PRESHUFFLED, int RPT = 4>
static inline void submit_q5k_soa_batched_perbatch_body(
    sycl::queue& queue,
    const sycl::half* d_g, const sycl::half* dmin_g,
    const uint8_t* scales_g, const uint8_t* qh_g, const uint8_t* qs_g,
    const int* expert_indices,
    const float* input_base, float* output_base,
    int nrows, int ncols, int n_batch)
{
    int blocks_per_row = ncols / QK_K;
    int total_rows = n_batch * nrows;
    int n_threads  = (total_rows + RPT - 1) / RPT;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::range<1>(n_threads),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                int tid = (int)idx[0];
                int row_start = tid * RPT;

                #pragma unroll
                for (int r = 0; r < RPT; r++) {
                    int global_row = row_start + r;
                    if (global_row >= total_rows) break;

                    int batch     = global_row / nrows;
                    int local_row = global_row % nrows;
                    int eidx      = expert_indices[batch];

                    int row_blk_base = (eidx * nrows + local_row) * blocks_per_row;
                    const float* input = input_base + batch * ncols;

                    simd<float, 32> acc = 0.0f;

                    #pragma unroll 1
                    for (int b = 0; b < blocks_per_row; b++) {
                        int blk = row_blk_base + b;
                        int col_base = b * QK_K;

                        float d    = (float)(d_g[blk]);
                        float dmin = (float)(dmin_g[blk]);
                        float sc[8], mn[8];
                        decode_q4k_scales(scales_g + blk * 12, sc, mn);

                        const uint8_t* qh_p = qh_g + blk * 32;
                        const uint8_t* qs_p = qs_g + blk * 128;

                        // Legacy path: load the whole 32-byte qh region once.
                        simd<uint8_t, 32> qh_bytes;
                        if constexpr (!PRESHUFFLED) {
                            qh_bytes = block_load<uint8_t, 32>(qh_p, properties{alignment<1>});
                        }
                        // Shuffled path: per-lane spread index.
                        const simd<int32_t, 32> bit_idx(0, 1);

                        #pragma unroll
                        for (int chunk = 0; chunk < 4; chunk++) {
                            int is_lo = 2 * chunk;
                            int is_hi = 2 * chunk + 1;
                            float d_sc_lo = d * sc[is_lo], d_mn_lo = dmin * mn[is_lo];
                            float d_sc_hi = d * sc[is_hi], d_mn_hi = dmin * mn[is_hi];

                            simd<uint8_t, 32> packed = block_load<uint8_t, 32>(
                                qs_p + chunk * 32, properties{alignment<1>});

                            simd<int32_t, 32> qh_lo_bit, qh_hi_bit;
                            if constexpr (PRESHUFFLED) {
                                // Load 8 contiguous bytes as 2 u32 via single
                                // block_load (no scalar shift+OR packing). Each
                                // u32 holds 32 packed bits (4 bytes × 8 bits).
                                simd<uint32_t, 2> qh_u32 = block_load<uint32_t, 2>(
                                    (const uint32_t*)(qh_p + chunk * 8),
                                    properties{alignment<1>});
                                // Broadcast each u32 to simd<int32,32> and spread to per-lane bits.
                                qh_lo_bit = (simd<int32_t, 32>((int32_t)qh_u32[0]) >> bit_idx) & 0x01;
                                qh_hi_bit = (simd<int32_t, 32>((int32_t)qh_u32[1]) >> bit_idx) & 0x01;
                            } else {
                                qh_lo_bit = (qh_bytes >> (chunk * 2))     & 0x01;
                                qh_hi_bit = (qh_bytes >> (chunk * 2 + 1)) & 0x01;
                            }

                            simd<float, 32> lo_f = convert<float>(simd<int32_t, 32>(packed & 0x0F));
                            simd<float, 32> hi_f = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
                            simd<float, 32> qh_lo_f = convert<float>(qh_lo_bit) * 16.0f;
                            simd<float, 32> qh_hi_f = convert<float>(qh_hi_bit) * 16.0f;

                            simd<float, 32> lo = (lo_f + qh_lo_f) * d_sc_lo - d_mn_lo;
                            simd<float, 32> hi = (hi_f + qh_hi_f) * d_sc_hi - d_mn_hi;

                            simd<float, 32> in_lo = block_load<float, 32>(input + col_base + is_lo * 32);
                            simd<float, 32> in_hi = block_load<float, 32>(input + col_base + is_hi * 32);

                            acc += lo * in_lo;
                            acc += hi * in_hi;
                        }
                    }

                    output_base[global_row] = detail::sum<float, float, 32>(acc);
                }
            });
    });
}

// Runtime toggle (default OFF on B390/Xe3 — measured slower than legacy in
// production AR by 0.2-1.0 tps at n_batch=8 decode shapes; set to 1 to enable
// the gemv-gguf-quant Stage 2 pre-shuffle path for A/B testing or other GPUs).
static inline bool laiath_q5k_shuffle_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* s = std::getenv("LAIATH_Q5K_SHUFFLE");
        cached = (s && (*s == '1' || *s == 'y' || *s == 'Y' || *s == 't' || *s == 'T')) ? 1 : 0;
    }
    return cached != 0;
}

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch(
    const void* d_base,      const void* dmin_base,
    const void* scales_base, const void* qh_base,
    const void* qs_base,
    const int*  expert_indices,
    const float* input_base,    // [n_batch, ncols] per-batch input
    float* output_base,         // [n_batch * nrows] output
    int nrows, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        const sycl::half* d_g      = (const sycl::half*)d_base;
        const sycl::half* dmin_g   = (const sycl::half*)dmin_base;
        const uint8_t*    scales_g = (const uint8_t*)scales_base;
        const uint8_t*    qh_g     = (const uint8_t*)qh_base;
        const uint8_t*    qs_g     = (const uint8_t*)qs_base;
        // RPT=2 won the ULT sweep on B390 (ncols=512 Q5_K down, n_batch=8):
        //   RPT=1 legacy  75.6 us, 77.4 GB/s (70% roof)
        //   RPT=2 legacy  73.4 us, 79.7 GB/s (72% roof)  ← BEST
        //   RPT=4 legacy  82.8 us, 70.6 GB/s (64% roof)  ← previous default
        //   RPT=8 legacy  80.3 us, 72.8 GB/s (66% roof)
        // Shuffle path loses at every RPT — default OFF kept.
        if (laiath_q5k_shuffle_enabled()) {
            submit_q5k_soa_batched_perbatch_body<true, 2>(
                queue, d_g, dmin_g, scales_g, qh_g, qs_g,
                expert_indices, input_base, output_base, nrows, ncols, n_batch);
        } else {
            submit_q5k_soa_batched_perbatch_body<false, 2>(
                queue, d_g, dmin_g, scales_g, qh_g, qs_g,
                expert_indices, input_base, output_base, nrows, ncols, n_batch);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k_soa_batched_perbatch error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k_soa_batched_perbatch error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k_soa_batched_perbatch unknown foreign exception\n");
        return -3;
    }
}

// Sweep FFI for the ULT: allows callers to pick shuffled vs legacy
// explicitly regardless of env var, for A/B correctness + perf verification.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_ab(
    int preshuffled,
    const void* d_base,      const void* dmin_base,
    const void* scales_base, const void* qh_base,
    const void* qs_base,
    const int*  expert_indices,
    const float* input_base, float* output_base,
    int nrows, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        const sycl::half* d_g      = (const sycl::half*)d_base;
        const sycl::half* dmin_g   = (const sycl::half*)dmin_base;
        const uint8_t*    scales_g = (const uint8_t*)scales_base;
        const uint8_t*    qh_g     = (const uint8_t*)qh_base;
        const uint8_t*    qs_g     = (const uint8_t*)qs_base;
        if (preshuffled) {
            submit_q5k_soa_batched_perbatch_body<true>(
                queue, d_g, dmin_g, scales_g, qh_g, qs_g,
                expert_indices, input_base, output_base, nrows, ncols, n_batch);
        } else {
            submit_q5k_soa_batched_perbatch_body<false>(
                queue, d_g, dmin_g, scales_g, qh_g, qs_g,
                expert_indices, input_base, output_base, nrows, ncols, n_batch);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_k_soa_batched_perbatch_ab error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_k_soa_batched_perbatch_ab error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q5_k_soa_batched_perbatch_ab unknown foreign exception\n");
        return -3;
    }
}

// Q5_K SOA batched-per-expert MoE down — multi-M variant.
// Mirrors `laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_m`.
// Used by `laiath_moe_fused_q4km_m` prefill multi-M dispatch.
//
// RPT — adaptive on M:
//   M ≤ 8 (MTP verify M=2..4):   RPT=16 (ULT 73.5% BW% vs RPT=4 65%)
//   M ≥ 9 (AR prefill chunks M up to 2048): RPT=4 (matches pre-opt)
// Body factored into `submit_q5k_soa_perbatch_m_rpt<RPT>` so RPT stays
// compile-time (#pragma unroll over RPT requires constexpr).
template<int RPT>
static inline void submit_q5k_soa_perbatch_m_rpt(
    sycl::queue& queue,
    const sycl::half* d_g, const sycl::half* dmin_g,
    const uint8_t* scales_g, const uint8_t* qh_g, const uint8_t* qs_g,
    const int* expert_indices, const float* input_base, float* output_base,
    int nrows, int ncols, int n_batch, int m, bool preshuffled_flag)
{
    int blocks_per_row = ncols / QK_K;
    int rows_per_tok = n_batch * nrows;
    int total_rows   = m * rows_per_tok;
    int n_threads    = (total_rows + RPT - 1) / RPT;

    queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(n_threads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int tid = (int)idx[0];
                    int row_start = tid * RPT;

                    #pragma unroll
                    for (int r = 0; r < RPT; r++) {
                        int global_row = row_start + r;
                        if (global_row >= total_rows) break;

                        int tok       = global_row / rows_per_tok;
                        int within    = global_row % rows_per_tok;
                        int batch     = within / nrows;
                        int local_row = within % nrows;
                        int eidx      = expert_indices[tok * n_batch + batch];

                        int row_blk_base = (eidx * nrows + local_row) * blocks_per_row;
                        const float* input = input_base + (size_t)(tok * n_batch + batch) * ncols;

                        simd<float, 32> acc = 0.0f;

                        #pragma unroll 1
                        for (int b = 0; b < blocks_per_row; b++) {
                            int blk = row_blk_base + b;
                            int col_base = b * QK_K;

                            float d    = (float)(d_g[blk]);
                            float dmin = (float)(dmin_g[blk]);
                            float sc[8], mn[8];
                            decode_q4k_scales(scales_g + blk * 12, sc, mn);

                            const uint8_t* qh_p = qh_g + blk * 32;
                            const uint8_t* qs_p = qs_g + blk * 128;

                            // Runtime dispatch based on env var. Since the full
                            // function body is complex, we templatize into an
                            // inner lambda above; here we use a local constexpr
                            // captured via helper. For simplicity, just read the
                            // cached flag and branch (this is a prefill multi-M
                            // path, called far less often than the decode path).
                            simd<uint8_t, 32> qh_bytes;
                            bool shuf = preshuffled_flag;
                            if (!shuf) {
                                qh_bytes = block_load<uint8_t, 32>(qh_p, properties{alignment<1>});
                            }
                            const simd<int32_t, 32> bit_idx(0, 1);

                            #pragma unroll
                            for (int chunk = 0; chunk < 4; chunk++) {
                                int is_lo = 2 * chunk;
                                int is_hi = 2 * chunk + 1;
                                float d_sc_lo = d * sc[is_lo], d_mn_lo = dmin * mn[is_lo];
                                float d_sc_hi = d * sc[is_hi], d_mn_hi = dmin * mn[is_hi];

                                simd<uint8_t, 32> packed = block_load<uint8_t, 32>(
                                    qs_p + chunk * 32, properties{alignment<1>});

                                simd<int32_t, 32> qh_lo_bit, qh_hi_bit;
                                if (shuf) {
                                    simd<uint32_t, 2> qh_u32 = block_load<uint32_t, 2>(
                                        (const uint32_t*)(qh_p + chunk * 8),
                                        properties{alignment<1>});
                                    qh_lo_bit = (simd<int32_t, 32>((int32_t)qh_u32[0]) >> bit_idx) & 0x01;
                                    qh_hi_bit = (simd<int32_t, 32>((int32_t)qh_u32[1]) >> bit_idx) & 0x01;
                                } else {
                                    qh_lo_bit = (qh_bytes >> (chunk * 2))     & 0x01;
                                    qh_hi_bit = (qh_bytes >> (chunk * 2 + 1)) & 0x01;
                                }

                                simd<float, 32> lo_f = convert<float>(simd<int32_t, 32>(packed & 0x0F));
                                simd<float, 32> hi_f = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
                                simd<float, 32> qh_lo_f = convert<float>(qh_lo_bit) * 16.0f;
                                simd<float, 32> qh_hi_f = convert<float>(qh_hi_bit) * 16.0f;

                                simd<float, 32> lo = (lo_f + qh_lo_f) * d_sc_lo - d_mn_lo;
                                simd<float, 32> hi = (hi_f + qh_hi_f) * d_sc_hi - d_mn_hi;

                                simd<float, 32> in_lo = block_load<float, 32>(input + col_base + is_lo * 32);
                                simd<float, 32> in_hi = block_load<float, 32>(input + col_base + is_hi * 32);

                                acc += lo * in_lo;
                                acc += hi * in_hi;
                            }
                        }

                        output_base[global_row] = detail::sum<float, float, 32>(acc);
                    }
                });
    });
}

// Forward decl — definition below (after the production _m FFI). The m>8
// production path dispatches the v2-wide variant; see the definition for the
// microbench rationale.
template<int RPT, bool WIDE>
static inline void submit_q5k_soa_perbatch_m_rpt_v2(
    sycl::queue& queue,
    const sycl::half* d_g, const sycl::half* dmin_g,
    const uint8_t* scales_g, const uint8_t* qh_g, const uint8_t* qs_g,
    const int* expert_indices, const float* input_base, float* output_base,
    int nrows, int ncols, int n_batch, int m);

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_m(
    const void* d_base,      const void* dmin_base,
    const void* scales_base, const void* qh_base,
    const void* qs_base,
    const int*  expert_indices,    // [m * n_batch] flat
    const float* input_base,       // [m * n_batch, ncols] f32
    float* output_base,            // [m * n_batch * nrows] f32
    int nrows, int ncols, int n_batch, int m)
{
    try {
        auto& queue = get_queue();
        const sycl::half* d_g      = (const sycl::half*)d_base;
        const sycl::half* dmin_g   = (const sycl::half*)dmin_base;
        const uint8_t*    scales_g = (const uint8_t*)scales_base;
        const uint8_t*    qh_g     = (const uint8_t*)qh_base;
        const uint8_t*    qs_g     = (const uint8_t*)qs_base;
        const bool preshuffled_flag = laiath_q5k_shuffle_enabled();

        // Adaptive RPT: small-M (MTP verify) wants RPT=16, large-M (AR
        // prefill chunks up to M=2048) wants RPT=4 to keep enough threads.
        // EXPERIMENT 2026-05-20: try RPT=32 for CB decode to amortize the
        // per-row Q5_K scale-decode overhead (Q5_K has only 2 blocks/row,
        // smaller granularity than Q4_K's 8 blocks/row → per-row launch
        // cost is more visible). Total threads at RPT=32 in CB decode is
        // 65536/32 = 2048, still well above LNL's ~448 hardware-thread
        // budget so occupancy is unaffected.
        if (m <= 8) {
            submit_q5k_soa_perbatch_m_rpt<32>(queue, d_g, dmin_g, scales_g,
                qh_g, qs_g, expert_indices, input_base, output_base,
                nrows, ncols, n_batch, m, preshuffled_flag);
        } else {
            // m > 8 (MTP verify, m=9): RPT=16, NARROW (WIDE=false).
            // The earlier v2-wide pick (commit b68c6943) was chosen on a
            // SMALL-POOL microbench (N_EXP=16) where the 8 selected experts
            // were L2-resident, so the wide 64-byte loads looked best. On the
            // REALISTIC distinct-expert verify workload (m=9 tokens × 8 experts
            // out of 256 → 72 distinct cold expert-rows, ~52MB DRAM/launch),
            // the kernel is genuinely BW-bound and the NARROW 32-byte-load
            // layout wins: the wide path's select<32,1> register splits add
            // ALU that isn't hidden on the short 2-block/row threads, and the
            // narrow cold-DRAM access granularity is better. Measured at the
            // distinct-expert m=9 shape (moe_routed_down_harness.rs::
            // diag_moe_down_q5k_distinct_expert_mscale):
            //   v2-wide  RPT16: 579us (81.1% of 112 GB/s roofline)
            //   v2-narrow RPT16: 552us (85.2% roofline)  → ~4.7% faster.
            // Bit-identical (same dot product; correctness check confirms
            // all variants share max_rel/rel_rms). The kernel is at ~85% of
            // the BW ceiling — the distinct-expert traffic is irreducible.
            submit_q5k_soa_perbatch_m_rpt_v2<16, false>(queue, d_g, dmin_g,
                scales_g, qh_g, qs_g, expert_indices, input_base, output_base,
                nrows, ncols, n_batch, m);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k_soa_batched_perbatch_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k_soa_batched_perbatch_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k_soa_batched_perbatch_m unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Q5_K SOA perbatch-M variant. The m>8 (MTP verify) production path uses
// <RPT=16, WIDE=true>. Two structural levers vs the baseline _rpt kernel:
//   (1) compile-time shuffle flag (no runtime `if(shuf)` in the inner loop —
//       the baseline _rpt carries a runtime bool branch per chunk),
//   (2) WIDE chunking — load 64 qs bytes at once and dequant 128 weights per
//       chunk (2 chunks/block, mirrors the faster Q6_K perbatch_m loop) instead
//       of the narrow 32-byte / 64-weight / 4-chunk layout.
// PRESHUFFLED is dropped: production always runs legacy (shuffle OFF), so the
// candidate only implements the legacy bit-plane extraction, cleanly.
// ============================================================================
template<int RPT, bool WIDE>
static inline void submit_q5k_soa_perbatch_m_rpt_v2(
    sycl::queue& queue,
    const sycl::half* d_g, const sycl::half* dmin_g,
    const uint8_t* scales_g, const uint8_t* qh_g, const uint8_t* qs_g,
    const int* expert_indices, const float* input_base, float* output_base,
    int nrows, int ncols, int n_batch, int m)
{
    int blocks_per_row = ncols / QK_K;
    int rows_per_tok = n_batch * nrows;
    int total_rows   = m * rows_per_tok;
    int n_threads    = (total_rows + RPT - 1) / RPT;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::range<1>(n_threads),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                int tid = (int)idx[0];
                int row_start = tid * RPT;

                #pragma unroll
                for (int r = 0; r < RPT; r++) {
                    int global_row = row_start + r;
                    if (global_row >= total_rows) break;

                    int tok       = global_row / rows_per_tok;
                    int within    = global_row % rows_per_tok;
                    int batch     = within / nrows;
                    int local_row = within % nrows;
                    int eidx      = expert_indices[tok * n_batch + batch];

                    int row_blk_base = (eidx * nrows + local_row) * blocks_per_row;
                    const float* input = input_base + (size_t)(tok * n_batch + batch) * ncols;

                    simd<float, 32> acc = 0.0f;

                    #pragma unroll 1
                    for (int b = 0; b < blocks_per_row; b++) {
                        int blk = row_blk_base + b;
                        int col_base = b * QK_K;

                        float d    = (float)(d_g[blk]);
                        float dmin = (float)(dmin_g[blk]);
                        float sc[8], mn[8];
                        decode_q4k_scales(scales_g + blk * 12, sc, mn);

                        const uint8_t* qh_p = qh_g + blk * 32;
                        const uint8_t* qs_p = qs_g + blk * 128;

                        simd<uint8_t, 32> qh_bytes =
                            block_load<uint8_t, 32>(qh_p, properties{alignment<1>});

                        if constexpr (WIDE) {
                            // Q6_K-style: 2 chunks/block, each handles 128
                            // weights (64 qs bytes -> 4 sub-lanes of 32).
                            #pragma unroll
                            for (int chunk = 0; chunk < 2; chunk++) {
                                simd<uint8_t, 64> packed = block_load<uint8_t, 64>(
                                    qs_p + chunk * 64, properties{alignment<1>});
                                simd<uint8_t, 32> p0 = packed.select<32, 1>(0);
                                simd<uint8_t, 32> p1 = packed.select<32, 1>(32);

                                // Sub-block scale indices: chunk c covers scale
                                // pairs (4c .. 4c+3). p0 -> lo/hi of sub 4c,4c+1;
                                // p1 -> lo/hi of sub 4c+2,4c+3.
                                int s0 = 4 * chunk, s1 = s0 + 1, s2 = s0 + 2, s3 = s0 + 3;
                                float dsc0 = d * sc[s0], dmn0 = dmin * mn[s0];
                                float dsc1 = d * sc[s1], dmn1 = dmin * mn[s1];
                                float dsc2 = d * sc[s2], dmn2 = dmin * mn[s2];
                                float dsc3 = d * sc[s3], dmn3 = dmin * mn[s3];

                                simd<int32_t, 32> qh0_lo = (qh_bytes >> (s0))     & 0x01;
                                simd<int32_t, 32> qh0_hi = (qh_bytes >> (s0 + 1)) & 0x01;
                                simd<int32_t, 32> qh1_lo = (qh_bytes >> (s2))     & 0x01;
                                simd<int32_t, 32> qh1_hi = (qh_bytes >> (s2 + 1)) & 0x01;

                                simd<float, 32> w0 = (convert<float>(simd<int32_t, 32>(p0 & 0x0F)) + convert<float>(qh0_lo) * 16.0f) * dsc0 - dmn0;
                                simd<float, 32> w1 = (convert<float>(simd<int32_t, 32>((p0 >> 4) & 0x0F)) + convert<float>(qh0_hi) * 16.0f) * dsc1 - dmn1;
                                simd<float, 32> w2 = (convert<float>(simd<int32_t, 32>(p1 & 0x0F)) + convert<float>(qh1_lo) * 16.0f) * dsc2 - dmn2;
                                simd<float, 32> w3 = (convert<float>(simd<int32_t, 32>((p1 >> 4) & 0x0F)) + convert<float>(qh1_hi) * 16.0f) * dsc3 - dmn3;

                                simd<float, 32> in0 = block_load<float, 32>(input + col_base + s0 * 32);
                                simd<float, 32> in1 = block_load<float, 32>(input + col_base + s1 * 32);
                                simd<float, 32> in2 = block_load<float, 32>(input + col_base + s2 * 32);
                                simd<float, 32> in3 = block_load<float, 32>(input + col_base + s3 * 32);

                                acc += w0 * in0;
                                acc += w1 * in1;
                                acc += w2 * in2;
                                acc += w3 * in3;
                            }
                        } else {
                            // Narrow (baseline-equivalent) layout but with the
                            // shuffle branch removed (compile-time legacy).
                            #pragma unroll
                            for (int chunk = 0; chunk < 4; chunk++) {
                                int is_lo = 2 * chunk;
                                int is_hi = 2 * chunk + 1;
                                float d_sc_lo = d * sc[is_lo], d_mn_lo = dmin * mn[is_lo];
                                float d_sc_hi = d * sc[is_hi], d_mn_hi = dmin * mn[is_hi];

                                simd<uint8_t, 32> packed = block_load<uint8_t, 32>(
                                    qs_p + chunk * 32, properties{alignment<1>});

                                simd<int32_t, 32> qh_lo_bit = (qh_bytes >> (chunk * 2))     & 0x01;
                                simd<int32_t, 32> qh_hi_bit = (qh_bytes >> (chunk * 2 + 1)) & 0x01;

                                simd<float, 32> lo_f = convert<float>(simd<int32_t, 32>(packed & 0x0F));
                                simd<float, 32> hi_f = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
                                simd<float, 32> qh_lo_f = convert<float>(qh_lo_bit) * 16.0f;
                                simd<float, 32> qh_hi_f = convert<float>(qh_hi_bit) * 16.0f;

                                simd<float, 32> lo = (lo_f + qh_lo_f) * d_sc_lo - d_mn_lo;
                                simd<float, 32> hi = (hi_f + qh_hi_f) * d_sc_hi - d_mn_hi;

                                simd<float, 32> in_lo = block_load<float, 32>(input + col_base + is_lo * 32);
                                simd<float, 32> in_hi = block_load<float, 32>(input + col_base + is_hi * 32);

                                acc += lo * in_lo;
                                acc += hi * in_hi;
                            }
                        }
                    }

                    output_base[global_row] = detail::sum<float, float, 32>(acc);
                }
            });
    });
}

// m-aware sweep FFI: config_id encodes (variant, rpt).
//   variant 0 = baseline _rpt (runtime-shuffle-off);
//   variant 1 = v2 narrow (constexpr legacy, no branch);
//   variant 2 = v2 wide (Q6_K-style 128-wide chunk).
//   rpt index 0..3 -> RPT {4,8,16,32}.
// config_id = variant * 4 + rpt_idx  (0..11). Returns -1 on bad id / -2 launch.
extern "C" LAIATH_API
int laiath_q5k_down_m_sweep_query(int config_id, int* variant_out, int* rpt_out) {
    static const int rpts[4] = {4, 8, 16, 32};
    if (config_id < 0 || config_id >= 12) return -1;
    *variant_out = config_id / 4;
    *rpt_out     = rpts[config_id % 4];
    return 0;
}

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_m_sweep(
    int config_id,
    const void* d_base,      const void* dmin_base,
    const void* scales_base, const void* qh_base,
    const void* qs_base,
    const int*  expert_indices,
    const float* input_base, float* output_base,
    int nrows, int ncols, int n_batch, int m)
{
    try {
        auto& queue = get_queue();
        const sycl::half* d_g      = (const sycl::half*)d_base;
        const sycl::half* dmin_g   = (const sycl::half*)dmin_base;
        const uint8_t*    scales_g = (const uint8_t*)scales_base;
        const uint8_t*    qh_g     = (const uint8_t*)qh_base;
        const uint8_t*    qs_g     = (const uint8_t*)qs_base;
        if (config_id < 0 || config_id >= 12) return -1;
        int variant = config_id / 4;
        static const int rpts[4] = {4, 8, 16, 32};
        int rpt = rpts[config_id % 4];

        #define BASE(RPT) submit_q5k_soa_perbatch_m_rpt<RPT>( \
            queue, d_g, dmin_g, scales_g, qh_g, qs_g, expert_indices, \
            input_base, output_base, nrows, ncols, n_batch, m, false)
        #define V2(RPT, WIDE) submit_q5k_soa_perbatch_m_rpt_v2<RPT, WIDE>( \
            queue, d_g, dmin_g, scales_g, qh_g, qs_g, expert_indices, \
            input_base, output_base, nrows, ncols, n_batch, m)

        if (variant == 0) {
            if      (rpt == 4)  { BASE(4); }
            else if (rpt == 8)  { BASE(8); }
            else if (rpt == 16) { BASE(16); }
            else                { BASE(32); }
        } else if (variant == 1) {
            if      (rpt == 4)  { V2(4, false); }
            else if (rpt == 8)  { V2(8, false); }
            else if (rpt == 16) { V2(16, false); }
            else                { V2(32, false); }
        } else {
            if      (rpt == 4)  { V2(4, true); }
            else if (rpt == 8)  { V2(8, true); }
            else if (rpt == 16) { V2(16, true); }
            else                { V2(32, true); }
        }
        #undef BASE
        #undef V2
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_k_soa_batched_perbatch_m_sweep error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_k_soa_batched_perbatch_m_sweep error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q5_k_soa_batched_perbatch_m_sweep unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Multi-M variants for Q4_K_M MoE routed experts.
//
// These eliminate the per-token M-loop in `laiath_moe_fused_q4km_m`
// (element_wise_int4.cpp) by dispatching m * n_batch * rows work items in a
// single kernel launch. Pattern matches Q4_0's multi-M batched MoE kernels
// in esimd_moe_batched_q4_0.cpp.
//
// Layout conventions (matching the per-token variants):
//   expert_indices: [m * n_batch] flat — token t's experts at [t * n_batch + batch]
//   input:          [m, ncols] bf16 contiguous (gate+up) or [m * n_batch, ncols] f32 (down)
//   output:         [m * n_batch * rows_per_batch] f32 flat
// ============================================================================

// --- Q4_K SOA fused gate+up+SwiGLU multi-M (bf16 input, K_SPLIT=2) ---
//
// Based on laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit.
// The only changes for multi-M:
//   1. total_rows = m * n_batch * rows_per_batch
//   2. Compute tok from group_id to index per-token input and expert_indices
//   3. Input reads from in_bf + tok * ncols
extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit_m(
    // gate SOA
    const void* gate_d,      const void* gate_dmin,
    const void* gate_scales, const void* gate_qs,
    // up SOA
    const void* up_d,        const void* up_dmin,
    const void* up_scales,   const void* up_qs,
    const int*  expert_indices,    // [m * n_batch] flat
    const uint16_t* input,         // [m, ncols] bf16 contiguous
    float* output,                 // [m * n_batch * rows_per_batch] f32
    int rows_per_batch, int ncols, int n_batch, int m)
{
    try {
        auto& queue = get_queue();
        // EXPERIMENT 2026-05-20: K_SPLIT=1 (1 thread/output row, no
        // barrier, no SLM reduction). At ncols=2048 / blocks_per_row=8,
        // each thread processes the full 8-block row in a single sweep.
        // Tests whether the K_SPLIT=2 barrier overhead was the main
        // ceiling of the 88%-peak BW post-#29.
        constexpr int K_SPLIT = 1;
        int rows_per_tok   = n_batch * rows_per_batch;
        int total_rows     = m * rows_per_tok;
        int blocks_per_row = ncols / QK_K;

        const sycl::half* gd     = (const sycl::half*)gate_d;
        const sycl::half* gdmin  = (const sycl::half*)gate_dmin;
        const uint8_t*    gsc    = (const uint8_t*)gate_scales;
        const uint8_t*    gqs    = (const uint8_t*)gate_qs;

        const sycl::half* ud     = (const sycl::half*)up_d;
        const sycl::half* udmin  = (const sycl::half*)up_dmin;
        const uint8_t*    usc    = (const uint8_t*)up_scales;
        const uint8_t*    uqs    = (const uint8_t*)up_qs;

        const bf16* in_bf = reinterpret_cast<const bf16*>(input);

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(total_rows * K_SPLIT, K_SPLIT),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    constexpr int SLM_SIZE = K_SPLIT * 2 * (int)sizeof(float);
                    slm_init(SLM_SIZE);

                    int group_id = (int)it.get_group(0);
                    int k_tid    = (int)it.get_local_id(0);

                    // Decompose group_id into (tok, batch, local_row).
                    int tok       = group_id / rows_per_tok;
                    int within    = group_id % rows_per_tok;
                    int batch     = within / rows_per_batch;
                    int local_row = within % rows_per_batch;
                    int eidx      = expert_indices[tok * n_batch + batch];

                    int row_blk_base = (eidx * rows_per_batch + local_row) * blocks_per_row;

                    // Each k-thread processes half the blocks.
                    int blocks_per_k = blocks_per_row / K_SPLIT;
                    int blk_start = k_tid * blocks_per_k;
                    int blk_end   = blk_start + blocks_per_k;

                    // Per-token input offset.
                    const bf16* tok_in = in_bf + (size_t)tok * ncols;

                    // Vector accumulators shared across the block loop.
                    // Fused helper reads input once and FMAs into gate_acc
                    // and up_acc, avoiding per-block detail::sum reductions.
                    // Same pattern as seq=1 kernel (commits 3d088518 / 8f97dd34).
                    simd<float, 32> gate_acc = 0.0f;
                    simd<float, 32> up_acc   = 0.0f;

                    #pragma unroll 1
                    for (int b = blk_start; b < blk_end; b++) {
                        int blk = row_blk_base + b;
                        int col = b * QK_K;

                        esimd_q4k_dot_soa_fused<bf16>(
                            gd + blk, gdmin + blk, gsc + blk * 12, gqs + blk * 128,
                            ud + blk, udmin + blk, usc + blk * 12, uqs + blk * 128,
                            tok_in, col, gate_acc, up_acc);
                    }

                    float gate_sum = detail::sum<float, float, 32>(gate_acc);
                    float up_sum   = detail::sum<float, float, 32>(up_acc);

                    // Store partials to SLM.
                    uint32_t slm_off_gate = (k_tid * 2)     * (uint32_t)sizeof(float);
                    uint32_t slm_off_up   = (k_tid * 2 + 1) * (uint32_t)sizeof(float);
                    simd<float, 1> sg = gate_sum;
                    slm_block_store<float, 1>(slm_off_gate, sg);
                    simd<float, 1> su = up_sum;
                    slm_block_store<float, 1>(slm_off_up, su);
                    barrier();

                    // Thread 0 reduces over K_SPLIT partials and computes SwiGLU.
                    // SLM layout: [g0, u0, g1, u1, ..., g_{K_SPLIT-1}, u_{K_SPLIT-1}].
                    if (k_tid == 0) {
                        simd<float, K_SPLIT * 2> all = slm_block_load<float, K_SPLIT * 2>(0);
                        float g = 0.0f;
                        float u = 0.0f;
                        #pragma unroll
                        for (int t = 0; t < K_SPLIT; t++) {
                            g += all[2 * t];
                            u += all[2 * t + 1];
                        }
                        float silu_gate = g / (1.0f + sycl::exp(-g));
                        output[group_id] = silu_gate * u;
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_fused_bf16in_ksplit_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_fused_bf16in_ksplit_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_fused_bf16in_ksplit_m unknown foreign exception\n");
        return -3;
    }
}

// --- Q4_K SOA batched down multi-M (per-batch f32 input) ---
//
// Based on laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch.
// Multi-M: total_rows = m * n_batch * nrows. Each thread decomposes its
// global_row into (tok, batch, local_row) to index per-token input and
// per-token expert_indices.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch_m(
    const void* d_base,      const void* dmin_base,
    const void* scales_base, const void* qs_base,
    const int*  expert_indices,    // [m * n_batch] flat
    const float* input_base,       // [m * n_batch, ncols] f32
    float* output_base,            // [m * n_batch * nrows] f32
    int nrows, int ncols, int n_batch, int m)
{
    try {
        auto& queue = get_queue();
        int blocks_per_row = ncols / QK_K;

        const sycl::half* d_g      = (const sycl::half*)d_base;
        const sycl::half* dmin_g   = (const sycl::half*)dmin_base;
        const uint8_t*    scales_g = (const uint8_t*)scales_base;
        const uint8_t*    qs_g     = (const uint8_t*)qs_base;

        // Mirror seq=1 opt (commits 320d9607 + 9a4a1e10): RPT=8 + persistent
        // simd<float, 32> accumulator + one tree-reduce per output row.
        constexpr int RPT = 8;
        int rows_per_tok = n_batch * nrows;
        int total_rows   = m * rows_per_tok;
        int n_threads    = (total_rows + RPT - 1) / RPT;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(n_threads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int tid = (int)idx[0];
                    int row_start = tid * RPT;

                    #pragma unroll
                    for (int r = 0; r < RPT; r++) {
                        int global_row = row_start + r;
                        if (global_row >= total_rows) break;

                        int tok       = global_row / rows_per_tok;
                        int within    = global_row % rows_per_tok;
                        int batch     = within / nrows;
                        int local_row = within % nrows;
                        int eidx      = expert_indices[tok * n_batch + batch];

                        int row_blk_base = (eidx * nrows + local_row) * blocks_per_row;
                        const float* input = input_base + (size_t)(tok * n_batch + batch) * ncols;

                        simd<float, 32> acc = 0.0f;

                        #pragma unroll 1
                        for (int b = 0; b < blocks_per_row; b++) {
                            int blk = row_blk_base + b;
                            int col_base = b * QK_K;

                            float d    = (float)(d_g[blk]);
                            float dmin = (float)(dmin_g[blk]);
                            float sc[8], mn[8];
                            decode_q4k_scales(scales_g + blk * 12, sc, mn);
                            const uint8_t* qs_p = qs_g + blk * 128;

                            #pragma unroll
                            for (int chunk = 0; chunk < 4; chunk++) {
                                int is_lo = 2 * chunk;
                                int is_hi = 2 * chunk + 1;
                                float d_sc_lo = d * sc[is_lo], d_mn_lo = dmin * mn[is_lo];
                                float d_sc_hi = d * sc[is_hi], d_mn_hi = dmin * mn[is_hi];

                                simd<uint8_t, 32> packed = block_load<uint8_t, 32>(
                                    qs_p + chunk * 32, properties{alignment<32>});
                                simd<float, 32> lo = convert<float>(simd<int32_t, 32>(packed & 0x0F));
                                simd<float, 32> hi = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
                                lo = lo * d_sc_lo - d_mn_lo;
                                hi = hi * d_sc_hi - d_mn_hi;

                                simd<float, 32> in_lo = block_load<float, 32>(input + col_base + is_lo * 32);
                                simd<float, 32> in_hi = block_load<float, 32>(input + col_base + is_hi * 32);

                                acc += lo * in_lo;
                                acc += hi * in_hi;
                            }
                        }

                        output_base[global_row] = detail::sum<float, float, 32>(acc);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_batched_perbatch_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_batched_perbatch_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_batched_perbatch_m unknown foreign exception\n");
        return -3;
    }
}

// --- Q6_K SOA batched down multi-M (per-batch f32 input) ---
//
// Based on laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch.
// Same multi-M decomposition as the Q4_K variant above.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_m(
    const void* ql_base,     const void* qh_base,
    const void* scales_base, const void* d_base,
    const int*  expert_indices,    // [m * n_batch] flat
    const float* input_base,       // [m * n_batch, ncols] f32
    float* output_base,            // [m * n_batch * nrows] f32
    int nrows, int ncols, int n_batch, int m)
{
    try {
        auto& queue = get_queue();
        int blocks_per_row = ncols / QK_K;

        const uint8_t*    ql_g = (const uint8_t*)ql_base;
        const uint8_t*    qh_g = (const uint8_t*)qh_base;
        const int8_t*     sc_g = (const int8_t*)scales_base;
        const sycl::half* d_g  = (const sycl::half*)d_base;

        // Mirror seq=1 opt (commit 89fd7cc8): persistent simd<float, 32> acc,
        // one tree-reduce per row. RPT=4 kept (q6_k RPT=8 regresses per
        // seq=1 testing — heavier dequant causes register spill).
        constexpr int RPT = 4;
        int rows_per_tok = n_batch * nrows;
        int total_rows   = m * rows_per_tok;
        int n_threads    = (total_rows + RPT - 1) / RPT;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(n_threads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int tid = (int)idx[0];
                    int row_start = tid * RPT;

                    #pragma unroll
                    for (int r = 0; r < RPT; r++) {
                        int global_row = row_start + r;
                        if (global_row >= total_rows) break;

                        int tok       = global_row / rows_per_tok;
                        int within    = global_row % rows_per_tok;
                        int batch     = within / nrows;
                        int local_row = within % nrows;
                        int eidx      = expert_indices[tok * n_batch + batch];

                        int row_blk_base = (eidx * nrows + local_row) * blocks_per_row;
                        const float* input = input_base + (size_t)(tok * n_batch + batch) * ncols;

                        simd<float, 32> acc = 0.0f;

                        #pragma unroll 1
                        for (int b = 0; b < blocks_per_row; b++) {
                            int blk = row_blk_base + b;
                            int col_base = b * QK_K;
                            float d = (float)(d_g[blk]);
                            const uint8_t* ql_ptr = ql_g + blk * 128;
                            const uint8_t* qh_ptr = qh_g + blk * 64;
                            const int8_t*  sc_p   = sc_g + blk * 16;

                            // Chunk 0
                            {
                                simd<uint8_t, 64> ql_a = block_load<uint8_t, 64>(ql_ptr, properties{alignment<1>});
                                simd<uint8_t, 32> qh_v = block_load<uint8_t, 32>(qh_ptr, properties{alignment<1>});
                                simd<uint8_t, 32> qll = ql_a.select<32, 1>(0);
                                simd<uint8_t, 32> qlh = ql_a.select<32, 1>(32);
                                simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
                                simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
                                simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
                                simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);
                                fq1.select<16,1>(0) *= d * (float)sc_p[0]; fq1.select<16,1>(16) *= d * (float)sc_p[1];
                                fq2.select<16,1>(0) *= d * (float)sc_p[2]; fq2.select<16,1>(16) *= d * (float)sc_p[3];
                                fq3.select<16,1>(0) *= d * (float)sc_p[4]; fq3.select<16,1>(16) *= d * (float)sc_p[5];
                                fq4.select<16,1>(0) *= d * (float)sc_p[6]; fq4.select<16,1>(16) *= d * (float)sc_p[7];
                                simd<float, 32> in0 = block_load<float, 32>(input + col_base + 0);
                                simd<float, 32> in1 = block_load<float, 32>(input + col_base + 32);
                                simd<float, 32> in2 = block_load<float, 32>(input + col_base + 64);
                                simd<float, 32> in3 = block_load<float, 32>(input + col_base + 96);
                                acc += fq1 * in0;
                                acc += fq2 * in1;
                                acc += fq3 * in2;
                                acc += fq4 * in3;
                            }
                            // Chunk 1
                            {
                                simd<uint8_t, 64> ql_b = block_load<uint8_t, 64>(ql_ptr + 64, properties{alignment<1>});
                                simd<uint8_t, 32> qh_v = block_load<uint8_t, 32>(qh_ptr + 32, properties{alignment<1>});
                                simd<uint8_t, 32> qll = ql_b.select<32, 1>(0);
                                simd<uint8_t, 32> qlh = ql_b.select<32, 1>(32);
                                simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
                                simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
                                simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
                                simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);
                                fq1.select<16,1>(0) *= d * (float)sc_p[8];  fq1.select<16,1>(16) *= d * (float)sc_p[9];
                                fq2.select<16,1>(0) *= d * (float)sc_p[10]; fq2.select<16,1>(16) *= d * (float)sc_p[11];
                                fq3.select<16,1>(0) *= d * (float)sc_p[12]; fq3.select<16,1>(16) *= d * (float)sc_p[13];
                                fq4.select<16,1>(0) *= d * (float)sc_p[14]; fq4.select<16,1>(16) *= d * (float)sc_p[15];
                                simd<float, 32> in0 = block_load<float, 32>(input + col_base + 128);
                                simd<float, 32> in1 = block_load<float, 32>(input + col_base + 160);
                                simd<float, 32> in2 = block_load<float, 32>(input + col_base + 192);
                                simd<float, 32> in3 = block_load<float, 32>(input + col_base + 224);
                                acc += fq1 * in0;
                                acc += fq2 * in1;
                                acc += fq3 * in2;
                                acc += fq4 * in3;
                            }
                        }

                        output_base[global_row] = detail::sum<float, float, 32>(acc);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q6k_soa_batched_perbatch_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q6k_soa_batched_perbatch_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q6k_soa_batched_perbatch_m unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Q8_0 SOA batched down (per-expert, per-batch). Mirrors the Q6_K perbatch
// pattern but with Q8_0's simpler dequant:
//   weight = (int8)qs * (fp16)scale
// One block = 32 weights, 1 fp16 scale + 32 int8 values. No qh, no dmin,
// no sub-block scales. Per-expert indexing:
//   row_blk_base = (eidx * nrows + local_row) * blocks_per_row
// Per block:
//   scales_g[blk]           (1 fp16)
//   values_g[blk * 32]      (32 int8)
// Input is batch-major f32 [n_batch, ncols].
// ============================================================================

static constexpr int QK8_0 = 32;

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch(
    const void* scales_base,   // fp16[total_blocks]
    const void* values_base,   // int8[total_blocks * 32]
    const int*  expert_indices,
    const float* input_base,   // [n_batch, ncols] per-batch input
    float* output_base,        // [n_batch * nrows] output
    int nrows, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        int total_rows     = n_batch * nrows;
        int blocks_per_row = ncols / QK8_0;

        const sycl::half* sc_g = (const sycl::half*)scales_base;
        const int8_t*     vl_g = (const int8_t*)values_base;

        // RPT=4 rows per thread to amortize launch overhead for small
        // blocks_per_row (e.g. 16 at ncols=512).
        constexpr int RPT = 4;
        int n_threads = (total_rows + RPT - 1) / RPT;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(n_threads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int tid = (int)idx[0];
                    int row_start = tid * RPT;

                    #pragma unroll
                    for (int r = 0; r < RPT; r++) {
                        int global_row = row_start + r;
                        if (global_row >= total_rows) break;

                        int batch      = global_row / nrows;
                        int local_row  = global_row % nrows;
                        int eidx       = expert_indices[batch];

                        int row_blk_base = (eidx * nrows + local_row) * blocks_per_row;
                        const float* input = input_base + batch * ncols;

                        // 8 rotating partial_sums accumulators hide FMA latency.
                        simd<float, 8> partial_sums(0.0f);
                        int acc_idx = 0;

                        #pragma unroll 1
                        for (int b = 0; b < blocks_per_row; b++) {
                            int blk = row_blk_base + b;
                            float d = (float)(sc_g[blk]);

                            simd<int8_t, 32> qs = block_load<int8_t, 32>(
                                vl_g + blk * QK8_0, properties{alignment<1>});

                            simd<float, 32> in_v =
                                block_load<float, 32>(input + b * QK8_0);

                            simd<float, 32> w_f = convert<float>(qs);
                            partial_sums[acc_idx] +=
                                d * detail::sum<float, float, 32>(w_f * in_v);
                            acc_idx = (acc_idx + 1) & 0x7;
                        }

                        float sum = reduce<float>(partial_sums, std::plus<>());
                        output_base[global_row] = sum;
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q8_0_soa_batched_perbatch error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q8_0_soa_batched_perbatch error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q8_0_soa_batched_perbatch unknown foreign exception\n");
        return -3;
    }
}

// Multi-M variant for MTP verify. Mirrors Q6_K perbatch_m decomposition:
//   global_row = tok * rows_per_tok + within
//   within     = batch * nrows + local_row
//   expert_indices: [m * n_batch] flat
//   input:  [m * n_batch, ncols] f32
//   output: [m * n_batch * nrows] f32
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch_m(
    const void* scales_base,
    const void* values_base,
    const int*  expert_indices,   // [m * n_batch] flat
    const float* input_base,      // [m * n_batch, ncols] f32
    float* output_base,           // [m * n_batch * nrows] f32
    int nrows, int ncols, int n_batch, int m)
{
    try {
        auto& queue = get_queue();
        int blocks_per_row = ncols / QK8_0;

        const sycl::half* sc_g = (const sycl::half*)scales_base;
        const int8_t*     vl_g = (const int8_t*)values_base;

        constexpr int RPT = 4;
        int rows_per_tok = n_batch * nrows;
        int total_rows   = m * rows_per_tok;
        int n_threads    = (total_rows + RPT - 1) / RPT;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(n_threads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int tid = (int)idx[0];
                    int row_start = tid * RPT;

                    #pragma unroll
                    for (int r = 0; r < RPT; r++) {
                        int global_row = row_start + r;
                        if (global_row >= total_rows) break;

                        int tok       = global_row / rows_per_tok;
                        int within    = global_row % rows_per_tok;
                        int batch     = within / nrows;
                        int local_row = within % nrows;
                        int eidx      = expert_indices[tok * n_batch + batch];

                        int row_blk_base = (eidx * nrows + local_row) * blocks_per_row;
                        // Per-batch input: token t, expert batch b.
                        const float* input = input_base
                            + (size_t)(tok * n_batch + batch) * ncols;

                        simd<float, 8> partial_sums(0.0f);
                        int acc_idx = 0;

                        #pragma unroll 1
                        for (int b = 0; b < blocks_per_row; b++) {
                            int blk = row_blk_base + b;
                            float d = (float)(sc_g[blk]);

                            simd<int8_t, 32> qs = block_load<int8_t, 32>(
                                vl_g + blk * QK8_0, properties{alignment<1>});

                            simd<float, 32> in_v =
                                block_load<float, 32>(input + b * QK8_0);

                            simd<float, 32> w_f = convert<float>(qs);
                            partial_sums[acc_idx] +=
                                d * detail::sum<float, float, 32>(w_f * in_v);
                            acc_idx = (acc_idx + 1) & 0x7;
                        }

                        float sum = reduce<float>(partial_sums, std::plus<>());
                        output_base[global_row] = sum;
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q8_0_soa_batched_perbatch_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q8_0_soa_batched_perbatch_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q8_0_soa_batched_perbatch_m unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD Q5_K SOA dot product — reads from split (d, dmin, scales, qh, qs) arrays.
//
// Layout per K-080 (deleted, no replacement -- see issue #1177) §4 (produced by `split_q5k_to_soa` in weights.rs):
//   d:      fp16 [total_blocks]         (super-block scale)
//   dmin:   fp16 [total_blocks]         (super-block min scale)
//   scales: u8   [total_blocks * 12]    (packed 6-bit sub-block sc/mn × 8 — same
//                                        format as Q4_K)
//   qh:     u8   [total_blocks * 32]    (high bits, verbatim — kernel reads
//                                        bit (2c|2c+1) for chunk c lo/hi)
//   qs:     u8   [total_blocks * 128]   (low 4-bit nibbles)
//
// Dequant per K-080 (deleted, no replacement -- see issue #1177) §4:
//   for chunk c in 0..4:
//     lo = nibble(qs, c*32..(c+1)*32) + 16 * qh_bit(2c)
//     hi = nibble(qs, c*32..(c+1)*32)>>4 + 16 * qh_bit(2c+1)
//     w_lo = d * sc[2c]   * lo - dmin * mn[2c]
//     w_hi = d * sc[2c+1] * hi - dmin * mn[2c+1]
//
// Templated on InputT: float or bf16 (hw auto-upcast via block_load<bf16,N>).
// ============================================================================
template<typename InputT = float>
static inline float esimd_q5k_dot_soa(
    const sycl::half* d_ptr,
    const sycl::half* dmin_ptr,
    const uint8_t*    scales_ptr,
    const uint8_t*    qh_ptr,       // 32 bytes for this block
    const uint8_t*    qs_ptr,       // 128 bytes for this block
    const InputT*     input,
    int               col_base)
{
    float d    = (float)(*d_ptr);
    float dmin = (float)(*dmin_ptr);

    float sc[8], mn[8];
    decode_q4k_scales(scales_ptr, sc, mn);

    // Load all 32 qh bytes once (one bit per weight, 8 bits == 8 sub-blocks).
    simd<uint8_t, 32> qh_bytes = block_load<uint8_t, 32>(
        qh_ptr, properties{alignment<32>});

    float sum = 0.0f;

    #pragma unroll
    for (int chunk = 0; chunk < 4; chunk++) {
        int is_lo = 2 * chunk;
        int is_hi = 2 * chunk + 1;
        float d_sc_lo = d * sc[is_lo], d_mn_lo = dmin * mn[is_lo];
        float d_sc_hi = d * sc[is_hi], d_mn_hi = dmin * mn[is_hi];

        // 32 low-nibble bytes for this chunk (contiguous SOA → aligned).
        simd<uint8_t, 32> packed = block_load<uint8_t, 32>(
            qs_ptr + chunk * 32, properties{alignment<32>});

        // Extract the 5th bit from qh (one bit per 32-weight sub-block).
        simd<int32_t, 32> qh_lo_bit = (qh_bytes >> (chunk * 2)) & 0x01;
        simd<int32_t, 32> qh_hi_bit = (qh_bytes >> (chunk * 2 + 1)) & 0x01;

        simd<float, 32> lo_f = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        simd<float, 32> hi_f = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
        simd<float, 32> qh_lo_f = convert<float>(qh_lo_bit) * 16.0f;
        simd<float, 32> qh_hi_f = convert<float>(qh_hi_bit) * 16.0f;

        simd<float, 32> lo = (lo_f + qh_lo_f) * d_sc_lo - d_mn_lo;
        simd<float, 32> hi = (hi_f + qh_hi_f) * d_sc_hi - d_mn_hi;

        // block_load<bf16, 32> returns simd<float, 32> (hw auto-upcast).
        // block_load<float, 32> returns simd<float, 32> (unchanged).
        simd<float, 32> in_lo = block_load<InputT, 32>(input + col_base + is_lo * 32);
        simd<float, 32> in_hi = block_load<InputT, 32>(input + col_base + is_hi * 32);

        sum += detail::sum<float, float, 32>(lo * in_lo);
        sum += detail::sum<float, float, 32>(hi * in_hi);
    }

    return sum;
}

// ============================================================================
// Fused gate+up+SwiGLU Q5_K SOA (f32 input). AR seq=1, matches Q4_K parity.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_swiglu_q5_k_soa_fused(
    // gate SOA (5-view)
    const void* gate_d,      const void* gate_dmin,
    const void* gate_scales, const void* gate_qh, const void* gate_qs,
    // up SOA (5-view)
    const void* up_d,        const void* up_dmin,
    const void* up_scales,   const void* up_qh,   const void* up_qs,
    const int*  expert_indices,
    const float* input, float* output,
    int rows_per_batch, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        int total_rows     = n_batch * rows_per_batch;
        int blocks_per_row = ncols / QK_K;

        const sycl::half* gd     = (const sycl::half*)gate_d;
        const sycl::half* gdmin  = (const sycl::half*)gate_dmin;
        const uint8_t*    gsc    = (const uint8_t*)gate_scales;
        const uint8_t*    gqh    = (const uint8_t*)gate_qh;
        const uint8_t*    gqs    = (const uint8_t*)gate_qs;

        const sycl::half* ud     = (const sycl::half*)up_d;
        const sycl::half* udmin  = (const sycl::half*)up_dmin;
        const uint8_t*    usc    = (const uint8_t*)up_scales;
        const uint8_t*    uqh    = (const uint8_t*)up_qh;
        const uint8_t*    uqs    = (const uint8_t*)up_qs;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_rows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int global_row = (int)idx[0];
                    int batch      = global_row / rows_per_batch;
                    int local_row  = global_row % rows_per_batch;
                    int eidx       = expert_indices[batch];

                    int row_blk_base = (eidx * rows_per_batch + local_row) * blocks_per_row;

                    float gate_sum = 0.0f;
                    float up_sum   = 0.0f;

                    #pragma unroll 1
                    for (int b = 0; b < blocks_per_row; b++) {
                        int blk = row_blk_base + b;
                        int col = b * QK_K;

                        gate_sum += esimd_q5k_dot_soa(
                            gd    + blk,
                            gdmin + blk,
                            gsc   + blk * 12,
                            gqh   + blk * 32,
                            gqs   + blk * 128,
                            input, col);

                        up_sum += esimd_q5k_dot_soa(
                            ud    + blk,
                            udmin + blk,
                            usc   + blk * 12,
                            uqh   + blk * 32,
                            uqs   + blk * 128,
                            input, col);
                    }

                    float silu_gate = gate_sum / (1.0f + sycl::exp(-gate_sum));
                    output[global_row] = silu_gate * up_sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k_soa_fused error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k_soa_fused error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k_soa_fused unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// bf16-input variant of Q5_K SOA fused gate+up+SwiGLU. AR seq=1 hot path.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_swiglu_q5_k_soa_fused_bf16in(
    const void* gate_d,      const void* gate_dmin,
    const void* gate_scales, const void* gate_qh, const void* gate_qs,
    const void* up_d,        const void* up_dmin,
    const void* up_scales,   const void* up_qh,   const void* up_qs,
    const int*  expert_indices,
    const uint16_t* input, float* output,
    int rows_per_batch, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        int total_rows     = n_batch * rows_per_batch;
        int blocks_per_row = ncols / QK_K;

        const sycl::half* gd     = (const sycl::half*)gate_d;
        const sycl::half* gdmin  = (const sycl::half*)gate_dmin;
        const uint8_t*    gsc    = (const uint8_t*)gate_scales;
        const uint8_t*    gqh    = (const uint8_t*)gate_qh;
        const uint8_t*    gqs    = (const uint8_t*)gate_qs;

        const sycl::half* ud     = (const sycl::half*)up_d;
        const sycl::half* udmin  = (const sycl::half*)up_dmin;
        const uint8_t*    usc    = (const uint8_t*)up_scales;
        const uint8_t*    uqh    = (const uint8_t*)up_qh;
        const uint8_t*    uqs    = (const uint8_t*)up_qs;

        const bf16* in_bf = reinterpret_cast<const bf16*>(input);

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_rows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int global_row = (int)idx[0];
                    int batch      = global_row / rows_per_batch;
                    int local_row  = global_row % rows_per_batch;
                    int eidx       = expert_indices[batch];

                    int row_blk_base = (eidx * rows_per_batch + local_row) * blocks_per_row;

                    float gate_sum = 0.0f;
                    float up_sum   = 0.0f;

                    #pragma unroll 1
                    for (int b = 0; b < blocks_per_row; b++) {
                        int blk = row_blk_base + b;
                        int col = b * QK_K;

                        gate_sum += esimd_q5k_dot_soa<bf16>(
                            gd    + blk,
                            gdmin + blk,
                            gsc   + blk * 12,
                            gqh   + blk * 32,
                            gqs   + blk * 128,
                            in_bf, col);

                        up_sum += esimd_q5k_dot_soa<bf16>(
                            ud    + blk,
                            udmin + blk,
                            usc   + blk * 12,
                            uqh   + blk * 32,
                            uqs   + blk * 128,
                            in_bf, col);
                    }

                    float silu_gate = gate_sum / (1.0f + sycl::exp(-gate_sum));
                    output[global_row] = silu_gate * up_sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k_soa_fused_bf16in error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k_soa_fused_bf16in error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k_soa_fused_bf16in unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Multi-M K_SPLIT=2 variant of Q5_K SOA fused gate+up+SwiGLU (bf16 input).
// Mirrors laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit_m.
// Used on MTP verify path (seq > 1).
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_swiglu_q5_k_soa_fused_bf16in_ksplit_m(
    const void* gate_d,      const void* gate_dmin,
    const void* gate_scales, const void* gate_qh, const void* gate_qs,
    const void* up_d,        const void* up_dmin,
    const void* up_scales,   const void* up_qh,   const void* up_qs,
    const int*  expert_indices,    // [m * n_batch] flat
    const uint16_t* input,         // [m, ncols] bf16 contiguous
    float* output,                 // [m * n_batch * rows_per_batch] f32
    int rows_per_batch, int ncols, int n_batch, int m)
{
    try {
        auto& queue = get_queue();
        constexpr int K_SPLIT = 2;
        int rows_per_tok   = n_batch * rows_per_batch;
        int total_rows     = m * rows_per_tok;
        int blocks_per_row = ncols / QK_K;

        const sycl::half* gd     = (const sycl::half*)gate_d;
        const sycl::half* gdmin  = (const sycl::half*)gate_dmin;
        const uint8_t*    gsc    = (const uint8_t*)gate_scales;
        const uint8_t*    gqh    = (const uint8_t*)gate_qh;
        const uint8_t*    gqs    = (const uint8_t*)gate_qs;

        const sycl::half* ud     = (const sycl::half*)up_d;
        const sycl::half* udmin  = (const sycl::half*)up_dmin;
        const uint8_t*    usc    = (const uint8_t*)up_scales;
        const uint8_t*    uqh    = (const uint8_t*)up_qh;
        const uint8_t*    uqs    = (const uint8_t*)up_qs;

        const bf16* in_bf = reinterpret_cast<const bf16*>(input);

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(total_rows * K_SPLIT, K_SPLIT),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    constexpr int SLM_SIZE = K_SPLIT * 2 * (int)sizeof(float);
                    slm_init(SLM_SIZE);

                    int group_id = (int)it.get_group(0);
                    int k_tid    = (int)it.get_local_id(0);

                    int tok       = group_id / rows_per_tok;
                    int within    = group_id % rows_per_tok;
                    int batch     = within / rows_per_batch;
                    int local_row = within % rows_per_batch;
                    int eidx      = expert_indices[tok * n_batch + batch];

                    int row_blk_base = (eidx * rows_per_batch + local_row) * blocks_per_row;

                    int blocks_per_k = blocks_per_row / K_SPLIT;
                    int blk_start = k_tid * blocks_per_k;
                    int blk_end   = blk_start + blocks_per_k;

                    const bf16* tok_in = in_bf + (size_t)tok * ncols;

                    float gate_sum = 0.0f;
                    float up_sum   = 0.0f;

                    #pragma unroll 1
                    for (int b = blk_start; b < blk_end; b++) {
                        int blk = row_blk_base + b;
                        int col = b * QK_K;

                        gate_sum += esimd_q5k_dot_soa<bf16>(
                            gd    + blk,
                            gdmin + blk,
                            gsc   + blk * 12,
                            gqh   + blk * 32,
                            gqs   + blk * 128,
                            tok_in, col);

                        up_sum += esimd_q5k_dot_soa<bf16>(
                            ud    + blk,
                            udmin + blk,
                            usc   + blk * 12,
                            uqh   + blk * 32,
                            uqs   + blk * 128,
                            tok_in, col);
                    }

                    uint32_t slm_off_gate = (k_tid * 2)     * (uint32_t)sizeof(float);
                    uint32_t slm_off_up   = (k_tid * 2 + 1) * (uint32_t)sizeof(float);
                    simd<float, 1> sg = gate_sum;
                    slm_block_store<float, 1>(slm_off_gate, sg);
                    simd<float, 1> su = up_sum;
                    slm_block_store<float, 1>(slm_off_up, su);
                    barrier();

                    if (k_tid == 0) {
                        simd<float, K_SPLIT * 2> all = slm_block_load<float, K_SPLIT * 2>(0);
                        float g = all[0] + all[2];
                        float u = all[1] + all[3];
                        float silu_gate = g / (1.0f + sycl::exp(-g));
                        output[group_id] = silu_gate * u;
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k_soa_fused_bf16in_ksplit_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k_soa_fused_bf16in_ksplit_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k_soa_fused_bf16in_ksplit_m unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Q5_1 SOA matvec — Gemma 4 ffn_down_exps (layers 0..28)
//
// GGML Q5_1 block layout (24 bytes / 32 elements):
//   [0..2]    d   (fp16 super-block scale)
//   [2..4]    m   (fp16 super-block min)
//   [4..8]    qh  (4 bytes — 32 high bits, one per element, in element order:
//                  bit i → element i)
//   [8..24]   qs  (16 bytes — nibble-packed low 4 bits of each element;
//                  byte b holds elements 2b (lo nibble) and 2b+1 (hi nibble))
//
// Dequant (per element i in [0..32)):
//   q5_value = ((qs[i/2] >> (4 * (i % 2))) & 0x0F) | (((qh >> i) & 0x01) << 4)
//   weight   = q5_value * d + m
//
// SOA layout (`Q5_1SoaExperts` in weights.rs):
//   d[n_experts * nrows * blocks_per_row]   — fp16
//   m[n_experts * nrows * blocks_per_row]   — fp16
//   qh[n_experts * nrows * blocks_per_row * 4]  — 4 bytes/block
//   qs[n_experts * nrows * blocks_per_row * 16] — 16 bytes/block
//
// Mirrors the Q4_0 single-batch-row kernel (`submit_moe_down_q4_0_soa`),
// with two extras per block: the per-block `m` add, and the 1-bit-per-elem
// `qh` shift into the 5th bit of each nibble.
// ============================================================================
template<int VL>
static inline void submit_moe_down_q5_1_soa(
    sycl::queue& queue,
    const sycl::half* d_g, const sycl::half* m_g,
    const uint8_t* qh_g,  const uint8_t* qs_g,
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

                const size_t scale_row_off = (size_t)eidx * nrows * blocks_per_row
                                           + (size_t)local_row * blocks_per_row;
                const size_t qh_row_off    = scale_row_off * 4;   // 4 bytes/block
                const size_t qs_row_off    = scale_row_off * 16;  // 16 bytes/block

                for (int k_base = 0; k_base < ncols; k_base += VL) {
                    const int blk_base = k_base / 32;

                    // Load VL inputs (mirrors Q4_0 kernel — VL=256 → 4 chunks
                    // of 64 floats each).
                    simd<float, VL> in_f;
                    #pragma unroll
                    for (int c = 0; c < VL / 64; c++) {
                        in_f.template select<64, 1>(c * 64) =
                            block_load<float, 64>(input + k_base + c * 64);
                    }

                    // Per-iter loads:
                    //   16 bytes/block × BLOCKS_PER_ITER bytes of qs
                    //   4  bytes/block × BLOCKS_PER_ITER bytes of qh
                    //   2  bytes/block × BLOCKS_PER_ITER each of d, m
                    simd<uint8_t, VL/2>            p_qs = block_load<uint8_t, VL/2>(
                        qs_g + qs_row_off + blk_base * 16);
                    simd<uint8_t, VL/8>            p_qh = block_load<uint8_t, VL/8>(
                        qh_g + qh_row_off + blk_base * 4);
                    simd<sycl::half, BLOCKS_PER_ITER> sd = block_load<sycl::half, BLOCKS_PER_ITER>(
                        d_g + scale_row_off + blk_base);
                    simd<sycl::half, BLOCKS_PER_ITER> sm = block_load<sycl::half, BLOCKS_PER_ITER>(
                        m_g + scale_row_off + blk_base);

                    simd<float, VL> w_f;
                    #pragma unroll
                    for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                        // Extract through a sycl::half scalar first — direct
                        // (float)sd[b] doesn't work on simd_view, but
                        // (float)(half-scalar) does (matches Q4_0 idiom).
                        sycl::half sd_h = sd[b];
                        sycl::half sm_h = sm[b];
                        float d = (float)sd_h;
                        float m = (float)sm_h;
                        // qs sub-slice: 16 bytes for this block
                        auto pb_qs = p_qs.template select<16, 1>(b * 16);
                        // qh sub-slice: 4 bytes for this block
                        auto pb_qh = p_qh.template select<4, 1>(b * 4);

                        // Low nibbles for elements [0..16) and high nibbles
                        // for elements [16..32) (Q5_1 packing is the same as
                        // Q4_0/Q4_1: byte b's lo nibble = elem 2b, hi nibble
                        // = elem 2b+1 → block_load <16,1> select_<16,1>(0)
                        // gives elements 0,2,4,...,30 in lo, and 1,3,5,...,31
                        // in hi).
                        //
                        // Wait — in Q4_0 and Q4_1, the convention is:
                        //   qs[b]: lo-nibble = element b, hi-nibble = element b+16
                        // (NOT b and b+1). Re-checking llama.cpp's reference
                        // ggml-quants.c::dequantize_row_q4_1:
                        //   y[i*qk + 0     + j] = (x[i].qs[j] & 0x0F) * d + m;
                        //   y[i*qk + qk/2  + j] = (x[i].qs[j] >>   4) * d + m;
                        // So lo-nibble of byte j = element j, hi-nibble of
                        // byte j = element j+16. Q5_1 follows the same
                        // packing (with qh's bit i → element i high bit).
                        //
                        // This matches Q4_0's kernel (lines 981-985 in
                        // esimd_moe_batched_q4_0.cpp), which expands lo
                        // nibbles into out[0..16) and hi nibbles into
                        // out[16..32). We mirror that.
                        simd<int32_t, 16> lo_n = simd<int32_t, 16>(pb_qs & 0x0F);
                        simd<int32_t, 16> hi_n = simd<int32_t, 16>((pb_qs >> 4) & 0x0F);

                        // qh: bits 0..15 → high bit of low-half elements
                        //     bits 16..31 → high bit of high-half elements
                        // pb_qh[0] holds bits 0..7, pb_qh[1] bits 8..15,
                        // pb_qh[2] bits 16..23, pb_qh[3] bits 24..31.
                        // Pack to a single u32 then per-lane shift+mask.
                        uint32_t qh_u32 = (uint32_t)pb_qh[0]
                                        | ((uint32_t)pb_qh[1] << 8)
                                        | ((uint32_t)pb_qh[2] << 16)
                                        | ((uint32_t)pb_qh[3] << 24);
                        simd<int32_t, 16> bit_idx_lo(0, 1);             // 0..15
                        simd<int32_t, 16> bit_idx_hi = bit_idx_lo + 16; // 16..31
                        simd<int32_t, 16> qh_lo_bit = (simd<int32_t, 16>((int32_t)qh_u32) >> bit_idx_lo) & 0x01;
                        simd<int32_t, 16> qh_hi_bit = (simd<int32_t, 16>((int32_t)qh_u32) >> bit_idx_hi) & 0x01;

                        simd<int32_t, 16> q5_lo = lo_n | (qh_lo_bit << 4);
                        simd<int32_t, 16> q5_hi = hi_n | (qh_hi_bit << 4);

                        simd<float, 16> lo = convert<float>(q5_lo) * d + m;
                        simd<float, 16> hi = convert<float>(q5_hi) * d + m;

                        w_f.template select<16, 1>(b * 32 +  0) = lo;
                        w_f.template select<16, 1>(b * 32 + 16) = hi;
                    }

                    partial[acc_idx] += reduce<float>(in_f * w_f, std::plus<>());
                    acc_idx = (acc_idx + 1) & 0x7;
                }
                output_base[global_row] = reduce<float>(partial, std::plus<>());
            });
    });
}

// FFI entry: Q5_1 MoE down matvec, batched per-batch-row, single-token (M=1).
// Used by Gemma 4 layers 0..28 (layer 29 ships Q8_0 → existing Q8_0 path).
//
//   d_base, m_base:  fp16, [n_experts * nrows * blocks_per_row]
//   qh_base:         u8,   [n_experts * nrows * blocks_per_row * 4]
//   qs_base:         u8,   [n_experts * nrows * blocks_per_row * 16]
//   expert_indices:  i32 [n_batch]   — which expert this batch-row uses
//   input_base:      f32 [n_batch, ncols]
//   output_base:     f32 [n_batch * nrows]
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q5_1_soa_batched_perbatch(
    const void* d_base, const void* m_base,
    const void* qh_base, const void* qs_base,
    const int*  expert_indices,
    const float* input_base,
    float*       output_base,
    int nrows, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        const sycl::half* d_g  = (const sycl::half*)d_base;
        const sycl::half* m_g  = (const sycl::half*)m_base;
        const uint8_t*    qh_g = (const uint8_t*)qh_base;
        const uint8_t*    qs_g = (const uint8_t*)qs_base;

        if (ncols >= 512 && (ncols % 512) == 0) {
            submit_moe_down_q5_1_soa<512>(queue, d_g, m_g, qh_g, qs_g,
                expert_indices, input_base, output_base, nrows, ncols, n_batch);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_moe_down_q5_1_soa<256>(queue, d_g, m_g, qh_g, qs_g,
                expert_indices, input_base, output_base, nrows, ncols, n_batch);
        } else if (ncols >= 128 && (ncols % 128) == 0) {
            submit_moe_down_q5_1_soa<128>(queue, d_g, m_g, qh_g, qs_g,
                expert_indices, input_base, output_base, nrows, ncols, n_batch);
        } else if (ncols >= 64 && (ncols % 64) == 0) {
            // Gemma 4 26B-A4B: intermediate=704, blocks_per_row=22.
            // 704 is a multiple of 64 but not 128, so we need VL=64.
            submit_moe_down_q5_1_soa<64>(queue, d_g, m_g, qh_g, qs_g,
                expert_indices, input_base, output_base, nrows, ncols, n_batch);
        } else {
            std::fprintf(stderr,
                "[LAIATH] q5_1_soa_batched_perbatch: unsupported ncols=%d "
                "(need multiple of 64, ≥64)\n", ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_1_soa_batched_perbatch error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_1_soa_batched_perbatch error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q5_1_soa_batched_perbatch unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Q4_K fused gate+up + GeGLU MoE kernel (Gemma 4)
//
// Gemma 4 ships routed gate and up as a SINGLE fused Q4_K tensor
// `ffn_gate_up_exps.weight` with shape [hidden, 2*intermediate, n_experts].
// The gate-half occupies rows [0, intermediate) and the up-half occupies
// rows [intermediate, 2*intermediate) for each expert.
//
// Mirrors `laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in` from
// above (same per-block esimd_q4k_dot_soa<bf16> helper, same SOA layout)
// with two changes:
//   1. Single SOA buffer: gate/up share `d, dmin, scales, qs` arrays;
//      gate row at SOA index `eidx * rows_full + r`,
//      up row at   SOA index `eidx * rows_full + rows_half + r`,
//      where rows_half = intermediate (e.g. 704 for Gemma 4 26B-A4B)
//      and rows_full = 2 * rows_half.
//   2. GeGLU activation instead of SwiGLU:
//      gelu_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715*x^3)))
//      output = gate * gelu_tanh(up)    [per-PyTorch convention]
//
//   IMPORTANT: vLLM's Gemma 4 reference (gemma4.py:Gemma4MLP.forward,
//   `act_fn = get_act_and_mul_fn("gelu_pytorch_tanh")`) uses the
//   `gelu_and_mul` activation:
//      out = gate * gelu_tanh(up)
//   We match that convention here: gelu is applied to the UP value, not
//   the gate value. (SwiGLU is `silu(gate) * up`; GeGLU/Gemma is
//   `gate * gelu(up)`.)
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in(
    // Single fused gate+up SOA stream (4 pointers, NOT 8 like the SwiGLU twin).
    const void* fused_d,      const void* fused_dmin,
    const void* fused_scales, const void* fused_qs,
    const int*  expert_indices,
    const uint16_t* input,        // [n_batch, ncols] bf16
    float*          output,       // [n_batch * rows_half] f32
    int rows_half,                // = intermediate = 704
    int ncols,                    // = hidden = 2816
    int n_batch)
{
    try {
        auto& queue = get_queue();
        const sycl::half* fd     = (const sycl::half*)fused_d;
        const sycl::half* fdmin  = (const sycl::half*)fused_dmin;
        const uint8_t*    fsc    = (const uint8_t*)fused_scales;
        const uint8_t*    fqs    = (const uint8_t*)fused_qs;

        const bf16* in_bf = reinterpret_cast<const bf16*>(input);

        const int rows_full     = 2 * rows_half;
        const int total_rows    = n_batch * rows_half;
        const int blocks_per_row = ncols / QK_K;

        constexpr float K_SQRT_2_OVER_PI = 0.7978845608028654f;
        constexpr float K_GELU_C         = 0.044715f;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(total_rows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int global_row = (int)idx[0];
                    int batch      = global_row / rows_half;
                    int local_row  = global_row % rows_half;
                    int eidx       = expert_indices[batch];

                    // Gate row: SOA index (eidx * rows_full + local_row)
                    // Up row:   SOA index (eidx * rows_full + rows_half + local_row)
                    int gate_row_blk_base = (eidx * rows_full + local_row) * blocks_per_row;
                    int up_row_blk_base   = (eidx * rows_full + rows_half + local_row) * blocks_per_row;

                    // Per-batch input row (each batch slot reads its own
                    // activation). The gate-up-down pipeline already used
                    // this convention on the down kernel; match it here so
                    // batched-prefill MoE can pass `n_batch = total_hits`
                    // gathered rows instead of looping per-token.
                    const bf16* in_bf_b = in_bf + (size_t)batch * ncols;

                    float gate_sum = 0.0f;
                    float up_sum   = 0.0f;

                    #pragma unroll 1
                    for (int b = 0; b < blocks_per_row; b++) {
                        int gate_blk = gate_row_blk_base + b;
                        int up_blk   = up_row_blk_base   + b;
                        int col = b * QK_K;

                        gate_sum += esimd_q4k_dot_soa<bf16>(
                            fd    + gate_blk,
                            fdmin + gate_blk,
                            fsc   + gate_blk * 12,
                            fqs   + gate_blk * 128,
                            in_bf_b, col);

                        up_sum += esimd_q4k_dot_soa<bf16>(
                            fd    + up_blk,
                            fdmin + up_blk,
                            fsc   + up_blk * 12,
                            fqs   + up_blk * 128,
                            in_bf_b, col);
                    }

                    // GeGLU: gelu_tanh(gate) * up. Matches vLLM's
                    // GeluAndMul(approximate="tanh") which does
                    // `gelu(x[:d]) * x[d:]` where x[:d]=gate (shard 0)
                    // and x[d:]=up (shard 1) — see activation.py:359-364
                    // and gemma4.py:1396-1397.
                    // Compute tanh via clamped (1 - 2/(exp(2|x|)+1)).
                    float arg = K_SQRT_2_OVER_PI * (gate_sum + K_GELU_C * gate_sum * gate_sum * gate_sum);
                    float ax = arg < 0.0f ? -arg : arg;
                    if (ax > 20.0f) ax = 20.0f;
                    float ev = sycl::exp(2.0f * ax);
                    float t  = 1.0f - 2.0f / (ev + 1.0f);
                    float th = arg < 0.0f ? -t : t;
                    float gelu_gate = 0.5f * gate_sum * (1.0f + th);

                    output[global_row] = gelu_gate * up_sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Scattered down-projection variants (per-expert pointer arrays).
// Compute pattern identical to the _batched_perbatch kernels above — only the
// pointer resolution changes: each expert's planes come from separate VRAM
// addresses (SSD-offload ExpertCache slots) instead of a single contiguous
// buffer indexed by expert_indices.
// ============================================================================

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch_scattered(
    const void* const* d_ptrs,      const void* const* dmin_ptrs,
    const void* const* scales_ptrs, const void* const* qs_ptrs,
    const float* input_base, float* output_base,
    int nrows, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        int blocks_per_row = ncols / QK_K;
        constexpr int RPT = 8;
        int total_rows = n_batch * nrows;
        int n_threads  = (total_rows + RPT - 1) / RPT;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(n_threads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int tid = (int)idx[0];
                    int row_start = tid * RPT;
                    #pragma unroll
                    for (int r = 0; r < RPT; r++) {
                        int global_row = row_start + r;
                        if (global_row >= total_rows) break;
                        int batch     = global_row / nrows;
                        int local_row = global_row % nrows;

                        const sycl::half* d_g    = (const sycl::half*)d_ptrs[batch];
                        const sycl::half* dmin_g = (const sycl::half*)dmin_ptrs[batch];
                        const uint8_t* sc_g      = (const uint8_t*)scales_ptrs[batch];
                        const uint8_t* qs_g      = (const uint8_t*)qs_ptrs[batch];

                        int row_blk_base = local_row * blocks_per_row;
                        const float* input = input_base + batch * ncols;
                        simd<float, 32> acc = 0.0f;

                        #pragma unroll 1
                        for (int b = 0; b < blocks_per_row; b++) {
                            int blk = row_blk_base + b;
                            int col_base = b * QK_K;
                            float d    = (float)(d_g[blk]);
                            float dmin = (float)(dmin_g[blk]);
                            float sc[8], mn[8];
                            decode_q4k_scales(sc_g + blk * 12, sc, mn);
                            const uint8_t* qs_p = qs_g + blk * 128;
                            #pragma unroll
                            for (int chunk = 0; chunk < 4; chunk++) {
                                int is_lo = 2 * chunk, is_hi = 2 * chunk + 1;
                                float d_sc_lo = d * sc[is_lo], d_mn_lo = dmin * mn[is_lo];
                                float d_sc_hi = d * sc[is_hi], d_mn_hi = dmin * mn[is_hi];
                                simd<uint8_t, 32> packed = block_load<uint8_t, 32>(qs_p + chunk * 32, properties{alignment<32>});
                                simd<float, 32> lo = convert<float>(simd<int32_t, 32>(packed & 0x0F));
                                simd<float, 32> hi = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
                                lo = lo * d_sc_lo - d_mn_lo;
                                hi = hi * d_sc_hi - d_mn_hi;
                                simd<float, 32> in_lo = block_load<float, 32>(input + col_base + is_lo * 32);
                                simd<float, 32> in_hi = block_load<float, 32>(input + col_base + is_hi * 32);
                                acc += lo * in_lo;
                                acc += hi * in_hi;
                            }
                        }
                        output_base[global_row] = detail::sum<float, float, 32>(acc);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_batched_perbatch_scattered error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_batched_perbatch_scattered error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_batched_perbatch_scattered unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Multi-M variant of scattered Q4_K SOA batched down-projection (SSD-offload).
// Identical compute to the single-token variant above; adds outer token
// dimension m and indexes ptr arrays by tok*n_batch+batch instead of batch.
// Matches the _soa_batched_perbatch_m decomposition.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch_scattered_m(
    const void* const* d_ptrs,      const void* const* dmin_ptrs,
    const void* const* scales_ptrs, const void* const* qs_ptrs,
    const float* input_base, float* output_base,
    int nrows, int ncols, int n_batch, int m)
{
    try {
        auto& queue = get_queue();
        int blocks_per_row = ncols / QK_K;
        constexpr int RPT = 8;
        int rows_per_tok = n_batch * nrows;
        int total_rows   = m * rows_per_tok;
        int n_threads    = (total_rows + RPT - 1) / RPT;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(n_threads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int tid = (int)idx[0];
                    int row_start = tid * RPT;
                    #pragma unroll
                    for (int r = 0; r < RPT; r++) {
                        int global_row = row_start + r;
                        if (global_row >= total_rows) break;
                        int tok       = global_row / rows_per_tok;
                        int within    = global_row % rows_per_tok;
                        int batch     = within / nrows;
                        int local_row = within % nrows;

                        int slot = tok * n_batch + batch;

                        const sycl::half* d_g    = (const sycl::half*)d_ptrs[slot];
                        const sycl::half* dmin_g = (const sycl::half*)dmin_ptrs[slot];
                        const uint8_t* sc_g      = (const uint8_t*)scales_ptrs[slot];
                        const uint8_t* qs_g      = (const uint8_t*)qs_ptrs[slot];

                        int row_blk_base = local_row * blocks_per_row;
                        const float* input = input_base + (size_t)slot * ncols;
                        simd<float, 32> acc = 0.0f;

                        #pragma unroll 1
                        for (int b = 0; b < blocks_per_row; b++) {
                            int blk = row_blk_base + b;
                            int col_base = b * QK_K;
                            float d    = (float)(d_g[blk]);
                            float dmin = (float)(dmin_g[blk]);
                            float sc[8], mn[8];
                            decode_q4k_scales(sc_g + blk * 12, sc, mn);
                            const uint8_t* qs_p = qs_g + blk * 128;
                            #pragma unroll
                            for (int chunk = 0; chunk < 4; chunk++) {
                                int is_lo = 2 * chunk, is_hi = 2 * chunk + 1;
                                float d_sc_lo = d * sc[is_lo], d_mn_lo = dmin * mn[is_lo];
                                float d_sc_hi = d * sc[is_hi], d_mn_hi = dmin * mn[is_hi];
                                simd<uint8_t, 32> packed = block_load<uint8_t, 32>(qs_p + chunk * 32, properties{alignment<32>});
                                simd<float, 32> lo = convert<float>(simd<int32_t, 32>(packed & 0x0F));
                                simd<float, 32> hi = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
                                lo = lo * d_sc_lo - d_mn_lo;
                                hi = hi * d_sc_hi - d_mn_hi;
                                simd<float, 32> in_lo = block_load<float, 32>(input + col_base + is_lo * 32);
                                simd<float, 32> in_hi = block_load<float, 32>(input + col_base + is_hi * 32);
                                acc += lo * in_lo;
                                acc += hi * in_hi;
                            }
                        }
                        output_base[global_row] = detail::sum<float, float, 32>(acc);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q4k_soa_batched_perbatch_scattered_m error: %s\n", e.what());
        return -1;
    }
}

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_scattered(
    const void* const* ql_ptrs,     const void* const* qh_ptrs,
    const void* const* scales_ptrs, const void* const* d_ptrs,
    const float* input_base, float* output_base,
    int nrows, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        int total_rows     = n_batch * nrows;
        int blocks_per_row = ncols / QK_K;
        constexpr int RPT = 4;
        int n_threads = (total_rows + RPT - 1) / RPT;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(n_threads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int tid = (int)idx[0];
                    int row_start = tid * RPT;
                    #pragma unroll
                    for (int r = 0; r < RPT; r++) {
                        int global_row = row_start + r;
                        if (global_row >= total_rows) break;
                        int batch     = global_row / nrows;
                        int local_row = global_row % nrows;

                        const uint8_t*    ql_g = (const uint8_t*)ql_ptrs[batch];
                        const uint8_t*    qh_g = (const uint8_t*)qh_ptrs[batch];
                        const int8_t*     sc_g = (const int8_t*)scales_ptrs[batch];
                        const sycl::half* d_g  = (const sycl::half*)d_ptrs[batch];

                        int row_blk_base = local_row * blocks_per_row;
                        const float* input = input_base + batch * ncols;
                        simd<float, 32> acc = 0.0f;

                        #pragma unroll 1
                        for (int b = 0; b < blocks_per_row; b++) {
                            int blk = row_blk_base + b;
                            int col_base = b * QK_K;
                            float d = (float)(d_g[blk]);
                            const uint8_t* ql_ptr = ql_g + blk * 128;
                            const uint8_t* qh_ptr = qh_g + blk * 64;
                            const int8_t*  sc_p   = sc_g + blk * 16;

                            // Chunk 0: elements 0..127 (IDENTICAL to validated)
                            {
                                simd<uint8_t, 64> ql_a = block_load<uint8_t, 64>(ql_ptr, properties{alignment<1>});
                                simd<uint8_t, 32> qh_v = block_load<uint8_t, 32>(qh_ptr, properties{alignment<1>});
                                simd<uint8_t, 32> qll = ql_a.select<32, 1>(0);
                                simd<uint8_t, 32> qlh = ql_a.select<32, 1>(32);
                                simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
                                simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
                                simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
                                simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);
                                fq1.select<16,1>(0) *= d * (float)sc_p[0]; fq1.select<16,1>(16) *= d * (float)sc_p[1];
                                fq2.select<16,1>(0) *= d * (float)sc_p[2]; fq2.select<16,1>(16) *= d * (float)sc_p[3];
                                fq3.select<16,1>(0) *= d * (float)sc_p[4]; fq3.select<16,1>(16) *= d * (float)sc_p[5];
                                fq4.select<16,1>(0) *= d * (float)sc_p[6]; fq4.select<16,1>(16) *= d * (float)sc_p[7];
                                simd<float, 32> in0 = block_load<float, 32>(input + col_base + 0);
                                simd<float, 32> in1 = block_load<float, 32>(input + col_base + 32);
                                simd<float, 32> in2 = block_load<float, 32>(input + col_base + 64);
                                simd<float, 32> in3 = block_load<float, 32>(input + col_base + 96);
                                acc += fq1 * in0; acc += fq2 * in1; acc += fq3 * in2; acc += fq4 * in3;
                            }
                            // Chunk 1: elements 128..255 (IDENTICAL to validated)
                            {
                                simd<uint8_t, 64> ql_b = block_load<uint8_t, 64>(ql_ptr + 64, properties{alignment<1>});
                                simd<uint8_t, 32> qh_v = block_load<uint8_t, 32>(qh_ptr + 32, properties{alignment<1>});
                                simd<uint8_t, 32> qll = ql_b.select<32, 1>(0);
                                simd<uint8_t, 32> qlh = ql_b.select<32, 1>(32);
                                simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
                                simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
                                simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
                                simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);
                                fq1.select<16,1>(0) *= d * (float)sc_p[8];  fq1.select<16,1>(16) *= d * (float)sc_p[9];
                                fq2.select<16,1>(0) *= d * (float)sc_p[10]; fq2.select<16,1>(16) *= d * (float)sc_p[11];
                                fq3.select<16,1>(0) *= d * (float)sc_p[12]; fq3.select<16,1>(16) *= d * (float)sc_p[13];
                                fq4.select<16,1>(0) *= d * (float)sc_p[14]; fq4.select<16,1>(16) *= d * (float)sc_p[15];
                                simd<float, 32> in0 = block_load<float, 32>(input + col_base + 128);
                                simd<float, 32> in1 = block_load<float, 32>(input + col_base + 160);
                                simd<float, 32> in2 = block_load<float, 32>(input + col_base + 192);
                                simd<float, 32> in3 = block_load<float, 32>(input + col_base + 224);
                                acc += fq1 * in0; acc += fq2 * in1; acc += fq3 * in2; acc += fq4 * in3;
                            }
                        }
                        output_base[global_row] = detail::sum<float, float, 32>(acc);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q6k_soa_batched_perbatch_scattered error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q6k_soa_batched_perbatch_scattered error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q6k_soa_batched_perbatch_scattered unknown foreign exception\n");
        return -3;
    }
}

// Multi-M scattered Q6_K down (SSD-offload). Dequant logic identical to the
// single-token Q6_K scattered variant; only ptr-array indexing changes.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_scattered_m(
    const void* const* ql_ptrs,     const void* const* qh_ptrs,
    const void* const* scales_ptrs, const void* const* d_ptrs,
    const float* input_base, float* output_base,
    int nrows, int ncols, int n_batch, int m)
{
    try {
        auto& queue = get_queue();
        int blocks_per_row = ncols / QK_K;
        constexpr int RPT = 4;
        int rows_per_tok = n_batch * nrows;
        int total_rows   = m * rows_per_tok;
        int n_threads    = (total_rows + RPT - 1) / RPT;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(n_threads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int tid = (int)idx[0];
                    int row_start = tid * RPT;
                    #pragma unroll
                    for (int r = 0; r < RPT; r++) {
                        int global_row = row_start + r;
                        if (global_row >= total_rows) break;
                        int tok       = global_row / rows_per_tok;
                        int within    = global_row % rows_per_tok;
                        int batch     = within / nrows;
                        int local_row = within % nrows;

                        int slot = tok * n_batch + batch;

                        const uint8_t*    ql_g = (const uint8_t*)ql_ptrs[slot];
                        const uint8_t*    qh_g = (const uint8_t*)qh_ptrs[slot];
                        const int8_t*     sc_g = (const int8_t*)scales_ptrs[slot];
                        const sycl::half* d_g  = (const sycl::half*)d_ptrs[slot];

                        // CPU-handled slot (planes nulled by the export, plan §C2):
                        // exact 0 row so weighted_accum adds +0; no weight/input read.
                        if (ql_g == nullptr) { output_base[global_row] = 0.0f; continue; }

                        int row_blk_base = local_row * blocks_per_row;
                        const float* input = input_base + (size_t)slot * ncols;
                        simd<float, 32> acc = 0.0f;

                        #pragma unroll 1
                        for (int b = 0; b < blocks_per_row; b++) {
                            int blk = row_blk_base + b;
                            int col_base = b * QK_K;
                            float d = (float)(d_g[blk]);
                            const uint8_t* ql_ptr = ql_g + blk * 128;
                            const uint8_t* qh_ptr = qh_g + blk * 64;
                            const int8_t*  sc_p   = sc_g + blk * 16;

                            // Chunk 0: elements 0..127
                            {
                                simd<uint8_t, 64> ql_a = block_load<uint8_t, 64>(ql_ptr, properties{alignment<1>});
                                simd<uint8_t, 32> qh_v = block_load<uint8_t, 32>(qh_ptr, properties{alignment<1>});
                                simd<uint8_t, 32> qll = ql_a.select<32, 1>(0);
                                simd<uint8_t, 32> qlh = ql_a.select<32, 1>(32);
                                simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
                                simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
                                simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
                                simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);
                                fq1.select<16,1>(0) *= d * (float)sc_p[0]; fq1.select<16,1>(16) *= d * (float)sc_p[1];
                                fq2.select<16,1>(0) *= d * (float)sc_p[2]; fq2.select<16,1>(16) *= d * (float)sc_p[3];
                                fq3.select<16,1>(0) *= d * (float)sc_p[4]; fq3.select<16,1>(16) *= d * (float)sc_p[5];
                                fq4.select<16,1>(0) *= d * (float)sc_p[6]; fq4.select<16,1>(16) *= d * (float)sc_p[7];
                                simd<float, 32> in0 = block_load<float, 32>(input + col_base + 0);
                                simd<float, 32> in1 = block_load<float, 32>(input + col_base + 32);
                                simd<float, 32> in2 = block_load<float, 32>(input + col_base + 64);
                                simd<float, 32> in3 = block_load<float, 32>(input + col_base + 96);
                                acc += fq1 * in0; acc += fq2 * in1; acc += fq3 * in2; acc += fq4 * in3;
                            }
                            // Chunk 1: elements 128..255
                            {
                                simd<uint8_t, 64> ql_b = block_load<uint8_t, 64>(ql_ptr + 64, properties{alignment<1>});
                                simd<uint8_t, 32> qh_v = block_load<uint8_t, 32>(qh_ptr + 32, properties{alignment<1>});
                                simd<uint8_t, 32> qll = ql_b.select<32, 1>(0);
                                simd<uint8_t, 32> qlh = ql_b.select<32, 1>(32);
                                simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
                                simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
                                simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
                                simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);
                                fq1.select<16,1>(0) *= d * (float)sc_p[8];  fq1.select<16,1>(16) *= d * (float)sc_p[9];
                                fq2.select<16,1>(0) *= d * (float)sc_p[10]; fq2.select<16,1>(16) *= d * (float)sc_p[11];
                                fq3.select<16,1>(0) *= d * (float)sc_p[12]; fq3.select<16,1>(16) *= d * (float)sc_p[13];
                                fq4.select<16,1>(0) *= d * (float)sc_p[14]; fq4.select<16,1>(16) *= d * (float)sc_p[15];
                                simd<float, 32> in0 = block_load<float, 32>(input + col_base + 128);
                                simd<float, 32> in1 = block_load<float, 32>(input + col_base + 160);
                                simd<float, 32> in2 = block_load<float, 32>(input + col_base + 192);
                                simd<float, 32> in3 = block_load<float, 32>(input + col_base + 224);
                                acc += fq1 * in0; acc += fq2 * in1; acc += fq3 * in2; acc += fq4 * in3;
                            }
                        }
                        output_base[global_row] = detail::sum<float, float, 32>(acc);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q6k_soa_batched_perbatch_scattered_m error: %s\n", e.what());
        return -1;
    }
}

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch_scattered(
    const void* const* scales_ptrs, const void* const* values_ptrs,
    const float* input_base, float* output_base,
    int nrows, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        int total_rows     = n_batch * nrows;
        int blocks_per_row = ncols / QK8_0;
        constexpr int RPT = 4;
        int n_threads = (total_rows + RPT - 1) / RPT;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(n_threads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int tid = (int)idx[0];
                    int row_start = tid * RPT;
                    #pragma unroll
                    for (int r = 0; r < RPT; r++) {
                        int global_row = row_start + r;
                        if (global_row >= total_rows) break;
                        int batch     = global_row / nrows;
                        int local_row = global_row % nrows;

                        const sycl::half* sc_g = (const sycl::half*)scales_ptrs[batch];
                        const int8_t*     vl_g = (const int8_t*)values_ptrs[batch];

                        int row_blk_base = local_row * blocks_per_row;
                        const float* input = input_base + batch * ncols;

                        simd<float, 8> partial_sums(0.0f);
                        int acc_idx = 0;
                        #pragma unroll 1
                        for (int b = 0; b < blocks_per_row; b++) {
                            int blk = row_blk_base + b;
                            float d = (float)(sc_g[blk]);
                            simd<int8_t, 32> qs = block_load<int8_t, 32>(vl_g + blk * QK8_0, properties{alignment<1>});
                            simd<float, 32> in_v = block_load<float, 32>(input + b * QK8_0);
                            simd<float, 32> w_f = convert<float>(qs);
                            partial_sums[acc_idx] += d * detail::sum<float, float, 32>(w_f * in_v);
                            acc_idx = (acc_idx + 1) & 0x7;
                        }
                        output_base[global_row] = reduce<float>(partial_sums, std::plus<>());
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q8_0_soa_batched_perbatch_scattered error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q8_0_soa_batched_perbatch_scattered error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q8_0_soa_batched_perbatch_scattered unknown foreign exception\n");
        return -3;
    }
}

// Multi-M scattered Q8_0 down (SSD-offload).
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch_scattered_m(
    const void* const* scales_ptrs, const void* const* values_ptrs,
    const float* input_base, float* output_base,
    int nrows, int ncols, int n_batch, int m)
{
    try {
        auto& queue = get_queue();
        int blocks_per_row = ncols / QK8_0;
        constexpr int RPT = 4;
        int rows_per_tok = n_batch * nrows;
        int total_rows   = m * rows_per_tok;
        int n_threads    = (total_rows + RPT - 1) / RPT;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(n_threads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int tid = (int)idx[0];
                    int row_start = tid * RPT;
                    #pragma unroll
                    for (int r = 0; r < RPT; r++) {
                        int global_row = row_start + r;
                        if (global_row >= total_rows) break;
                        int tok       = global_row / rows_per_tok;
                        int within    = global_row % rows_per_tok;
                        int batch     = within / nrows;
                        int local_row = within % nrows;

                        int slot = tok * n_batch + batch;

                        const sycl::half* sc_g = (const sycl::half*)scales_ptrs[slot];
                        const int8_t*     vl_g = (const int8_t*)values_ptrs[slot];

                        int row_blk_base = local_row * blocks_per_row;
                        const float* input = input_base + (size_t)slot * ncols;

                        simd<float, 8> partial_sums(0.0f);
                        int acc_idx = 0;
                        #pragma unroll 1
                        for (int b = 0; b < blocks_per_row; b++) {
                            int blk = row_blk_base + b;
                            float d = (float)(sc_g[blk]);
                            simd<int8_t, 32> qs = block_load<int8_t, 32>(vl_g + blk * QK8_0, properties{alignment<1>});
                            simd<float, 32> in_v = block_load<float, 32>(input + b * QK8_0);
                            simd<float, 32> w_f = convert<float>(qs);
                            partial_sums[acc_idx] += d * detail::sum<float, float, 32>(w_f * in_v);
                            acc_idx = (acc_idx + 1) & 0x7;
                        }
                        output_base[global_row] = reduce<float>(partial_sums, std::plus<>());
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q8_0_soa_batched_perbatch_scattered_m error: %s\n", e.what());
        return -1;
    }
}

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_scattered(
    const void* const* d_ptrs,      const void* const* dmin_ptrs,
    const void* const* scales_ptrs, const void* const* qh_ptrs,
    const void* const* qs_ptrs,
    const float* input_base, float* output_base,
    int nrows, int ncols, int n_batch)
{
    try {
        auto& queue = get_queue();
        int blocks_per_row = ncols / QK_K;
        int total_rows = n_batch * nrows;
        constexpr int RPT = 32; // was 2
        int n_threads  = (total_rows + RPT - 1) / RPT;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(n_threads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int tid = (int)idx[0];
                    int row_start = tid * RPT;
                    // Hoist pointer resolution: all rows share the same
                    // batch when nrows >= RPT (always true for production).
                    int first_batch = row_start / nrows;
                    const sycl::half* d_g    = (const sycl::half*)d_ptrs[first_batch];
                    const sycl::half* dmin_g = (const sycl::half*)dmin_ptrs[first_batch];
                    const uint8_t*    sc_g   = (const uint8_t*)scales_ptrs[first_batch];
                    const uint8_t*    qh_g   = (const uint8_t*)qh_ptrs[first_batch];
                    const uint8_t*    qs_g   = (const uint8_t*)qs_ptrs[first_batch];
                    const float*      input  = input_base + first_batch * ncols;
                    #pragma unroll
                    for (int r = 0; r < RPT; r++) {
                        int global_row = row_start + r;
                        if (global_row >= total_rows) break;
                        int local_row = global_row % nrows;

                        int row_blk_base = local_row * blocks_per_row;
                        simd<float, 32> acc = 0.0f;

                        #pragma unroll 1
                        for (int b = 0; b < blocks_per_row; b++) {
                            int blk = row_blk_base + b;
                            int col_base = b * QK_K;
                            float d    = (float)(d_g[blk]);
                            float dmin = (float)(dmin_g[blk]);
                            float sc[8], mn[8];
                            decode_q4k_scales(sc_g + blk * 12, sc, mn);
                            const uint8_t* qh_p = qh_g + blk * 32;
                            const uint8_t* qs_p = qs_g + blk * 128;
                            simd<uint8_t, 32> qh_bytes = block_load<uint8_t, 32>(qh_p, properties{alignment<1>});

                            #pragma unroll
                            for (int chunk = 0; chunk < 4; chunk++) {
                                int is_lo = 2 * chunk, is_hi = 2 * chunk + 1;
                                float d_sc_lo = d * sc[is_lo], d_mn_lo = dmin * mn[is_lo];
                                float d_sc_hi = d * sc[is_hi], d_mn_hi = dmin * mn[is_hi];
                                simd<uint8_t, 32> packed = block_load<uint8_t, 32>(qs_p + chunk * 32, properties{alignment<1>});
                                simd<int32_t, 32> qh_lo_bit = (qh_bytes >> (chunk * 2))     & 0x01;
                                simd<int32_t, 32> qh_hi_bit = (qh_bytes >> (chunk * 2 + 1)) & 0x01;
                                simd<float, 32> lo_f = convert<float>(simd<int32_t, 32>(packed & 0x0F));
                                simd<float, 32> hi_f = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
                                simd<float, 32> qh_lo_f = convert<float>(qh_lo_bit) * 16.0f;
                                simd<float, 32> qh_hi_f = convert<float>(qh_hi_bit) * 16.0f;
                                simd<float, 32> lo = (lo_f + qh_lo_f) * d_sc_lo - d_mn_lo;
                                simd<float, 32> hi = (hi_f + qh_hi_f) * d_sc_hi - d_mn_hi;
                                simd<float, 32> in_lo = block_load<float, 32>(input + col_base + is_lo * 32);
                                simd<float, 32> in_hi = block_load<float, 32>(input + col_base + is_hi * 32);
                                acc += lo * in_lo; acc += hi * in_hi;
                            }
                        }
                        output_base[global_row] = detail::sum<float, float, 32>(acc);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k_soa_batched_perbatch_scattered error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k_soa_batched_perbatch_scattered error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k_soa_batched_perbatch_scattered unknown foreign exception\n");
        return -3;
    }
}

// Multi-M scattered Q5_K down (SSD-offload). Dequant logic identical to the
// single-token Q5_K scattered variant; only ptr-array indexing changes.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_scattered_m(
    const void* const* d_ptrs,      const void* const* dmin_ptrs,
    const void* const* scales_ptrs, const void* const* qh_ptrs,
    const void* const* qs_ptrs,
    const float* input_base, float* output_base,
    int nrows, int ncols, int n_batch, int m)
{
    try {
        auto& queue = get_queue();
        int blocks_per_row = ncols / QK_K;
        constexpr int RPT = 32; // was 2
        int rows_per_tok = n_batch * nrows;
        int total_rows   = m * rows_per_tok;
        int n_threads    = (total_rows + RPT - 1) / RPT;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(n_threads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    int tid = (int)idx[0];
                    int row_start = tid * RPT;
                    // Slot-cached pointer hoist: consecutive rows within
                    // the same (token, batch) slot share the same weight
                    // pointers — resolve once, reload only on slot change.
                    int prev_slot = -1;
                    const sycl::half* d_g = nullptr, *dmin_g = nullptr;
                    const uint8_t *sc_g = nullptr, *qh_g = nullptr, *qs_g = nullptr;
                    const float* input = nullptr;
                    #pragma unroll
                    for (int r = 0; r < RPT; r++) {
                        int global_row = row_start + r;
                        if (global_row >= total_rows) break;
                        int tok       = global_row / rows_per_tok;
                        int within    = global_row % rows_per_tok;
                        int batch     = within / nrows;
                        int local_row = within % nrows;

                        int slot = tok * n_batch + batch;
                        if (slot != prev_slot) {
                            prev_slot = slot;
                            d_g    = (const sycl::half*)d_ptrs[slot];
                            dmin_g = (const sycl::half*)dmin_ptrs[slot];
                            sc_g   = (const uint8_t*)scales_ptrs[slot];
                            qh_g   = (const uint8_t*)qh_ptrs[slot];
                            qs_g   = (const uint8_t*)qs_ptrs[slot];
                            input  = input_base + (size_t)slot * ncols;
                        }

                        // CPU-handled slot (planes nulled by the export, plan §C2):
                        // exact 0 row so weighted_accum adds +0; no weight/input read.
                        if (d_g == nullptr) { output_base[global_row] = 0.0f; continue; }

                        int row_blk_base = local_row * blocks_per_row;
                        simd<float, 32> acc = 0.0f;

                        #pragma unroll 1
                        for (int b = 0; b < blocks_per_row; b++) {
                            int blk = row_blk_base + b;
                            int col_base = b * QK_K;
                            float d    = (float)(d_g[blk]);
                            float dmin = (float)(dmin_g[blk]);
                            float sc[8], mn[8];
                            decode_q4k_scales(sc_g + blk * 12, sc, mn);
                            const uint8_t* qh_p = qh_g + blk * 32;
                            const uint8_t* qs_p = qs_g + blk * 128;
                            simd<uint8_t, 32> qh_bytes = block_load<uint8_t, 32>(qh_p, properties{alignment<1>});

                            #pragma unroll
                            for (int chunk = 0; chunk < 4; chunk++) {
                                int is_lo = 2 * chunk, is_hi = 2 * chunk + 1;
                                float d_sc_lo = d * sc[is_lo], d_mn_lo = dmin * mn[is_lo];
                                float d_sc_hi = d * sc[is_hi], d_mn_hi = dmin * mn[is_hi];
                                simd<uint8_t, 32> packed = block_load<uint8_t, 32>(qs_p + chunk * 32, properties{alignment<1>});
                                simd<int32_t, 32> qh_lo_bit = (qh_bytes >> (chunk * 2))     & 0x01;
                                simd<int32_t, 32> qh_hi_bit = (qh_bytes >> (chunk * 2 + 1)) & 0x01;
                                simd<float, 32> lo_f = convert<float>(simd<int32_t, 32>(packed & 0x0F));
                                simd<float, 32> hi_f = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
                                simd<float, 32> qh_lo_f = convert<float>(qh_lo_bit) * 16.0f;
                                simd<float, 32> qh_hi_f = convert<float>(qh_hi_bit) * 16.0f;
                                simd<float, 32> lo = (lo_f + qh_lo_f) * d_sc_lo - d_mn_lo;
                                simd<float, 32> hi = (hi_f + qh_hi_f) * d_sc_hi - d_mn_hi;
                                simd<float, 32> in_lo = block_load<float, 32>(input + col_base + is_lo * 32);
                                simd<float, 32> in_hi = block_load<float, 32>(input + col_base + is_hi * 32);
                                acc += lo * in_lo; acc += hi * in_hi;
                            }
                        }
                        output_base[global_row] = detail::sum<float, float, 32>(acc);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_q5k_soa_batched_perbatch_scattered_m error: %s\n", e.what());
        return -1;
    }
}

// ============================================================================
// bf16io scattered variants (SSD-offload gap #2 fix, secondary).
//
// Compute pattern is IDENTICAL to the existing validated kernels:
//   - Gate+up+swiglu math: same as `laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in`
//     (line ~634 above) — bf16 input upconverted via `esimd_q4k_dot_soa<bf16>`'s
//     `block_load<bf16, 32>` hardware auto-upcast (identical idiom, no new
//     rounding logic invented).
//   - Down-projection math: same as the `_batched_perbatch_scattered` f32
//     kernels immediately above (same dequant chunking / SIMD width per dtype).
// Only two things differ from those validated bodies, both mechanical:
//   1. Pointer resolution: per-expert pointer-array dereferencing
//      (`ptrs[batch]`) instead of `expert_indices[batch]`-based single-buffer
//      indexing — the same transformation already used for the f32 scattered
//      kernels above.
//   2. I/O dtype: input read via `block_load<bf16, N>` (hw auto-upcast to
//      f32, same idiom `esimd_q4k_dot_soa<bf16>` already uses) instead of
//      `block_load<float, N>`; output store uses the exact bf16-round idiom
//      already used by `esimd_dequant_matvec.cpp`'s `_bf16io` kernels:
//      `bfloat16 bv = static_cast<bfloat16>(result); out[n] = bit_cast<uint16_t>(bv);`
// Internal accumulation stays f32 throughout (only the final store rounds to
// bf16) — identical precision contract to the existing `_bf16io` kernels.
// ============================================================================






// ============================================================================
// Scattered per-expert weighted bf16-accumulate (SSD-offload gap #1 fix,
// primary/dominant divergence source).
//
// Uses baseline's exact rounding schedule from
// `laiath_moe_fused_int4` in element_wise_int4.cpp (lines ~3685-3709): each
// expert's f32 down-projection output is rounded to bf16 INDIVIDUALLY first,
// then the weighted sum-of-8-experts is accumulated in bf16 arithmetic
// (reading back the just-rounded bf16 value, multiplying by the f32 expert
// weight, and re-rounding the running sum to bf16 after each expert) —
// matching baseline's `bd16[i*hidden_size+j]` per-expert-round-then-bf16-accumulate
// loop byte-for-byte, rather than the SSD-offload path's prior behavior of
// summing all experts in exact f32 (`laiath_scaled_add`) and rounding only
// once at the end.
//
// Inputs: `expert_down_base` is n_batch contiguous f32 [hidden_size] slices
// (one per selected expert, SSD-offload's per-expert down-projection output).
// `expert_weights` is n_batch f32 top-k softmax weights (device pointer).
// `accum_bf16` is the SAME target baseline writes to — this kernel replaces
// the caller's zero-then-loop-of-laiath_scaled_add with a single dispatch
// that also owns the zero-init (baseline zeroes accum_bf16 before the loop;
// see `q.memset(accum_bf16, 0, ...)` at element_wise_int4.cpp:3404).
// ============================================================================
extern "C" LAIATH_API
int laiath_moe_scattered_weighted_accum_bf16(
    const float* expert_down_base,  // [n_batch, hidden_size] f32
    const float* expert_weights,    // [n_batch] f32
    uint16_t* accum_bf16,           // [hidden_size] bf16, zeroed by this call
    int hidden_size, int n_batch)
{
    try {
        auto& queue = get_queue();
        queue.memset(accum_bf16, 0, hidden_size * sizeof(uint16_t));

        constexpr int block = 256;
        int grid = (hidden_size + block - 1) / block * block;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int j = item.get_global_id(0);
                    if (j >= hidden_size) return;
                    float sum = 0.0f;
                    for (int i = 0; i < n_batch; i++) {
                        // Round this expert's f32 down-output to bf16
                        // individually (matches baseline's batch_down_bf16
                        // conversion step), THEN read it back as f32 for the
                        // weighted accumulate — same two-step rounding
                        // baseline performs, not a fused f32 multiply-add.
                        bf16 rounded = static_cast<bf16>(expert_down_base[i * hidden_size + j]);
                        float val = static_cast<float>(rounded);
                        sum += expert_weights[i] * val;
                    }
                    float prev = static_cast<float>(sycl::bit_cast<bf16>(accum_bf16[j]));
                    accum_bf16[j] = sycl::bit_cast<uint16_t>(
                        static_cast<bf16>(prev + sum));
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_scattered_weighted_accum_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_scattered_weighted_accum_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_scattered_weighted_accum_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Multi-M variant: scattered MoE weighted bf16-accumulate for ALL verify tokens
// in one launch. Output layout matches the existing _m pattern: flat [m, hidden_size]
// where gid / hidden_size = tok, gid % hidden_size = element.
// ============================================================================
extern "C" LAIATH_API
int laiath_moe_scattered_weighted_accum_bf16_m(
    const float* expert_down_base,  // [m * n_batch, hidden_size] f32
    const float* expert_weights,    // [m * n_batch] f32
    uint16_t* accum_bf16,           // [m * hidden_size] bf16, zeroed by this call
    int hidden_size, int n_batch, int m)
{
    try {
        auto& queue = get_queue();
        queue.memset(accum_bf16, 0, (size_t)m * hidden_size * sizeof(uint16_t));

        constexpr int block = 256;
        size_t total = (size_t)m * (size_t)hidden_size;
        size_t grid = (total + block - 1) / block * block;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    size_t gid = item.get_global_id(0);
                    if (gid >= total) return;
                    int t = (int)(gid / (size_t)hidden_size);
                    int j = (int)(gid % (size_t)hidden_size);
                    float sum = 0.0f;
                    for (int i = 0; i < n_batch; i++) {
                        bf16 rounded = static_cast<bf16>(expert_down_base[(t * n_batch + i) * hidden_size + j]);
                        float val = static_cast<float>(rounded);
                        sum += expert_weights[t * n_batch + i] * val;
                    }
                    accum_bf16[gid] = sycl::bit_cast<uint16_t>(static_cast<bf16>(sum));
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_scattered_weighted_accum_bf16_m error: %s\n", e.what());
        return -1;
    }
}

// ============================================================================
// K-quant AoS MoE kernels, templated on the ggml quant type (Q3_K = 11, Q4_K = 12).
//
// Why new entry points (and not a new parameter on the Q4_K symbols above):
//   * `laiath_esimd_moe_gate_up_swiglu_q4k_batched` and the `*_batched_perbatch`
//     kernels take ONE shared input row and no `m` / `n_experts`; they are called
//     by `laiath_moe_fused` (element_wise.cpp) with that ABI, so changing their
//     signature would ripple into that caller (outside this package's files).
//   * The routed-expert path of the minicpm5 forward needs: an `m`-token decode
//     batch with per-slot expert ids straight from the router (slot = t*n_used+j),
//     an expert-id bound guard, and the prefill chunked (eid, t0, nt) contract.
//   So the quant type became a TEMPLATE parameter of one shared block-dot / dequant
//   layer (`kq_*<DT>`), reusing `esimd_q4k_dot` for DT=12, and the new C entries
//   take `dtype` at run time. The Q4_K symbols above are unchanged.
//
// Q3_K block (ggml block_q3_K, 256 values, 110 bytes, GGUF layout, no repack):
//   hmask[32] | qs[64] | scales[12] (packed 6-bit, bias 32) | d (fp16, offset 108)
//   chunk c = 4h + j (h = 0..1, j = 0..3) covers elements 128h + 32j + l, l = 0..31:
//     q   = ((qs[32h + l] >> 2j) & 3) - (((hmask[l] >> c) & 1) ? 0 : 4)
//     s   = scale6[2c + (l >= 16)] - 32
//     w   = d * s * q
// AoS rows are 110 * (ncols/256) bytes (220 B for the K=512 down projection):
// no 16-B alignment, so loads use alignment<1> (gather lowering) and no 2D loads.
// ============================================================================
static constexpr int Q3K_BLOCK_BYTES = 110;
static_assert(Q3K_BLOCK_BYTES == 32 + 64 + 12 + 2, "block_q3_K size");

template<int DT>
static constexpr bool kq_supported_v = (DT == 11 || DT == 12);

template<int DT>
static constexpr int kq_block_bytes() {
    static_assert(kq_supported_v<DT>,
        "kq AoS MoE: unsupported ggml dtype (only Q3_K=11 and Q4_K=12)");
    return DT == 11 ? Q3K_BLOCK_BYTES : Q4K_BLOCK_BYTES;
}

// 16 signed scales of one Q3_K block (already minus 32), as float.
static inline void decode_q3k_scales(const uint8_t* sc12, float out[16]) {
    uint8_t b[12];
    #pragma unroll
    for (int i = 0; i < 12; i++) b[i] = sc12[i];
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int lo = (i < 8) ? (b[i] & 0x0F) : (b[i - 8] >> 4);
        int hi = (b[8 + (i & 3)] >> (2 * (i >> 2))) & 3;
        out[i] = (float)((lo | (hi << 4)) - 32);
    }
}

// Per-block decoded state; `load` once per block, `w32(c)` per 32-element chunk.
template<int DT> struct KqBlock;

template<> struct KqBlock<11> {
    float d;
    float sc[16];
    simd<uint8_t, 32> hm;
    simd<uint8_t, 32> q0, q1;
    inline void load(const uint8_t* blk) {
        hm = block_load<uint8_t, 32>(blk, properties{alignment<1>});
        q0 = block_load<uint8_t, 32>(blk + 32, properties{alignment<1>});
        q1 = block_load<uint8_t, 32>(blk + 64, properties{alignment<1>});
        decode_q3k_scales(blk + 96, sc);
        d = (float)(*(const sycl::half*)(blk + 108));
    }
    // Dequantized weights of elements [32c, 32c + 32).
    inline simd<float, 32> w32(int c) {
        const int h = c >> 2, j = c & 3;
        simd<int32_t, 32> qb = h ? simd<int32_t, 32>(q1) : simd<int32_t, 32>(q0);
        simd<int32_t, 32> lo = (qb >> (2 * j)) & 3;
        simd<int32_t, 32> hb = (simd<int32_t, 32>(hm) >> c) & 1;
        simd<float, 32> v = convert<float>(lo + (hb << 2) - 4);
        simd<float, 32> s;
        s.select<16, 1>(0)  = d * sc[2 * c];
        s.select<16, 1>(16) = d * sc[2 * c + 1];
        return v * s;
    }
};

template<> struct KqBlock<12> {
    float d, dmin;
    float sc[8], mn[8];
    simd<uint8_t, 128> qs;
    inline void load(const uint8_t* blk) {
        d = (float)(*(const sycl::half*)(blk));
        dmin = (float)(*(const sycl::half*)(blk + 2));
        decode_q4k_scales(blk + 4, sc, mn);
        qs = block_load<uint8_t, 128>(blk + 16, properties{alignment<1>});
    }
    inline simd<float, 32> w32(int c) {
        simd<int32_t, 32> p = simd<int32_t, 32>(qs.template select<32, 1>((c >> 1) * 32));
        simd<int32_t, 32> nib = (c & 1) ? simd<int32_t, 32>((p >> 4) & 0x0F)
                                        : simd<int32_t, 32>(p & 0x0F);
        return convert<float>(nib) * (d * sc[c]) - dmin * mn[c];
    }
};

// dot(dequant(block), input[col_base .. col_base + 256)).
template<int DT, typename InputT>
static inline float kq_block_dot(const uint8_t* blk, const InputT* input, int col_base) {
    static_assert(kq_supported_v<DT>,
        "kq AoS MoE: unsupported ggml dtype (only Q3_K=11 and Q4_K=12)");
    if constexpr (DT == 12) {
        return esimd_q4k_dot<InputT>(blk, input, col_base);   // existing Q4_K block dot
    } else {
        KqBlock<DT> kb;
        kb.load(blk);
        float sum = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; c++) {
            simd<float, 32> in = block_load<InputT, 32>(input + col_base + 32 * c);
            sum += reduce<float>(kb.w32(c) * in, std::plus<>());
        }
        return sum;
    }
}

template<int DT, typename InputT>
static inline float kq_row_dot(const uint8_t* row, const InputT* input, int blocks_per_row) {
    constexpr int BB = kq_block_bytes<DT>();
    float sum = 0.0f;
    for (int b = 0; b < blocks_per_row; b++)
        sum += kq_block_dot<DT, InputT>(row + (long long)b * BB, input, b * QK_K);
    return sum;
}

#ifdef LAIATH_KQ_NEGATIVE_CONTROL
// Negative control (never defined in a real build): a non-supported dtype
// (Q5_K = 13) must fail the static_assert above at instantiation.
float laiath_kq_negative_control(const uint8_t* b, const float* x) {
    return kq_row_dot<13, float>(b, x, 1);
}
#endif

#define LAIATH_KQ_CATCH(name)                                                    \
    catch (const sycl::exception& e) {                                         \
        std::fprintf(stderr, "[LAIATH] " name " error: %s\n", e.what());        \
        return -1;                                                             \
    } catch (const std::exception& e) {                                        \
        std::fprintf(stderr, "[LAIATH] " name " error: %s\n", e.what());        \
        return -2;                                                             \
    } catch (...) {                                                            \
        std::fprintf(stderr, "[LAIATH] " name " unknown foreign exception\n");  \
        return -3;                                                             \
    }

// ---- decode: fused gate + up + SwiGLU over m tokens x n_used experts -------
template<int DT>
static void submit_kq_aos_gate_up_swiglu_m(
    sycl::queue& q, const uint8_t* gate_base, const uint8_t* up_base,
    const int* expert_ids, long long gate_stride, long long up_stride, int n_experts,
    const float* input, float* output, int rows, int ncols, int n_used, int m)
{
    constexpr int BB = kq_block_bytes<DT>();
    const int bpr = ncols / QK_K;
    const long long row_bytes = (long long)bpr * BB;
    const size_t total = (size_t)m * n_used * rows;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
            const size_t gr = idx[0];
            const int slot = (int)(gr / rows);
            const int lr = (int)(gr % rows);
            const int t = slot / n_used;
            const int e = expert_ids[slot];
            if (e < 0 || e >= n_experts) { output[gr] = 0.0f; return; }
            const float* x = input + (size_t)t * ncols;
            const uint8_t* g = gate_base + (long long)e * gate_stride + lr * row_bytes;
            const uint8_t* u = up_base + (long long)e * up_stride + lr * row_bytes;
            const float gs = kq_row_dot<DT, float>(g, x, bpr);
            const float us = kq_row_dot<DT, float>(u, x, bpr);
            output[gr] = gs / (1.0f + sycl::exp(-gs)) * us;
        });
    });
}

// ---- decode: gate + up + SwiGLU, Q3_K fast path ------------------------------
// Same dequant as the down-proj fast path below (uint16 dequant, 2-bit field
// left in place, one fma per weight), but K = hidden is long (8 blocks / 880 B
// per row), so one work-item walks its R gate rows and R up rows in steps of KB
// blocks: per step it issues all 2R dword block loads (KB*110 B each, dword
// aligned since KB is even), then FMAs them against x (L1-hot, 256 floats per
// block). One reduce per gate/up row at the end; fixed order, no atomics, no
// SLM (run-to-run bit-identical). Out-of-range expert ids write 0.0f.
// Load N dwords (4-byte aligned source) into dst[dofs, dofs + N) as LSC block
// loads of <= 64 dwords.
template<int N, int M, int OFF = 0>
static inline void kq3_load_dw_at(simd<uint32_t, M>& dst, int dofs, const uint32_t* p) {
    if constexpr (OFF < N) {
        constexpr int REM = N - OFF;
        constexpr int C = REM >= 64 ? 64 : REM >= 32 ? 32 : REM >= 16 ? 16
                        : REM >= 8 ? 8 : REM >= 4 ? 4 : REM >= 2 ? 2 : 1;
        dst.template select<C, 1>(dofs + OFF) =
            block_load<uint32_t, C>(p + OFF, properties{alignment<4>});
        kq3_load_dw_at<N, M, OFF + C>(dst, dofs, p);
    }
}

// acc += dequant(Q3_K block at byte offset o of wd) * xb (the block's 256 inputs).
template<int M>
static inline void kq3_block_fma(simd<uint32_t, M>& wd, int o, simd<float, 256>& xb,
                                 simd<float, 32>& acc, simd<uint16_t, 16> shift4, simd<float, 16> jf) {
    auto wb = wd.template bit_cast_view<uint8_t>();
    auto wh = wd.template bit_cast_view<uint16_t>();
    simd<uint16_t, 32> hm = wb.template select<32, 1>(o);
    simd<uint16_t, 64> qs = wb.template select<64, 1>(o + 32);
    simd<uint16_t, 8> s8 = wb.template select<8, 1>(o + 96);
    simd<uint16_t, 4> s4 = wb.template select<4, 1>(o + 104);
    simd<uint16_t, 16> lo;
    lo.template select<8, 1>(0) = s8 & 15;
    lo.template select<8, 1>(8) = s8 >> 4;
    simd<uint16_t, 16> h4 = s4.template replicate<4>();
    simd<int16_t, 16> sc = simd<int16_t, 16>(lo | (((h4 >> shift4) & 3) << 4));
    const float d = (float)sycl::bit_cast<sycl::half>((uint16_t)wh[(o + 108) / 2]);
    simd<float, 16> dsc = (convert<float>(sc) - 32.0f) * d;
    simd<float, 16> se = dsc * jf;
    simd<float, 16> of = dsc * -4.0f;
    #pragma unroll
    for (int c = 0; c < 8; c++) {
        const int hh = c >> 2, j = c & 3;
        const int sh = j + 2 - 4 * hh;
        simd<uint16_t, 32> lq = qs.template select<32, 1>(32 * hh) & (uint16_t)(3u << (2 * j));
        simd<uint16_t, 32> hb = (sh >= 0 ? simd<uint16_t, 32>(hm << sh)
                                         : simd<uint16_t, 32>(hm >> (-sh)))
                                & (uint16_t)(1u << (2 * j + 2));
        simd<float, 32> tf = convert<float>(simd<uint16_t, 32>(lq | hb));
        simd<float, 32> wv;
        wv.template select<16, 1>(0) = tf.template select<16, 1>(0) * (float)se[2 * c] + (float)of[2 * c];
        wv.template select<16, 1>(16) = tf.template select<16, 1>(16) * (float)se[2 * c + 1] + (float)of[2 * c + 1];
        acc += wv * xb.template select<32, 1>(32 * c);
    }
}

// R output rows of one slot per work-item (each = one gate row + one up row),
// BPR Q3_K blocks per row, K walked in steps of KB blocks.
// Host contract (laiath_esimd_moe_gate_up_swiglu_kq_aos_m): ncols == BPR * 256,
// rows % R == 0, gate/up bases and strides 4-byte aligned, m * n_used * rows / R < 2^31.
template<int R, int BPR, int KB>
static void submit_q3k_gate_up_rows(
    sycl::queue& q, const uint8_t* gate_base, const uint8_t* up_base, const int* expert_ids,
    long long gate_stride, long long up_stride, int n_experts,
    const float* input, float* output, int rows, int n_used, int m)
{
    constexpr int BB = Q3K_BLOCK_BYTES;
    constexpr int ROWB = BPR * BB;
    static_assert(KB % 2 == 0 && BPR % KB == 0, "K step must be an even divisor of BPR");
    constexpr int NDW = KB * BB / 4;          // dwords per row per K step
    constexpr int NC = BPR * QK_K;
    const int gps = rows / R;
    const size_t total = (size_t)m * n_used * gps;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
            const int gi = (int)idx[0];
            const int slot = gi / gps;
            const int lr0 = (gi - slot * gps) * R;
            float* out = output + (size_t)slot * rows + lr0;
            const int e = expert_ids[slot];
            if (e < 0 || e >= n_experts) {
                block_store<float, R>(out, simd<float, R>(0.0f), properties{alignment<4>});
                return;
            }
            const float* xp = input + (size_t)(slot / n_used) * NC;
            const uint8_t* gp = gate_base + (long long)e * gate_stride + (long long)lr0 * ROWB;
            const uint8_t* up = up_base + (long long)e * up_stride + (long long)lr0 * ROWB;
            simd<uint16_t, 16> shift4;
            shift4.template select<4, 1>(0) = 0;
            shift4.template select<4, 1>(4) = 2;
            shift4.template select<4, 1>(8) = 4;
            shift4.template select<4, 1>(12) = 6;
            simd<float, 16> jf;
            #pragma unroll
            for (int g = 0; g < 16; g++) {
                const int j = (g >> 1) & 3;
                jf[g] = j == 0 ? 1.0f : j == 1 ? 0.25f : j == 2 ? 0.0625f : 0.015625f;
            }
            simd<float, 2 * R * 32> acc = 0.0f;      // [gate rows | up rows] x 32 lanes
            #pragma unroll
            for (int s = 0; s < BPR / KB; s++) {
                simd<uint32_t, 2 * R * NDW> wd;
                #pragma unroll
                for (int i = 0; i < R; i++) {
                    kq3_load_dw_at<NDW>(wd, i * NDW,
                        (const uint32_t*)(gp + i * ROWB + s * KB * BB));
                    kq3_load_dw_at<NDW>(wd, (R + i) * NDW,
                        (const uint32_t*)(up + i * ROWB + s * KB * BB));
                }
                #pragma unroll
                for (int b = 0; b < KB; b++) {
                    simd<float, 256> xb;
                    #pragma unroll
                    for (int k = 0; k < 4; k++)
                        xb.template select<64, 1>(64 * k) = block_load<float, 64>(
                            xp + (s * KB + b) * QK_K + 64 * k, properties{alignment<4>});
                    #pragma unroll
                    for (int i = 0; i < 2 * R; i++) {
                        simd<float, 32> a = acc.template select<32, 1>(32 * i);
                        kq3_block_fma(wd, i * NDW * 4 + b * BB, xb, a, shift4, jf);
                        acc.template select<32, 1>(32 * i) = a;
                    }
                }
            }
            simd<float, R> res;
            #pragma unroll
            for (int r = 0; r < R; r++) {
                const float gs = reduce<float>(simd<float, 32>(acc.template select<32, 1>(32 * r)), std::plus<>());
                const float us = reduce<float>(simd<float, 32>(acc.template select<32, 1>(32 * (R + r))), std::plus<>());
                res[r] = gs / (1.0f + sycl::exp(-gs)) * us;
            }
            block_store<float, R>(out, res, properties{alignment<4>});
        });
    });
}

// RS rows per work-item (kernel_optimizer node 1, ROWS_SEQ=8, strided row assignment):
// work-item tl of a slot walks rows tl, tl+gps, tl+2*gps, ... (gps = rows/RS) one after
// another; per-row load/FMA/reduce order is identical to submit_q3k_gate_up_rows<1,..>
// (bit-identical output, per-slot results independent of m). Host contract: rows % RS == 0.
template<int RS, int BPR, int KB>
static void submit_q3k_gate_up_seq(
    sycl::queue& q, const uint8_t* gate_base, const uint8_t* up_base, const int* expert_ids,
    long long gate_stride, long long up_stride, int n_experts,
    const float* input, float* output, int rows, int n_used, int m)
{
    constexpr int BB = Q3K_BLOCK_BYTES;
    constexpr int ROWB = BPR * BB;
    static_assert(KB % 2 == 0 && BPR % KB == 0, "K step must be an even divisor of BPR");
    constexpr int NDW = KB * BB / 4;
    constexpr int NC = BPR * QK_K;
    constexpr int STEPS = BPR / KB;
    const int gps = rows / RS;
    const size_t total = (size_t)m * n_used * gps;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
            const int gi = (int)idx[0];
            const int slot = gi / gps;
            const int tl = gi - slot * gps;
            float* outp = output + (size_t)slot * rows;
            const int e = expert_ids[slot];
            if (e < 0 || e >= n_experts) {
                #pragma unroll
                for (int r = 0; r < RS; r++) outp[tl + r * gps] = 0.0f;
                return;
            }
            const float* xp = input + (size_t)(slot / n_used) * NC;
            const uint8_t* gb = gate_base + (long long)e * gate_stride;
            const uint8_t* ub = up_base + (long long)e * up_stride;
            simd<uint16_t, 16> shift4;
            shift4.template select<4, 1>(0) = 0;
            shift4.template select<4, 1>(4) = 2;
            shift4.template select<4, 1>(8) = 4;
            shift4.template select<4, 1>(12) = 6;
            simd<float, 16> jf;
            #pragma unroll
            for (int g = 0; g < 16; g++) {
                const int j = (g >> 1) & 3;
                jf[g] = j == 0 ? 1.0f : j == 1 ? 0.25f : j == 2 ? 0.0625f : 0.015625f;
            }
            #pragma unroll
            for (int r = 0; r < RS; r++) {
                const int row = tl + r * gps;
                simd<float, 64> acc = 0.0f;       // [gate 32 lanes | up 32 lanes]
                #pragma unroll
                for (int s = 0; s < STEPS; s++) {
                    simd<uint32_t, 2 * NDW> wd;
                    const long long ro = (long long)row * ROWB + s * KB * BB;
                    kq3_load_dw_at<NDW>(wd, 0, (const uint32_t*)(gb + ro));
                    kq3_load_dw_at<NDW>(wd, NDW, (const uint32_t*)(ub + ro));
                    #pragma unroll
                    for (int b = 0; b < KB; b++) {
                        simd<float, 256> xb;
                        #pragma unroll
                        for (int k = 0; k < 4; k++)
                            xb.template select<64, 1>(64 * k) = block_load<float, 64>(
                                xp + (s * KB + b) * QK_K + 64 * k, properties{alignment<4>});
                        #pragma unroll
                        for (int i = 0; i < 2; i++) {
                            simd<float, 32> a = acc.template select<32, 1>(32 * i);
                            kq3_block_fma(wd, i * NDW * 4 + b * BB, xb, a, shift4, jf);
                            acc.template select<32, 1>(32 * i) = a;
                        }
                    }
                }
                const float gs = reduce<float>(simd<float, 32>(acc.template select<32, 1>(0)), std::plus<>());
                const float us = reduce<float>(simd<float, 32>(acc.template select<32, 1>(32)), std::plus<>());
                outp[row] = gs / (1.0f + sycl::exp(-gs)) * us;
            }
        });
    });
}

// ---------------------------------------------------------------------------
// Expert-leader decode-once fan-out (kernel_optimizer run mc5-q3k-gateup-seq-m4-t120-c1580,
// node 5 default config). One work-item per (slot, tl) as in submit_q3k_gate_up_seq, but
// only the *leader* of each group of up to KQ3_LDR_G slots routed to the same expert works:
// it loads each weight row step once and applies it to every slot's input row. Leader
// election is in registers from the expert_ids (rank = #earlier equal ids, leader iff
// rank % KQ3_LDR_G == 0, followers = next <=3 equal ids). Per-slot per-row arithmetic
// (K-block ascending order through kq3_block_fma, reduce<float>, swiglu) is identical to
// submit_q3k_gate_up_seq -> bit-identical output, per-slot result independent of m.
// Per-slot separate accumulators are required: one fused simd<float,64*F> acc made IGC
// contract mul+add for follower slots (not bit-identical).
// ---------------------------------------------------------------------------
static constexpr int KQ3_LDR_G = 4;    // max slots per leader
static constexpr int KQ3_LDR_WGS = 16; // explicit nd_range local size

template<int F, int RS, int BPR, int KB>
static inline void q3k_leader_body(const uint8_t* gb, const uint8_t* ub, const float* const* xps,
                                   float* const* outs, int tl, int gps)
{
    constexpr int BB = Q3K_BLOCK_BYTES;
    constexpr int ROWB = BPR * BB;
    constexpr int NDW = KB * BB / 4;
    constexpr int STEPS = BPR / KB;
    simd<uint16_t, 16> shift4;
    shift4.template select<4, 1>(0) = 0;
    shift4.template select<4, 1>(4) = 2;
    shift4.template select<4, 1>(8) = 4;
    shift4.template select<4, 1>(12) = 6;
    simd<float, 16> jf;
    #pragma unroll
    for (int g = 0; g < 16; g++) {
        const int j = (g >> 1) & 3;
        jf[g] = j == 0 ? 1.0f : j == 1 ? 0.25f : j == 2 ? 0.0625f : 0.015625f;
    }
    #pragma unroll
    for (int r = 0; r < RS; r++) {
        const int row = tl + r * gps;
        simd<float, 64> accs[F];
        #pragma unroll
        for (int f = 0; f < F; f++) accs[f] = 0.0f;
        #pragma unroll
        for (int s = 0; s < STEPS; s++) {
            simd<uint32_t, 2 * NDW> wd;
            const long long ro = (long long)row * ROWB + s * KB * BB;
            kq3_load_dw_at<NDW>(wd, 0, (const uint32_t*)(gb + ro));
            kq3_load_dw_at<NDW>(wd, NDW, (const uint32_t*)(ub + ro));
            #pragma unroll
            for (int b = 0; b < KB; b++) {
                #pragma unroll
                for (int f = 0; f < F; f++) {
                    simd<float, 256> xb;
                    #pragma unroll
                    for (int k = 0; k < 4; k++)
                        xb.template select<64, 1>(64 * k) = block_load<float, 64>(
                            xps[f] + (s * KB + b) * QK_K + 64 * k, properties{alignment<4>});
                    #pragma unroll
                    for (int i = 0; i < 2; i++) {
                        simd<float, 32> a = accs[f].template select<32, 1>(32 * i);
                        kq3_block_fma(wd, i * NDW * 4 + b * BB, xb, a, shift4, jf);
                        accs[f].template select<32, 1>(32 * i) = a;
                    }
                }
            }
        }
        #pragma unroll
        for (int f = 0; f < F; f++) {
            const float gs = reduce<float>(simd<float, 32>(accs[f].template select<32, 1>(0)), std::plus<>());
            const float us = reduce<float>(simd<float, 32>(accs[f].template select<32, 1>(32)), std::plus<>());
            outs[f][row] = gs / (1.0f + sycl::exp(-gs)) * us;
        }
    }
}

// NSP = padded slot count (16/32/64). Host contract: m * n_used <= NSP, rows % RS == 0.
template<int NSP, int RS, int BPR, int KB>
static void submit_q3k_gate_up_leader(
    sycl::queue& q, const uint8_t* gate_base, const uint8_t* up_base, const int* expert_ids,
    long long gate_stride, long long up_stride, int n_experts,
    const float* input, float* output, int rows, int n_used, int m)
{
    constexpr int NC = BPR * QK_K;
    const int gps = rows / RS;
    const int nslots = m * n_used;
    const size_t total = (size_t)nslots * gps;
    q.submit([&](sycl::handler& h) {
        constexpr size_t WGS = KQ3_LDR_WGS;
        const size_t gtotal = (total + WGS - 1) / WGS * WGS;
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(gtotal), sycl::range<1>(WGS)), [=](sycl::nd_item<1> idx) SYCL_ESIMD_KERNEL {
            const int gi = (int)idx.get_global_id(0);
            if (gi >= (int)total) return;
            const int slot = gi / gps;
            const int tl = gi - slot * gps;
            const int e = expert_ids[slot];
            if (e < 0 || e >= n_experts) {
                float* outp = output + (size_t)slot * rows;
                #pragma unroll
                for (int r = 0; r < RS; r++) outp[tl + r * gps] = 0.0f;
                return;
            }
            simd<int, NSP> iv(0, 1);
            simd<uint32_t, NSP> offs = simd<uint32_t, NSP>(0, 4);
            simd_mask<NSP> valid = iv < nslots;
            simd<int, NSP> ids = gather<int, NSP>(expert_ids, offs, valid, simd<int, NSP>(-1));
            simd_mask<NSP> eq = ids == e;
            simd<int, NSP> one = 1;
            simd<int, NSP> zero = 0;
            simd<int, NSP> m01 = merge(one, zero, eq & (iv < slot));
            const int rank = reduce<int>(m01, std::plus<>());
            if (rank % KQ3_LDR_G) return;
            constexpr int BIG = 1 << 20;
            simd<int, NSP> big = BIG;
            simd<int, NSP> key = merge(iv, big, eq & (iv > slot));
            const int j1 = hmin<int>(key);
            key.merge(big, key == j1);
            const int j2 = hmin<int>(key);
            key.merge(big, key == j2);
            const int j3 = hmin<int>(key);
            const int F = 1 + (j1 < BIG) + (j2 < BIG) + (j3 < BIG);
            const int sl[4] = {slot, j1, j2, j3};
            const uint8_t* gb = gate_base + (long long)e * gate_stride;
            const uint8_t* ub = up_base + (long long)e * up_stride;
            const float* xps[4];
            float* outs[4];
            #pragma unroll
            for (int f = 0; f < 4; f++) {
                const int sf = f < F ? sl[f] : slot;
                xps[f] = input + (size_t)(sf / n_used) * NC;
                outs[f] = output + (size_t)sf * rows;
            }
            if (F == 1)      q3k_leader_body<1, RS, BPR, KB>(gb, ub, xps, outs, tl, gps);
            else if (F == 2) q3k_leader_body<2, RS, BPR, KB>(gb, ub, xps, outs, tl, gps);
            else if (F == 3) q3k_leader_body<3, RS, BPR, KB>(gb, ub, xps, outs, tl, gps);
            else             q3k_leader_body<4, RS, BPR, KB>(gb, ub, xps, outs, tl, gps);
        });
    });
}

// Fast-path shape: 1 row per work-item, K steps of 2 blocks (220 B per row per
// step). Measured cold on Arc B390, production shape (rows 512, ncols 2048,
// 16 experts, real blk.3 weights, 14.4 MB/call): old 257.6 us; R1K2 140.1,
// R1K4 142.2, R2K2 144.4, R2K4 148.7, R1K8 158.6, R4K2 159.2, R2K8 168.5 us.
static constexpr int KQ3_GU_R = 1;
static constexpr int KQ3_GU_KB = 2;
static constexpr int KQ3_GU_RS = 8;   // rows walked sequentially per work-item (node 1)
static constexpr int KQ3_LDR_RS = 4;  // rows per work-item of the leader fan-out kernel

/// Routed-expert decode gate+up+SwiGLU, AoS K-quant (dtype 11 Q3_K or 12 Q4_K).
///   expert_ids : device i32 [m * n_used]   (slot = t * n_used + j, router order)
///   gate/up    : expert e row r at base + e * stride + r * (ncols/256) * block_bytes
///   input      : f32 [m, ncols]            output : f32 [m * n_used, rows]
/// An expert id outside [0, n_experts) writes 0 for its slot.
extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_swiglu_kq_aos_m(
    const void* gate_base, const void* up_base, const int* expert_ids,
    long long gate_stride, long long up_stride, int n_experts,
    const float* input, float* output,
    int rows_per_batch, int ncols, int n_used, int m, int dtype)
{
    if (m <= 0 || n_used <= 0 || rows_per_batch <= 0) return 0;
    if (ncols <= 0 || (ncols % QK_K) != 0) return -4;
    try {
        auto& q = get_queue();
        auto g = (const uint8_t*)gate_base; auto u = (const uint8_t*)up_base;
        switch (dtype) {
        case 11:
            if (ncols == 8 * QK_K && (rows_per_batch % KQ3_GU_R) == 0
                && (((uintptr_t)g | (uintptr_t)u | (uintptr_t)gate_stride | (uintptr_t)up_stride) & 3) == 0
                && (long long)m * n_used * (rows_per_batch / KQ3_GU_R) < 0x7FFFFFFFLL) {
                if ((rows_per_batch % KQ3_LDR_RS) == 0 && (long long)m * n_used <= 64) {
                    const int ns = m * n_used;
                    if (ns <= 16)
                        submit_q3k_gate_up_leader<16, KQ3_LDR_RS, 8, KQ3_GU_KB>(q, g, u, expert_ids, gate_stride,
                             up_stride, n_experts, input, output, rows_per_batch, n_used, m);
                    else if (ns <= 32)
                        submit_q3k_gate_up_leader<32, KQ3_LDR_RS, 8, KQ3_GU_KB>(q, g, u, expert_ids, gate_stride,
                             up_stride, n_experts, input, output, rows_per_batch, n_used, m);
                    else
                        submit_q3k_gate_up_leader<64, KQ3_LDR_RS, 8, KQ3_GU_KB>(q, g, u, expert_ids, gate_stride,
                             up_stride, n_experts, input, output, rows_per_batch, n_used, m);
                    return 0;
                }
                if ((rows_per_batch % KQ3_GU_RS) == 0) {
                    submit_q3k_gate_up_seq<KQ3_GU_RS, 8, KQ3_GU_KB>(q, g, u, expert_ids, gate_stride,
                         up_stride, n_experts, input, output, rows_per_batch, n_used, m);
                    return 0;
                }
                submit_q3k_gate_up_rows<KQ3_GU_R, 8, KQ3_GU_KB>(q, g, u, expert_ids, gate_stride,
                     up_stride, n_experts, input, output, rows_per_batch, n_used, m);
                return 0;
            }
            submit_kq_aos_gate_up_swiglu_m<11>(q, g, u, expert_ids, gate_stride, up_stride,
                     n_experts, input, output, rows_per_batch, ncols, n_used, m); return 0;
        case 12: submit_kq_aos_gate_up_swiglu_m<12>(q, g, u, expert_ids, gate_stride, up_stride,
                     n_experts, input, output, rows_per_batch, ncols, n_used, m); return 0;
        default: return -4;
        }
    } LAIATH_KQ_CATCH("kq_aos gate_up_swiglu_m")
}

// ---- decode: down projection, one input row per slot ------------------------
template<int DT>
static void submit_kq_aos_perbatch(
    sycl::queue& q, const uint8_t* w_base, const int* expert_ids, long long stride, int n_experts,
    const float* input, float* output, int nrows, int ncols, int n_batch)
{
    constexpr int BB = kq_block_bytes<DT>();
    const int bpr = ncols / QK_K;
    const long long row_bytes = (long long)bpr * BB;
    const size_t total = (size_t)n_batch * nrows;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
            const size_t gr = idx[0];
            const int slot = (int)(gr / nrows);
            const int lr = (int)(gr % nrows);
            const int e = expert_ids[slot];
            if (e < 0 || e >= n_experts) { output[gr] = 0.0f; return; }
            const uint8_t* w = w_base + (long long)e * stride + lr * row_bytes;
            output[gr] = kq_row_dot<DT, float>(w, input + (size_t)slot * ncols, bpr);
        });
    });
}

// ---- decode: down projection, Q3_K fast path (R rows per work-item) ---------
// The per-row kernel above is ALU/issue bound (int32 dequant + 8 reduces per
// block, 6 narrow loads per row). Here one work-item streams R consecutive rows
// of one slot (R*BPR*110 contiguous bytes as dword block loads), keeps the slot's
// activation row in registers, and dequantizes in uint16 with the 2-bit field
// left in place: t = (lo + 4*hb) << 2j, so w = t * (d*sc*4^-j) - 4*d*sc
// (one fma), then acc += w * x. One horizontal reduce per row; fixed order, no
// atomics (run-to-run bit-identical). Out-of-range expert ids write 0.0f.
// Load N dwords (4-byte aligned source) as LSC block loads of <= 64 dwords.
template<int N, int OFF = 0>
static inline void kq3_load_dw(simd<uint32_t, N>& dst, const uint32_t* p) {
    if constexpr (OFF < N) {
        constexpr int REM = N - OFF;
        constexpr int C = REM >= 64 ? 64 : REM >= 32 ? 32 : REM >= 16 ? 16
                        : REM >= 8 ? 8 : REM >= 4 ? 4 : REM >= 2 ? 2 : 1;
        dst.template select<C, 1>(OFF) =
            block_load<uint32_t, C>(p + OFF, properties{alignment<4>});
        kq3_load_dw<N, OFF + C>(dst, p);
    }
}

// R consecutive rows of one slot per work-item; BPR Q3_K blocks per row.
// Host contract (laiath_esimd_dequant_matvec_kq_aos_batched_perbatch): nrows % R == 0,
// weight base and stride 4-byte aligned, n_batch * nrows / R < 2^31.
template<int R, int BPR>
static void submit_q3k_perbatch_rows(
    sycl::queue& q, const uint8_t* w_base, const int* expert_ids, long long stride, int n_experts,
    const float* input, float* output, int nrows, int n_batch)
{
    constexpr int BB = Q3K_BLOCK_BYTES;
    constexpr int ROWB = BPR * BB;
    static_assert((R * ROWB) % 4 == 0, "R rows must span whole dwords");
    constexpr int NDW = R * ROWB / 4;
    constexpr int NC = BPR * 256;
    const int gps = nrows / R;
    const size_t total = (size_t)n_batch * gps;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
            const int gi = (int)idx[0];
            const int slot = gi / gps;
            const int lr0 = (gi - slot * gps) * R;
            float* out = output + (size_t)slot * nrows + lr0;
            const int e = expert_ids[slot];
            if (e < 0 || e >= n_experts) {
                block_store<float, R>(out, simd<float, R>(0.0f), properties{alignment<4>});
                return;
            }
            simd<uint32_t, NDW> wd;
            kq3_load_dw<NDW>(wd, (const uint32_t*)(w_base + (long long)e * stride
                                                  + (long long)lr0 * ROWB));
            simd<float, NC> x;
            const float* xp = input + (size_t)slot * NC;
            #pragma unroll
            for (int i = 0; i < NC / 64; i++)
                x.template select<64, 1>(64 * i) =
                    block_load<float, 64>(xp + 64 * i, properties{alignment<4>});
            auto wb = wd.template bit_cast_view<uint8_t>();
            auto wh = wd.template bit_cast_view<uint16_t>();
            simd<uint16_t, 16> shift4;
            shift4.template select<4, 1>(0) = 0;
            shift4.template select<4, 1>(4) = 2;
            shift4.template select<4, 1>(8) = 4;
            shift4.template select<4, 1>(12) = 6;
            simd<float, 16> jf;
            #pragma unroll
            for (int g = 0; g < 16; g++) {
                const int j = (g >> 1) & 3;
                jf[g] = j == 0 ? 1.0f : j == 1 ? 0.25f : j == 2 ? 0.0625f : 0.015625f;
            }
            simd<float, R> res;
            #pragma unroll
            for (int r = 0; r < R; r++) {
                simd<float, 32> acc = 0.0f;
                #pragma unroll
                for (int b = 0; b < BPR; b++) {
                    const int o = (r * BPR + b) * BB;
                    simd<uint16_t, 32> hm = wb.template select<32, 1>(o);
                    simd<uint16_t, 64> qs = wb.template select<64, 1>(o + 32);
                    simd<uint16_t, 8> s8 = wb.template select<8, 1>(o + 96);
                    simd<uint16_t, 4> s4 = wb.template select<4, 1>(o + 104);
                    simd<uint16_t, 16> lo;
                    lo.template select<8, 1>(0) = s8 & 15;
                    lo.template select<8, 1>(8) = s8 >> 4;
                    simd<uint16_t, 16> h4 = s4.template replicate<4>();
                    simd<int16_t, 16> sc = simd<int16_t, 16>(lo | (((h4 >> shift4) & 3) << 4));
                    const float d = (float)sycl::bit_cast<sycl::half>((uint16_t)wh[(o + 108) / 2]);
                    simd<float, 16> dsc = (convert<float>(sc) - 32.0f) * d;
                    simd<float, 16> se = dsc * jf;
                    simd<float, 16> of = dsc * -4.0f;
                    #pragma unroll
                    for (int c = 0; c < 8; c++) {
                        const int hh = c >> 2, j = c & 3;
                        const int sh = j + 2 - 4 * hh;
                        simd<uint16_t, 32> lq = qs.template select<32, 1>(32 * hh)
                                                & (uint16_t)(3u << (2 * j));
                        simd<uint16_t, 32> hb = (sh >= 0 ? simd<uint16_t, 32>(hm << sh)
                                                         : simd<uint16_t, 32>(hm >> (-sh)))
                                                & (uint16_t)(1u << (2 * j + 2));
                        simd<float, 32> tf = convert<float>(simd<uint16_t, 32>(lq | hb));
                        simd<float, 32> wv;
                        wv.template select<16, 1>(0) = tf.template select<16, 1>(0) * (float)se[2 * c] + (float)of[2 * c];
                        wv.template select<16, 1>(16) = tf.template select<16, 1>(16) * (float)se[2 * c + 1] + (float)of[2 * c + 1];
                        acc += wv * x.template select<32, 1>(256 * b + 32 * c);
                    }
                }
                res[r] = reduce<float>(acc, std::plus<>());
            }
            block_store<float, R>(out, res, properties{alignment<4>});
        });
    });
}

// Q3_K down projection, expert-grouped decode-once leader fan-out (kernel_optimizer run
// mc5-q3k-down-perbatch-m4-t142 node 9). Slots routed to one expert share each weight pass;
// per-(slot,row) arithmetic order is the per-slot kernel's, so output is bit-identical.
#ifndef KQ3PB_RS
#define KQ3PB_RS 2
#endif
#ifndef KQ3PB_FG
#define KQ3PB_FG 3   // max slots fanned out per weight pass
#endif
#ifndef KQ3PB_WGS
#define KQ3PB_WGS 4
#endif
#ifndef KQ3PB_NG
#define KQ3PB_NG 32
#endif
#ifndef KQ3PB_WCOAL
#define KQ3PB_WCOAL 1   // 0 = node 5 piecewise 440 B loads; 1 = one 512 B uint64x64 over-read; 2 = two 256 B uint32x64
#endif
#ifndef KQ3PB_XC
#define KQ3PB_XC 4      // x chunks (32 f32) per block_load per slot
#endif
#ifndef KQ3PB_XR_MAX
#define KQ3PB_XR_MAX 2  // highest routed-slot count (F) whose x rows are register-resident (0 = node 7 control)
#endif

// One leader work-item: RS contiguous Q3_K rows (loaded once) fanned out to F slots that
// share the expert. Per (slot,row) the arithmetic is byte-for-byte the baseline's:
// acc(32) += wv * x, blocks b=0..BPR-1, chunks c=0..7 ascending, then one reduce.
template<int F, int RS, int BPR, int WN, int WOFF, bool XRES>
static inline void q3k_kq3pb_body(simd<uint32_t, WN>& wd, const float* const* xps,
                               simd<float, BPR * 256>* xr, float* const* outs, int lr0)
{
    constexpr int BB = Q3K_BLOCK_BYTES;
    auto wb = wd.template bit_cast_view<uint8_t>();
    auto wh = wd.template bit_cast_view<uint16_t>();
    simd<uint16_t, 16> shift4;
    shift4.template select<4, 1>(0) = 0;
    shift4.template select<4, 1>(4) = 2;
    shift4.template select<4, 1>(8) = 4;
    shift4.template select<4, 1>(12) = 6;
    simd<float, 32> acc[F][RS];
    #pragma unroll
    for (int f = 0; f < F; f++)
        #pragma unroll
        for (int r = 0; r < RS; r++) acc[f][r] = 0.0f;
    #pragma unroll
    for (int b = 0; b < BPR; b++) {
        // Per (row, block): dsc[g] = (sc[g]-32)*d (g = 16-element scale groups), and the
        // 3-bit weight code v = lo2 | hbit<<2 of every chunk, decoded in u8 lanes: one u8
        // vector per j carries chunk j (lanes 0..31) and chunk 4+j (lanes 32..63).
        // tf*se of the baseline = (v*4^j)*(dsc*4^-j) = v*dsc exactly (power-of-4 scaling).
        simd<float, 16> dsc[RS], of[RS];
        simd<uint8_t, 64> v[RS][4];
        #pragma unroll
        for (int r = 0; r < RS; r++) {
            const int o = (r * BPR + b) * BB + WOFF;
            simd<uint16_t, 8> s8 = wb.template select<8, 1>(o + 96);
            simd<uint16_t, 4> s4 = wb.template select<4, 1>(o + 104);
            simd<uint16_t, 16> lo;
            lo.template select<8, 1>(0) = s8 & 15;
            lo.template select<8, 1>(8) = s8 >> 4;
            simd<uint16_t, 16> h4 = s4.template replicate<4>();
            simd<int16_t, 16> sc = simd<int16_t, 16>(lo | (((h4 >> shift4) & 3) << 4));
            const float d = (float)sycl::bit_cast<sycl::half>((uint16_t)wh[(o + 108) / 2]);
            dsc[r] = (convert<float>(sc) - 32.0f) * d;
            of[r] = dsc[r] * -4.0f;
            simd<uint8_t, 32> hm = wb.template select<32, 1>(o);
            simd<uint8_t, 64> qs = wb.template select<64, 1>(o + 32);
            simd<uint8_t, 64> X;
            X.template select<32, 1>(0) = hm;
            X.template select<32, 1>(32) = hm >> 4;
            v[r][0] = (qs & 3) | ((X << 2) & 4);
            v[r][1] = ((qs >> 2) & 3) | ((X << 1) & 4);
            v[r][2] = ((qs >> 4) & 3) | (X & 4);
            v[r][3] = ((qs >> 6) & 3) | ((X >> 1) & 4);
        }
        #pragma unroll
        for (int sc = 0; sc < 8 / KQ3PB_XC; sc++) {
            simd<float, 32 * KQ3PB_XC> xv[F];
            #pragma unroll
            for (int f = 0; f < F; f++) {
                if constexpr (XRES)
                    xv[f] = xr[f].template select<32 * KQ3PB_XC, 1>(256 * b + 32 * KQ3PB_XC * sc);
                else if constexpr (KQ3PB_XC == 1)
                    xv[f] = block_load<float, 32>(xps[f] + 256 * b + 32 * sc, properties{alignment<4>});
                else
                    xv[f] = block_load<float, 32 * KQ3PB_XC>(xps[f] + 256 * b + 32 * KQ3PB_XC * sc, properties{alignment<16>});
            }
            #pragma unroll
            for (int ci = 0; ci < KQ3PB_XC; ci++) {
                const int c = sc * KQ3PB_XC + ci;
                #pragma unroll
                for (int r = 0; r < RS; r++) {
                    simd<uint8_t, 32> vc = v[r][c & 3].template select<32, 1>((c >> 2) * 32);
                    simd<float, 32> tf = convert<float>(vc);
                    simd<float, 32> wv;
                    wv.template select<16, 1>(0) = tf.template select<16, 1>(0) * (float)dsc[r][2 * c] + (float)of[r][2 * c];
                    wv.template select<16, 1>(16) = tf.template select<16, 1>(16) * (float)dsc[r][2 * c + 1] + (float)of[r][2 * c + 1];
                    #pragma unroll
                    for (int f = 0; f < F; f++) acc[f][r] += wv * xv[f].template select<32, 1>(32 * ci);
                }
            }
        }
    }
    #pragma unroll
    for (int f = 0; f < F; f++) {
        simd<float, RS> res;
        #pragma unroll
        for (int r = 0; r < RS; r++) res[r] = reduce<float>(acc[f][r], std::plus<>());
        block_store<float, RS>(outs[f] + lr0, res, properties{alignment<4>});
    }
}

// Group g of a thread starts at byte g*RS*ROWB of wrow. WCOAL>=1: load the group as one 512 B window
// (over-reading into the next group's head); the thread's LAST group loads the 512 B window that
// ENDS at the group end (never past the expert slab) and the body reads it at byte offset WOFF.
constexpr int KQ3PB_WN = (KQ3PB_WCOAL == 0) ? 110 : 128;
template<int RS, int BPR, int NG, int GI>
static inline void kq3pb_load_group(simd<uint32_t, KQ3PB_WN>& wd, const uint8_t* wrow)
{
    constexpr int GB = RS * BPR * Q3K_BLOCK_BYTES;       // 440
    if constexpr (KQ3PB_WCOAL == 0) {
        kq3_load_dw<GB / 4>(wd, (const uint32_t*)(wrow + (size_t)GI * GB));
    } else {
        constexpr int START = (GI == NG - 1) ? ((GI + 1) * GB - 512) : GI * GB;
        const uint8_t* p = wrow + START;
        if constexpr (KQ3PB_WCOAL == 1) {
            simd<uint64_t, 64> t = block_load<uint64_t, 64>((const uint64_t*)p, properties{alignment<8>});
            wd = t.template bit_cast_view<uint32_t>();
        } else {
            wd.template select<64, 1>(0) = block_load<uint32_t, 64>((const uint32_t*)p, properties{alignment<4>});
            wd.template select<64, 1>(64) = block_load<uint32_t, 64>((const uint32_t*)(p + 256), properties{alignment<4>});
        }
    }
}

template<int F, int RS, int NG, int BPR, int GI, bool XRES>
static inline void kq3pb_step(simd<uint32_t, KQ3PB_WN> (&wd)[2], const uint8_t* wrow, const float* const* xps,
                           simd<float, BPR * 256>* xr, float* const* outs, int lr0)
{
    if constexpr (GI + 1 < NG) kq3pb_load_group<RS, BPR, NG, GI + 1>(wd[(GI + 1) & 1], wrow);
    constexpr int WOFF = (KQ3PB_WCOAL != 0 && GI == NG - 1) ? (512 - RS * BPR * Q3K_BLOCK_BYTES) : 0;
    q3k_kq3pb_body<F, RS, BPR, KQ3PB_WN, WOFF, XRES>(wd[GI & 1], xps, xr, outs, lr0 + GI * RS);
}

template<int F, int RS, int NG, int BPR, bool XRES, int... GIs>
static inline void kq3pb_steps(simd<uint32_t, KQ3PB_WN> (&wd)[2], const uint8_t* wrow, const float* const* xps,
                            simd<float, BPR * 256>* xr, float* const* outs, int lr0, std::integer_sequence<int, GIs...>)
{
    (kq3pb_step<F, RS, NG, BPR, GIs, XRES>(wd, wrow, xps, xr, outs, lr0), ...);
}

template<int F, int RS, int NG, int BPR>
static inline void q3k_kq3pb_pipe(const uint8_t* wrow, const float* const* xps, float* const* outs, int lr0)
{
    simd<uint32_t, KQ3PB_WN> wd[2];
    kq3pb_load_group<RS, BPR, NG, 0>(wd[0], wrow);
    constexpr int NC = BPR * 256;
    constexpr bool XRES = (F <= KQ3PB_XR_MAX);
    simd<float, NC> xr[XRES ? F : 1];
    if constexpr (XRES) {
        #pragma unroll
        for (int f = 0; f < F; f++)
            #pragma unroll
            for (int i = 0; i < NC / 128; i++)
                xr[f].template select<128, 1>(128 * i) =
                    block_load<float, 128>(xps[f] + 128 * i, properties{alignment<16>});
    }
    kq3pb_steps<F, RS, NG, BPR, XRES>(wd, wrow, xps, xr, outs, lr0, std::make_integer_sequence<int, NG>{});
}

template<int S, int N>
static inline void kq3pb_scan_step(simd<int16_t, N>& c) {
    simd<int16_t, N> t = c;
    c.template select<N - S, 1>(S) += t.template select<N - S, 1>(0);
}
// NSP = padded slot count (32/64). Host contract: 16 < n_batch <= NSP, nrows % (RS*NG) == 0,
// weight base/stride 4-byte aligned.
// Unit = first-occurrence slot of a valid expert id, or any invalid-id slot (zero-fill).
// Thread gi -> (unit rank k = gi / cpu, row chunk = gi % cpu); k >= n_units exits.
template<int NSP, int RS, int NG, int BPR>
static void submit_q3k_perbatch_leader(
    sycl::queue& q, const uint8_t* w_base, const int* expert_ids, long long stride, int n_experts,
    const float* input, float* output, int nrows, int n_batch)
{
    constexpr int ROWB = BPR * Q3K_BLOCK_BYTES;
    constexpr int NC = BPR * 256;
    constexpr int RPT = RS * NG;                 // rows per thread
    const int cpu = nrows / RPT;                 // threads per unit
    const size_t total = (size_t)n_batch * cpu;
    q.submit([&](sycl::handler& h) {
        constexpr size_t WGS = KQ3PB_WGS;
        const size_t gtotal = (total + WGS - 1) / WGS * WGS;
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(gtotal), sycl::range<1>(WGS)), [=](sycl::nd_item<1> idx) SYCL_ESIMD_KERNEL {
            typedef int16_t T;
            const int gi = (int)idx.get_global_id(0);
            if (gi >= (int)total) return;
            const int k = gi / cpu;
            const int lr0 = (gi - k * cpu) * RPT;
            simd<T, NSP> iv(0, 1);
            simd<uint32_t, NSP> offs = simd<uint32_t, NSP>(0, 4);
            simd_mask<NSP> vlane = iv < (T)n_batch;
            simd<int, NSP> ids32 = gather<int, NSP>(expert_ids, offs, vlane, simd<int, NSP>(-1));
            simd_mask<NSP> bad = (ids32 < 0) | (ids32 >= n_experts);
            ids32.merge(simd<int, NSP>(-1), bad);
            simd<T, NSP> ids = convert<T>(ids32);
            // first occurrence index of each id (descending j so the smallest j wins)
            simd<T, NSP> f = iv;
            #pragma unroll
            for (int j = NSP - 1; j >= 0; j--) {
                const T idj = ids[j];
                f.merge(simd<T, NSP>((T)j), ids == idj);
            }
            simd_mask<NSP> isunit = vlane & (bad | (f == iv));
            simd<T, NSP> c = merge(simd<T, NSP>(1), simd<T, NSP>(0), isunit);
            kq3pb_scan_step<1>(c); kq3pb_scan_step<2>(c); kq3pb_scan_step<4>(c); kq3pb_scan_step<8>(c);
            kq3pb_scan_step<16>(c);
            if constexpr (NSP > 32) kq3pb_scan_step<32>(c);
            const int nu = (int)c[NSP - 1];
            if (k >= nu) return;
            constexpr T BIGT = 0x3fff;
            simd<T, NSP> sk = merge(iv, simd<T, NSP>(BIGT), isunit & (c == (T)(k + 1)));
            const int slot = (int)hmin<T>(sk);
            const int e = (int)ids[slot];
            if (e < 0) {
                #pragma unroll
                for (int g = 0; g < NG; g++)
                    block_store<float, RS>(output + (size_t)slot * nrows + lr0 + g * RS,
                                           simd<float, RS>(0.0f), properties{alignment<4>});
                return;
            }
            const uint8_t* wrow = w_base + (long long)e * stride + (long long)lr0 * ROWB;
            simd_mask<NSP> eq = ids == (T)e;
            int cur = slot;
            while (cur < BIGT) {
                simd<T, NSP> key = merge(iv, simd<T, NSP>(BIGT), eq & (iv > (T)cur));
                int sl[KQ3PB_FG];
                sl[0] = cur;
                int F = 1;
                #pragma unroll
                for (int kk = 1; kk < KQ3PB_FG; kk++) {
                    const T jk = hmin<T>(key);
                    key.merge(simd<T, NSP>(BIGT), key == jk);
                    sl[kk] = jk;
                    F += (jk < BIGT);
                }
                const int nxt = (int)hmin<T>(key);
                const float* xps[KQ3PB_FG];
                float* outs[KQ3PB_FG];
                #pragma unroll
                for (int f2 = 0; f2 < KQ3PB_FG; f2++) {
                    const int sf = f2 < F ? sl[f2] : cur;
                    xps[f2] = input + (size_t)sf * NC;
                    outs[f2] = output + (size_t)sf * nrows;
                }
                if (F == 1)      q3k_kq3pb_pipe<1, RS, NG, BPR>(wrow, xps, outs, lr0);
#if KQ3PB_FG >= 2
                else if (F == 2) q3k_kq3pb_pipe<2, RS, NG, BPR>(wrow, xps, outs, lr0);
#endif
#if KQ3PB_FG >= 3
                else if (F == 3) q3k_kq3pb_pipe<3, RS, NG, BPR>(wrow, xps, outs, lr0);
#endif
#if KQ3PB_FG >= 4
                else             q3k_kq3pb_pipe<4, RS, NG, BPR>(wrow, xps, outs, lr0);
#endif
                if (F < KQ3PB_FG) break;
                cur = nxt;
            }
        });
    });
}

// Dispatch gate for the leader path: 16 < n_batch <= 64, ncols 512, host contract below.
static bool kq3pb_leader_ok(const uint8_t* w, long long stride, int n_experts, const float* input,
                            int nrows, int n_batch)
{
    return n_batch > 16 && n_batch <= 64 && n_experts > 0 && n_experts < 32767
        && (nrows % (KQ3PB_RS * KQ3PB_NG)) == 0
        && ((((uintptr_t)w) | (uintptr_t)stride) & 7) == 0 && (((uintptr_t)input) & 15) == 0;
}


// Rows per work-item of the Q3_K fast path (4 rows = 880 B at ncols 512;
// measured on Arc B390: R2 76 us, R4 69 us, R8 69 us cold per decode call).
static constexpr int KQ3_FAST_R = 4;

/// Routed-expert decode down projection, AoS K-quant (dtype 11 or 12).
///   expert_ids : device i32 [n_batch]  (n_batch = m * n_used slots)
///   input      : f32 [n_batch, ncols]  output : f32 [n_batch, nrows]
///   (output layout = `expert_down_base` of laiath_moe_scattered_weighted_accum_bf16_m)
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_kq_aos_batched_perbatch(
    const void* weight_base, const int* expert_ids, long long weight_stride, int n_experts,
    const float* input_base, float* output_base, int nrows, int ncols, int n_batch, int dtype)
{
    if (n_batch <= 0 || nrows <= 0) return 0;
    if (ncols <= 0 || (ncols % QK_K) != 0) return -4;
    try {
        auto& q = get_queue();
        auto w = (const uint8_t*)weight_base;
        switch (dtype) {
        case 11:
            if (ncols == 2 * QK_K && kq3pb_leader_ok(w, weight_stride, n_experts, input_base, nrows, n_batch)) {
                if (n_batch <= 32)
                    submit_q3k_perbatch_leader<32, KQ3PB_RS, KQ3PB_NG, 2>(q, w, expert_ids, weight_stride,
                         n_experts, input_base, output_base, nrows, n_batch);
                else
                    submit_q3k_perbatch_leader<64, KQ3PB_RS, KQ3PB_NG, 2>(q, w, expert_ids, weight_stride,
                         n_experts, input_base, output_base, nrows, n_batch);
                return 0;
            }
            if (ncols == 2 * QK_K && (nrows % KQ3_FAST_R) == 0
                && (((uintptr_t)w | (uintptr_t)weight_stride) & 3) == 0
                && (long long)n_batch * (nrows / KQ3_FAST_R) < 0x7FFFFFFFLL) {
                submit_q3k_perbatch_rows<KQ3_FAST_R, 2>(q, w, expert_ids, weight_stride, n_experts,
                     input_base, output_base, nrows, n_batch);
                return 0;
            }
            submit_kq_aos_perbatch<11>(q, w, expert_ids, weight_stride, n_experts,
                     input_base, output_base, nrows, ncols, n_batch); return 0;
        case 12: submit_kq_aos_perbatch<12>(q, w, expert_ids, weight_stride, n_experts,
                     input_base, output_base, nrows, ncols, n_batch); return 0;
        default: return -4;
        }
    } LAIATH_KQ_CATCH("kq_aos batched_perbatch")
}

// ---- dense Q3_K matvec (QUANT_KERNELS `matvec` slot) -------------------------
/// Plain Q3_K AoS matvec: weight [nrows, ncols/256] blocks, input f32 [ncols],
/// output f32 [nrows]. Same row dot as the MoE kernels above.
extern "C" LAIATH_API
int laiath_dequant_matvec_q3_k(
    const void* weight, const float* input, float* output, int nrows, int ncols)
{
    if (nrows <= 0) return 0;
    if (ncols <= 0 || (ncols % QK_K) != 0) return -4;
    try {
        auto& q = get_queue();
        const uint8_t* w = (const uint8_t*)weight;
        const int bpr = ncols / QK_K;
        const long long row_bytes = (long long)bpr * Q3K_BLOCK_BYTES;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>((size_t)nrows), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const int r = (int)idx[0];
                output[r] = kq_row_dot<11, float>(w + r * row_bytes, input, bpr);
            });
        });
        return 0;
    } LAIATH_KQ_CATCH("dequant_matvec_q3_k")
}

// ============================================================================
// Q5_K (ggml 13) / Q8_0 (ggml 8) MoE expert kernels by expert id (KD5).
//
// Same host contract as the FP4 entries below (by-id decode matvec with in_div,
// chunked (eid, t0, nt) prefill, nullable per-expert f32 output scale applied
// once after the K reduction, bad id -> 0), so a MoE layer calls one entry
// shape for every expert dtype. Why not a kq dtype arm: the kq entries need
// ncols % 256 (Q8_0 down has ncols = 1152), have no scale and no in_div; the
// SOA by-id kernels need repacked planes, while slot pools copy AoS GGUF bytes.
//
// Layouts (GGUF AoS, no repack; rows are whole dwords):
//   Q5_K block (256 el., 176 B): d fp16 @0, dmin fp16 @2, scales[12] @4,
//     qh[32] @16, qs[128] @48. Sub-block c (0..7), lane l (0..31):
//     q = ((qs[32*(c>>1) + l] >> 4*(c&1)) & 15) | (((qh[l] >> c) & 1) << 4)
//     w = (d*sc[c]) * q - dmin*mn[c]   (sc/mn: get_scale_min_k4)
//   Q8_0 block (32 el., 34 B): d fp16 @0, qs int8[32] @2; w = d * q.
//   A K step is one Q5_K block (44 dwords) or two Q8_0 blocks (17 dwords), so
//   Q8_0 needs ncols % 64 and every step starts on a dword.
//
// Numerics: decode dequantizes in f32 like the ggml reference (one rounding of
// d1*q - m1, d*q exact) and FMAs into 32 lane partial sums. Prefill (DPAS)
// keeps the weights exact: the A operand is the integer q (0..31 or -128..127,
// exact in bf16), the per-row block scale is applied to the f32 DPAS result
// of each 32-element sub-block, and the Q5_K min term uses sum(x) from a DPAS
// against an all-ones A tile: acc += (d*sc)*dot(q,x); acc -= (dmin*mn)*sum(x).
//
// C-ORDER: each output element is reduced over K by one work-item in an order
// fixed by (dtype, ncols, template config) only: decode = 32 lanes over steps
// ascending (sub-blocks ascending) then a fixed reduce tree; prefill = steps
// ascending, sub-blocks ascending, two K16 DPAS each. Independent of the id or
// slot, the chunking, the token's tile position and nt (tail lanes are clamped
// copies, never stored). Config from (nrows, ncols, dtype) only. No atomics, no
// cross-work-item reduction, no combine (the caller combines in rank order).
// ============================================================================
static constexpr int Q8_0_BLOCK_BYTES = 34;

template<int DT>
static constexpr bool q58_supported_v = (DT == 8 || DT == 13);

// dwords per K step: one Q5_K block, or two Q8_0 blocks.
template<int DT>
static constexpr int q58_step_dw() {
    static_assert(q58_supported_v<DT>,
        "q5k/q8_0 MoE: unsupported ggml dtype (only Q8_0=8 and Q5_K=13)");
    return DT == 13 ? Q5K_BLOCK_BYTES / 4 : 2 * Q8_0_BLOCK_BYTES / 4;
}
template<int DT>
static constexpr int q58_step_elems() { return DT == 13 ? QK_K : 2 * QK8_0; }

static_assert(Q5K_BLOCK_BYTES % 4 == 0 && (2 * Q8_0_BLOCK_BYTES) % 4 == 0, "K step dword size");

#ifdef LAIATH_Q58_NEGATIVE_CONTROL
// Negative control (never defined in a real build): Q4_K (12) is not a dtype
// of this family and must fail the static_assert above at instantiation.
int laiath_q58_negative_control() { return q58_step_dw<12>(); }
#endif

// ---- decode helpers: acc[32] += dequant(step) * x(step) -----------------------
static inline void q5k_step_fma(simd<uint32_t, Q5K_BLOCK_BYTES / 4>& wd,
                                simd<float, QK_K>& xb, simd<float, 32>& acc) {
    auto wb = wd.template bit_cast_view<uint8_t>();
    auto wh = wd.template bit_cast_view<uint16_t>();
    const float d    = (float)sycl::bit_cast<sycl::half>((uint16_t)wh[0]);
    const float dmin = (float)sycl::bit_cast<sycl::half>((uint16_t)wh[1]);
    uint32_t sb[12];
    #pragma unroll
    for (int i = 0; i < 12; i++) sb[i] = (uint32_t)wb[4 + i];
    const simd<uint16_t, 32> qh = wb.template select<32, 1>(16);
    #pragma unroll
    for (int c = 0; c < 8; c++) {
        uint32_t sc, mn;
        if (c < 4) { sc = sb[c] & 63; mn = sb[c + 4] & 63; }
        else {
            sc = (sb[c + 4] & 0xF) | ((sb[c - 4] >> 6) << 4);
            mn = (sb[c + 4] >> 4) | ((sb[c] >> 6) << 4);
        }
        const float d1 = d * (float)sc, m1 = dmin * (float)mn;
        const simd<uint16_t, 32> qs = wb.template select<32, 1>(48 + 32 * (c >> 1));
        const simd<uint16_t, 32> qv = ((qs >> (uint16_t)(4 * (c & 1))) & (uint16_t)0xF)
                                    | (((qh >> (uint16_t)c) & (uint16_t)1) << 4);
        const simd<float, 32> w = convert<float>(qv) * d1 - m1;
        acc += w * xb.template select<32, 1>(32 * c);
    }
}

static inline void q80_step_fma(simd<uint32_t, 2 * Q8_0_BLOCK_BYTES / 4>& wd,
                                simd<float, 2 * QK8_0>& xb, simd<float, 32>& acc) {
    auto wi = wd.template bit_cast_view<int8_t>();
    auto wh = wd.template bit_cast_view<uint16_t>();
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        const float d = (float)sycl::bit_cast<sycl::half>((uint16_t)wh[17 * j]);
        const simd<int8_t, 32> qv = wi.template select<32, 1>(34 * j + 2);
        const simd<float, 32> w = convert<float>(qv) * d;
        acc += w * xb.template select<32, 1>(32 * j);
    }
}

// ---- decode: by-id matvec (M = 1 per pair), f32 I/O ----------------------------
// Work-item = (pair, R consecutive rows); per K step the step's inputs are
// loaded once and reused by the R rows.
template<int DT, int R>
static void submit_q58_matvec_byid(
    sycl::queue& q, const uint8_t* w_base, const int* ids, long long expert_stride,
    int n_experts, const float* scale, const float* input, int in_div, float* output,
    int nrows, int ncols, int n_pairs)
{
    constexpr int NDW = q58_step_dw<DT>();
    constexpr int SE = q58_step_elems<DT>();
    const int nsteps = ncols / SE;
    const long long row_bytes = (long long)nsteps * NDW * 4;
    const int row_groups = nrows / R;
    const size_t total = (size_t)n_pairs * row_groups;
    const bool has_scale = (scale != nullptr);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
            const size_t gi = idx[0];
            const int p  = (int)(gi / row_groups);
            const int r0 = (int)(gi % row_groups) * R;
            const int e = ids[p];
            float* out = output + (size_t)p * nrows + r0;
            if (e < 0 || e >= n_experts) {
                block_store<float, R>(out, simd<float, R>(0.0f), properties{alignment<4>});
                return;
            }
            const float* x = input + (size_t)(p / in_div) * ncols;
            const uint8_t* wr = w_base + (long long)e * expert_stride + (long long)r0 * row_bytes;
            simd<float, 32 * R> acc(0.0f);
            for (int s = 0; s < nsteps; s++) {
                simd<float, SE> xb;
                #pragma unroll
                for (int k = 0; k < SE / 64; k++)
                    xb.template select<64, 1>(64 * k) =
                        block_load<float, 64>(x + s * SE + 64 * k, properties{alignment<4>});
                #pragma unroll
                for (int r = 0; r < R; r++) {
                    simd<uint32_t, NDW> wd;
                    kq3_load_dw<NDW>(wd, (const uint32_t*)(wr + (long long)r * row_bytes
                                                         + (long long)s * NDW * 4));
                    simd<float, 32> a = acc.template select<32, 1>(32 * r);
                    if constexpr (DT == 13) q5k_step_fma(wd, xb, a);
                    else                    q80_step_fma(wd, xb, a);
                    acc.template select<32, 1>(32 * r) = a;
                }
            }
            const float s_out = has_scale ? scale[e] : 1.0f;
            simd<float, R> res;
            #pragma unroll
            for (int r = 0; r < R; r++)
                res[r] = reduce<float>(simd<float, 32>(acc.template select<32, 1>(32 * r)),
                                       std::plus<>()) * s_out;
            block_store<float, R>(out, res, properties{alignment<4>});
        });
    });
}

static inline bool q58_shape_ok(int dtype, const void* w, long long stride, int ncols) {
    if (dtype != 8 && dtype != 13) return false;
    if (ncols <= 0 || (ncols % (dtype == 13 ? QK_K : 2 * QK8_0)) != 0) return false;
    return ((((uintptr_t)w) | (uintptr_t)stride) & 3) == 0;
}

/// Decode by-id Q5_K / Q8_0 matvec. Fused gate_up: nrows = 2*ffn, in_div = n_used;
/// down: in_div = 1. Tile height R from nrows only (C-ORDER).
extern "C" LAIATH_API
int laiath_esimd_moe_q5k_q80_matvec_byid(
    const void* weight_base, const int* expert_ids, long long expert_stride, int n_experts,
    const float* scale, const float* input, int in_div, float* output,
    int nrows, int ncols, int n_pairs, int dtype)
{
    if (n_pairs <= 0 || nrows <= 0) return 0;
    if (!q58_shape_ok(dtype, weight_base, expert_stride, ncols) || in_div <= 0) return -4;
    try {
        auto& q = get_queue();
        auto w = (const uint8_t*)weight_base;
#define Q58_DECODE(DTV)                                                                   \
        if ((nrows % 4) == 0)                                                             \
            submit_q58_matvec_byid<DTV, 4>(q, w, expert_ids, expert_stride, n_experts,    \
                scale, input, in_div, output, nrows, ncols, n_pairs);                     \
        else if ((nrows % 2) == 0)                                                        \
            submit_q58_matvec_byid<DTV, 2>(q, w, expert_ids, expert_stride, n_experts,    \
                scale, input, in_div, output, nrows, ncols, n_pairs);                     \
        else                                                                              \
            submit_q58_matvec_byid<DTV, 1>(q, w, expert_ids, expert_stride, n_experts,    \
                scale, input, in_div, output, nrows, ncols, n_pairs);
        if (dtype == 13) { Q58_DECODE(13) } else { Q58_DECODE(8) }
#undef Q58_DECODE
        return 0;
    } LAIATH_KQ_CATCH("q5k_q80 matvec_byid")
}

// ---- prefill: chunked grouped GEMM on DPAS, bf16 I/O ---------------------------
// Work-item = (chunk, 8 output rows), tokens in 16-token tiles (tail lanes clamp
// to the last valid token and are not stored). acc[n*16 + m] = C[token m, row n].
static constexpr int Q58_TM = 16;   // tokens per DPAS tile
static constexpr int Q58_TN = 8;    // output rows per work-item

namespace q58_detail {
namespace xesimd = sycl::ext::intel::experimental::esimd;
// B operand: 16 tokens x K16 bf16 starting at element k (VNNI via SOA gather).
static inline simd<bf16, Q58_TM * 16> load_b(const uint16_t* input,
                                             simd<uint32_t, Q58_TM> m_off, int k) {
    simd<uint32_t, Q58_TM * 8> raw =
        xesimd::lsc_gather<uint32_t, 8, xesimd::lsc_data_size::u32,
            xesimd::cache_hint::cached, xesimd::cache_hint::cached, Q58_TM, uint32_t>(
            reinterpret_cast<const uint32_t*>(input), m_off + (uint32_t)(k * sizeof(uint16_t)));
    return raw.template bit_cast_view<bf16>();
}
} // namespace q58_detail

// one Q5_K block (8 rows) into acc
static inline void q5k_tile_step(simd<uint32_t, Q58_TN * (Q5K_BLOCK_BYTES / 4)>& wd,
                                 const uint16_t* input, simd<uint32_t, Q58_TM> m_off, int k0,
                                 simd<float, Q58_TN * Q58_TM>& acc) {
    auto wb = wd.template bit_cast_view<uint8_t, Q58_TN, Q5K_BLOCK_BYTES>();
    auto wh = wd.template bit_cast_view<uint16_t, Q58_TN, Q5K_BLOCK_BYTES / 2>();
    simd<uint16_t, Q58_TN> dbits = wh.template select<Q58_TN, 1, 1, 1>(0, 0);
    simd<uint16_t, Q58_TN> mbits = wh.template select<Q58_TN, 1, 1, 1>(0, 1);
    const simd<float, Q58_TN> d    = convert<float>(simd<sycl::half, Q58_TN>(dbits.template bit_cast_view<sycl::half>()));
    const simd<float, Q58_TN> dmin = convert<float>(simd<sycl::half, Q58_TN>(mbits.template bit_cast_view<sycl::half>()));
    const simd<bf16, 16> ones(1.0f);   // 1 x K16 A tile for the sum(x) DPAS
    #pragma unroll
    for (int c = 0; c < 8; c++) {
        simd<uint16_t, Q58_TN> sc, mn;
        if (c < 4) {
            sc = simd<uint16_t, Q58_TN>(wb.template select<Q58_TN, 1, 1, 1>(0, 4 + c)) & 63;
            mn = simd<uint16_t, Q58_TN>(wb.template select<Q58_TN, 1, 1, 1>(0, 8 + c)) & 63;
        } else {
            const simd<uint16_t, Q58_TN> b8 = wb.template select<Q58_TN, 1, 1, 1>(0, 8 + c);
            const simd<uint16_t, Q58_TN> bl = wb.template select<Q58_TN, 1, 1, 1>(0, c);
            const simd<uint16_t, Q58_TN> bh = wb.template select<Q58_TN, 1, 1, 1>(0, 4 + c);
            sc = (b8 & 0xF) | ((bl >> 6) << 4);
            mn = (b8 >> 4) | ((bh >> 6) << 4);
        }
        const simd<float, Q58_TN> dsc = d * convert<float>(sc);
        const simd<float, Q58_TN> dmm = dmin * convert<float>(mn);
        simd<float, Q58_TN * Q58_TM> accq(0.0f);
        simd<float, Q58_TM> sx(0.0f);   // sum(x) of this sub-block per token
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const simd<uint16_t, Q58_TN * 16> qs =
                wb.template select<Q58_TN, 1, 16, 1>(0, 48 + 32 * (c >> 1) + 16 * h);
            const simd<uint16_t, Q58_TN * 16> qh =
                wb.template select<Q58_TN, 1, 16, 1>(0, 16 + 16 * h);
            const simd<uint16_t, Q58_TN * 16> qv =
                ((qs >> (uint16_t)(4 * (c & 1))) & (uint16_t)0xF)
                | (((qh >> (uint16_t)c) & (uint16_t)1) << 4);
            const simd<bf16, Q58_TN * 16> a_tile = convert<bf16>(convert<float>(qv));
            const simd<bf16, Q58_TM * 16> b_tile = q58_detail::load_b(input, m_off, k0 + 32 * c + 16 * h);
            accq = xmx::dpas<8, 8, float, float, bf16, bf16>(accq, b_tile, a_tile);
            sx = xmx::dpas<8, 1, float, float, bf16, bf16>(sx, b_tile, ones);
        }
        acc += accq * dsc.template replicate_vs_w_hs<Q58_TN, 1, Q58_TM, 0>(0);
        #pragma unroll
        for (int n = 0; n < Q58_TN; n++)
            acc.template select<Q58_TM, 1>(n * Q58_TM) -= sx * dmm[n];
    }
}

// two Q8_0 blocks (8 rows) into acc
static inline void q80_tile_step(simd<uint32_t, Q58_TN * (2 * Q8_0_BLOCK_BYTES / 4)>& wd,
                                 const uint16_t* input, simd<uint32_t, Q58_TM> m_off, int k0,
                                 simd<float, Q58_TN * Q58_TM>& acc) {
    auto wi = wd.template bit_cast_view<int8_t, Q58_TN, 2 * Q8_0_BLOCK_BYTES>();
    auto wh = wd.template bit_cast_view<uint16_t, Q58_TN, Q8_0_BLOCK_BYTES>();
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        simd<uint16_t, Q58_TN> dbits = wh.template select<Q58_TN, 1, 1, 1>(0, 17 * j);
        const simd<float, Q58_TN> d = convert<float>(simd<sycl::half, Q58_TN>(dbits.template bit_cast_view<sycl::half>()));
        simd<float, Q58_TN * Q58_TM> accq(0.0f);
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const simd<int8_t, Q58_TN * 16> qv =
                wi.template select<Q58_TN, 1, 16, 1>(0, 34 * j + 2 + 16 * h);
            const simd<bf16, Q58_TN * 16> a_tile = convert<bf16>(convert<float>(qv));
            const simd<bf16, Q58_TM * 16> b_tile = q58_detail::load_b(input, m_off, k0 + 32 * j + 16 * h);
            accq = xmx::dpas<8, 8, float, float, bf16, bf16>(accq, b_tile, a_tile);
        }
        acc += accq * d.template replicate_vs_w_hs<Q58_TN, 1, Q58_TM, 0>(0);
    }
}

template<int DT>
static void submit_q58_chunked_dpas_bf16io(
    sycl::queue& q, const int* chunks, int num_chunks, const uint8_t* w_base,
    long long expert_stride, int n_experts, const float* scale,
    const uint16_t* input, uint16_t* output, int nrows, int ncols)
{
    constexpr int NDW = q58_step_dw<DT>();
    constexpr int SE = q58_step_elems<DT>();
    const int nsteps = ncols / SE;
    const long long row_bytes = (long long)nsteps * NDW * 4;
    const int ntiles = nrows / Q58_TN;
    const size_t total = (size_t)num_chunks * ntiles;
    const bool has_scale = (scale != nullptr);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
            const int wid = (int)idx[0];
            const int chunk = wid / ntiles;
            const int n_base = (wid % ntiles) * Q58_TN;
            const int e  = chunks[chunk * 3 + 0];
            const int t0 = chunks[chunk * 3 + 1];
            const int nt = chunks[chunk * 3 + 2];
            if (nt <= 0) return;
            const bool bad = (e < 0 || e >= n_experts);
            const float s_out = (!bad && has_scale) ? scale[e] : 1.0f;
            const uint8_t* wt = w_base + (long long)(bad ? 0 : e) * expert_stride
                              + (long long)n_base * row_bytes;
            for (int m0 = 0; m0 < nt; m0 += Q58_TM) {
                const int mt = (nt - m0 < Q58_TM) ? (nt - m0) : Q58_TM;
                simd<uint32_t, Q58_TM> m_off;
                #pragma unroll
                for (int m = 0; m < Q58_TM; m++) {
                    const int row = t0 + m0 + ((m < mt) ? m : (mt - 1));
                    m_off[m] = (uint32_t)((size_t)row * ncols * sizeof(uint16_t));
                }
                simd<float, Q58_TN * Q58_TM> acc(0.0f);
                if (!bad) {
                    for (int s = 0; s < nsteps; s++) {
                        simd<uint32_t, Q58_TN * NDW> wd;
                        #pragma unroll
                        for (int n = 0; n < Q58_TN; n++)
                            kq3_load_dw_at<NDW>(wd, n * NDW, (const uint32_t*)(
                                wt + (long long)n * row_bytes + (long long)s * NDW * 4));
                        if constexpr (DT == 13) q5k_tile_step(wd, input, m_off, s * SE, acc);
                        else                    q80_tile_step(wd, input, m_off, s * SE, acc);
                    }
                }
                simd<bf16, Q58_TN * Q58_TM> acc_bf = convert<bf16>(acc * s_out);
                simd<uint16_t, Q58_TN * Q58_TM> acc_u = acc_bf.template bit_cast_view<uint16_t>();
                auto acc2 = acc_u.template bit_cast_view<uint16_t, Q58_TN, Q58_TM>();
                #pragma unroll
                for (int m = 0; m < Q58_TM; m++) {
                    if (m >= mt) break;
                    const simd<uint16_t, Q58_TN> row = acc2.template select<Q58_TN, 1, 1, 1>(0, m);
                    block_store<uint16_t, Q58_TN>(
                        output + (size_t)(t0 + m0 + m) * nrows + n_base, row);
                }
            }
        });
    });
}

/// Routed-expert prefill grouped GEMM over chunks, Q5_K (13) / Q8_0 (8), DPAS.
///   chunks_i32 : device i32 [num_chunks, 3] = (eid, t0, nt); rows [t0, t0+nt)
///   weight     : expert e row r at base + e*expert_stride + r*row_bytes (GGUF AoS)
///   scale      : nullable f32 [n_experts]; output row of expert e *= scale[e]
///   input      : bf16 [total_rows, ncols]   output : bf16 [total_rows, nrows]
/// Needs ncols % 256 (Q5_K) or % 64 (Q8_0), nrows % 8, base/stride % 4 (else -4).
extern "C" LAIATH_API
int laiath_esimd_moe_q5k_q80_chunked_bf16io(
    const void* chunks_i32, int num_chunks,
    const void* weight_base, long long expert_stride, int n_experts, const float* scale,
    const uint16_t* input, uint16_t* output, int nrows, int ncols, int dtype)
{
    if (num_chunks <= 0 || nrows <= 0) return 0;
    if (!q58_shape_ok(dtype, weight_base, expert_stride, ncols) || (nrows % Q58_TN) != 0) return -4;
    try {
        auto& q = get_queue();
        if (dtype == 13)
            submit_q58_chunked_dpas_bf16io<13>(q, (const int*)chunks_i32, num_chunks,
                (const uint8_t*)weight_base, expert_stride, n_experts, scale, input, output, nrows, ncols);
        else
            submit_q58_chunked_dpas_bf16io<8>(q, (const int*)chunks_i32, num_chunks,
                (const uint8_t*)weight_base, expert_stride, n_experts, scale, input, output, nrows, ncols);
        return 0;
    } LAIATH_KQ_CATCH("q5k_q80 chunked_bf16io")
}

// ============================================================================
// FP4 MoE expert kernels by expert id, templated on the ggml type (NVFP4 = 40).
//
// Why new entry points next to the kq family (and not a third kq dtype arm):
// the kq entries assume a 256-element block (`ncols % QK_K`), and the down
// projection here has ncols = 1152 (18 NVFP4 blocks, 1152 % 256 != 0); they
// also have no scale argument, and adding one would change every Rust caller.
// So the FP4 arm is its own `fp4_*<DT>` layer with the same contracts as the
// kq family (by-id decode, chunked (eid, t0, nt) prefill, bad id -> 0) plus a
// nullable per-expert f32 output scale (C-SLOTSCALE: out row of id e *= scale[e]).
//
// NVFP4 block (ggml type 40, 64 elements, 36 bytes, GGUF layout, no repack):
//   bytes 0..3  : UE4M3 scale of group g (16 elements each)
//   bytes 4..35 : in group g, byte 4+8g+j: low nibble = element 16g+j,
//                 high nibble = element 16g+8+j (j = 0..7)
//   value = E2M1[nib & 7] * (nib & 8 ? -1 : 1) * UE4M3(s_g)
//   E2M1 = {0, .5, 1, 1.5, 2, 3, 4, 6}; UE4M3: byte 0 and 0x7F -> 0,
//   exp = (s>>3)&15, man = s&7, exp 0 -> man*2^-9, else (1+man/8)*2^(exp-7).
// Dequant here: 2*E2M1 from a 4-bit LUT (integers 0..12, exact in f32) and
// 0.5*UE4M3 built from its bits; every dequantized weight has <= 6 significant
// bits, so it is exact in f32 and in bf16 (the DPAS operand loses nothing).
//
// C-ORDER (accumulation order; both kernels):
//   * Each output element (pair or token, row) is reduced over K by one
//     work-item in a fixed order that depends only on (ncols, the template
//     config): decode = 32 lane partial sums over blocks 0..bpr-1 ascending,
//     then a fixed reduce tree; prefill = DPAS over blocks ascending and groups
//     0..3 ascending into one f32 accumulator per (token, row). Neither depends
//     on the expert/slot id, on which chunk a token sits in, on its position in
//     the 16-token tile, or on nt (tail lanes are clamped copies, never stored).
//   * The tile config is chosen from (nrows, ncols) only, so a slot filled on
//     a miss runs the same kernel and config as a resident slot; only the base
//     pointer (id) and scale[id] differ.
//   * There is no atomic and no cross-work-item reduction. The expert combine
//     (top-k rank order 0..7) is not in these kernels: they write one row per
//     (token, rank) pair (decode) or per routed row (prefill) for the caller's
//     rank-order combine.
//   * The scale is one f32 multiply of the finished dot (after the K reduction).
// ============================================================================
static constexpr int FP4_QK = 64;
static constexpr int NVFP4_BLOCK_BYTES = 36;
static_assert(NVFP4_BLOCK_BYTES == 4 + 32, "NVFP4 block size");

template<int DT>
static constexpr bool fp4_supported_v = (DT == 40);

template<int DT>
static constexpr int fp4_block_bytes() {
    static_assert(fp4_supported_v<DT>,
        "fp4 MoE: unsupported ggml dtype (only NVFP4=40)");
    return NVFP4_BLOCK_BYTES;
}

// 2*E2M1 magnitude, 4 bits per entry, index = nib & 7: {0,1,2,3,4,6,8,12}.
static constexpr uint32_t FP4_E2M1_X2_LUT = 0xC8643210u;

// 0.5 * UE4M3(sb) for scale bytes sb (0..255); the 0.5 undoes the x2 LUT.
template<int N>
static inline simd<float, N> fp4_ue4m3_half(simd<uint32_t, N> sb) {
    simd<uint32_t, N> e = (sb >> 3) & 0xF;
    simd<uint32_t, N> m = sb & 7;
    // normal: (1 + m/8) * 2^(e-7) * 0.5 -> f32 exponent field e - 8 + 127.
    simd<uint32_t, N> nb = ((e + 119u) << 23) | (m << 20);
    simd<float, N> v = nb.template bit_cast_view<float>();
    // exp 0: m * 2^-9 * 0.5 (covers byte 0 and 0x80 -> 0).
    simd<float, N> sub = convert<float>(m) * (1.0f / 1024.0f);
    v.merge(sub, e == 0);
    v.merge(simd<float, N>(0.0f), sb == 0x7F);
    return v;
}

// Signed 2*E2M1 of nibbles v (0..15) as f32 (exact; nibble 8 gives -0).
template<int N>
static inline simd<float, N> fp4_e2m1_x2(simd<uint32_t, N> v) {
    simd<uint32_t, N> mag = (simd<uint32_t, N>(FP4_E2M1_X2_LUT) >> ((v & 7) << 2)) & 0xF;
    simd<float, N> f = convert<float>(mag);
    simd<uint32_t, N> fb = f.template bit_cast_view<uint32_t>();
    fb = fb ^ ((v & 8) << 28);
    return simd<float, N>(fb.template bit_cast_view<float>());
}

#ifdef LAIATH_FP4_NEGATIVE_CONTROL
// Negative control (never defined in a real build): a non-FP4 dtype (41) must
// fail the static_assert above at instantiation.
int laiath_fp4_negative_control() { return fp4_block_bytes<41>(); }
#endif

// ---- decode: by-id matvec (M = 1 per pair), f32 I/O ---------------------------
// Work-item = (pair, R consecutive rows). Per K step each of the R rows loads
// NB whole NVFP4 blocks contiguously (NB*36 B = NB*9 dwords, split into legal
// LSC dword block-load widths), and the scale dword and nibble dwords of each
// block are unpacked from registers. Per block the 64 input values are loaded
// once and split into the nibble lane order (lane 8g+j: lo = element 16g+j,
// hi = element 16g+8+j), then reused by the R rows. Tail: bpr % NB blocks run
// as 1-block steps. Blocks are still reduced ascending per row (C-ORDER).
// Config (NB 2, R 8, WG 16) from kernel_optimizer run s1p_decode4k_moe_fp4_byid_r5
// (Arc B390 decode gate_up 2304x2304 8 pairs: 0.260 -> 0.203 ms).
static constexpr int NVFP4_BLOCK_DW = NVFP4_BLOCK_BYTES / 4;
static constexpr int FP4_BYID_NB = 2;
static constexpr int FP4_BYID_R  = 8;
static constexpr int FP4_BYID_WG = 16;
// Short-K config (blocks per row <= 18, i.e. ncols <= 1152: the decode down
// shape), picked from ncols only (C-ORDER): one row per work-item, all 9
// blocks of an 18-block row in two loads of 9, WG 8. From kernel_optimizer
// run s1p_decode4k_moe_fp4_byid_down_r8 (Arc B390 decode down 2304x1152
// 8 pairs: 0.141 -> 0.123 ms). Per-row block order is unchanged (ascending).
static constexpr int FP4_BYID_SK_MAX_BPR = 18;
static constexpr int FP4_BYID_SK_NB = 9;
static constexpr int FP4_BYID_SK_R  = 1;
static constexpr int FP4_BYID_SK_WG = 8;

// Contiguous load of REM dwords at p+OFF into d[OFF..], split into legal LSC
// dword block-load widths (largest first). Rows are only 4-byte aligned.
template<int TOT, int OFF, int REM>
static inline void fp4_load_split(simd<uint32_t, TOT>& d, const uint32_t* p) {
    if constexpr (REM > 0) {
        constexpr int C = REM >= 64 ? 64 : REM >= 32 ? 32 : REM >= 16 ? 16 :
                          REM >= 8 ? 8 : REM >= 4 ? 4 : REM >= 3 ? 3 : REM >= 2 ? 2 : 1;
        d.template select<C, 1>(OFF) =
            block_load<uint32_t, C>(p + OFF, properties{alignment<4>});
        fp4_load_split<TOT, OFF + C, REM - C>(d, p);
    }
}

// Load NBS blocks of each of the R rows (row r at wr + r*row_bytes + koff).
template<int NBS, int R>
static inline void fp4_load_step(simd<uint32_t, R * NBS * NVFP4_BLOCK_DW>& buf,
                                 const uint8_t* wr, uint32_t row_bytes, uint32_t koff) {
    constexpr int RD = NBS * NVFP4_BLOCK_DW;
    #pragma unroll
    for (int r = 0; r < R; r++) {
        simd<uint32_t, RD> t;
        fp4_load_split<RD, 0, RD>(t, (const uint32_t*)(wr + r * row_bytes + koff));
        buf.template select<RD, 1>(r * RD) = t;
    }
}

// Decode + FMA the NBS blocks held in buf against x[0 .. NBS*64).
template<int NBS, int R>
static inline void fp4_compute_step(simd<uint32_t, R * NBS * NVFP4_BLOCK_DW>& buf,
                                    const float* x, simd<float, 32 * R>& acc,
                                    const simd<uint32_t, 4>& sh) {
    constexpr int RD = NBS * NVFP4_BLOCK_DW;
    #pragma unroll
    for (int b = 0; b < NBS; b++) {
        simd<float, 64> xv = block_load<float, 64>(x + b * FP4_QK, properties{alignment<4>});
        auto x2 = xv.template bit_cast_view<float, 4, 16>();
        const simd<float, 32> xlo = x2.template select<4, 1, 8, 1>(0, 0);
        const simd<float, 32> xhi = x2.template select<4, 1, 8, 1>(0, 8);
        #pragma unroll
        for (int r = 0; r < R; r++) {
            const uint32_t sd = buf[r * RD + b * NVFP4_BLOCK_DW];
            simd<uint32_t, 8> qd = buf.template select<8, 1>(r * RD + b * NVFP4_BLOCK_DW + 1);
            const simd<uint32_t, 32> qb =
                convert<uint32_t>(simd<uint8_t, 32>(qd.template bit_cast_view<uint8_t>()));
            const simd<float, 32> flo = fp4_e2m1_x2<32>(qb & 0xF);
            const simd<float, 32> fhi = fp4_e2m1_x2<32>(qb >> 4);
            const simd<uint32_t, 4> sb = (simd<uint32_t, 4>(sd) >> sh) & 0xFF;
            const simd<float, 4> s4 = fp4_ue4m3_half<4>(sb);
            const simd<float, 32> sv = s4.template replicate_vs_w_hs<4, 1, 8, 0>(0);
            acc.template select<32, 1>(32 * r) += (flo * xlo + fhi * xhi) * sv;
        }
    }
}

template<int DT, int NB, int R, int WG>
static void submit_fp4_matvec_byid(
    sycl::queue& q, const uint8_t* w_base, const int* ids, long long expert_stride,
    int n_experts, const float* scale, const float* input, int in_div, float* output,
    int nrows, int ncols, int n_pairs)
{
    static_assert(fp4_block_bytes<DT>() == NVFP4_BLOCK_DW * 4, "NVFP4 dword block");
    static_assert(NB >= 1 && R >= 1 && WG >= 1, "bad fp4 byid config");
    const uint32_t bpr = (uint32_t)(ncols / FP4_QK);
    const uint32_t row_bytes = bpr * NVFP4_BLOCK_BYTES;
    const uint32_t row_groups = (uint32_t)(nrows / R);
    const uint32_t total = (uint32_t)n_pairs * row_groups;
    const size_t gsz = ((size_t)total + WG - 1) / WG * WG;
    const bool has_scale = (scale != nullptr);
    const uint32_t nsteps = bpr / NB;
    const uint32_t tail = bpr - nsteps * NB;
    const uint32_t nrows_u = (uint32_t)nrows, ncols_u = (uint32_t)ncols;
    const uint32_t in_div_u = (uint32_t)in_div;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(gsz), sycl::range<1>(WG)),
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const uint32_t gi = (uint32_t)it.get_global_id(0);
            if (gi >= total) return;
            const uint32_t p  = gi / row_groups;
            const uint32_t r0 = (gi - p * row_groups) * R;
            const int e = ids[p];
            float* out = output + (size_t)p * nrows_u + r0;
            if (e < 0 || e >= n_experts) {
                block_store<float, R>(out, simd<float, R>(0.0f), properties{alignment<4>});
                return;
            }
            const float* x = input + (size_t)(p / in_div_u) * ncols_u;
            // Slot pools can exceed 4 GiB: the expert offset stays 64-bit.
            const uint8_t* wr = w_base + (long long)e * expert_stride + (long long)r0 * row_bytes;
            simd<uint32_t, 4> sh;
            #pragma unroll
            for (int g = 0; g < 4; g++) sh[g] = 8 * g;
            simd<float, 32 * R> acc(0.0f);
            constexpr uint32_t STEP_B = NB * NVFP4_BLOCK_BYTES;
            for (uint32_t s = 0; s < nsteps; s++) {
                simd<uint32_t, R * NB * NVFP4_BLOCK_DW> buf;
                fp4_load_step<NB, R>(buf, wr, row_bytes, s * STEP_B);
                fp4_compute_step<NB, R>(buf, x + s * (NB * FP4_QK), acc, sh);
            }
            for (uint32_t t = 0; t < tail; t++) {
                const uint32_t blk = nsteps * NB + t;
                simd<uint32_t, R * NVFP4_BLOCK_DW> b1;
                fp4_load_step<1, R>(b1, wr, row_bytes, blk * NVFP4_BLOCK_BYTES);
                fp4_compute_step<1, R>(b1, x + blk * FP4_QK, acc, sh);
            }
            const float s_out = has_scale ? scale[e] : 1.0f;
            simd<float, R> res;
            #pragma unroll
            for (int r = 0; r < R; r++)
                res[r] = reduce<float>(simd<float, 32>(acc.template select<32, 1>(32 * r)),
                                       std::plus<>()) * s_out;
            block_store<float, R>(out, res, properties{alignment<4>});
        });
    });
}

/// Decode by-id FP4 matvec. Fused gate_up: nrows = 2*ffn, in_div = n_used;
/// down: in_div = 1. The config is picked from (nrows, ncols) only (C-ORDER).
extern "C" LAIATH_API
int laiath_esimd_moe_fp4_matvec_byid(
    const void* weight_base, const int* expert_ids, long long expert_stride, int n_experts,
    const float* scale, const float* input, int in_div, float* output,
    int nrows, int ncols, int n_pairs, int dtype)
{
    if (n_pairs <= 0 || nrows <= 0) return 0;
    if (dtype != 40 || ncols <= 0 || (ncols % FP4_QK) != 0 || in_div <= 0) return -4;
    try {
        auto& q = get_queue();
        auto w = (const uint8_t*)weight_base;
        if (ncols / FP4_QK <= FP4_BYID_SK_MAX_BPR) {
            static_assert(FP4_BYID_SK_R == 1, "short-K R 1 needs no nrows fallback");
            submit_fp4_matvec_byid<40, FP4_BYID_SK_NB, FP4_BYID_SK_R, FP4_BYID_SK_WG>(
                q, w, expert_ids, expert_stride, n_experts,
                scale, input, in_div, output, nrows, ncols, n_pairs);
            return 0;
        }
        constexpr int NB = FP4_BYID_NB, WG = FP4_BYID_WG;
        if ((nrows % FP4_BYID_R) == 0)
            submit_fp4_matvec_byid<40, NB, FP4_BYID_R, WG>(q, w, expert_ids, expert_stride, n_experts,
                                         scale, input, in_div, output, nrows, ncols, n_pairs);
        else if ((nrows % 2) == 0)
            submit_fp4_matvec_byid<40, NB, 2, WG>(q, w, expert_ids, expert_stride, n_experts,
                                         scale, input, in_div, output, nrows, ncols, n_pairs);
        else
            submit_fp4_matvec_byid<40, NB, 1, WG>(q, w, expert_ids, expert_stride, n_experts,
                                         scale, input, in_div, output, nrows, ncols, n_pairs);
        return 0;
    } LAIATH_KQ_CATCH("fp4 matvec_byid")
}

// ---- prefill: chunked grouped GEMM on DPAS, bf16 I/O --------------------------
// Work-item = (chunk, 8 output rows). It walks the chunk's tokens in 16-token
// tiles (tail lanes clamp to the last valid token and are not stored). Per
// 64-element block it loads 8 rows x 36 bytes, and per group g (16 elements,
// one scale per row) builds the bf16 [8 rows x K16] operand exactly and runs
// one DPAS against the 16-token x K16 activation tile (SOA gather = VNNI).
// acc[n*16 + m] = C[token m, row n] (transposed), f32.
static constexpr int FP4_TM = 16;   // tokens per DPAS tile
static constexpr int FP4_TN = 8;    // output rows per work-item

template<int DT>
static void submit_fp4_chunked_dpas_bf16io(
    sycl::queue& q, const int* chunks, int num_chunks, const uint8_t* w_base,
    long long expert_stride, int n_experts, const float* scale,
    const uint16_t* input, uint16_t* output, int nrows, int ncols)
{
    namespace xesimd = sycl::ext::intel::experimental::esimd;
    constexpr int BB = fp4_block_bytes<DT>();
    const int bpr = ncols / FP4_QK;
    const long long row_bytes = (long long)bpr * BB;
    const int ntiles = nrows / FP4_TN;
    const size_t total = (size_t)num_chunks * ntiles;
    const bool has_scale = (scale != nullptr);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
            const int wid = (int)idx[0];
            const int chunk = wid / ntiles;
            const int n_base = (wid % ntiles) * FP4_TN;
            const int e  = chunks[chunk * 3 + 0];
            const int t0 = chunks[chunk * 3 + 1];
            const int nt = chunks[chunk * 3 + 2];
            if (nt <= 0) return;
            const bool bad = (e < 0 || e >= n_experts);
            const float s_out = (!bad && has_scale) ? scale[e] : 1.0f;
            const uint8_t* wt = w_base + (long long)(bad ? 0 : e) * expert_stride
                              + (long long)n_base * row_bytes;
            simd<uint32_t, FP4_TN> sc_off;
            #pragma unroll
            for (int n = 0; n < FP4_TN; n++) sc_off[n] = (uint32_t)(n * row_bytes);

            for (int m0 = 0; m0 < nt; m0 += FP4_TM) {
                const int mt = (nt - m0 < FP4_TM) ? (nt - m0) : FP4_TM;
                simd<uint32_t, FP4_TM> m_off;
                #pragma unroll
                for (int m = 0; m < FP4_TM; m++) {
                    const int row = t0 + m0 + ((m < mt) ? m : (mt - 1));
                    m_off[m] = (uint32_t)((size_t)row * ncols * sizeof(uint16_t));
                }
                simd<float, FP4_TN * FP4_TM> acc(0.0f);
                if (!bad) {
                    for (int b = 0; b < bpr; b++) {
                        const uint8_t* bp = wt + (long long)b * BB;
                        // nibble bytes [n][32] and scale bytes [n][4]
                        simd<uint32_t, FP4_TN * 8> qd;
                        #pragma unroll
                        for (int n = 0; n < FP4_TN; n++)
                            qd.template select<8, 1>(8 * n) = block_load<uint32_t, 8>(
                                (const uint32_t*)(bp + (long long)n * row_bytes + 4),
                                properties{alignment<4>});
                        simd<uint32_t, FP4_TN> sd =
                            gather<uint32_t, FP4_TN>((const uint32_t*)bp, sc_off);
                        const simd<uint32_t, FP4_TN * 4> sb = convert<uint32_t>(
                            simd<uint8_t, FP4_TN * 4>(sd.template bit_cast_view<uint8_t>()));
                        const simd<float, FP4_TN * 4> s32 = fp4_ue4m3_half<FP4_TN * 4>(sb);
                        auto q2 = qd.template bit_cast_view<uint8_t, FP4_TN, 32>();
                        #pragma unroll
                        for (int g = 0; g < 4; g++) {
                            const simd<uint32_t, FP4_TN * 8> s64 = convert<uint32_t>(
                                simd<uint8_t, FP4_TN * 8>(q2.template select<FP4_TN, 1, 8, 1>(0, 8 * g)));
                            simd<uint32_t, FP4_TN * 16> v;
                            auto v2 = v.template bit_cast_view<uint32_t, FP4_TN, 16>();
                            v2.template select<FP4_TN, 1, 8, 1>(0, 0) = s64 & 0xF;
                            v2.template select<FP4_TN, 1, 8, 1>(0, 8) = s64 >> 4;
                            const simd<float, FP4_TN * 16> svg =
                                s32.template replicate_vs_w_hs<FP4_TN, 4, 16, 0>(g);
                            const simd<float, FP4_TN * 16> wf = fp4_e2m1_x2<FP4_TN * 16>(v) * svg;
                            const simd<bf16, FP4_TN * 16> a_tile = convert<bf16>(wf);
                            const uint32_t k_off = (uint32_t)((b * FP4_QK + 16 * g) * sizeof(uint16_t));
                            simd<uint32_t, FP4_TM * 8> raw =
                                xesimd::lsc_gather<uint32_t, 8, xesimd::lsc_data_size::u32,
                                    xesimd::cache_hint::cached, xesimd::cache_hint::cached,
                                    FP4_TM, uint32_t>(
                                    reinterpret_cast<const uint32_t*>(input), m_off + k_off);
                            const simd<bf16, FP4_TM * 16> b_tile = raw.template bit_cast_view<bf16>();
                            acc = xmx::dpas<8, 8, float, float, bf16, bf16>(acc, b_tile, a_tile);
                        }
                    }
                }
                simd<bf16, FP4_TN * FP4_TM> acc_bf = convert<bf16>(acc * s_out);
                simd<uint16_t, FP4_TN * FP4_TM> acc_u = acc_bf.template bit_cast_view<uint16_t>();
                auto acc2 = acc_u.template bit_cast_view<uint16_t, FP4_TN, FP4_TM>();
                #pragma unroll
                for (int m = 0; m < FP4_TM; m++) {
                    if (m >= mt) break;
                    const simd<uint16_t, FP4_TN> row = acc2.template select<FP4_TN, 1, 1, 1>(0, m);
                    block_store<uint16_t, FP4_TN>(
                        output + (size_t)(t0 + m0 + m) * nrows + n_base, row);
                }
            }
        });
    });
}

/// Routed-expert prefill grouped GEMM over chunks, FP4 (dtype 40), DPAS.
///   chunks_i32 : device i32 [num_chunks, 3] = (eid, t0, nt); rows [t0, t0+nt)
///   weight     : expert e row r at base + e*expert_stride + r*(ncols/64)*36
///   scale      : nullable f32 [n_experts]; output row of expert e *= scale[e]
///   input      : bf16 [total_rows, ncols]   output : bf16 [total_rows, nrows]
/// Needs ncols % 64 == 0 and nrows % 8 == 0 (else -4, nothing launched).
extern "C" LAIATH_API
int laiath_esimd_moe_fp4_chunked_bf16io(
    const void* chunks_i32, int num_chunks,
    const void* weight_base, long long expert_stride, int n_experts, const float* scale,
    const uint16_t* input, uint16_t* output, int nrows, int ncols, int dtype)
{
    if (num_chunks <= 0 || nrows <= 0) return 0;
    if (dtype != 40 || ncols <= 0 || (ncols % FP4_QK) != 0 || (nrows % FP4_TN) != 0) return -4;
    try {
        auto& q = get_queue();
        submit_fp4_chunked_dpas_bf16io<40>(q, (const int*)chunks_i32, num_chunks,
            (const uint8_t*)weight_base, expert_stride, n_experts, scale,
            input, output, nrows, ncols);
        return 0;
    } LAIATH_KQ_CATCH("fp4 chunked_bf16io")
}
#undef LAIATH_KQ_CATCH

// ============================================================================
// Gemma 4 grouped MoE at T rows (verify / draft rows): gate+up+GeGLU (Q4_K
// fused SOA, bf16 input) and down (Q5_1 / Q8_0 SOA), one launch each, no host
// read. Inputs come from laiath_moe_bucket_topk_active: flat_tokidx (token of
// bucket position p), expert_offset / expert_counts (rows of expert e are the
// positions [offset[e], offset[e] + counts[e])), active_experts / active_count
// (slot s -> expert, ascending expert id).
//
// ND-range (sized on host from known values, no device read):
//   work-groups = slots x row_tiles x row_blocks, LANES work-items each
//   slots      = min(n_experts, T * top_k)      slot >= active_count[0] exits
//   row_tiles  = ceil(T / TILE)                 tile past counts[e] exits
//   row_blocks = out_rows / (RPI * LANES)       RPI weight rows per work-item
// so the sessions and rows of the batch are parallel dimensions of the launch.
// The in-kernel loops are the K blocks (reduction axis) and the TILE rows of
// one tile with the weight loads hoisted out of them (register tile): each
// expert weight block is loaded and dequantized once per (block, weight row)
// and applied to every row of the tile.
//
// Row identity: for each (row, weight row) the accumulation is the pair
// kernel's, operation for operation (every SYCL TU is built with
// -ffp-contract=off and no reassociation, build.rs deterministic_fp_args):
//   gate+up : laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in_rows4
//             (esimd_q4k_dot_row_onein per block, chunks 0..3, lo then hi,
//             detail::sum per row, the same GeGLU expression)
//   Q8_0    : laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch
//             (8 rotating partial sums, d * detail::sum(w * in) per block)
//   Q5_1    : laiath_esimd_dequant_matvec_q5_1_soa_batched_perbatch
//             (same VL choice, reduce(in * w) per VL step into 8 rotating
//             partial sums)
// Tile rows share weight loads only, never a reduction; no DPAS. A row's
// result is therefore independent of which bucket position the atomic scatter
// of the bucket pass gave it. The per-expert down scale is not applied here:
// the router kernel already folded it into the top-k weights, as on the pair
// path. Row padding of a partial tile re-reads the tile's last valid row and
// stores nothing for it.
// ============================================================================

namespace g4_grouped {

constexpr int TILE   = 4;   // rows per register tile
constexpr int LANES  = 16;  // work-items per work-group
constexpr int GU_RPI = 2;   // gate+up weight rows (per half) per work-item
constexpr int DN_RPI = 4;   // down weight rows per work-item

struct Grid {
    int64_t slots = 0, tiles = 0, row_blocks = 0;
    int64_t groups() const { return slots * tiles * row_blocks; }
    int64_t items() const { return groups() * LANES; }
};

// One helper for the launch and for the `_items` queries (C-ITEMS).
static inline bool grid_of(int T, int top_k, int n_experts, int out_rows, int rpi, Grid& g)
{
    if (T <= 0 || top_k <= 0 || n_experts <= 0 || out_rows <= 0) return false;
    if (out_rows % (rpi * LANES) != 0) return false;
    const int64_t pairs = (int64_t)T * (int64_t)top_k;
    g.slots      = pairs < (int64_t)n_experts ? pairs : (int64_t)n_experts;
    g.tiles      = ((int64_t)T + TILE - 1) / TILE;
    g.row_blocks = out_rows / (rpi * LANES);
    return true;
}

static inline bool gate_up_shape_ok(int hidden, int rows_half)
{
    return hidden > 0 && (hidden % QK_K) == 0 && rows_half > 0;
}

// Q5_1 VL, the same choice as laiath_esimd_dequant_matvec_q5_1_soa_batched_perbatch.
static inline int q5_1_vl(int ncols)
{
    if (ncols >= 512 && (ncols % 512) == 0) return 512;
    if (ncols >= 256 && (ncols % 256) == 0) return 256;
    if (ncols >= 128 && (ncols % 128) == 0) return 128;
    if (ncols >= 64 && (ncols % 64) == 0) return 64;
    return 0;
}

// Work-group decode shared by the three kernels. Returns false when the
// work-group has no rows (slot past the active count, or tile past the
// expert's rows). Uniform over the work-group.
struct TileRows {
    int e;
    int nvalid;
    int pos[TILE];
};

static inline bool decode_tile(int64_t wg, int64_t tiles, int64_t row_blocks,
                               const int* expert_offset, const int* expert_counts,
                               const int* active_experts, const int* active_count,
                               int& rb, TileRows& tr)
{
    rb = (int)(wg % row_blocks);
    const int64_t rest = wg / row_blocks;
    const int tile = (int)(rest % tiles);
    const int slot = (int)(rest / tiles);
    if (slot >= active_count[0]) return false;
    tr.e = active_experts[slot];
    const int cnt = expert_counts[tr.e];
    const int r0 = tile * TILE;
    if (r0 >= cnt) return false;
    const int left = cnt - r0;
    tr.nvalid = left < TILE ? left : TILE;
    const int pbase = expert_offset[tr.e] + r0;
    #pragma unroll
    for (int t = 0; t < TILE; t++) tr.pos[t] = pbase + (t < tr.nvalid ? t : tr.nvalid - 1);
    return true;
}

} // namespace g4_grouped

extern "C" LAIATH_API
int64_t laiath_esimd_moe_grouped_gate_up_geglu_q4k_soa_bf16in_items(
    const void* /*fused_d*/, const void* /*fused_dmin*/,
    const void* /*fused_scales*/, const void* /*fused_qs*/,
    const uint16_t* /*x_bf16*/, const int* /*flat_tokidx*/,
    const int* /*expert_offset*/, const int* /*expert_counts*/,
    const int* /*active_experts*/, const int* /*active_count*/,
    float* /*output*/,
    int T, int top_k, int n_experts, int hidden, int rows_half)
{
    using namespace g4_grouped;
    Grid g;
    if (!gate_up_shape_ok(hidden, rows_half) || !grid_of(T, top_k, n_experts, rows_half, GU_RPI, g)) return -4;
    return g.items();
}

// Grouped Q4_K fused gate+up + GeGLU, bf16 input.
//   fused_*      : ffn_gate_up_exps SOA (d, dmin fp16 per block, 12 scale
//                  bytes, 128 qs bytes); gate row r of expert e is block row
//                  e*2*rows_half + r, up row is e*2*rows_half + rows_half + r
//   x_bf16       : [T, hidden] bf16 rows; bucket position p reads row
//                  flat_tokidx[p]
//   output       : f32 [T*top_k, rows_half], row p = bucket position p
// Needs hidden % 256 == 0 and rows_half % (GU_RPI*LANES) == 0, else -4.
extern "C" LAIATH_API
int laiath_esimd_moe_grouped_gate_up_geglu_q4k_soa_bf16in(
    const void* fused_d, const void* fused_dmin,
    const void* fused_scales, const void* fused_qs,
    const uint16_t* x_bf16, const int* flat_tokidx,
    const int* expert_offset, const int* expert_counts,
    const int* active_experts, const int* active_count,
    float* output,
    int T, int top_k, int n_experts, int hidden, int rows_half)
{
    using namespace g4_grouped;
    Grid g;
    if (!gate_up_shape_ok(hidden, rows_half) || !grid_of(T, top_k, n_experts, rows_half, GU_RPI, g)) return -4;
    if (!fused_d || !fused_dmin || !fused_scales || !fused_qs || !x_bf16 || !flat_tokidx ||
        !expert_offset || !expert_counts || !active_experts || !active_count || !output) return -4;
    try {
        auto& queue = get_queue();
        const sycl::half* fd    = (const sycl::half*)fused_d;
        const sycl::half* fdmin = (const sycl::half*)fused_dmin;
        const uint8_t*    fsc   = (const uint8_t*)fused_scales;
        const uint8_t*    fqs   = (const uint8_t*)fused_qs;
        const bf16*       in_bf = reinterpret_cast<const bf16*>(x_bf16);
        const int ncols = hidden;
        const int blocks_per_row = ncols / QK_K;
        const int rows_full = 2 * rows_half;
        const int64_t tiles = g.tiles, row_blocks = g.row_blocks;

        constexpr float K_SQRT_2_OVER_PI = 0.7978845608028654f;
        constexpr float K_GELU_C         = 0.044715f;

        LAIATH_COUNT_SUBMIT();
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>((size_t)g.items(), LANES),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    int rb;
                    TileRows tr;
                    if (!decode_tile((int64_t)it.get_group(0), tiles, row_blocks,
                                     expert_offset, expert_counts, active_experts, active_count,
                                     rb, tr)) return;
                    const int lane = (int)it.get_local_id(0);
                    const int local_row0 = (rb * LANES + lane) * GU_RPI;

                    const bf16* in_t[TILE];
                    #pragma unroll
                    for (int t = 0; t < TILE; t++)
                        in_t[t] = in_bf + (size_t)flat_tokidx[tr.pos[t]] * ncols;

                    simd<float, 32> gate_acc[GU_RPI][TILE];
                    simd<float, 32> up_acc[GU_RPI][TILE];
                    #pragma unroll
                    for (int r = 0; r < GU_RPI; r++) {
                        #pragma unroll
                        for (int t = 0; t < TILE; t++) { gate_acc[r][t] = 0.0f; up_acc[r][t] = 0.0f; }
                    }

                    // K blocks (reduction axis).
                    for (int b = 0; b < blocks_per_row; b++) {
                        const int col = b * QK_K;
                        size_t gate_blk[GU_RPI], up_blk[GU_RPI];
                        float gd[GU_RPI], gdmin[GU_RPI], ud[GU_RPI], udmin[GU_RPI];
                        float gsc[GU_RPI][8], gmn[GU_RPI][8], usc[GU_RPI][8], umn[GU_RPI][8];
                        #pragma unroll
                        for (int r = 0; r < GU_RPI; r++) {
                            const int local_row = local_row0 + r;
                            gate_blk[r] = (size_t)(tr.e * rows_full + local_row) * blocks_per_row + b;
                            up_blk[r]   = (size_t)(tr.e * rows_full + rows_half + local_row) * blocks_per_row + b;
                            gd[r]    = (float)(fd[gate_blk[r]]);
                            gdmin[r] = (float)(fdmin[gate_blk[r]]);
                            ud[r]    = (float)(fd[up_blk[r]]);
                            udmin[r] = (float)(fdmin[up_blk[r]]);
                            decode_q4k_scales(fsc + gate_blk[r] * 12, gsc[r], gmn[r]);
                            decode_q4k_scales(fsc + up_blk[r] * 12,   usc[r], umn[r]);
                        }
                        // The 4 chunks of the block in the pair kernel's order.
                        #pragma unroll
                        for (int c = 0; c < 4; c++) {
                            const int is_lo = 2 * c, is_hi = 2 * c + 1;
                            simd<float, 32> in_lo[TILE], in_hi[TILE];
                            #pragma unroll
                            for (int t = 0; t < TILE; t++) {
                                in_lo[t] = block_load<bf16, 32>(in_t[t] + col + is_lo * 32);
                                in_hi[t] = block_load<bf16, 32>(in_t[t] + col + is_hi * 32);
                            }
                            #pragma unroll
                            for (int r = 0; r < GU_RPI; r++) {
                                float g_d_sc_lo = gd[r] * gsc[r][is_lo], g_d_mn_lo = gdmin[r] * gmn[r][is_lo];
                                float g_d_sc_hi = gd[r] * gsc[r][is_hi], g_d_mn_hi = gdmin[r] * gmn[r][is_hi];
                                float u_d_sc_lo = ud[r] * usc[r][is_lo], u_d_mn_lo = udmin[r] * umn[r][is_lo];
                                float u_d_sc_hi = ud[r] * usc[r][is_hi], u_d_mn_hi = udmin[r] * umn[r][is_hi];
                                simd<uint8_t, 32> gpacked = block_load<uint8_t, 32>(fqs + gate_blk[r] * 128 + c * 32, properties{alignment<32>});
                                simd<uint8_t, 32> upacked = block_load<uint8_t, 32>(fqs + up_blk[r] * 128 + c * 32, properties{alignment<32>});
                                simd<float, 32> g_lo = convert<float>(simd<int32_t, 32>(gpacked & 0x0F));
                                simd<float, 32> g_hi = convert<float>(simd<int32_t, 32>((gpacked >> 4) & 0x0F));
                                simd<float, 32> u_lo = convert<float>(simd<int32_t, 32>(upacked & 0x0F));
                                simd<float, 32> u_hi = convert<float>(simd<int32_t, 32>((upacked >> 4) & 0x0F));
                                g_lo = g_lo * g_d_sc_lo - g_d_mn_lo;  g_hi = g_hi * g_d_sc_hi - g_d_mn_hi;
                                u_lo = u_lo * u_d_sc_lo - u_d_mn_lo;  u_hi = u_hi * u_d_sc_hi - u_d_mn_hi;
                                // Register tile: the dequantized block row is
                                // applied to every row of the tile.
                                #pragma unroll
                                for (int t = 0; t < TILE; t++) {
                                    gate_acc[r][t] += g_lo * in_lo[t];  gate_acc[r][t] += g_hi * in_hi[t];
                                    up_acc[r][t]   += u_lo * in_lo[t];  up_acc[r][t]   += u_hi * in_hi[t];
                                }
                            }
                        }
                    }

                    #pragma unroll
                    for (int t = 0; t < TILE; t++) {
                        if (t >= tr.nvalid) break;
                        float* out_row = output + (size_t)tr.pos[t] * rows_half;
                        #pragma unroll
                        for (int r = 0; r < GU_RPI; r++) {
                            float gate = detail::sum<float, float, 32>(gate_acc[r][t]);
                            float up   = detail::sum<float, float, 32>(up_acc[r][t]);

                            float arg = K_SQRT_2_OVER_PI * (gate + K_GELU_C * gate * gate * gate);
                            float ax = arg < 0.0f ? -arg : arg;
                            if (ax > 20.0f) ax = 20.0f;
                            float ev = sycl::exp(2.0f * ax);
                            float th0 = 1.0f - 2.0f / (ev + 1.0f);
                            float th = arg < 0.0f ? -th0 : th0;
                            float gelu_gate = 0.5f * gate * (1.0f + th);

                            out_row[local_row0 + r] = gelu_gate * up;
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_grouped_gate_up_geglu_q4k_soa_bf16in error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_grouped_gate_up_geglu_q4k_soa_bf16in error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_grouped_gate_up_geglu_q4k_soa_bf16in unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int64_t laiath_esimd_moe_grouped_down_q8_0_soa_items(
    const void* /*scales*/, const void* /*values*/,
    const float* /*input*/,
    const int* /*expert_offset*/, const int* /*expert_counts*/,
    const int* /*active_experts*/, const int* /*active_count*/,
    float* /*output*/,
    int T, int top_k, int n_experts, int hidden, int inter)
{
    using namespace g4_grouped;
    Grid g;
    if (inter <= 0 || (inter % QK8_0) != 0 || !grid_of(T, top_k, n_experts, hidden, DN_RPI, g)) return -4;
    return g.items();
}

// Grouped Q8_0 down.
//   scales/values : ffn_down_exps SOA (fp16 per block, 32 int8 per block);
//                   row r of expert e is block row e*hidden + r
//   input         : f32 [T*top_k, inter], row p = bucket position p
//   output        : f32 [T*top_k, hidden], row p = bucket position p
// Needs inter % 32 == 0 and hidden % (DN_RPI*LANES) == 0, else -4.
extern "C" LAIATH_API
int laiath_esimd_moe_grouped_down_q8_0_soa(
    const void* scales, const void* values,
    const float* input,
    const int* expert_offset, const int* expert_counts,
    const int* active_experts, const int* active_count,
    float* output,
    int T, int top_k, int n_experts, int hidden, int inter)
{
    using namespace g4_grouped;
    Grid g;
    if (inter <= 0 || (inter % QK8_0) != 0 || !grid_of(T, top_k, n_experts, hidden, DN_RPI, g)) return -4;
    if (!scales || !values || !input || !expert_offset || !expert_counts ||
        !active_experts || !active_count || !output) return -4;
    try {
        auto& queue = get_queue();
        const sycl::half* sc_g = (const sycl::half*)scales;
        const int8_t*     vl_g = (const int8_t*)values;
        const int nrows = hidden, ncols = inter;
        const int blocks_per_row = ncols / QK8_0;
        const int64_t tiles = g.tiles, row_blocks = g.row_blocks;

        LAIATH_COUNT_SUBMIT();
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>((size_t)g.items(), LANES),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    int rb;
                    TileRows tr;
                    if (!decode_tile((int64_t)it.get_group(0), tiles, row_blocks,
                                     expert_offset, expert_counts, active_experts, active_count,
                                     rb, tr)) return;
                    const int lane = (int)it.get_local_id(0);
                    const int local_row0 = (rb * LANES + lane) * DN_RPI;

                    const float* in_t[TILE];
                    #pragma unroll
                    for (int t = 0; t < TILE; t++) in_t[t] = input + (size_t)tr.pos[t] * ncols;

                    simd<float, 8> partial_sums[DN_RPI][TILE];
                    #pragma unroll
                    for (int r = 0; r < DN_RPI; r++) {
                        #pragma unroll
                        for (int t = 0; t < TILE; t++) partial_sums[r][t] = 0.0f;
                    }

                    // K blocks (reduction axis); acc_idx = b & 7 as in the pair kernel.
                    int acc_idx = 0;
                    #pragma unroll 1
                    for (int b = 0; b < blocks_per_row; b++) {
                        simd<float, 32> in_v[TILE];
                        #pragma unroll
                        for (int t = 0; t < TILE; t++) in_v[t] = block_load<float, 32>(in_t[t] + b * QK8_0);
                        #pragma unroll
                        for (int r = 0; r < DN_RPI; r++) {
                            const size_t blk = (size_t)(tr.e * nrows + local_row0 + r) * blocks_per_row + b;
                            float d = (float)(sc_g[blk]);
                            simd<int8_t, 32> qs = block_load<int8_t, 32>(
                                vl_g + blk * QK8_0, properties{alignment<1>});
                            simd<float, 32> w_f = convert<float>(qs);
                            #pragma unroll
                            for (int t = 0; t < TILE; t++) {
                                partial_sums[r][t][acc_idx] +=
                                    d * detail::sum<float, float, 32>(w_f * in_v[t]);
                            }
                        }
                        acc_idx = (acc_idx + 1) & 0x7;
                    }

                    #pragma unroll
                    for (int t = 0; t < TILE; t++) {
                        if (t >= tr.nvalid) break;
                        float* out_row = output + (size_t)tr.pos[t] * nrows;
                        #pragma unroll
                        for (int r = 0; r < DN_RPI; r++) {
                            float sum = reduce<float>(partial_sums[r][t], std::plus<>());
                            out_row[local_row0 + r] = sum;
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_grouped_down_q8_0_soa error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_grouped_down_q8_0_soa error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_grouped_down_q8_0_soa unknown foreign exception\n");
        return -3;
    }
}

// Grouped Q5_1 down body, VL as the pair kernel picks it.
template<int VL>
static inline void submit_moe_grouped_down_q5_1_soa(
    sycl::queue& queue,
    const sycl::half* d_g, const sycl::half* m_g,
    const uint8_t* qh_g,  const uint8_t* qs_g,
    const float* input_base,
    const int* expert_offset, const int* expert_counts,
    const int* active_experts, const int* active_count,
    float* output_base,
    int nrows, int ncols, const g4_grouped::Grid& g)
{
    using namespace g4_grouped;
    static_assert(VL >= 64 && VL % 64 == 0, "Q5_1 VL must be a multiple of 64 (the pair kernel's choices)");
    constexpr int BLOCKS_PER_ITER = VL / 32;
    // Hoist the tile's input chunk out of the weight-row loop when it fits
    // in registers (Gemma 4: inter 704 -> VL 64); reload it per row above.
    constexpr bool HOIST_IN = (VL <= 128);
    const int blocks_per_row = ncols / 32;
    const int64_t tiles = g.tiles, row_blocks = g.row_blocks;

    LAIATH_COUNT_SUBMIT();
    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>((size_t)g.items(), LANES),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                int rb;
                TileRows tr;
                if (!decode_tile((int64_t)it.get_group(0), tiles, row_blocks,
                                 expert_offset, expert_counts, active_experts, active_count,
                                 rb, tr)) return;
                const int lane = (int)it.get_local_id(0);
                const int local_row0 = (rb * LANES + lane) * DN_RPI;

                const float* in_t[TILE];
                #pragma unroll
                for (int t = 0; t < TILE; t++) in_t[t] = input_base + (size_t)tr.pos[t] * ncols;

                simd<float, 8> partial[DN_RPI][TILE];
                #pragma unroll
                for (int r = 0; r < DN_RPI; r++) {
                    #pragma unroll
                    for (int t = 0; t < TILE; t++) partial[r][t] = 0.0f;
                }
                int acc_idx = 0;

                // K steps of VL (reduction axis).
                for (int k_base = 0; k_base < ncols; k_base += VL) {
                    const int blk_base = k_base / 32;

                    simd<float, VL> in_h[HOIST_IN ? TILE : 1];
                    if constexpr (HOIST_IN) {
                        #pragma unroll
                        for (int t = 0; t < TILE; t++) {
                            #pragma unroll
                            for (int c = 0; c < VL / 64; c++) {
                                in_h[t].template select<64, 1>(c * 64) =
                                    block_load<float, 64>(in_t[t] + k_base + c * 64);
                            }
                        }
                    }

                    #pragma unroll
                    for (int r = 0; r < DN_RPI; r++) {
                        const int local_row = local_row0 + r;
                        const size_t scale_row_off = (size_t)tr.e * nrows * blocks_per_row
                                                   + (size_t)local_row * blocks_per_row;
                        const size_t qh_row_off    = scale_row_off * 4;
                        const size_t qs_row_off    = scale_row_off * 16;

                        simd<uint8_t, VL/2>            p_qs = block_load<uint8_t, VL/2>(
                            qs_g + qs_row_off + blk_base * 16);
                        simd<uint8_t, VL/8>            p_qh = block_load<uint8_t, VL/8>(
                            qh_g + qh_row_off + blk_base * 4);
                        simd<sycl::half, BLOCKS_PER_ITER> sd = block_load<sycl::half, BLOCKS_PER_ITER>(
                            d_g + scale_row_off + blk_base);
                        simd<sycl::half, BLOCKS_PER_ITER> sm = block_load<sycl::half, BLOCKS_PER_ITER>(
                            m_g + scale_row_off + blk_base);

                        simd<float, VL> w_f;
                        #pragma unroll
                        for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                            sycl::half sd_h = sd[b];
                            sycl::half sm_h = sm[b];
                            float d = (float)sd_h;
                            float m = (float)sm_h;
                            auto pb_qs = p_qs.template select<16, 1>(b * 16);
                            auto pb_qh = p_qh.template select<4, 1>(b * 4);
                            simd<int32_t, 16> lo_n = simd<int32_t, 16>(pb_qs & 0x0F);
                            simd<int32_t, 16> hi_n = simd<int32_t, 16>((pb_qs >> 4) & 0x0F);
                            uint32_t qh_u32 = (uint32_t)pb_qh[0]
                                            | ((uint32_t)pb_qh[1] << 8)
                                            | ((uint32_t)pb_qh[2] << 16)
                                            | ((uint32_t)pb_qh[3] << 24);
                            simd<int32_t, 16> bit_idx_lo(0, 1);
                            simd<int32_t, 16> bit_idx_hi = bit_idx_lo + 16;
                            simd<int32_t, 16> qh_lo_bit = (simd<int32_t, 16>((int32_t)qh_u32) >> bit_idx_lo) & 0x01;
                            simd<int32_t, 16> qh_hi_bit = (simd<int32_t, 16>((int32_t)qh_u32) >> bit_idx_hi) & 0x01;
                            simd<int32_t, 16> q5_lo = lo_n | (qh_lo_bit << 4);
                            simd<int32_t, 16> q5_hi = hi_n | (qh_hi_bit << 4);
                            simd<float, 16> lo = convert<float>(q5_lo) * d + m;
                            simd<float, 16> hi = convert<float>(q5_hi) * d + m;
                            w_f.template select<16, 1>(b * 32 +  0) = lo;
                            w_f.template select<16, 1>(b * 32 + 16) = hi;
                        }

                        // Register tile: the dequantized weights serve every
                        // row of the tile.
                        #pragma unroll
                        for (int t = 0; t < TILE; t++) {
                            simd<float, VL> in_f;
                            if constexpr (HOIST_IN) {
                                in_f = in_h[t];
                            } else {
                                #pragma unroll
                                for (int c = 0; c < VL / 64; c++) {
                                    in_f.template select<64, 1>(c * 64) =
                                        block_load<float, 64>(in_t[t] + k_base + c * 64);
                                }
                            }
                            partial[r][t][acc_idx] += reduce<float>(in_f * w_f, std::plus<>());
                        }
                    }
                    acc_idx = (acc_idx + 1) & 0x7;
                }

                #pragma unroll
                for (int t = 0; t < TILE; t++) {
                    if (t >= tr.nvalid) break;
                    float* out_row = output_base + (size_t)tr.pos[t] * nrows;
                    #pragma unroll
                    for (int r = 0; r < DN_RPI; r++)
                        out_row[local_row0 + r] = reduce<float>(partial[r][t], std::plus<>());
                }
            });
    });
}

extern "C" LAIATH_API
int64_t laiath_esimd_moe_grouped_down_q5_1_soa_items(
    const void* /*d*/, const void* /*m*/, const void* /*qh*/, const void* /*qs*/,
    const float* /*input*/,
    const int* /*expert_offset*/, const int* /*expert_counts*/,
    const int* /*active_experts*/, const int* /*active_count*/,
    float* /*output*/,
    int T, int top_k, int n_experts, int hidden, int inter)
{
    using namespace g4_grouped;
    Grid g;
    if (q5_1_vl(inter) == 0 || !grid_of(T, top_k, n_experts, hidden, DN_RPI, g)) return -4;
    return g.items();
}

// Grouped Q5_1 down.
//   d, m, qh, qs : ffn_down_exps SOA (fp16 d and m per block, 4 qh bytes,
//                  16 qs bytes); row r of expert e is block row e*hidden + r
//   input        : f32 [T*top_k, inter], row p = bucket position p
//   output       : f32 [T*top_k, hidden], row p = bucket position p
// Needs inter a multiple of 64 and hidden % (DN_RPI*LANES) == 0, else -4.
extern "C" LAIATH_API
int laiath_esimd_moe_grouped_down_q5_1_soa(
    const void* d, const void* m, const void* qh, const void* qs,
    const float* input,
    const int* expert_offset, const int* expert_counts,
    const int* active_experts, const int* active_count,
    float* output,
    int T, int top_k, int n_experts, int hidden, int inter)
{
    using namespace g4_grouped;
    Grid g;
    const int vl = q5_1_vl(inter);
    if (vl == 0 || !grid_of(T, top_k, n_experts, hidden, DN_RPI, g)) return -4;
    if (!d || !m || !qh || !qs || !input || !expert_offset || !expert_counts ||
        !active_experts || !active_count || !output) return -4;
    try {
        auto& queue = get_queue();
        const sycl::half* d_g  = (const sycl::half*)d;
        const sycl::half* m_g  = (const sycl::half*)m;
        const uint8_t*    qh_g = (const uint8_t*)qh;
        const uint8_t*    qs_g = (const uint8_t*)qs;
        switch (vl) {
        case 512: submit_moe_grouped_down_q5_1_soa<512>(queue, d_g, m_g, qh_g, qs_g, input, expert_offset,
                      expert_counts, active_experts, active_count, output, hidden, inter, g); break;
        case 256: submit_moe_grouped_down_q5_1_soa<256>(queue, d_g, m_g, qh_g, qs_g, input, expert_offset,
                      expert_counts, active_experts, active_count, output, hidden, inter, g); break;
        case 128: submit_moe_grouped_down_q5_1_soa<128>(queue, d_g, m_g, qh_g, qs_g, input, expert_offset,
                      expert_counts, active_experts, active_count, output, hidden, inter, g); break;
        default:  submit_moe_grouped_down_q5_1_soa<64>(queue, d_g, m_g, qh_g, qs_g, input, expert_offset,
                      expert_counts, active_experts, active_count, output, hidden, inter, g); break;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_grouped_down_q5_1_soa error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_grouped_down_q5_1_soa error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_moe_grouped_down_q5_1_soa unknown foreign exception\n");
        return -3;
    }
}
