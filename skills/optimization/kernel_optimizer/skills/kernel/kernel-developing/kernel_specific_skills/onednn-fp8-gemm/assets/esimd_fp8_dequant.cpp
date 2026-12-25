// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Optimized ESIMD FP8 E4M3 → BF16 Dequant Kernel
// B_bf16[N,K] = scale[N] * fp8_to_bf16(B_fp8[N,K])
//
// Example measurements on Xe3-PTL (N=K=4096) — evidence, not targets; re-measure
// per platform. % BW is vs the ~104.5 GB/s sustained figure (locked 2100 MHz,
// per skills/HW/xe3-ptl-12xe-b390/SKILL.md):
//   - Naive (VEC_K=16): 2.68 ms, 18.8 GB/s (18% BW)
//   - Optimized (VEC_K=64): 0.58 ms, 87.0 GB/s (83% BW) — 4.6x speedup
// =============================================================================

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

using namespace sycl::ext::intel::esimd;
using bf16_storage = uint16_t;

// =============================================================================
// Optimized Dequant Kernel
// =============================================================================
// Key optimizations:
// 1. VEC_K=64 elements per work-item (vs 16 in naive)
// 2. SIMD bit manipulation for FP8→FP32 (no scalar conditionals)
// 3. Branchless denorm handling with merge()
// 4. Fused scale multiply + BF16 conversion
//
// FP8 E4M3: [sign:1][exp:4][frac:3], bias=7
// - Zero: exp=0, frac=0
// - Denorm: exp=0, frac≠0 → value = (-1)^s × 2^(-6) × (frac/8)
// - Normal: exp≠0 → value = (-1)^s × 2^(exp-7) × (1 + frac/8)

template<int VEC_K = 64>
void esimd_fp8_to_bf16_dequant(
    sycl::queue& q,
    const uint8_t* __restrict d_B_fp8,   // [N, K] FP8 weights
    const float* __restrict d_scales,     // [N] per-row scales
    bf16_storage* __restrict d_B_bf16,    // [N, K] BF16 output
    int N, int K)
{
    // Assume K is divisible by VEC_K (e.g., 4096 % 64 = 0)
    int K_chunks = K / VEC_K;

    auto e = q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<2>(N, K_chunks),
            [=](sycl::item<2> item) [[intel::sycl_explicit_simd]] {

            int n = item.get_id(0);
            int k_chunk = item.get_id(1);
            int k_base = k_chunk * VEC_K;
            int offset = n * K + k_base;

            // Load scale once, broadcast
            float scale_val = d_scales[n];
            simd<float, VEC_K> scale_vec = scale_val;

            // Load FP8 data
            simd<uint8_t, VEC_K> fp8_bytes = block_load<uint8_t, VEC_K>(d_B_fp8 + offset);

            // Convert to uint32 for bit manipulation
            simd<uint32_t, VEC_K> fp8_u32 = convert<uint32_t>(fp8_bytes);

            // Extract FP8 fields
            simd<uint32_t, VEC_K> sign_bits = (fp8_u32 >> 7) & 1;
            simd<uint32_t, VEC_K> exp_bits  = (fp8_u32 >> 3) & 0xF;
            simd<uint32_t, VEC_K> frac_bits = fp8_u32 & 0x7;

            // Build FP32 for normalized case:
            // f32_exp = fp8_exp - 7 + 127 = fp8_exp + 120
            // f32_bits = (sign << 31) | (f32_exp << 23) | (frac << 20)
            simd<uint32_t, VEC_K> f32_exp = exp_bits + 120;
            simd<uint32_t, VEC_K> f32_bits = (sign_bits << 31) | (f32_exp << 23) | (frac_bits << 20);
            simd<float, VEC_K> f32_vec = f32_bits.template bit_cast_view<float>();

            // Handle denormalized case (exp=0):
            // denorm value = frac * 2^(-9) = frac / 512
            simd<float, VEC_K> frac_f32 = convert<float>(frac_bits);
            constexpr float DENORM_SCALE = 1.0f / 512.0f;  // 2^(-9)
            simd<float, VEC_K> denorm_val = frac_f32 * DENORM_SCALE;

            // Apply sign to denorm
            simd<uint32_t, VEC_K> denorm_bits = denorm_val.template bit_cast_view<uint32_t>();
            denorm_bits = denorm_bits | (sign_bits << 31);
            denorm_val = denorm_bits.template bit_cast_view<float>();

            // Merge: use denorm_val when exp==0, else use f32_vec
            simd_mask<VEC_K> is_denorm = (exp_bits == 0);
            f32_vec.merge(denorm_val, is_denorm);

            // Apply dequant scale
            f32_vec = f32_vec * scale_vec;

            // Convert FP32 to BF16 with round-to-nearest-even
            simd<uint32_t, VEC_K> f32_as_u32 = f32_vec.template bit_cast_view<uint32_t>();
            simd<uint32_t, VEC_K> rounding = 0x7FFF + ((f32_as_u32 >> 16) & 1);
            f32_as_u32 = f32_as_u32 + rounding;
            simd<uint32_t, VEC_K> bf16_u32 = f32_as_u32 >> 16;
            simd<bf16_storage, VEC_K> bf16_vec = convert<bf16_storage>(bf16_u32);

            // Store
            block_store(d_B_bf16 + offset, bf16_vec);
        });
    });
    e.wait();
}

// =============================================================================
// Version with 2 chunks per work-item (128 elements total)
// =============================================================================
template<int CHUNKS_PER_WI = 2>
void esimd_fp8_to_bf16_dequant_v2(
    sycl::queue& q,
    const uint8_t* __restrict d_B_fp8,
    const float* __restrict d_scales,
    bf16_storage* __restrict d_B_bf16,
    int N, int K)
{
    constexpr int VEC_K = 64;
    int K_wis = K / (VEC_K * CHUNKS_PER_WI);

    auto e = q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<2>(N, K_wis),
            [=](sycl::item<2> item) [[intel::sycl_explicit_simd]] {

            int n = item.get_id(0);
            int k_wi = item.get_id(1);
            int k_base = k_wi * VEC_K * CHUNKS_PER_WI;

            // Load scale once
            float scale_val = d_scales[n];
            simd<float, VEC_K> scale_vec = scale_val;

            #pragma unroll
            for (int chunk = 0; chunk < CHUNKS_PER_WI; chunk++) {
                int offset = n * K + k_base + chunk * VEC_K;

                // Load FP8
                simd<uint8_t, VEC_K> fp8_bytes = block_load<uint8_t, VEC_K>(d_B_fp8 + offset);
                simd<uint32_t, VEC_K> fp8_u32 = convert<uint32_t>(fp8_bytes);

                // Extract fields
                simd<uint32_t, VEC_K> sign_bits = (fp8_u32 >> 7) & 1;
                simd<uint32_t, VEC_K> exp_bits  = (fp8_u32 >> 3) & 0xF;
                simd<uint32_t, VEC_K> frac_bits = fp8_u32 & 0x7;

                // Build FP32 for normalized
                simd<uint32_t, VEC_K> f32_exp = exp_bits + 120;
                simd<uint32_t, VEC_K> f32_bits = (sign_bits << 31) | (f32_exp << 23) | (frac_bits << 20);
                simd<float, VEC_K> f32_vec = f32_bits.template bit_cast_view<float>();

                // Handle denorm
                simd<float, VEC_K> frac_f32 = convert<float>(frac_bits);
                simd<float, VEC_K> denorm_val = frac_f32 * (1.0f / 512.0f);
                simd<uint32_t, VEC_K> denorm_bits = denorm_val.template bit_cast_view<uint32_t>();
                denorm_bits = denorm_bits | (sign_bits << 31);
                denorm_val = denorm_bits.template bit_cast_view<float>();

                simd_mask<VEC_K> is_denorm = (exp_bits == 0);
                f32_vec.merge(denorm_val, is_denorm);

                // Scale
                f32_vec = f32_vec * scale_vec;

                // FP32 → BF16
                simd<uint32_t, VEC_K> f32_as_u32 = f32_vec.template bit_cast_view<uint32_t>();
                simd<uint32_t, VEC_K> rounding = 0x7FFF + ((f32_as_u32 >> 16) & 1);
                f32_as_u32 = f32_as_u32 + rounding;
                simd<uint32_t, VEC_K> bf16_u32 = f32_as_u32 >> 16;
                simd<bf16_storage, VEC_K> bf16_vec = convert<bf16_storage>(bf16_u32);

                // Store
                block_store(d_B_bf16 + offset, bf16_vec);
            }
        });
    });
    e.wait();
}

// =============================================================================
// Example usage
// =============================================================================
/*
#include <vector>

int main() {
    sycl::queue q(sycl::gpu_selector_v);

    int N = 4096, K = 4096;

    auto* d_B_fp8 = sycl::malloc_device<uint8_t>(N * K, q);
    auto* d_scales = sycl::malloc_device<float>(N, q);
    auto* d_B_bf16 = sycl::malloc_device<bf16_storage>(N * K, q);

    // ... initialize d_B_fp8 and d_scales ...

    // Run optimized dequant
    esimd_fp8_to_bf16_dequant<64>(q, d_B_fp8, d_scales, d_B_bf16, N, K);

    // Or use v2 for even better performance
    esimd_fp8_to_bf16_dequant_v2<2>(q, d_B_fp8, d_scales, d_B_bf16, N, K);

    sycl::free(d_B_fp8, q);
    sycl::free(d_scales, q);
    sycl::free(d_B_bf16, q);

    return 0;
}
*/

// Compile (use -device ptl for Xe3/PTL, -device bmg for Xe2/BMG):
// icpx esimd_fp8_dequant.cpp -o dequant.exe -fsycl -fsycl-targets=spir64_gen -Xs "-device <ptl|bmg>"
