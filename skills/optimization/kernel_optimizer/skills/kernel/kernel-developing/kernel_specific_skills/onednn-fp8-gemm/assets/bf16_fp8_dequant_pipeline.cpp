// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// BF16 × FP8 GEMM with ESIMD dequant + OneDNN BF16 matmul pipeline
//
// Pipeline:
//   1. ESIMD kernel: B_bf16[N,K] = scale[N] * fp8_to_bf16(B_fp8[N,K])
//   2. OneDNN matmul: C[M,N] = A[M,K] × B^T[K,N]  (all BF16)
//
// This avoids the slow ocl:ref:any path for BF16×FP8 by splitting into:
//   - Fast ESIMD dequant (memory-bound, simple)
//   - Fast OneDNN BF16×BF16 matmul (if optimized kernel exists)
// =============================================================================

#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <thread>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace dnnl;
using namespace sycl::ext::intel::esimd;
namespace esimd = sycl::ext::intel::esimd;

// ─── BF16 type ──────────────────────────────────────────────────────────────
using bf16_storage = uint16_t;

static bf16_storage fp32_to_bf16(float val) {
    uint32_t bits;
    std::memcpy(&bits, &val, 4);
    uint32_t rounding = 0x7FFF + ((bits >> 16) & 1);
    bits += rounding;
    return (bf16_storage)(bits >> 16);
}

static float bf16_to_fp32(bf16_storage val) {
    uint32_t bits = (uint32_t)val << 16;
    float result;
    std::memcpy(&result, &bits, 4);
    return result;
}

// ─── FP8 E4M3 conversion ────────────────────────────────────────────────────
static uint8_t fp32_to_fp8_e4m3(float val) {
    const float FP8_MAX = 448.0f;
    val = std::max(-FP8_MAX, std::min(FP8_MAX, val));
    uint32_t bits;
    std::memcpy(&bits, &val, 4);
    uint8_t sign = (bits >> 31) & 1;
    int32_t exp  = ((bits >> 23) & 0xFF) - 127;
    uint32_t frac = bits & 0x7FFFFF;
    if (exp == -127 && frac == 0) return (uint8_t)(sign << 7);
    if (exp < -9) return (uint8_t)(sign << 7);
    int32_t fp8_exp = exp + 7;
    if (fp8_exp >= 15) return (uint8_t)((sign << 7) | 0x7E);
    uint8_t fp8_frac;
    if (fp8_exp <= 0) {
        int shift = 1 - fp8_exp;
        uint32_t full_frac = (1 << 23) | frac;
        full_frac >>= (shift + 20);
        fp8_frac = (uint8_t)(full_frac & 0x7);
        fp8_exp = 0;
    } else {
        fp8_frac = (uint8_t)((frac + (1 << 19)) >> 20);
        if (fp8_frac > 7) { fp8_frac = 0; fp8_exp++; }
        if (fp8_exp >= 15) return (uint8_t)((sign << 7) | 0x7E);
    }
    return (uint8_t)((sign << 7) | (fp8_exp << 3) | fp8_frac);
}

static float fp8_e4m3_to_fp32(uint8_t val) {
    uint8_t sign = (val >> 7) & 1;
    uint8_t exp  = (val >> 3) & 0xF;
    uint8_t frac = val & 0x7;
    float result;
    if (exp == 0 && frac == 0) {
        result = 0.0f;
    } else if (exp == 0) {
        result = std::ldexp((float)frac / 8.0f, -6);
    } else {
        result = std::ldexp(1.0f + (float)frac / 8.0f, (int)exp - 7);
    }
    return sign ? -result : result;
}

// ─── PTL constants (authoritative: skills/HW/xe3-ptl-12xe-b390/SKILL.md) ─────
// Locked 2100 MHz operating point: XMX ~50.4 TFLOPS, sustained BW ~104-105 GB/s.
// (Older runs used 55 TFLOPS / 112 GB/s pre-lock spec figures.)
constexpr double PTL_FP16_XMX_TFLOPS = 50.4;
constexpr double PTL_DRAM_BW_GBS     = 104.5;

// ─── Random init ────────────────────────────────────────────────────────────
static void rand_init_f32(float* ptr, size_t n, float scale = 0.5f, int seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (size_t i = 0; i < n; i++) {
        float v = dist(rng);
        if (std::abs(v) < 1e-4f) v = (v >= 0.f) ? 1e-4f : -1e-4f;
        ptr[i] = v;
    }
}

// ─── Quantize B[N,K] with per-N scale ───────────────────────────────────────
static void quantize_weights_per_n(const float* B_fp32, uint8_t* B_fp8,
                                    float* scales, int N, int K) {
    for (int n = 0; n < N; n++) {
        float amax = 0.0f;
        for (int k = 0; k < K; k++) {
            float v = std::abs(B_fp32[n * K + k]);
            if (v > amax) amax = v;
        }
        const float FP8_MAX = 448.0f;
        float s = (amax > 0.0f) ? (amax / FP8_MAX) : 1.0f;
        scales[n] = s;
        for (int k = 0; k < K; k++) {
            float v = B_fp32[n * K + k] / s;
            B_fp8[n * K + k] = fp32_to_fp8_e4m3(v);
        }
    }
}

// ─── CPU reference ──────────────────────────────────────────────────────────
static void cpu_gemm_transposed_ref(const float* A, const uint8_t* B_fp8,
                                     const float* scales, float* C,
                                     int M, int N, int K) {
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++) {
                float a_val = A[m * K + k];
                float b_val = fp8_e4m3_to_fp32(B_fp8[n * K + k]) * scales[n];
                acc += (double)a_val * (double)b_val;
            }
            C[m * N + n] = (float)acc;
        }
    }
}

// ─── Correctness check ──────────────────────────────────────────────────────
static bool check_correctness(const bf16_storage* gpu_out, const float* ref_out,
                              int M, int N, double threshold = 0.02) {
    int total = M * N;
    int nan_count = 0;
    double rms = 0.0, ref_rms = 0.0;
    int outlier_count = 0;

    for (int i = 0; i < total; i++) {
        float gpu_val = bf16_to_fp32(gpu_out[i]);
        float ref_val = ref_out[i];
        if (std::isnan(gpu_val)) { nan_count++; continue; }
        float diff = gpu_val - ref_val;
        rms     += (double)(diff * diff);
        ref_rms += (double)(ref_val * ref_val);
    }

    if (nan_count > 0) {
        printf("  FAIL: %d NaN values\n", nan_count);
        return false;
    }

    double rel_rms = std::sqrt(rms / (ref_rms + 1e-30));
    printf("  rel RMS error = %.4f%%\n", rel_rms * 100.0);

    for (int i = 0; i < total; i++) {
        float gpu_val = bf16_to_fp32(gpu_out[i]);
        float ref_val = ref_out[i];
        if (std::abs(ref_val) < 1e-3f) continue;
        float rel_err = std::abs(gpu_val - ref_val) / std::abs(ref_val);
        if (rel_err > 0.10f) outlier_count++;
    }
    printf("  Outliers (>10%%): %d / %d\n", outlier_count, total);

    bool pass = (rel_rms < threshold) && (outlier_count < total / 10);
    printf("  Correctness: %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

// =============================================================================
// ESIMD Dequant Kernel: B_bf16[N,K] = scale[N] * fp8_to_bf16(B_fp8[N,K])
// =============================================================================

// Original slow version (for reference)
template<int VEC_K = 16>
void run_esimd_dequant_slow(sycl::queue& q,
                       const uint8_t* d_B_fp8,
                       const float* d_scales,
                       bf16_storage* d_B_bf16,
                       int N, int K) {
    int K_chunks = (K + VEC_K - 1) / VEC_K;

    auto e = q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<2>(N, K_chunks),
            [=](sycl::item<2> item) [[intel::sycl_explicit_simd]] {
            int n = item.get_id(0);
            int k_chunk = item.get_id(1);
            int k_base = k_chunk * VEC_K;
            float scale = d_scales[n];
            simd<uint8_t, VEC_K> fp8_vec;
            simd<float, VEC_K> f32_vec;
            simd<bf16_storage, VEC_K> bf16_vec;
            int offset = n * K + k_base;
            if (k_base + VEC_K <= K) {
                fp8_vec = block_load<uint8_t, VEC_K>(d_B_fp8 + offset);
            } else {
                fp8_vec = 0;
                for (int i = 0; i < VEC_K && k_base + i < K; i++) {
                    fp8_vec[i] = d_B_fp8[offset + i];
                }
            }
            #pragma unroll
            for (int i = 0; i < VEC_K; i++) {
                uint8_t val = fp8_vec[i];
                uint8_t sign = (val >> 7) & 1;
                uint8_t exp  = (val >> 3) & 0xF;
                uint8_t frac = val & 0x7;
                float result;
                if (exp == 0 && frac == 0) {
                    result = 0.0f;
                } else if (exp == 0) {
                    result = (float)frac * (1.0f / 8.0f) * (1.0f / 64.0f);
                } else {
                    uint32_t f32_exp = (uint32_t)(exp - 7 + 127) << 23;
                    uint32_t f32_frac = (uint32_t)frac << 20;
                    uint32_t f32_bits = f32_exp | f32_frac;
                    float tmp;
                    std::memcpy(&tmp, &f32_bits, 4);
                    result = tmp;
                }
                if (sign) result = -result;
                f32_vec[i] = result * scale;
            }
            #pragma unroll
            for (int i = 0; i < VEC_K; i++) {
                uint32_t bits;
                float v = f32_vec[i];
                std::memcpy(&bits, &v, 4);
                uint32_t rounding = 0x7FFF + ((bits >> 16) & 1);
                bits += rounding;
                bf16_vec[i] = (bf16_storage)(bits >> 16);
            }
            if (k_base + VEC_K <= K) {
                block_store(d_B_bf16 + offset, bf16_vec);
            } else {
                for (int i = 0; i < VEC_K && k_base + i < K; i++) {
                    d_B_bf16[offset + i] = bf16_vec[i];
                }
            }
        });
    });
    e.wait();
}

// =============================================================================
// OPTIMIZED ESIMD Dequant Kernel
// =============================================================================
// Key optimizations:
// 1. Process 64 elements per work-item (more work per thread)
// 2. Vectorized FP8→FP32 conversion using SIMD bit manipulation
// 3. No conditionals in hot path (handle denorms with branchless math)
// 4. Fused scale multiply + BF16 conversion
// 5. Use 32-bit loads to maximize memory throughput
//
// FP8 E4M3 format: [sign:1][exp:4][mantissa:3], bias=7
// - exp=0, frac=0: zero
// - exp=0, frac!=0: denorm = (-1)^s * 2^(-6) * (frac/8)
// - exp!=0: norm = (-1)^s * 2^(exp-7) * (1 + frac/8)

template<int VEC_K = 64>
void run_esimd_dequant(sycl::queue& q,
                       const uint8_t* d_B_fp8,
                       const float* d_scales,
                       bf16_storage* d_B_bf16,
                       int N, int K) {
    // Ensure K is divisible by VEC_K for simplicity (4096 % 64 = 0)
    int K_chunks = K / VEC_K;

    auto e = q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<2>(N, K_chunks),
            [=](sycl::item<2> item) [[intel::sycl_explicit_simd]] {

            int n = item.get_id(0);
            int k_chunk = item.get_id(1);
            int k_base = k_chunk * VEC_K;
            int offset = n * K + k_base;

            // Load scale once, broadcast to SIMD
            float scale_val = d_scales[n];
            simd<float, VEC_K> scale_vec = scale_val;

            // Load FP8 data as bytes
            simd<uint8_t, VEC_K> fp8_bytes = block_load<uint8_t, VEC_K>(d_B_fp8 + offset);

            // Convert to uint32 for bit manipulation
            simd<uint32_t, VEC_K> fp8_u32 = convert<uint32_t>(fp8_bytes);

            // Extract FP8 fields using SIMD operations
            simd<uint32_t, VEC_K> sign_bits = (fp8_u32 >> 7) & 1;       // bit 7
            simd<uint32_t, VEC_K> exp_bits  = (fp8_u32 >> 3) & 0xF;     // bits 6:3
            simd<uint32_t, VEC_K> frac_bits = fp8_u32 & 0x7;            // bits 2:0

            // Build FP32 representation:
            // For normalized (exp != 0):
            //   f32_exp = exp - 7 + 127 = exp + 120
            //   f32_bits = (sign << 31) | (f32_exp << 23) | (frac << 20)
            //
            // For denormalized (exp == 0, frac != 0):
            //   value = 2^(-6) * (frac/8) = frac * 2^(-9) = frac * 2^(-9)
            //   We handle this by setting a small exponent and scaling
            //
            // For zero (exp == 0, frac == 0): result = 0

            // Compute FP32 exponent (add bias adjustment: -7 + 127 = +120)
            simd<uint32_t, VEC_K> f32_exp = exp_bits + 120;

            // Build FP32 bits for normalized case
            simd<uint32_t, VEC_K> f32_bits = (sign_bits << 31) | (f32_exp << 23) | (frac_bits << 20);

            // Reinterpret as float
            simd<float, VEC_K> f32_vec = f32_bits.template bit_cast_view<float>();

            // Handle denormalized and zero cases:
            // When exp=0: denorm value = frac * 2^(-9) = frac * 1.953125e-3
            // We computed f32_exp = 120, which gives 2^(120-127) = 2^(-7)
            // But for denorm, we need 2^(-6) * (frac/8) = frac * 2^(-9)
            // So we need to fix the denorm case

            // Create denorm values: frac * 2^(-9)
            simd<float, VEC_K> frac_f32 = convert<float>(frac_bits);
            constexpr float DENORM_SCALE = 1.0f / 512.0f;  // 2^(-9)
            simd<float, VEC_K> denorm_val = frac_f32 * DENORM_SCALE;

            // Apply sign to denorm
            simd<uint32_t, VEC_K> denorm_bits = denorm_val.template bit_cast_view<uint32_t>();
            denorm_bits = denorm_bits | (sign_bits << 31);
            denorm_val = denorm_bits.template bit_cast_view<float>();

            // Select: use denorm_val when exp==0, else use f32_vec
            simd_mask<VEC_K> is_denorm = (exp_bits == 0);
            f32_vec.merge(denorm_val, is_denorm);

            // Apply scale
            f32_vec = f32_vec * scale_vec;

            // Convert FP32 to BF16 with rounding
            simd<uint32_t, VEC_K> f32_as_u32 = f32_vec.template bit_cast_view<uint32_t>();

            // Round to nearest even: add 0x7FFF + (bit 16)
            simd<uint32_t, VEC_K> rounding = 0x7FFF + ((f32_as_u32 >> 16) & 1);
            f32_as_u32 = f32_as_u32 + rounding;

            // Extract upper 16 bits as BF16
            simd<uint32_t, VEC_K> bf16_u32 = f32_as_u32 >> 16;
            simd<bf16_storage, VEC_K> bf16_vec = convert<bf16_storage>(bf16_u32);

            // Store BF16 result
            block_store(d_B_bf16 + offset, bf16_vec);
        });
    });
    e.wait();
}

// Even more optimized version: process 128 elements per work-item
template<int ROWS_PER_WI = 1>
void run_esimd_dequant_v2(sycl::queue& q,
                          const uint8_t* d_B_fp8,
                          const float* d_scales,
                          bf16_storage* d_B_bf16,
                          int N, int K) {
    constexpr int VEC_K = 64;  // Process 64 elements at a time
    constexpr int CHUNKS_PER_WI = 2;  // Do 2 chunks per work-item = 128 elements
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

                // FP32 to BF16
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

// ─── Print roofline ─────────────────────────────────────────────────────────
static void print_roofline(int M, int N, int K, double dequant_ms, double gemm_ms,
                           double total_ms) {
    double flops  = 2.0 * M * N * K;
    double tflops = flops / (total_ms * 1e9);

    // Dequant traffic: read B_fp8[N,K] + scale[N], write B_bf16[N,K]
    double dequant_bytes = (double)N * K * 1 + (double)N * 4 + (double)N * K * 2;
    // GEMM traffic: read A[M,K] + B[N,K] + write C[M,N], all BF16
    double gemm_bytes = ((double)M * K + (double)N * K + (double)M * N) * 2;

    printf("\n=== Pipeline Roofline (PTL, BF16 with ESIMD dequant) ===\n");
    printf("  M=%d  N=%d  K=%d\n", M, N, K);
    printf("  ----- Timing breakdown -----\n");
    printf("    Dequant (ESIMD) : %.4f ms  (%.1f GB/s)\n",
           dequant_ms, dequant_bytes / (dequant_ms * 1e6));
    printf("    GEMM (OneDNN)   : %.4f ms\n", gemm_ms);
    printf("    Total           : %.4f ms\n", total_ms);
    printf("  ----- Performance -----\n");
    printf("    FLOPs           : %.2f GFLOP\n", flops / 1e9);
    printf("    Throughput      : %.2f TFLOPS\n", tflops);
    printf("    %% of 50.4T peak : %.1f%%\n", tflops / PTL_FP16_XMX_TFLOPS * 100.0);
}

int main(int argc, char** argv) {
    int M = 4096, N = 4096, K = 4096;
    bool run_verify = true;
    bool run_perf   = true;

    int pos = 0;
    for (int i = 1; i < argc; i++) {
        std::string arg(argv[i]);
        if (arg == "--no-verify") { run_verify = false; continue; }
        if (arg == "--no-perf")   { run_perf   = false; continue; }
        if (pos == 0) M = std::atoi(argv[i]);
        if (pos == 1) N = std::atoi(argv[i]);
        if (pos == 2) K = std::atoi(argv[i]);
        pos++;
    }

    printf("════════════════════════════════════════════════════════════════\n");
    printf(" BF16 × FP8 GEMM — ESIMD Dequant + OneDNN BF16 Matmul Pipeline\n");
    printf(" Intel PTL\n");
    printf("════════════════════════════════════════════════════════════════\n");
    printf("M=%d  N=%d  K=%d\n", M, N, K);
    printf("Pipeline: FP8→BF16 dequant (ESIMD) + BF16×BF16 matmul (OneDNN)\n\n");

    try {
        sycl::queue sycl_q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        printf("Device: %s\n",
               sycl_q.get_device().get_info<sycl::info::device::name>().c_str());

        engine eng = sycl_interop::make_engine(sycl_q.get_device(),
                                                sycl_q.get_context());
        stream strm = sycl_interop::make_stream(eng, sycl_q);

        // ─── Check if BF16×BF16 matmul is optimized ─────────────────────────
        printf("\n── Checking OneDNN BF16×BF16 support ──\n");
        {
            auto a_md = memory::desc({M, K}, memory::data_type::bf16,
                                      memory::format_tag::ab);
            auto b_md = memory::desc({K, N}, memory::data_type::bf16,
                                      memory::format_tag::ba);
            auto c_md = memory::desc({M, N}, memory::data_type::bf16,
                                      memory::format_tag::ab);

            auto matmul_pd = matmul::primitive_desc(eng, a_md, b_md, c_md);
            std::string impl_str = matmul_pd.impl_info_str();
            printf("  BF16×BF16 impl: %s\n", impl_str.c_str());

            if (impl_str.find("ref") != std::string::npos) {
                printf("  WARNING: BF16×BF16 also uses reference impl on this platform!\n");
                printf("  This approach won't help. Exiting.\n");
                return 1;
            }
            printf("  OK: Optimized BF16 kernel available.\n");
        }

        // ─── Prepare data ───────────────────────────────────────────────────
        std::vector<float> h_A_f32(M * K);
        std::vector<float> h_B_f32(N * K);
        rand_init_f32(h_A_f32.data(), h_A_f32.size(), 0.5f, 42);
        rand_init_f32(h_B_f32.data(), h_B_f32.size(), 0.5f, 137);

        // Quantize B
        std::vector<uint8_t> h_B_fp8(N * K);
        std::vector<float>   h_scales(N);
        quantize_weights_per_n(h_B_f32.data(), h_B_fp8.data(),
                                h_scales.data(), N, K);

        // Convert A to BF16
        std::vector<bf16_storage> h_A_bf16(M * K);
        for (size_t i = 0; i < h_A_f32.size(); i++)
            h_A_bf16[i] = fp32_to_bf16(h_A_f32[i]);

        printf("  Data prepared.\n");

        // ─── Correctness test (small size) ──────────────────────────────────
        if (run_verify) {
            int sM = 256, sN = 256, sK = 256;
            printf("\n── Correctness ULT (M=%d N=%d K=%d) ──\n", sM, sN, sK);

            std::vector<float>   s_A(sM * sK);
            std::vector<float>   s_B(sN * sK);
            std::vector<uint8_t> s_B_fp8(sN * sK);
            std::vector<float>   s_scales(sN);
            std::vector<float>   ref_C(sM * sN);

            rand_init_f32(s_A.data(), s_A.size(), 0.5f, 42);
            rand_init_f32(s_B.data(), s_B.size(), 0.5f, 137);
            quantize_weights_per_n(s_B.data(), s_B_fp8.data(),
                                    s_scales.data(), sN, sK);

            printf("  Computing CPU reference...\n");
            cpu_gemm_transposed_ref(s_A.data(), s_B_fp8.data(), s_scales.data(),
                                     ref_C.data(), sM, sN, sK);

            // Convert A to BF16
            std::vector<bf16_storage> s_A_bf16(sM * sK);
            for (size_t i = 0; i < s_A.size(); i++)
                s_A_bf16[i] = fp32_to_bf16(s_A[i]);

            // Allocate device memory
            auto* d_A     = sycl::malloc_device<bf16_storage>(sM * sK, sycl_q);
            auto* d_B_fp8 = sycl::malloc_device<uint8_t>(sN * sK, sycl_q);
            auto* d_B_bf16= sycl::malloc_device<bf16_storage>(sN * sK, sycl_q);
            auto* d_scales= sycl::malloc_device<float>(sN, sycl_q);
            auto* d_C     = sycl::malloc_device<bf16_storage>(sM * sN, sycl_q);

            sycl_q.memcpy(d_A, s_A_bf16.data(), sM * sK * sizeof(bf16_storage)).wait();
            sycl_q.memcpy(d_B_fp8, s_B_fp8.data(), sN * sK * sizeof(uint8_t)).wait();
            sycl_q.memcpy(d_scales, s_scales.data(), sN * sizeof(float)).wait();

            // Step 1: ESIMD dequant (use optimized version)
            printf("  Running ESIMD dequant (optimized)...\n");
            run_esimd_dequant<64>(sycl_q, d_B_fp8, d_scales, d_B_bf16, sN, sK);

            // Step 2: OneDNN BF16 matmul
            printf("  Running OneDNN BF16 matmul...\n");
            auto a_md = memory::desc({sM, sK}, memory::data_type::bf16,
                                      memory::format_tag::ab);
            auto b_md = memory::desc({sK, sN}, memory::data_type::bf16,
                                      memory::format_tag::ba);
            auto c_md = memory::desc({sM, sN}, memory::data_type::bf16,
                                      memory::format_tag::ab);

            auto matmul_pd = matmul::primitive_desc(eng, a_md, b_md, c_md);
            auto matmul_prim = matmul(matmul_pd);

            auto a_mem = sycl_interop::make_memory(a_md, eng,
                             sycl_interop::memory_kind::usm, d_A);
            auto b_mem = sycl_interop::make_memory(b_md, eng,
                             sycl_interop::memory_kind::usm, d_B_bf16);
            auto c_mem = sycl_interop::make_memory(c_md, eng,
                             sycl_interop::memory_kind::usm, d_C);

            matmul_prim.execute(strm, {
                {DNNL_ARG_SRC, a_mem},
                {DNNL_ARG_WEIGHTS, b_mem},
                {DNNL_ARG_DST, c_mem}
            });
            strm.wait();

            // Copy back and check
            std::vector<bf16_storage> h_C(sM * sN);
            sycl_q.memcpy(h_C.data(), d_C, sM * sN * sizeof(bf16_storage)).wait();

            check_correctness(h_C.data(), ref_C.data(), sM, sN, 0.02);

            sycl::free(d_A, sycl_q);
            sycl::free(d_B_fp8, sycl_q);
            sycl::free(d_B_bf16, sycl_q);
            sycl::free(d_scales, sycl_q);
            sycl::free(d_C, sycl_q);
        }

        // ─── Performance benchmark ──────────────────────────────────────────
        if (run_perf) {
            printf("\n── Performance Benchmark (M=%d N=%d K=%d) ──\n", M, N, K);

            // Allocate device memory
            auto* d_A     = sycl::malloc_device<bf16_storage>(M * K, sycl_q);
            auto* d_B_fp8 = sycl::malloc_device<uint8_t>(N * K, sycl_q);
            auto* d_B_bf16= sycl::malloc_device<bf16_storage>(N * K, sycl_q);
            auto* d_scales= sycl::malloc_device<float>(N, sycl_q);
            auto* d_C     = sycl::malloc_device<bf16_storage>(M * N, sycl_q);

            if (!d_A || !d_B_fp8 || !d_B_bf16 || !d_scales || !d_C) {
                printf("  ERROR: malloc_device failed\n");
                return 1;
            }

            sycl_q.memcpy(d_A, h_A_bf16.data(), M * K * sizeof(bf16_storage)).wait();
            sycl_q.memcpy(d_B_fp8, h_B_fp8.data(), N * K * sizeof(uint8_t)).wait();
            sycl_q.memcpy(d_scales, h_scales.data(), N * sizeof(float)).wait();

            // OneDNN matmul primitive
            auto a_md = memory::desc({M, K}, memory::data_type::bf16,
                                      memory::format_tag::ab);
            auto b_md = memory::desc({K, N}, memory::data_type::bf16,
                                      memory::format_tag::ba);
            auto c_md = memory::desc({M, N}, memory::data_type::bf16,
                                      memory::format_tag::ab);

            auto matmul_pd = matmul::primitive_desc(eng, a_md, b_md, c_md);
            auto matmul_prim = matmul(matmul_pd);

            auto a_mem = sycl_interop::make_memory(a_md, eng,
                             sycl_interop::memory_kind::usm, d_A);
            auto b_mem = sycl_interop::make_memory(b_md, eng,
                             sycl_interop::memory_kind::usm, d_B_bf16);
            auto c_mem = sycl_interop::make_memory(c_md, eng,
                             sycl_interop::memory_kind::usm, d_C);

            printf("  Sleeping 5 seconds...\n");
            fflush(stdout);
            std::this_thread::sleep_for(std::chrono::seconds(5));

            constexpr int WARMUP = 20;
            constexpr int NUM_ITERS = 1000;

            // Dequant traffic for roofline
            double dequant_bytes = (double)N * K * 1 + (double)N * 4 + (double)N * K * 2;

            // ─── Test SLOW dequant (baseline) ───────────────────────────────
            printf("\n  [1] Testing SLOW dequant (VEC_K=16, scalar conversion)...\n");
            for (int i = 0; i < WARMUP; i++) {
                run_esimd_dequant_slow<16>(sycl_q, d_B_fp8, d_scales, d_B_bf16, N, K);
            }
            sycl_q.wait();

            auto t0 = std::chrono::high_resolution_clock::now();
            for (int i = 0; i < NUM_ITERS; i++) {
                run_esimd_dequant_slow<16>(sycl_q, d_B_fp8, d_scales, d_B_bf16, N, K);
            }
            sycl_q.wait();
            auto t1 = std::chrono::high_resolution_clock::now();
            double slow_dequant_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / NUM_ITERS;
            double slow_bw = dequant_bytes / (slow_dequant_ms * 1e6);
            printf("      Time: %.4f ms  BW: %.1f GB/s (%.1f%% of 112)\n",
                   slow_dequant_ms, slow_bw, slow_bw / 112.0 * 100.0);

            // ─── Test OPTIMIZED dequant v1 (VEC_K=64, SIMD conversion) ──────
            printf("\n  [2] Testing OPTIMIZED dequant v1 (VEC_K=64, SIMD bit ops)...\n");
            for (int i = 0; i < WARMUP; i++) {
                run_esimd_dequant<64>(sycl_q, d_B_fp8, d_scales, d_B_bf16, N, K);
            }
            sycl_q.wait();

            t0 = std::chrono::high_resolution_clock::now();
            for (int i = 0; i < NUM_ITERS; i++) {
                run_esimd_dequant<64>(sycl_q, d_B_fp8, d_scales, d_B_bf16, N, K);
            }
            sycl_q.wait();
            t1 = std::chrono::high_resolution_clock::now();
            double opt1_dequant_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / NUM_ITERS;
            double opt1_bw = dequant_bytes / (opt1_dequant_ms * 1e6);
            printf("      Time: %.4f ms  BW: %.1f GB/s (%.1f%% of 112)\n",
                   opt1_dequant_ms, opt1_bw, opt1_bw / 112.0 * 100.0);
            printf("      Speedup vs slow: %.2fx\n", slow_dequant_ms / opt1_dequant_ms);

            // ─── Test OPTIMIZED dequant v2 (128 elements per WI) ────────────
            printf("\n  [3] Testing OPTIMIZED dequant v2 (128 elem/WI, 2 chunks)...\n");
            for (int i = 0; i < WARMUP; i++) {
                run_esimd_dequant_v2<1>(sycl_q, d_B_fp8, d_scales, d_B_bf16, N, K);
            }
            sycl_q.wait();

            t0 = std::chrono::high_resolution_clock::now();
            for (int i = 0; i < NUM_ITERS; i++) {
                run_esimd_dequant_v2<1>(sycl_q, d_B_fp8, d_scales, d_B_bf16, N, K);
            }
            sycl_q.wait();
            t1 = std::chrono::high_resolution_clock::now();
            double opt2_dequant_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / NUM_ITERS;
            double opt2_bw = dequant_bytes / (opt2_dequant_ms * 1e6);
            printf("      Time: %.4f ms  BW: %.1f GB/s (%.1f%% of 112)\n",
                   opt2_dequant_ms, opt2_bw, opt2_bw / 112.0 * 100.0);
            printf("      Speedup vs slow: %.2fx\n", slow_dequant_ms / opt2_dequant_ms);

            // ─── Time GEMM only ─────────────────────────────────────────────
            printf("\n  [4] Testing OneDNN BF16 GEMM...\n");
            for (int i = 0; i < WARMUP; i++) {
                matmul_prim.execute(strm, {
                    {DNNL_ARG_SRC, a_mem},
                    {DNNL_ARG_WEIGHTS, b_mem},
                    {DNNL_ARG_DST, c_mem}
                });
            }
            strm.wait();

            t0 = std::chrono::high_resolution_clock::now();
            for (int i = 0; i < NUM_ITERS; i++) {
                matmul_prim.execute(strm, {
                    {DNNL_ARG_SRC, a_mem},
                    {DNNL_ARG_WEIGHTS, b_mem},
                    {DNNL_ARG_DST, c_mem}
                });
            }
            strm.wait();
            t1 = std::chrono::high_resolution_clock::now();
            double gemm_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / NUM_ITERS;
            printf("      Time: %.4f ms\n", gemm_ms);

            // ─── Best pipeline summary ──────────────────────────────────────
            double best_dequant_ms = std::min({slow_dequant_ms, opt1_dequant_ms, opt2_dequant_ms});
            double total_ms = best_dequant_ms + gemm_ms;

            printf("\n  Warmup: %d iters,  Timed: %d iters\n", WARMUP, NUM_ITERS);
            print_roofline(M, N, K, best_dequant_ms, gemm_ms, total_ms);

            sycl::free(d_A, sycl_q);
            sycl::free(d_B_fp8, sycl_q);
            sycl::free(d_B_bf16, sycl_q);
            sycl::free(d_scales, sycl_q);
            sycl::free(d_C, sycl_q);
        }

        printf("\nDone.\n");
        return 0;

    } catch (const dnnl::error& e) {
        fprintf(stderr, "OneDNN error: %s (status=%d)\n", e.what(), (int)e.status);
        return 1;
    } catch (const sycl::exception& e) {
        fprintf(stderr, "SYCL error: %s\n", e.what());
        return 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
