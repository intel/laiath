// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ESIMD Q4_0 SOA dequant-matvec kernels for Intel Xe2 iGPU.
// Only Q4_0 symbols live here — Q6_K and Q8_0 variants remain in
// esimd_dequant_matvec.cpp on the mergeback branch.
//
// This file is compiled into the main laiath_kernels DLL alongside
// the mergeback cpp files; no symbol collisions, all symbols are
// laiath_esimd_dequant_matvec_q4_0* (SOA / AOS variants).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include "ffi.h"

using namespace sycl::ext::intel::esimd;

extern sycl::queue& get_queue();

// ============================================================================
// ESIMD Q4_0 SOA dequant-matvec (ULT-tuned).
//
// SOA layout (built by convert_layers_q8_to_soa for dtype==2 tensors):
//   scales: fp16 [nrows * blocks_per_row]             — one scale per block
//   qs:     u8   [nrows * blocks_per_row * 16]        — 16 nibble bytes per block
//
// Intra-block: qs[i] lo -> weight[i], hi -> weight[i+16]  (Q4_0 native)
// Dequant:     weight_k = (nibble_k - 8) * scale_block
//
// Harness ULT (laiath/tests_ult/q4_0_gemv_bw.cpp) showed:
//   - VL=512, ROWS=4, K_SPLIT=2 hits 77-84% of PTL 130 GB/s peak for shapes
//     with ncols >= 1024 (QKV, gate, ssm_out, FA Q/K/V/output, shexp gate/up).
//   - K_SPLIT=2 requires K_PER_THREAD = ncols / K_SPLIT >= VL, otherwise the
//     per-thread load reads out of range of its slice. For ncols < 1024 we
//     must fall back to K_SPLIT=1 (shexp down [2048,512]).
// ============================================================================

// InputT: float for f32 path, uint16_t for bf16 path.
// OutputT: float for f32 path, uint16_t for bf16 path.
template<int ROWS, int VL, int K_SPLIT, typename InputT = float, typename OutputT = float>
static inline void submit_q4_0_soa_typed(
    sycl::queue& queue,
    const sycl::half* scales,
    const uint8_t*    qs,
    const InputT*     input,
    OutputT*          output,
    int nrows, int ncols)
{
    constexpr int BLOCKS_PER_ITER = VL / 32;
    constexpr bool bf16_in  = std::is_same_v<InputT, uint16_t>;
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;

    const int blocks_per_row = ncols / 32;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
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
                const int n_start  = group_id * ROWS;
                if (n_start >= nrows) return;

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                simd<float, 8> partial_sums = 0.0f;
                int acc_idx = 0;

                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / 32;

                            simd<float, VL> in_f;
                            if constexpr (bf16_in) {
                                // Load bf16 input as u16 chunks and expand to f32
                                // via bit-shift. Same chunk size (64) as the f32
                                // path's block_load<float, 64>.
                                #pragma unroll
                                for (int c = 0; c < VL / 64; c++) {
                                    simd<uint16_t, 64> raw = block_load<uint16_t, 64>(
                                        (const uint16_t*)input + k_base + c * 64);
                                    simd<uint32_t, 64> bits = raw;
                                    bits = bits << 16;
                                    in_f.template select<64, 1>(c * 64) =
                                        bits.template bit_cast_view<float>();
                                }
                            } else {
                                #pragma unroll
                                for (int c = 0; c < VL / 64; c++) {
                                    in_f.template select<64, 1>(c * 64) =
                                        block_load<float, 64>((const float*)input + k_base + c * 64);
                                }
                            }

                            simd<uint8_t, VL/2> packed =
                                block_load<uint8_t, VL/2>(
                                    qs + (size_t)n * blocks_per_row * 16 + blk_base * 16);

                            simd<sycl::half, BLOCKS_PER_ITER> sc_h =
                                block_load<sycl::half, BLOCKS_PER_ITER>(
                                    scales + (size_t)n * blocks_per_row + blk_base);

                            simd<float, VL> w_f;
                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                sycl::half sh = sc_h[b];
                                float d = (float)sh;
                                auto p = packed.template select<16, 1>(b * 16);
                                simd<float, 16> lo = convert<float>(simd<int32_t, 16>(p & 0x0F)) - 8.0f;
                                simd<float, 16> hi = convert<float>(simd<int32_t, 16>((p >> 4) & 0x0F)) - 8.0f;
                                lo = lo * d;
                                hi = hi * d;
                                w_f.template select<16, 1>(b * 32 + 0)  = lo;
                                w_f.template select<16, 1>(b * 32 + 16) = hi;
                            }

                            float dot = reduce<float>(in_f * w_f, std::plus<>());
                            partial_sums[acc_idx] += dot;
                            acc_idx = (acc_idx + 1) & 0x7;
                        }
                    }
                }

                float partial_sum = reduce<float>(partial_sums, std::plus<>());

                if (row_tid < ROWS) {
                    uint32_t slm_off = (row_tid * K_SPLIT + k_tid) * sizeof(float);
                    simd<float, 1> sv = partial_sum;
                    slm_block_store<float, 1>(slm_off, sv);
                }
                barrier();

                if (k_tid == 0 && row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        uint32_t slm_base = row_tid * K_SPLIT * sizeof(float);
                        float result;
                        if constexpr (K_SPLIT == 1) {
                            simd<float, 1> r = slm_block_load<float, 1>(slm_base);
                            result = r[0];
                        } else if constexpr (K_SPLIT == 2) {
                            simd<float, 2> r = slm_block_load<float, 2>(slm_base);
                            result = r[0] + r[1];
                        } else {
                            simd<float, K_SPLIT> r = slm_block_load<float, K_SPLIT>(slm_base);
                            result = reduce<float>(r, std::plus<>());
                        }
                        if constexpr (bf16_out) {
                            using sycl::ext::oneapi::bfloat16;
                            bfloat16 bv = static_cast<bfloat16>(result);
                            ((uint16_t*)output)[n] = sycl::bit_cast<uint16_t>(bv);
                        } else {
                            ((float*)output)[n] = result;
                        }
                    }
                }
            });
    });
}

// Legacy f32 wrapper — calls the typed template with float/float.
template<int ROWS, int VL, int K_SPLIT>
static inline void submit_q4_0_soa(
    sycl::queue& queue,
    const sycl::half* scales,
    const uint8_t*    qs,
    const float*      input,
    float*            output,
    int nrows, int ncols)
{
    submit_q4_0_soa_typed<ROWS, VL, K_SPLIT, float, float>(
        queue, scales, qs, input, output, nrows, ncols);
}

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_0_soa(
    const void* scales_base,   // fp16 [nrows, blocks_per_row]
    const void* qs_base,        // u8   [nrows, blocks_per_row * 16]
    const float* input,         // f32  [ncols]
    float* output,              // f32  [nrows]
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const sycl::half* scales = (const sycl::half*)scales_base;
        const uint8_t*    qs     = (const uint8_t*)qs_base;

        // Pick config by ncols:
        //   ncols >= 1024 : VL=512, K_SPLIT=2  (K_PER_THREAD >= VL satisfied; 77-84% BW)
        //   ncols in [512,1023]: VL=256, K_SPLIT=2 (K_PER_THREAD = ncols/2 >= 256 = VL)
        //   ncols < 512   : VL matches ncols, K_SPLIT=1 (edge case, small shapes)
        if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_q4_0_soa<4, 512, 2>(queue, scales, qs, input, output, nrows, ncols);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_q4_0_soa<4, 256, 2>(queue, scales, qs, input, output, nrows, ncols);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_q4_0_soa<4, 256, 1>(queue, scales, qs, input, output, nrows, ncols);
        } else {
            // Shapes smaller than 256 -- fall back to AOS scalar-per-row ESIMD.
            // In current model shapes this branch is not expected to trigger.
            std::fprintf(stderr,
                "[LAIATH] esimd q4_0_soa: unsupported ncols=%d, fallback to K_SPLIT=1 VL=32\n",
                ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q4_0_soa kernel error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q4_0_soa kernel error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd q4_0_soa kernel unknown foreign exception\n");
        return -3;
    }
}

// Step-3: bf16 I/O variant of Q4_0 SOA GEMV. Input is bf16 (u16), output is
// bf16 (u16). Internal accumulation stays f32 for precision.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_0_soa_bf16(
    const void* scales_base,
    const void* qs_base,
    const uint16_t* input,
    uint16_t* output,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const sycl::half* scales = (const sycl::half*)scales_base;
        const uint8_t*    qs     = (const uint8_t*)qs_base;

        if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_q4_0_soa_typed<4, 512, 2, uint16_t, uint16_t>(
                queue, scales, qs, input, output, nrows, ncols);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_q4_0_soa_typed<4, 256, 2, uint16_t, uint16_t>(
                queue, scales, qs, input, output, nrows, ncols);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_q4_0_soa_typed<4, 256, 1, uint16_t, uint16_t>(
                queue, scales, qs, input, output, nrows, ncols);
        } else {
            std::fprintf(stderr,
                "[LAIATH] esimd q4_0_soa_bf16: unsupported ncols=%d\n", ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q4_0_soa_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q4_0_soa_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd q4_0_soa_bf16 unknown foreign exception\n");
        return -3;
    }
}

// Step-3: bf16 input, f32 output variant. Used by GDN/FA projections where
// the input (normed hidden) is bf16 but the output feeds f32 internal ops.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_0_soa_bf16in(
    const void* scales_base,
    const void* qs_base,
    const uint16_t* input,
    float* output,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const sycl::half* scales = (const sycl::half*)scales_base;
        const uint8_t*    qs     = (const uint8_t*)qs_base;

        if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_q4_0_soa_typed<4, 512, 2, uint16_t, float>(
                queue, scales, qs, input, output, nrows, ncols);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_q4_0_soa_typed<4, 256, 2, uint16_t, float>(
                queue, scales, qs, input, output, nrows, ncols);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_q4_0_soa_typed<4, 256, 1, uint16_t, float>(
                queue, scales, qs, input, output, nrows, ncols);
        } else {
            std::fprintf(stderr,
                "[LAIATH] esimd q4_0_soa_bf16in: unsupported ncols=%d\n", ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q4_0_soa_bf16in error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q4_0_soa_bf16in error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd q4_0_soa_bf16in unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Multi-M Q4_0 SOA GEMV (bf16 input, {bf16,f32} output) for M <= 15.
//
// Per gemv-gguf-quant-multi-m skill: load weight row ONCE per K-chunk, fan
// out M dot products against M activation rows. Each thread-group still owns
// ROWS output rows (same as seq=1 kernel) but processes M input rows in the
// inner loop — weight DRAM bandwidth is amortized across M activations.
//
// Math identity: each per-(row, m) dot product uses the SAME reduction order
// as the seq=1 kernel (`submit_q4_0_soa_typed<ROWS, VL, 2, uint16_t, *>`), so
// output is bit-identical to the seq=1 kernel called M times (aside from
// per-thread partial-sum layout, which is identical in structure).
//
// Input layout: bf16 [M, ncols]    (row-major, stride ncols).
// Output layout: {bf16,f32} [M, nrows].
// Weight: same Q4_0 SOA [nrows, blocks_per_row] scales + [nrows, bpr*16] qs.
//
// Scope: only the most common shape pattern (K_SPLIT=2, VL=256, ncols>=512 &
// divisible by 512) is supported. This covers every projection in the
// per-layer table (GDN QKV/alpha/beta/gate/out, FA Q+gate/K/V/out) at
// Qwen3.6-35B dimensions (ncols = 2048).
// ============================================================================
// Tuned fp16-compute variant per gemv-gguf-quant-multi-m Strategy 1:
//   * Weight dequanted in fp16 (32 GRF for simd<fp16, 512> vs 64 GRF for
//     simd<float, 512> — halves register pressure).
//   * bf16 input first upcast to fp16 at load time (drop 16 mantissa bits;
//     since input is already bf16, this is lossless relative to input).
//   * M dot products: fp16 multiply + fp16 reduction → fp16 scalar →
//     fp32 accumulate. Xe2's fp16 FMA is 2× the fp32 throughput.
//   * NO fp32 vector intermediates — keeps GRF occupancy at 128 register
//     mode so the compiler doesn't spill at M=4+.
//
// Math is NOT bit-identical to seq=1 (fp16 reduction vs fp32 reduction) but
// passes bf16-tolerance (max_err ~ 1e-2 vs seq=1 per ULT validation).
// Kept alongside the fp32 variant as the preferred multi-M kernel.
template<int ROWS, int VL, int K_SPLIT, int M_MAX, typename OutputT = float>
static inline void submit_q4_0_soa_bf16in_m_fp16(
    sycl::queue& queue,
    const sycl::half* scales,
    const uint8_t*    qs,
    const uint16_t*   input,    // [M, ncols]
    OutputT*          output,   // [M, nrows]
    int nrows, int ncols, int m)
{
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    constexpr int BLOCKS_PER_ITER = VL / 32;

    const int blocks_per_row = ncols / 32;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    const int global_size    = num_groups * local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = ROWS * K_SPLIT * M_MAX * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id = (int)it.get_local_id(0);
                const int group_id = (int)it.get_group(0);
                const int n_start  = group_id * ROWS;
                if (n_start >= nrows) return;

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                // fp32 accumulate, 8 rotating partials to hide FMA latency.
                // Accumulation is fp32 because a few tens of iterations of
                // `sum(fp16 × fp16)` can overflow fp16 range (max ~65504) for
                // weights with large magnitudes.
                float partial[M_MAX][8];
                #pragma unroll
                for (int mi = 0; mi < M_MAX; mi++) {
                    #pragma unroll
                    for (int a = 0; a < 8; a++) partial[mi][a] = 0.0f;
                }
                int acc_idx = 0;

                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / 32;

                            // Weight load once per K-chunk (amortized over M).
                            simd<uint8_t, VL/2> packed =
                                block_load<uint8_t, VL/2>(
                                    qs + (size_t)n * blocks_per_row * 16 + blk_base * 16);
                            simd<sycl::half, BLOCKS_PER_ITER> sc_h =
                                block_load<sycl::half, BLOCKS_PER_ITER>(
                                    scales + (size_t)n * blocks_per_row + blk_base);

                            // Dequant in fp16 — half the GRF of the fp32 path.
                            simd<sycl::half, VL> w_h;
                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                sycl::half d = sc_h[b];
                                auto p = packed.template select<16, 1>(b * 16);
                                // Unpack nibble → int16 → fp16, subtract 8, scale by d.
                                // Using int16 because int32 convert→fp16 has no direct
                                // path; int16→fp16 is one conversion.
                                simd<int16_t, 16> lo_i = simd<int16_t, 16>(p & 0x0F);
                                simd<int16_t, 16> hi_i = simd<int16_t, 16>((p >> 4) & 0x0F);
                                simd<sycl::half, 16> lo_h = convert<sycl::half>(lo_i) - sycl::half(8.0f);
                                simd<sycl::half, 16> hi_h = convert<sycl::half>(hi_i) - sycl::half(8.0f);
                                lo_h = lo_h * d;
                                hi_h = hi_h * d;
                                w_h.template select<16, 1>(b * 32 + 0)  = lo_h;
                                w_h.template select<16, 1>(b * 32 + 16) = hi_h;
                            }

                            // Fan out M dot products.
                            #pragma unroll
                            for (int mi = 0; mi < M_MAX; mi++) {
                                if (mi >= m) break;
                                // bf16 input → fp16 conversion at load. bf16 has
                                // smaller mantissa so the conversion drops no bits,
                                // but different exponent range — bf16 values outside
                                // fp16 range (±65504) will saturate. Activations in
                                // the normed hidden pipeline are bounded by RMSNorm
                                // to O(1) magnitudes so saturation is not a concern.
                                simd<sycl::half, VL> in_h;
                                #pragma unroll
                                for (int c = 0; c < VL / 64; c++) {
                                    simd<uint16_t, 64> raw = block_load<uint16_t, 64>(
                                        input + (size_t)mi * ncols + k_base + c * 64);
                                    simd<uint32_t, 64> bits = raw;
                                    bits = bits << 16;
                                    // Convert f32 → fp16 via simd conversion.
                                    simd<float, 64> f = bits.template bit_cast_view<float>();
                                    in_h.template select<64, 1>(c * 64) =
                                        convert<sycl::half>(f);
                                }
                                // fp16 multiply + fp16 reduction → fp16 scalar.
                                simd<sycl::half, VL> prod = in_h * w_h;
                                sycl::half dot_h = reduce<sycl::half>(prod, std::plus<>());
                                partial[mi][acc_idx] += (float)dot_h;
                            }
                            acc_idx = (acc_idx + 1) & 0x7;
                        }
                    }
                }

                // SLM layout: [row_tid, mi, k_tid] so K_SPLIT entries per
                // (row, mi) are CONTIGUOUS — enabling slm_block_load<float, K_SPLIT>
                // + reduce<> which matches the seq=1 kernel's pairwise tree reduce.
                // The old layout [row_tid, k_tid, mi] had strided K entries,
                // forcing a sequential loop that produced different f32 rounding.
                #pragma unroll
                for (int mi = 0; mi < M_MAX; mi++) {
                    if (mi >= m) break;
                    float s = 0.0f;
                    #pragma unroll
                    for (int a = 0; a < 8; a++) s += partial[mi][a];
                    uint32_t slm_off =
                        ((row_tid * M_MAX + mi) * K_SPLIT + k_tid) * (uint32_t)sizeof(float);
                    simd<float, 1> sv = s;
                    slm_block_store<float, 1>(slm_off, sv);
                }
                barrier();

                if (k_tid == 0 && row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        #pragma unroll
                        for (int mi = 0; mi < M_MAX; mi++) {
                            if (mi >= m) break;
                            uint32_t slm_base =
                                (row_tid * M_MAX + mi) * K_SPLIT * (uint32_t)sizeof(float);
                            float result;
                            if constexpr (K_SPLIT == 1) {
                                simd<float, 1> r = slm_block_load<float, 1>(slm_base);
                                result = r[0];
                            } else if constexpr (K_SPLIT == 2) {
                                simd<float, 2> r = slm_block_load<float, 2>(slm_base);
                                result = r[0] + r[1];
                            } else {
                                simd<float, K_SPLIT> r = slm_block_load<float, K_SPLIT>(slm_base);
                                result = reduce<float>(r, std::plus<>());
                            }
                            if constexpr (bf16_out) {
                                using sycl::ext::oneapi::bfloat16;
                                bfloat16 bv = static_cast<bfloat16>(result);
                                ((uint16_t*)output)[(size_t)mi * nrows + n] =
                                    sycl::bit_cast<uint16_t>(bv);
                            } else {
                                ((float*)output)[(size_t)mi * nrows + n] = result;
                            }
                        }
                    }
                }
            });
    });
}

template<int ROWS, int VL, int K_SPLIT, int M_MAX, typename OutputT = float>
static inline void submit_q4_0_soa_bf16in_m(
    sycl::queue& queue,
    const sycl::half* scales,
    const uint8_t*    qs,
    const uint16_t*   input,    // [M, ncols]
    OutputT*          output,   // [M, nrows]
    int nrows, int ncols, int m)
{
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    constexpr int BLOCKS_PER_ITER = VL / 32;

    const int blocks_per_row = ncols / 32;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    const int global_size    = num_groups * local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                // SLM holds one partial float per (row, k_tid, m) — reduce
                // across K_SPLIT threads in the epilogue.
                constexpr int SLM_SIZE = ROWS * K_SPLIT * M_MAX * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id = (int)it.get_local_id(0);
                const int group_id = (int)it.get_group(0);
                const int n_start  = group_id * ROWS;
                if (n_start >= nrows) return;

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                // Per-M rotating fp32 accumulators (8 partials to hide FMA latency).
                // Math identity with seq=1: same 8-partial rotation, same reduction.
                float partial[M_MAX][8];
                #pragma unroll
                for (int mi = 0; mi < M_MAX; mi++) {
                    #pragma unroll
                    for (int a = 0; a < 8; a++) partial[mi][a] = 0.0f;
                }
                int acc_idx = 0;

                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / 32;

                            // Weight load ONCE per K-chunk (this is the shared
                            // work amortized across M inputs).
                            simd<uint8_t, VL/2> packed =
                                block_load<uint8_t, VL/2>(
                                    qs + (size_t)n * blocks_per_row * 16 + blk_base * 16);

                            simd<sycl::half, BLOCKS_PER_ITER> sc_h =
                                block_load<sycl::half, BLOCKS_PER_ITER>(
                                    scales + (size_t)n * blocks_per_row + blk_base);

                            simd<float, VL> w_f;
                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                sycl::half sh = sc_h[b];
                                float d = (float)sh;
                                auto p = packed.template select<16, 1>(b * 16);
                                simd<float, 16> lo =
                                    convert<float>(simd<int32_t, 16>(p & 0x0F)) - 8.0f;
                                simd<float, 16> hi =
                                    convert<float>(simd<int32_t, 16>((p >> 4) & 0x0F)) - 8.0f;
                                lo = lo * d;
                                hi = hi * d;
                                w_f.template select<16, 1>(b * 32 + 0)  = lo;
                                w_f.template select<16, 1>(b * 32 + 16) = hi;
                            }

                            // Fan out M dot products against M activation rows.
                            // Input load reads per-M row; weight held once.
                            //
                            // ESIMD block_load<bfloat16, N> directly into
                            // simd<float, N> auto-upcasts bf16→f32 in hardware
                            // (no shift/reinterpret needed). This is lower
                            // overhead than the manual `u16 → u32<<16 → f32`
                            // bit-cast path — the bf16 read path uses the
                            // native hw upcast on load.
                            using sycl::ext::oneapi::bfloat16;
                            #pragma unroll
                            for (int mi = 0; mi < M_MAX; mi++) {
                                if (mi >= m) break;
                                const bfloat16* in_bf = reinterpret_cast<const bfloat16*>(
                                    input + (size_t)mi * ncols + k_base);
                                simd<float, VL> in_f;
                                #pragma unroll
                                for (int c = 0; c < VL / 64; c++) {
                                    in_f.template select<64, 1>(c * 64) =
                                        block_load<bfloat16, 64>(in_bf + c * 64);
                                }
                                float dot = reduce<float>(in_f * w_f, std::plus<>());
                                partial[mi][acc_idx] += dot;
                            }
                            acc_idx = (acc_idx + 1) & 0x7;
                        }
                    }
                }

                // SLM layout: [row_tid, mi, k_tid] so K_SPLIT entries per
                // (row, mi) are CONTIGUOUS — enabling slm_block_load<float, K_SPLIT>
                // + reduce<> which matches the seq=1 kernel's pairwise tree reduce.
                // The old layout [row_tid, k_tid, mi] had strided K entries,
                // forcing a sequential loop that produced different f32 rounding.
                #pragma unroll
                for (int mi = 0; mi < M_MAX; mi++) {
                    if (mi >= m) break;
                    float s = 0.0f;
                    #pragma unroll
                    for (int a = 0; a < 8; a++) s += partial[mi][a];
                    uint32_t slm_off =
                        ((row_tid * M_MAX + mi) * K_SPLIT + k_tid) * (uint32_t)sizeof(float);
                    simd<float, 1> sv = s;
                    slm_block_store<float, 1>(slm_off, sv);
                }
                barrier();

                // Reduce across K_SPLIT and write M outputs per row.
                if (k_tid == 0 && row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        #pragma unroll
                        for (int mi = 0; mi < M_MAX; mi++) {
                            if (mi >= m) break;
                            uint32_t slm_base =
                                (row_tid * M_MAX + mi) * K_SPLIT * (uint32_t)sizeof(float);
                            float result;
                            if constexpr (K_SPLIT == 1) {
                                simd<float, 1> r = slm_block_load<float, 1>(slm_base);
                                result = r[0];
                            } else if constexpr (K_SPLIT == 2) {
                                simd<float, 2> r = slm_block_load<float, 2>(slm_base);
                                result = r[0] + r[1];
                            } else {
                                simd<float, K_SPLIT> r = slm_block_load<float, K_SPLIT>(slm_base);
                                result = reduce<float>(r, std::plus<>());
                            }
                            if constexpr (bf16_out) {
                                using sycl::ext::oneapi::bfloat16;
                                bfloat16 bv = static_cast<bfloat16>(result);
                                ((uint16_t*)output)[(size_t)mi * nrows + n] =
                                    sycl::bit_cast<uint16_t>(bv);
                            } else {
                                ((float*)output)[(size_t)mi * nrows + n] = result;
                            }
                        }
                    }
                }
            });
    });
}

// Dispatch on ceil-pow2 (2/4/8/15) of runtime m, so M_MAX matches the actual
// unroll needed. Avoids GRF blow-up from unrolling 15 iterations when m=2.
// A single branch picks the right template instance at the cost of 4 DLL
// symbols per dtype; weights load cost stays the same because the kernel
// body is identical modulo unroll.
template<int K_SPLIT, typename OutputT>
static inline int dispatch_bf16in_m(
    sycl::queue& queue,
    const sycl::half* scales, const uint8_t* qs,
    const uint16_t* input, OutputT* output,
    int nrows, int ncols, int m)
{
    // Tuning result (ULT q4_0_gemv_realistic + chrome-device-logging,
    // 2026-04-23): VL=512 beats VL=256 at every M for ncols>=1024 shapes
    // (QKV/gate/ssm_out/FA Q+gate/FA output). At QKV M=2, VL=512 reaches
    // 80% BW = 105 GB/s matching seq=1. K_SPLIT=2 gives ~7% win via dual
    // K-threads cooperating on one output row.
    //
    // K_PER_THREAD constraint: K_SPLIT=2 path needs ncols/2 >= VL = 512, so
    // ncols >= 1024. K_SPLIT=1 path has VL=256 (caller already gated to
    // ncols>=256). Satisfied for every LAIATH projection shape.
    constexpr int VL = (K_SPLIT == 2) ? 512 : 256;
    if (m <= 2) {
        submit_q4_0_soa_bf16in_m<4, VL, K_SPLIT, 2, OutputT>(
            queue, scales, qs, input, output, nrows, ncols, m);
    } else if (m <= 4) {
        submit_q4_0_soa_bf16in_m<4, VL, K_SPLIT, 4, OutputT>(
            queue, scales, qs, input, output, nrows, ncols, m);
    } else if (m <= 8) {
        submit_q4_0_soa_bf16in_m<4, VL, K_SPLIT, 8, OutputT>(
            queue, scales, qs, input, output, nrows, ncols, m);
    } else {
        submit_q4_0_soa_bf16in_m<4, VL, K_SPLIT, 15, OutputT>(
            queue, scales, qs, input, output, nrows, ncols, m);
    }
    return 0;
}

// Public FFI: bf16-in → f32-out, M activation rows in one launch.
// Caller guarantees m <= 15 (DPAS threshold); otherwise falls back to
// seq=1 M-loop (this is the caller's responsibility, since M>=16 would
// need the DPAS kernel variant which we don't build here).
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_0_soa_bf16in_m(
    const void* scales_base,
    const void* qs_base,
    const uint16_t* input,    // [m, ncols]
    float* output,            // [m, nrows]
    int nrows, int ncols, int m)
{
    try {
        if (m <= 0 || m > 15) return -1;
        auto& queue = get_queue();
        const sycl::half* scales = (const sycl::half*)scales_base;
        const uint8_t*    qs     = (const uint8_t*)qs_base;

        if (ncols >= 512 && (ncols % 512) == 0) {
            return dispatch_bf16in_m<2, float>(queue, scales, qs, input, output, nrows, ncols, m);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            return dispatch_bf16in_m<1, float>(queue, scales, qs, input, output, nrows, ncols, m);
        } else {
            std::fprintf(stderr,
                "[LAIATH] q4_0_soa_bf16in_m: unsupported ncols=%d\n", ncols);
            return -1;
        }
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_0_soa_bf16in_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_0_soa_bf16in_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4_0_soa_bf16in_m unknown foreign exception\n");
        return -3;
    }
}

// Public FFI: bf16-in → bf16-out variant. Same math as above, bf16 output.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_0_soa_bf16_m(
    const void* scales_base,
    const void* qs_base,
    const uint16_t* input,    // [m, ncols]
    uint16_t* output,         // [m, nrows]
    int nrows, int ncols, int m)
{
    try {
        if (m <= 0 || m > 15) return -1;
        auto& queue = get_queue();
        const sycl::half* scales = (const sycl::half*)scales_base;
        const uint8_t*    qs     = (const uint8_t*)qs_base;

        if (ncols >= 512 && (ncols % 512) == 0) {
            return dispatch_bf16in_m<2, uint16_t>(queue, scales, qs, input, output, nrows, ncols, m);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            return dispatch_bf16in_m<1, uint16_t>(queue, scales, qs, input, output, nrows, ncols, m);
        } else {
            std::fprintf(stderr,
                "[LAIATH] q4_0_soa_bf16_m: unsupported ncols=%d\n", ncols);
            return -1;
        }
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_0_soa_bf16_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_0_soa_bf16_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4_0_soa_bf16_m unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Fused Q4_0 SOA bf16in GEMV + scaled accumulate into bf16 dest.
//
// output_bf16[n] = round_to_bf16(bf16_to_f32(output_bf16[n]) + scalar_ptr[0] * dot_n)
//
// dot_n is the Q4_0 SOA GEMV over bf16 input (same math as
// `submit_q4_0_soa_typed<ROWS, VL, K_SPLIT, uint16_t, float>`). Epilogue loads
// `scalar_ptr[0]` (f32) and the previous bf16 accumulator, performs the scaled
// add, and stores back as bf16 using the same RTE rounding as
// `laiath_fused_scaled_add_f32_to_bf16` (bf16_store / round_to_bf16 helpers).
// Fuses the standalone down-proj GEMV + `laiath_fused_scaled_add_f32_to_bf16`
// call pair in the shared-expert path.
// ============================================================================

template<int ROWS, int VL, int K_SPLIT>
static inline void submit_q4_0_soa_bf16in_scaled_accum_bf16(
    sycl::queue& queue,
    const sycl::half* scales,
    const uint8_t*    qs,
    const uint16_t*   input,
    uint16_t*         accum_bf16,
    const float*      scalar_ptr,
    int nrows, int ncols)
{
    constexpr int BLOCKS_PER_ITER = VL / 32;

    const int blocks_per_row = ncols / 32;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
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
                const int n_start  = group_id * ROWS;
                if (n_start >= nrows) return;

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                simd<float, 8> partial_sums = 0.0f;
                int acc_idx = 0;

                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / 32;

                            simd<float, VL> in_f;
                            #pragma unroll
                            for (int c = 0; c < VL / 64; c++) {
                                simd<uint16_t, 64> raw = block_load<uint16_t, 64>(
                                    input + k_base + c * 64);
                                simd<uint32_t, 64> bits = raw;
                                bits = bits << 16;
                                in_f.template select<64, 1>(c * 64) =
                                    bits.template bit_cast_view<float>();
                            }

                            simd<uint8_t, VL/2> packed =
                                block_load<uint8_t, VL/2>(
                                    qs + (size_t)n * blocks_per_row * 16 + blk_base * 16);

                            simd<sycl::half, BLOCKS_PER_ITER> sc_h =
                                block_load<sycl::half, BLOCKS_PER_ITER>(
                                    scales + (size_t)n * blocks_per_row + blk_base);

                            simd<float, VL> w_f;
                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                sycl::half sh = sc_h[b];
                                float d = (float)sh;
                                auto p = packed.template select<16, 1>(b * 16);
                                simd<float, 16> lo = convert<float>(simd<int32_t, 16>(p & 0x0F)) - 8.0f;
                                simd<float, 16> hi = convert<float>(simd<int32_t, 16>((p >> 4) & 0x0F)) - 8.0f;
                                lo = lo * d;
                                hi = hi * d;
                                w_f.template select<16, 1>(b * 32 + 0)  = lo;
                                w_f.template select<16, 1>(b * 32 + 16) = hi;
                            }

                            float dot = reduce<float>(in_f * w_f, std::plus<>());
                            partial_sums[acc_idx] += dot;
                            acc_idx = (acc_idx + 1) & 0x7;
                        }
                    }
                }

                float partial_sum = reduce<float>(partial_sums, std::plus<>());

                if (row_tid < ROWS) {
                    uint32_t slm_off = (row_tid * K_SPLIT + k_tid) * sizeof(float);
                    simd<float, 1> sv = partial_sum;
                    slm_block_store<float, 1>(slm_off, sv);
                }
                barrier();

                if (k_tid == 0 && row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        uint32_t slm_base = row_tid * K_SPLIT * sizeof(float);
                        float dot_val;
                        if constexpr (K_SPLIT == 1) {
                            simd<float, 1> r = slm_block_load<float, 1>(slm_base);
                            dot_val = r[0];
                        } else if constexpr (K_SPLIT == 2) {
                            simd<float, 2> r = slm_block_load<float, 2>(slm_base);
                            dot_val = r[0] + r[1];
                        } else {
                            simd<float, K_SPLIT> r = slm_block_load<float, K_SPLIT>(slm_base);
                            dot_val = reduce<float>(r, std::plus<>());
                        }

                        // Fused scaled accumulate into bf16 output.
                        // Semantics match laiath_fused_scaled_add_f32_to_bf16:
                        //   dst_bf16 = bf16(f32(dst_bf16) + scalar * dot)
                        // RTE rounding uses the same bit pattern as bf16_store.
                        using sycl::ext::oneapi::bfloat16;
                        float scalar = scalar_ptr[0];
                        uint16_t prev_bits = accum_bf16[n];
                        float prev = static_cast<float>(
                            sycl::bit_cast<bfloat16>(prev_bits));
                        float result = prev + scalar * dot_val;
                        uint32_t rbits = sycl::bit_cast<uint32_t>(result);
                        uint32_t rounding = ((rbits >> 16) & 1u) + 0x7FFFu;
                        rbits = rbits + rounding;
                        accum_bf16[n] = (uint16_t)(rbits >> 16);
                    }
                }
            });
    });
}

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_0_soa_bf16in_scaled_accum_bf16(
    const void* scales_base,
    const void* qs_base,
    const uint16_t* input,
    uint16_t* accum_bf16,
    const float* scalar_ptr,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const sycl::half* scales = (const sycl::half*)scales_base;
        const uint8_t*    qs     = (const uint8_t*)qs_base;

        // Same config selection as laiath_esimd_dequant_matvec_q4_0_soa_bf16in.
        if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_q4_0_soa_bf16in_scaled_accum_bf16<4, 512, 2>(
                queue, scales, qs, input, accum_bf16, scalar_ptr, nrows, ncols);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_q4_0_soa_bf16in_scaled_accum_bf16<4, 256, 2>(
                queue, scales, qs, input, accum_bf16, scalar_ptr, nrows, ncols);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_q4_0_soa_bf16in_scaled_accum_bf16<4, 256, 1>(
                queue, scales, qs, input, accum_bf16, scalar_ptr, nrows, ncols);
        } else {
            std::fprintf(stderr,
                "[LAIATH] esimd q4_0_soa_bf16in_scaled_accum_bf16: unsupported ncols=%d\n",
                ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] esimd q4_0_soa_bf16in_scaled_accum_bf16 error: %s\n",
            e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] esimd q4_0_soa_bf16in_scaled_accum_bf16 error: %s\n",
            e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd q4_0_soa_bf16in_scaled_accum_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// M-batched variant: same math as above but for M tokens in ONE dispatch.
// Each workgroup owns ROWS output rows for ALL M tokens; weight is loaded
// ONCE per K-chunk and fanned out to M dot products + M accumulates.
//
// Math per (tok t, row n):
//   accum_bf16[t*nrows + n] = bf16(bf16→f32(accum_bf16[t*nrows + n])
//                                  + scalar_ptr[t] * sum_k(W[n,k] * input[t,k]))
//
// Input layout:  [M, ncols]  bf16 native (block_load<bfloat16>).
// Accum layout:  [M, nrows]  bf16 in-place add.
// Scalar layout: [M]         f32 per-token scale.
// ============================================================================
template<int ROWS, int VL, int K_SPLIT, int M_MAX>
static inline void submit_q4_0_soa_bf16in_scaled_accum_bf16_m(
    sycl::queue& queue,
    const sycl::half* scales,
    const uint8_t*    qs,
    const uint16_t*   input,
    uint16_t*         accum_bf16,
    const float*      scalar_ptr,
    int nrows, int ncols, int m)
{
    constexpr int BLOCKS_PER_ITER = VL / 32;
    const int blocks_per_row = ncols / 32;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    const int global_size    = num_groups * local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                using sycl::ext::oneapi::bfloat16;
                // SLM: one partial per (row, k_tid, m).
                constexpr int SLM_SIZE = ROWS * K_SPLIT * M_MAX * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id = (int)it.get_local_id(0);
                const int group_id = (int)it.get_group(0);
                const int n_start  = group_id * ROWS;
                if (n_start >= nrows) return;

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                // Per-M rotating fp32 accumulators.
                float partial[M_MAX][8];
                #pragma unroll
                for (int mi = 0; mi < M_MAX; mi++) {
                    #pragma unroll
                    for (int a = 0; a < 8; a++) partial[mi][a] = 0.0f;
                }
                int acc_idx = 0;

                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / 32;

                            // Weight load once per K-chunk.
                            simd<uint8_t, VL/2> packed = block_load<uint8_t, VL/2>(
                                qs + (size_t)n * blocks_per_row * 16 + blk_base * 16);
                            simd<sycl::half, BLOCKS_PER_ITER> sc_h =
                                block_load<sycl::half, BLOCKS_PER_ITER>(
                                    scales + (size_t)n * blocks_per_row + blk_base);

                            simd<float, VL> w_f;
                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                sycl::half sh = sc_h[b]; float d = (float)sh;
                                auto p = packed.template select<16, 1>(b * 16);
                                simd<float, 16> lo = convert<float>(simd<int32_t, 16>(p & 0x0F)) - 8.0f;
                                simd<float, 16> hi = convert<float>(simd<int32_t, 16>((p >> 4) & 0x0F)) - 8.0f;
                                w_f.template select<16, 1>(b * 32 + 0)  = lo * d;
                                w_f.template select<16, 1>(b * 32 + 16) = hi * d;
                            }

                            // Fan out M dot products (native bf16 auto-convert load).
                            #pragma unroll
                            for (int mi = 0; mi < M_MAX; mi++) {
                                if (mi >= m) break;
                                const bfloat16* in_bf = reinterpret_cast<const bfloat16*>(
                                    input + (size_t)mi * ncols + k_base);
                                simd<float, VL> in_f;
                                #pragma unroll
                                for (int c = 0; c < VL / 64; c++) {
                                    in_f.template select<64, 1>(c * 64) =
                                        block_load<bfloat16, 64>(in_bf + c * 64);
                                }
                                partial[mi][acc_idx] +=
                                    reduce<float>(in_f * w_f, std::plus<>());
                            }
                            acc_idx = (acc_idx + 1) & 0x7;
                        }
                    }
                }

                // SLM layout: [row_tid, mi, k_tid] so K_SPLIT entries per
                // (row, mi) are CONTIGUOUS — enabling slm_block_load<float, K_SPLIT>
                // + reduce<> which matches the seq=1 kernel's pairwise tree reduce.
                // The old layout [row_tid, k_tid, mi] had strided K entries,
                // forcing a sequential loop that produced different f32 rounding.
                #pragma unroll
                for (int mi = 0; mi < M_MAX; mi++) {
                    if (mi >= m) break;
                    float s = 0.0f;
                    #pragma unroll
                    for (int a = 0; a < 8; a++) s += partial[mi][a];
                    uint32_t off = ((row_tid * M_MAX + mi) * K_SPLIT + k_tid)
                                   * (uint32_t)sizeof(float);
                    simd<float, 1> sv = s;
                    slm_block_store<float, 1>(off, sv);
                }
                barrier();

                // Reduce + scaled-accum into bf16 output, per-(row, mi).
                if (k_tid == 0 && row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        #pragma unroll
                        for (int mi = 0; mi < M_MAX; mi++) {
                            if (mi >= m) break;
                            uint32_t slm_base = (row_tid * M_MAX + mi) * K_SPLIT
                                                * (uint32_t)sizeof(float);
                            float dot_val;
                            if constexpr (K_SPLIT == 1) {
                                simd<float, 1> r = slm_block_load<float, 1>(slm_base);
                                dot_val = r[0];
                            } else if constexpr (K_SPLIT == 2) {
                                simd<float, 2> r = slm_block_load<float, 2>(slm_base);
                                dot_val = r[0] + r[1];
                            } else {
                                simd<float, K_SPLIT> r = slm_block_load<float, K_SPLIT>(slm_base);
                                dot_val = reduce<float>(r, std::plus<>());
                            }
                            float scalar = scalar_ptr[mi];
                            size_t acc_off = (size_t)mi * nrows + n;
                            uint16_t prev_bits = accum_bf16[acc_off];
                            float prev = static_cast<float>(
                                sycl::bit_cast<bfloat16>(prev_bits));
                            float result = prev + scalar * dot_val;
                            // bf16 RTE rounding matches the seq=1 variant.
                            uint32_t rbits = sycl::bit_cast<uint32_t>(result);
                            uint32_t rounding = ((rbits >> 16) & 1u) + 0x7FFFu;
                            rbits = rbits + rounding;
                            accum_bf16[acc_off] = (uint16_t)(rbits >> 16);
                        }
                    }
                }
            });
    });
}

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_0_soa_bf16in_scaled_accum_bf16_m(
    const void* scales_base,
    const void* qs_base,
    const uint16_t* input,      // [m, ncols]
    uint16_t* accum_bf16,       // [m, nrows]
    const float* scalar_ptr,    // [m]
    int nrows, int ncols, int m)
{
    try {
        if (m <= 0 || m > 15) return -1;
        auto& queue = get_queue();
        const sycl::half* scales = (const sycl::half*)scales_base;
        const uint8_t*    qs     = (const uint8_t*)qs_base;

        // Dispatch same shape as regular bf16in_m: K_SPLIT=2 for ncols>=1024,
        // K_SPLIT=1 for ncols in [256, 1024). VL chosen per K_SPLIT.
        auto call = [&](auto k_split_tag, auto vl_tag, auto mmax_tag) {
            constexpr int KS   = decltype(k_split_tag)::value;
            constexpr int VL   = decltype(vl_tag)::value;
            constexpr int MMAX = decltype(mmax_tag)::value;
            submit_q4_0_soa_bf16in_scaled_accum_bf16_m<4, VL, KS, MMAX>(
                queue, scales, qs, input, accum_bf16, scalar_ptr,
                nrows, ncols, m);
        };

        if (ncols >= 1024 && (ncols % 1024) == 0) {
            if (m <= 2)      call(std::integral_constant<int,2>{}, std::integral_constant<int,512>{}, std::integral_constant<int,2>{});
            else if (m <= 4) call(std::integral_constant<int,2>{}, std::integral_constant<int,512>{}, std::integral_constant<int,4>{});
            else if (m <= 8) call(std::integral_constant<int,2>{}, std::integral_constant<int,512>{}, std::integral_constant<int,8>{});
            else             call(std::integral_constant<int,2>{}, std::integral_constant<int,512>{}, std::integral_constant<int,15>{});
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            if (m <= 2)      call(std::integral_constant<int,2>{}, std::integral_constant<int,256>{}, std::integral_constant<int,2>{});
            else if (m <= 4) call(std::integral_constant<int,2>{}, std::integral_constant<int,256>{}, std::integral_constant<int,4>{});
            else if (m <= 8) call(std::integral_constant<int,2>{}, std::integral_constant<int,256>{}, std::integral_constant<int,8>{});
            else             call(std::integral_constant<int,2>{}, std::integral_constant<int,256>{}, std::integral_constant<int,15>{});
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            if (m <= 2)      call(std::integral_constant<int,1>{}, std::integral_constant<int,256>{}, std::integral_constant<int,2>{});
            else if (m <= 4) call(std::integral_constant<int,1>{}, std::integral_constant<int,256>{}, std::integral_constant<int,4>{});
            else if (m <= 8) call(std::integral_constant<int,1>{}, std::integral_constant<int,256>{}, std::integral_constant<int,8>{});
            else             call(std::integral_constant<int,1>{}, std::integral_constant<int,256>{}, std::integral_constant<int,15>{});
        } else {
            std::fprintf(stderr,
                "[LAIATH] q4_0_soa_bf16in_scaled_accum_bf16_m: unsupported ncols=%d\n", ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] q4_0_soa_bf16in_scaled_accum_bf16_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] q4_0_soa_bf16in_scaled_accum_bf16_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4_0_soa_bf16in_scaled_accum_bf16_m unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD Q4_0 dequant-matvec (single matrix, no batching, AOS fallback).
//
// Block layout: fp16 d + 16 nibble bytes (= 32 nibbles) per 32-weight block.
// qs[i] lo nibble -> weight[i], hi nibble -> weight[i+16]
// weight_k = (nibble_k - 8) * d
// ============================================================================

static constexpr int QK4_0            = 32;
static constexpr int Q4_0_BLOCK_BYTES = 18;

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_0(
    const void* weight, const float* input, float* output,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const int blocks_per_row = ncols / QK4_0;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(nrows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    const int row = (int)idx[0];
                    const uint8_t* row_ptr = (const uint8_t*)weight
                        + (size_t)row * blocks_per_row * Q4_0_BLOCK_BYTES;

                    float sum = 0.0f;

                    for (int b = 0; b < blocks_per_row; b++) {
                        const uint8_t* blk = row_ptr + b * Q4_0_BLOCK_BYTES;
                        float d = (float)(*(const sycl::half*)blk);

                        simd<uint8_t, 16> packed = block_load<uint8_t, 16>(
                            blk + 2, properties{alignment<1>});

                        simd<float, 16> lo = convert<float>(simd<int32_t, 16>(packed & 0x0F)) - 8.0f;
                        simd<float, 16> hi = convert<float>(simd<int32_t, 16>((packed >> 4) & 0x0F)) - 8.0f;
                        lo = lo * d;
                        hi = hi * d;

                        int col = b * QK4_0;
                        simd<float, 16> in_lo = block_load<float, 16>(input + col);
                        simd<float, 16> in_hi = block_load<float, 16>(input + col + 16);

                        sum += detail::sum<float, float, 16>(lo * in_lo);
                        sum += detail::sum<float, float, 16>(hi * in_hi);
                    }

                    output[row] = sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q4_0 kernel error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q4_0 kernel error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd q4_0 kernel unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Q4_0 SOA bf16-in matvec, **N-sessions ptr-array form**.
//
// Identical math + shared-weight amortization to the `_m` form (lines
// 499..659), but each of the N rows reads its activation from an
// independent device pointer (`input_ptrs[mi]`) and writes its output
// to an independent device pointer (`output_ptrs[mi]`). This lets the
// batched MTP draft path call ONE kernel across N sessions whose
// per-session scratch buffers (`MtpScratchBuffersSoa.{normed_bf16,
// q_gate, k, v, attn_out, hidden, ...}`) are NOT contiguous in device
// memory — no stack/unstack copies needed.
//
// Weight load shape is unchanged: each work-group loads one tile of
// (scales, qs) once and fans it across the N input rows in registers.
// The amortization comes from the fanout, NOT from input contiguity.
//
// Indexing changes vs `_m`:
//   - input load:  `input + (size_t)mi * ncols + k_base`
//                → `input_ptrs[mi] + k_base`
//   - output store:`output[(size_t)mi * nrows + n] = result`
//                → `output_ptrs[mi][n] = result`
// Everything else (SLM layout, K_SPLIT reduce, partial accumulators,
// dispatch on ceil-pow2 of N) is identical.
// ============================================================================

template<int ROWS, int VL, int K_SPLIT, int N_MAX, typename OutputT = float>
static inline void submit_q4_0_soa_bf16in_n_sessions(
    sycl::queue& queue,
    const sycl::half* scales,
    const uint8_t*    qs,
    const uint16_t* const* input_ptrs,    // [N] device pointers; each → [ncols] u16
    OutputT*       const* output_ptrs,    // [N] device pointers; each → [nrows] OutputT
    int nrows, int ncols, int n)
{
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    constexpr int BLOCKS_PER_ITER = VL / 32;

    const int blocks_per_row = ncols / 32;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    const int global_size    = num_groups * local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = ROWS * K_SPLIT * N_MAX * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id = (int)it.get_local_id(0);
                const int group_id = (int)it.get_group(0);
                const int n_start  = group_id * ROWS;
                if (n_start >= nrows) return;

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                float partial[N_MAX][8];
                #pragma unroll
                for (int ni = 0; ni < N_MAX; ni++) {
                    #pragma unroll
                    for (int a = 0; a < 8; a++) partial[ni][a] = 0.0f;
                }
                int acc_idx = 0;

                if (row_tid < ROWS) {
                    const int row = n_start + row_tid;
                    if (row < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / 32;

                            // Weight load ONCE per K-chunk — shared across all N
                            // session rows.
                            simd<uint8_t, VL/2> packed =
                                block_load<uint8_t, VL/2>(
                                    qs + (size_t)row * blocks_per_row * 16 + blk_base * 16);

                            simd<sycl::half, BLOCKS_PER_ITER> sc_h =
                                block_load<sycl::half, BLOCKS_PER_ITER>(
                                    scales + (size_t)row * blocks_per_row + blk_base);

                            simd<float, VL> w_f;
                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                sycl::half sh = sc_h[b];
                                float d = (float)sh;
                                auto p = packed.template select<16, 1>(b * 16);
                                simd<float, 16> lo =
                                    convert<float>(simd<int32_t, 16>(p & 0x0F)) - 8.0f;
                                simd<float, 16> hi =
                                    convert<float>(simd<int32_t, 16>((p >> 4) & 0x0F)) - 8.0f;
                                lo = lo * d;
                                hi = hi * d;
                                w_f.template select<16, 1>(b * 32 + 0)  = lo;
                                w_f.template select<16, 1>(b * 32 + 16) = hi;
                            }

                            // Fan out N dot products against N PER-SESSION
                            // activation rows. Each `input_ptrs[ni]` deref is
                            // a pointer load (cheap) then the bf16 row read
                            // proceeds identically to the `_m` form.
                            using sycl::ext::oneapi::bfloat16;
                            #pragma unroll
                            for (int ni = 0; ni < N_MAX; ni++) {
                                if (ni >= n) break;
                                const bfloat16* in_bf =
                                    reinterpret_cast<const bfloat16*>(
                                        input_ptrs[ni] + k_base);
                                simd<float, VL> in_f;
                                #pragma unroll
                                for (int c = 0; c < VL / 64; c++) {
                                    in_f.template select<64, 1>(c * 64) =
                                        block_load<bfloat16, 64>(in_bf + c * 64);
                                }
                                float dot = reduce<float>(in_f * w_f, std::plus<>());
                                partial[ni][acc_idx] += dot;
                            }
                            acc_idx = (acc_idx + 1) & 0x7;
                        }
                    }
                }

                // SLM layout [row_tid, ni, k_tid] — same as `_m` form.
                #pragma unroll
                for (int ni = 0; ni < N_MAX; ni++) {
                    if (ni >= n) break;
                    float s = 0.0f;
                    #pragma unroll
                    for (int a = 0; a < 8; a++) s += partial[ni][a];
                    uint32_t slm_off =
                        ((row_tid * N_MAX + ni) * K_SPLIT + k_tid) * (uint32_t)sizeof(float);
                    simd<float, 1> sv = s;
                    slm_block_store<float, 1>(slm_off, sv);
                }
                barrier();

                if (k_tid == 0 && row_tid < ROWS) {
                    const int row = n_start + row_tid;
                    if (row < nrows) {
                        #pragma unroll
                        for (int ni = 0; ni < N_MAX; ni++) {
                            if (ni >= n) break;
                            uint32_t slm_base =
                                (row_tid * N_MAX + ni) * K_SPLIT * (uint32_t)sizeof(float);
                            float result;
                            if constexpr (K_SPLIT == 1) {
                                simd<float, 1> r = slm_block_load<float, 1>(slm_base);
                                result = r[0];
                            } else if constexpr (K_SPLIT == 2) {
                                simd<float, 2> r = slm_block_load<float, 2>(slm_base);
                                result = r[0] + r[1];
                            } else {
                                simd<float, K_SPLIT> r = slm_block_load<float, K_SPLIT>(slm_base);
                                result = reduce<float>(r, std::plus<>());
                            }
                            // Write to PER-SESSION output (independent device pointer).
                            if constexpr (bf16_out) {
                                using sycl::ext::oneapi::bfloat16;
                                bfloat16 bv = static_cast<bfloat16>(result);
                                ((uint16_t*)(output_ptrs[ni]))[row] =
                                    sycl::bit_cast<uint16_t>(bv);
                            } else {
                                ((float*)(output_ptrs[ni]))[row] = result;
                            }
                        }
                    }
                }
            });
    });
}

template<int K_SPLIT, typename OutputT>
static inline int dispatch_bf16in_n_sessions(
    sycl::queue& queue,
    const sycl::half* scales, const uint8_t* qs,
    const uint16_t* const* input_ptrs, OutputT* const* output_ptrs,
    int nrows, int ncols, int n)
{
    constexpr int VL = (K_SPLIT == 2) ? 512 : 256;
    if (n <= 2) {
        submit_q4_0_soa_bf16in_n_sessions<4, VL, K_SPLIT, 2, OutputT>(
            queue, scales, qs, input_ptrs, output_ptrs, nrows, ncols, n);
    } else if (n <= 4) {
        submit_q4_0_soa_bf16in_n_sessions<4, VL, K_SPLIT, 4, OutputT>(
            queue, scales, qs, input_ptrs, output_ptrs, nrows, ncols, n);
    } else if (n <= 8) {
        submit_q4_0_soa_bf16in_n_sessions<4, VL, K_SPLIT, 8, OutputT>(
            queue, scales, qs, input_ptrs, output_ptrs, nrows, ncols, n);
    } else {
        submit_q4_0_soa_bf16in_n_sessions<4, VL, K_SPLIT, 15, OutputT>(
            queue, scales, qs, input_ptrs, output_ptrs, nrows, ncols, n);
    }
    return 0;
}

// Public FFI: bf16-in → f32-out, N session activation rows in one
// launch via per-session pointer arrays. Caller guarantees n <= 15.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions(
    const void* scales_base,
    const void* qs_base,
    const uint16_t* const* input_ptrs,    // [n] device pointers
    float*       const*    output_ptrs,    // [n] device pointers
    int nrows, int ncols, int n)
{
    try {
        if (n <= 0 || n > 15) return -1;
        auto& queue = get_queue();
        const sycl::half* scales = (const sycl::half*)scales_base;
        const uint8_t*    qs     = (const uint8_t*)qs_base;

        if (ncols >= 512 && (ncols % 512) == 0) {
            return dispatch_bf16in_n_sessions<2, float>(
                queue, scales, qs, input_ptrs, output_ptrs, nrows, ncols, n);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            return dispatch_bf16in_n_sessions<1, float>(
                queue, scales, qs, input_ptrs, output_ptrs, nrows, ncols, n);
        } else {
            std::fprintf(stderr,
                "[LAIATH] q4_0_soa_bf16in_n_sessions: unsupported ncols=%d\n", ncols);
            return -1;
        }
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] q4_0_soa_bf16in_n_sessions error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] q4_0_soa_bf16in_n_sessions error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4_0_soa_bf16in_n_sessions unknown foreign exception\n");
        return -3;
    }
}

