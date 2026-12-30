// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ESIMD Q6_K and Q8_0 dequant-matvec kernels for Intel Xe2 iGPU.
//
// Q6_K kernel follows the xe2-esimd-gemv W4A16 sample pattern:
//   - VL=512 elements per loop iteration (2 Q6_K blocks)
//   - block_load<uint8_t, 128/64> for weight, block_load<float, 64> for input
//   - Dequant into simd<float, VL>, single reduce per iteration
//   - 8 rotating partial_sums for FMA latency hiding
//   - ROWS=4, K_SPLIT=2 with SLM reduction
//
// Reference: skills/optimization/kernel_optimizer/skills/kernel/kernel-developing/kernel_specific_skills/esimd-quantized-gemv/assets/w4a16_simd_optimized.cpp

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <atomic>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <type_traits>
#include "ffi.h"

// FIX16-K (S3 quality, C-RILIFT): the grid-split SOA multi-M GEMVs (Q4_K/Q5_K/
// Q6_K _bf16in_m / _bf16io_m) and the decode-order m-row K/V kernels carry NO
// upper m bound. The old bound (LAIATH_SOA_M_GRID_MAX = 128 = 8 sessions x 16
// verify rows) went because the m axis is a grid dimension (M_SUB <= 8 rows per
// work-item, or one token per K/V work-group set): a larger m only adds
// work-groups to the ONE launch; per-row math is unchanged. Host-side grid sizes
// are computed in size_t. The one remaining structural limit is the SYCL
// default `-fsycl-id-queries-fit-in-int` (global range <= INT_MAX work-items),
// reached first by the vocab-sized Q6_K LM head (248320 x 5120: 496640
// work-items per 8-row sub) at m > 34592 rows; at RA-15's 153944064 verify
// bytes per row that m needs > 5.3 TB of device memory, so no admitted config
// on any box reaches it. Above it the SYCL runtime throws and the entry returns
// nonzero (never a silent wrong result).

using namespace sycl::ext::intel::esimd;

extern sycl::queue& get_queue();

static constexpr int QK_K = 256;
static constexpr int Q6K_BLOCK_BYTES = 210;

// ============================================================================
// ESIMD Q6_K: VL=512, ROWS=4, K_SPLIT=2 following W4A16 sample pattern
// ============================================================================

template<int ROWS, int K_SPLIT>
struct Q6K_GEMV_Kernel {
    const void* weight;
    const float* input;
    float* output;
    int nrows, ncols;

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        constexpr int VL = 512;  // 2 Q6_K blocks per iteration
        constexpr int SLM_SIZE = ROWS * K_SPLIT * (int)sizeof(float);
        slm_init(SLM_SIZE);

        const int local_id = (int)item.get_local_id(0);
        const int group_id = (int)item.get_group(0);
        const int n_start = group_id * ROWS;
        if (n_start >= nrows) return;

        const int k_tid = local_id % K_SPLIT;
        const int row_tid = local_id / K_SPLIT;

        const int blocks_per_row = ncols / QK_K;
        const int block_start = (k_tid * blocks_per_row) / K_SPLIT;
        const int block_end = ((k_tid + 1) * blocks_per_row) / K_SPLIT;
        const int block_even = block_start + ((block_end - block_start) & ~1);

        // 8 rotating accumulators for FMA latency hiding
        simd<float, 8> partial_sums(0.0f);
        int acc_idx = 0;

        if (row_tid < ROWS) {
            int row = n_start + row_tid;
            if (row < nrows) {
                const uint8_t* row_ptr = (const uint8_t*)weight
                    + (size_t)row * blocks_per_row * Q6K_BLOCK_BYTES;

                // Process 2 blocks (VL=512 elements) per iteration
                for (int b = block_start; b < block_even; b += 2) {
                    // === LOAD PHASE: issue all loads before compute ===
                    const uint8_t* blk0 = row_ptr + (size_t)b * Q6K_BLOCK_BYTES;
                    const uint8_t* blk1 = row_ptr + (size_t)(b + 1) * Q6K_BLOCK_BYTES;

                    // Block 0: ql[128] + qh[64] + scales + d
                    simd<uint8_t, 64> ql0_a = block_load<uint8_t, 64>(blk0, properties{alignment<1>});
                    simd<uint8_t, 64> ql0_b = block_load<uint8_t, 64>(blk0 + 64, properties{alignment<1>});
                    simd<uint8_t, 64> qh0 = block_load<uint8_t, 64>(blk0 + 128, properties{alignment<1>});

                    // Block 1: ql[128] + qh[64] + scales + d
                    simd<uint8_t, 64> ql1_a = block_load<uint8_t, 64>(blk1, properties{alignment<1>});
                    simd<uint8_t, 64> ql1_b = block_load<uint8_t, 64>(blk1 + 64, properties{alignment<1>});
                    simd<uint8_t, 64> qh1 = block_load<uint8_t, 64>(blk1 + 128, properties{alignment<1>});

                    // Input: 512 floats = 8 × block_load<float, 64>
                    int col = b * QK_K;
                    simd<float, 64> in0 = block_load<float, 64>(input + col);
                    simd<float, 64> in1 = block_load<float, 64>(input + col + 64);
                    simd<float, 64> in2 = block_load<float, 64>(input + col + 128);
                    simd<float, 64> in3 = block_load<float, 64>(input + col + 192);
                    simd<float, 64> in4 = block_load<float, 64>(input + col + 256);
                    simd<float, 64> in5 = block_load<float, 64>(input + col + 320);
                    simd<float, 64> in6 = block_load<float, 64>(input + col + 384);
                    simd<float, 64> in7 = block_load<float, 64>(input + col + 448);

                    // Scales and d (scalar, small)
                    float d0 = (float)(*(const sycl::half*)(blk0 + 208));
                    float d1 = (float)(*(const sycl::half*)(blk1 + 208));
                    const int8_t* sc0 = (const int8_t*)(blk0 + 192);
                    const int8_t* sc1 = (const int8_t*)(blk1 + 192);

                    // === COMPUTE PHASE: dequant + dot product ===
                    // Build weight_f[VL=512] and input_f[VL=512], then single reduce

                    // Accumulate across both blocks into partial_sums
                    // Block 0, chunk 0 (elements 0-127)
                    {
                        simd<uint8_t, 32> ql_lo = ql0_a.select<32, 1>(0);
                        simd<uint8_t, 32> ql_hi = ql0_a.select<32, 1>(32);
                        simd<uint8_t, 32> qh_v = qh0.select<32, 1>(0);

                        simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
                        simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
                        simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
                        simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

                        fq1.select<16,1>(0) *= d0*(float)sc0[0]; fq1.select<16,1>(16) *= d0*(float)sc0[1];
                        fq2.select<16,1>(0) *= d0*(float)sc0[2]; fq2.select<16,1>(16) *= d0*(float)sc0[3];
                        fq3.select<16,1>(0) *= d0*(float)sc0[4]; fq3.select<16,1>(16) *= d0*(float)sc0[5];
                        fq4.select<16,1>(0) *= d0*(float)sc0[6]; fq4.select<16,1>(16) *= d0*(float)sc0[7];

                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq1 * in0.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq2 * in0.select<32,1>(32));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq3 * in1.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq4 * in1.select<32,1>(32));
                    }

                    // Block 0, chunk 1 (elements 128-255)
                    {
                        simd<uint8_t, 32> ql_lo = ql0_b.select<32, 1>(0);
                        simd<uint8_t, 32> ql_hi = ql0_b.select<32, 1>(32);
                        simd<uint8_t, 32> qh_v = qh0.select<32, 1>(32);

                        simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
                        simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
                        simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
                        simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

                        fq1.select<16,1>(0) *= d0*(float)sc0[8]; fq1.select<16,1>(16) *= d0*(float)sc0[9];
                        fq2.select<16,1>(0) *= d0*(float)sc0[10]; fq2.select<16,1>(16) *= d0*(float)sc0[11];
                        fq3.select<16,1>(0) *= d0*(float)sc0[12]; fq3.select<16,1>(16) *= d0*(float)sc0[13];
                        fq4.select<16,1>(0) *= d0*(float)sc0[14]; fq4.select<16,1>(16) *= d0*(float)sc0[15];

                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq1 * in2.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq2 * in2.select<32,1>(32));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq3 * in3.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq4 * in3.select<32,1>(32));
                    }

                    // Block 1, chunk 0 (elements 256-383)
                    {
                        simd<uint8_t, 32> ql_lo = ql1_a.select<32, 1>(0);
                        simd<uint8_t, 32> ql_hi = ql1_a.select<32, 1>(32);
                        simd<uint8_t, 32> qh_v = qh1.select<32, 1>(0);

                        simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
                        simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
                        simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
                        simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

                        fq1.select<16,1>(0) *= d1*(float)sc1[0]; fq1.select<16,1>(16) *= d1*(float)sc1[1];
                        fq2.select<16,1>(0) *= d1*(float)sc1[2]; fq2.select<16,1>(16) *= d1*(float)sc1[3];
                        fq3.select<16,1>(0) *= d1*(float)sc1[4]; fq3.select<16,1>(16) *= d1*(float)sc1[5];
                        fq4.select<16,1>(0) *= d1*(float)sc1[6]; fq4.select<16,1>(16) *= d1*(float)sc1[7];

                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq1 * in4.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq2 * in4.select<32,1>(32));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq3 * in5.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq4 * in5.select<32,1>(32));
                    }

                    // Block 1, chunk 1 (elements 384-511)
                    {
                        simd<uint8_t, 32> ql_lo = ql1_b.select<32, 1>(0);
                        simd<uint8_t, 32> ql_hi = ql1_b.select<32, 1>(32);
                        simd<uint8_t, 32> qh_v = qh1.select<32, 1>(32);

                        simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
                        simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
                        simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
                        simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

                        fq1.select<16,1>(0) *= d1*(float)sc1[8]; fq1.select<16,1>(16) *= d1*(float)sc1[9];
                        fq2.select<16,1>(0) *= d1*(float)sc1[10]; fq2.select<16,1>(16) *= d1*(float)sc1[11];
                        fq3.select<16,1>(0) *= d1*(float)sc1[12]; fq3.select<16,1>(16) *= d1*(float)sc1[13];
                        fq4.select<16,1>(0) *= d1*(float)sc1[14]; fq4.select<16,1>(16) *= d1*(float)sc1[15];

                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq1 * in6.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq2 * in6.select<32,1>(32));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq3 * in7.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq4 * in7.select<32,1>(32));
                    }

                    acc_idx = (acc_idx + 1) & 0x7;
                }

                // Handle odd tail super-block when per-thread block count is odd (e.g. ncols=256 or 768)
                if (block_even < block_end) {
                    const int b = block_even;
                    const uint8_t* blk0 = row_ptr + (size_t)b * Q6K_BLOCK_BYTES;

                    simd<uint8_t, 64> ql0_a = block_load<uint8_t, 64>(blk0, properties{alignment<1>});
                    simd<uint8_t, 64> ql0_b = block_load<uint8_t, 64>(blk0 + 64, properties{alignment<1>});
                    simd<uint8_t, 64> qh0 = block_load<uint8_t, 64>(blk0 + 128, properties{alignment<1>});

                    int col = b * QK_K;
                    simd<float, 64> in0 = block_load<float, 64>(input + col);
                    simd<float, 64> in1 = block_load<float, 64>(input + col + 64);
                    simd<float, 64> in2 = block_load<float, 64>(input + col + 128);
                    simd<float, 64> in3 = block_load<float, 64>(input + col + 192);

                    float d0 = (float)(*(const sycl::half*)(blk0 + 208));
                    const int8_t* sc0 = (const int8_t*)(blk0 + 192);

                    // Block 0, chunk 0 (elements 0-127)
                    {
                        simd<uint8_t, 32> ql_lo = ql0_a.select<32, 1>(0);
                        simd<uint8_t, 32> ql_hi = ql0_a.select<32, 1>(32);
                        simd<uint8_t, 32> qh_v = qh0.select<32, 1>(0);

                        simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
                        simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
                        simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
                        simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

                        fq1.select<16,1>(0) *= d0*(float)sc0[0]; fq1.select<16,1>(16) *= d0*(float)sc0[1];
                        fq2.select<16,1>(0) *= d0*(float)sc0[2]; fq2.select<16,1>(16) *= d0*(float)sc0[3];
                        fq3.select<16,1>(0) *= d0*(float)sc0[4]; fq3.select<16,1>(16) *= d0*(float)sc0[5];
                        fq4.select<16,1>(0) *= d0*(float)sc0[6]; fq4.select<16,1>(16) *= d0*(float)sc0[7];

                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq1 * in0.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq2 * in0.select<32,1>(32));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq3 * in1.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq4 * in1.select<32,1>(32));
                    }

                    // Block 0, chunk 1 (elements 128-255)
                    {
                        simd<uint8_t, 32> ql_lo = ql0_b.select<32, 1>(0);
                        simd<uint8_t, 32> ql_hi = ql0_b.select<32, 1>(32);
                        simd<uint8_t, 32> qh_v = qh0.select<32, 1>(32);

                        simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
                        simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
                        simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
                        simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

                        fq1.select<16,1>(0) *= d0*(float)sc0[8]; fq1.select<16,1>(16) *= d0*(float)sc0[9];
                        fq2.select<16,1>(0) *= d0*(float)sc0[10]; fq2.select<16,1>(16) *= d0*(float)sc0[11];
                        fq3.select<16,1>(0) *= d0*(float)sc0[12]; fq3.select<16,1>(16) *= d0*(float)sc0[13];
                        fq4.select<16,1>(0) *= d0*(float)sc0[14]; fq4.select<16,1>(16) *= d0*(float)sc0[15];

                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq1 * in2.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq2 * in2.select<32,1>(32));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq3 * in3.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq4 * in3.select<32,1>(32));
                    }
                }
            }
        }

        // Reduce 8 partial sums
        float partial_sum = detail::sum<float, float, 8>(partial_sums);

        // SLM store
        if (row_tid < ROWS) {
            uint32_t slm_off = (uint32_t)(row_tid * K_SPLIT + k_tid) * (uint32_t)sizeof(float);
            slm_block_store<float, 1>(slm_off, simd<float, 1>(partial_sum));
        }

        barrier();

        // SLM reduce and output
        if (k_tid == 0 && row_tid < ROWS) {
            int row = n_start + row_tid;
            if (row < nrows) {
                uint32_t slm_base = (uint32_t)(row_tid * K_SPLIT) * (uint32_t)sizeof(float);
                if constexpr (K_SPLIT == 1) {
                    output[row] = slm_block_load<float, 1>(slm_base)[0];
                } else if constexpr (K_SPLIT == 2) {
                    simd<float, 2> r = slm_block_load<float, 2>(slm_base);
                    output[row] = r[0] + r[1];
                } else {
                    simd<float, K_SPLIT> r = slm_block_load<float, K_SPLIT>(slm_base);
                    output[row] = detail::sum<float, float, K_SPLIT>(r);
                }
            }
        }
    }
};

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q6_k(
    const void* weight, const float* input, float* output,
    int nrows, int ncols)
{
    if (nrows <= 0 || ncols <= 0 || (ncols % QK_K) != 0) return -1;
    try {
        auto& queue = get_queue();
        constexpr int ROWS = 4;
        constexpr int K_SPLIT = 1;  // No K-split on LNL iGPU (only 512 threads)
        constexpr int LOCAL_SIZE = ROWS * K_SPLIT;  // 4
        int num_groups = (nrows + ROWS - 1) / ROWS;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(num_groups * LOCAL_SIZE, LOCAL_SIZE),
                Q6K_GEMV_Kernel<ROWS, K_SPLIT>{weight, input, output, nrows, ncols});
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q6_k kernel error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q6_k kernel error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd q6_k kernel unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// SOA f32-in f32-out Q6_K "aosparity" kernel
// ---------------------------------------------------------------------------
// Identical ESIMD structure + identical inner-compute statements as
// `Q6K_GEMV_Kernel` above — only the byte-load base pointers differ (SOA
// ql_row[128/block], qh_row[64/block], sc_row[16/block], d_row[1/block]
// instead of AOS blk+offset). Because the `simd<...>` ops and
// `detail::sum` reductions are textually identical, icpx compiles the same
// ESIMD ISA, and the f32 output is bit-identical to
// `laiath_esimd_dequant_matvec_q6_k`. Verified via LAIATH_DBG_AOSPARITY=1.
// ============================================================================
template<int ROWS, int K_SPLIT>
struct Q6K_GEMV_SOA_Kernel {
    const uint8_t* ql_base;   // [nrows * blocks_per_row * 128]
    const uint8_t* qh_base;   // [nrows * blocks_per_row * 64]
    const int8_t*  sc_base;   // [nrows * blocks_per_row * 16]
    const sycl::half* d_base; // [nrows * blocks_per_row]
    const float* input;
    float* output;
    int nrows, ncols;

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        constexpr int VL = 512;
        constexpr int SLM_SIZE = ROWS * K_SPLIT * (int)sizeof(float);
        slm_init(SLM_SIZE);

        const int local_id = (int)item.get_local_id(0);
        const int group_id = (int)item.get_group(0);
        const int n_start = group_id * ROWS;
        if (n_start >= nrows) return;

        const int k_tid = local_id % K_SPLIT;
        const int row_tid = local_id / K_SPLIT;

        const int blocks_per_row = ncols / QK_K;
        const int block_start = (k_tid * blocks_per_row) / K_SPLIT;
        const int block_end = ((k_tid + 1) * blocks_per_row) / K_SPLIT;
        const int block_even = block_start + ((block_end - block_start) & ~1);

        simd<float, 8> partial_sums(0.0f);
        int acc_idx = 0;

        if (row_tid < ROWS) {
            int row = n_start + row_tid;
            if (row < nrows) {
                // SOA base pointers for this row.
                const uint8_t*    ql_row = ql_base + (size_t)row * blocks_per_row * 128;
                const uint8_t*    qh_row = qh_base + (size_t)row * blocks_per_row * 64;
                const int8_t*     sc_row = sc_base + (size_t)row * blocks_per_row * 16;
                const sycl::half* d_row  = d_base  + (size_t)row * blocks_per_row;

                for (int b = block_start; b < block_even; b += 2) {
                    // Block 0 SOA loads (b): ql[128], qh[64] split to match AOS.
                    simd<uint8_t, 64> ql0_a = block_load<uint8_t, 64>(ql_row + (size_t)b * 128,           properties{alignment<1>});
                    simd<uint8_t, 64> ql0_b = block_load<uint8_t, 64>(ql_row + (size_t)b * 128 + 64,      properties{alignment<1>});
                    simd<uint8_t, 64> qh0   = block_load<uint8_t, 64>(qh_row + (size_t)b * 64,            properties{alignment<1>});

                    // Block 1 SOA loads (b+1).
                    simd<uint8_t, 64> ql1_a = block_load<uint8_t, 64>(ql_row + (size_t)(b+1) * 128,       properties{alignment<1>});
                    simd<uint8_t, 64> ql1_b = block_load<uint8_t, 64>(ql_row + (size_t)(b+1) * 128 + 64,  properties{alignment<1>});
                    simd<uint8_t, 64> qh1   = block_load<uint8_t, 64>(qh_row + (size_t)(b+1) * 64,        properties{alignment<1>});

                    int col = b * QK_K;
                    simd<float, 64> in0 = block_load<float, 64>(input + col);
                    simd<float, 64> in1 = block_load<float, 64>(input + col + 64);
                    simd<float, 64> in2 = block_load<float, 64>(input + col + 128);
                    simd<float, 64> in3 = block_load<float, 64>(input + col + 192);
                    simd<float, 64> in4 = block_load<float, 64>(input + col + 256);
                    simd<float, 64> in5 = block_load<float, 64>(input + col + 320);
                    simd<float, 64> in6 = block_load<float, 64>(input + col + 384);
                    simd<float, 64> in7 = block_load<float, 64>(input + col + 448);

                    // SOA scales and d (small scalar loads).
                    float d0 = (float)(d_row[b]);
                    float d1 = (float)(d_row[b + 1]);
                    const int8_t* sc0 = sc_row + (size_t)b * 16;
                    const int8_t* sc1 = sc_row + (size_t)(b + 1) * 16;

                    // === Inner compute: textually identical to AOS ESIMD ===
                    // Block 0, chunk 0 (elements 0-127)
                    {
                        simd<uint8_t, 32> ql_lo = ql0_a.select<32, 1>(0);
                        simd<uint8_t, 32> ql_hi = ql0_a.select<32, 1>(32);
                        simd<uint8_t, 32> qh_v = qh0.select<32, 1>(0);

                        simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
                        simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
                        simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
                        simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

                        fq1.select<16,1>(0) *= d0*(float)sc0[0]; fq1.select<16,1>(16) *= d0*(float)sc0[1];
                        fq2.select<16,1>(0) *= d0*(float)sc0[2]; fq2.select<16,1>(16) *= d0*(float)sc0[3];
                        fq3.select<16,1>(0) *= d0*(float)sc0[4]; fq3.select<16,1>(16) *= d0*(float)sc0[5];
                        fq4.select<16,1>(0) *= d0*(float)sc0[6]; fq4.select<16,1>(16) *= d0*(float)sc0[7];

                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq1 * in0.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq2 * in0.select<32,1>(32));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq3 * in1.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq4 * in1.select<32,1>(32));
                    }
                    // Block 0, chunk 1 (elements 128-255)
                    {
                        simd<uint8_t, 32> ql_lo = ql0_b.select<32, 1>(0);
                        simd<uint8_t, 32> ql_hi = ql0_b.select<32, 1>(32);
                        simd<uint8_t, 32> qh_v = qh0.select<32, 1>(32);

                        simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
                        simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
                        simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
                        simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

                        fq1.select<16,1>(0) *= d0*(float)sc0[8]; fq1.select<16,1>(16) *= d0*(float)sc0[9];
                        fq2.select<16,1>(0) *= d0*(float)sc0[10]; fq2.select<16,1>(16) *= d0*(float)sc0[11];
                        fq3.select<16,1>(0) *= d0*(float)sc0[12]; fq3.select<16,1>(16) *= d0*(float)sc0[13];
                        fq4.select<16,1>(0) *= d0*(float)sc0[14]; fq4.select<16,1>(16) *= d0*(float)sc0[15];

                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq1 * in2.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq2 * in2.select<32,1>(32));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq3 * in3.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq4 * in3.select<32,1>(32));
                    }
                    // Block 1, chunk 0 (elements 256-383)
                    {
                        simd<uint8_t, 32> ql_lo = ql1_a.select<32, 1>(0);
                        simd<uint8_t, 32> ql_hi = ql1_a.select<32, 1>(32);
                        simd<uint8_t, 32> qh_v = qh1.select<32, 1>(0);

                        simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
                        simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
                        simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
                        simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

                        fq1.select<16,1>(0) *= d1*(float)sc1[0]; fq1.select<16,1>(16) *= d1*(float)sc1[1];
                        fq2.select<16,1>(0) *= d1*(float)sc1[2]; fq2.select<16,1>(16) *= d1*(float)sc1[3];
                        fq3.select<16,1>(0) *= d1*(float)sc1[4]; fq3.select<16,1>(16) *= d1*(float)sc1[5];
                        fq4.select<16,1>(0) *= d1*(float)sc1[6]; fq4.select<16,1>(16) *= d1*(float)sc1[7];

                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq1 * in4.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq2 * in4.select<32,1>(32));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq3 * in5.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq4 * in5.select<32,1>(32));
                    }
                    // Block 1, chunk 1 (elements 384-511)
                    {
                        simd<uint8_t, 32> ql_lo = ql1_b.select<32, 1>(0);
                        simd<uint8_t, 32> ql_hi = ql1_b.select<32, 1>(32);
                        simd<uint8_t, 32> qh_v = qh1.select<32, 1>(32);

                        simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
                        simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
                        simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
                        simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

                        fq1.select<16,1>(0) *= d1*(float)sc1[8]; fq1.select<16,1>(16) *= d1*(float)sc1[9];
                        fq2.select<16,1>(0) *= d1*(float)sc1[10]; fq2.select<16,1>(16) *= d1*(float)sc1[11];
                        fq3.select<16,1>(0) *= d1*(float)sc1[12]; fq3.select<16,1>(16) *= d1*(float)sc1[13];
                        fq4.select<16,1>(0) *= d1*(float)sc1[14]; fq4.select<16,1>(16) *= d1*(float)sc1[15];

                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq1 * in6.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq2 * in6.select<32,1>(32));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq3 * in7.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq4 * in7.select<32,1>(32));
                    }

                    acc_idx = (acc_idx + 1) & 0x7;
                }

                // Handle odd tail super-block when per-thread block count is odd (e.g. ncols=256 or 768)
                if (block_even < block_end) {
                    const int b = block_even;
                    simd<uint8_t, 64> ql0_a = block_load<uint8_t, 64>(ql_row + (size_t)b * 128,      properties{alignment<1>});
                    simd<uint8_t, 64> ql0_b = block_load<uint8_t, 64>(ql_row + (size_t)b * 128 + 64, properties{alignment<1>});
                    simd<uint8_t, 64> qh0   = block_load<uint8_t, 64>(qh_row + (size_t)b * 64,       properties{alignment<1>});

                    int col = b * QK_K;
                    simd<float, 64> in0 = block_load<float, 64>(input + col);
                    simd<float, 64> in1 = block_load<float, 64>(input + col + 64);
                    simd<float, 64> in2 = block_load<float, 64>(input + col + 128);
                    simd<float, 64> in3 = block_load<float, 64>(input + col + 192);

                    float d0 = (float)(d_row[b]);
                    const int8_t* sc0 = sc_row + (size_t)b * 16;

                    // Block 0, chunk 0 (elements 0-127)
                    {
                        simd<uint8_t, 32> ql_lo = ql0_a.select<32, 1>(0);
                        simd<uint8_t, 32> ql_hi = ql0_a.select<32, 1>(32);
                        simd<uint8_t, 32> qh_v = qh0.select<32, 1>(0);

                        simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
                        simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
                        simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
                        simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

                        fq1.select<16,1>(0) *= d0*(float)sc0[0]; fq1.select<16,1>(16) *= d0*(float)sc0[1];
                        fq2.select<16,1>(0) *= d0*(float)sc0[2]; fq2.select<16,1>(16) *= d0*(float)sc0[3];
                        fq3.select<16,1>(0) *= d0*(float)sc0[4]; fq3.select<16,1>(16) *= d0*(float)sc0[5];
                        fq4.select<16,1>(0) *= d0*(float)sc0[6]; fq4.select<16,1>(16) *= d0*(float)sc0[7];

                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq1 * in0.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq2 * in0.select<32,1>(32));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq3 * in1.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq4 * in1.select<32,1>(32));
                    }
                    // Block 0, chunk 1 (elements 128-255)
                    {
                        simd<uint8_t, 32> ql_lo = ql0_b.select<32, 1>(0);
                        simd<uint8_t, 32> ql_hi = ql0_b.select<32, 1>(32);
                        simd<uint8_t, 32> qh_v = qh0.select<32, 1>(32);

                        simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
                        simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
                        simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
                        simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

                        fq1.select<16,1>(0) *= d0*(float)sc0[8]; fq1.select<16,1>(16) *= d0*(float)sc0[9];
                        fq2.select<16,1>(0) *= d0*(float)sc0[10]; fq2.select<16,1>(16) *= d0*(float)sc0[11];
                        fq3.select<16,1>(0) *= d0*(float)sc0[12]; fq3.select<16,1>(16) *= d0*(float)sc0[13];
                        fq4.select<16,1>(0) *= d0*(float)sc0[14]; fq4.select<16,1>(16) *= d0*(float)sc0[15];

                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq1 * in2.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq2 * in2.select<32,1>(32));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq3 * in3.select<32,1>(0));
                        partial_sums[acc_idx] += detail::sum<float,float,32>(fq4 * in3.select<32,1>(32));
                    }
                }
            }
        }

        float partial_sum = detail::sum<float, float, 8>(partial_sums);

        if (row_tid < ROWS) {
            uint32_t slm_off = (uint32_t)(row_tid * K_SPLIT + k_tid) * (uint32_t)sizeof(float);
            slm_block_store<float, 1>(slm_off, simd<float, 1>(partial_sum));
        }
        barrier();

        if (k_tid == 0 && row_tid < ROWS) {
            int row = n_start + row_tid;
            if (row < nrows) {
                uint32_t slm_base = (uint32_t)(row_tid * K_SPLIT) * (uint32_t)sizeof(float);
                if constexpr (K_SPLIT == 1) {
                    output[row] = slm_block_load<float, 1>(slm_base)[0];
                } else if constexpr (K_SPLIT == 2) {
                    simd<float, 2> r = slm_block_load<float, 2>(slm_base);
                    output[row] = r[0] + r[1];
                } else {
                    simd<float, K_SPLIT> r = slm_block_load<float, K_SPLIT>(slm_base);
                    output[row] = detail::sum<float, float, K_SPLIT>(r);
                }
            }
        }
    }
};

// ============================================================================
// Q6_K SOA f32-in m=1 fast path (perf round 7, task
// 11-24-minicpm5-15b-a25b-enable-s1-perf) for the small decode shapes of
// laiath_esimd_dequant_matvec_q6_k_soa_aosparity: (2048, 512) shared-expert
// down and (256, 2048) attn_v. The 4-row kernel above is latency-bound there
// (byte-aligned loads, 16 horizontal sums per block, 2048 x 512 = 28 us).
// A 16-thread work-group holds R = 16 / KS rows; thread (r, k) of a row
// handles blocks k, k+KS, ... with lane-wise simd<float,16> accumulation
// (no per-block horizontal sums), folds the accumulator in a fixed tree
// (8,4,2,1), and thread k == 0 adds the KS partials from SLM in k order
// (KS == 1: no SLM, the thread writes its row). Fixed reduction order, no
// atomics: run-to-run bit-identical. NOT bit-identical to the 4-row kernel
// or to the AOS laiath_esimd_dequant_matvec_q6_k (f32 summation reorder
// only); every call of this entry for a gated shape takes this path, so a
// given tensor is always computed the same way. Gated to the measured shapes:
// round 7: (2048,512) and (256,2048); WP-R5-G6 (S1 perf r5, MiniCPM5-2B decode):
// down (2048 rows x 6144 cols, <24,4>); WP-R6-LM: lm_head (<8,1>, ncols 2048), taken ONLY when the caller passes
// Q6K_M1_FLAG_LM_HEAD to the _ex entry (the llama-arch lm_head; validated on MiniCPM5-2B 130560 x 2048, accepted
// on the real-hidden absolute bound); never keyed on a vocab size. The down and lm_head configs are EXCEPTIONS to AOS
// bit-identity too (REORDER numerics, CPU f32 oracle ULT). Every other
// shape keeps the aosparity kernel bit-identical to AOS. The m-row mirror
// (laiath_esimd_dequant_matvec_q6_k_soa_aosparity_m) is NOT extended to the
// G6 shape: it returns -2 for it and callers loop this m1 entry.
// ============================================================================
template<int BPR, int KS>
static void submit_q6k_soa_m1_ksplit(
    sycl::queue& queue,
    const uint8_t* ql_base, const uint8_t* qh_base, const int8_t* sc_base,
    const sycl::half* d_base, const float* input, float* output, int nrows)
{
    static_assert(KS == 1 || KS == 2 || KS == 4 || KS == 8 || KS == 16,
                  "q6k m1 ksplit: KS must be 1, 2, 4, 8 or 16 (slm_block_load width)");
    static_assert(BPR % KS == 0, "q6k m1 ksplit: KS must divide the blocks per row");
    constexpr int WG = 16;
    constexpr int R = WG / KS;
    constexpr int NB = BPR / KS;   // blocks per thread
    const int ngroups = (nrows + R - 1) / R;
    queue.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)ngroups * WG, WG),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                if constexpr (KS > 1) slm_init(WG * sizeof(float));
                const int lid = (int)it.get_local_id(0);
                const int rl  = lid / KS;
                const int k   = lid % KS;
                const int n   = (int)it.get_group(0) * R + rl;
                simd<float, 1> p = 0.0f;
                if (n < nrows) {   // tail rows skip loads, still hit the barrier
                    simd<float, 16> acc = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < NB; ++j) {
                        const int b = k + j * KS;
                        const size_t bi = (size_t)n * BPR + b;
                        const float d = (float)d_base[bi];
                        simd<uint32_t, 4> s32 = block_load<uint32_t, 4>(
                            (const uint32_t*)(sc_base + bi * 16));
                        simd<int8_t, 16> s8 = s32.template bit_cast_view<int8_t>();
                        simd<float, 16> ds = s8;
                        ds *= d;
                        simd<uint8_t, 128> ql;
                        ql.template select<64, 1>(0)  = block_load<uint8_t, 64>(ql_base + bi * 128);
                        ql.template select<64, 1>(64) = block_load<uint8_t, 64>(ql_base + bi * 128 + 64);
                        simd<uint8_t, 64> qh = block_load<uint8_t, 64>(qh_base + bi * 64);
                        simd<float, 256> yb;
                        #pragma unroll
                        for (int c4 = 0; c4 < 4; ++c4)
                            yb.template select<64, 1>(c4 * 64) =
                                block_load<float, 64>(input + b * QK_K + c4 * 64);

                        #pragma unroll
                        for (int c = 0; c < 2; ++c) {          // 128-element half of the block
                            #pragma unroll
                            for (int hh = 0; hh < 2; ++hh) {   // 16-lane half (scale index is)
                                simd<uint8_t, 16> lo = ql.template select<16, 1>(c * 64 + hh * 16);
                                simd<uint8_t, 16> hi = ql.template select<16, 1>(c * 64 + 32 + hh * 16);
                                simd<uint8_t, 16> qv = qh.template select<16, 1>(c * 32 + hh * 16);
                                simd<float, 16> f1 = (lo & (uint8_t)0x0F) | ((qv & (uint8_t)0x03) << 4);
                                simd<float, 16> f2 = (hi & (uint8_t)0x0F) | (((qv >> 2) & (uint8_t)0x03) << 4);
                                simd<float, 16> f3 = (lo >> 4) | (((qv >> 4) & (uint8_t)0x03) << 4);
                                simd<float, 16> f4 = (hi >> 4) | ((qv >> 6) << 4);
                                const int y0 = c * 128 + hh * 16;
                                const int s0 = c * 8 + hh;
                                acc += ((f1 - 32.0f) * (float)ds[s0 + 0]) * yb.template select<16, 1>(y0);
                                acc += ((f2 - 32.0f) * (float)ds[s0 + 2]) * yb.template select<16, 1>(y0 + 32);
                                acc += ((f3 - 32.0f) * (float)ds[s0 + 4]) * yb.template select<16, 1>(y0 + 64);
                                acc += ((f4 - 32.0f) * (float)ds[s0 + 6]) * yb.template select<16, 1>(y0 + 96);
                            }
                        }
                    }
                    simd<float, 8> t8 = acc.template select<8, 1>(0) + acc.template select<8, 1>(8);
                    simd<float, 4> t4 = t8.template select<4, 1>(0) + t8.template select<4, 1>(4);
                    simd<float, 2> t2 = t4.template select<2, 1>(0) + t4.template select<2, 1>(2);
                    p = t2.template select<1, 1>(0) + t2.template select<1, 1>(1);
                    if constexpr (KS == 1) {
                        output[n] = p[0];
                    } else {
                        slm_block_store<float, 1>(lid * sizeof(float), p);
                    }
                }
                if constexpr (KS > 1) {
                    barrier();
                    if (n < nrows && k == 0) {
                        simd<float, KS> v = slm_block_load<float, KS>(rl * KS * sizeof(float));
                        float t = v[0];
                        #pragma unroll
                        for (int i = 1; i < KS; ++i) t += v[i];
                        output[n] = t;
                    }
                }
            });
    });
}

// Dispatch diagnostics of the Q6K m=1 entry (stderr, existing FAST_DISPATCH style).
//   Default: one FAST_DISPATCH line per call site (cfg), on its first call. The per-call cost is one
//   relaxed load of the site's flag (no RMW, no table scan on the decode hot path).
//   LAIATH_FAST_DISPATCH_HIST=1 (read once): one line per distinct (nrows, ncols) plus a per-shape call
//   count, printed as a histogram at process exit. Lock-free, 16 slots (a model uses a handful of Q6K
//   shapes); a full table drops new keys. A slot's cfg is published (release) only after its key CAS
//   is won, so no thread writes a slot it does not own; the exit dump reads cfg with acquire.
struct Q6kDispatchSlot {
    std::atomic<uint64_t> key{0};
    std::atomic<uint32_t> cnt{0};
    std::atomic<const char*> cfg{nullptr};
};
static Q6kDispatchSlot g_q6k_disp[16];
static void q6k_dispatch_hist_dump() {
    for (auto& sl : g_q6k_disp) {
        const uint64_t k = sl.key.load(std::memory_order_acquire);
        if (k == 0) continue;
        const char* cfg = sl.cfg.load(std::memory_order_acquire);
        std::fprintf(stderr, "FAST_DISPATCH_HIST q6k_soa_m1 nrows=%u ncols=%u cfg=%s calls=%u\n",
                     (unsigned)(k >> 32), (unsigned)(k & 0xffffffffu), cfg ? cfg : "?",
                     sl.cnt.load(std::memory_order_relaxed));
    }
}
static bool q6k_dispatch_hist_on() {
    static const bool on = [] {
        const char* e = std::getenv("LAIATH_FAST_DISPATCH_HIST");
        const bool v = e && e[0] == '1';
        if (v) std::atexit(q6k_dispatch_hist_dump);
        return v;
    }();
    return on;
}
// `site_seen`: the calling site's own one-time flag (a function-local static at each call site).
static void q6k_dispatch_note(std::atomic<bool>& site_seen, int nrows, int ncols, const char* cfg) {
    if (!q6k_dispatch_hist_on()) {
        if (!site_seen.load(std::memory_order_relaxed) && !site_seen.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "FAST_DISPATCH q6k_soa_m1 nrows=%d ncols=%d cfg=%s\n", nrows, ncols, cfg);
        return;
    }
    const uint64_t key = ((uint64_t)(uint32_t)nrows << 32) | (uint32_t)ncols;
    for (auto& sl : g_q6k_disp) {
        uint64_t cur = sl.key.load(std::memory_order_acquire);
        if (cur == 0) {
            if (sl.key.compare_exchange_strong(cur, key, std::memory_order_acq_rel, std::memory_order_acquire)) {
                sl.cfg.store(cfg, std::memory_order_release);
                std::fprintf(stderr, "FAST_DISPATCH q6k_soa_m1 nrows=%d ncols=%d cfg=%s\n", nrows, ncols, cfg);
                sl.cnt.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            // lost the CAS: `cur` now holds the winner's key (same key -> count below, else next slot)
        }
        if (cur == key) { sl.cnt.fetch_add(1, std::memory_order_relaxed); return; }
    }
}
#define Q6K_DISPATCH_NOTE(nrows, ncols, cfg) \
    do { static std::atomic<bool> q6k_site_seen_{false}; q6k_dispatch_note(q6k_site_seen_, (nrows), (ncols), (cfg)); } while (0)

// Shape/alignment gate for submit_q6k_soa_m1_ksplit; false = not taken.
// `lm_head`: the caller passed Q6K_M1_FLAG_LM_HEAD (only the llama-arch lm_head does). The <8,1> lm_head config is keyed on
// that caller role, never on a vocab size: an unflagged call of any shape keeps the round-7 / G6 gate below.
static bool q6k_soa_m1_fast_try(
    sycl::queue& queue, const void* ql, const void* qh, const void* sc, const void* d,
    const float* input, float* output, int nrows, int ncols, bool lm_head)
{
    // WP-R6-LM: flagged lm_head at ncols 2048 (structural guard: BPR 8 is the <8,1> template's blocks per row), REORDER numerics.
    const bool lm_head_ks1 = lm_head && ncols == 2048;
    const bool shape_ok = (nrows == 2048 && ncols == 512) || (nrows == 256 && ncols == 2048)
                       || (nrows == 2048 && ncols == 6144)  // WP-R5-G6: down, BPR 24
                       || lm_head_ks1;
    // FAST_DISPATCH q6k_soa_m1 lm_head: gate re-enabled in r6 on the real-hidden bound (ORACLE err_gap, ORACLE_TF; WP-R6-LM).
    if (!shape_ok) return false;
    if (((uintptr_t)ql & 15u) != 0 || ((uintptr_t)qh & 15u) != 0 ||
        ((uintptr_t)sc & 3u) != 0  || ((uintptr_t)d & 1u) != 0 || ((uintptr_t)input & 15u) != 0)
        return false;
    const uint8_t* qlp = (const uint8_t*)ql;
    const uint8_t* qhp = (const uint8_t*)qh;
    const int8_t*  scp = (const int8_t*)sc;
    const sycl::half* dp = (const sycl::half*)d;
    // KS per shape from the round-7 sweep (B390, weights rotated over 128 MB):
    // 2048x512: KS=1 9.43 us, KS=2 9.65 us; 256x2048: KS=2 7.25, KS=4 8.1, KS=8 7.33.
    // WP-R5-G6 (B65, experiments/r5-E-e2_gemv.log us_cold): 2048x6144 KS4 32.13 us
    // (fallback 50.54). lm_head KS1 (583.0 vs 836.8 us): r5 rejected it on a relative metric over random inputs; r6 gates it on
    // the real-hidden absolute bound (WP-R6-LM).
    if (ncols == 512) {
        Q6K_DISPATCH_NOTE(nrows, ncols, "ksplit_bpr2_ks1");
        submit_q6k_soa_m1_ksplit<2, 1>(queue, qlp, qhp, scp, dp, input, output, nrows);
    } else if (ncols == 6144) {
        Q6K_DISPATCH_NOTE(nrows, ncols, "ksplit_bpr24_ks4");
        submit_q6k_soa_m1_ksplit<24, 4>(queue, qlp, qhp, scp, dp, input, output, nrows);
    } else if (lm_head_ks1) {   // flagged lm_head: one launch per token, KS1 (E2 at vocab 130560: 583.0 vs 836.8 us fallback)
        Q6K_DISPATCH_NOTE(nrows, ncols, "ksplit_bpr8_ks1");
        submit_q6k_soa_m1_ksplit<8, 1>(queue, qlp, qhp, scp, dp, input, output, nrows);
    } else {
        Q6K_DISPATCH_NOTE(nrows, ncols, "ksplit_bpr8_ks2");
        submit_q6k_soa_m1_ksplit<8, 2>(queue, qlp, qhp, scp, dp, input, output, nrows);
    }
    return true;
}

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q6_k_soa_aosparity_ex(
    const void* ql_base,
    const void* qh_base,
    const void* scales_base,
    const void* d_base,
    const float* input, float* output,
    int nrows, int ncols, int flags)
{
    if (nrows <= 0 || ncols <= 0 || (ncols % QK_K) != 0) return -1;
    if ((flags & ~Q6K_M1_FLAG_LM_HEAD) != 0) return -1;   // unknown role bit: refuse, no launch
    try {
        auto& queue = get_queue();
        if (q6k_soa_m1_fast_try(queue, ql_base, qh_base, scales_base, d_base, input, output, nrows, ncols,
                                (flags & Q6K_M1_FLAG_LM_HEAD) != 0))
            return 0;
        Q6K_DISPATCH_NOTE(nrows, ncols, "fallback_gemv_soa_4x1");
        constexpr int ROWS = 4;
        constexpr int K_SPLIT = 1;
        constexpr int LOCAL_SIZE = ROWS * K_SPLIT;
        int num_groups = (nrows + ROWS - 1) / ROWS;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(num_groups * LOCAL_SIZE, LOCAL_SIZE),
                Q6K_GEMV_SOA_Kernel<ROWS, K_SPLIT>{
                    (const uint8_t*)ql_base,
                    (const uint8_t*)qh_base,
                    (const int8_t*)scales_base,
                    (const sycl::half*)d_base,
                    input, output, nrows, ncols});
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q6_k_soa_aosparity kernel error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q6_k_soa_aosparity kernel error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd q6_k_soa_aosparity kernel unknown foreign exception\n");
        return -3;
    }
}

// Role-free entry: every caller except the llama-arch lm_head. flags 0 = no caller role, so the <8,1> lm_head config is never taken.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q6_k_soa_aosparity(
    const void* ql_base,
    const void* qh_base,
    const void* scales_base,
    const void* d_base,
    const float* input, float* output,
    int nrows, int ncols)
{
    return laiath_esimd_dequant_matvec_q6_k_soa_aosparity_ex(ql_base, qh_base, scales_base, d_base, input, output, nrows, ncols, 0);
}

// ============================================================================
// ESIMD Q6_K DPAS — FORWARDER STUB (kept for prefill, not used for decode GEMV)
//
// NOTE (2026-04-28, Phase-1b plumbing for Q4_K_M fast-decode task
// `04-28-q4km-fast-decode-mtp`, research.md §8 + beta §(b)): this symbol is
// a forwarder stub that delegates to `laiath_esimd_dequant_matvec_q6_k`. It
// is NOT a true DPAS matmul; the historical "kept for prefill" comment does
// not imply DPAS-level performance. Callers should not assume DPAS-level
// throughput from this symbol. A true DPAS Q6_K prefill kernel is future
// work (research.md §8 outside current scope). The Phase-2 step 2 Q6_K SOA
// `_bf16in` / `_bf16in_m` decode GEMV authored via `gemv-gguf-quant` is
// the first real Q6_K SOA kernel; it does NOT clone from this stub — it
// clones the Q4_0 SOA outer loop and drops in the Q6_K AOS dequant body
// from `Q6K_GEMV_Kernel<ROWS,K_SPLIT>` above (lines 29-222).
// ============================================================================

#include <sycl/ext/intel/experimental/esimd/memory.hpp>
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx_ns = sycl::ext::intel::esimd::xmx;


// ============================================================================
// ESIMD Q8_0 dequant-matvec
// ============================================================================

static constexpr int QK8_0 = 32;
static constexpr int Q8_BLOCK_BYTES = 34;

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0(
    const void* weight, const float* input, float* output,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const int blocks_per_row = ncols / QK8_0;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(nrows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    const int row = (int)idx[0];
                    const uint8_t* row_ptr = (const uint8_t*)weight + (size_t)row * blocks_per_row * Q8_BLOCK_BYTES;

                    float sum = 0.0f;

                    for (int b = 0; b < blocks_per_row; b++) {
                        const uint8_t* blk = row_ptr + b * Q8_BLOCK_BYTES;
                        float d = (float)(*(const sycl::half*)blk);

                        simd<int8_t, 32> qs = block_load<int8_t, 32>(
                            (const int8_t*)(blk + 2), properties{alignment<1>});

                        int col = b * QK8_0;
                        simd<float, 32> in_v = block_load<float, 32>(input + col);

                        simd<float, 32> w_f = convert<float>(qs);
                        sum += d * detail::sum<float, float, 32>(w_f * in_v);
                    }

                    output[row] = sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q8_0 kernel error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q8_0 kernel error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd q8_0 kernel unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD Q8_0 SOA dequant-matvec
//
// Uses SOA (Structure of Arrays) weight layout for aligned ESIMD block_load:
//   scales: fp16[], contiguous [nrows * blocks_per_row] scales
//   values: int8[], contiguous [nrows * blocks_per_row * 32] quantized values
//
// Key improvement over interleaved: values for consecutive blocks are contiguous,
// enabling block_load<int8_t, 64> across 2 blocks per load (no 34-byte stride).
// 8 rotating partial_sums accumulators hide FMA latency.
// ============================================================================

// ============================================================================
// ESIMD Q8_0 SOA AOS-parity kernel: mirrors `laiath_esimd_dequant_matvec_q8_0`
// (the AOS ESIMD kernel) bit-for-bit. Same per-block `sum += d * dot(w*x)`
// math, same scalar `sum` accumulator, same reduction order — only the
// byte-load addresses differ (SOA scales[b], values[b*32] instead of
// AOS blk+offset). Because the inner compute is textually identical, icpx
// generates the same ISA, and the f32 output is bit-identical to the
// AOS kernel. Verified 0-diff under LAIATH_DBG_AOSPARITY=1.
//
// Unlike `laiath_esimd_dequant_matvec_q8_0_soa` above (which uses 8
// rotating partial_sums + 2-block unroll for throughput), this variant
// keeps the AOS reduction order so the output is bit-identical and MTP
// accept-rate-safe.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(
    const void* scales_base,  // fp16[nrows * blocks_per_row]
    const void* values_base,  // int8[nrows * blocks_per_row * 32]
    const float* input,
    float* output,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const int blocks_per_row = ncols / QK8_0;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(nrows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    const int row = (int)idx[0];
                    const sycl::half* row_scales = (const sycl::half*)scales_base
                        + (size_t)row * blocks_per_row;
                    const int8_t* row_values = (const int8_t*)values_base
                        + (size_t)row * blocks_per_row * QK8_0;

                    float sum = 0.0f;

                    for (int b = 0; b < blocks_per_row; b++) {
                        float d = (float)row_scales[b];

                        simd<int8_t, 32> qs = block_load<int8_t, 32>(
                            row_values + b * QK8_0, properties{alignment<1>});

                        int col = b * QK8_0;
                        simd<float, 32> in_v = block_load<float, 32>(input + col);

                        simd<float, 32> w_f = convert<float>(qs);
                        sum += d * detail::sum<float, float, 32>(w_f * in_v);
                    }

                    output[row] = sum;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q8_0_soa_aosparity_esimd error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q8_0_soa_aosparity_esimd error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd q8_0_soa_aosparity_esimd unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Batched (multi-M) variant of the Q8_0 SOA AOS-parity kernel above.
//
// PURPOSE: The M=1 kernel (`..._aosparity_esimd`) is called once per token in
// GDN's LAIATH_GDN_QKV_FORCE_AOSPARITY prefill loop, re-reading the full weight
// matrix (~8.5 MB) every token.
//
// BIT-IDENTITY (non-negotiable — the whole point of PR #893): for each token
// mi, the per-block scalar accumulation `sums[j] += d * detail::sum<...,32>(w_f*in_v)`
// is TEXTUALLY IDENTICAL to the M=1 kernel's `sum += d * detail::sum<...,32>(w_f*in_v)`,
// runs over blocks b in the SAME increasing order, and each token's accumulator
// is independent (no cross-M partial-sum tree, no reordering across blocks).
// Therefore the f32 output is bit-for-bit equal to calling the M=1 kernel M
// times sequentially. `w_f = convert<float>(qs)` is decoded once per block and
// reused across the TM tokens of this tile — same decoded bytes each token.
//
// SCHEDULING (empirically tuned — see q8_0_aosparity_m_equiv_test bench):
//   A naive "one work-item per row, all M tokens in M scalar accumulators"
//   collapses weight DRAM traffic to 1x but is LATENCY/OCCUPANCY-bound on the
//   Arc 140V (M=48 → 64 accumulators spill; only nrows=4096 work-items) and only
//   beat the per-token loop 1.23x — because BOTH are compute-bound, not BW-bound,
//   so the byte-count win does not convert to wall-clock. Instead we launch a 2D
//   grid range<2>(ceil(m/TM), nrows): TM tokens per work-item (TM scalar
//   accumulators, no spill) × ceil(m/TM) tiles → many more concurrent
//   work-items and full occupancy. Weight is re-read ceil(m/TM)× (mostly from
//   L2), traded for occupancy. TM is the sweep knob.
//
// Input  layout: f32 [m, ncols]  (token mi at input + mi*ncols).
// Output layout: f32 [m, nrows]  (token mi at output + mi*nrows).
// ============================================================================
template <int TM>
static inline void submit_q8_0_soa_aosparity_esimd_m(
    sycl::queue& queue,
    const sycl::half* scales_base,  // fp16[nrows * blocks_per_row]
    const int8_t* values_base,      // int8[nrows * blocks_per_row * 32]
    const float* input,             // [m, ncols]
    float* output,                  // [m, nrows]
    int nrows, int ncols, int m)
{
    const int blocks_per_row = ncols / QK8_0;
    const int n_mtiles = (m + TM - 1) / TM;
    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::range<2>(n_mtiles, nrows),
            [=](sycl::id<2> idx) SYCL_ESIMD_KERNEL {
                const int mt  = (int)idx[0];
                const int row = (int)idx[1];
                const int m0  = mt * TM;
                const sycl::half* row_scales = scales_base
                    + (size_t)row * blocks_per_row;
                const int8_t* row_values = values_base
                    + (size_t)row * blocks_per_row * QK8_0;

                // One independent scalar accumulator per token in this tile
                // (matches the M=1 kernel's `float sum` exactly, one per token).
                float sums[TM];
                #pragma unroll
                for (int j = 0; j < TM; j++) sums[j] = 0.0f;

                for (int b = 0; b < blocks_per_row; b++) {
                    float d = (float)row_scales[b];

                    // Decode this weight block ONCE, reuse across the TM tokens.
                    simd<int8_t, 32> qs = block_load<int8_t, 32>(
                        row_values + b * QK8_0, properties{alignment<1>});
                    simd<float, 32> w_f = convert<float>(qs);

                    const int col = b * QK8_0;
                    #pragma unroll
                    for (int j = 0; j < TM; j++) {
                        const int mi = m0 + j;
                        if (mi < m) {
                            simd<float, 32> in_v = block_load<float, 32>(
                                input + (size_t)mi * ncols + col);
                            // TEXTUALLY IDENTICAL to the M=1 kernel's inner op.
                            sums[j] += d * detail::sum<float, float, 32>(w_f * in_v);
                        }
                    }
                }

                #pragma unroll
                for (int j = 0; j < TM; j++) {
                    const int mi = m0 + j;
                    if (mi < m) output[(size_t)mi * nrows + row] = sums[j];
                }
            });
    });
}

static inline int dispatch_q8_0_soa_aosparity_esimd_m(
    sycl::queue& queue,
    const sycl::half* scales, const int8_t* values,
    const float* input, float* output,
    int nrows, int ncols, int m, int tm)
{
    switch (tm) {
        case 1:  submit_q8_0_soa_aosparity_esimd_m<1>(queue, scales, values, input, output, nrows, ncols, m); break;
        case 2:  submit_q8_0_soa_aosparity_esimd_m<2>(queue, scales, values, input, output, nrows, ncols, m); break;
        case 4:  submit_q8_0_soa_aosparity_esimd_m<4>(queue, scales, values, input, output, nrows, ncols, m); break;
        case 8:  submit_q8_0_soa_aosparity_esimd_m<8>(queue, scales, values, input, output, nrows, ncols, m); break;
        case 16: submit_q8_0_soa_aosparity_esimd_m<16>(queue, scales, values, input, output, nrows, ncols, m); break;
        default: return -1;
    }
    return 0;
}

// Public FFI: f32 input [m, ncols] → f32 output [m, nrows], Q8_0 SOA AOS-parity.
// Bit-identical to calling `laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd`
// M times sequentially. M=1 routes straight to that kernel (zero tile overhead).
// TM=4 is the shipped default (best occupancy/weight-reuse balance on Arc 140V).
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m(
    const void* scales_base,  // fp16[nrows * blocks_per_row]
    const void* values_base,  // int8[nrows * blocks_per_row * 32]
    const float* input,       // [m, ncols]
    float* output,            // [m, nrows]
    int nrows, int ncols, int m)
{
    try {
        if (m <= 0) return -1;
        if (m == 1) {
            return laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(
                scales_base, values_base, input, output, nrows, ncols);
        }
        auto& queue = get_queue();
        return dispatch_q8_0_soa_aosparity_esimd_m(
            queue, (const sycl::half*)scales_base, (const int8_t*)values_base,
            input, output, nrows, ncols, m, /*tm=*/4);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_aosparity_esimd_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_aosparity_esimd_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_aosparity_esimd_m unknown foreign exception\n");
        return -3;
    }
}

// Sweep FFI (ULT only): explicit TM pick so the bench can find the best tile.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m_sweep(
    const void* scales_base, const void* values_base,
    const float* input, float* output,
    int nrows, int ncols, int m, int tm)
{
    try {
        if (m <= 0) return -1;
        auto& queue = get_queue();
        return dispatch_q8_0_soa_aosparity_esimd_m(
            queue, (const sycl::half*)scales_base, (const int8_t*)values_base,
            input, output, nrows, ncols, m, tm);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_aosparity_esimd_m_sweep error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_aosparity_esimd_m_sweep error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_aosparity_esimd_m_sweep unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// m-grid Q8_0 SOA AOS-parity entry (Gemma 4 batched verify / draft dense matvec).
//
// Why a new entry: the m=1 entry `laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd`
// is kept unchanged for its other callers; adding an m parameter to it would change
// the launch shape of every m=1 caller. This entry copies the m=1 math per row
// (`submit_q8_0_soa_aosparity_esimd_m<TM>`: per token the same scalar accumulator,
// the same increasing block order and the textually identical `sum += d * sum(w*x)`),
// so a verify row equals the decode row of the same input bit for bit, whatever m,
// TM or the position of the row inside the launch.
//
// ND-range: range<2>(ceil(m / TM), nrows), ONE launch for all m rows, m = 1 included
// (no forward to the m=1 kernel, so the items formula holds for every m). The only
// loops in a work-item are the K blocks of its row and the TM rows of its register
// tile (the tile shares the decoded weight block, never a reduction).
// TM (register tile) is a pure function of nrows: 16 for nrows >= 65536 (the tied
// LM head, weight-read bound: 16 rows per weight read), 4 otherwise (occupancy-bound
// shapes, the shipped TM of the `_esimd_m` entry).
// Refuses (non-zero, no launch) only on m < 1, nrows < 1 or ncols not a positive
// multiple of 32 (the m=1 entry has no other shape condition).
// ============================================================================
static inline int q8_0_soa_aosparity_m_tile(int nrows) {
    return nrows >= 65536 ? 16 : 4;
}

static inline bool q8_0_soa_aosparity_m_shape_ok(int nrows, int ncols, int m) {
    return m >= 1 && nrows >= 1 && ncols >= QK8_0 && (ncols % QK8_0) == 0;
}

extern "C" LAIATH_API
long long laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m_tile(int nrows) {
    return q8_0_soa_aosparity_m_tile(nrows);
}

// Global work-items the entry below submits for the same arguments (-1: refused).
extern "C" LAIATH_API
long long laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m_items(
    const void* /*scales_base*/, const void* /*values_base*/,
    const float* /*input*/, float* /*output*/,
    int nrows, int ncols, int m)
{
    if (!q8_0_soa_aosparity_m_shape_ok(nrows, ncols, m)) return -1;
    const long long tm = q8_0_soa_aosparity_m_tile(nrows);
    return ((m + tm - 1) / tm) * (long long)nrows;
}

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m(
    const void* scales_base,  // fp16[nrows * blocks_per_row]
    const void* values_base,  // int8[nrows * blocks_per_row * 32]
    const float* input,       // [m, ncols]
    float* output,            // [m, nrows]
    int nrows, int ncols, int m)
{
    try {
        if (!q8_0_soa_aosparity_m_shape_ok(nrows, ncols, m)) return -4;
        auto& queue = get_queue();
        return dispatch_q8_0_soa_aosparity_esimd_m(
            queue, (const sycl::half*)scales_base, (const int8_t*)values_base,
            input, output, nrows, ncols, m, q8_0_soa_aosparity_m_tile(nrows));
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_aosparity_m error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_aosparity_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_aosparity_m unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// VECTOR-ACCUMULATE variant of the Q8_0 SOA AOS-parity kernel.
//
// PURPOSE (round-2 ADR, LAIATH_AOSPARITY_VECACC): the M=1/batched AOS-parity
// kernels above were proven COMPUTE-bound on a 64-deep serial dependency
// (VTune + SPIR-V/genx-lowering): each of the `blocks_per_row` blocks does a
// 5-level cross-lane shuffle+add reduce (`detail::sum<float,float,32>`) whose
// SCALAR result feeds a loop-carried `sum += d * <reduce>` — a genuine
// Phi-carried dependency, so each iteration's critical path is a reduce tree
// + scalar FMA.
//
// NEW REDUCTION ORDER: keep a running `simd<float,32> acc_vec` and do one
// per-lane FMA per block (`acc_vec += (w_f * in_v) * d`) with NO cross-lane op
// inside the loop, then ONE final `detail::sum<...,32>` at the very end
// (replacing `blocks_per_row` reduces with 1). Each iteration's critical path
// is now a single vector FMA. The scale `d` (one fp16 per 32-elem Q8_0 block,
// shared by all 32 lanes) is pushed inside the per-lane product — legal since
// it is a per-block constant that the old code applied AFTER the reduce.
//
// BIT PATTERN: intentionally DIFFERENT from the scalar-accumulate kernel
// above. Device-independence (#841/#842) requires the reduction order be
// FIXED ACROSS DEVICES, not identical to the old kernel. The `acc_vec`
// cross-iteration accumulate is still loop-carried (same IEEE-754
// non-associativity), but its per-block critical path is one FMA.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd(
    const void* scales_base,  // fp16[nrows * blocks_per_row]
    const void* values_base,  // int8[nrows * blocks_per_row * 32]
    const float* input,
    float* output,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const int blocks_per_row = ncols / QK8_0;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(nrows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    const int row = (int)idx[0];
                    const sycl::half* row_scales = (const sycl::half*)scales_base
                        + (size_t)row * blocks_per_row;
                    const int8_t* row_values = (const int8_t*)values_base
                        + (size_t)row * blocks_per_row * QK8_0;

                    simd<float, 32> acc_vec = 0.0f;

                    for (int b = 0; b < blocks_per_row; b++) {
                        float d = (float)row_scales[b];

                        simd<int8_t, 32> qs = block_load<int8_t, 32>(
                            row_values + b * QK8_0, properties{alignment<1>});

                        int col = b * QK8_0;
                        simd<float, 32> in_v = block_load<float, 32>(input + col);

                        simd<float, 32> w_f = convert<float>(qs);
                        // Per-lane FMA, NO cross-lane op this iteration.
                        acc_vec += (w_f * in_v) * d;
                    }

                    // ONE reduce, replacing blocks_per_row reduces.
                    output[row] = detail::sum<float, float, 32>(acc_vec);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q8_0_soa_aosparity_vecacc_esimd error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q8_0_soa_aosparity_vecacc_esimd error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd q8_0_soa_aosparity_vecacc_esimd unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Batched (multi-M) VECTOR-ACCUMULATE Q8_0 SOA AOS-parity kernel.
//
// Same TM-tiling / occupancy strategy as `submit_q8_0_soa_aosparity_esimd_m`
// (2D grid range<2>(ceil(m/TM), nrows), weight re-read ceil(m/TM)× traded for
// occupancy, TM is the sweep knob) — the ONLY change is per-token accumulation:
// one `simd<float,32> acc[TM]` vector accumulator per token (per-lane FMA per
// block) with ONE final reduce per token, instead of scalar `sums[TM]` + a
// per-block reduce. Because each token's acc_vec is independent and runs over
// blocks in the SAME order, the f32 output is bit-for-bit equal to calling the
// vecacc M=1 kernel above M times sequentially (same self-consistency contract
// as round-1's kernel, just against the vecacc M=1 reference).
//
// NOTE (register pressure): acc[TM] is TM×simd<float,32>; heavier than
// round-1's scalar sums[TM]. TM=16 may spill on Arc 140V — the sweep reports.
//
// Input  layout: f32 [m, ncols]  (token mi at input + mi*ncols).
// Output layout: f32 [m, nrows]  (token mi at output + mi*nrows).
// ============================================================================
template <int TM>
static inline void submit_q8_0_soa_aosparity_vecacc_esimd_m(
    sycl::queue& queue,
    const sycl::half* scales_base,  // fp16[nrows * blocks_per_row]
    const int8_t* values_base,      // int8[nrows * blocks_per_row * 32]
    const float* input,             // [m, ncols]
    float* output,                  // [m, nrows]
    int nrows, int ncols, int m)
{
    const int blocks_per_row = ncols / QK8_0;
    const int n_mtiles = (m + TM - 1) / TM;
    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::range<2>(n_mtiles, nrows),
            [=](sycl::id<2> idx) SYCL_ESIMD_KERNEL {
                const int mt  = (int)idx[0];
                const int row = (int)idx[1];
                const int m0  = mt * TM;
                const sycl::half* row_scales = scales_base
                    + (size_t)row * blocks_per_row;
                const int8_t* row_values = values_base
                    + (size_t)row * blocks_per_row * QK8_0;

                // One independent vector accumulator per token in this tile
                // (matches the vecacc M=1 kernel's `simd<float,32> acc_vec`).
                simd<float, 32> acc[TM];
                #pragma unroll
                for (int j = 0; j < TM; j++) acc[j] = 0.0f;

                // ---- ROUND-3 software pipelining (depth-1 load hoisting) ----
                // VTune at TM=4 found the loop LATENCY-bound: SBID (load-latency)
                // stall = 67% of stall cycles, 21 GB/s vs 112 GB/s roofline —
                // each block's loads were issued right before the (now-cheap)
                // FMA consumed them, so latency could not overlap compute. Fix:
                // issue block (b+1)'s loads BEFORE block b's FMA. The block
                // order (0..bpr-1), per-block operands, per-token accumulation
                // and final reduce are UNCHANGED — this is issue-order only, so
                // the f32 output stays BIT-FOR-BIT identical to the pre-hoist
                // kernel (verified in q8_0_aosparity_vecacc_test.rs).

                // Prologue: issue block-0's loads (weight shared across tokens +
                // one input per live token) so they are in flight on loop entry.
                simd<int8_t, 32> qs_next = block_load<int8_t, 32>(
                    row_values + 0 * QK8_0, properties{alignment<1>});
                // Tail-tile lanes (mi >= m) are zero-filled once here and never
                // reloaded or consumed (every use below is guarded by mi < m), so
                // live-token numerics are unchanged; it only keeps every slot
                // initialized.
                simd<float, 32> in_v_next[TM];
                #pragma unroll
                for (int j = 0; j < TM; j++) {
                    const int mi = m0 + j;
                    if (mi < m)
                        in_v_next[j] = block_load<float, 32>(
                            input + (size_t)mi * ncols + 0);
                    else
                        in_v_next[j] = 0.0f;
                }

                for (int b = 0; b < blocks_per_row; b++) {
                    float d = (float)row_scales[b];

                    // Move THIS block's already-in-flight loads into locals.
                    simd<int8_t, 32> qs = qs_next;
                    simd<float, 32> in_v[TM];
                    #pragma unroll
                    for (int j = 0; j < TM; j++) in_v[j] = in_v_next[j];

                    // Issue NEXT block's loads EARLY so their latency overlaps
                    // the FMA below (this is the whole point of the transform).
                    if (b + 1 < blocks_per_row) {
                        qs_next = block_load<int8_t, 32>(
                            row_values + (b + 1) * QK8_0, properties{alignment<1>});
                        const int ncol = (b + 1) * QK8_0;
                        #pragma unroll
                        for (int j = 0; j < TM; j++) {
                            const int mi = m0 + j;
                            if (mi < m)
                                in_v_next[j] = block_load<float, 32>(
                                    input + (size_t)mi * ncols + ncol);
                        }
                    }

                    // Decode this weight block ONCE, reuse across the TM tokens.
                    simd<float, 32> w_f = convert<float>(qs);

                    #pragma unroll
                    for (int j = 0; j < TM; j++) {
                        const int mi = m0 + j;
                        if (mi < m) {
                            // TEXTUALLY IDENTICAL to the vecacc M=1 inner op.
                            acc[j] += (w_f * in_v[j]) * d;
                        }
                    }
                }

                #pragma unroll
                for (int j = 0; j < TM; j++) {
                    const int mi = m0 + j;
                    if (mi < m)
                        output[(size_t)mi * nrows + row] =
                            detail::sum<float, float, 32>(acc[j]);
                }
            });
    });
}

static inline int dispatch_q8_0_soa_aosparity_vecacc_esimd_m(
    sycl::queue& queue,
    const sycl::half* scales, const int8_t* values,
    const float* input, float* output,
    int nrows, int ncols, int m, int tm)
{
    switch (tm) {
        case 1:  submit_q8_0_soa_aosparity_vecacc_esimd_m<1>(queue, scales, values, input, output, nrows, ncols, m); break;
        case 2:  submit_q8_0_soa_aosparity_vecacc_esimd_m<2>(queue, scales, values, input, output, nrows, ncols, m); break;
        case 4:  submit_q8_0_soa_aosparity_vecacc_esimd_m<4>(queue, scales, values, input, output, nrows, ncols, m); break;
        case 8:  submit_q8_0_soa_aosparity_vecacc_esimd_m<8>(queue, scales, values, input, output, nrows, ncols, m); break;
        case 16: submit_q8_0_soa_aosparity_vecacc_esimd_m<16>(queue, scales, values, input, output, nrows, ncols, m); break;
        default: return -1;
    }
    return 0;
}

// Public FFI: f32 input [m, ncols] → f32 output [m, nrows], Q8_0 SOA AOS-parity
// vector-accumulate. Bit-identical to calling the vecacc M=1 kernel
// `laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd` M times
// sequentially. M=1 routes straight to that kernel. TM=16 default: the
// round-3 load-hoisting (software-pipelined) win scales with TM (TM=16
// ~1.94x vs pre-hoist same-TM), so the retuned production tile is 16.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd_m(
    const void* scales_base,  // fp16[nrows * blocks_per_row]
    const void* values_base,  // int8[nrows * blocks_per_row * 32]
    const float* input,       // [m, ncols]
    float* output,            // [m, nrows]
    int nrows, int ncols, int m)
{
    try {
        if (m <= 0) return -1;
        if (m == 1) {
            return laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd(
                scales_base, values_base, input, output, nrows, ncols);
        }
        auto& queue = get_queue();
        return dispatch_q8_0_soa_aosparity_vecacc_esimd_m(
            queue, (const sycl::half*)scales_base, (const int8_t*)values_base,
            input, output, nrows, ncols, m, /*tm=*/16);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_aosparity_vecacc_esimd_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_aosparity_vecacc_esimd_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_aosparity_vecacc_esimd_m unknown foreign exception\n");
        return -3;
    }
}

// Sweep FFI (ULT only): explicit TM pick so the bench can find the best tile.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd_m_sweep(
    const void* scales_base, const void* values_base,
    const float* input, float* output,
    int nrows, int ncols, int m, int tm)
{
    try {
        if (m <= 0) return -1;
        auto& queue = get_queue();
        return dispatch_q8_0_soa_aosparity_vecacc_esimd_m(
            queue, (const sycl::half*)scales_base, (const int8_t*)values_base,
            input, output, nrows, ncols, m, tm);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_aosparity_vecacc_esimd_m_sweep error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_aosparity_vecacc_esimd_m_sweep error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_aosparity_vecacc_esimd_m_sweep unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ULT-ONLY PRE-HOIST reference of the batched vecacc kernel (round-3 gate).
//
// This is a VERBATIM SNAPSHOT of `submit_q8_0_soa_aosparity_vecacc_esimd_m`
// BEFORE the round-3 software-pipelining (load-hoisting) change: each block's
// weight + input loads are issued immediately before they are consumed. It
// exists solely so the ULT can prove the hoisted production kernel is
// byte-for-byte identical to the un-hoisted version (round-3 correctness gate)
// AND time the wall-clock speedup against it. NOT dispatched from gdn.rs — it
// is never on the engine path (mirrors the existing `_m_sweep` ULT-only FFI).
// Retained for this optimization round; safe to delete once the hoist lands.
// ============================================================================
template <int TM>
static inline void submit_q8_0_soa_aosparity_vecacc_prehoist_esimd_m(
    sycl::queue& queue,
    const sycl::half* scales_base,
    const int8_t* values_base,
    const float* input,
    float* output,
    int nrows, int ncols, int m)
{
    const int blocks_per_row = ncols / QK8_0;
    const int n_mtiles = (m + TM - 1) / TM;
    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::range<2>(n_mtiles, nrows),
            [=](sycl::id<2> idx) SYCL_ESIMD_KERNEL {
                const int mt  = (int)idx[0];
                const int row = (int)idx[1];
                const int m0  = mt * TM;
                const sycl::half* row_scales = scales_base
                    + (size_t)row * blocks_per_row;
                const int8_t* row_values = values_base
                    + (size_t)row * blocks_per_row * QK8_0;

                simd<float, 32> acc[TM];
                #pragma unroll
                for (int j = 0; j < TM; j++) acc[j] = 0.0f;

                for (int b = 0; b < blocks_per_row; b++) {
                    float d = (float)row_scales[b];

                    simd<int8_t, 32> qs = block_load<int8_t, 32>(
                        row_values + b * QK8_0, properties{alignment<1>});
                    simd<float, 32> w_f = convert<float>(qs);

                    const int col = b * QK8_0;
                    #pragma unroll
                    for (int j = 0; j < TM; j++) {
                        const int mi = m0 + j;
                        if (mi < m) {
                            simd<float, 32> in_v = block_load<float, 32>(
                                input + (size_t)mi * ncols + col);
                            acc[j] += (w_f * in_v) * d;
                        }
                    }
                }

                #pragma unroll
                for (int j = 0; j < TM; j++) {
                    const int mi = m0 + j;
                    if (mi < m)
                        output[(size_t)mi * nrows + row] =
                            detail::sum<float, float, 32>(acc[j]);
                }
            });
    });
}

// ULT-only sweep FFI for the PRE-HOIST reference (round-3 bit + timing anchor).
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_prehoist_esimd_m_sweep(
    const void* scales_base, const void* values_base,
    const float* input, float* output,
    int nrows, int ncols, int m, int tm)
{
    try {
        if (m <= 0) return -1;
        auto& queue = get_queue();
        const auto* sc = (const sycl::half*)scales_base;
        const auto* vl = (const int8_t*)values_base;
        switch (tm) {
            case 1:  submit_q8_0_soa_aosparity_vecacc_prehoist_esimd_m<1>(queue, sc, vl, input, output, nrows, ncols, m); break;
            case 2:  submit_q8_0_soa_aosparity_vecacc_prehoist_esimd_m<2>(queue, sc, vl, input, output, nrows, ncols, m); break;
            case 4:  submit_q8_0_soa_aosparity_vecacc_prehoist_esimd_m<4>(queue, sc, vl, input, output, nrows, ncols, m); break;
            case 8:  submit_q8_0_soa_aosparity_vecacc_prehoist_esimd_m<8>(queue, sc, vl, input, output, nrows, ncols, m); break;
            case 16: submit_q8_0_soa_aosparity_vecacc_prehoist_esimd_m<16>(queue, sc, vl, input, output, nrows, ncols, m); break;
            default: return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_aosparity_vecacc_prehoist_esimd_m_sweep error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_aosparity_vecacc_prehoist_esimd_m_sweep error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_aosparity_vecacc_prehoist_esimd_m_sweep unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa(
    const void* scales,    // fp16[], contiguous [nrows * blocks_per_row]
    const void* values,    // int8[], contiguous [nrows * blocks_per_row * 32]
    const float* input,
    float* output,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const int blocks_per_row = ncols / QK8_0;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<1>(nrows),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    const int row = (int)idx[0];

                    // SOA layout: scales and values are both contiguous per row.
                    // scales: fp16 at offset row * blocks_per_row * 2 bytes
                    // values: int8 at offset row * blocks_per_row * 32 bytes
                    const sycl::half* row_scales = (const sycl::half*)scales
                        + (size_t)row * blocks_per_row;
                    const int8_t* row_values = (const int8_t*)values
                        + (size_t)row * blocks_per_row * QK8_0;

                    // 8 rotating partial_sums for FMA latency hiding
                    simd<float, 8> partial_sums(0.0f);
                    int acc_idx = 0;

                    // Process 2 blocks per iteration: load 64 int8 in one block_load
                    // For blocks_per_row that is not divisible by 2, handle the tail below.
                    const int blocks_even = blocks_per_row & ~1; // floor to even
                    #pragma unroll 4
                    for (int b = 0; b < blocks_even; b += 2) {
                        // Load 2 fp16 scales: one block_load<half, 2>
                        simd<sycl::half, 2> scales_v = block_load<sycl::half, 2>(
                            row_scales + b, properties{alignment<1>});
                        sycl::half h0 = scales_v[0], h1 = scales_v[1];
                        float d0 = (float)h0;
                        float d1 = (float)h1;

                        // Load 64 int8 values for both blocks in one load
                        simd<int8_t, 64> qs = block_load<int8_t, 64>(
                            row_values + b * QK8_0, properties{alignment<1>});

                        // Load 64 floats from input (2 blocks × 32 elements)
                        int col = b * QK8_0;
                        simd<float, 32> in0 = block_load<float, 32>(input + col);
                        simd<float, 32> in1 = block_load<float, 32>(input + col + 32);

                        // Dequant and accumulate block 0
                        simd<int8_t, 32> qs0 = qs.select<32, 1>(0).read();
                        simd<float, 32> w0 = convert<float>(qs0);
                        partial_sums[acc_idx] += d0 * detail::sum<float, float, 32>(w0 * in0);
                        acc_idx = (acc_idx + 1) & 0x7;

                        // Dequant and accumulate block 1
                        simd<int8_t, 32> qs1 = qs.select<32, 1>(32).read();
                        simd<float, 32> w1 = convert<float>(qs1);
                        partial_sums[acc_idx] += d1 * detail::sum<float, float, 32>(w1 * in1);
                        acc_idx = (acc_idx + 1) & 0x7;
                    }

                    // Handle odd tail block (if blocks_per_row is odd)
                    if (blocks_even < blocks_per_row) {
                        sycl::half hd = row_scales[blocks_even];
                        float d = (float)hd;
                        simd<int8_t, 32> qs = block_load<int8_t, 32>(
                            row_values + blocks_even * QK8_0, properties{alignment<1>});
                        int col = blocks_even * QK8_0;
                        simd<float, 32> in_v = block_load<float, 32>(input + col);
                        simd<float, 32> w_f = convert<float>(qs);
                        partial_sums[acc_idx] += d * detail::sum<float, float, 32>(w_f * in_v);
                    }

                    // Reduce 8 partial sums to scalar
                    output[row] = detail::sum<float, float, 8>(partial_sums);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q8_0_soa kernel error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q8_0_soa kernel error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd q8_0_soa kernel unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD Q8_0 SOA dequant-matvec (bf16 input, {bf16, f32} output) — typed
// template, Phase-2 step 1 of the Q4_K_M fast-decode task
// (04-28-q4km-fast-decode-mtp). Cloned from
// `submit_q4_0_soa_typed<ROWS, VL, K_SPLIT, InputT, OutputT>` at
// `esimd_dequant_matvec_q4_0.cpp:41-173`, with the nibble unpack dropped:
//
//   * Weight reads `block_load<int8_t, VL>` instead of
//     `block_load<uint8_t, VL/2>` — Q8_0 stores one signed int8 per weight
//     directly.
//   * Inner dequant is one `convert<float>(simd<int8_t, 32>) * d` per block
//     (no -8 bias, no low/high nibble stitching).
//   * Weight-pointer stride widens from `blocks_per_row * 16` to
//     `blocks_per_row * QK8_0` (32 B/block).
//
// Outer structure (SLM reduce, K_SPLIT split, ROWS tile, 8-way rotating
// accumulators, bf16 input via u16 shift-expand) is preserved verbatim from
// the Q4_0 template so per-(row, m) math matches the seq=1 reduction order.
// ============================================================================

template<int ROWS, int VL, int K_SPLIT, typename InputT = float, typename OutputT = float>
static inline void submit_q8_0_soa_typed(
    sycl::queue& queue,
    const sycl::half* scales,
    const int8_t*     values,
    const InputT*     input,
    OutputT*          output,
    int nrows, int ncols)
{
    constexpr int BLOCKS_PER_ITER = VL / QK8_0;
    constexpr bool bf16_in  = std::is_same_v<InputT, uint16_t>;
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;

    const int blocks_per_row = ncols / QK8_0;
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
                            const int blk_base = k_base / QK8_0;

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

                            // Q8_0: one int8 per weight → load VL signed ints.
                            simd<int8_t, VL> qv =
                                block_load<int8_t, VL>(
                                    values + (size_t)n * blocks_per_row * QK8_0 + blk_base * QK8_0);

                            simd<sycl::half, BLOCKS_PER_ITER> sc_h =
                                block_load<sycl::half, BLOCKS_PER_ITER>(
                                    scales + (size_t)n * blocks_per_row + blk_base);

                            simd<float, VL> w_f;
                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                sycl::half sh = sc_h[b];
                                float d = (float)sh;
                                simd<int8_t, QK8_0> qs =
                                    qv.template select<QK8_0, 1>(b * QK8_0);
                                simd<float, QK8_0> wblk = convert<float>(qs) * d;
                                w_f.template select<QK8_0, 1>(b * QK8_0) = wblk;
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

// T6-α fused K+V: one launch handles both Q8_0 matvecs with the SAME input
// (bf16) but separate weight SOA sets and separate output buffers. Keeps
// weights split (attn_k / attn_v pointers unchanged) and I/O layout
// unchanged — just collapses 2 launches → 1. Extra win: input is read ONCE
// from DRAM for rows that happen to share the same input tile (both K's and
// V's rows map to the same activation vector).
//
// Dispatch: nd_range<1>(global_size * 2, local_size). The outer factor-2
// dimension selects K (which=0) vs V (which=1). Each WG runs the same
// inner dot product against `input` but writes to `k_out` or `v_out`.
template<int ROWS, int VL, int K_SPLIT>
static inline void submit_q8_0_soa_bf16in_kv(
    sycl::queue& queue,
    const sycl::half* k_scales, const int8_t* k_values,
    const sycl::half* v_scales, const int8_t* v_values,
    const uint16_t* input,
    float* k_out, float* v_out,
    int nrows, int ncols)
{
    constexpr int BLOCKS_PER_ITER = VL / QK8_0;
    const int blocks_per_row = ncols / QK8_0;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    // Two halves: groups [0..num_groups) → K, [num_groups..2*num_groups) → V.
    const int global_size    = 2 * num_groups * local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = ROWS * K_SPLIT * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id = (int)it.get_local_id(0);
                const int group_id = (int)it.get_group(0);
                const int which    = group_id / num_groups;    // 0=K, 1=V
                const int wg_in_kv = group_id % num_groups;
                const int n_start  = wg_in_kv * ROWS;
                if (n_start >= nrows) return;

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                const sycl::half* scales = (which == 0) ? k_scales : v_scales;
                const int8_t*     values = (which == 0) ? k_values : v_values;
                float*            output = (which == 0) ? k_out    : v_out;

                simd<float, 8> partial_sums = 0.0f;
                int acc_idx = 0;

                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / QK8_0;

                            simd<float, VL> in_f;
                            #pragma unroll
                            for (int c = 0; c < VL / 64; c++) {
                                simd<uint16_t, 64> raw = block_load<uint16_t, 64>(
                                    (const uint16_t*)input + k_base + c * 64);
                                simd<uint32_t, 64> bits = raw;
                                bits = bits << 16;
                                in_f.template select<64, 1>(c * 64) =
                                    bits.template bit_cast_view<float>();
                            }

                            simd<int8_t, VL> qv =
                                block_load<int8_t, VL>(
                                    values + (size_t)n * blocks_per_row * QK8_0 + blk_base * QK8_0);

                            simd<sycl::half, BLOCKS_PER_ITER> sc_h =
                                block_load<sycl::half, BLOCKS_PER_ITER>(
                                    scales + (size_t)n * blocks_per_row + blk_base);

                            simd<float, VL> w_f;
                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                sycl::half sh = sc_h[b];
                                float d = (float)sh;
                                simd<int8_t, QK8_0> qs =
                                    qv.template select<QK8_0, 1>(b * QK8_0);
                                simd<float, QK8_0> wblk = convert<float>(qs) * d;
                                w_f.template select<QK8_0, 1>(b * QK8_0) = wblk;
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
                        output[n] = result;
                    }
                }
            });
    });
}

// T6-α public FFI: fused Q8_0 K+V bf16in → f32out. Identical semantics to
// calling laiath_esimd_dequant_matvec_q8_0_soa_bf16in twice (once with K
// weights/output, once with V). K and V must have the same nrows and ncols.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv(
    const void* k_scales_base, const void* k_values_base,
    const void* v_scales_base, const void* v_values_base,
    const uint16_t* input,
    float* k_out, float* v_out,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const sycl::half* ks = (const sycl::half*)k_scales_base;
        const int8_t*     kv = (const int8_t*)k_values_base;
        const sycl::half* vs = (const sycl::half*)v_scales_base;
        const int8_t*     vv = (const int8_t*)v_values_base;

        if (ncols >= 4096 && (ncols % 2048) == 0) {
            submit_q8_0_soa_bf16in_kv<4, 512, 4>(queue, ks, kv, vs, vv, input, k_out, v_out, nrows, ncols);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_q8_0_soa_bf16in_kv<4, 512, 2>(queue, ks, kv, vs, vv, input, k_out, v_out, nrows, ncols);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_q8_0_soa_bf16in_kv<4, 256, 2>(queue, ks, kv, vs, vv, input, k_out, v_out, nrows, ncols);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_q8_0_soa_bf16in_kv<4, 256, 1>(queue, ks, kv, vs, vv, input, k_out, v_out, nrows, ncols);
        } else {
            std::fprintf(stderr, "[LAIATH] q8_0_soa_bf16in_kv: unsupported ncols=%d\n", ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_bf16in_kv error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_bf16in_kv error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_bf16in_kv unknown foreign exception\n");
        return -3;
    }
}

// Public FFI: bf16 input, f32 output Q8_0 SOA matvec.
// Used on the Q4_K_M FA attn_k/v decode path (nrows=512, ncols=2048).
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_bf16in(
    const void* scales_base,
    const void* values_base,
    const uint16_t* input,
    float* output,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const sycl::half* scales = (const sycl::half*)scales_base;
        const int8_t* values = (const int8_t*)values_base;

        if (ncols >= 4096 && (ncols % 2048) == 0) {
            submit_q8_0_soa_typed<4, 512, 4, uint16_t, float>(
                queue, scales, values, input, output, nrows, ncols);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_q8_0_soa_typed<4, 512, 2, uint16_t, float>(
                queue, scales, values, input, output, nrows, ncols);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_q8_0_soa_typed<4, 256, 2, uint16_t, float>(
                queue, scales, values, input, output, nrows, ncols);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_q8_0_soa_typed<4, 256, 1, uint16_t, float>(
                queue, scales, values, input, output, nrows, ncols);
        } else {
            std::fprintf(stderr,
                "[LAIATH] esimd q8_0_soa_bf16in: unsupported ncols=%d\n", ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q8_0_soa_bf16in error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q8_0_soa_bf16in error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd q8_0_soa_bf16in unknown foreign exception\n");
        return -3;
    }
}

// Public FFI: bf16 input, bf16 output Q8_0 SOA matvec (bf16io variant).
// Eliminates the separate laiath_esimd_f32_to_bf16_copy kernel launch after
// the GEMV in the GDN bf16 decode path. Internal compute stays f32; only the
// final store rounds to bf16.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_bf16io(
    const void* scales_base,
    const void* values_base,
    const uint16_t* input,
    uint16_t* output,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const sycl::half* scales = (const sycl::half*)scales_base;
        const int8_t* values = (const int8_t*)values_base;

        if (ncols >= 4096 && (ncols % 2048) == 0) {
            submit_q8_0_soa_typed<4, 512, 4, uint16_t, uint16_t>(
                queue, scales, values, input, output, nrows, ncols);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_q8_0_soa_typed<4, 512, 2, uint16_t, uint16_t>(
                queue, scales, values, input, output, nrows, ncols);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_q8_0_soa_typed<4, 256, 2, uint16_t, uint16_t>(
                queue, scales, values, input, output, nrows, ncols);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_q8_0_soa_typed<4, 256, 1, uint16_t, uint16_t>(
                queue, scales, values, input, output, nrows, ncols);
        } else {
            std::fprintf(stderr,
                "[LAIATH] esimd q8_0_soa_bf16io: unsupported ncols=%d\n", ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q8_0_soa_bf16io error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd q8_0_soa_bf16io error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd q8_0_soa_bf16io unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Multi-M Q8_0 SOA GEMV (bf16 input, f32 output) for M ∈ [1..32]
// (bf16 output: M ∈ [1..15]).
//
// Cloned from `submit_q4_0_soa_bf16in_m<ROWS, VL, K_SPLIT, M_MAX, OutputT>`
// at `esimd_dequant_matvec_q4_0.cpp:489-640`. Same per-M rotating accumulator
// layout, same SLM staging, same epilogue — only the weight-load +
// dequant body swaps the Q4_0 nibble-unpack for the Q8_0 int8 convert.
//
// Per-(row, m) math is bit-identical to the seq=1 Q8_0 SOA bf16in kernel
// called M times (same reduction order, same 8-partial rotation).
// ============================================================================

template<int ROWS, int VL, int K_SPLIT, int M_MAX, typename OutputT = float>
static inline void submit_q8_0_soa_bf16in_m(
    sycl::queue& queue,
    const sycl::half* scales,
    const int8_t*     values,
    const uint16_t*   input,    // [M, ncols]
    OutputT*          output,   // [M, nrows]
    int nrows, int ncols, int m)
{
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    constexpr int BLOCKS_PER_ITER = VL / QK8_0;

    const int blocks_per_row = ncols / QK8_0;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    // m tiles of M_MAX rows (WP-K3, Gemma 4 draft at m > 32): more work-groups in the
    // same launch, never a longer loop. m <= M_MAX (every pre-existing call) is one tile,
    // so its launch and bytes are unchanged. A row's arithmetic does not depend on its
    // tile or on its index inside the tile (only its input / output pointers move), so
    // row mi of an m > M_MAX launch equals the same row of any smaller launch.
    const int n_mtiles       = (m + M_MAX - 1) / M_MAX;
    const int global_size    = n_mtiles * num_groups * local_size;
    const int m_all          = m;
    const uint16_t* input_all = input;
    OutputT* output_all      = output;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                // SLM: one partial float per (row, k_tid, m).
                constexpr int SLM_SIZE = ROWS * K_SPLIT * M_MAX * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id = (int)it.get_local_id(0);
                const int group_all = (int)it.get_group(0);
                const int m_tile   = group_all / num_groups;
                const int group_id = group_all - m_tile * num_groups;
                const int n_start  = group_id * ROWS;
                if (n_start >= nrows) return;
                // This work-group's m tile: rows [m_tile*M_MAX, m_tile*M_MAX + m).
                const int m_rem = m_all - m_tile * M_MAX;
                const int m = m_rem < M_MAX ? m_rem : M_MAX;
                const uint16_t* input = input_all + (size_t)m_tile * M_MAX * ncols;
                OutputT* output = output_all + (size_t)m_tile * M_MAX * nrows;

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                // Per-M rotating fp32 accumulators (8 partials, FMA hide).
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
                            const int blk_base = k_base / QK8_0;

                            // Weight load ONCE per K-chunk (amortized across M).
                            simd<int8_t, VL> qv =
                                block_load<int8_t, VL>(
                                    values + (size_t)n * blocks_per_row * QK8_0 + blk_base * QK8_0);

                            simd<sycl::half, BLOCKS_PER_ITER> sc_h =
                                block_load<sycl::half, BLOCKS_PER_ITER>(
                                    scales + (size_t)n * blocks_per_row + blk_base);

                            simd<float, VL> w_f;
                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                sycl::half sh = sc_h[b];
                                float d = (float)sh;
                                simd<int8_t, QK8_0> qs =
                                    qv.template select<QK8_0, 1>(b * QK8_0);
                                w_f.template select<QK8_0, 1>(b * QK8_0) =
                                    convert<float>(qs) * d;
                            }

                            // Fan out M dot products (native bf16 auto-upcast load).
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

// Dispatch on ceil-pow2 of runtime m — same pattern as Q4_0's dispatch_bf16in_m
// (esimd_dequant_matvec_q4_0.cpp:647-678). Keeps the unroll factor matched
// to the actual M so GRF pressure stays bounded for small m.
//
// K_PER_THREAD invariant: K_PER_THREAD = ncols / K_SPLIT must be >= VL, so
// the caller chooses (VL, K_SPLIT) based on ncols before calling in.
template<int VL, int K_SPLIT, typename OutputT>
static inline int dispatch_q8_0_bf16in_m(
    sycl::queue& queue,
    const sycl::half* scales, const int8_t* values,
    const uint16_t* input, OutputT* output,
    int nrows, int ncols, int m)
{
    // 2026-05-21 sweep: ROWS=8 tested for m≤4 (CB decode path) — gave
    // -2.5 % TPS regression on cb_decode_bench. Per-call avg 146 µs
    // for <4,512,2,4> at nrows=8192/ncols=2048 ≈ 119 GB/s when L1 reuse
    // across the burst is counted; 73 % of effective DRAM if not — in
    // either case, kernel is BW-bound, not group-launch-bound. ROWS=4
    // remains the shipped config.
    if (m <= 2) {
        submit_q8_0_soa_bf16in_m<4, VL, K_SPLIT, 2, OutputT>(
            queue, scales, values, input, output, nrows, ncols, m);
    } else if (m <= 4) {
        submit_q8_0_soa_bf16in_m<4, VL, K_SPLIT, 4, OutputT>(
            queue, scales, values, input, output, nrows, ncols, m);
    } else if (m <= 8) {
        submit_q8_0_soa_bf16in_m<4, VL, K_SPLIT, 8, OutputT>(
            queue, scales, values, input, output, nrows, ncols, m);
    } else if (m <= 15) {
        submit_q8_0_soa_bf16in_m<4, VL, K_SPLIT, 15, OutputT>(
            queue, scales, values, input, output, nrows, ncols, m);
    } else if constexpr (std::is_same_v<OutputT, float>) {
        // m in [16, 32], f32-out only (the bf16io FFI keeps its m <= 15 cap).
        // S2/perf round 7b: the batched DFlash2 draft head (Q8_0 248320x2048,
        // m_total = sum of per-session sel, up to 32) used to be split host-side
        // into <= 15-row leaves, re-reading the 548 MB weight once per leaf.
        // M_MAX only sizes the unrolled m loop and the SLM slot stride; each row's
        // arithmetic (8-partial rotation, partial sum, K_SPLIT reduce) is the
        // same code as every smaller M_MAX, so row mi is bit-identical to the
        // same row in any <= 15-row leaf (gpu_q8_0_soa_m32_vs_leaves_test).
        if (m <= 16) {
            submit_q8_0_soa_bf16in_m<4, VL, K_SPLIT, 16, OutputT>(
                queue, scales, values, input, output, nrows, ncols, m);
        } else {
            submit_q8_0_soa_bf16in_m<4, VL, K_SPLIT, 32, OutputT>(
                queue, scales, values, input, output, nrows, ncols, m);
        }
    } else {
        return -1;
    }
    return 0;
}

// Global work-items `laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m` submits for the
// same arguments (-1: refused). Mirrors its routing exactly: m == 1 -> the seq=1
// bf16in kernel (ROWS 4, its own K_SPLIT table); m >= 2 -> ROWS 4, the _m K_SPLIT
// table, times ceil(m / 32) m tiles when m > 32 (one tile at m <= 32).
static constexpr int Q8_0_BF16IN_M_TILE = 32;
extern "C" LAIATH_API
long long laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m_items(
    const void* /*scales_base*/, const void* /*values_base*/,
    const uint16_t* /*input*/, float* /*output*/,
    int nrows, int ncols, int m)
{
    if (m <= 0 || nrows <= 0) return -1;
    const long long groups = (nrows + 3) / 4;
    int ks;
    if (m == 1) {
        if (ncols >= 4096 && (ncols % 2048) == 0) ks = 4;
        else if (ncols >= 1024 && (ncols % 1024) == 0) ks = 2;
        else if (ncols >= 512 && (ncols % 512) == 0) ks = 2;
        else if (ncols >= 256 && (ncols % 256) == 0) ks = 1;
        else return -1;
        return groups * 4 * ks;
    }
    if (ncols >= 4096 && (ncols % 4096) == 0) ks = 8;
    else if (ncols >= 1024 && (ncols % 1024) == 0) ks = 2;
    else if (ncols >= 512 && (ncols % 512) == 0) ks = 2;
    else if (ncols >= 256 && (ncols % 256) == 0) ks = 1;
    else return -1;
    const long long tiles = m <= Q8_0_BF16IN_M_TILE
        ? 1 : (m + Q8_0_BF16IN_M_TILE - 1) / Q8_0_BF16IN_M_TILE;
    return tiles * groups * 4 * ks;
}

// Public FFI: bf16 input [m, ncols] → f32 output [m, nrows], Q8_0 SOA.
// M=1 routes to the seq=1 bf16in kernel to avoid the multi-M unroll overhead.
// m in [16, 32] is one launch (M_MAX 16 / 32; S2/perf round 7b), weight read once,
// each row bit-identical to the <= 15-row leaves. m > 32 (WP-K3, Gemma 4 batched
// draft): the same launch with ceil(m / 32) tiles of 32 rows as extra work-groups
// (no host split, no in-kernel loop over rows beyond the tile); rows still equal the
// <= 15-row leaves bit for bit, and every m <= 32 launch is unchanged.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(
    const void* scales_base,
    const void* values_base,
    const uint16_t* input,   // [m, ncols]
    float* output,           // [m, nrows]
    int nrows, int ncols, int m)
{
    try {
        if (m <= 0) return -1;
        // The nd_range global size is an int: refuse a launch that would overflow it.
        if (laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m_items(
                scales_base, values_base, input, output, nrows, ncols, m) > 0x7fffffffLL) {
            return -1;
        }
        if (m == 1) {
            return laiath_esimd_dequant_matvec_q8_0_soa_bf16in(
                scales_base, values_base, input, output, nrows, ncols);
        }
        auto& queue = get_queue();
        const sycl::half* scales = (const sycl::half*)scales_base;
        const int8_t* values = (const int8_t*)values_base;

        // K_PER_THREAD = ncols / K_SPLIT must be ≥ VL:
        //   ncols >= 4096: (VL=512, K_SPLIT=8) → K_PER_THREAD=ncols/8 ≥ 512 ✓
        //   ncols >= 1024: (VL=512, K_SPLIT=2) → K_PER_THREAD=512 ≥ VL ✓
        //   ncols in [512, 1023]: (VL=256, K_SPLIT=2) → K_PER_THREAD=ncols/2 ≥ 256
        //   ncols in [256, 511]: (VL=256, K_SPLIT=1) → K_PER_THREAD=ncols ≥ 256
        // K_SPLIT=8 won the sweep (q8_0_faout_m_bench): vs K_SPLIT=4 baseline
        // M=2 +6%, M=3 +14%, M=4 +3% BW%. More k-threads per WG fan out the
        // SLM-tree-reduce, freeing global BW.
        if (ncols >= 4096 && (ncols % 4096) == 0) {
            return dispatch_q8_0_bf16in_m<512, 8, float>(
                queue, scales, values, input, output, nrows, ncols, m);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            return dispatch_q8_0_bf16in_m<512, 2, float>(
                queue, scales, values, input, output, nrows, ncols, m);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            return dispatch_q8_0_bf16in_m<256, 2, float>(
                queue, scales, values, input, output, nrows, ncols, m);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            return dispatch_q8_0_bf16in_m<256, 1, float>(
                queue, scales, values, input, output, nrows, ncols, m);
        } else {
            std::fprintf(stderr,
                "[LAIATH] q8_0_soa_bf16in_m: unsupported ncols=%d\n", ncols);
            return -1;
        }
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_bf16in_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_bf16in_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_bf16in_m unknown foreign exception\n");
        return -3;
    }
}

// Sweep FFI: explicit (rows, k_split) pick for ULT.
// config_id encodes (rows, k_split):
//   0: rows=2 ksplit=2     5: rows=4 ksplit=2
//   1: rows=2 ksplit=4     6: rows=4 ksplit=4
//   2: rows=2 ksplit=8     7: rows=4 ksplit=8
//   3: rows=8 ksplit=2     8: rows=8 ksplit=4
//   4: rows=8 ksplit=8
extern "C" LAIATH_API
int laiath_q8_0_bf16in_m_sweep_query(int config_id, int* rows_out, int* ksplit_out) {
    const struct { int rows; int ksplit; } tbl[] = {
        {2,2},{2,4},{2,8},
        {4,2},{4,4},{4,8},
        {8,2},{8,4},{8,8},
    };
    if (config_id < 0 || config_id >= (int)(sizeof(tbl)/sizeof(tbl[0]))) return -1;
    *rows_out   = tbl[config_id].rows;
    *ksplit_out = tbl[config_id].ksplit;
    return 0;
}

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m_sweep(
    int config_id,
    const void* scales_base,
    const void* values_base,
    const uint16_t* input,
    float* output,
    int nrows, int ncols, int m)
{
    try {
        if (m <= 1 || m > 15) return -1;
        auto& queue = get_queue();
        const sycl::half* scales = (const sycl::half*)scales_base;
        const int8_t* values = (const int8_t*)values_base;
        constexpr int VL = 512;
        // For ncols=4096 only: K_PER_THREAD = ncols/K_SPLIT must be >= VL.
        // K_SPLIT=2: 2048>=512 ✓, K_SPLIT=4: 1024>=512 ✓, K_SPLIT=8: 512>=512 ✓.
        if (ncols < 4096 || (ncols % 2048) != 0) return -2;

        // Pick M_MAX from m.
        auto launch = [&](auto rows_v, auto ksplit_v, auto mmax_v) {
            constexpr int ROWS    = decltype(rows_v)::value;
            constexpr int K_SPLIT = decltype(ksplit_v)::value;
            constexpr int M_MAX   = decltype(mmax_v)::value;
            submit_q8_0_soa_bf16in_m<ROWS, VL, K_SPLIT, M_MAX, float>(
                queue, scales, values, input, output, nrows, ncols, m);
        };
        // Map (rows, ksplit) × M_MAX(ceil-pow2 of m).
        #define LAUNCH(R, KS) \
            do { \
                if (m <= 2)        launch(std::integral_constant<int,R>{}, std::integral_constant<int,KS>{}, std::integral_constant<int,2>{}); \
                else if (m <= 4)   launch(std::integral_constant<int,R>{}, std::integral_constant<int,KS>{}, std::integral_constant<int,4>{}); \
                else if (m <= 8)   launch(std::integral_constant<int,R>{}, std::integral_constant<int,KS>{}, std::integral_constant<int,8>{}); \
                else               launch(std::integral_constant<int,R>{}, std::integral_constant<int,KS>{}, std::integral_constant<int,15>{}); \
            } while(0)
        switch (config_id) {
            case 0: LAUNCH(2, 2); break;
            case 1: LAUNCH(2, 4); break;
            case 2: LAUNCH(2, 8); break;
            case 3: LAUNCH(4, 2); break;
            case 4: LAUNCH(4, 4); break;
            case 5: LAUNCH(4, 8); break;
            case 6: LAUNCH(8, 2); break;
            case 7: LAUNCH(8, 4); break;
            case 8: LAUNCH(8, 8); break;
            default: return -3;
        }
        #undef LAUNCH
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_bf16in_m_sweep error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_bf16in_m_sweep error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_bf16in_m_sweep unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Fused multi-M Q8_0 K+V SOA GEMV (bf16 input, f32 output), M ∈ [2,15].
//
// WG-doubled clone of `submit_q8_0_soa_bf16in_m` (above) — the K/V
// grid-doubling scheme of `submit_q8_0_soa_bf16in_kv` (seq=1 fused KV,
// above) extended with the M axis. which=0 groups compute K, which=1 groups
// compute V; both arms are Q8_0 (same accumulator) so a single shared body
// selecting weight/output pointers by `which` is correct (design-doc field 7).
// Per-(row, m) math is a verbatim clone of `submit_q8_0_soa_bf16in_m`'s body
// (field 10/11 item 1) — nothing inside the K-loop/dequant/reduce changes.
// ============================================================================
template<int ROWS, int VL, int K_SPLIT, int M_MAX, typename OutputT = float>
static inline void submit_q8_0_soa_bf16in_kv_m(
    sycl::queue& queue,
    const sycl::half* k_scales, const int8_t* k_values,
    const sycl::half* v_scales, const int8_t* v_values,
    const uint16_t*   input,    // [M, ncols] (shared K/V activation)
    OutputT*          k_out,    // [M, nrows]
    OutputT*          v_out,    // [M, nrows]
    int nrows, int ncols, int m)
{
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    constexpr int BLOCKS_PER_ITER = VL / QK8_0;

    const int blocks_per_row = ncols / QK8_0;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    // Two halves: groups [0..num_groups) -> K, [num_groups..2*num_groups) -> V.
    const int global_size    = 2 * num_groups * local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                // SLM: one partial float per (row, mi, k_tid) -- [row_tid, mi,
                // k_tid] ordering is MANDATORY (field 8/11 item 4).
                constexpr int SLM_SIZE = ROWS * K_SPLIT * M_MAX * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id = (int)it.get_local_id(0);
                const int group_id = (int)it.get_group(0);
                const int which    = group_id / num_groups;   // 0 = K, 1 = V
                const int wg       = group_id % num_groups;
                const int n_start  = wg * ROWS;
                if (n_start >= nrows) return;

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                const sycl::half* scales = (which == 0) ? k_scales : v_scales;
                const int8_t*     values = (which == 0) ? k_values : v_values;
                OutputT*          output = (which == 0) ? k_out    : v_out;

                // Per-M rotating fp32 accumulators (8 partials, FMA hide).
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
                            const int blk_base = k_base / QK8_0;

                            // Weight load ONCE per K-chunk (amortized across M).
                            simd<int8_t, VL> qv =
                                block_load<int8_t, VL>(
                                    values + (size_t)n * blocks_per_row * QK8_0 + blk_base * QK8_0);

                            simd<sycl::half, BLOCKS_PER_ITER> sc_h =
                                block_load<sycl::half, BLOCKS_PER_ITER>(
                                    scales + (size_t)n * blocks_per_row + blk_base);

                            simd<float, VL> w_f;
                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                sycl::half sh = sc_h[b];
                                float d = (float)sh;
                                simd<int8_t, QK8_0> qs =
                                    qv.template select<QK8_0, 1>(b * QK8_0);
                                w_f.template select<QK8_0, 1>(b * QK8_0) =
                                    convert<float>(qs) * d;
                            }

                            // Fan out M dot products (native bf16 auto-upcast load).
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

// Dispatch on ceil-pow2(m), verbatim pattern from `dispatch_q8_0_bf16in_m`.
template<int VL, int K_SPLIT, typename OutputT = float>
static inline int dispatch_q8_0_bf16in_kv_m(
    sycl::queue& queue,
    const sycl::half* k_scales, const int8_t* k_values,
    const sycl::half* v_scales, const int8_t* v_values,
    const uint16_t* input, OutputT* k_out, OutputT* v_out,
    int nrows, int ncols, int m)
{
    if (m <= 2) {
        submit_q8_0_soa_bf16in_kv_m<4, VL, K_SPLIT, 2, OutputT>(
            queue, k_scales, k_values, v_scales, v_values, input, k_out, v_out, nrows, ncols, m);
    } else if (m <= 4) {
        submit_q8_0_soa_bf16in_kv_m<4, VL, K_SPLIT, 4, OutputT>(
            queue, k_scales, k_values, v_scales, v_values, input, k_out, v_out, nrows, ncols, m);
    } else if (m <= 8) {
        submit_q8_0_soa_bf16in_kv_m<4, VL, K_SPLIT, 8, OutputT>(
            queue, k_scales, k_values, v_scales, v_values, input, k_out, v_out, nrows, ncols, m);
    } else {
        submit_q8_0_soa_bf16in_kv_m<4, VL, K_SPLIT, 15, OutputT>(
            queue, k_scales, k_values, v_scales, v_values, input, k_out, v_out, nrows, ncols, m);
    }
    return 0;
}

// Public FFI: fused K/V (K=Q8_0, V=Q8_0) multi-M matvec. Shared bf16 input
// [m, ncols] -> f32 output [m, nrows] each. m must be in [2,15]: m=1 uses
// the seq=1 fused kernel `_bf16in_kv` above; m>15 is split by the Rust
// caller (design-doc field 4/5). Fused kernel-implement design doc
// (fused_kv_multi_m_design.md) field 11 item 3: (VL, K_SPLIT) ladder copied
// verbatim from Q8_0's OWN SOA `_m` FFI (`laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m`,
// above) -- this ladder differs from the shared Q4_K/Q6_K ladder below.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_m(
    const void* k_scales_base, const void* k_values_base,
    const void* v_scales_base, const void* v_values_base,
    const uint16_t* input,
    float* k_out, float* v_out,
    int nrows, int ncols, int m)
{
    try {
        if (m < 2 || m > 15) return -1;
        auto& queue = get_queue();
        const sycl::half* ks = (const sycl::half*)k_scales_base;
        const int8_t*     kv = (const int8_t*)k_values_base;
        const sycl::half* vs = (const sycl::half*)v_scales_base;
        const int8_t*     vv = (const int8_t*)v_values_base;

        if (ncols >= 4096 && (ncols % 4096) == 0) {
            return dispatch_q8_0_bf16in_kv_m<512, 8, float>(queue, ks, kv, vs, vv, input, k_out, v_out, nrows, ncols, m);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            return dispatch_q8_0_bf16in_kv_m<512, 2, float>(queue, ks, kv, vs, vv, input, k_out, v_out, nrows, ncols, m);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            return dispatch_q8_0_bf16in_kv_m<256, 2, float>(queue, ks, kv, vs, vv, input, k_out, v_out, nrows, ncols, m);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            return dispatch_q8_0_bf16in_kv_m<256, 1, float>(queue, ks, kv, vs, vv, input, k_out, v_out, nrows, ncols, m);
        } else {
            std::fprintf(stderr,
                "[LAIATH] q8_0_soa_bf16in_kv_m: unsupported ncols=%d\n", ncols);
            return -1;
        }
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_bf16in_kv_m error: %s\n", e.what());
        return -1;
    }
}

// Public FFI: bf16 input [m, ncols] → bf16 output [m, nrows], Q8_0 SOA.
// Same math as _bf16in_m but stores the f32 result as bf16 (RTE rounding).
// M=1 routes to the seq=1 _bf16io kernel.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_bf16io_m(
    const void* scales_base,
    const void* values_base,
    const uint16_t* input,   // [m, ncols]
    uint16_t* output,        // [m, nrows]
    int nrows, int ncols, int m)
{
    try {
        if (m <= 0 || m > 15) return -1;
        if (m == 1) {
            return laiath_esimd_dequant_matvec_q8_0_soa_bf16io(
                scales_base, values_base, input, output, nrows, ncols);
        }
        auto& queue = get_queue();
        const sycl::half* scales = (const sycl::half*)scales_base;
        const int8_t* values = (const int8_t*)values_base;

        if (ncols >= 4096 && (ncols % 4096) == 0) {
            return dispatch_q8_0_bf16in_m<512, 8, uint16_t>(
                queue, scales, values, input, output, nrows, ncols, m);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            return dispatch_q8_0_bf16in_m<512, 2, uint16_t>(
                queue, scales, values, input, output, nrows, ncols, m);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            return dispatch_q8_0_bf16in_m<256, 2, uint16_t>(
                queue, scales, values, input, output, nrows, ncols, m);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            return dispatch_q8_0_bf16in_m<256, 1, uint16_t>(
                queue, scales, values, input, output, nrows, ncols, m);
        } else {
            std::fprintf(stderr,
                "[LAIATH] q8_0_soa_bf16io_m: unsupported ncols=%d\n", ncols);
            return -1;
        }
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_bf16io_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_bf16io_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_bf16io_m unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Q6_K SOA dequant-matvec (bf16 input, f32 output) — Phase-2 step 2 of task
// 04-28-q4km-fast-decode-mtp (research.md §1.5 / §8).
//
// Authorship strategy (hybrid per research.md §1.5 + beta §(b)):
//   * Outer loop (SLM reduce, K_SPLIT, rotating partials, bf16-in load)
//     cloned from `submit_q4_0_soa_typed<ROWS, VL, K_SPLIT, uint16_t, float>`
//     in `esimd_dequant_matvec_q4_0.cpp:41-173`.
//   * Inner 6-bit reconstruction body (4+2-bit, -32 bias, 16 signed int8
//     sub-block scales, 8 sub-blocks per 128-weight chunk × 2 chunks/block).
//   * SOA arena layout per K-080 (deleted, no replacement -- see issue #1177) §5: ql:u8[128/block], qh:u8[64/block],
//     scales:i8[16/block] SIGNED, d:fp16[1/block]. Four separate DeviceView
//     pointers from `split_q6k_to_soa` in `weights_int4.rs`.
//
// VL=512 matches the in-tree AOS Q6K_GEMV_Kernel (2 Q6_K super-blocks per
// iteration, 512 elements). K_SPLIT=2 requires K_PER_THREAD = ncols / K_SPLIT
// >= VL = 512, so K_SPLIT=2 is only valid for ncols >= 1024.
//
// Per-(row, M) math is bit-identical to M seq=1 calls of the same kernel
// (same 8-partial rotating accumulator, same reduction order within the
// 32-element sub-quad dot products) — this is the S-023 Invariant 3+4
// numerical-identity guarantee.
//
// fp32 compute throughout (S-023 Annex A-M4: fp32 accum, no fp16 accumulator
// variant). bf16 input goes through native `block_load<bfloat16>` which
// auto-upcasts to fp32 in hardware.
// ============================================================================

// Inner helper: dot ONE Q6_K super-block's 256 weights against 256 input floats
// and return the scalar sum. Matches the 4-chunk × 4-sub-quad pattern in
// Q6K_GEMV_Kernel:102-188.
//
// Inputs:
//   ql_a   : first 64 ql bytes  (weights 0..63 lo, 64..127 lo)
//   ql_b   : second 64 ql bytes (weights 128..191, 192..255)
//   qh     : 64 qh bytes (4 weights each)
//   sc     : 16 signed int8 sub-block scales (16 weights each)
//   d      : fp16 super-block scale (already converted to float)
//   in0..3 : four simd<float, 64> chunks (256 input floats)
//
// Dequant formula per K-080 (deleted, no replacement -- see issue #1177) §5: q = (ql_lo | ((qh_bits & 3) << 4)) - 32
// Sub-block scale stride: chunk 0 uses sc[0..8], chunk 1 uses sc[8..16].
// Returns: scalar float sum of (dequantized_weight[i] * input[i]) over i in 0..256.
// Takes SIMD values by value so `select<>` (non-const lvalue member) works.
// Vector-accumulator variant of q6k_block_dot_bf16in. FMA into simd<float, 32>& acc
// instead of scalar reduction. Eliminates 8 per-block reduces. Caller reduces once
// at the end of its block loop.
static inline void q6k_block_dot_bf16in_accum(
    simd<uint8_t, 64> ql_a,
    simd<uint8_t, 64> ql_b,
    simd<uint8_t, 64> qh,
    const int8_t* sc,
    float d,
    simd<float, 64> in0,
    simd<float, 64> in1,
    simd<float, 64> in2,
    simd<float, 64> in3,
    simd<float, 32>& acc)
{
    {
        simd<uint8_t, 32> ql_lo = ql_a.select<32, 1>(0);
        simd<uint8_t, 32> ql_hi = ql_a.select<32, 1>(32);
        simd<uint8_t, 32> qh_v  = qh.select<32, 1>(0);

        simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
        simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
        simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
        simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

        fq1.select<16,1>(0)  *= d * (float)sc[0]; fq1.select<16,1>(16) *= d * (float)sc[1];
        fq2.select<16,1>(0)  *= d * (float)sc[2]; fq2.select<16,1>(16) *= d * (float)sc[3];
        fq3.select<16,1>(0)  *= d * (float)sc[4]; fq3.select<16,1>(16) *= d * (float)sc[5];
        fq4.select<16,1>(0)  *= d * (float)sc[6]; fq4.select<16,1>(16) *= d * (float)sc[7];

        acc += fq1 * in0.select<32, 1>(0);
        acc += fq2 * in0.select<32, 1>(32);
        acc += fq3 * in1.select<32, 1>(0);
        acc += fq4 * in1.select<32, 1>(32);
    }
    {
        simd<uint8_t, 32> ql_lo = ql_b.select<32, 1>(0);
        simd<uint8_t, 32> ql_hi = ql_b.select<32, 1>(32);
        simd<uint8_t, 32> qh_v  = qh.select<32, 1>(32);

        simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
        simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
        simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
        simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

        fq1.select<16,1>(0)  *= d * (float)sc[8];  fq1.select<16,1>(16) *= d * (float)sc[9];
        fq2.select<16,1>(0)  *= d * (float)sc[10]; fq2.select<16,1>(16) *= d * (float)sc[11];
        fq3.select<16,1>(0)  *= d * (float)sc[12]; fq3.select<16,1>(16) *= d * (float)sc[13];
        fq4.select<16,1>(0)  *= d * (float)sc[14]; fq4.select<16,1>(16) *= d * (float)sc[15];

        acc += fq1 * in2.select<32, 1>(0);
        acc += fq2 * in2.select<32, 1>(32);
        acc += fq3 * in3.select<32, 1>(0);
        acc += fq4 * in3.select<32, 1>(32);
    }
}

// Decode ONE Q6_K super-block's 256 weights into 8 dequantized simd<float,32>
// chunks, in the SAME layout/order the _accum helper consumes (fq1..fq4 of
// chunk0 map to in0[0:32], in0[32:64], in1[0:32], in1[32:64]; fq1..fq4 of
// chunk1 map to in2[0:32], in2[32:64], in3[0:32], in3[32:64]). This is the
// expensive part of the dequant (nibble/bit extraction, convert<float>, scale
// multiply). For the multi-M kernel it runs ONCE per block; the kernel then
// consumes each chunk across all M rows (chunk-outer/m-inner FMA) — amortizing
// the dequant ALU across M exactly like the Q4_0 _m kernel materializes w_f once.
//
// Bit-identical to q6k_block_dot_bf16in_accum: same arithmetic, same per-lane
// fq*in ordering — only the decode is hoisted out of the M loop.
static inline void q6k_block_decode_bf16in(
    simd<uint8_t, 64> ql_a,
    simd<uint8_t, 64> ql_b,
    simd<uint8_t, 64> qh,
    const int8_t* sc,
    float d,
    simd<float, 32>& w0, simd<float, 32>& w1,
    simd<float, 32>& w2, simd<float, 32>& w3,
    simd<float, 32>& w4, simd<float, 32>& w5,
    simd<float, 32>& w6, simd<float, 32>& w7)
{
    {
        simd<uint8_t, 32> ql_lo = ql_a.select<32, 1>(0);
        simd<uint8_t, 32> ql_hi = ql_a.select<32, 1>(32);
        simd<uint8_t, 32> qh_v  = qh.select<32, 1>(0);

        w0 = convert<float>(simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
        w1 = convert<float>(simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
        w2 = convert<float>(simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
        w3 = convert<float>(simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

        w0.select<16,1>(0) *= d * (float)sc[0]; w0.select<16,1>(16) *= d * (float)sc[1];
        w1.select<16,1>(0) *= d * (float)sc[2]; w1.select<16,1>(16) *= d * (float)sc[3];
        w2.select<16,1>(0) *= d * (float)sc[4]; w2.select<16,1>(16) *= d * (float)sc[5];
        w3.select<16,1>(0) *= d * (float)sc[6]; w3.select<16,1>(16) *= d * (float)sc[7];
    }
    {
        simd<uint8_t, 32> ql_lo = ql_b.select<32, 1>(0);
        simd<uint8_t, 32> ql_hi = ql_b.select<32, 1>(32);
        simd<uint8_t, 32> qh_v  = qh.select<32, 1>(32);

        w4 = convert<float>(simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
        w5 = convert<float>(simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
        w6 = convert<float>(simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
        w7 = convert<float>(simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

        w4.select<16,1>(0) *= d * (float)sc[8];  w4.select<16,1>(16) *= d * (float)sc[9];
        w5.select<16,1>(0) *= d * (float)sc[10]; w5.select<16,1>(16) *= d * (float)sc[11];
        w6.select<16,1>(0) *= d * (float)sc[12]; w6.select<16,1>(16) *= d * (float)sc[13];
        w7.select<16,1>(0) *= d * (float)sc[14]; w7.select<16,1>(16) *= d * (float)sc[15];
    }
}

// FMA 8 pre-decoded Q6_K weight chunks against one activation super-block's
// 256 floats (in0..in3) into a persistent per-lane accumulator.
//
// PARITY CONTRACT (spec-decode verify == AR decode, temp=0): the FMA ordering
// here is byte-for-byte the tail of `q6k_block_dot_bf16in_accum` (the seq=1 /
// M=1 decode path's helper), so a caller that (a) keeps ONE persistent
// `simd<float,32>` accumulator per m across its whole K_PER_THREAD block loop,
// (b) walks blocks in the same order as the seq=1 kernel, and (c) finishes with
// `detail::sum<float, float, 32>` produces BIT-IDENTICAL results to m
// sequential seq=1 launches. This is exactly the structure Q4_K
// (`q4k_block_dot_bf16in_accum`) and Q5_K (`q5k_block_accum_decoded`) multi-M
// already use. Do NOT "optimize" this into a monolithic 256-wide
// `detail::sum(w*x)` per block: that changes the f32 summation order, perturbs
// every logit by ~1e-4, and silently flips near-tied argmaxes — which breaks
// the "spec decode is lossless at temp=0" invariant for every driver (MTP,
// DSpark) that routes M>=2 through this kernel.
static inline void q6k_block_accum_decoded(
    simd<float, 32> w0, simd<float, 32> w1,
    simd<float, 32> w2, simd<float, 32> w3,
    simd<float, 32> w4, simd<float, 32> w5,
    simd<float, 32> w6, simd<float, 32> w7,
    simd<float, 64> in0,
    simd<float, 64> in1,
    simd<float, 64> in2,
    simd<float, 64> in3,
    simd<float, 32>& acc)
{
    acc += w0 * in0.select<32, 1>(0);
    acc += w1 * in0.select<32, 1>(32);
    acc += w2 * in1.select<32, 1>(0);
    acc += w3 * in1.select<32, 1>(32);
    acc += w4 * in2.select<32, 1>(0);
    acc += w5 * in2.select<32, 1>(32);
    acc += w6 * in3.select<32, 1>(0);
    acc += w7 * in3.select<32, 1>(32);
}

// Decode ONE chunk-PAIR (64 of a Q6_K super-block's 256 weights).
//   `ql_h`  = the 64-byte ql half (ql_a for chunks 0-3, ql_b for chunks 4-7)
//   `qh_h`  = that half's 32-byte qh slice
//   `sc4`   = the 4 int8 sub-block scales this pair consumes
//   `HI`    = false -> low-nibble pair, true -> high-nibble pair
// Arithmetic is byte-for-byte the corresponding lines of
// `q6k_block_dot_bf16in_accum` / `q6k_block_decode_bf16in`.
// `_sc` form: the 4 sub-block scales arrive ALREADY widened to f32, so the
// caller may source them from a VECTORIZED batched metadata block_load
// (`decode_q6k_scales_vec`) instead of 4 scalar sub-dword global reads. This
// holds the ONE copy of the decode arithmetic; `q6k_decode_pair` below just
// widens the 4 int8s the scalar way and delegates here, so the two load paths
// can never drift out of bit-identity. `(float)int8` is exact for every value
// in [-128,127], so substituting the pre-widened float changes nothing.
template<bool HI>
static inline void q6k_decode_pair_sc(
    simd<uint8_t, 64> ql_h, simd<uint8_t, 32> qh_h,
    const float sc4[4], float d,
    simd<float, 32>& wa, simd<float, 32>& wb)
{
    simd<uint8_t, 32> ql_lo = ql_h.select<32, 1>(0);
    simd<uint8_t, 32> ql_hi = ql_h.select<32, 1>(32);
    if constexpr (!HI) {
        wa = convert<float>(simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_h & 0x03) << 4)) - 32);
        wb = convert<float>(simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_h >> 2) & 0x03) << 4)) - 32);
    } else {
        wa = convert<float>(simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_h >> 4) & 0x03) << 4)) - 32);
        wb = convert<float>(simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_h >> 6) & 0x03) << 4)) - 32);
    }
    wa.select<16,1>(0) *= d * sc4[0]; wa.select<16,1>(16) *= d * sc4[1];
    wb.select<16,1>(0) *= d * sc4[2]; wb.select<16,1>(16) *= d * sc4[3];
}

template<bool HI>
static inline void q6k_decode_pair(
    simd<uint8_t, 64> ql_h, simd<uint8_t, 32> qh_h,
    const int8_t* sc4, float d,
    simd<float, 32>& wa, simd<float, 32>& wb)
{
    const float f4[4] = { (float)sc4[0], (float)sc4[1], (float)sc4[2], (float)sc4[3] };
    q6k_decode_pair_sc<HI>(ql_h, qh_h, f4, d, wa, wb);
}

// Vectorized widening of ONE Q6_K block's 16 SIGNED int8 sub-block scales,
// taken from a simd<int8_t,16> slice of a BATCHED metadata block_load instead
// of 16 scalar sub-dword global reads. BIT-IDENTICAL to the scalar
// `(float)sc[j]`: int8 -> int32 sign-extends and int32 -> f32 is exact for
// every value in [-128,127], so only WHERE the bytes come from changes.
// Same role for Q6_K as `decode_q4k_scales_vec` plays for Q4_K/Q5_K.
static inline void decode_q6k_scales_vec(simd<int8_t, 16> b16, float scf[16]) {
    simd<float, 16> f = convert<float>(simd<int32_t, 16>(b16));
    #pragma unroll
    for (int j = 0; j < 16; j++) scf[j] = f[j];
}

// Multi-M accumulate for ONE Q6_K super-block: decode chunk-pair-by-chunk-pair
// and fan each pair out over the M activation rows into M persistent per-lane
// accumulators.
//
// PARITY (the load-bearing property — see `q6k_block_accum_decoded` above):
// `acc_v[mi]` receives w0..w7 against x0..x3 in exactly the order
// `q6k_block_dot_bf16in_accum` applies them, so per-(row, m) output is
// BIT-IDENTICAL to m sequential seq=1 launches. Swapping the chunk-pair loop
// outside the M loop does not touch any individual accumulator's FMA sequence.
//
// GRF / CONSTANT-TRIP (the two properties that keep this inside the register
// budget — mirrors the wide-DPAS `M_SUBS` arm in
// esimd_dpas_ggemv_q6_k_m_lgrf.cpp:144, whose per-sub loops are likewise
// compile-time-trip):
//   * `M_SUB` is a COMPILE-TIME per-work-item row count and the m loop below has
//     NO runtime `break`, so it fully unrolls and `acc_v[j]` becomes named
//     registers instead of an indirectly-addressed array. The previous version
//     used `for (mi=0; mi<M_MAX; mi++) if (mi>=m) break;`, whose runtime trip
//     count defeated the unroll.
//   * `M_SUB` is capped at 8 by the dispatcher because the live set
//     (M_SUB accumulators + 8 decoded weight chunks + one 256-float activation
//     tile) exhausts GRF just above M_SUB=8. Measured cliff on Arc 140V at
//     nrows=248320/ncols=2048: m=8 (M_MAX=8) 14.9 ms -> m=9 (M_MAX=10) 61.0 ms.
//     Larger m is covered by splitting the m axis across the GRID (see
//     `submit_q6_k_soa_bf16in_m`), not by widening this array.
// Rows with `m_base + j >= m` are inert: the activation load is CLAMPED to a
// valid row so the loop stays branch-free and in-bounds, and the caller simply
// does not store those accumulators.
//
// The dequant ALU is still paid ONCE per block per work-item — the
// single-weight-pass amortization the multi-M kernel exists for is preserved
// exactly for m <= 8 (one sub), and costs one extra pass for m in 9..15.
// `_sc` form: scf[16] arrives ALREADY widened to f32, so the caller may source
// it from a VECTORIZED batched metadata block_load (`decode_q6k_scales_vec`)
// instead of 16 scalar sub-dword global reads. This holds the ONE copy of the
// FMA-order-critical activation fanout; `q6k_block_accum_m` below just widens
// the scales the scalar way and delegates here, so the two load paths can never
// drift out of bit-identity. (Same refactor shape as Q4_K's
// `q4k_block_accum_m_sc` / PR #1286.)
template<int M_SUB>
static inline void q6k_block_accum_m_sc(
    simd<uint8_t, 64> ql_a, simd<uint8_t, 64> ql_b, simd<uint8_t, 64> qh,
    const float scf[16], float d,
    const uint16_t* act_blk,   // &input[m_base * ncols + k_base + b * QK_K]
    int ncols, int n_valid,    // rows [0, n_valid) of this sub are real
    simd<float, 32> (&acc_v)[M_SUB])
{
    using sycl::ext::oneapi::bfloat16;
    simd<uint8_t, 32> qh_lo = qh.select<32, 1>(0);
    simd<uint8_t, 32> qh_hi = qh.select<32, 1>(32);

    // Decode this block's 8 chunks ONCE, then walk this sub's m rows so each
    // acc_v[j] is touched exactly once per block.
    simd<float, 32> w0, w1, w2, w3, w4, w5, w6, w7;
    q6k_decode_pair_sc<false>(ql_a, qh_lo, scf +  0, d, w0, w1);
    q6k_decode_pair_sc<true >(ql_a, qh_lo, scf +  4, d, w2, w3);
    q6k_decode_pair_sc<false>(ql_b, qh_hi, scf +  8, d, w4, w5);
    q6k_decode_pair_sc<true >(ql_b, qh_hi, scf + 12, d, w6, w7);

    #pragma unroll
    for (int j = 0; j < M_SUB; j++) {
        // Clamp instead of break: keeps the trip count compile-time constant.
        const int jr = (j < n_valid) ? j : 0;
        const bfloat16* ib = reinterpret_cast<const bfloat16*>(
            act_blk + (size_t)jr * ncols);
        simd<float, 64> x0 = block_load<bfloat16, 64>(ib + 0 * 64);
        simd<float, 64> x1 = block_load<bfloat16, 64>(ib + 1 * 64);
        simd<float, 64> x2 = block_load<bfloat16, 64>(ib + 2 * 64);
        simd<float, 64> x3 = block_load<bfloat16, 64>(ib + 3 * 64);
        q6k_block_accum_decoded(w0, w1, w2, w3, w4, w5, w6, w7,
                                x0, x1, x2, x3, acc_v[j]);
    }
}

template<int M_SUB>
static inline void q6k_block_accum_m(
    simd<uint8_t, 64> ql_a, simd<uint8_t, 64> ql_b, simd<uint8_t, 64> qh,
    const int8_t* sc, float d,
    const uint16_t* act_blk,
    int ncols, int n_valid,
    simd<float, 32> (&acc_v)[M_SUB])
{
    float scf[16];
    #pragma unroll
    for (int j = 0; j < 16; j++) scf[j] = (float)sc[j];
    q6k_block_accum_m_sc<M_SUB>(ql_a, ql_b, qh, scf, d,
                                act_blk, ncols, n_valid, acc_v);
}

static inline float q6k_block_dot_bf16in(
    simd<uint8_t, 64> ql_a,
    simd<uint8_t, 64> ql_b,
    simd<uint8_t, 64> qh,
    const int8_t* sc,
    float d,
    simd<float, 64> in0,
    simd<float, 64> in1,
    simd<float, 64> in2,
    simd<float, 64> in3)
{
    float sum = 0.0f;

    // Chunk 0 (elements 0..127): uses ql_a[0..64], qh[0..32], sc[0..8]
    {
        simd<uint8_t, 32> ql_lo = ql_a.select<32, 1>(0);
        simd<uint8_t, 32> ql_hi = ql_a.select<32, 1>(32);
        simd<uint8_t, 32> qh_v  = qh.select<32, 1>(0);

        simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
        simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
        simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
        simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

        fq1.select<16,1>(0)  *= d * (float)sc[0]; fq1.select<16,1>(16) *= d * (float)sc[1];
        fq2.select<16,1>(0)  *= d * (float)sc[2]; fq2.select<16,1>(16) *= d * (float)sc[3];
        fq3.select<16,1>(0)  *= d * (float)sc[4]; fq3.select<16,1>(16) *= d * (float)sc[5];
        fq4.select<16,1>(0)  *= d * (float)sc[6]; fq4.select<16,1>(16) *= d * (float)sc[7];

        sum += detail::sum<float, float, 32>(fq1 * in0.select<32, 1>(0));
        sum += detail::sum<float, float, 32>(fq2 * in0.select<32, 1>(32));
        sum += detail::sum<float, float, 32>(fq3 * in1.select<32, 1>(0));
        sum += detail::sum<float, float, 32>(fq4 * in1.select<32, 1>(32));
    }

    // Chunk 1 (elements 128..255): uses ql_b[0..64], qh[32..64], sc[8..16]
    {
        simd<uint8_t, 32> ql_lo = ql_b.select<32, 1>(0);
        simd<uint8_t, 32> ql_hi = ql_b.select<32, 1>(32);
        simd<uint8_t, 32> qh_v  = qh.select<32, 1>(32);

        simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
        simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
        simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
        simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);

        fq1.select<16,1>(0)  *= d * (float)sc[8];  fq1.select<16,1>(16) *= d * (float)sc[9];
        fq2.select<16,1>(0)  *= d * (float)sc[10]; fq2.select<16,1>(16) *= d * (float)sc[11];
        fq3.select<16,1>(0)  *= d * (float)sc[12]; fq3.select<16,1>(16) *= d * (float)sc[13];
        fq4.select<16,1>(0)  *= d * (float)sc[14]; fq4.select<16,1>(16) *= d * (float)sc[15];

        sum += detail::sum<float, float, 32>(fq1 * in2.select<32, 1>(0));
        sum += detail::sum<float, float, 32>(fq2 * in2.select<32, 1>(32));
        sum += detail::sum<float, float, 32>(fq3 * in3.select<32, 1>(0));
        sum += detail::sum<float, float, 32>(fq4 * in3.select<32, 1>(32));
    }

    return sum;
}

// seq=1 template: bf16 input, {f32 or bf16} output, Q6_K SOA layout.
//
// VL must be a multiple of QK_K (256) — the inner loop processes one
// super-block per VL=256 or two per VL=512. Supported VL values: 256, 512.
// OutputT: float (default, bf16in→f32out) or uint16_t (bf16io variant).
template<int ROWS, int VL, int K_SPLIT, typename OutputT = float>
static inline void submit_q6_k_soa_bf16in(
    sycl::queue& queue,
    const uint8_t*    ql_base,
    const uint8_t*    qh_base,
    const int8_t*     scales_base,
    const sycl::half* d_base,
    const uint16_t*   input,
    OutputT*          output,
    int nrows, int ncols)
{
    static_assert(VL == 256 || VL == 512, "Q6_K bf16in seq=1 only supports VL=256 or VL=512");
    constexpr int BLOCKS_PER_ITER = VL / QK_K;  // 1 or 2
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;

    const int blocks_per_row = ncols / QK_K;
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

                // Persistent simd<float, 32> accumulator across all VL-tiles for
                // this row's K_PER_THREAD slice. Uses the _accum helper variant
                // (FMAs into acc instead of tree-reducing per block). Pure
                // compute-side relief, no BW change.
                simd<float, 32> acc = 0.0f;

                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / QK_K;

                            using sycl::ext::oneapi::bfloat16;

                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                const int blk = blk_base + b;
                                const uint8_t* ql_p = ql_base + (size_t)n * blocks_per_row * 128 + blk * 128;
                                const uint8_t* qh_p = qh_base + (size_t)n * blocks_per_row * 64  + blk *  64;
                                const int8_t*  sc_p = scales_base + (size_t)n * blocks_per_row * 16 + blk * 16;
                                float d = (float)(d_base[(size_t)n * blocks_per_row + blk]);

                                simd<uint8_t, 64> ql_a = block_load<uint8_t, 64>(ql_p + 0);
                                simd<uint8_t, 64> ql_b = block_load<uint8_t, 64>(ql_p + 64);
                                simd<uint8_t, 64> qh   = block_load<uint8_t, 64>(qh_p);

                                const bfloat16* ib = reinterpret_cast<const bfloat16*>(
                                    input + k_base + b * QK_K);
                                simd<float, 64> x0 = block_load<bfloat16, 64>(ib + 0 * 64);
                                simd<float, 64> x1 = block_load<bfloat16, 64>(ib + 1 * 64);
                                simd<float, 64> x2 = block_load<bfloat16, 64>(ib + 2 * 64);
                                simd<float, 64> x3 = block_load<bfloat16, 64>(ib + 3 * 64);

                                q6k_block_dot_bf16in_accum(
                                    ql_a, ql_b, qh, sc_p, d,
                                    x0, x1, x2, x3, acc);
                            }
                        }
                    }
                }

                float partial_sum = detail::sum<float, float, 32>(acc);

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
                            output[n] = result;
                        }
                    }
                }
            });
    });
}

// Public FFI: Q6_K SOA bf16-in → f32-out.
// Used on the Q4_K_M decode path (GDN attn_qkv 8192×2048, FA attn_q Q6_K half
// 8192×2048, LM head 248320×2048, MoE shexp down 2048×512).
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q6_k_soa_bf16in(
    const void* ql_base,
    const void* qh_base,
    const void* scales_base,
    const void* d_base,
    const uint16_t* input,
    float* output,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const uint8_t*    ql  = (const uint8_t*)ql_base;
        const uint8_t*    qh  = (const uint8_t*)qh_base;
        const int8_t*     sc  = (const int8_t*)scales_base;
        const sycl::half* d   = (const sycl::half*)d_base;

        // Research.md §1.5: Q6_K VL=512 matches in-tree AOS Q6K_GEMV_Kernel.
        // K_PER_THREAD = ncols / K_SPLIT must be >= VL.
        //   ncols >= 4096: (VL=512, K_SPLIT=4) → K_PER_THREAD=ncols/4 >= 512 ✓
        //   ncols >= 1024: (VL=512, K_SPLIT=2) → K_PER_THREAD >= 512 ✓
        //   ncols in [512, 1023]: (VL=512, K_SPLIT=1) → K_PER_THREAD >= 512
        //   ncols in [256, 511]:  (VL=256, K_SPLIT=1) → K_PER_THREAD = ncols
        if (ncols >= 4096 && (ncols % 2048) == 0) {
            submit_q6_k_soa_bf16in<4, 512, 4>(queue, ql, qh, sc, d, input, output, nrows, ncols);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_q6_k_soa_bf16in<4, 512, 2>(queue, ql, qh, sc, d, input, output, nrows, ncols);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_q6_k_soa_bf16in<4, 512, 1>(queue, ql, qh, sc, d, input, output, nrows, ncols);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_q6_k_soa_bf16in<4, 256, 1>(queue, ql, qh, sc, d, input, output, nrows, ncols);
        } else {
            std::fprintf(stderr, "[LAIATH] q6_k_soa_bf16in: unsupported ncols=%d\n", ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q6_k_soa_bf16in error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q6_k_soa_bf16in error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q6_k_soa_bf16in unknown foreign exception\n");
        return -3;
    }
}

// Public FFI: Q6_K SOA bf16-in → bf16-out (bf16io variant).
// Eliminates the separate f32_to_bf16_copy launch after the Q6_K GEMV in the
// GDN bf16 decode path. Internal compute is f32; only the final store rounds
// to bf16.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q6_k_soa_bf16io(
    const void* ql_base,
    const void* qh_base,
    const void* scales_base,
    const void* d_base,
    const uint16_t* input,
    uint16_t* output,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const uint8_t*    ql  = (const uint8_t*)ql_base;
        const uint8_t*    qh  = (const uint8_t*)qh_base;
        const int8_t*     sc  = (const int8_t*)scales_base;
        const sycl::half* d   = (const sycl::half*)d_base;

        if (ncols >= 4096 && (ncols % 2048) == 0) {
            submit_q6_k_soa_bf16in<4, 512, 4, uint16_t>(queue, ql, qh, sc, d, input, output, nrows, ncols);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_q6_k_soa_bf16in<4, 512, 2, uint16_t>(queue, ql, qh, sc, d, input, output, nrows, ncols);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_q6_k_soa_bf16in<4, 512, 1, uint16_t>(queue, ql, qh, sc, d, input, output, nrows, ncols);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_q6_k_soa_bf16in<4, 256, 1, uint16_t>(queue, ql, qh, sc, d, input, output, nrows, ncols);
        } else {
            std::fprintf(stderr, "[LAIATH] q6_k_soa_bf16io: unsupported ncols=%d\n", ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q6_k_soa_bf16io error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q6_k_soa_bf16io error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q6_k_soa_bf16io unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Multi-M Q6_K SOA GEMV (bf16 input, f32 output) for M ∈ [1..15].
//
// Decode the Q6_K weight block ONCE per work-item, then fan it out over the
// `M_SUB` activation rows this work-item owns. The m axis is split across the
// GRID (`n_subs = ceil(m / M_SUB)` work-groups per row-group) so per-work-item
// accumulator GRF is bounded by M_SUB regardless of m — see the GRF /
// CONSTANT-TRIP note on `q6k_block_accum_m`, and the wide-DPAS `M_SUBS` arm in
// esimd_dpas_ggemv_q6_k_m_lgrf.cpp:144 that this mirrors. For m <= M_SUB there
// is exactly ONE sub, i.e. the full single-weight-pass / single-dequant
// amortization the multi-M kernel exists for.
//
// Per-(row, m) math is BIT-IDENTICAL to m sequential seq=1 launches: the
// accumulator is a persistent per-m `simd<float,32>` FMA'd in the seq=1 chunk
// order, reduced by the same `detail::sum<float,float,32>` tree, then reduced
// across K_SPLIT identically. Only the DEQUANT is hoisted out of the M loop
// (`q6k_block_decode_bf16in`, itself bit-identical to the seq=1 helper's
// dequant), which is where the single-weight-pass amortization comes from.
//
// Guard: `tests/q6k_multi_m_argmax_flip_rate.rs` asserts BITWISE equality vs
// seq=1 for EVERY m in 2..15 (the kernel's full dispatch band; m>15 is split
// host-side by `utils::quant_matvec_bf16in_kq_m`) at two vocab row counts.
//
// HISTORY / DO NOT REGRESS: this kernel previously used a monolithic 256-wide
// `detail::sum(w_blk*x)` per (m, block) into a rotating 8-slot scalar partial
// array. That changed the f32 summation order, so ~84% of logits differed from
// the M=1 path by up to ~1.4e-4 — which silently flipped near-tied argmaxes and
// broke the "spec decode is lossless at temp=0" invariant (a DSpark/MTP
// completion diverged from the AR completion at ~token 172 of 300 on
// Qwen3.8-27B-Q4_K_M, whose LM head is Q6_K). Because the old per-row math was
// independent of M_MAX, EVERY M>=2 driver (MTP m=2, DSpark m=2, DSpark m=8)
// produced byte-identical-to-each-other but different-from-AR output, which is
// what made the bug look driver-independent. Guard:
// `tests/q6k_multi_m_argmax_flip_rate.rs` (bitwise) +
// `correctness_lm_head_q6k_multi_m`.
// ============================================================================

template<int ROWS, int VL, int K_SPLIT, int M_SUB, typename OutputT = float>
static inline void submit_q6_k_soa_bf16in_m(
    sycl::queue& queue,
    const uint8_t*    ql_base,
    const uint8_t*    qh_base,
    const int8_t*     scales_base,
    const sycl::half* d_base,
    const uint16_t*   input,    // [M, ncols]
    OutputT*          output,   // [M, nrows]
    int nrows, int ncols, int m)
{
    static_assert(VL == 256 || VL == 512, "Q6_K bf16in_m only supports VL=256 or VL=512");
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    constexpr int BLOCKS_PER_ITER = VL / QK_K;

    const int blocks_per_row = ncols / QK_K;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    // M-axis GRID SPLIT: `n_subs` independent work-groups per row-group, each
    // owning up to M_SUB of the m activation rows. Keeps per-work-item
    // accumulator GRF at M_SUB (<=8) regardless of m, which is what stops the
    // m>=9 scratch spill; sub-groups for the same row read the same weight bytes
    // concurrently, so the redundant reads are L1/L2 hits and DRAM traffic stays
    // ~1x. Same grid-multiplexing idiom as the fused K/V kernels' `which` axis.
    const int n_subs         = (m + M_SUB - 1) / M_SUB;
    // FIX16-K: size_t grid (no m bound; see the file-head note).
    const size_t global_size = (size_t)n_subs * (size_t)num_groups * (size_t)local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = ROWS * K_SPLIT * M_SUB * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id = (int)it.get_local_id(0);
                const int group_id = (int)it.get_group(0);
                const int m_sub    = group_id / num_groups;   // which m-slice
                const int wg       = group_id % num_groups;   // which row-group
                const int n_start  = wg * ROWS;
                if (n_start >= nrows) return;

                const int m_base   = m_sub * M_SUB;
                const int n_valid  = m - m_base;              // >=1 by construction

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                // Per-m persistent simd<float,32> lane-wise accumulator — the
                // SAME reduction structure as the seq=1 kernel above (and as the
                // Q4_K / Q5_K _m kernels). This is what makes per-(row,m) output
                // BIT-IDENTICAL to m sequential seq=1 launches; see the parity
                // contract on `q6k_block_accum_decoded`. Splitting the m axis
                // across work-groups cannot change any individual accumulator's
                // FMA sequence, so the grid split is parity-neutral.
                simd<float, 32> acc_v[M_SUB];
                #pragma unroll
                for (int j = 0; j < M_SUB; j++) acc_v[j] = 0.0f;

                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / QK_K;

                            // Per block: load the raw Q6_K bytes once, decode once,
                            // then fan over this sub's m rows (`q6k_block_accum_m`).
                            // Block order matches seq=1, so acc_v[j] evolves
                            // bit-for-bit like the seq=1 `acc`.
                            //
                            // NOT ported to the PR #1286-style batched-metadata
                            // load: measured a REGRESSION (0.92-0.98x, i.e. 2-8%
                            // SLOWER) on the deep-K/narrow-N shape our real
                            // Qwen3.8-27B-Q4_K_M GGUF actually uses for Q6_K --
                            // `ffn_down.weight` is [17408,5120] (ncols=17408,
                            // nrows=5120), stored Q6_K on every layer, dispatched
                            // at MTP's dominant m<=3 and DSpark's default m=4.
                            // That shape was already at 93-98% of this box's DRAM
                            // read roofline (m=2..4 baseline: 96.5-102 GB/s of
                            // ~104 GB/s) -- there is no headroom left to win, and
                            // the extra wide-load serialization point costs more
                            // than it saves at that thread count. The batching
                            // DID win 1.10-1.24x on other shapes (lm_head
                            // 151936x2048 at every m; 17408x5120 at m>=4) where
                            // real headroom existed, but ffn_down is on the
                            // per-layer decode critical path at exactly the M
                            // values that regress, so this kernel keeps the
                            // scalar per-block metadata read. See PR audit notes
                            // (kquant_batched_meta_bit_identity.rs, Q5_K/fused-KV
                            // Q6_K siblings) for the sibling kernels that DID
                            // take the batched form -- their production shapes
                            // don't have this conflict.
                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                const int blk = blk_base + b;
                                const uint8_t* ql_p = ql_base + (size_t)n * blocks_per_row * 128 + blk * 128;
                                const uint8_t* qh_p = qh_base + (size_t)n * blocks_per_row * 64  + blk *  64;
                                const int8_t*  sc_p = scales_base + (size_t)n * blocks_per_row * 16 + blk * 16;
                                simd<uint8_t, 64> ql_a = block_load<uint8_t, 64>(ql_p + 0);
                                simd<uint8_t, 64> ql_b = block_load<uint8_t, 64>(ql_p + 64);
                                simd<uint8_t, 64> qh   = block_load<uint8_t, 64>(qh_p);
                                float d_val = (float)d_base[(size_t)n * blocks_per_row + blk];

                                q6k_block_accum_m<M_SUB>(
                                    ql_a, ql_b, qh, sc_p, d_val,
                                    input + (size_t)m_base * ncols + k_base + b * QK_K,
                                    ncols, n_valid, acc_v);
                            }
                        }
                    }
                }

                // Reduce per-m lane accumulator (same tree as seq=1) and stash in SLM.
                #pragma unroll
                for (int j = 0; j < M_SUB; j++) {
                    if (j >= n_valid) break;
                    float s = detail::sum<float, float, 32>(acc_v[j]);
                    uint32_t slm_off =
                        ((row_tid * M_SUB + j) * K_SPLIT + k_tid) * (uint32_t)sizeof(float);
                    simd<float, 1> sv = s;
                    slm_block_store<float, 1>(slm_off, sv);
                }
                barrier();

                // Reduce across K_SPLIT and write this sub's m outputs per row.
                if (k_tid == 0 && row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        #pragma unroll
                        for (int j = 0; j < M_SUB; j++) {
                            if (j >= n_valid) break;
                            uint32_t slm_base =
                                (row_tid * M_SUB + j) * K_SPLIT * (uint32_t)sizeof(float);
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
                            const size_t out_idx = (size_t)(m_base + j) * nrows + n;
                            if constexpr (bf16_out) {
                                using sycl::ext::oneapi::bfloat16;
                                bfloat16 bv = static_cast<bfloat16>(result);
                                ((uint16_t*)output)[out_idx] = sycl::bit_cast<uint16_t>(bv);
                            } else {
                                ((float*)output)[out_idx] = result;
                            }
                        }
                    }
                }
            });
    });
}

// Dispatch on ceil-pow2(m) to keep unroll factor matched to runtime M.
// Same pattern as Q4_0 / Q8_0 multi-M dispatchers.
template<int VL, int K_SPLIT, typename OutputT = float>
static inline int dispatch_q6_k_bf16in_m(
    sycl::queue& queue,
    const uint8_t* ql, const uint8_t* qh,
    const int8_t* sc, const sycl::half* d,
    const uint16_t* input, OutputT* output,
    int nrows, int ncols, int m)
{
    // 2026-05-21 sweep notes: ROWS=8 (no change), K_SPLIT=2 (-1 to -5 %)
    // both rejected at CB decode size. Q6_K LM head at nrows=248320 /
    // ncols=2048 / m=4 already uses ~73% of effective DRAM (417 MB
    // weight stream / 7.6 ms = 55 GB/s of 75 effective) — diminishing-
    // returns regime where grid restructuring doesn't help. ROWS=4
    // remains the shipped config.
    // M_SUB = per-work-item activation-row count. The m axis above M_SUB is
    // split across the GRID inside the kernel (`n_subs = ceil(m / M_SUB)`), so
    // this choice trades accumulator GRF against the number of weight passes:
    //   m <= M_SUB  -> 1 sub  -> single weight pass AND single dequant (ideal)
    //   m >  M_SUB  -> k subs -> k dequant passes; the redundant weight BYTE
    //                            reads are concurrent across subs and so are
    //                            L1/L2 hits, keeping DRAM traffic ~1x.
    //
    // M_SUB is HARD-CAPPED at 8 by a measured GRF cliff on Xe2-LPG (Arc 140V,
    // nrows=248320 / ncols=2048, `bench_q6k_multi_m_per_m_sweep`): a
    // per-work-item M of 8 is fine but 10 spills to scratch and cost 4.1x
    // (14.9 -> 61.0 ms) before the grid split existed. Do NOT raise this cap
    // without re-running that sweep.
    //
    // Measured cap A/B (us, same shape; picked cap=8 — best at every m):
    //        m=2   m=4   m=6   m=8   m=9   m=12  m=15
    //   c=8  4500  5305  5895  6940 12647 13359 14068
    //   c=6  4559  5243  5882 11259 11857 12069 18209
    //   c=4  4500  5253 10255 10928 15717 15752 20801
    //
    // vs the ORIGINAL (non-parity, monolithic-dot) kernel this replaces:
    //   m=2 4500 vs 5182 (-13%)   m=4 5305 vs 6226 (-15%)
    //   m=8 6940 vs 9452 (-27%)   m=9 12647 vs 9767 (+29%, 2 dequant passes)
    // i.e. bit-identity was recovered AND the m<=8 band (which is what MTP m=2
    // and DSpark block_size=7 -> m=8 actually use) got FASTER. The speedup comes
    // from the constant-trip m loop: the old `for(mi..M_MAX) if(mi>=m) break;`
    // shape prevented full unrolling, so the accumulators were indirectly
    // addressed. Only m>=9 pays, and only the second dequant pass.
    //
    // Bands are FINER than the other dtypes' {2,4,8,15} because each M_SUB slot
    // costs real GRF, and (with the constant-trip loop) an unused slot also
    // costs a wasted FMA — so we round m up tightly rather than to M_SUB=8.
    //
    // LAIATH_Q6K_M_SUB overrides the cap for A/B sweeps (clamped to [2,8]).
    int cap = 8;
    if (const char* e = std::getenv("LAIATH_Q6K_M_SUB")) {
        int v = std::atoi(e);
        if (v >= 2 && v <= 8) cap = v;
    }
    const int want = (m < cap) ? m : cap;
    if (want <= 2) {
        submit_q6_k_soa_bf16in_m<4, VL, K_SPLIT, 2, OutputT>(queue, ql, qh, sc, d, input, output, nrows, ncols, m);
    } else if (want <= 4) {
        submit_q6_k_soa_bf16in_m<4, VL, K_SPLIT, 4, OutputT>(queue, ql, qh, sc, d, input, output, nrows, ncols, m);
    } else if (want <= 6) {
        submit_q6_k_soa_bf16in_m<4, VL, K_SPLIT, 6, OutputT>(queue, ql, qh, sc, d, input, output, nrows, ncols, m);
    } else {
        submit_q6_k_soa_bf16in_m<4, VL, K_SPLIT, 8, OutputT>(queue, ql, qh, sc, d, input, output, nrows, ncols, m);
    }
    return 0;
}

// Public FFI: bf16 input [m, ncols] → f32 output [m, nrows], Q6_K SOA.
// M=1 routes to the seq=1 bf16in kernel to avoid the multi-M unroll overhead.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(
    const void* ql_base,
    const void* qh_base,
    const void* scales_base,
    const void* d_base,
    const uint16_t* input,   // [m, ncols]
    float* output,           // [m, nrows]
    int nrows, int ncols, int m)
{
    try {
        // S3 KD: the m axis is grid-split in-kernel (M_SUB <= 8 per work-item), so
        // one launch serves ANY m >= 1. FIX16-K lifted the old upper bound
        // (LAIATH_SOA_M_GRID_MAX = 128, before that 15): a larger m only adds
        // work-groups (size_t grid), per-row math is unchanged (C-RILIFT).
        if (m <= 0) return -1;
        if (m == 1) {
            return laiath_esimd_dequant_matvec_q6_k_soa_bf16in(
                ql_base, qh_base, scales_base, d_base, input, output, nrows, ncols);
        }
        auto& queue = get_queue();
        const uint8_t*    ql = (const uint8_t*)ql_base;
        const uint8_t*    qh = (const uint8_t*)qh_base;
        const int8_t*     sc = (const int8_t*)scales_base;
        const sycl::half* d  = (const sycl::half*)d_base;

        // K_PER_THREAD = ncols / K_SPLIT must be >= VL.
        if (ncols >= 4096 && (ncols % 2048) == 0) {
            return dispatch_q6_k_bf16in_m<512, 4>(queue, ql, qh, sc, d, input, output, nrows, ncols, m);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            return dispatch_q6_k_bf16in_m<512, 2>(queue, ql, qh, sc, d, input, output, nrows, ncols, m);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            return dispatch_q6_k_bf16in_m<512, 1>(queue, ql, qh, sc, d, input, output, nrows, ncols, m);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            return dispatch_q6_k_bf16in_m<256, 1>(queue, ql, qh, sc, d, input, output, nrows, ncols, m);
        } else {
            std::fprintf(stderr,
                "[LAIATH] q6_k_soa_bf16in_m: unsupported ncols=%d\n", ncols);
            return -1;
        }
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q6_k_soa_bf16in_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q6_k_soa_bf16in_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q6_k_soa_bf16in_m unknown foreign exception\n");
        return -3;
    }
}

// Public FFI: bf16 input [m, ncols] → bf16 output [m, nrows], Q6_K SOA.
// Same math as _bf16in_m but stores the f32 result as bf16 (RTE rounding).
// M=1 routes to the seq=1 _bf16io kernel.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q6_k_soa_bf16io_m(
    const void* ql_base,
    const void* qh_base,
    const void* scales_base,
    const void* d_base,
    const uint16_t* input,   // [m, ncols]
    uint16_t* output,        // [m, nrows]
    int nrows, int ncols, int m)
{
    try {
        // S3 KD: the m axis is grid-split in-kernel (M_SUB <= 8 per work-item), so
        // one launch serves ANY m >= 1. FIX16-K lifted the old upper bound
        // (LAIATH_SOA_M_GRID_MAX = 128, before that 15): a larger m only adds
        // work-groups (size_t grid), per-row math is unchanged (C-RILIFT).
        if (m <= 0) return -1;
        if (m == 1) {
            return laiath_esimd_dequant_matvec_q6_k_soa_bf16io(
                ql_base, qh_base, scales_base, d_base, input, output, nrows, ncols);
        }
        auto& queue = get_queue();
        const uint8_t*    ql = (const uint8_t*)ql_base;
        const uint8_t*    qh = (const uint8_t*)qh_base;
        const int8_t*     sc = (const int8_t*)scales_base;
        const sycl::half* d  = (const sycl::half*)d_base;

        if (ncols >= 4096 && (ncols % 2048) == 0) {
            return dispatch_q6_k_bf16in_m<512, 4, uint16_t>(queue, ql, qh, sc, d, input, output, nrows, ncols, m);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            return dispatch_q6_k_bf16in_m<512, 2, uint16_t>(queue, ql, qh, sc, d, input, output, nrows, ncols, m);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            return dispatch_q6_k_bf16in_m<512, 1, uint16_t>(queue, ql, qh, sc, d, input, output, nrows, ncols, m);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            return dispatch_q6_k_bf16in_m<256, 1, uint16_t>(queue, ql, qh, sc, d, input, output, nrows, ncols, m);
        } else {
            std::fprintf(stderr,
                "[LAIATH] q6_k_soa_bf16io_m: unsupported ncols=%d\n", ncols);
            return -1;
        }
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q6_k_soa_bf16io_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q6_k_soa_bf16io_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q6_k_soa_bf16io_m unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Sparse (row-gathered) Q6_K SOA GEMV, bf16 input -> f32 full-vocab logits.
// ADR-019 (grammar-guided sparse LM-head kernel) §4.
//
// Clone of `submit_q6_k_soa_bf16in` above with exactly two changes: the
// row-index mapping (`row_idx[r]` instead of `n_start + row_tid`, with a
// mandatory `< vocab_size` OOB guard) and the output-index mapping (scatter
// to `output[n]`, `n` = the gathered vocab row id, instead of the dense
// row counter). Every other line of the hot loop -- SIMD widths,
// accumulator, reduction tree, SLM layout, barrier placement -- is
// VERBATIM from `submit_q6_k_soa_bf16in`. This is a bit-identity contract,
// not merely a similarity: for every `n` in `row_idx`, `output[n]` must
// equal what `submit_q6_k_soa_bf16in` computes for row `n` on the same
// weights/activation (design doc §9). Do NOT modify this function's
// arithmetic without re-reading the design doc's do-NOT-deviate list (§12).
template<int ROWS, int VL, int K_SPLIT>
static inline void submit_q6_k_soa_bf16in_rows(
    sycl::queue& queue,
    const uint8_t*    ql_base,
    const uint8_t*    qh_base,
    const int8_t*     scales_base,
    const sycl::half* d_base,
    const uint32_t*   row_idx,
    const uint16_t*   input,
    float*            output,
    int vocab_size, int n_rows, int ncols)
{
    static_assert(VL == 256 || VL == 512, "Q6_K bf16in rows only supports VL=256 or VL=512");
    constexpr int BLOCKS_PER_ITER = VL / QK_K;  // 1 or 2

    const int blocks_per_row = ncols / QK_K;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (n_rows + ROWS - 1) / ROWS;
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
                const int r_start  = group_id * ROWS;
                if (r_start >= n_rows) return;  // WG-uniform early return, safe vs barrier() below

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                simd<float, 32> acc = 0.0f;

                // *** CHANGED vs submit_q6_k_soa_bf16in: n is the gathered vocab
                // row id for this thread's row slot (or -1 if the slot is
                // unused / the index failed the OOB guard), not the dense
                // n_start+row_tid counter.
                int n = -1;
                if (row_tid < ROWS) {
                    const int r = r_start + row_tid;
                    if (r < n_rows) {
                        const int cand = (int)row_idx[r];             // scalar u32 load
                        if (cand >= 0 && cand < vocab_size) n = cand;  // mandatory OOB guard
                    }
                    if (n >= 0) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / QK_K;

                            using sycl::ext::oneapi::bfloat16;

                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                const int blk = blk_base + b;
                                const uint8_t* ql_p = ql_base + (size_t)n * blocks_per_row * 128 + blk * 128;
                                const uint8_t* qh_p = qh_base + (size_t)n * blocks_per_row * 64  + blk *  64;
                                const int8_t*  sc_p = scales_base + (size_t)n * blocks_per_row * 16 + blk * 16;
                                float d = (float)(d_base[(size_t)n * blocks_per_row + blk]);

                                simd<uint8_t, 64> ql_a = block_load<uint8_t, 64>(ql_p + 0);
                                simd<uint8_t, 64> ql_b = block_load<uint8_t, 64>(ql_p + 64);
                                simd<uint8_t, 64> qh   = block_load<uint8_t, 64>(qh_p);

                                const bfloat16* ib = reinterpret_cast<const bfloat16*>(
                                    input + k_base + b * QK_K);
                                simd<float, 64> x0 = block_load<bfloat16, 64>(ib + 0 * 64);
                                simd<float, 64> x1 = block_load<bfloat16, 64>(ib + 1 * 64);
                                simd<float, 64> x2 = block_load<bfloat16, 64>(ib + 2 * 64);
                                simd<float, 64> x3 = block_load<bfloat16, 64>(ib + 3 * 64);

                                q6k_block_dot_bf16in_accum(
                                    ql_a, ql_b, qh, sc_p, d,
                                    x0, x1, x2, x3, acc);
                            }
                        }
                    }
                }

                float partial_sum = detail::sum<float, float, 32>(acc);

                if (row_tid < ROWS) {
                    uint32_t slm_off = (row_tid * K_SPLIT + k_tid) * sizeof(float);
                    simd<float, 1> sv = partial_sum;
                    slm_block_store<float, 1>(slm_off, sv);
                }
                barrier();  // unconditional for every thread in the work-group

                if (k_tid == 0 && row_tid < ROWS && n >= 0) {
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
                    output[n] = result;  // *** CHANGED: scatter to vocab position
                }
            });
    });
}

// Public FFI: sparse (row-gathered) Q6_K SOA GEMV, bf16 input -> f32
// full-vocab logits (grammar-constrained decode LM head; ADR-019/design
// doc 019). Computes logits ONLY for the `n_rows` vocab rows named by
// `row_idx` (unsorted/non-contiguous allowed; values must be < vocab_size
// and unique -- see the design doc's engine-side buffer contract), scatters
// them to their vocab positions in `output`, and leaves every other
// position at -INFINITY. `output` must be a `vocab_size`-length device
// buffer; this call fully (re)writes it every time (fill then gather-GEMV,
// in that order, on the in-order queue returned by get_queue()).
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q6_k_soa_bf16in_rows(
    const void*     ql_base,
    const void*     qh_base,
    const void*     scales_base,
    const void*     d_base,
    const uint32_t* row_idx,
    const uint16_t* input,
    float*          output,
    int vocab_size,
    int n_rows,
    int ncols)
{
    try {
        if (n_rows < 1 || n_rows > vocab_size) return -4;

        auto& queue = get_queue();
        const uint8_t*    ql  = (const uint8_t*)ql_base;
        const uint8_t*    qh  = (const uint8_t*)qh_base;
        const int8_t*     sc  = (const int8_t*)scales_base;
        const sycl::half* d   = (const sycl::half*)d_base;

        // Submit 1: fill the whole vocab-sized output with -INFINITY. Kept as
        // a separate submit (not folded into the GEMV kernel below) -- there
        // is no device-wide barrier inside a single parallel_for, so a thread
        // could otherwise read a not-yet-filled slot. get_queue() returns the
        // main in-order queue, so submit 2 below is ordered after this one
        // with no explicit event required.
        queue.fill<float>(output, -std::numeric_limits<float>::infinity(), (size_t)vocab_size);

        // Submit 2: the gather-GEMV. Same (VL, K_SPLIT) dispatch table as
        // laiath_esimd_dequant_matvec_q6_k_soa_bf16in, replicated verbatim --
        // bit-identity requires the same table for the same ncols.
        if (ncols >= 4096 && (ncols % 2048) == 0) {
            submit_q6_k_soa_bf16in_rows<4, 512, 4>(queue, ql, qh, sc, d, row_idx, input, output, vocab_size, n_rows, ncols);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_q6_k_soa_bf16in_rows<4, 512, 2>(queue, ql, qh, sc, d, row_idx, input, output, vocab_size, n_rows, ncols);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_q6_k_soa_bf16in_rows<4, 512, 1>(queue, ql, qh, sc, d, row_idx, input, output, vocab_size, n_rows, ncols);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_q6_k_soa_bf16in_rows<4, 256, 1>(queue, ql, qh, sc, d, row_idx, input, output, vocab_size, n_rows, ncols);
        } else {
            std::fprintf(stderr, "[LAIATH] q6_k_soa_bf16in_rows: unsupported ncols=%d\n", ncols);
            return -5;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q6_k_soa_bf16in_rows error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q6_k_soa_bf16in_rows error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q6_k_soa_bf16in_rows unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Q4_K SOA bf16-in → f32-out decode GEMV (Phase-2 step 4).
//
// SOA layout per K-080 (deleted, no replacement -- see issue #1177) §3 (produced by `split_q4k_to_soa` in weights_int4.rs):
//   d:      fp16 [total_blocks]            (super-block scale)
//   dmin:   fp16 [total_blocks]            (super-block min scale)
//   scales: u8   [total_blocks * 12]       (packed 6-bit sub-block sc/mn × 8)
//   qs:     u8   [total_blocks * 128]      (nibble-packed, 256 weights / block)
//
// Inner dequant per K-080 (deleted, no replacement -- see issue #1177) §3:
//   for chunk c in 0..4:
//     decode sc[2c], mn[2c], sc[2c+1], mn[2c+1] from packed scales[12]
//     for l in 0..32:
//       w_lo = d * sc[2c]   * (qs[c*32+l] & 0x0F) - dmin * mn[2c]
//       w_hi = d * sc[2c+1] * (qs[c*32+l] >> 4)   - dmin * mn[2c+1]
//
// Scale decoding follows `decode_q4k_scales` at esimd_moe_batched.cpp:29-39.
// ============================================================================

// Decode the 12-byte packed Q4_K scales into 8 sc[] and 8 mn[] values.
// Same logic as `decode_q4k_scales` in esimd_moe_batched.cpp.
static inline void decode_q4k_scales_inline(const uint8_t* scales, float sc[8], float mn[8]) {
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

// Inner helper: dot ONE Q4_K super-block's 256 weights against 256 bf16 input
// floats (already upcast to f32) and return the scalar sum.
//
// Inputs:
//   scales_ptr : 12 bytes of packed sub-block scale/min
//   qs_a       : first  64 qs bytes (chunks 0-1, 128 nibbles → 256 weights half)
//   qs_b       : second 64 qs bytes (chunks 2-3)
//   d_val      : super-block scale (float)
//   dmin_val   : super-block dmin (float)
//   in0..3     : four simd<float, 64> for 256 input floats
static inline float q4k_block_dot_bf16in(
    const uint8_t* scales_ptr,
    simd<uint8_t, 64> qs_a,
    simd<uint8_t, 64> qs_b,
    float d_val,
    float dmin_val,
    simd<float, 64> in0,
    simd<float, 64> in1,
    simd<float, 64> in2,
    simd<float, 64> in3)
{
    float sc[8], mn[8];
    decode_q4k_scales_inline(scales_ptr, sc, mn);

    float sum = 0.0f;

    // Chunk 0 (elements 0..63): qs_a[0..32], sub-blocks 0 (lo) and 1 (hi)
    {
        simd<uint8_t, 32> packed = qs_a.select<32, 1>(0);
        simd<float, 32> lo = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        simd<float, 32> hi = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
        lo = lo * (d_val * sc[0]) - dmin_val * mn[0];
        hi = hi * (d_val * sc[1]) - dmin_val * mn[1];
        sum += detail::sum<float, float, 32>(lo * in0.select<32, 1>(0));
        sum += detail::sum<float, float, 32>(hi * in0.select<32, 1>(32));
    }

    // Chunk 1 (elements 64..127): qs_a[32..64], sub-blocks 2 (lo) and 3 (hi)
    {
        simd<uint8_t, 32> packed = qs_a.select<32, 1>(32);
        simd<float, 32> lo = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        simd<float, 32> hi = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
        lo = lo * (d_val * sc[2]) - dmin_val * mn[2];
        hi = hi * (d_val * sc[3]) - dmin_val * mn[3];
        sum += detail::sum<float, float, 32>(lo * in1.select<32, 1>(0));
        sum += detail::sum<float, float, 32>(hi * in1.select<32, 1>(32));
    }

    // Chunk 2 (elements 128..191): qs_b[0..32], sub-blocks 4 (lo) and 5 (hi)
    {
        simd<uint8_t, 32> packed = qs_b.select<32, 1>(0);
        simd<float, 32> lo = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        simd<float, 32> hi = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
        lo = lo * (d_val * sc[4]) - dmin_val * mn[4];
        hi = hi * (d_val * sc[5]) - dmin_val * mn[5];
        sum += detail::sum<float, float, 32>(lo * in2.select<32, 1>(0));
        sum += detail::sum<float, float, 32>(hi * in2.select<32, 1>(32));
    }

    // Chunk 3 (elements 192..255): qs_b[32..64], sub-blocks 6 (lo) and 7 (hi)
    {
        simd<uint8_t, 32> packed = qs_b.select<32, 1>(32);
        simd<float, 32> lo = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        simd<float, 32> hi = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
        lo = lo * (d_val * sc[6]) - dmin_val * mn[6];
        hi = hi * (d_val * sc[7]) - dmin_val * mn[7];
        sum += detail::sum<float, float, 32>(lo * in3.select<32, 1>(0));
        sum += detail::sum<float, float, 32>(hi * in3.select<32, 1>(32));
    }

    return sum;
}

// Vector-accumulator variant: FMA each chunk's products directly into `acc`
// (simd<float, 32>) instead of reducing to a scalar. Caller reduces once at
// the end of its block loop. Eliminates 8 detail::sum<32> reductions per
// block. Same pattern as T2 wins (commits ab1d7ca4 / c089789b).
static inline void q4k_block_dot_bf16in_accum(
    const uint8_t* scales_ptr,
    simd<uint8_t, 64> qs_a,
    simd<uint8_t, 64> qs_b,
    float d_val,
    float dmin_val,
    simd<float, 64> in0,
    simd<float, 64> in1,
    simd<float, 64> in2,
    simd<float, 64> in3,
    simd<float, 32>& acc)
{
    float sc[8], mn[8];
    decode_q4k_scales_inline(scales_ptr, sc, mn);

    {
        simd<uint8_t, 32> packed = qs_a.select<32, 1>(0);
        simd<float, 32> lo = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        simd<float, 32> hi = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
        lo = lo * (d_val * sc[0]) - dmin_val * mn[0];
        hi = hi * (d_val * sc[1]) - dmin_val * mn[1];
        acc += lo * in0.select<32, 1>(0);
        acc += hi * in0.select<32, 1>(32);
    }
    {
        simd<uint8_t, 32> packed = qs_a.select<32, 1>(32);
        simd<float, 32> lo = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        simd<float, 32> hi = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
        lo = lo * (d_val * sc[2]) - dmin_val * mn[2];
        hi = hi * (d_val * sc[3]) - dmin_val * mn[3];
        acc += lo * in1.select<32, 1>(0);
        acc += hi * in1.select<32, 1>(32);
    }
    {
        simd<uint8_t, 32> packed = qs_b.select<32, 1>(0);
        simd<float, 32> lo = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        simd<float, 32> hi = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
        lo = lo * (d_val * sc[4]) - dmin_val * mn[4];
        hi = hi * (d_val * sc[5]) - dmin_val * mn[5];
        acc += lo * in2.select<32, 1>(0);
        acc += hi * in2.select<32, 1>(32);
    }
    {
        simd<uint8_t, 32> packed = qs_b.select<32, 1>(32);
        simd<float, 32> lo = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        simd<float, 32> hi = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
        lo = lo * (d_val * sc[6]) - dmin_val * mn[6];
        hi = hi * (d_val * sc[7]) - dmin_val * mn[7];
        acc += lo * in3.select<32, 1>(0);
        acc += hi * in3.select<32, 1>(32);
    }
}

// Decode ONE Q4_K super-block's 256 weights into 8 dequantized simd<float,32>
// chunks, in the SAME layout/order the _accum helper consumes:
//   w0 <- chunk0 lo (qs_a[0:32]  nibble-lo, sc[0]/mn[0])  -> in0[0:32]
//   w1 <- chunk0 hi (qs_a[0:32]  nibble-hi, sc[1]/mn[1])  -> in0[32:64]
//   w2 <- chunk1 lo (qs_a[32:64] nibble-lo, sc[2]/mn[2])  -> in1[0:32]
//   w3 <- chunk1 hi (qs_a[32:64] nibble-hi, sc[3]/mn[3])  -> in1[32:64]
//   w4 <- chunk2 lo (qs_b[0:32]  nibble-lo, sc[4]/mn[4])  -> in2[0:32]
//   w5 <- chunk2 hi (qs_b[0:32]  nibble-hi, sc[5]/mn[5])  -> in2[32:64]
//   w6 <- chunk3 lo (qs_b[32:64] nibble-lo, sc[6]/mn[6])  -> in3[0:32]
//   w7 <- chunk3 hi (qs_b[32:64] nibble-hi, sc[7]/mn[7])  -> in3[32:64]
// BIT-IDENTICAL to `q4k_block_dot_bf16in_accum`'s dequant: the arithmetic and
// the per-lane ordering are copied line for line. Same role as
// `q5k_block_decode_bf16in` / `q6k_decode_pair` for their dtypes.
// Body-only form: takes sc[8]/mn[8] ALREADY decoded. Split out of
// `q4k_block_decode_bf16in` (which now just calls this after
// `decode_q4k_scales_inline`) so `q4k_block_accum_m_sc` /
// `submit_q4_k_soa_bf16in_m`'s batched-metadata path can feed
// it scales decoded from a VECTORIZED batched metadata load instead. Pure
// refactor — the arithmetic below is untouched, so both callers are
// bit-identical to the pre-refactor code.
static inline void q4k_block_decode_bf16in_sc(
    const float sc[8], const float mn[8],
    simd<uint8_t, 64> qs_a,
    simd<uint8_t, 64> qs_b,
    float d_val,
    float dmin_val,
    simd<float, 32>& w0, simd<float, 32>& w1,
    simd<float, 32>& w2, simd<float, 32>& w3,
    simd<float, 32>& w4, simd<float, 32>& w5,
    simd<float, 32>& w6, simd<float, 32>& w7)
{
    {
        simd<uint8_t, 32> packed = qs_a.select<32, 1>(0);
        w0 = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        w1 = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
        w0 = w0 * (d_val * sc[0]) - dmin_val * mn[0];
        w1 = w1 * (d_val * sc[1]) - dmin_val * mn[1];
    }
    {
        simd<uint8_t, 32> packed = qs_a.select<32, 1>(32);
        w2 = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        w3 = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
        w2 = w2 * (d_val * sc[2]) - dmin_val * mn[2];
        w3 = w3 * (d_val * sc[3]) - dmin_val * mn[3];
    }
    {
        simd<uint8_t, 32> packed = qs_b.select<32, 1>(0);
        w4 = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        w5 = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
        w4 = w4 * (d_val * sc[4]) - dmin_val * mn[4];
        w5 = w5 * (d_val * sc[5]) - dmin_val * mn[5];
    }
    {
        simd<uint8_t, 32> packed = qs_b.select<32, 1>(32);
        w6 = convert<float>(simd<int32_t, 32>(packed & 0x0F));
        w7 = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
        w6 = w6 * (d_val * sc[6]) - dmin_val * mn[6];
        w7 = w7 * (d_val * sc[7]) - dmin_val * mn[7];
    }
}

// Accumulate one block's pre-decoded weights against one activation row's
// 256 floats (in0..in3). FMA ordering identical to
// `q4k_block_dot_bf16in_accum`'s tail, so a caller keeping ONE persistent
// `simd<float,32>` accumulator per m and walking blocks in the seq=1 order
// produces BIT-IDENTICAL per-(row, m) results to m sequential seq=1 launches.
// Do NOT "optimize" this into a monolithic 256-wide `detail::sum(w*x)`: that
// changes the f32 summation order and silently flips near-tied argmaxes (the
// Q6_K spec-decode-vs-AR divergence bug — see `q6k_block_accum_decoded`).
static inline void q4k_block_decode_bf16in(
    const uint8_t* scales_ptr,
    simd<uint8_t, 64> qs_a,
    simd<uint8_t, 64> qs_b,
    float d_val,
    float dmin_val,
    simd<float, 32>& w0, simd<float, 32>& w1,
    simd<float, 32>& w2, simd<float, 32>& w3,
    simd<float, 32>& w4, simd<float, 32>& w5,
    simd<float, 32>& w6, simd<float, 32>& w7)
{
    float sc[8], mn[8];
    decode_q4k_scales_inline(scales_ptr, sc, mn);
    q4k_block_decode_bf16in_sc(sc, mn, qs_a, qs_b, d_val, dmin_val,
                               w0, w1, w2, w3, w4, w5, w6, w7);
}

// Vectorized decode of ONE Q4_K block's 12 packed 6-bit scale bytes, taken
// from a simd<uint8_t,12> slice of a BATCHED metadata block_load instead of 12
// scalar sub-dword global reads. BIT-IDENTICAL to
// `decode_q4k_scales_inline`: every sc[j]/mn[j] is an exactly-representable
// integer in [0,63] and the mask/shift/or expressions are transcribed field
// for field, so only WHERE the bytes come from changes. Same helper as
// `decode_q4k_scales_vec_hoist` in
// esimd_dequant_matvec_q4_k_soa_bf16in_m_hoist.cpp (whose bit-identity is
// already gated by tests/q4k_hoist_bit_identity_test.rs over 48 grid points).
static inline void decode_q4k_scales_vec(simd<uint8_t, 12> b12, float sc[8], float mn[8]) {
    simd<uint8_t, 4> s0_3  = b12.select<4, 1>(0);
    simd<uint8_t, 4> s4_7  = b12.select<4, 1>(4);
    simd<uint8_t, 4> s8_11 = b12.select<4, 1>(8);

    simd<uint8_t, 4> sc03 = s0_3 & (uint8_t)63;
    simd<uint8_t, 4> mn03 = s4_7 & (uint8_t)63;
    simd<uint8_t, 4> sc47 = (s8_11 & (uint8_t)0x0F) | simd<uint8_t, 4>((s0_3 >> 6) << 4);
    simd<uint8_t, 4> mn47 = (s8_11 >> 4)            | simd<uint8_t, 4>((s4_7 >> 6) << 4);

    simd<float, 4> sc03_f = convert<float>(simd<int32_t, 4>(sc03));
    simd<float, 4> mn03_f = convert<float>(simd<int32_t, 4>(mn03));
    simd<float, 4> sc47_f = convert<float>(simd<int32_t, 4>(sc47));
    simd<float, 4> mn47_f = convert<float>(simd<int32_t, 4>(mn47));

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        sc[j]     = sc03_f[j];
        mn[j]     = mn03_f[j];
        sc[j + 4] = sc47_f[j];
        mn[j + 4] = mn47_f[j];
    }
}

static inline void q4k_block_accum_decoded(
    simd<float, 32> w0, simd<float, 32> w1,
    simd<float, 32> w2, simd<float, 32> w3,
    simd<float, 32> w4, simd<float, 32> w5,
    simd<float, 32> w6, simd<float, 32> w7,
    simd<float, 64> in0,
    simd<float, 64> in1,
    simd<float, 64> in2,
    simd<float, 64> in3,
    simd<float, 32>& acc)
{
    acc += w0 * in0.select<32, 1>(0);
    acc += w1 * in0.select<32, 1>(32);
    acc += w2 * in1.select<32, 1>(0);
    acc += w3 * in1.select<32, 1>(32);
    acc += w4 * in2.select<32, 1>(0);
    acc += w5 * in2.select<32, 1>(32);
    acc += w6 * in3.select<32, 1>(0);
    acc += w7 * in3.select<32, 1>(32);
}

// Multi-M accumulate for ONE Q4_K super-block: decode the block ONCE, then fan
// it out over the M activation rows into M persistent per-lane accumulators.
//
// PARITY: `acc_v[j]` receives w0..w7 against x0..x3 in exactly the order
// `q4k_block_dot_bf16in_accum` applies them, so per-(row, m) output is
// BIT-IDENTICAL to m sequential seq=1 launches. Moving the decode outside the
// M loop does not touch any individual accumulator's FMA sequence.
//
// GRF / CONSTANT-TRIP (the two properties that make this faster than the
// previous shape — see the same note on `q6k_block_accum_m`):
//   * `M_SUB` is a COMPILE-TIME row count and this m loop has NO runtime
//     `break`, so it fully unrolls and `acc_v[j]` becomes named registers
//     instead of an indirectly-addressed array. The previous version used
//     `for (mi=0; mi<M_MAX; mi++) if (mi>=m) break;`, whose runtime trip count
//     defeated the unroll.
//   * only ONE block's 8 decoded chunks are live at a time, so the decoded
//     weight set costs 8 (not 8*BLOCKS_PER_ITER) `simd<float,32>` registers.
// Rows with `m_base + j >= m` are inert: the activation load is CLAMPED to a
// valid row so the loop stays branch-free and in-bounds, and the caller simply
// does not store those accumulators.
// `_sc` form: sc[8]/mn[8] arrive ALREADY decoded, so the caller may source
// them from a VECTORIZED batched metadata block_load instead of 12 scalar
// sub-dword global reads (the load-issue transform on
// `submit_q4_k_soa_bf16in_m` — see its LOAD ISSUE / BATCHED METADATA header).
// This holds the ONE copy of the FMA-order-critical activation fanout;
// `q4k_block_accum_m` below just decodes scales the scalar way and delegates
// here, so the two paths can never drift out of bit-identity.
template<int M_SUB>
static inline void q4k_block_accum_m_sc(
    const float sc[8], const float mn[8],
    simd<uint8_t, 64> qs_a,
    simd<uint8_t, 64> qs_b,
    float d_val,
    float dmin_val,
    const uint16_t* act_blk,   // &input[m_base * ncols + k_base + b * QK_K]
    int ncols, int n_valid,    // rows [0, n_valid) of this sub are real
    simd<float, 32> (&acc_v)[M_SUB])
{
    using sycl::ext::oneapi::bfloat16;
    simd<float, 32> w0, w1, w2, w3, w4, w5, w6, w7;
    q4k_block_decode_bf16in_sc(sc, mn, qs_a, qs_b, d_val, dmin_val,
                               w0, w1, w2, w3, w4, w5, w6, w7);

    #pragma unroll
    for (int j = 0; j < M_SUB; j++) {
        // Clamp instead of break: keeps the trip count compile-time constant.
        const int jr = (j < n_valid) ? j : 0;
        const bfloat16* ib = reinterpret_cast<const bfloat16*>(
            act_blk + (size_t)jr * ncols);
        simd<float, 64> x0 = block_load<bfloat16, 64>(ib + 0 * 64);
        simd<float, 64> x1 = block_load<bfloat16, 64>(ib + 1 * 64);
        simd<float, 64> x2 = block_load<bfloat16, 64>(ib + 2 * 64);
        simd<float, 64> x3 = block_load<bfloat16, 64>(ib + 3 * 64);
        q4k_block_accum_decoded(w0, w1, w2, w3, w4, w5, w6, w7,
                                x0, x1, x2, x3, acc_v[j]);
    }
}

template<int M_SUB>
static inline void q4k_block_accum_m(
    const uint8_t* scales_ptr,
    simd<uint8_t, 64> qs_a,
    simd<uint8_t, 64> qs_b,
    float d_val,
    float dmin_val,
    const uint16_t* act_blk,
    int ncols, int n_valid,
    simd<float, 32> (&acc_v)[M_SUB])
{
    float sc[8], mn[8];
    decode_q4k_scales_inline(scales_ptr, sc, mn);
    q4k_block_accum_m_sc<M_SUB>(sc, mn, qs_a, qs_b, d_val, dmin_val,
                                act_blk, ncols, n_valid, acc_v);
}

// CHUNK-PAIR form of `q4k_block_accum_m_sc` for `submit_q4_k_soa_bf16in_m`
// (see its CHUNK-PAIR ACTIVATION ISSUE header block). Walks the block in two
// 128-element halves: decode the half's 4 weight vectors, then per m row ONE
// 256 B `block_load<bfloat16,128>` of the matching activation (instead of two
// 128 B loads) and 4 FMAs into that row's accumulator slot
// `acc[j*32 .. j*32+32)` of ONE flat simd (not an array of simd).
// PARITY: per accumulator the FMA sequence is w0*in0[0:32], w1*in0[32:64],
// w2*in1[0:32], ..., w7*in3[32:64] — exactly `q4k_block_accum_decoded` — and
// the decode expressions are `q4k_block_decode_bf16in_sc`'s line for line, so
// per-(row, m) output stays BIT-IDENTICAL to m sequential seq=1 launches.
template<int M_SUB>
static inline __attribute__((always_inline)) void q4k_block_accum_m_pair(
    const float sc[8], const float mn[8],
    simd<uint8_t, 64> qs_a,
    simd<uint8_t, 64> qs_b,
    float d_val,
    float dmin_val,
    const uint16_t* act_blk,   // &input[m_base * ncols + k_base + b * QK_K]
    int ncols, int n_valid,    // rows [0, n_valid) of this sub are real
    simd<float, 32 * M_SUB>& acc)
{
    using sycl::ext::oneapi::bfloat16;
    #pragma unroll
    for (int p = 0; p < 2; p++) {
        // Half p = chunks 2p, 2p+1 = qs_{a|b}[0:32] and [32:64].
        simd<uint8_t, 64> q = (p == 0) ? qs_a : qs_b;
        simd<float, 32> w0, w1, w2, w3;
        {
            simd<uint8_t, 32> packed = q.select<32, 1>(0);
            w0 = convert<float>(simd<int32_t, 32>(packed & 0x0F));
            w1 = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
            w0 = w0 * (d_val * sc[4 * p + 0]) - dmin_val * mn[4 * p + 0];
            w1 = w1 * (d_val * sc[4 * p + 1]) - dmin_val * mn[4 * p + 1];
        }
        {
            simd<uint8_t, 32> packed = q.select<32, 1>(32);
            w2 = convert<float>(simd<int32_t, 32>(packed & 0x0F));
            w3 = convert<float>(simd<int32_t, 32>((packed >> 4) & 0x0F));
            w2 = w2 * (d_val * sc[4 * p + 2]) - dmin_val * mn[4 * p + 2];
            w3 = w3 * (d_val * sc[4 * p + 3]) - dmin_val * mn[4 * p + 3];
        }
        #pragma unroll
        for (int j = 0; j < M_SUB; j++) {
            // Clamp instead of break: keeps the trip count compile-time constant.
            const int jr = (j < n_valid) ? j : 0;
            const bfloat16* ib = reinterpret_cast<const bfloat16*>(
                act_blk + (size_t)jr * ncols) + p * 128;
            simd<float, 128> x = block_load<bfloat16, 128>(ib);
            auto a = acc.template select<32, 1>(j * 32);
            a += w0 * x.select<32, 1>(0);
            a += w1 * x.select<32, 1>(32);
            a += w2 * x.select<32, 1>(64);
            a += w3 * x.select<32, 1>(96);
        }
    }
}

// seq=1 template: bf16 input, {f32 or bf16} output, Q4_K SOA layout.
// OutputT: float (default, bf16in->f32out) or uint16_t (bf16io variant).
template<int ROWS, int VL, int K_SPLIT, typename OutputT = float>
static inline void submit_q4_k_soa_bf16in(
    sycl::queue& queue,
    const sycl::half* d_base,
    const sycl::half* dmin_base,
    const uint8_t*    scales_base,
    const uint8_t*    qs_base,
    const uint16_t*   input,
    OutputT*          output,
    int nrows, int ncols)
{
    static_assert(VL == 256 || VL == 512, "Q4_K bf16in seq=1 only supports VL=256 or VL=512");
    constexpr int BLOCKS_PER_ITER = VL / QK_K;
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;

    const int blocks_per_row = ncols / QK_K;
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

                // Persistent simd<float, 32> accumulator via _accum helper
                // (removes per-block reductions).
                simd<float, 32> acc = 0.0f;

                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / QK_K;

                            using sycl::ext::oneapi::bfloat16;

                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                const int blk = blk_base + b;
                                const uint8_t* sc_p  = scales_base + (size_t)n * blocks_per_row * 12  + blk * 12;
                                const uint8_t* qs_p  = qs_base     + (size_t)n * blocks_per_row * 128 + blk * 128;
                                float d_val    = (float)(d_base   [(size_t)n * blocks_per_row + blk]);
                                float dmin_val = (float)(dmin_base[(size_t)n * blocks_per_row + blk]);

                                simd<uint8_t, 64> qs_a = block_load<uint8_t, 64>(qs_p + 0);
                                simd<uint8_t, 64> qs_b = block_load<uint8_t, 64>(qs_p + 64);

                                const bfloat16* ib = reinterpret_cast<const bfloat16*>(
                                    input + k_base + b * QK_K);
                                simd<float, 64> x0 = block_load<bfloat16, 64>(ib + 0 * 64);
                                simd<float, 64> x1 = block_load<bfloat16, 64>(ib + 1 * 64);
                                simd<float, 64> x2 = block_load<bfloat16, 64>(ib + 2 * 64);
                                simd<float, 64> x3 = block_load<bfloat16, 64>(ib + 3 * 64);

                                q4k_block_dot_bf16in_accum(
                                    sc_p, qs_a, qs_b, d_val, dmin_val,
                                    x0, x1, x2, x3, acc);
                            }
                        }
                    }
                }

                float partial_sum = detail::sum<float, float, 32>(acc);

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
                            output[n] = result;
                        }
                    }
                }
            });
    });
}

// Public FFI: Q4_K SOA bf16-in -> f32-out.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_k_soa_bf16in(
    const void* d_base,
    const void* dmin_base,
    const void* scales_base,
    const void* qs_base,
    const uint16_t* input,
    float* output,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const sycl::half* d    = (const sycl::half*)d_base;
        const sycl::half* dmin = (const sycl::half*)dmin_base;
        const uint8_t*    sc   = (const uint8_t*)scales_base;
        const uint8_t*    qs   = (const uint8_t*)qs_base;

        if (ncols >= 4096 && (ncols % 2048) == 0) {
            submit_q4_k_soa_bf16in<4, 512, 4>(queue, d, dmin, sc, qs, input, output, nrows, ncols);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_q4_k_soa_bf16in<4, 512, 2>(queue, d, dmin, sc, qs, input, output, nrows, ncols);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_q4_k_soa_bf16in<4, 512, 1>(queue, d, dmin, sc, qs, input, output, nrows, ncols);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_q4_k_soa_bf16in<4, 256, 1>(queue, d, dmin, sc, qs, input, output, nrows, ncols);
        } else {
            std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16in: unsupported ncols=%d\n", ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16in error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16in error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16in unknown foreign exception\n");
        return -3;
    }
}

// Public FFI: Q4_K SOA bf16-in -> bf16-out (bf16io variant).
// Eliminates the separate f32_to_bf16_copy launch after the Q4_K GEMV in the
// GDN bf16 decode path. Internal compute is f32; only the final store rounds
// to bf16.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_k_soa_bf16io(
    const void* d_base,
    const void* dmin_base,
    const void* scales_base,
    const void* qs_base,
    const uint16_t* input,
    uint16_t* output,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const sycl::half* d    = (const sycl::half*)d_base;
        const sycl::half* dmin = (const sycl::half*)dmin_base;
        const uint8_t*    sc   = (const uint8_t*)scales_base;
        const uint8_t*    qs   = (const uint8_t*)qs_base;

        if (ncols >= 4096 && (ncols % 2048) == 0) {
            submit_q4_k_soa_bf16in<4, 512, 4, uint16_t>(queue, d, dmin, sc, qs, input, output, nrows, ncols);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_q4_k_soa_bf16in<4, 512, 2, uint16_t>(queue, d, dmin, sc, qs, input, output, nrows, ncols);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_q4_k_soa_bf16in<4, 512, 1, uint16_t>(queue, d, dmin, sc, qs, input, output, nrows, ncols);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_q4_k_soa_bf16in<4, 256, 1, uint16_t>(queue, d, dmin, sc, qs, input, output, nrows, ncols);
        } else {
            std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16io: unsupported ncols=%d\n", ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16io error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16io error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16io unknown foreign exception\n");
        return -3;
    }
}

// seq=1 template: f32 input, f32 output, Q4_K SOA layout (M=1 GEMV).
// Clone of submit_q4_k_soa_bf16in<...,float> with the ONLY compute change
// being the input load (bf16 -> f32) and no bf16-output branch (design doc
// qwen36-pruned-v2-q4k-shexp-esimd-fallback-2026-07-22.md (removed)).
template<int ROWS, int VL, int K_SPLIT>
static inline void submit_q4_k_soa_f32in(
    sycl::queue& queue,
    const sycl::half* d_base,
    const sycl::half* dmin_base,
    const uint8_t*    scales_base,
    const uint8_t*    qs_base,
    const float*      input,
    float*            output,
    int nrows, int ncols)
{
    static_assert(VL == 256 || VL == 512, "Q4_K f32in seq=1 only supports VL=256 or VL=512");
    constexpr int BLOCKS_PER_ITER = VL / QK_K;

    const int blocks_per_row = ncols / QK_K;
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

                // Persistent simd<float, 32> accumulator via _accum helper
                // (removes per-block reductions).
                simd<float, 32> acc = 0.0f;

                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / QK_K;

                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                const int blk = blk_base + b;
                                const uint8_t* sc_p  = scales_base + (size_t)n * blocks_per_row * 12  + blk * 12;
                                const uint8_t* qs_p  = qs_base     + (size_t)n * blocks_per_row * 128 + blk * 128;
                                float d_val    = (float)(d_base   [(size_t)n * blocks_per_row + blk]);
                                float dmin_val = (float)(dmin_base[(size_t)n * blocks_per_row + blk]);

                                simd<uint8_t, 64> qs_a = block_load<uint8_t, 64>(qs_p + 0);
                                simd<uint8_t, 64> qs_b = block_load<uint8_t, 64>(qs_p + 64);

                                const float* ib = input + k_base + b * QK_K;
                                simd<float, 64> x0 = block_load<float, 64>(ib + 0 * 64);
                                simd<float, 64> x1 = block_load<float, 64>(ib + 1 * 64);
                                simd<float, 64> x2 = block_load<float, 64>(ib + 2 * 64);
                                simd<float, 64> x3 = block_load<float, 64>(ib + 3 * 64);

                                q4k_block_dot_bf16in_accum(
                                    sc_p, qs_a, qs_b, d_val, dmin_val,
                                    x0, x1, x2, x3, acc);
                            }
                        }
                    }
                }

                float partial_sum = detail::sum<float, float, 32>(acc);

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
                        output[n] = result;
                    }
                }
            });
    });
}

// Public FFI: Q4_K SOA f32-in -> f32-out (M=1 GEMV). Replaces the scalar
// laiath_dequant_matvec_q4_k_soa_aosparity in laiath_moe_fused_int4's Q4_K
// shexp f32 fallback (shexp_dtype==12, use_bf16==false).
// Design doc: qwen36-pruned-v2-q4k-shexp-esimd-fallback-2026-07-22.md (removed)
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_k_soa_aosparity(
    const void* d_base,
    const void* dmin_base,
    const void* scales_base,
    const void* qs_base,
    const float* input,
    float*       output,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const sycl::half* d    = (const sycl::half*)d_base;
        const sycl::half* dmin = (const sycl::half*)dmin_base;
        const uint8_t*    sc   = (const uint8_t*)scales_base;
        const uint8_t*    qs   = (const uint8_t*)qs_base;

        if (ncols >= 4096 && (ncols % 2048) == 0) {
            submit_q4_k_soa_f32in<4, 512, 4>(queue, d, dmin, sc, qs, input, output, nrows, ncols);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_q4_k_soa_f32in<4, 512, 2>(queue, d, dmin, sc, qs, input, output, nrows, ncols);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_q4_k_soa_f32in<4, 512, 1>(queue, d, dmin, sc, qs, input, output, nrows, ncols);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_q4_k_soa_f32in<4, 256, 1>(queue, d, dmin, sc, qs, input, output, nrows, ncols);
        } else {
            std::fprintf(stderr, "[LAIATH] q4_k_soa_aosparity: unsupported ncols=%d\n", ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_aosparity error: %s\n", e.what());
        return -1;
    }
}

// ============================================================================
// Q4_K SOA f32-in GEMV fast path for the scalar entry
// laiath_dequant_matvec_q4_k_soa_aosparity (dequant_matvec.cpp).
//
// One hardware thread per row, simd<float,16> accumulator: lane i owns the
// same columns as sub-group lane i of kernel_dequant_matvec_q4_k_soa, in the
// same order (block -> chunk -> half -> lo term, hi term), then a fixed tree
// reduce (8,4,2,1). No atomics and no cross-thread combine, so the result is
// run-to-run deterministic. It is not bit-identical to the scalar kernel
// (icpx reassociates/contracts the scalar loop; ~90% of rows bit-equal,
// max |diff| ~3e-5 on random data). Weights are read with 64 B block loads
// and the activation once per block per row.
// Gated to measured shapes only; every other shape
// keeps the scalar kernel.
// ============================================================================
// Row body shared by submit_q4k_soa_m1_rows (one tensor) and
// laiath_dequant_matvec_q4_k_soa_m1_seg (up to 4 tensors in one launch).
// Returns the dot product of weight row `n` with `input`. Force-inlined so
// both kernels compile the same instruction sequence for a row.
template<int BPR>
__attribute__((always_inline)) inline float q4k_soa_m1_row(
    const sycl::half* d_base, const sycl::half* dmin_base,
    const uint8_t* sc_base, const uint8_t* qs_base,
    const float* input, int n)
{
    static_assert(BPR == 2 || BPR == 8 || BPR == 16,
                  "q4k m1 row body: BPR must be 2, 8 or 16 (ncols 512/2048/4096)");
                simd<float, 16> acc = 0.0f;
                #pragma unroll
                for (int b = 0; b < BPR; ++b) {
                    const size_t bi = (size_t)n * BPR + b;
                    const float d    = (float)d_base[bi];
                    const float dmin = (float)dmin_base[bi];
                    // 12 scale bytes as 3 dwords (sc_base 4 B aligned, checked by the gate).
                    simd<uint32_t, 3> s32 = block_load<uint32_t, 3>(
                        (const uint32_t*)(sc_base + bi * 12));
                    simd<uint8_t, 12> s = s32.template bit_cast_view<uint8_t>();
                    simd<uint8_t, 4> s0 = s.template select<4, 1>(0);
                    simd<uint8_t, 4> s4 = s.template select<4, 1>(4);
                    simd<uint8_t, 4> s8 = s.template select<4, 1>(8);
                    simd<uint8_t, 8> sc8, mn8;
                    sc8.template select<4, 1>(0) = s0 & (uint8_t)63;
                    mn8.template select<4, 1>(0) = s4 & (uint8_t)63;
                    sc8.template select<4, 1>(4) = (s8 & (uint8_t)0x0F) | ((s0 >> 6) << 4);
                    mn8.template select<4, 1>(4) = (s8 >> 4) | ((s4 >> 6) << 4);
                    simd<float, 8> scf = sc8, mnf = mn8;
                    simd<float, 8> dsc = d * scf, dmn = dmin * mnf;

                    simd<uint8_t, 128> q;
                    const uint8_t* qp = qs_base + bi * 128;
                    q.template select<64, 1>(0)  = block_load<uint8_t, 64>(qp);
                    q.template select<64, 1>(64) = block_load<uint8_t, 64>(qp + 64);
                    simd<float, 256> yb;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k)
                        yb.template select<64, 1>(k * 64) =
                            block_load<float, 64>(input + b * QK_K + k * 64);

                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        #pragma unroll
                        for (int hh = 0; hh < 2; ++hh) {
                            simd<uint8_t, 16> by = q.template select<16, 1>(c * 32 + hh * 16);
                            simd<float, 16> lo = by & (uint8_t)0x0F;
                            simd<float, 16> hi = by >> 4;
                            simd<float, 16> wlo = (float)dsc[2 * c] * lo - (float)dmn[2 * c];
                            simd<float, 16> whi = (float)dsc[2 * c + 1] * hi - (float)dmn[2 * c + 1];
                            acc += wlo * yb.template select<16, 1>((2 * c) * 32 + hh * 16);
                            acc += whi * yb.template select<16, 1>((2 * c + 1) * 32 + hh * 16);
                        }
                    }
                }
                simd<float, 8> s8 = acc.template select<8, 1>(0) + acc.template select<8, 1>(8);
                simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
                simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
                return s2[0] + s2[1];
}

template<int BPR>
static void submit_q4k_soa_m1_rows(
    sycl::queue& queue,
    const sycl::half* d_base, const sycl::half* dmin_base,
    const uint8_t* sc_base, const uint8_t* qs_base,
    const float* input, float* output, int nrows)
{
    // Only the block counts that were measured are instantiated.
    static_assert(BPR == 2 || BPR == 8 || BPR == 16,
                  "q4k m1 fast path: BPR must be 2, 8 or 16 (ncols 512/2048/4096)");
    constexpr int WG = 16;
    const int global = (nrows + WG - 1) / WG * WG;
    queue.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(global, WG),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int n = (int)it.get_global_id(0);
                if (n >= nrows) return;   // tail threads of the last group
                output[n] = q4k_soa_m1_row<BPR>(d_base, dmin_base, sc_base, qs_base, input, n);
            });
    });
}

// ---- kernel_optimizer node 1 (cpm5_2b_p02_q4k_gemv_r2): ESIMD Q4_K SOA m=1 GEMV, RPT rows x K-split,
// fixed-order SLM reduce (deterministic). Serves MiniCPM5 decode shapes 6144x2048, 2048x2048, 2048x6144.
namespace q4kk {

constexpr int QK_K = 256;  // == file-scope QK_K

// BPR super-blocks per row, KS k-slices per row, RPT rows per thread, RG row-groups per WG.
// WG = RG*KS threads. Each thread: RPT rows x (BPR/KS) blocks.
template<int BPR, int KS, int RPT, int RG>
struct Cfg {
    static_assert(BPR % KS == 0, "BPR must divide by KS");
    static constexpr int BPT = BPR / KS;
    static constexpr int WG = RG * KS;
    static constexpr int ROWS_PER_WG = RG * RPT;
    static constexpr int SLM_BYTES = RG * KS * RPT * 4;
};

// WP-R6-Q4K row body v2 (EXACT vs the HEAD body v1, git f959fd58b/fbd703e97): same KS, tree, per-block FMA order and operand values
// (-O2 -fno-associative-math -fno-reciprocal-math -ffp-contract=off, build.rs:70); only the load schedule changes. Every d/dmin (one
// masked 16-bit gather) and sc (12 B record) of the thread's RPT x BPT blocks and the qs (128 B block_load) of the first PF blocks
// are issued before the first FMA; block bb+PF qs and input block bb+1 are loaded before block bb is consumed (PF >= BPT: all qs
// up front). PF is per-shape (measured, E3 sweep): bytes in flight vs register pressure.
// OWN_SLM_INIT: the body declares its own SLM (slm_init at the top of the one-tensor kernel). A multi-tensor launch
// that reaches this body only on some work-groups passes false and calls slm_init once at its kernel entry.
template<int BPR, int KS, int RPT, int RG, int PF = 99, bool OWN_SLM_INIT = true>
__attribute__((always_inline)) inline void
q4k_gemv_ks(const sycl::half* d_base, const sycl::half* dmin_base,
               const uint8_t* sc_base, const uint8_t* qs_base,
               const float* input, float* output, sycl::nd_item<1> it, int grp_off = 0)
{
    using C = Cfg<BPR, KS, RPT, RG>;
    constexpr int BPT = C::BPT;
    constexpr int NM = RPT * BPT;
    constexpr int NP = NM <= 8 ? 8 : (NM <= 16 ? 16 : 32);
    if constexpr (KS > 1 && OWN_SLM_INIT) slm_init<C::SLM_BYTES>();

    const int lid = (int)it.get_local_id(0);
    // grp_off: first work-group of this tensor inside a multi-tensor launch (QKV seg entry); 0 for the one-tensor launch.
    const int grp = (int)it.get_group(0) - grp_off;
    const int rg  = lid / KS;
    const int kid = lid % KS;
    const int row0 = (grp * RG + rg) * RPT;
    const int b0 = kid * C::BPT;

    // ---- all meta + weight loads first (index m = r * BPT + bb)
    simd<uint32_t, NP> lane(0, 1);
    simd<uint32_t, NP> lr = lane / BPT;
    simd<uint32_t, NP> lb = lane % BPT;
    simd_mask<NP> lm = lane < (uint32_t)NM;
    simd<uint32_t, NP> bidx = ((uint32_t)row0 + lr) * (uint32_t)BPR + (uint32_t)b0 + lb;
    simd<uint32_t, NP> boff = bidx * 2u;
    simd<uint16_t, NP> d16 = gather<uint16_t, NP>((const uint16_t*)d_base, boff, lm);
    simd<uint16_t, NP> m16 = gather<uint16_t, NP>((const uint16_t*)dmin_base, boff, lm);

    simd<uint32_t, 3 * NM> s32all;
    simd<uint32_t, 32 * NM> qw;
    #pragma unroll
    for (int r = 0; r < RPT; ++r) {
        #pragma unroll
        for (int bb = 0; bb < BPT; ++bb) {
            const size_t bi = (size_t)(row0 + r) * BPR + (b0 + bb);
            s32all.template select<3, 1>((r * BPT + bb) * 3) = block_load<uint32_t, 3>((const uint32_t*)(sc_base + bi * 12));
        }
    }
    auto load_qs = [&](int bb) __attribute__((always_inline)) {
        #pragma unroll
        for (int r = 0; r < RPT; ++r) {
            const size_t bi = (size_t)(row0 + r) * BPR + (b0 + bb);
            qw.template select<32, 1>((r * BPT + bb) * 32) = block_load<uint32_t, 32>((const uint32_t*)(qs_base + bi * 128));
        }
    };
    #pragma unroll
    for (int bb = 0; bb < (PF < BPT ? PF : BPT); ++bb) load_qs(bb);
    simd<sycl::half, NP> dh = d16.template bit_cast_view<sycl::half>();
    simd<sycl::half, NP> mh = m16.template bit_cast_view<sycl::half>();
    simd<float, NP> df = dh;
    simd<float, NP> mf = mh;

    simd<float, 256> yb;
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        yb.template select<64, 1>(k * 64) = block_load<float, 64>(input + b0 * QK_K + k * 64);

    simd<float, RPT * 16> acc = 0.0f;

    #pragma unroll
    for (int bb = 0; bb < BPT; ++bb) {
        simd<float, 256> ycur = yb;
        if constexpr (PF < BPT) { if (bb + PF < BPT) load_qs(bb + PF); }
        if (bb + 1 < BPT) {
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                yb.template select<64, 1>(k * 64) = block_load<float, 64>(input + (b0 + bb + 1) * QK_K + k * 64);
        }
        #pragma unroll
        for (int r = 0; r < RPT; ++r) {
            const int mi = r * BPT + bb;
            simd<uint32_t, 3> s3 = s32all.template select<3, 1>(mi * 3);
            simd<uint8_t, 12> s = s3.template bit_cast_view<uint8_t>();
            simd<uint8_t, 4> s0 = s.template select<4, 1>(0);
            simd<uint8_t, 4> s4 = s.template select<4, 1>(4);
            simd<uint8_t, 4> s8 = s.template select<4, 1>(8);
            simd<uint8_t, 8> sc8, mn8;
            sc8.template select<4, 1>(0) = s0 & (uint8_t)63;
            mn8.template select<4, 1>(0) = s4 & (uint8_t)63;
            sc8.template select<4, 1>(4) = (s8 & (uint8_t)0x0F) | ((s0 >> 6) << 4);
            mn8.template select<4, 1>(4) = (s8 >> 4) | ((s4 >> 6) << 4);
            simd<float, 8> scf = sc8, mnf = mn8;
            const float d = df[mi];
            const float dmin = mf[mi];
            simd<float, 8> dsc = d * scf, dmn = dmin * mnf;

            simd<uint8_t, 128> q = qw.template select<32, 1>(mi * 32).template bit_cast_view<uint8_t>();

            auto a = acc.template select<16, 1>(r * 16);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    simd<uint8_t, 16> by = q.template select<16, 1>(c * 32 + hh * 16);
                    simd<float, 16> lo = by & (uint8_t)0x0F;
                    simd<float, 16> hi = by >> 4;
                    simd<float, 16> wlo = (float)dsc[2 * c] * lo - (float)dmn[2 * c];
                    simd<float, 16> whi = (float)dsc[2 * c + 1] * hi - (float)dmn[2 * c + 1];
                    a += wlo * ycur.template select<16, 1>((2 * c) * 32 + hh * 16);
                    a += whi * ycur.template select<16, 1>((2 * c + 1) * 32 + hh * 16);
                }
            }
        }
    }

    // per-row fixed tree reduce 16 -> 1 (identical to v1)
    simd<float, RPT> part;
    #pragma unroll
    for (int r = 0; r < RPT; ++r) {
        simd<float, 16> a = acc.template select<16, 1>(r * 16);
        simd<float, 8> s8 = a.template select<8, 1>(0) + a.template select<8, 1>(8);
        simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
        simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
        part[r] = s2[0] + s2[1];
    }

    if constexpr (KS == 1) {
        #pragma unroll
        for (int r = 0; r < RPT; ++r) output[row0 + r] = part[r];
    } else {
        // Slot offsets are multiples of RPT * 4 B (8 B at RPT = 2), below the 16 B default slm_block_load assumes.
        constexpr auto slot_al = properties{alignment<RPT * 4>};
        slm_block_store<float, RPT>((uint32_t)((rg * KS + kid) * RPT * 4), part, slot_al);
        barrier();
        if (kid == 0) {
            simd<float, RPT> tot = slm_block_load<float, RPT>((uint32_t)((rg * KS) * RPT * 4), slot_al);
            #pragma unroll
            for (int k = 1; k < KS; ++k)
                tot += slm_block_load<float, RPT>((uint32_t)((rg * KS + k) * RPT * 4), slot_al);
            #pragma unroll
            for (int r = 0; r < RPT; ++r) output[row0 + r] = tot[r];
        }
    }
}

template<int BPR, int KS, int RPT, int RG, int PF = 99>
static void submit(sycl::queue& q, const sycl::half* d, const sycl::half* dmin,
                      const uint8_t* sc, const uint8_t* qs, const float* in, float* out, int nrows)
{
    using C = Cfg<BPR, KS, RPT, RG>;
    const int groups = nrows / C::ROWS_PER_WG;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)groups * C::WG, C::WG),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                q4k_gemv_ks<BPR, KS, RPT, RG, PF>(d, dmin, sc, qs, in, out, it);
            });
    });
}

// WP-R6-Q4K: the 5th macro field is PF (qs blocks in flight ahead, body v2); KS/RPT/RG are unchanged from r5 G4, so the output
// is bit-identical to the v1 body (FIXTURE_EQ against tests/fixtures/r6_base/q4k_*.f32).
// WP-R5-G4 (B65, experiments/r5-E-e2_gemv.log us_cold, floor 2.4 us): the per-shape best of the E2 sweep. All three are K-split
// changes (REORDER: the SLM partial-sum count and tree change); the old base configs were 8,4,4,4 / 8,8,4,2 / 24,8,4,2.
//   6144x2048 24.18 -> 21.39 us (KS2 RPT2 RG1). Alternative: KS4 RPT4 RG1 22.77 us is bit-equal to the old config (EXACT, -5.8%);
//     not taken because KS2 is a further 1.4 us (-6%) better and the REORDER bound is checked by the ULT oracle.
//   2048x2048 10.69 -> 8.78 us (KS2 RPT4 RG2). Alternative: KS8 RPT4 RG1 10.35 us (EXACT, -3.2%).
//   2048x6144 26.00 -> 22.78 us (KS4 RPT2 RG1). Alternative: KS8 RPT4 RG1 25.24 us (EXACT, -2.9%).
#ifndef Q4K_CFG_6144_2048
#define Q4K_CFG_6144_2048 8, 2, 2, 1, 1
#endif
#ifndef Q4K_CFG_2048_2048
#define Q4K_CFG_2048_2048 8, 2, 4, 2, 1
#endif
#ifndef Q4K_CFG_2048_6144
#define Q4K_CFG_2048_6144 24, 4, 2, 1, 2
#endif

// One FAST_DISPATCH line per shape (first call), existing diagnostics style (stderr).
static void dispatch_note(int slot, int nrows, int ncols, const char* cfg) {
    static std::atomic<int> seen[3];
    if (seen[slot].exchange(1) == 0)
        std::fprintf(stderr, "FAST_DISPATCH q4k_soa_m1 nrows=%d ncols=%d cfg=%s body=v2\n", nrows, ncols, cfg);
}
#define Q4K_STR2(...) #__VA_ARGS__
#define Q4K_STR(...) Q4K_STR2(__VA_ARGS__)

// Returns false when the shape/alignment is not served (caller keeps its scalar fallback).
static bool launch(sycl::queue& q, const sycl::half* d, const sycl::half* dmin, const uint8_t* sc,
                   const uint8_t* qs, const float* in, float* out, int nrows, int ncols)
{
    if (((uintptr_t)sc & 3u) != 0 || ((uintptr_t)qs & 15u) != 0 || ((uintptr_t)in & 15u) != 0) return false;
    if (nrows == 6144 && ncols == 2048) { dispatch_note(0, 6144, 2048, Q4K_STR(Q4K_CFG_6144_2048)); submit<Q4K_CFG_6144_2048>(q, d, dmin, sc, qs, in, out, nrows); return true; }
    if (nrows == 2048 && ncols == 2048) { dispatch_note(1, 2048, 2048, Q4K_STR(Q4K_CFG_2048_2048)); submit<Q4K_CFG_2048_2048>(q, d, dmin, sc, qs, in, out, nrows); return true; }
    if (nrows == 2048 && ncols == 6144) { dispatch_note(2, 2048, 6144, Q4K_STR(Q4K_CFG_2048_6144)); submit<Q4K_CFG_2048_6144>(q, d, dmin, sc, qs, in, out, nrows); return true; }
    return false;
}

} // namespace q4kk

// Not exported. Returns true when the shape/alignment is gated and the fast
// kernel was submitted; false means the caller must run the scalar kernel.
bool laiath_q4k_soa_m1_fast_try(
    sycl::queue& queue,
    const sycl::half* d, const sycl::half* dmin, const uint8_t* sc, const uint8_t* qs,
    const float* input, float* output, int nrows, int ncols)
{
    // kernel_optimizer node 1: 6144x2048, 2048x2048, 2048x6144 (q4kk::launch checks alignment).
    if (q4kk::launch(queue, d, dmin, sc, qs, input, output, nrows, ncols)) return true;
    const bool shape_ok =
        (nrows == 4096 && ncols == 2048) || (nrows == 2048 && ncols == 4096) ||
        (nrows == 2048 && ncols == 512)  || (nrows == 512  && ncols == 2048) ||
        (nrows == 256  && ncols == 2048) ||
        // MiniCPM5 shexp gate+up merged as [512 gate; 512 up] rows (WP-DK1K).
        // Rows are independent, so this equals two (512, 2048) launches bit
        // for bit. (8192, 2048) is deliberately NOT gated: it would move
        // other tensors off the scalar kernel.
        (nrows == 1024 && ncols == 2048);
    if (!shape_ok) return false;
    if (((uintptr_t)sc & 3u) != 0 || ((uintptr_t)qs & 15u) != 0 || ((uintptr_t)input & 15u) != 0)
        return false;
    switch (ncols / QK_K) {
        case 2:  submit_q4k_soa_m1_rows<2>(queue, d, dmin, sc, qs, input, output, nrows);  return true;
        case 8:  submit_q4k_soa_m1_rows<8>(queue, d, dmin, sc, qs, input, output, nrows);  return true;
        case 16: submit_q4k_soa_m1_rows<16>(queue, d, dmin, sc, qs, input, output, nrows); return true;
        default: return false;
    }
}

// ============================================================================
// Muse-Glimmer Q4_K lm_head decode entry (m = 1, output.weight 202048 x 6656, SoA planes). New symbol only: the
// q4kk body above and laiath_dequant_matvec_q4_k_soa_aosparity (which keeps the scalar kernel for this shape) are
// unchanged.
//
// Config (perf session round 6, B70 sweep over KS {1,2,13} x RPT {1,2,4} x RG {1,2,4,8} x PF {1,2,4} on the real
// GGUF output.weight, two cold 756.5 MB copies, device-span median of 60 launches):
// q4kk::q4k_gemv_ks<BPR 26, KS 2, RPT 2, RG 2, PF 1>: a 4-thread work-group serves 4 rows (2 row-groups x 2 rows per
// thread), each thread one 13-block K half of its 2 rows; the two partials per row are summed by k-slice 0 in k
// order through a 32-byte SLM slot array after one barrier. 1264.5 us = 598 GB/s, against 3145 us (traced) for the
// scalar aosparity kernel. 202048 = 4 x 50512, so every row is in a full work-group (q4kk::submit has no row tail).
// NM = RPT x BPT = 26 <= 32: the body gathers d / dmin into one 32-lane vector, so a config with NM > 32 (for
// example KS 2 RPT 4, NM 52) reads lanes it never loaded; the static_assert below keeps this entry inside it.
//
// NUMERICS: REORDER. Every row over the full K range, f32 accumulate, fixed reduction order (no atomics), so reruns
// are byte-identical; the K split changes the summation order relative to the scalar kernel (measured on 10 real
// final-norm hiddens: max_abs vs an f64 oracle 3.2e-5, scalar kernel 3.9e-5; greedy argmax equal on all 10).
//
// Returns -1 before any launch (output untouched) unless nrows == 202048 and ncols == 6656, every pointer is
// non-null, sc and output are 4-byte aligned and qs and input 16-byte aligned (the caller then runs its existing
// path); -2..-4 on an exception.
// ============================================================================
namespace mg_lm_head {
constexpr int NROWS = 202048;
constexpr int NCOLS = 6656;
constexpr int BPR = NCOLS / QK_K;  // 26 super-blocks per row
constexpr int KS = 2, RPT = 2, RG = 2, PF = 1;
using C = q4kk::Cfg<BPR, KS, RPT, RG>;
static_assert(NCOLS % QK_K == 0, "lm_head ncols must be whole super-blocks");
static_assert(NROWS % C::ROWS_PER_WG == 0, "q4kk::submit has no row tail: ROWS_PER_WG must divide nrows");
static_assert(RPT * C::BPT <= 32, "q4k_gemv_ks gathers d / dmin into 32 lanes: RPT * BPT must be <= 32");
}  // namespace mg_lm_head

extern "C" LAIATH_API
int laiath_muse_glimmer_q4k_lm_head_m1_soa(
    const void* d_base,         // fp16 [nrows * 26]
    const void* dmin_base,      // fp16 [nrows * 26]
    const void* scales_base,    // u8   [nrows * 26 * 12]
    const void* qs_base,        // u8   [nrows * 26 * 128]
    const float* input,         // f32  [6656]
    float*       output,        // f32  [nrows]
    int nrows, int ncols)
{
    if (nrows != mg_lm_head::NROWS || ncols != mg_lm_head::NCOLS) return -1;
    if (!d_base || !dmin_base || !scales_base || !qs_base || !input || !output) return -1;
    if ((reinterpret_cast<uintptr_t>(scales_base) & 3u) != 0 || (reinterpret_cast<uintptr_t>(output) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(qs_base) & 15u) != 0 || (reinterpret_cast<uintptr_t>(input) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(d_base) & 1u) != 0 || (reinterpret_cast<uintptr_t>(dmin_base) & 1u) != 0)
        return -1;
    try {
        auto& queue = get_queue();
        q4kk::submit<mg_lm_head::BPR, mg_lm_head::KS, mg_lm_head::RPT, mg_lm_head::RG, mg_lm_head::PF>(
            queue, (const sycl::half*)d_base, (const sycl::half*)dmin_base, (const uint8_t*)scales_base,
            (const uint8_t*)qs_base, input, output, nrows);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] muse_glimmer_q4k_lm_head_m1_soa error: %s\n", e.what());
        return -2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] muse_glimmer_q4k_lm_head_m1_soa error: %s\n", e.what());
        return -3;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] muse_glimmer_q4k_lm_head_m1_soa unknown foreign exception\n");
        return -4;
    }
}

// ============================================================================
// Muse-Glimmer IQ3_XXS decode GEMVs (m = 1, f32 x in, f32 y out, IQ3_XXS weight [nrows, ncols / 256, 98] read in
// place exactly as GGUF stores it). New symbols only: laiath_dequant_matvec_iq3_xxs and its iq3xxs_rr_esimd body
// (dequant_matvec_iq.cpp) are unchanged and still serve every other shape.
//
// Work split (same decode arithmetic as iq3xxs_rr_esimd::Iq3XxsRrKernel<1, 16>): a work-group of KT = ncols / 512
// threads owns RPW consecutive rows of one weight; thread t owns block pair t (196 B) of every row and its 512-column
// x slice. KT, RPW, the rows per weight NR and the row pitch are compile-time constants (every address and SLM offset
// folds to an immediate, no row clamp: RPW divides NR), the RPW-row pass is one unrolled loop with a two-slot load
// ring and one barrier, and the KT per-thread partials of each row are summed by thread 0 in thread order 0..KT-1.
// One launch covers one weight or two weights of the same shape that read the same x: work-groups [0, NR / RPW) take
// weight 0, work-groups [NR / RPW, 2 NR / RPW) take weight 1.
//
// NUMERICS: REORDER. Every row over the full K range, f32 accumulate, fixed per-row summation order that depends
// only on (nrows, ncols), no atomics, so reruns are byte-identical; not bit-identical to the shared entry. A row's
// result does not depend on the weight slot it is computed in.
// ============================================================================
namespace mg_iq3xxs_dec {
// IQ3_XXS grid, verbatim copy of IQ_IQ3XXS_GRID in dequant_matvec_iq.cpp (ggml iq3xxs_grid).
constexpr uint32_t GRID[256] = {
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u,
};

constexpr uint32_t SLM_GRID = 0;      // f32 grid: 256 entries x 4 floats
constexpr uint32_t SLM_PART = 4096;   // per-thread row partials start after the grid
constexpr int DEPTH = 2;              // row slots in flight per thread

// Expands grid quarter C (entries 64 C .. 64 C + 63) into SLM as 4 floats per entry.
template <int C>
ESIMD_INLINE void fill_grid() {
    simd<uint32_t, 64> g;
#pragma unroll
    for (int j = 0; j < 64; ++j) g[j] = GRID[C * 64 + j];
    simd<float, 256> o;
#pragma unroll
    for (int k = 0; k < 4; ++k) o.template select<64, 4>(k) = convert<float>((g >> (8 * k)) & 0xffu);
#pragma unroll
    for (int q = 0; q < 4; ++q)
        slm_block_store<float, 64>(SLM_GRID + C * 1024 + q * 256, o.template select<64, 1>(64 * q));
}

struct Consts {
    simd<uint32_t, 64> hs;   // 28 - 4 * (lane & 1): moves nibble h of the sign byte to bits 28..31
    simd<uint32_t, 32> sh;   // 7 * (j & 3): shift of the j-th 7-bit sign index in its aux word
};

// One 98 B block: D = dword view of the loaded data, OB = u16 index of d inside D.
template <int OB>
ESIMD_INLINE void blk(simd<float, 64>& acc, simd<uint32_t, 32>& D, simd<float, 512>& xr, int boff, const Consts& c) {
    simd<uint16_t, 64> S = D.template bit_cast_view<uint16_t>();
    simd<uint8_t, 64> qb = S.template select<32, 1>(OB + 1).template bit_cast_view<uint8_t>();
    simd<uint32_t, 64> goff = convert<uint32_t>(qb);

    simd<uint16_t, 8> aeh = S.template select<8, 2>(OB + 33);
    simd<uint16_t, 8> aoh = S.template select<8, 2>(OB + 34);
    simd<uint32_t, 8> aux = convert<uint32_t>(aeh) | (convert<uint32_t>(aoh) << 16);

    simd<sycl::half, 64> Sh = D.template bit_cast_view<sycl::half>();
    simd<sycl::half, 1> dh = Sh.template select<1, 1>(OB);
    simd<float, 8> dd = convert<float>(dh).template replicate_w<8, 1>(0);
    simd<float, 8> dbv = (convert<float>(aux >> 28) + 0.5f) * dd * 0.5f;
    simd<float, 64> db64 = dbv.template replicate_vs_w_hs<8, 1, 8, 0>(0);

    simd<uint32_t, 32> aux32 = aux.template replicate_vs_w_hs<8, 1, 4, 0>(0);
    simd<uint32_t, 32> s7 = (aux32 >> c.sh) & 127u;
    simd<uint32_t, 32> sg = s7 | ((cbit(s7) & 1u) << 7);
    simd<uint32_t, 64> u = sg.template replicate_vs_w_hs<32, 1, 2, 0>(0) << c.hs;

    goff <<= 4;
    simd<float, 256> G = slm_gather<float, 256, 4>(goff);  // SoA: G[k][lane] = weight byte 4 * lane + k
    simd<float, 64> t;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        simd<uint32_t, 64> m = (u << (3 - k)) & 0x80000000u;
        simd<uint32_t, 64> gk = G.template select<64, 1>(64 * k).template bit_cast_view<uint32_t>();
        simd<uint32_t, 64> wi = gk ^ m;
        simd<float, 64> wk = wi.template bit_cast_view<float>();
        simd<float, 64> xs = xr.template select<64, 1>(boff + 64 * k);
        if (k == 0) t = wk * xs;
        else t += wk * xs;
    }
    acc += t * db64;
}

struct Slot {
    simd<uint32_t, 32> a;
    simd<uint32_t, 32> b;
};

ESIMD_INLINE void issue(Slot& s, const uint8_t* p8) {
    const uint32_t* p = (const uint32_t*)p8;
    s.a = block_load<uint32_t, 32>(p);        // bytes [0, 128) of the block pair
    s.b = block_load<uint32_t, 32>(p + 17);   // bytes [68, 196): ends at the end of the pair
}

// KT block-pair threads per row, RPW rows per work-group, NR rows per weight. The work-group walks its RPW rows in one
// pass and combines the KT per-thread partials of every row in a fixed order (thread 0..KT-1) after one barrier.
template <int KT, int RPW, int NR>
struct Kernel {
    static constexpr size_t ROWB = (size_t)KT * 196;   // bytes per weight row = ncols / 256 * 98
    static constexpr int NW = NR / RPW;                // work-groups per weight
    static constexpr uint32_t SLM_TOTAL = SLM_PART + (uint32_t)(KT * RPW) * 4u;
    static_assert(KT >= 4, "threads 0..3 fill the four grid quarters");
    static_assert(RPW >= DEPTH && RPW % 8 == 0 && RPW <= 128, "RPW: whole 32-byte partial stores, at most 128 rows");
    static_assert(NR % RPW == 0, "no row tail: RPW must divide the rows of a weight");
    static_assert(SLM_TOTAL <= 65536, "SLM budget of one work-group");

    const uint8_t* w0;
    const uint8_t* w1;
    const float* x;
    float* y0;
    float* y1;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<SLM_TOTAL>();
        const int t = (int)it.get_local_id(0);
        const int g = (int)it.get_group(0);
        const bool second = g >= NW;                       // uniform per work-group
        const uint8_t* w = second ? w1 : w0;
        float* y = second ? y1 : y0;
        const uint32_t wgrow0 = (uint32_t)(second ? g - NW : g) * RPW;
        const uint8_t* wp = w + (size_t)wgrow0 * ROWB + (size_t)t * 196;

        Slot s[DEPTH];
#pragma unroll
        for (int d = 0; d < DEPTH - 1; ++d) issue(s[d], wp + (size_t)d * ROWB);  // first DRAM loads do not wait for the table

        switch (t) {
            case 0: fill_grid<0>(); break;
            case 1: fill_grid<1>(); break;
            case 2: fill_grid<2>(); break;
            case 3: fill_grid<3>(); break;
            default: break;
        }

        Consts cs;
        {
            simd<uint32_t, 64> e(0, 1);
            cs.hs = 28 - 4 * (e & 1);
            simd<uint32_t, 32> j(0, 1);
            cs.sh = (j & 3) * 7;
        }

        // x slice of this thread (columns [512 t, 512 t + 512)), permuted once into the SoA order of the grid gather.
        simd<float, 512> xr;
        {
            const float* xp = x + (size_t)t * 512;
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                simd<float, 256> xb;
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    xb.template select<64, 1>(64 * q) = block_load<float, 64>(xp + b * 256 + 64 * q);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    xr.template select<64, 1>(b * 256 + 64 * k) = xb.template select<64, 4>(k);
            }
        }

        barrier();  // grid table visible

        simd<float, RPW> part;
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (r + DEPTH - 1 < RPW) issue(s[(r + DEPTH - 1) % DEPTH], wp + (size_t)(r + DEPTH - 1) * ROWB);
            simd<float, 64> acc = 0.f;
            blk<0>(acc, s[r % DEPTH].a, xr, 0, cs);
            blk<15>(acc, s[r % DEPTH].b, xr, 256, cs);
            part[r] = reduce<float>(acc, std::plus<>());
        }
        slm_block_store<float, RPW>(SLM_PART + (uint32_t)(t * RPW) * 4u, part);
        fence<memory_kind::local>();
        barrier();
        if (t == 0) {
            simd<float, RPW> sum = slm_block_load<float, RPW>(SLM_PART);
#pragma unroll
            for (int tt = 1; tt < KT; ++tt) sum += slm_block_load<float, RPW>(SLM_PART + (uint32_t)(tt * RPW) * 4u);
            block_store<float, RPW>(y + wgrow0, sum, properties{alignment<4>});
        }
    }
};

// nweights 1: weight 0 only (no work-group reads w1 / y1); nweights 2: both.
template <int KT, int RPW, int NR>
inline void launch(sycl::queue& q, const void* w0, const void* w1, const float* x, float* y0, float* y1, int nweights) {
    using K = Kernel<KT, RPW, NR>;
    const size_t nwg = (size_t)K::NW * (size_t)nweights;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(nwg * KT, KT), K{(const uint8_t*)w0, (const uint8_t*)w1, x, y0, y1});
    });
}

// Persistent form of Kernel for the large shapes: a work-group owns NCH * RPW consecutive rows of one weight and walks
// them as NCH chunks of RPW rows (so the launch fits one resident wave), with the same row body and two-slot load
// ring; the ring runs across chunk boundaries (the first rows of chunk c + 1 load while the last rows of chunk c
// compute). The per-thread partials of chunk c go to SLM buffer c % 2; after one barrier thread g < RPW / 8 sums rows
// [8 g, 8 g + 8) of the chunk over threads 0..KT-1 in that order (the per-row order of Kernel, so a row's bits equal
// Kernel's at the same KT). Buffer reuse: chunk c + 2 writes buffer c % 2 only after the barrier of chunk c + 1, which
// every thread reaches after its reads of chunk c.
template <int KT, int RPW, int NCH, int NR>
struct ChunkKernel {
    static constexpr size_t ROWB = (size_t)KT * 196;        // bytes per weight row = ncols / 256 * 98
    static constexpr int RWG = RPW * NCH;                    // rows per work-group
    static constexpr int NW = NR / RWG;                      // work-groups per weight
    static constexpr int NG = RPW / 8;                       // 8-row reduction groups per chunk
    static constexpr uint32_t BUFB = (uint32_t)(KT * RPW) * 4u;
    static constexpr uint32_t SLM_TOTAL = SLM_PART + 2u * BUFB;
    static_assert(KT >= 4, "threads 0..3 fill the four grid quarters");
    static_assert(RPW % DEPTH == 0, "ring slot of a row is the same in every chunk");
    static_assert(RPW % 8 == 0 && RPW <= 128, "RPW: whole 8-row reduction groups, at most 128 rows per chunk");
    static_assert(NG <= KT, "one reduction group per thread");
    static_assert(NCH >= 1 && NR % RWG == 0, "no row tail: NCH * RPW must divide the rows of a weight");
    static_assert(SLM_TOTAL <= 65536, "SLM budget of one work-group");

    const uint8_t* w0;
    const uint8_t* w1;
    const float* x;
    float* y0;
    float* y1;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<SLM_TOTAL>();
        const int t = (int)it.get_local_id(0);
        const int g = (int)it.get_group(0);
        const bool second = g >= NW;                       // uniform per work-group
        const uint8_t* w = second ? w1 : w0;
        float* y = second ? y1 : y0;
        const uint32_t wgrow0 = (uint32_t)(second ? g - NW : g) * RWG;
        const uint8_t* wp = w + (size_t)wgrow0 * ROWB + (size_t)t * 196;

        Slot s[DEPTH];
#pragma unroll
        for (int d = 0; d < DEPTH - 1; ++d) issue(s[d], wp + (size_t)d * ROWB);  // first DRAM loads do not wait for the table

        switch (t) {
            case 0: fill_grid<0>(); break;
            case 1: fill_grid<1>(); break;
            case 2: fill_grid<2>(); break;
            case 3: fill_grid<3>(); break;
            default: break;
        }

        Consts cs;
        {
            simd<uint32_t, 64> e(0, 1);
            cs.hs = 28 - 4 * (e & 1);
            simd<uint32_t, 32> j(0, 1);
            cs.sh = (j & 3) * 7;
        }

        // x slice of this thread (columns [512 t, 512 t + 512)), permuted once into the SoA order of the grid gather.
        simd<float, 512> xr;
        {
            const float* xp = x + (size_t)t * 512;
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                simd<float, 256> xb;
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    xb.template select<64, 1>(64 * q) = block_load<float, 64>(xp + b * 256 + 64 * q);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    xr.template select<64, 1>(b * 256 + 64 * k) = xb.template select<64, 4>(k);
            }
        }

        barrier();  // grid table visible

        for (int c = 0; c < NCH; ++c) {
            const uint8_t* cp = wp + (size_t)c * RPW * ROWB;
            const bool more = c + 1 < NCH;                 // the ring may load the first rows of the next chunk
            simd<float, RPW> part;
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                if (r + DEPTH - 1 < RPW || more) issue(s[(r + DEPTH - 1) % DEPTH], cp + (size_t)(r + DEPTH - 1) * ROWB);
                simd<float, 64> acc = 0.f;
                blk<0>(acc, s[r % DEPTH].a, xr, 0, cs);
                blk<15>(acc, s[r % DEPTH].b, xr, 256, cs);
                part[r] = reduce<float>(acc, std::plus<>());
            }
            const uint32_t buf = SLM_PART + (uint32_t)(c & 1) * BUFB;
            slm_block_store<float, RPW>(buf + (uint32_t)(t * RPW) * 4u, part);
            fence<memory_kind::local>();
            barrier();
            if (t < NG) {
                simd<float, 8> sum = slm_block_load<float, 8>(buf + (uint32_t)(t * 8) * 4u);
#pragma unroll
                for (int tt = 1; tt < KT; ++tt) sum += slm_block_load<float, 8>(buf + (uint32_t)(tt * RPW + t * 8) * 4u);
                block_store<float, 8>(y + wgrow0 + (uint32_t)(c * RPW + t * 8), sum, properties{alignment<4>});
            }
        }
    }
};

// nweights 1: weight 0 only (no work-group reads w1 / y1); nweights 2: both.
template <int KT, int RPW, int NCH, int NR>
inline void launch_chunked(sycl::queue& q, const void* w0, const void* w1, const float* x, float* y0, float* y1,
                           int nweights) {
    using K = ChunkKernel<KT, RPW, NCH, NR>;
    const size_t nwg = (size_t)K::NW * (size_t)nweights;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(nwg * KT, KT), K{(const uint8_t*)w0, (const uint8_t*)w1, x, y0, y1});
    });
}

inline bool aligned4(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 3u) == 0; }
}  // namespace mg_iq3xxs_dec

// Muse-Glimmer decode attn q and attn output gate in one launch: two IQ3_XXS 4096 x 6656 weights, one shared x,
// two outputs (8192 rows). KT 13, RPW 64: 128 work-groups of 13 threads, one resident wave on B70 (4 work-groups per
// Xe core). Standalone cold measurement on B70 (real blk.20 tensor, rotating copies): one launch 40.8 us vs 43.3 us
// for the same body as two 4096-row launches at RPW 32 (two waves at RPW 32 in one launch: 53.6 us), and 47.1 us
// for two calls of the shared entry.
// Returns -1 before any launch (outputs untouched) unless (nrows, ncols) is (4096, 6656) (the shape of each weight),
// every pointer is non-null and every pointer is 4-byte aligned (the caller then runs its existing path); -2..-4 on
// an exception.
extern "C" LAIATH_API
int laiath_muse_glimmer_iq3xxs_decode_m1_pair(
    const void*  weight0,  // IQ3_XXS [nrows, ncols / 256, 98] (attn q)
    const void*  weight1,  // IQ3_XXS [nrows, ncols / 256, 98] (attn output gate)
    const float* input,    // f32 [ncols], read by both
    float*       output0,  // f32 [nrows] = weight0 . input
    float*       output1,  // f32 [nrows] = weight1 . input
    int nrows, int ncols)
{
    using namespace mg_iq3xxs_dec;
    if (nrows != 4096 || ncols != 6656) return -1;
    if (!weight0 || !weight1 || !input || !output0 || !output1) return -1;
    if (!aligned4(weight0) || !aligned4(weight1) || !aligned4(input) || !aligned4(output0) || !aligned4(output1))
        return -1;
    try {
        auto& queue = get_queue();
        launch<13, 64, 4096>(queue, weight0, weight1, input, output0, output1, 2);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] muse_glimmer_iq3xxs_decode_m1_pair error: %s\n", e.what());
        return -2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] muse_glimmer_iq3xxs_decode_m1_pair error: %s\n", e.what());
        return -3;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] muse_glimmer_iq3xxs_decode_m1_pair unknown foreign exception\n");
        return -4;
    }
}

// Muse-Glimmer decode attn output: one IQ3_XXS 6656 x 4096 weight. KT 8, RPW 32: 208 work-groups of 8 threads, one
// resident wave on B70. Cold per-call on B70 (real blk.20 tensor): 23.5 us shared entry -> 21.5 us.
// Returns -1 before any launch (output untouched) unless (nrows, ncols) is (6656, 4096), every pointer is non-null and
// every pointer is 4-byte aligned (the caller then runs its existing path); -2..-4 on an exception.
extern "C" LAIATH_API
int laiath_muse_glimmer_iq3xxs_decode_m1_attn_out(
    const void*  weight,   // IQ3_XXS [nrows, ncols / 256, 98]
    const float* input,    // f32 [ncols]
    float*       output,   // f32 [nrows]
    int nrows, int ncols)
{
    using namespace mg_iq3xxs_dec;
    if (nrows != 6656 || ncols != 4096) return -1;
    if (!weight || !input || !output) return -1;
    if (!aligned4(weight) || !aligned4(input) || !aligned4(output)) return -1;
    try {
        auto& queue = get_queue();
        launch<8, 32, 6656>(queue, weight, weight, input, output, output, 1);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] muse_glimmer_iq3xxs_decode_m1_attn_out error: %s\n", e.what());
        return -2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] muse_glimmer_iq3xxs_decode_m1_attn_out error: %s\n", e.what());
        return -3;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] muse_glimmer_iq3xxs_decode_m1_attn_out unknown foreign exception\n");
        return -4;
    }
}

// Muse-Glimmer decode FFN gate and FFN up in one launch: two IQ3_XXS 19968 x 6656 weights, one shared x, two outputs
// (39936 rows). ChunkKernel KT 13, 3 chunks of 104 rows per work-group: 128 work-groups of 13 threads, exactly one
// resident wave on B70 (4 work-groups per Xe core), 64 per weight. Standalone cold measurement on B70 (real blk.20
// ffn_gate tensor in both slots): 188 us per launch vs 230 us for Kernel at RPW 104 (three waves), 200 us for Kernel at
// RPW 32 and 204 us for two calls of the shared entry.
// Returns -1 before any launch (outputs untouched) unless (nrows, ncols) is (19968, 6656) (the shape of each weight),
// every pointer is non-null and every pointer is 4-byte aligned (the caller then runs its existing path); -2..-4 on
// an exception.
extern "C" LAIATH_API
int laiath_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up(
    const void*  weight0,  // IQ3_XXS [nrows, ncols / 256, 98] (ffn gate)
    const void*  weight1,  // IQ3_XXS [nrows, ncols / 256, 98] (ffn up)
    const float* input,    // f32 [ncols], read by both
    float*       output0,  // f32 [nrows] = weight0 . input
    float*       output1,  // f32 [nrows] = weight1 . input
    int nrows, int ncols)
{
    using namespace mg_iq3xxs_dec;
    if (nrows != 19968 || ncols != 6656) return -1;
    if (!weight0 || !weight1 || !input || !output0 || !output1) return -1;
    if (!aligned4(weight0) || !aligned4(weight1) || !aligned4(input) || !aligned4(output0) || !aligned4(output1))
        return -1;
    try {
        auto& queue = get_queue();
        launch_chunked<13, 104, 3, 19968>(queue, weight0, weight1, input, output0, output1, 2);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] muse_glimmer_iq3xxs_decode_m1_ffn_gate_up error: %s\n", e.what());
        return -2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] muse_glimmer_iq3xxs_decode_m1_ffn_gate_up error: %s\n", e.what());
        return -3;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] muse_glimmer_iq3xxs_decode_m1_ffn_gate_up unknown foreign exception\n");
        return -4;
    }
}

// ============================================================================
// Segmented Q4_K SoA m=1 GEMV: up to 4 independent weight tensors that share
// one f32 input vector (MiniCPM5 decode: Q, gate, K, V of one layer), one
// launch. Work-item n finds its segment by prefix compare and runs the same
// row body (q4k_soa_m1_row<8>) on that segment's pointers, writing
// seg.out[n - seg_base]. Every segment has rows % 16 == 0, so a work-group
// (16 rows) never spans two segments and there is no tail thread. Rows are
// independent, so the result equals one laiath_dequant_matvec_q4_k_soa_aosparity
// call per segment bit for bit whenever that call lands on
// submit_q4k_soa_m1_rows<8> (gated shapes at ncols 2048: 4096/1024/512/256 rows).
//
// Reuse rationale: the existing entry takes one tensor; widening it to N
// tensors would change 3 call sites (utils.rs, moe_qwen.rs, gdn.rs) for one
// consumer, and a plain (8192, 2048) shape merge needs adjacent weights and
// would move other tensors off the aosparity path. The
// segmented kernel sidesteps both.
// ============================================================================
namespace {
constexpr int Q4K_SEG_MAX = 4;
struct Q4kSegDev {
    const sycl::half* d[Q4K_SEG_MAX];
    const sycl::half* dmin[Q4K_SEG_MAX];
    const uint8_t* sc[Q4K_SEG_MAX];
    const uint8_t* qs[Q4K_SEG_MAX];
    float* out[Q4K_SEG_MAX];
    int base[Q4K_SEG_MAX];   // first global row of segment k; INT_MAX for unused k
};
}

extern "C" LAIATH_API
int laiath_dequant_matvec_q4_k_soa_m1_seg(
    const LaiathQ4kSeg* segs, int n_segs, const float* input, int ncols)
{
    if (segs == nullptr || n_segs < 1 || n_segs > Q4K_SEG_MAX) return -4;
    if (ncols != 2048 || input == nullptr || ((uintptr_t)input & 15u) != 0) return -4;
    Q4kSegDev p{};
    int total = 0;
    for (int k = 0; k < Q4K_SEG_MAX; ++k) {
        if (k >= n_segs) {
            p.base[k] = std::numeric_limits<int>::max();
            // Unused slots point at segment 0; never selected (base = INT_MAX).
            p.d[k] = p.d[0]; p.dmin[k] = p.dmin[0]; p.sc[k] = p.sc[0];
            p.qs[k] = p.qs[0]; p.out[k] = p.out[0];
            continue;
        }
        const LaiathQ4kSeg& s = segs[k];
        if (s.rows <= 0 || (s.rows % 16) != 0) return -4;
        if (!s.d || !s.dmin || !s.sc || !s.qs || !s.out) return -4;
        if (((uintptr_t)s.sc & 3u) != 0 || ((uintptr_t)s.qs & 15u) != 0) return -4;
        if (total > std::numeric_limits<int>::max() - s.rows) return -4;
        p.d[k] = (const sycl::half*)s.d;
        p.dmin[k] = (const sycl::half*)s.dmin;
        p.sc[k] = s.sc;
        p.qs[k] = s.qs;
        p.out[k] = s.out;
        p.base[k] = total;
        total += s.rows;
    }
    try {
        auto& queue = get_queue();
        constexpr int WG = 16;
        // Every descriptor is its own top-level capture, so each USM pointer is
        // a direct (global, by-pointer) kernel argument. Do NOT capture `p`
        // itself: with the pointers inside one by-value aggregate argument
        // (176 B, the SYCL front end's generated struct) this kernel loses the
        // device (UR_RESULT_ERROR_DEVICE_LOST) on Linux B70 JIT and PTL AOT,
        // even with one segment per launch, while the same body runs clean with
        // the pointers as separate arguments, read from a device buffer, or
        // carried as uint64_t in the same struct (B70 probe, 2026-12-02).
        const sycl::half *d0 = p.d[0], *d1 = p.d[1], *d2 = p.d[2], *d3 = p.d[3];
        const sycl::half *m0 = p.dmin[0], *m1 = p.dmin[1], *m2 = p.dmin[2], *m3 = p.dmin[3];
        const uint8_t *s0 = p.sc[0], *s1 = p.sc[1], *s2 = p.sc[2], *s3 = p.sc[3];
        const uint8_t *q0 = p.qs[0], *q1 = p.qs[1], *q2 = p.qs[2], *q3 = p.qs[3];
        float *o0 = p.out[0], *o1 = p.out[1], *o2 = p.out[2], *o3 = p.out[3];
        const int b1 = p.base[1], b2 = p.base[2], b3 = p.base[3];
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(total, WG),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    const int n = (int)it.get_global_id(0);
                    // Segment select: last k with base[k] <= n (base[0] == 0,
                    // unused slots INT_MAX). Scalar selects, no indexed access.
                    const sycl::half* d = d0;
                    const sycl::half* dmin = m0;
                    const uint8_t* sc = s0;
                    const uint8_t* qs = q0;
                    float* out = o0;
                    int b = 0;
                    if (n >= b1) { d = d1; dmin = m1; sc = s1; qs = q1; out = o1; b = b1; }
                    if (n >= b2) { d = d2; dmin = m2; sc = s2; qs = q2; out = o2; b = b2; }
                    if (n >= b3) { d = d3; dmin = m3; sc = s3; qs = q3; out = o3; b = b3; }
                    const int r = n - b;
                    out[r] = q4k_soa_m1_row<8>(d, dmin, sc, qs, input, r);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_m1_seg error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_m1_seg error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_m1_seg unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// WP-R6-QKV: attention Q/K/V projections of one layer in ONE launch, EXACT (bit-equal) to the product's three separate m=1 calls.
//
// Why a new entry and not laiath_dequant_matvec_q4_k_soa_m1_seg: that entry runs every segment on the one-thread-per-row body
// (q4k_soa_m1_row<8>), which is what the product uses for K/V (256x2048) but NOT for Q (2048x2048 = q4kk cfg Q4K_CFG_2048_2048,
// KS=2 K-split + SLM combine, a different summation order). Reusing it would make Q a REORDER; the Qwen K3 callers also keep
// their ABI. This entry keeps each tensor on the exact body its separate call runs:
//   seg 0 (Q, rows == 2048)  q4kk::q4k_gemv_ks<Q4K_CFG_2048_2048 with RG widened so one 16-thread work-group holds 16/KS row-groups>.
//                            Per-thread row0/kid/slot arithmetic is unchanged (see q4k_qkv_q_rows), so every output float is bit
//                            identical to the product's WG=RG*KS launch; only the work-group grouping (SLM is per row-group) changes.
//   seg 1..3 (K, V; rows % 16 == 0)  q4k_soa_m1_row<8> exactly as the one-tensor / seg entries.
// Work-groups: [0, Q_WGS) are Q, the rest are K/V rows (16 rows per WG). Segment choice is per work-group (uniform), so the
// barrier inside the Q body is reached by all 16 threads of a Q work-group.
// Gate (anything else returns -4 and launches nothing; the Rust caller runs the separate calls): ncols == 2048, 1..=4 segments,
// seg 0 rows == 2048, other rows % 16 == 0, sc 4 B / qs 16 B / input 16 B aligned.
// ============================================================================
namespace {
template<int BPR, int KS, int RPT, int RG, int PF>
__attribute__((always_inline)) inline void q4k_qkv_q_rows(
    const sycl::half* d, const sycl::half* dmin, const uint8_t* sc, const uint8_t* qs,
    const float* input, float* out, sycl::nd_item<1> it)
{
    static_assert(BPR == 8, "qkv seg Q body: ncols 2048 only");
    static_assert(KS > 1 && 16 % (RG * KS) == 0,
                  "qkv seg Q body: the product work-group (RG*KS threads) must divide the 16-thread seg work-group");
    // SLM is declared once at the seg kernel entry (q4k_qkv_q_slm_bytes), not inside this per-work-group branch.
    q4kk::q4k_gemv_ks<BPR, KS, RPT, 16 / KS, PF, false>(d, dmin, sc, qs, input, out, it, 0);
}
template<int BPR, int KS, int RPT, int RG, int PF>
constexpr int q4k_qkv_q_slm_bytes() { return q4kk::Cfg<BPR, KS, RPT, 16 / KS>::SLM_BYTES; }
template<int BPR, int KS, int RPT, int RG, int PF>
constexpr int q4k_qkv_q_rows_per_wg() { return (16 / KS) * RPT; }

void qkv_seg_note(int n_segs) {
    static std::atomic<int> seen[Q4K_SEG_MAX + 1];
    if (seen[n_segs].exchange(1) == 0)
        std::fprintf(stderr, "FAST_DISPATCH q4k_qkv_seg n_segs=%d q=2048x2048 cfg=%s kv=row8 body=v2\n", n_segs, Q4K_STR(Q4K_CFG_2048_2048));
}
}

extern "C" LAIATH_API
int laiath_dequant_matvec_q4_k_soa_m1_qkv_seg(
    const LaiathQ4kSeg* segs, int n_segs, const float* input, int ncols)
{
    constexpr int Q_ROWS = 2048;
    constexpr int Q_ROWS_PER_WG = q4k_qkv_q_rows_per_wg<Q4K_CFG_2048_2048>();
    static_assert(Q_ROWS % Q_ROWS_PER_WG == 0, "qkv seg: Q rows must be a multiple of the wide work-group row count");
    constexpr int Q_WGS = Q_ROWS / Q_ROWS_PER_WG;
    if (segs == nullptr || n_segs < 1 || n_segs > Q4K_SEG_MAX) return -4;
    if (ncols != 2048 || input == nullptr || ((uintptr_t)input & 15u) != 0) return -4;
    Q4kSegDev p{};
    int kv_total = 0;
    for (int k = 0; k < Q4K_SEG_MAX; ++k) {
        if (k >= n_segs) {
            p.base[k] = std::numeric_limits<int>::max();
            p.d[k] = p.d[0]; p.dmin[k] = p.dmin[0]; p.sc[k] = p.sc[0];
            p.qs[k] = p.qs[0]; p.out[k] = p.out[0];
            continue;
        }
        const LaiathQ4kSeg& s = segs[k];
        if (k == 0 ? (s.rows != Q_ROWS) : (s.rows <= 0 || (s.rows % 16) != 0)) return -4;
        if (!s.d || !s.dmin || !s.sc || !s.qs || !s.out) return -4;
        if (((uintptr_t)s.sc & 3u) != 0 || ((uintptr_t)s.qs & 15u) != 0) return -4;
        if (k > 0) {
            if (kv_total > std::numeric_limits<int>::max() / 2 - s.rows) return -4;
            p.base[k] = kv_total;   // first K/V-row index of segment k (K/V rows are numbered from 0 after the Q work-groups)
            kv_total += s.rows;
        } else {
            p.base[k] = 0;
        }
        p.d[k] = (const sycl::half*)s.d;
        p.dmin[k] = (const sycl::half*)s.dmin;
        p.sc[k] = s.sc;
        p.qs[k] = s.qs;
        p.out[k] = s.out;
    }
    try {
        auto& queue = get_queue();
        constexpr int WG = 16;
        const int n_wg = Q_WGS + kv_total / WG;
        qkv_seg_note(n_segs);
        // Each descriptor is its own by-pointer kernel argument (see laiath_dequant_matvec_q4_k_soa_m1_seg: a by-value pointer
        // aggregate loses the device on Linux).
        const sycl::half *d0 = p.d[0], *d1 = p.d[1], *d2 = p.d[2], *d3 = p.d[3];
        const sycl::half *m0 = p.dmin[0], *m1 = p.dmin[1], *m2 = p.dmin[2], *m3 = p.dmin[3];
        const uint8_t *s0 = p.sc[0], *s1 = p.sc[1], *s2 = p.sc[2], *s3 = p.sc[3];
        const uint8_t *q0 = p.qs[0], *q1 = p.qs[1], *q2 = p.qs[2], *q3 = p.qs[3];
        float *o0 = p.out[0], *o1 = p.out[1], *o2 = p.out[2], *o3 = p.out[3];
        // K/V rows are numbered from 0 after the Q work-groups; base[1] == 0, unused slots INT_MAX.
        const int b2 = p.base[2], b3 = p.base[3];
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>((size_t)n_wg * WG, WG),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    slm_init<q4k_qkv_q_slm_bytes<Q4K_CFG_2048_2048>()>();  // kernel entry (memory.hpp slm_init contract)
                    const int g = (int)it.get_group(0);
                    if (g < Q_WGS) {
                        q4k_qkv_q_rows<Q4K_CFG_2048_2048>(d0, m0, s0, q0, input, o0, it);
                    } else {
                        const int n = (g - Q_WGS) * WG + (int)it.get_local_id(0);
                        const sycl::half* d = d1;
                        const sycl::half* dmin = m1;
                        const uint8_t* sc = s1;
                        const uint8_t* qs = q1;
                        float* out = o1;
                        int b = 0;
                        if (n >= b2) { d = d2; dmin = m2; sc = s2; qs = q2; out = o2; b = b2; }
                        if (n >= b3) { d = d3; dmin = m3; sc = s3; qs = q3; out = o3; b = b3; }
                        const int r = n - b;
                        out[r] = q4k_soa_m1_row<8>(d, dmin, sc, qs, input, r);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_m1_qkv_seg error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_m1_qkv_seg error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_m1_qkv_seg unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Multi-M Q4_K SOA GEMV (bf16 input, {f32,bf16} output) for M in [1..15].
//
// Decode the Q4_K weight block ONCE per work-item (`q4k_block_accum_m`), then
// fan it out over the `M_SUB` activation rows this work-item owns. The m axis
// is split across the GRID (`n_subs = ceil(m / M_SUB)` work-groups per
// row-group) so per-work-item accumulator GRF is bounded by M_SUB regardless
// of m. For m <= M_SUB there is exactly ONE sub.
//
// Per-(row, m) math is BIT-IDENTICAL to m sequential seq=1 launches: the
// accumulator is a persistent per-m `simd<float,32>` FMA'd in the seq=1 chunk
// order, reduced by the same `detail::sum<float,float,32>` tree, then reduced
// across K_SPLIT identically. Splitting the m axis across work-groups cannot
// change any individual accumulator's FMA sequence, so the grid split is
// parity-neutral. Guard: `tests/q4k_multi_m_bitexact.rs` asserts BITWISE
// equality vs seq=1 for EVERY m in 2..15 (the kernel's full dispatch band) on
// both (VL, K_SPLIT) ladder arms.
//
// HISTORY / MEASURED: the previous shape hoisted only the raw weight BYTES per
// K-chunk and ran `q4k_block_dot_bf16in_accum` (dequant included) inside a
// `for (mi=0; mi<M_MAX; mi++) if (mi>=m) break;` loop. Two separate things were
// wrong with that, and only ONE of them mattered:
//   * the apparent "M x redundant dequant" is NOT what the generated code did —
//     the decode is loop-invariant in mi and IGC already CSE'd it. Explicitly
//     hoisting it into a `simd<float,32> w0..w7[BLOCKS_PER_ITER]` cache
//     (the Q5_K `_m` shape AS IT WAS THEN — since fixed the same way, see
//     `q5k_block_accum_m`) made this kernel measurably SLOWER at the shipped
//     widths — 17408x5120: m=4 1230 -> 1420 us (+15%), m=8 1889 -> 2055 us
//     (+9%), baseline repeatability +-1.3% — because 16 live decoded vectors
//     cost more in scheduling than the (already-amortized) decode saved.
//     Do NOT re-attempt that transform without re-measuring.
//   * the RUNTIME `break` was the real cost: it defeated the full unroll, so
//     `acc_v[]` was indirectly addressed, and M_MAX=15 spilled hard to scratch
//     (m=9: 7022 us = 3.7x of m=8's 1889 us, for ONE extra activation row).
//     The constant-trip clamped loop in
//     `q4k_block_accum_m` + the grid split over the m axis fix exactly that —
//     the same fix, for the same reason, as the Q6_K `_m` kernel's.
// MEASURED (Arc 140V, 17408x5120, `bench_q4k_multi_m_per_m_sweep`, baseline
// repeatability +-1.3%): m=2 929->676 us, m=4 1230->765 (-38%), m=8 1889->1107
// (-41%), m=9 7022->2010 (-71%), m=15 7834->2113 (-73%). End-to-end on the
// DSpark `--dspark-block-size 3` (m=4) verify round of Qwen3.8-27B-Q4_K_M, the
// Q4_K matvec family dropped 264.9 -> 171.4 ms/round (-35%) and decode_tps went
// 4.16 -> 5.26 (+27%), with the completion text, `rounds` and
// `acceptance_lengths` all byte-identical to the pre-change baseline.
//
// LOAD ISSUE / BATCHED METADATA (a second, INDEPENDENT transform layered on
// top of the constant-trip m loop above — chunk-level load/compute
// separation with one-chunk issue-ahead):
//   The per-block metadata path used to issue 14 NARROW sub-dword global
//   sends — 12 scalar `scales[j]` byte reads inside
//   `decode_q4k_scales_inline` (the 12-byte block stride makes them
//   un-coalescable for IGC) + 2 scalar `sycl::half` reads for d/dmin — against
//   only 2 (64 B) sends for the qs weight payload this kernel is actually
//   DRAM-bound on. They are now ONE `block_load<uint8_t, BLOCKS_PER_ITER*12>`
//   plus ONE `block_load<half, BLOCKS_PER_ITER>` each for d/dmin per K-chunk,
//   with the 6-bit sc/mn unpack vectorized (`decode_q4k_scales_vec`).
//   BIT-EXACT: every sc[j]/mn[j] is an integer in [0,63] (exactly
//   representable in f32) and the mask/shift/or expressions are transcribed
//   field for field from `decode_q4k_scales_inline`; no float op, no FMA
//   order, no k-order and no reduction changed — only WHERE the metadata bytes
//   come from and HOW the 6-bit fields are unpacked. Same transform (and the
//   same helper shape) as the `_hoist` kernel's node-3 delta, whose
//   bit-identity is separately gated by `tests/q4k_hoist_bit_identity_test.rs`.
//   SAFETY: the batched load spans BLOCKS_PER_ITER consecutive blocks starting
//   at `blk_base`, so it must never straddle the end of row `n`. That requires
//   `(ncols / K_SPLIT) % VL == 0`, which is EXACTLY what each band predicate in
//   `laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m` asserts (its modulus is
//   VL*K_SPLIT: 2048, 1024, 512, 256). Do NOT add an ncols band without that
//   property. Gate: `tests/q4k_batched_meta_bit_identity.rs` covers all four
//   bands (incl. the BLOCKS_PER_ITER=1 VL=256 arm) x even/ragged nrows.
//   MEASURED (Arc 140V, `tests/q4k_batched_meta_bit_identity.rs`
//   `bench_q4k_meta_ab`, 2 independent runs agreeing within ~2%), per-launch
//   us before -> after: 17408x5120 m=2 658->483 (1.36x), m=3 723->560 (1.30x),
//   m=4 754->573 (1.31x), m=6 903->698 (1.29x), m=8 1043->822 (1.27x);
//   6144x5120 m=4 269->209 (1.29x), m=8 380->307 (1.24x); 5120x17408
//   m=4 683->546 (1.25x), m=8 1040->916 (1.13x). m=2 at 17408x5120 lands at
//   103.8 GB/s = ~100% of this box's DRAM read roofline.
// MEASURED-LOSER, do NOT re-attempt without new evidence: node 10's OTHER
// delta — one-chunk software-pipelined issue-ahead (double buffer) on the qs
// stream — was implemented on top of the batched metadata and measured NEVER
// better than batched metadata alone, usually worse (17408x5120 m=3 560 ->
// 580/593 us, m=4 573 -> 594/592, m=8 822 -> 849/842, over both runs). Once
// the narrow metadata sends are gone the double-buffer's register copies cost
// more than the DRAM latency they hide. Node 10's third delta — chunk-wide
// activation residency across all M rows — is also deliberately NOT taken: it
// would hold M_SUB*VL floats (4 KB at M_SUB=4/VL=512) live on top of the 8
// decoded weight vectors and M_SUB accumulators, which is the same GRF
// pressure that makes the `_hoist` kernel 1.4x SLOWER than this one at m=8.
// ALSO MEASURED-LOSER: node 10's roofline-hitting instantiation was
// VL(K_BLK)=256 / K_SPLIT=2, a tile the band ladder below never reaches at
// ncols=5120 (the `% 1024 == 0` band pins VL=512). A forced tile sweep on THIS
// box (temporary probe FFI, since removed; 2 runs) says VL=256 is uniformly
// WORSE here, so the shipped tile is already the better one:
// 17408x5120 VL512/K2 vs VL256/K2 — m=2 483/497-507, m=3 576/596-617,
// m=4 593-602/614-620, m=8 841-850/881-885 us; 6144x5120 m=8 312/328-329.
// Do NOT widen the ladder to VL=256 at these ncols. (K_SPLIT is NOT a free
// knob either — it changes the cross-K partial-sum reduction width, so it is
// NOT bit-neutral; only VL is. The probe confirmed that too: K_SPLIT=4 at
// ncols=5120 diverged from the shipped K_SPLIT=2 while VL=256/K_SPLIT=2 stayed
// bit-identical.)
//
// CHUNK-PAIR ACTIVATION ISSUE + FLAT ACCUMULATOR (WP-P11, a third
// INDEPENDENT, bit-neutral transform; `q4k_block_accum_m_pair`):
//   * the per-block activation fan-out issues ONE 256 B
//     `block_load<bfloat16,128>` per m row per 128-element block half instead
//     of two 128 B loads (the m-row activation stream is ~20x the weight
//     stream in L1 load traffic at m=6, and this kernel is load-issue bound
//     there, not DRAM bound);
//   * the M_SUB per-m accumulators are ONE `simd<float, 32*M_SUB>` with
//     select views instead of an array of `simd<float,32>`.
//   No FMA order, decode expression, block order or reduction changed.
//   MEASURED (Arc B390 / PTL, `tests/q4k_batched_meta_bit_identity.rs`
//   `bench_q4k_m_prod_shapes`, COLD = 16 rotating weight copies, us per
//   launch, before -> after, m=6): 8192x2048 112 -> 100, 4096x2048 61 -> 54,
//   2048x4096 62 -> 57; m=2/4/8 unchanged-or-better at all three shapes.
// MEASURED-LOSER on B390, do NOT re-attempt without new evidence (same bench,
// all bit-identical): R=2/R=4 weight rows per work-item sharing one
// activation load (warm faster, COLD up to +20% at 4096 rows — fewer
// work-items in flight); LSC prefetch of the next K-chunk(s) (+7% cold);
// splitting m=6 into 2 x M_SUB=3 subs even with sub-inner dispatch order
// (~1.4x slower: the weight pass, not the m fan-out, dominates); a 256-wide
// (whole-block) activation issue (slower than the 128-wide pair); and a
// per-kernel `grf_size<256>` property (no measurable effect).
// ============================================================================
template<int ROWS, int VL, int K_SPLIT, int M_SUB, typename OutputT = float>
static inline void submit_q4_k_soa_bf16in_m(
    sycl::queue& queue,
    const sycl::half* d_base,
    const sycl::half* dmin_base,
    const uint8_t*    scales_base,
    const uint8_t*    qs_base,
    const uint16_t*   input,    // [M, ncols]
    OutputT*          output,   // [M, nrows]
    int nrows, int ncols, int m)
{
    static_assert(VL == 256 || VL == 512, "Q4_K bf16in_m only supports VL=256 or VL=512");
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    constexpr int BLOCKS_PER_ITER = VL / QK_K;

    const int blocks_per_row = ncols / QK_K;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    // M-axis GRID SPLIT: `n_subs` independent work-groups per row-group, each
    // owning up to M_SUB of the m activation rows. Keeps per-work-item
    // accumulator GRF at M_SUB regardless of m, which is what stops the m>8
    // scratch spill; sub-groups for the same row read the same weight bytes
    // concurrently, so the redundant reads are L1/L2 hits and DRAM traffic
    // stays ~1x. Identical idiom to `submit_q6_k_soa_bf16in_m`.
    const int n_subs         = (m + M_SUB - 1) / M_SUB;
    // FIX16-K: size_t grid (no m bound; see the file-head note).
    const size_t global_size = (size_t)n_subs * (size_t)num_groups * (size_t)local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = ROWS * K_SPLIT * M_SUB * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id = (int)it.get_local_id(0);
                const int group_id = (int)it.get_group(0);
                const int m_sub    = group_id / num_groups;   // which m-slice
                const int wg       = group_id % num_groups;   // which row-group
                const int n_start  = wg * ROWS;
                if (n_start >= nrows) return;

                const int m_base   = m_sub * M_SUB;
                const int n_valid  = m - m_base;              // >=1 by construction

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                // Per-m persistent simd<float,32> lane-wise accumulator — the
                // SAME reduction structure as the seq=1 kernel above. This is
                // what makes per-(row,m) output BIT-IDENTICAL to m sequential
                // seq=1 launches. Slot j = acc_v[j*32 .. j*32+32) (one flat
                // simd — see the CHUNK-PAIR header block).
                simd<float, 32 * M_SUB> acc_v = 0.0f;

                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / QK_K;

                            // Per block: load the raw Q4_K bytes once, decode
                            // once, then fan over this sub's m rows. Block order
                            // matches seq=1, so slot j evolves bit-for-bit
                            // like the seq=1 `acc`.
                            // BATCHED METADATA (see the LOAD-ISSUE block in
                            // this template's header): 3 wide block_loads per
                            // K-chunk replace BLOCKS_PER_ITER * 14 narrow
                            // sub-dword sends.
                            simd<uint8_t, BLOCKS_PER_ITER * 12> sc_vec =
                                block_load<uint8_t, BLOCKS_PER_ITER * 12>(
                                    scales_base + (size_t)n * blocks_per_row * 12 + blk_base * 12,
                                    properties{alignment<1>});
                            simd<sycl::half, BLOCKS_PER_ITER> d_h =
                                block_load<sycl::half, BLOCKS_PER_ITER>(
                                    d_base + (size_t)n * blocks_per_row + blk_base,
                                    properties{alignment<2>});
                            simd<sycl::half, BLOCKS_PER_ITER> dmin_h =
                                block_load<sycl::half, BLOCKS_PER_ITER>(
                                    dmin_base + (size_t)n * blocks_per_row + blk_base,
                                    properties{alignment<2>});
                            simd<float, BLOCKS_PER_ITER> d_f    = d_h;
                            simd<float, BLOCKS_PER_ITER> dmin_f = dmin_h;

                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                const int blk = blk_base + b;
                                const uint8_t* qs_p = qs_base + (size_t)n * blocks_per_row * 128 + blk * 128;
                                simd<uint8_t, 64> qs_a = block_load<uint8_t, 64>(qs_p + 0);
                                simd<uint8_t, 64> qs_b = block_load<uint8_t, 64>(qs_p + 64);

                                float sc[8], mn[8];
                                decode_q4k_scales_vec(
                                    sc_vec.template select<12, 1>(b * 12), sc, mn);
                                q4k_block_accum_m_pair<M_SUB>(
                                    sc, mn, qs_a, qs_b, d_f[b], dmin_f[b],
                                    input + (size_t)m_base * ncols + k_base + b * QK_K,
                                    ncols, n_valid, acc_v);
                            }
                        }
                    }
                }

                // Reduce per-m lane accumulator (same tree as seq=1) and stash in SLM.
                #pragma unroll
                for (int j = 0; j < M_SUB; j++) {
                    if (j >= n_valid) break;
                    simd<float, 32> aj = acc_v.template select<32, 1>(j * 32);
                    float s = detail::sum<float, float, 32>(aj);
                    uint32_t slm_off =
                        ((row_tid * M_SUB + j) * K_SPLIT + k_tid) * (uint32_t)sizeof(float);
                    simd<float, 1> sv = s;
                    slm_block_store<float, 1>(slm_off, sv);
                }
                barrier();

                // Reduce across K_SPLIT and write this sub's m outputs per row.
                if (k_tid == 0 && row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        #pragma unroll
                        for (int j = 0; j < M_SUB; j++) {
                            if (j >= n_valid) break;
                            uint32_t slm_base =
                                (row_tid * M_SUB + j) * K_SPLIT * (uint32_t)sizeof(float);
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
                            const size_t out_idx = (size_t)(m_base + j) * nrows + n;
                            if constexpr (bf16_out) {
                                using sycl::ext::oneapi::bfloat16;
                                bfloat16 bv = static_cast<bfloat16>(result);
                                ((uint16_t*)output)[out_idx] = sycl::bit_cast<uint16_t>(bv);
                            } else {
                                ((float*)output)[out_idx] = result;
                            }
                        }
                    }
                }
            });
    });
}

template<int VL, int K_SPLIT, typename OutputT = float>
static inline int dispatch_q4_k_bf16in_m(
    sycl::queue& queue,
    const sycl::half* d, const sycl::half* dmin,
    const uint8_t* sc, const uint8_t* qs,
    const uint16_t* input, OutputT* output,
    int nrows, int ncols, int m)
{
    // M_SUB = per-work-item activation-row count. The m axis above M_SUB is
    // split across the GRID inside the kernel (`n_subs = ceil(m / M_SUB)`), so
    // this choice trades accumulator GRF against the number of weight passes:
    //   m <= M_SUB  -> 1 sub  -> single weight pass (ideal)
    //   m >  M_SUB  -> k subs -> k passes; the redundant weight BYTE reads are
    //                            concurrent across subs and so are L1/L2 hits,
    //                            keeping DRAM traffic ~1x.
    //
    // M_SUB is capped at 8. Measured on Arc 140V at nrows=17408 / ncols=5120
    // (`bench_q4k_multi_m_per_m_sweep`), the OLD unsplit kernel at M_MAX=15
    // spilled to scratch and cost 7022 us at m=9 vs 1889 us at m=8 (3.7x for
    // one extra row); with the grid split m=9 costs ~2 passes instead. Do NOT
    // raise this cap without re-running that sweep.
    //
    // Bands are FINER than {2,4,8} because with the constant-trip m loop an
    // unused M_SUB slot also costs a wasted FMA, so round m up tightly.
    const int want = (m < 8) ? m : 8;
    if (want <= 2) {
        submit_q4_k_soa_bf16in_m<4, VL, K_SPLIT, 2, OutputT>(queue, d, dmin, sc, qs, input, output, nrows, ncols, m);
    } else if (want <= 4) {
        submit_q4_k_soa_bf16in_m<4, VL, K_SPLIT, 4, OutputT>(queue, d, dmin, sc, qs, input, output, nrows, ncols, m);
    } else if (want <= 6) {
        submit_q4_k_soa_bf16in_m<4, VL, K_SPLIT, 6, OutputT>(queue, d, dmin, sc, qs, input, output, nrows, ncols, m);
    } else {
        submit_q4_k_soa_bf16in_m<4, VL, K_SPLIT, 8, OutputT>(queue, d, dmin, sc, qs, input, output, nrows, ncols, m);
    }
    return 0;
}

// Public FFI: Q4_K SOA bf16 input [m, ncols] -> f32 output [m, nrows].
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(
    const void* d_base,
    const void* dmin_base,
    const void* scales_base,
    const void* qs_base,
    const uint16_t* input,
    float* output,
    int nrows, int ncols, int m)
{
    try {
        // S3 KD: the m axis is grid-split in-kernel (M_SUB <= 8 per work-item), so
        // one launch serves ANY m >= 1. FIX16-K lifted the old upper bound
        // (LAIATH_SOA_M_GRID_MAX = 128, before that 15): a larger m only adds
        // work-groups (size_t grid), per-row math is unchanged (C-RILIFT).
        if (m <= 0) return -1;
        if (m == 1) {
            return laiath_esimd_dequant_matvec_q4_k_soa_bf16in(
                d_base, dmin_base, scales_base, qs_base, input, output, nrows, ncols);
        }
        auto& queue = get_queue();
        const sycl::half* d    = (const sycl::half*)d_base;
        const sycl::half* dmin = (const sycl::half*)dmin_base;
        const uint8_t*    sc   = (const uint8_t*)scales_base;
        const uint8_t*    qs   = (const uint8_t*)qs_base;

        if (ncols >= 4096 && (ncols % 2048) == 0) {
            return dispatch_q4_k_bf16in_m<512, 4>(queue, d, dmin, sc, qs, input, output, nrows, ncols, m);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            return dispatch_q4_k_bf16in_m<512, 2>(queue, d, dmin, sc, qs, input, output, nrows, ncols, m);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            return dispatch_q4_k_bf16in_m<512, 1>(queue, d, dmin, sc, qs, input, output, nrows, ncols, m);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            return dispatch_q4_k_bf16in_m<256, 1>(queue, d, dmin, sc, qs, input, output, nrows, ncols, m);
        } else {
            std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16in_m: unsupported ncols=%d\n", ncols);
            return -1;
        }
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16in_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16in_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16in_m unknown foreign exception\n");
        return -3;
    }
}

// Public FFI: bf16 input [m, ncols] → bf16 output [m, nrows], Q4_K SOA.
// Same math as _bf16in_m but stores the f32 result as bf16 (RTE rounding).
// M=1 routes to the seq=1 _bf16io kernel.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_k_soa_bf16io_m(
    const void* d_base,
    const void* dmin_base,
    const void* scales_base,
    const void* qs_base,
    const uint16_t* input,
    uint16_t* output,
    int nrows, int ncols, int m)
{
    try {
        // S3 KD: the m axis is grid-split in-kernel (M_SUB <= 8 per work-item), so
        // one launch serves ANY m >= 1. FIX16-K lifted the old upper bound
        // (LAIATH_SOA_M_GRID_MAX = 128, before that 15): a larger m only adds
        // work-groups (size_t grid), per-row math is unchanged (C-RILIFT).
        if (m <= 0) return -1;
        if (m == 1) {
            return laiath_esimd_dequant_matvec_q4_k_soa_bf16io(
                d_base, dmin_base, scales_base, qs_base, input, output, nrows, ncols);
        }
        auto& queue = get_queue();
        const sycl::half* d    = (const sycl::half*)d_base;
        const sycl::half* dmin = (const sycl::half*)dmin_base;
        const uint8_t*    sc   = (const uint8_t*)scales_base;
        const uint8_t*    qs   = (const uint8_t*)qs_base;

        if (ncols >= 4096 && (ncols % 2048) == 0) {
            return dispatch_q4_k_bf16in_m<512, 4, uint16_t>(queue, d, dmin, sc, qs, input, output, nrows, ncols, m);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            return dispatch_q4_k_bf16in_m<512, 2, uint16_t>(queue, d, dmin, sc, qs, input, output, nrows, ncols, m);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            return dispatch_q4_k_bf16in_m<512, 1, uint16_t>(queue, d, dmin, sc, qs, input, output, nrows, ncols, m);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            return dispatch_q4_k_bf16in_m<256, 1, uint16_t>(queue, d, dmin, sc, qs, input, output, nrows, ncols, m);
        } else {
            std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16io_m: unsupported ncols=%d\n", ncols);
            return -1;
        }
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16io_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16io_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16io_m unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Fused Q4_K SOA alpha+beta GDN projection, multi-M, single q.submit.
//
// Mirrors the reference F32 fused kernel's grid exactly
// (`laiath_matvec_f32w_bf16io_m_esimd_k32_ab`, element_wise_int4.cpp):
// nd_range<2>(range<2>(m, 2*nrows*K_SPLIT), range<2>(1, K_SPLIT)), with
// `which = row_group / nrows` selecting alpha(0) vs beta(1). ONE launch computes
// both projections. Per-work-item reuses the existing, already-verified
// `q4k_block_dot_bf16in_accum` dequant helper (affine Q4_K, dmin preserved).
//
// K-split is BLOCK-granular: Q4_K super-blocks are QK_K(256)-wide and cannot be
// sub-split, so K_SPLIT is capped at blocks_per_row. For the 2048-wide GDN
// projection that is 8 blocks → K_SPLIT=8 (the finest block-aligned analog of
// the reference's K_SPLIT=16, which is structurally impossible here). Because
// K_SPLIT differs from the 2-launch path (K_SPLIT=2), the float reduction order
// differs → output is within K-quant tolerance of the 2-launch path, NOT
// bit-exact (accepted, Option A).
// ============================================================================
template<int K_SPLIT, typename OutputT>
static inline void submit_q4_k_soa_fused_ab_m(
    sycl::queue& queue,
    const sycl::half* a_d, const sycl::half* a_dmin, const uint8_t* a_sc, const uint8_t* a_qs,
    const sycl::half* b_d, const sycl::half* b_dmin, const uint8_t* b_sc, const uint8_t* b_qs,
    const uint16_t* input,      // [m, ncols] bf16
    OutputT* alpha_out,         // [m, nrows]
    OutputT* beta_out,          // [m, nrows]
    int nrows, int ncols, int m)
{
    using sycl::ext::oneapi::bfloat16;
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    const int blocks_per_row    = ncols / QK_K;
    const int blocks_per_thread = blocks_per_row / K_SPLIT;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(
                sycl::range<2>((size_t)m, (size_t)2 * nrows * K_SPLIT),
                sycl::range<2>(1, K_SPLIT)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                constexpr uint32_t SLM_SIZE = K_SPLIT * (uint32_t)sizeof(float);
                slm_init(SLM_SIZE);

                const int t         = (int)it.get_group(0);
                const int row_group = (int)it.get_group(1);
                const int which     = row_group / nrows;   // 0 = alpha, 1 = beta
                const int row       = row_group % nrows;
                const int k_tid     = (int)it.get_local_id(1);

                const sycl::half* d_base    = (which == 0) ? a_d    : b_d;
                const sycl::half* dmin_base = (which == 0) ? a_dmin : b_dmin;
                const uint8_t*    sc_base   = (which == 0) ? a_sc   : b_sc;
                const uint8_t*    qs_base   = (which == 0) ? a_qs   : b_qs;
                OutputT*          out       = (which == 0) ? alpha_out : beta_out;

                const int blk_start = k_tid * blocks_per_thread;
                const int blk_end   = blk_start + blocks_per_thread;
                const bfloat16* in_ptr = reinterpret_cast<const bfloat16*>(
                    input + (size_t)t * ncols);

                simd<float, 32> acc = 0.0f;
                for (int blk = blk_start; blk < blk_end; blk++) {
                    const int col = blk * QK_K;
                    const uint8_t* qs_p =
                        qs_base + (size_t)row * blocks_per_row * 128 + (size_t)blk * 128;
                    simd<uint8_t, 64> qs_a = block_load<uint8_t, 64>(qs_p + 0);
                    simd<uint8_t, 64> qs_b = block_load<uint8_t, 64>(qs_p + 64);
                    const uint8_t* sc_p =
                        sc_base + (size_t)row * blocks_per_row * 12 + (size_t)blk * 12;
                    float dv    = (float)(d_base   [(size_t)row * blocks_per_row + blk]);
                    float dminv = (float)(dmin_base[(size_t)row * blocks_per_row + blk]);
                    simd<float, 64> x0 = block_load<bfloat16, 64>(in_ptr + col + 0 * 64);
                    simd<float, 64> x1 = block_load<bfloat16, 64>(in_ptr + col + 1 * 64);
                    simd<float, 64> x2 = block_load<bfloat16, 64>(in_ptr + col + 2 * 64);
                    simd<float, 64> x3 = block_load<bfloat16, 64>(in_ptr + col + 3 * 64);
                    q4k_block_dot_bf16in_accum(
                        sc_p, qs_a, qs_b, dv, dminv, x0, x1, x2, x3, acc);
                }

                float partial = detail::sum<float, float, 32>(acc);
                uint32_t slm_off = (uint32_t)k_tid * (uint32_t)sizeof(float);
                slm_block_store<float, 1>(slm_off, simd<float, 1>(partial));
                barrier();

                if (k_tid == 0) {
                    float full;
                    if constexpr (K_SPLIT == 1) {
                        full = partial;
                    } else {
                        simd<float, K_SPLIT> parts = slm_block_load<float, K_SPLIT>(0);
                        full = detail::sum<float, float, K_SPLIT>(parts);
                    }
                    if constexpr (bf16_out) {
                        bfloat16 bv = static_cast<bfloat16>(full);
                        ((uint16_t*)out)[(size_t)t * nrows + row] =
                            sycl::bit_cast<uint16_t>(bv);
                    } else {
                        ((float*)out)[(size_t)t * nrows + row] = full;
                    }
                }
            });
    });
}

template<typename OutputT>
static inline int dispatch_q4_k_soa_fused_ab_m(
    sycl::queue& queue,
    const sycl::half* a_d, const sycl::half* a_dmin, const uint8_t* a_sc, const uint8_t* a_qs,
    const sycl::half* b_d, const sycl::half* b_dmin, const uint8_t* b_sc, const uint8_t* b_qs,
    const uint16_t* input, OutputT* alpha_out, OutputT* beta_out,
    int nrows, int ncols, int m)
{
    const int bpr = ncols / QK_K;
    if (bpr <= 0 || (ncols % QK_K) != 0 || m <= 0) return -1;
    // Block-aligned K-split (Q4_K super-blocks cannot be sub-split).
    if (bpr % 8 == 0) {
        submit_q4_k_soa_fused_ab_m<8, OutputT>(
            queue, a_d, a_dmin, a_sc, a_qs, b_d, b_dmin, b_sc, b_qs,
            input, alpha_out, beta_out, nrows, ncols, m);
    } else if (bpr % 4 == 0) {
        submit_q4_k_soa_fused_ab_m<4, OutputT>(
            queue, a_d, a_dmin, a_sc, a_qs, b_d, b_dmin, b_sc, b_qs,
            input, alpha_out, beta_out, nrows, ncols, m);
    } else if (bpr % 2 == 0) {
        submit_q4_k_soa_fused_ab_m<2, OutputT>(
            queue, a_d, a_dmin, a_sc, a_qs, b_d, b_dmin, b_sc, b_qs,
            input, alpha_out, beta_out, nrows, ncols, m);
    } else {
        submit_q4_k_soa_fused_ab_m<1, OutputT>(
            queue, a_d, a_dmin, a_sc, a_qs, b_d, b_dmin, b_sc, b_qs,
            input, alpha_out, beta_out, nrows, ncols, m);
    }
    return 0;
}

// Public FFI: fused Q4_K SOA alpha+beta, bf16 input [m,ncols] -> f32 out [m,nrows] each.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_k_soa_ab_bf16in_m(
    const void* a_d_base, const void* a_dmin_base, const void* a_scales_base, const void* a_qs_base,
    const void* b_d_base, const void* b_dmin_base, const void* b_scales_base, const void* b_qs_base,
    const uint16_t* input, float* alpha_out, float* beta_out,
    int nrows, int ncols, int m)
{
    try {
        auto& queue = get_queue();
        return dispatch_q4_k_soa_fused_ab_m<float>(
            queue,
            (const sycl::half*)a_d_base, (const sycl::half*)a_dmin_base,
            (const uint8_t*)a_scales_base, (const uint8_t*)a_qs_base,
            (const sycl::half*)b_d_base, (const sycl::half*)b_dmin_base,
            (const uint8_t*)b_scales_base, (const uint8_t*)b_qs_base,
            input, alpha_out, beta_out, nrows, ncols, m);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_ab_bf16in_m error: %s\n", e.what());
        return -1;
    }
}

// Public FFI: fused Q4_K SOA alpha+beta, bf16 input [m,ncols] -> bf16 out [m,nrows] each.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_k_soa_ab_bf16io_m(
    const void* a_d_base, const void* a_dmin_base, const void* a_scales_base, const void* a_qs_base,
    const void* b_d_base, const void* b_dmin_base, const void* b_scales_base, const void* b_qs_base,
    const uint16_t* input, uint16_t* alpha_out, uint16_t* beta_out,
    int nrows, int ncols, int m)
{
    try {
        auto& queue = get_queue();
        return dispatch_q4_k_soa_fused_ab_m<uint16_t>(
            queue,
            (const sycl::half*)a_d_base, (const sycl::half*)a_dmin_base,
            (const uint8_t*)a_scales_base, (const uint8_t*)a_qs_base,
            (const sycl::half*)b_d_base, (const sycl::half*)b_dmin_base,
            (const uint8_t*)b_scales_base, (const uint8_t*)b_qs_base,
            input, alpha_out, beta_out, nrows, ncols, m);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_ab_bf16io_m error: %s\n", e.what());
        return -1;
    }
}

// ============================================================================
// Fused K/V attention projection, seq=1 decode, single q.submit.
//
// Mirrors the Q8_0 fused K/V kernel's grid (`submit_q8_0_soa_bf16in_kv`):
// global = 2*num_groups groups, `which = group_id / num_groups` selects K(0)/V(1),
// each half writes its own output. Reuses the exact seq=1 tiling (ROWS/VL/K_SPLIT)
// and per-block helpers of `submit_q4_k_soa_bf16in` / `submit_q6_k_soa_bf16in`.
// The K-split matches the per-projection path (K_SPLIT=2), so the reduction
// order is the same source-math as the 2-launch fallback; agreement is ~1
// float32 ULP (IGC FMA-contraction can differ by kernel context, so this is
// within-tolerance, not guaranteed bit-identical).
//
// Two combos for Qwen3.6-pruned-v2 FA layers: K is always Q4_K; V is Q4_K
// (blocks 11/15/23/27) or Q6_K (blocks 3/7/19/31/35/39).
// ============================================================================
template<int ROWS, int VL, int K_SPLIT, typename OutputT>
static inline void submit_q4k_q4k_soa_bf16in_kv(
    sycl::queue& queue,
    const sycl::half* k_d, const sycl::half* k_dmin, const uint8_t* k_sc, const uint8_t* k_qs,
    const sycl::half* v_d, const sycl::half* v_dmin, const uint8_t* v_sc, const uint8_t* v_qs,
    const uint16_t* input, OutputT* k_out, OutputT* v_out,
    int nrows, int ncols)
{
    constexpr int BLOCKS_PER_ITER = VL / QK_K;
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    const int blocks_per_row = ncols / QK_K;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    const int global_size    = 2 * num_groups * local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = ROWS * K_SPLIT * (int)sizeof(float);
                slm_init(SLM_SIZE);
                const int local_id = (int)it.get_local_id(0);
                const int group_id = (int)it.get_group(0);
                const int which    = group_id / num_groups;   // 0 = K, 1 = V
                const int wg       = group_id % num_groups;
                const int n_start  = wg * ROWS;
                if (n_start >= nrows) return;
                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                const sycl::half* d_base    = (which == 0) ? k_d    : v_d;
                const sycl::half* dmin_base = (which == 0) ? k_dmin : v_dmin;
                const uint8_t*    sc_base   = (which == 0) ? k_sc   : v_sc;
                const uint8_t*    qs_base   = (which == 0) ? k_qs   : v_qs;
                OutputT*          output    = (which == 0) ? k_out  : v_out;

                simd<float, 32> acc = 0.0f;
                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;
                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / QK_K;
                            using sycl::ext::oneapi::bfloat16;
                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                const int blk = blk_base + b;
                                const uint8_t* qs_p = qs_base + (size_t)n * blocks_per_row * 128 + blk * 128;
                                simd<uint8_t, 64> qs_a = block_load<uint8_t, 64>(qs_p + 0);
                                simd<uint8_t, 64> qs_b = block_load<uint8_t, 64>(qs_p + 64);
                                const uint8_t* sc_p = sc_base + (size_t)n * blocks_per_row * 12 + blk * 12;
                                float dv    = (float)(d_base   [(size_t)n * blocks_per_row + blk]);
                                float dminv = (float)(dmin_base[(size_t)n * blocks_per_row + blk]);
                                const bfloat16* ib = reinterpret_cast<const bfloat16*>(input + k_base + b * QK_K);
                                simd<float, 64> x0 = block_load<bfloat16, 64>(ib + 0 * 64);
                                simd<float, 64> x1 = block_load<bfloat16, 64>(ib + 1 * 64);
                                simd<float, 64> x2 = block_load<bfloat16, 64>(ib + 2 * 64);
                                simd<float, 64> x3 = block_load<bfloat16, 64>(ib + 3 * 64);
                                q4k_block_dot_bf16in_accum(sc_p, qs_a, qs_b, dv, dminv, x0, x1, x2, x3, acc);
                            }
                        }
                    }
                }
                float partial = detail::sum<float, float, 32>(acc);
                if (row_tid < ROWS) {
                    uint32_t slm_off = (row_tid * K_SPLIT + k_tid) * (uint32_t)sizeof(float);
                    slm_block_store<float, 1>(slm_off, simd<float, 1>(partial));
                }
                barrier();
                if (k_tid == 0 && row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        uint32_t slm_base = row_tid * K_SPLIT * (uint32_t)sizeof(float);
                        float result;
                        if constexpr (K_SPLIT == 1) {
                            result = slm_block_load<float, 1>(slm_base)[0];
                        } else if constexpr (K_SPLIT == 2) {
                            simd<float, 2> r = slm_block_load<float, 2>(slm_base); result = r[0] + r[1];
                        } else {
                            simd<float, K_SPLIT> r = slm_block_load<float, K_SPLIT>(slm_base);
                            result = reduce<float>(r, std::plus<>());
                        }
                        if constexpr (bf16_out) {
                            using sycl::ext::oneapi::bfloat16;
                            ((uint16_t*)output)[n] = sycl::bit_cast<uint16_t>(static_cast<bfloat16>(result));
                        } else {
                            ((float*)output)[n] = result;
                        }
                    }
                }
            });
    });
}

template<int ROWS, int VL, int K_SPLIT, typename OutputT>
static inline void submit_q4k_q6k_soa_bf16in_kv(
    sycl::queue& queue,
    const sycl::half* k_d, const sycl::half* k_dmin, const uint8_t* k_sc, const uint8_t* k_qs,
    const uint8_t* v_ql, const uint8_t* v_qh, const int8_t* v_sc, const sycl::half* v_d,
    const uint16_t* input, OutputT* k_out, OutputT* v_out,
    int nrows, int ncols)
{
    constexpr int BLOCKS_PER_ITER = VL / QK_K;
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    const int blocks_per_row = ncols / QK_K;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    const int global_size    = 2 * num_groups * local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = ROWS * K_SPLIT * (int)sizeof(float);
                slm_init(SLM_SIZE);
                const int local_id = (int)it.get_local_id(0);
                const int group_id = (int)it.get_group(0);
                const int which    = group_id / num_groups;   // 0 = K (Q4_K), 1 = V (Q6_K)
                const int wg       = group_id % num_groups;
                const int n_start  = wg * ROWS;
                if (n_start >= nrows) return;
                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;
                OutputT* output = (which == 0) ? k_out : v_out;

                simd<float, 32> acc = 0.0f;
                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;
                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / QK_K;
                            using sycl::ext::oneapi::bfloat16;
                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                const int blk = blk_base + b;
                                const bfloat16* ib = reinterpret_cast<const bfloat16*>(input + k_base + b * QK_K);
                                simd<float, 64> x0 = block_load<bfloat16, 64>(ib + 0 * 64);
                                simd<float, 64> x1 = block_load<bfloat16, 64>(ib + 1 * 64);
                                simd<float, 64> x2 = block_load<bfloat16, 64>(ib + 2 * 64);
                                simd<float, 64> x3 = block_load<bfloat16, 64>(ib + 3 * 64);
                                if (which == 0) {
                                    // K: Q4_K
                                    const uint8_t* qs_p = k_qs + (size_t)n * blocks_per_row * 128 + blk * 128;
                                    simd<uint8_t, 64> qs_a = block_load<uint8_t, 64>(qs_p + 0);
                                    simd<uint8_t, 64> qs_b = block_load<uint8_t, 64>(qs_p + 64);
                                    const uint8_t* sc_p = k_sc + (size_t)n * blocks_per_row * 12 + blk * 12;
                                    float dv    = (float)(k_d   [(size_t)n * blocks_per_row + blk]);
                                    float dminv = (float)(k_dmin[(size_t)n * blocks_per_row + blk]);
                                    q4k_block_dot_bf16in_accum(sc_p, qs_a, qs_b, dv, dminv, x0, x1, x2, x3, acc);
                                } else {
                                    // V: Q6_K
                                    const uint8_t* ql_p = v_ql + (size_t)n * blocks_per_row * 128 + blk * 128;
                                    const uint8_t* qh_p = v_qh + (size_t)n * blocks_per_row * 64  + blk *  64;
                                    const int8_t*  sc_p = v_sc + (size_t)n * blocks_per_row * 16  + blk * 16;
                                    float d6 = (float)(v_d[(size_t)n * blocks_per_row + blk]);
                                    simd<uint8_t, 64> ql_a = block_load<uint8_t, 64>(ql_p + 0);
                                    simd<uint8_t, 64> ql_b = block_load<uint8_t, 64>(ql_p + 64);
                                    simd<uint8_t, 64> qh   = block_load<uint8_t, 64>(qh_p);
                                    q6k_block_dot_bf16in_accum(ql_a, ql_b, qh, sc_p, d6, x0, x1, x2, x3, acc);
                                }
                            }
                        }
                    }
                }
                float partial = detail::sum<float, float, 32>(acc);
                if (row_tid < ROWS) {
                    uint32_t slm_off = (row_tid * K_SPLIT + k_tid) * (uint32_t)sizeof(float);
                    slm_block_store<float, 1>(slm_off, simd<float, 1>(partial));
                }
                barrier();
                if (k_tid == 0 && row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        uint32_t slm_base = row_tid * K_SPLIT * (uint32_t)sizeof(float);
                        float result;
                        if constexpr (K_SPLIT == 1) {
                            result = slm_block_load<float, 1>(slm_base)[0];
                        } else if constexpr (K_SPLIT == 2) {
                            simd<float, 2> r = slm_block_load<float, 2>(slm_base); result = r[0] + r[1];
                        } else {
                            simd<float, K_SPLIT> r = slm_block_load<float, K_SPLIT>(slm_base);
                            result = reduce<float>(r, std::plus<>());
                        }
                        if constexpr (bf16_out) {
                            using sycl::ext::oneapi::bfloat16;
                            ((uint16_t*)output)[n] = sycl::bit_cast<uint16_t>(static_cast<bfloat16>(result));
                        } else {
                            ((float*)output)[n] = result;
                        }
                    }
                }
            });
    });
}

// Public FFI: fused K/V (K=Q4_K, V=Q4_K), bf16 input [ncols] → f32 out [nrows] each.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv(
    const void* k_d, const void* k_dmin, const void* k_scales, const void* k_qs,
    const void* v_d, const void* v_dmin, const void* v_scales, const void* v_qs,
    const uint16_t* input, float* k_out, float* v_out,
    int nrows, int ncols)
{
    try {
        if ((ncols % QK_K) != 0 || ncols <= 0) { std::fprintf(stderr, "[LAIATH] q4k_q4k_kv: bad ncols=%d\n", ncols); return -1; }
        auto& queue = get_queue();
        const sycl::half* kd = (const sycl::half*)k_d; const sycl::half* kdm = (const sycl::half*)k_dmin;
        const uint8_t* ksc = (const uint8_t*)k_scales; const uint8_t* kqs = (const uint8_t*)k_qs;
        const sycl::half* vd = (const sycl::half*)v_d; const sycl::half* vdm = (const sycl::half*)v_dmin;
        const uint8_t* vsc = (const uint8_t*)v_scales; const uint8_t* vqs = (const uint8_t*)v_qs;
        if (ncols >= 4096 && (ncols % 2048) == 0) {
            submit_q4k_q4k_soa_bf16in_kv<4, 512, 4, float>(queue, kd,kdm,ksc,kqs, vd,vdm,vsc,vqs, input, k_out, v_out, nrows, ncols);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_q4k_q4k_soa_bf16in_kv<4, 512, 2, float>(queue, kd,kdm,ksc,kqs, vd,vdm,vsc,vqs, input, k_out, v_out, nrows, ncols);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_q4k_q4k_soa_bf16in_kv<4, 512, 1, float>(queue, kd,kdm,ksc,kqs, vd,vdm,vsc,vqs, input, k_out, v_out, nrows, ncols);
        } else {
            submit_q4k_q4k_soa_bf16in_kv<4, 256, 1, float>(queue, kd,kdm,ksc,kqs, vd,vdm,vsc,vqs, input, k_out, v_out, nrows, ncols);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4k_q4k_kv error: %s\n", e.what());
        return -1;
    }
}

// Public FFI: fused K/V (K=Q4_K, V=Q6_K), bf16 input [ncols] → f32 out [nrows] each.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv(
    const void* k_d, const void* k_dmin, const void* k_scales, const void* k_qs,
    const void* v_ql, const void* v_qh, const void* v_scales, const void* v_d,
    const uint16_t* input, float* k_out, float* v_out,
    int nrows, int ncols)
{
    try {
        if ((ncols % QK_K) != 0 || ncols <= 0) { std::fprintf(stderr, "[LAIATH] q4k_q6k_kv: bad ncols=%d\n", ncols); return -1; }
        auto& queue = get_queue();
        const sycl::half* kd = (const sycl::half*)k_d; const sycl::half* kdm = (const sycl::half*)k_dmin;
        const uint8_t* ksc = (const uint8_t*)k_scales; const uint8_t* kqs = (const uint8_t*)k_qs;
        const uint8_t* vql = (const uint8_t*)v_ql; const uint8_t* vqh = (const uint8_t*)v_qh;
        const int8_t* vsc = (const int8_t*)v_scales; const sycl::half* vd = (const sycl::half*)v_d;
        if (ncols >= 4096 && (ncols % 2048) == 0) {
            submit_q4k_q6k_soa_bf16in_kv<4, 512, 4, float>(queue, kd,kdm,ksc,kqs, vql,vqh,vsc,vd, input, k_out, v_out, nrows, ncols);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_q4k_q6k_soa_bf16in_kv<4, 512, 2, float>(queue, kd,kdm,ksc,kqs, vql,vqh,vsc,vd, input, k_out, v_out, nrows, ncols);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_q4k_q6k_soa_bf16in_kv<4, 512, 1, float>(queue, kd,kdm,ksc,kqs, vql,vqh,vsc,vd, input, k_out, v_out, nrows, ncols);
        } else {
            submit_q4k_q6k_soa_bf16in_kv<4, 256, 1, float>(queue, kd,kdm,ksc,kqs, vql,vqh,vsc,vd, input, k_out, v_out, nrows, ncols);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4k_q6k_kv error: %s\n", e.what());
        return -1;
    }
}

// ============================================================================
// FIX11 (S3 quality): decode-order m-row fused K/V forms, any m >= 1 (FIX16-K
// lifted the old 128-row bound).
//
// Contract: ONE launch for K+V of m rows; row r's f32 k_out/v_out is bit-equal
// to the shipped 1-row `_kv` kernel of the same pair run on input row r alone
// (the seq=1 decode producer). Each lambda body below is the 1-row body of
// `submit_q8_0_soa_bf16in_kv` / `submit_q4k_q4k_soa_bf16in_kv` /
// `submit_q4k_q6k_soa_bf16in_kv` token for token: same rung (chosen by ncols
// through the 1-row ladder of its FFI), same `which` select, same helper call,
// accumulator, `detail::sum<32>` and SLM tail. The only additions: a grid
// dimension m (tok = group_id / (2*num_groups), outermost) and the row offset
// into input / k_out / v_out.
//
// Reuse before new (rejected):
//  - an order flag on the `_kv_m` kernels: their `_m` rung ladder differs from
//    the 1-row ladder (Q8_0 at ncols % 4096 == 0, RT-159) and their acceptance
//    gate binds them to the 2-launch order (utils.rs, quant_matvec_bf16in_kv_fused_m);
//  - templating the 1-row kernels on an m axis: recompiles the decode kernel
//    that the frozen decode reference (DA-19) is measured on.
// Weight passes: every token's work-groups stream the full K and V weight set,
// so a call reads the weights m times (the `_m` kernels read them once per
// M_SUB split of m, cpp `dispatch_q4_k_bf16in_m`; RT-166 perf cost, measured
// by the S3-perf child, not here).
// ============================================================================
template<int ROWS, int VL, int K_SPLIT>
static inline void submit_q8_0_soa_bf16in_kv_decode_order_m(
    sycl::queue& queue,
    const sycl::half* k_scales, const int8_t* k_values,
    const sycl::half* v_scales, const int8_t* v_values,
    const uint16_t* input,
    float* k_out, float* v_out,
    int nrows, int ncols, int m)
{
    constexpr int BLOCKS_PER_ITER = VL / QK8_0;
    const int blocks_per_row = ncols / QK8_0;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    // FIX16-K: size_t grid (no m bound; see the file-head note).
    const size_t global_size = (size_t)m * 2 * (size_t)num_groups * (size_t)local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = ROWS * K_SPLIT * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id = (int)it.get_local_id(0);
                const int group_all = (int)it.get_group(0);
                const int tok      = group_all / (2 * num_groups);
                const int group_id = group_all % (2 * num_groups);
                const uint16_t* in_row = input + (size_t)tok * ncols;
                const int which    = group_id / num_groups;    // 0=K, 1=V
                const int wg_in_kv = group_id % num_groups;
                const int n_start  = wg_in_kv * ROWS;
                if (n_start >= nrows) return;

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                const sycl::half* scales = (which == 0) ? k_scales : v_scales;
                const int8_t*     values = (which == 0) ? k_values : v_values;
                float*            output = ((which == 0) ? k_out    : v_out) + (size_t)tok * nrows;

                simd<float, 8> partial_sums = 0.0f;
                int acc_idx = 0;

                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / QK8_0;

                            simd<float, VL> in_f;
                            #pragma unroll
                            for (int c = 0; c < VL / 64; c++) {
                                simd<uint16_t, 64> raw = block_load<uint16_t, 64>(
                                    (const uint16_t*)in_row + k_base + c * 64);
                                simd<uint32_t, 64> bits = raw;
                                bits = bits << 16;
                                in_f.template select<64, 1>(c * 64) =
                                    bits.template bit_cast_view<float>();
                            }

                            simd<int8_t, VL> qv =
                                block_load<int8_t, VL>(
                                    values + (size_t)n * blocks_per_row * QK8_0 + blk_base * QK8_0);

                            simd<sycl::half, BLOCKS_PER_ITER> sc_h =
                                block_load<sycl::half, BLOCKS_PER_ITER>(
                                    scales + (size_t)n * blocks_per_row + blk_base);

                            simd<float, VL> w_f;
                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                sycl::half sh = sc_h[b];
                                float d = (float)sh;
                                simd<int8_t, QK8_0> qs =
                                    qv.template select<QK8_0, 1>(b * QK8_0);
                                simd<float, QK8_0> wblk = convert<float>(qs) * d;
                                w_f.template select<QK8_0, 1>(b * QK8_0) = wblk;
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
                        output[n] = result;
                    }
                }
            });
    });
}

template<int ROWS, int VL, int K_SPLIT, typename OutputT>
static inline void submit_q4k_q4k_soa_bf16in_kv_decode_order_m(
    sycl::queue& queue,
    const sycl::half* k_d, const sycl::half* k_dmin, const uint8_t* k_sc, const uint8_t* k_qs,
    const sycl::half* v_d, const sycl::half* v_dmin, const uint8_t* v_sc, const uint8_t* v_qs,
    const uint16_t* input, OutputT* k_out, OutputT* v_out,
    int nrows, int ncols, int m)
{
    constexpr int BLOCKS_PER_ITER = VL / QK_K;
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    const int blocks_per_row = ncols / QK_K;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    // FIX16-K: size_t grid (no m bound; see the file-head note).
    const size_t global_size = (size_t)m * 2 * (size_t)num_groups * (size_t)local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = ROWS * K_SPLIT * (int)sizeof(float);
                slm_init(SLM_SIZE);
                const int local_id = (int)it.get_local_id(0);
                const int group_all = (int)it.get_group(0);
                const int tok      = group_all / (2 * num_groups);
                const int group_id = group_all % (2 * num_groups);
                const uint16_t* in_row = input + (size_t)tok * ncols;
                const int which    = group_id / num_groups;   // 0 = K, 1 = V
                const int wg       = group_id % num_groups;
                const int n_start  = wg * ROWS;
                if (n_start >= nrows) return;
                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                const sycl::half* d_base    = (which == 0) ? k_d    : v_d;
                const sycl::half* dmin_base = (which == 0) ? k_dmin : v_dmin;
                const uint8_t*    sc_base   = (which == 0) ? k_sc   : v_sc;
                const uint8_t*    qs_base   = (which == 0) ? k_qs   : v_qs;
                OutputT*          output    = ((which == 0) ? k_out  : v_out) + (size_t)tok * nrows;

                simd<float, 32> acc = 0.0f;
                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;
                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / QK_K;
                            using sycl::ext::oneapi::bfloat16;
                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                const int blk = blk_base + b;
                                const uint8_t* qs_p = qs_base + (size_t)n * blocks_per_row * 128 + blk * 128;
                                simd<uint8_t, 64> qs_a = block_load<uint8_t, 64>(qs_p + 0);
                                simd<uint8_t, 64> qs_b = block_load<uint8_t, 64>(qs_p + 64);
                                const uint8_t* sc_p = sc_base + (size_t)n * blocks_per_row * 12 + blk * 12;
                                float dv    = (float)(d_base   [(size_t)n * blocks_per_row + blk]);
                                float dminv = (float)(dmin_base[(size_t)n * blocks_per_row + blk]);
                                const bfloat16* ib = reinterpret_cast<const bfloat16*>(in_row + k_base + b * QK_K);
                                simd<float, 64> x0 = block_load<bfloat16, 64>(ib + 0 * 64);
                                simd<float, 64> x1 = block_load<bfloat16, 64>(ib + 1 * 64);
                                simd<float, 64> x2 = block_load<bfloat16, 64>(ib + 2 * 64);
                                simd<float, 64> x3 = block_load<bfloat16, 64>(ib + 3 * 64);
                                q4k_block_dot_bf16in_accum(sc_p, qs_a, qs_b, dv, dminv, x0, x1, x2, x3, acc);
                            }
                        }
                    }
                }
                float partial = detail::sum<float, float, 32>(acc);
                if (row_tid < ROWS) {
                    uint32_t slm_off = (row_tid * K_SPLIT + k_tid) * (uint32_t)sizeof(float);
                    slm_block_store<float, 1>(slm_off, simd<float, 1>(partial));
                }
                barrier();
                if (k_tid == 0 && row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        uint32_t slm_base = row_tid * K_SPLIT * (uint32_t)sizeof(float);
                        float result;
                        if constexpr (K_SPLIT == 1) {
                            result = slm_block_load<float, 1>(slm_base)[0];
                        } else if constexpr (K_SPLIT == 2) {
                            simd<float, 2> r = slm_block_load<float, 2>(slm_base); result = r[0] + r[1];
                        } else {
                            simd<float, K_SPLIT> r = slm_block_load<float, K_SPLIT>(slm_base);
                            result = reduce<float>(r, std::plus<>());
                        }
                        if constexpr (bf16_out) {
                            using sycl::ext::oneapi::bfloat16;
                            ((uint16_t*)output)[n] = sycl::bit_cast<uint16_t>(static_cast<bfloat16>(result));
                        } else {
                            ((float*)output)[n] = result;
                        }
                    }
                }
            });
    });
}

template<int ROWS, int VL, int K_SPLIT, typename OutputT>
static inline void submit_q4k_q6k_soa_bf16in_kv_decode_order_m(
    sycl::queue& queue,
    const sycl::half* k_d, const sycl::half* k_dmin, const uint8_t* k_sc, const uint8_t* k_qs,
    const uint8_t* v_ql, const uint8_t* v_qh, const int8_t* v_sc, const sycl::half* v_d,
    const uint16_t* input, OutputT* k_out, OutputT* v_out,
    int nrows, int ncols, int m)
{
    constexpr int BLOCKS_PER_ITER = VL / QK_K;
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    const int blocks_per_row = ncols / QK_K;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    // FIX16-K: size_t grid (no m bound; see the file-head note).
    const size_t global_size = (size_t)m * 2 * (size_t)num_groups * (size_t)local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = ROWS * K_SPLIT * (int)sizeof(float);
                slm_init(SLM_SIZE);
                const int local_id = (int)it.get_local_id(0);
                const int group_all = (int)it.get_group(0);
                const int tok      = group_all / (2 * num_groups);
                const int group_id = group_all % (2 * num_groups);
                const uint16_t* in_row = input + (size_t)tok * ncols;
                const int which    = group_id / num_groups;   // 0 = K (Q4_K), 1 = V (Q6_K)
                const int wg       = group_id % num_groups;
                const int n_start  = wg * ROWS;
                if (n_start >= nrows) return;
                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;
                OutputT* output = ((which == 0) ? k_out : v_out) + (size_t)tok * nrows;

                simd<float, 32> acc = 0.0f;
                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;
                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / QK_K;
                            using sycl::ext::oneapi::bfloat16;
                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                const int blk = blk_base + b;
                                const bfloat16* ib = reinterpret_cast<const bfloat16*>(in_row + k_base + b * QK_K);
                                simd<float, 64> x0 = block_load<bfloat16, 64>(ib + 0 * 64);
                                simd<float, 64> x1 = block_load<bfloat16, 64>(ib + 1 * 64);
                                simd<float, 64> x2 = block_load<bfloat16, 64>(ib + 2 * 64);
                                simd<float, 64> x3 = block_load<bfloat16, 64>(ib + 3 * 64);
                                if (which == 0) {
                                    // K: Q4_K
                                    const uint8_t* qs_p = k_qs + (size_t)n * blocks_per_row * 128 + blk * 128;
                                    simd<uint8_t, 64> qs_a = block_load<uint8_t, 64>(qs_p + 0);
                                    simd<uint8_t, 64> qs_b = block_load<uint8_t, 64>(qs_p + 64);
                                    const uint8_t* sc_p = k_sc + (size_t)n * blocks_per_row * 12 + blk * 12;
                                    float dv    = (float)(k_d   [(size_t)n * blocks_per_row + blk]);
                                    float dminv = (float)(k_dmin[(size_t)n * blocks_per_row + blk]);
                                    q4k_block_dot_bf16in_accum(sc_p, qs_a, qs_b, dv, dminv, x0, x1, x2, x3, acc);
                                } else {
                                    // V: Q6_K
                                    const uint8_t* ql_p = v_ql + (size_t)n * blocks_per_row * 128 + blk * 128;
                                    const uint8_t* qh_p = v_qh + (size_t)n * blocks_per_row * 64  + blk *  64;
                                    const int8_t*  sc_p = v_sc + (size_t)n * blocks_per_row * 16  + blk * 16;
                                    float d6 = (float)(v_d[(size_t)n * blocks_per_row + blk]);
                                    simd<uint8_t, 64> ql_a = block_load<uint8_t, 64>(ql_p + 0);
                                    simd<uint8_t, 64> ql_b = block_load<uint8_t, 64>(ql_p + 64);
                                    simd<uint8_t, 64> qh   = block_load<uint8_t, 64>(qh_p);
                                    q6k_block_dot_bf16in_accum(ql_a, ql_b, qh, sc_p, d6, x0, x1, x2, x3, acc);
                                }
                            }
                        }
                    }
                }
                float partial = detail::sum<float, float, 32>(acc);
                if (row_tid < ROWS) {
                    uint32_t slm_off = (row_tid * K_SPLIT + k_tid) * (uint32_t)sizeof(float);
                    slm_block_store<float, 1>(slm_off, simd<float, 1>(partial));
                }
                barrier();
                if (k_tid == 0 && row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        uint32_t slm_base = row_tid * K_SPLIT * (uint32_t)sizeof(float);
                        float result;
                        if constexpr (K_SPLIT == 1) {
                            result = slm_block_load<float, 1>(slm_base)[0];
                        } else if constexpr (K_SPLIT == 2) {
                            simd<float, 2> r = slm_block_load<float, 2>(slm_base); result = r[0] + r[1];
                        } else {
                            simd<float, K_SPLIT> r = slm_block_load<float, K_SPLIT>(slm_base);
                            result = reduce<float>(r, std::plus<>());
                        }
                        if constexpr (bf16_out) {
                            using sycl::ext::oneapi::bfloat16;
                            ((uint16_t*)output)[n] = sycl::bit_cast<uint16_t>(static_cast<bfloat16>(result));
                        } else {
                            ((float*)output)[n] = result;
                        }
                    }
                }
            });
    });
}

// Public FFI: decode-order m-row fused K/V (K=Q8_0, V=Q8_0). Rung ladder = the 1-row
// `laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv` ladder. input [m, ncols] bf16,
// k_out/v_out [m, nrows] f32. Any m >= 1 (FIX16-K); m <= 0 -> -1.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_decode_order_m(
    const void* k_scales_base, const void* k_values_base,
    const void* v_scales_base, const void* v_values_base,
    const uint16_t* input,
    float* k_out, float* v_out,
    int nrows, int ncols, int m)
{
    try {
        // FIX16-K: no upper m bound (was LAIATH_SOA_M_GRID_MAX = 128): m is the
        // outermost grid dimension (one token per K/V work-group set, size_t
        // grid); row r stays the 1-row `_kv` body on input row r (C-RILIFT).
        if (m <= 0) { std::fprintf(stderr, "[LAIATH] q8_0_kv_decode_order_m: bad m=%d\n", m); return -1; }
        auto& queue = get_queue();
        const sycl::half* ks = (const sycl::half*)k_scales_base;
        const int8_t*     kv = (const int8_t*)k_values_base;
        const sycl::half* vs = (const sycl::half*)v_scales_base;
        const int8_t*     vv = (const int8_t*)v_values_base;

        if (ncols >= 4096 && (ncols % 2048) == 0) {
            submit_q8_0_soa_bf16in_kv_decode_order_m<4, 512, 4>(queue, ks, kv, vs, vv, input, k_out, v_out, nrows, ncols, m);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_q8_0_soa_bf16in_kv_decode_order_m<4, 512, 2>(queue, ks, kv, vs, vv, input, k_out, v_out, nrows, ncols, m);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_q8_0_soa_bf16in_kv_decode_order_m<4, 256, 2>(queue, ks, kv, vs, vv, input, k_out, v_out, nrows, ncols, m);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_q8_0_soa_bf16in_kv_decode_order_m<4, 256, 1>(queue, ks, kv, vs, vv, input, k_out, v_out, nrows, ncols, m);
        } else {
            std::fprintf(stderr, "[LAIATH] q8_0_kv_decode_order_m: unsupported ncols=%d\n", ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_kv_decode_order_m error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_kv_decode_order_m error: %s\n", e.what());
        return -1;
    }
}

// Public FFI: decode-order m-row fused K/V (K=Q4_K, V=Q4_K). Rung ladder = the 1-row
// `laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv` ladder. Any m >= 1 (FIX16-K).
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_decode_order_m(
    const void* k_d, const void* k_dmin, const void* k_scales, const void* k_qs,
    const void* v_d, const void* v_dmin, const void* v_scales, const void* v_qs,
    const uint16_t* input, float* k_out, float* v_out,
    int nrows, int ncols, int m)
{
    try {
        if ((ncols % QK_K) != 0 || ncols <= 0) { std::fprintf(stderr, "[LAIATH] q4k_q4k_kv_decode_order_m: bad ncols=%d\n", ncols); return -1; }
        // FIX16-K: no upper m bound (was LAIATH_SOA_M_GRID_MAX = 128), as q8_0 above.
        if (m <= 0) { std::fprintf(stderr, "[LAIATH] q4k_q4k_kv_decode_order_m: bad m=%d\n", m); return -1; }
        auto& queue = get_queue();
        const sycl::half* kd = (const sycl::half*)k_d; const sycl::half* kdm = (const sycl::half*)k_dmin;
        const uint8_t* ksc = (const uint8_t*)k_scales; const uint8_t* kqs = (const uint8_t*)k_qs;
        const sycl::half* vd = (const sycl::half*)v_d; const sycl::half* vdm = (const sycl::half*)v_dmin;
        const uint8_t* vsc = (const uint8_t*)v_scales; const uint8_t* vqs = (const uint8_t*)v_qs;
        if (ncols >= 4096 && (ncols % 2048) == 0) {
            submit_q4k_q4k_soa_bf16in_kv_decode_order_m<4, 512, 4, float>(queue, kd,kdm,ksc,kqs, vd,vdm,vsc,vqs, input, k_out, v_out, nrows, ncols, m);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_q4k_q4k_soa_bf16in_kv_decode_order_m<4, 512, 2, float>(queue, kd,kdm,ksc,kqs, vd,vdm,vsc,vqs, input, k_out, v_out, nrows, ncols, m);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_q4k_q4k_soa_bf16in_kv_decode_order_m<4, 512, 1, float>(queue, kd,kdm,ksc,kqs, vd,vdm,vsc,vqs, input, k_out, v_out, nrows, ncols, m);
        } else {
            submit_q4k_q4k_soa_bf16in_kv_decode_order_m<4, 256, 1, float>(queue, kd,kdm,ksc,kqs, vd,vdm,vsc,vqs, input, k_out, v_out, nrows, ncols, m);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4k_q4k_kv_decode_order_m error: %s\n", e.what());
        return -1;
    }
}

// Public FFI: decode-order m-row fused K/V (K=Q4_K, V=Q6_K). Rung ladder = the 1-row
// `laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv` ladder. Any m >= 1 (FIX16-K).
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_decode_order_m(
    const void* k_d, const void* k_dmin, const void* k_scales, const void* k_qs,
    const void* v_ql, const void* v_qh, const void* v_scales, const void* v_d,
    const uint16_t* input, float* k_out, float* v_out,
    int nrows, int ncols, int m)
{
    try {
        if ((ncols % QK_K) != 0 || ncols <= 0) { std::fprintf(stderr, "[LAIATH] q4k_q6k_kv_decode_order_m: bad ncols=%d\n", ncols); return -1; }
        // FIX16-K: no upper m bound (was LAIATH_SOA_M_GRID_MAX = 128), as q8_0 above.
        if (m <= 0) { std::fprintf(stderr, "[LAIATH] q4k_q6k_kv_decode_order_m: bad m=%d\n", m); return -1; }
        auto& queue = get_queue();
        const sycl::half* kd = (const sycl::half*)k_d; const sycl::half* kdm = (const sycl::half*)k_dmin;
        const uint8_t* ksc = (const uint8_t*)k_scales; const uint8_t* kqs = (const uint8_t*)k_qs;
        const uint8_t* vql = (const uint8_t*)v_ql; const uint8_t* vqh = (const uint8_t*)v_qh;
        const int8_t* vsc = (const int8_t*)v_scales; const sycl::half* vd = (const sycl::half*)v_d;
        if (ncols >= 4096 && (ncols % 2048) == 0) {
            submit_q4k_q6k_soa_bf16in_kv_decode_order_m<4, 512, 4, float>(queue, kd,kdm,ksc,kqs, vql,vqh,vsc,vd, input, k_out, v_out, nrows, ncols, m);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_q4k_q6k_soa_bf16in_kv_decode_order_m<4, 512, 2, float>(queue, kd,kdm,ksc,kqs, vql,vqh,vsc,vd, input, k_out, v_out, nrows, ncols, m);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_q4k_q6k_soa_bf16in_kv_decode_order_m<4, 512, 1, float>(queue, kd,kdm,ksc,kqs, vql,vqh,vsc,vd, input, k_out, v_out, nrows, ncols, m);
        } else {
            submit_q4k_q6k_soa_bf16in_kv_decode_order_m<4, 256, 1, float>(queue, kd,kdm,ksc,kqs, vql,vqh,vsc,vd, input, k_out, v_out, nrows, ncols, m);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4k_q6k_kv_decode_order_m error: %s\n", e.what());
        return -1;
    }
}

// ============================================================================
// R2R batch-invariance fix: decode-order m-row Q8_0 GEMV,
// bf16 input, f32 or bf16 output, any m >= 1 (FIX16-K lifted the 128 bound).
//
// Contract: ONE launch for m rows; row r's output is bit-equal to the 1-row
// `laiath_esimd_dequant_matvec_q8_0_soa_bf16in` (OutputT=float) /
// `laiath_esimd_dequant_matvec_q8_0_soa_bf16io` (OutputT=uint16_t) kernel run on
// input row r alone, i.e. the seq=1 decode producer. The lambda body is the
// body of `submit_q8_0_soa_typed<ROWS, VL, K_SPLIT, uint16_t, OutputT>` token
// for token (bf16 bit-shift input load, 8 rotating partials, tree `reduce` of
// the partials, SLM K_SPLIT tail, bf16 cast on store); the rung is chosen by
// the 1-row ladder. The only additions: a grid dimension m (tok = group /
// num_groups, outermost) and the row offset into input / output.
//
// Why not the `_m` kernels: `laiath_esimd_dequant_matvec_q8_0_soa_bf16io_m`
// picks K_SPLIT=8 at ncols % 4096 == 0 (1-row: 4) and sums the 8 partials
// sequentially (1-row: tree reduce), so rows round differently (GDN ssm_out and
// FA attn_output, ncols=4096). Weight passes: each token's work-groups stream
// the full weight (m passes; L2 holds the shared rows across the m groups that
// run together, RT-166-style perf cost measured in the task report).
// ============================================================================
// K-M20 output tag: `output` is the bf16 [m, nrows] buffer (as for uint16_t) and `out_f32` [m, nrows] gets the
// same bf16 value widened to f32 (= the bf16 output followed by laiath_esimd_bf16_to_f32_copy, bit for bit).
struct Q8DoDualOut { uint16_t v; };

template<int ROWS, int VL, int K_SPLIT, typename OutputT>
static inline void submit_q8_0_soa_bf16in_decode_order_m(
    sycl::queue& queue,
    const sycl::half* scales,
    const int8_t*     values,
    const uint16_t*   input,     // [m, ncols]
    OutputT*          output,    // [m, nrows]
    int nrows, int ncols, int m, float* out_f32 = nullptr)
{
    constexpr int BLOCKS_PER_ITER = VL / QK8_0;
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    constexpr bool dual_out = std::is_same_v<OutputT, Q8DoDualOut>;

    const int blocks_per_row = ncols / QK8_0;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    const size_t global_size = (size_t)m * num_groups * local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = ROWS * K_SPLIT * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id  = (int)it.get_local_id(0);
                const int group_all = (int)it.get_group(0);
                const int tok       = group_all / num_groups;
                const int group_id  = group_all % num_groups;
                const int n_start   = group_id * ROWS;
                if (n_start >= nrows) return;

                const uint16_t* in_row  = input + (size_t)tok * ncols;
                OutputT*        out_row = output + (size_t)tok * nrows;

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
                            const int blk_base = k_base / QK8_0;

                            simd<float, VL> in_f;
                            #pragma unroll
                            for (int c = 0; c < VL / 64; c++) {
                                simd<uint16_t, 64> raw = block_load<uint16_t, 64>(
                                    in_row + k_base + c * 64);
                                simd<uint32_t, 64> bits = raw;
                                bits = bits << 16;
                                in_f.template select<64, 1>(c * 64) =
                                    bits.template bit_cast_view<float>();
                            }

                            simd<int8_t, VL> qv =
                                block_load<int8_t, VL>(
                                    values + (size_t)n * blocks_per_row * QK8_0 + blk_base * QK8_0);

                            simd<sycl::half, BLOCKS_PER_ITER> sc_h =
                                block_load<sycl::half, BLOCKS_PER_ITER>(
                                    scales + (size_t)n * blocks_per_row + blk_base);

                            simd<float, VL> w_f;
                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                sycl::half sh = sc_h[b];
                                float d = (float)sh;
                                simd<int8_t, QK8_0> qs =
                                    qv.template select<QK8_0, 1>(b * QK8_0);
                                simd<float, QK8_0> wblk = convert<float>(qs) * d;
                                w_f.template select<QK8_0, 1>(b * QK8_0) = wblk;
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
                            ((uint16_t*)out_row)[n] = sycl::bit_cast<uint16_t>(bv);
                        } else if constexpr (dual_out) {
                            using sycl::ext::oneapi::bfloat16;
                            bfloat16 bv = static_cast<bfloat16>(result);
                            ((uint16_t*)out_row)[n] = sycl::bit_cast<uint16_t>(bv);
                            out_f32[(size_t)tok * nrows + n] = static_cast<float>(bv);
                        } else {
                            ((float*)out_row)[n] = result;
                        }
                    }
                }
            });
    });
}

// Weight-reuse form of the kernel above: one work-item dequantizes each VL
// weight chunk ONCE and applies it to every token of its M_MAX chunk (mc <= M_MAX),
// so the weight is streamed once per launch instead of once per token. Per
// token the arithmetic is the 1-row body's sequence unchanged: the same w_f
// (same dequant expression), the same bf16 bit-shift input load, one
// `reduce<float>(in_f * w_f)` per chunk into that token's own 8 rotating
// partials (same rotation index), one tree `reduce` of the partials, then the
// same SLM K_SPLIT tail per token (SLM [row][token][k_tid]: K_SPLIT entries of
// one (row, token) contiguous, so the tail load/reduce is the 1-row one).
template<int ROWS, int VL, int K_SPLIT, int M_MAX, typename OutputT>
static inline void submit_q8_0_soa_bf16in_decode_order_wr_m(
    sycl::queue& queue,
    const sycl::half* scales,
    const int8_t*     values,
    const uint16_t*   input,     // [m, ncols]
    OutputT*          output,    // [m, nrows]
    int nrows, int ncols, int m, float* out_f32 = nullptr)
{
    constexpr int BLOCKS_PER_ITER = VL / QK8_0;
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    constexpr bool dual_out = std::is_same_v<OutputT, Q8DoDualOut>;

    const int blocks_per_row = ncols / QK8_0;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    // t215 (FIX16-K merge with #75): the m axis is an outer grid dimension of
    // token chunks of M_MAX (was a host loop of one launch per 16 tokens), so
    // ANY m >= 1 is ONE launch; size_t grid. Per token the arithmetic is the
    // same as in a 1-chunk launch (a chunk only selects which input / output
    // rows a work-group set serves).
    const int    n_chunks    = (m + M_MAX - 1) / M_MAX;
    const size_t global_size = (size_t)n_chunks * (size_t)num_groups * (size_t)local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = ROWS * M_MAX * K_SPLIT * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id  = (int)it.get_local_id(0);
                const int group_all = (int)it.get_group(0);
                const int chunk     = group_all / num_groups;
                const int group_id  = group_all % num_groups;
                const int n_start   = group_id * ROWS;
                if (n_start >= nrows) return;

                const int t0 = chunk * M_MAX;
                const int mc = (m - t0 < M_MAX) ? (m - t0) : M_MAX;   // 1..M_MAX
                const uint16_t* in_c  = input  + (size_t)t0 * ncols;
                OutputT*        out_c = output + (size_t)t0 * nrows;

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                simd<float, 8> partial_sums[M_MAX];
                #pragma unroll
                for (int mi = 0; mi < M_MAX; mi++) partial_sums[mi] = 0.0f;
                int acc_idx = 0;

                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / QK8_0;

                            simd<int8_t, VL> qv =
                                block_load<int8_t, VL>(
                                    values + (size_t)n * blocks_per_row * QK8_0 + blk_base * QK8_0);

                            simd<sycl::half, BLOCKS_PER_ITER> sc_h =
                                block_load<sycl::half, BLOCKS_PER_ITER>(
                                    scales + (size_t)n * blocks_per_row + blk_base);

                            simd<float, VL> w_f;
                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                sycl::half sh = sc_h[b];
                                float d = (float)sh;
                                simd<int8_t, QK8_0> qs =
                                    qv.template select<QK8_0, 1>(b * QK8_0);
                                simd<float, QK8_0> wblk = convert<float>(qs) * d;
                                w_f.template select<QK8_0, 1>(b * QK8_0) = wblk;
                            }

                            #pragma unroll
                            for (int mi = 0; mi < M_MAX; mi++) {
                                if (mi >= mc) break;
                                const uint16_t* in_row = in_c + (size_t)mi * ncols;
                                simd<float, VL> in_f;
                                #pragma unroll
                                for (int c = 0; c < VL / 64; c++) {
                                    simd<uint16_t, 64> raw = block_load<uint16_t, 64>(
                                        in_row + k_base + c * 64);
                                    simd<uint32_t, 64> bits = raw;
                                    bits = bits << 16;
                                    in_f.template select<64, 1>(c * 64) =
                                        bits.template bit_cast_view<float>();
                                }
                                float dot = reduce<float>(in_f * w_f, std::plus<>());
                                partial_sums[mi][acc_idx] += dot;
                            }
                            acc_idx = (acc_idx + 1) & 0x7;
                        }
                    }
                }

                #pragma unroll
                for (int mi = 0; mi < M_MAX; mi++) {
                    if (mi >= mc) break;
                    float partial_sum = reduce<float>(partial_sums[mi], std::plus<>());
                    if (row_tid < ROWS) {
                        uint32_t slm_off = ((row_tid * M_MAX + mi) * K_SPLIT + k_tid) * sizeof(float);
                        simd<float, 1> sv = partial_sum;
                        slm_block_store<float, 1>(slm_off, sv);
                    }
                }
                barrier();

                if (k_tid == 0 && row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        #pragma unroll
                        for (int mi = 0; mi < M_MAX; mi++) {
                            if (mi >= mc) break;
                            uint32_t slm_base = (row_tid * M_MAX + mi) * K_SPLIT * sizeof(float);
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
                            OutputT* out_row = out_c + (size_t)mi * nrows;
                            if constexpr (bf16_out) {
                                using sycl::ext::oneapi::bfloat16;
                                bfloat16 bv = static_cast<bfloat16>(result);
                                ((uint16_t*)out_row)[n] = sycl::bit_cast<uint16_t>(bv);
                            } else if constexpr (dual_out) {
                                using sycl::ext::oneapi::bfloat16;
                                bfloat16 bv = static_cast<bfloat16>(result);
                                ((uint16_t*)out_row)[n] = sycl::bit_cast<uint16_t>(bv);
                                out_f32[(size_t)(t0 + mi) * nrows + n] = static_cast<float>(bv);
                            } else {
                                ((float*)out_row)[n] = result;
                            }
                        }
                    }
                }
            });
    });
}

template<int ROWS, int VL, int K_SPLIT, typename OutputT>
static inline void submit_q8_0_decode_order_wr_chunked(
    sycl::queue& queue, const sycl::half* scales, const int8_t* values,
    const uint16_t* input, OutputT* output, int nrows, int ncols, int m, float* out_f32 = nullptr)
{
    // ONE launch for any m (t215; was a host loop of one launch per 16 tokens):
    // m <= 16 picks the smallest M_MAX rung as before; m > 16 runs M_MAX = 16
    // token chunks as a grid dimension of the same launch. Per token the math
    // does not depend on the chunk or the rung (row-parity ULT vs 1-row).
    if (m <= 2) {
        submit_q8_0_soa_bf16in_decode_order_wr_m<ROWS, VL, K_SPLIT, 2, OutputT>(queue, scales, values, input, output, nrows, ncols, m, out_f32);
    } else if (m <= 4) {
        submit_q8_0_soa_bf16in_decode_order_wr_m<ROWS, VL, K_SPLIT, 4, OutputT>(queue, scales, values, input, output, nrows, ncols, m, out_f32);
    } else if (m <= 8) {
        submit_q8_0_soa_bf16in_decode_order_wr_m<ROWS, VL, K_SPLIT, 8, OutputT>(queue, scales, values, input, output, nrows, ncols, m, out_f32);
    } else {
        submit_q8_0_soa_bf16in_decode_order_wr_m<ROWS, VL, K_SPLIT, 16, OutputT>(queue, scales, values, input, output, nrows, ncols, m, out_f32);
    }
}

// Rung ladder = the 1-row `laiath_esimd_dequant_matvec_q8_0_soa_bf16in` /
// `_bf16io` ladder (identical in both). Returns -1 on a bad m / ncols.
// `LAIATH_DECODE_ORDER_Q8_WR=0` selects the one-pass-per-token kernel above
// (same per-row result; kept for the weight-reuse bit-equality A/B).
template<typename OutputT>
static inline int dispatch_q8_0_bf16in_decode_order_m(
    const void* scales_base, const void* values_base,
    const uint16_t* input, OutputT* output,
    int nrows, int ncols, int m, const char* tag, float* out_f32 = nullptr)
{
    // FIX16-K (t215 merge with #75): no upper m bound (was
    // LAIATH_SOA_M_GRID_MAX = 128, removed by FIX16-K): m is an outer grid
    // dimension of both forms below (one launch, size_t grid, C-RILIFT).
    if (m <= 0) {
        std::fprintf(stderr, "[LAIATH] %s: bad m=%d\n", tag, m);
        return -1;
    }
    static const bool wr = [] {
        const char* e = std::getenv("LAIATH_DECODE_ORDER_Q8_WR");
        return !(e && e[0] == '0');
    }();
    auto& queue = get_queue();
    const sycl::half* scales = (const sycl::half*)scales_base;
    const int8_t*     values = (const int8_t*)values_base;
#define Q8_DO_RUNG(ROWS_, VL_, KS_) \
    if (wr) submit_q8_0_decode_order_wr_chunked<ROWS_, VL_, KS_, OutputT>(queue, scales, values, input, output, nrows, ncols, m, out_f32); \
    else    submit_q8_0_soa_bf16in_decode_order_m<ROWS_, VL_, KS_, OutputT>(queue, scales, values, input, output, nrows, ncols, m, out_f32);
    if (ncols >= 4096 && (ncols % 2048) == 0) {
        Q8_DO_RUNG(4, 512, 4)
    } else if (ncols >= 1024 && (ncols % 1024) == 0) {
        Q8_DO_RUNG(4, 512, 2)
    } else if (ncols >= 512 && (ncols % 512) == 0) {
        Q8_DO_RUNG(4, 256, 2)
    } else if (ncols >= 256 && (ncols % 256) == 0) {
        Q8_DO_RUNG(4, 256, 1)
    } else {
        std::fprintf(stderr, "[LAIATH] %s: unsupported ncols=%d\n", tag, ncols);
        return -1;
    }
#undef Q8_DO_RUNG
    return 0;
}

// Public FFI: decode-order m-row Q8_0, bf16 in [m, ncols] -> f32 out [m, nrows].
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_bf16in_decode_order_m(
    const void* scales_base, const void* values_base,
    const uint16_t* input, float* output,
    int nrows, int ncols, int m)
{
    try {
        return dispatch_q8_0_bf16in_decode_order_m<float>(
            scales_base, values_base, input, output, nrows, ncols, m, "q8_0_bf16in_decode_order_m");
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_bf16in_decode_order_m error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_bf16in_decode_order_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q8_0_bf16in_decode_order_m unknown foreign exception\n");
        return -3;
    }
}

// Public FFI: decode-order m-row Q8_0, bf16 in [m, ncols] -> bf16 out [m, nrows].
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_bf16io_decode_order_m(
    const void* scales_base, const void* values_base,
    const uint16_t* input, uint16_t* output,
    int nrows, int ncols, int m)
{
    try {
        return dispatch_q8_0_bf16in_decode_order_m<uint16_t>(
            scales_base, values_base, input, output, nrows, ncols, m, "q8_0_bf16io_decode_order_m");
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_bf16io_decode_order_m error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_bf16io_decode_order_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q8_0_bf16io_decode_order_m unknown foreign exception\n");
        return -3;
    }
}

// K-M20: laiath_esimd_dequant_matvec_q8_0_soa_bf16io_decode_order_m plus the f32 copy of its output in the same
// launch: output bf16 [m, nrows] as that kernel writes it, out_f32 [m, nrows] = that bf16 value widened (the bytes
// of a following laiath_esimd_bf16_to_f32_copy(output, out_f32, m * nrows)). out_f32 must not overlap output or
// input; each element is written by the one thread that writes its bf16.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_bf16io_f32_decode_order_m(
    const void* scales_base, const void* values_base,
    const uint16_t* input, uint16_t* output, float* out_f32,
    int nrows, int ncols, int m)
{
    if (!out_f32 || !output) return -4;
    try {
        return dispatch_q8_0_bf16in_decode_order_m<Q8DoDualOut>(
            scales_base, values_base, input, (Q8DoDualOut*)output, nrows, ncols, m, "q8_0_bf16io_f32_decode_order_m",
            out_f32);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_bf16io_f32_decode_order_m error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_bf16io_f32_decode_order_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q8_0_bf16io_f32_decode_order_m unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Fused multi-M Q4_K K+V SOA GEMV (bf16 input, f32 output), M ∈ [2,15].
//
// WG-doubled clone of `submit_q4_k_soa_bf16in_m` (above), using the K/V
// grid-doubling scheme of `submit_q4k_q4k_soa_bf16in_kv` (seq=1 fused KV,
// above) extended with the M axis. Both arms are Q4_K (same accumulator
// type) so a single shared `acc_v[M_MAX]` + shared body selecting weight/
// output pointers by `which` is correct and preferred (design-doc field 7).
// Per-(row, m) math is a verbatim clone of `submit_q4_k_soa_bf16in_m`'s body
// (field 10/11 item 1) -- nothing inside the K-loop/dequant/reduce changes.
// ============================================================================
template<int ROWS, int VL, int K_SPLIT, int M_MAX, typename OutputT = float>
static inline void submit_q4k_q4k_soa_bf16in_kv_m(
    sycl::queue& queue,
    const sycl::half* k_d, const sycl::half* k_dmin, const uint8_t* k_sc, const uint8_t* k_qs,
    const sycl::half* v_d, const sycl::half* v_dmin, const uint8_t* v_sc, const uint8_t* v_qs,
    const uint16_t*   input,   // [M, ncols] (shared K/V activation)
    OutputT*          k_out,   // [M, nrows]
    OutputT*          v_out,   // [M, nrows]
    int nrows, int ncols, int m)
{
    static_assert(VL == 256 || VL == 512, "Q4_K bf16in_kv_m only supports VL=256 or VL=512");
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    constexpr int BLOCKS_PER_ITER = VL / QK_K;

    const int blocks_per_row = ncols / QK_K;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    const int global_size    = 2 * num_groups * local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = ROWS * K_SPLIT * M_MAX * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id = (int)it.get_local_id(0);
                const int group_id = (int)it.get_group(0);
                const int which    = group_id / num_groups;   // 0 = K, 1 = V
                const int wg       = group_id % num_groups;
                const int n_start  = wg * ROWS;
                if (n_start >= nrows) return;

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                const sycl::half* d_base    = (which == 0) ? k_d    : v_d;
                const sycl::half* dmin_base = (which == 0) ? k_dmin : v_dmin;
                const uint8_t*    sc_base   = (which == 0) ? k_sc   : v_sc;
                const uint8_t*    qs_base   = (which == 0) ? k_qs   : v_qs;
                OutputT*          output    = (which == 0) ? k_out  : v_out;

                // T6.2: per-M persistent simd<float, 32> accumulators.
                simd<float, 32> acc_v[M_MAX];
                #pragma unroll
                for (int mi = 0; mi < M_MAX; mi++) acc_v[mi] = 0.0f;

                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / QK_K;

                            // Per block: load the raw bytes once, decode once,
                            // then fan over the m rows with a constant-trip loop
                            // (`q4k_block_accum_m`) — same shape as the kernel
                            // this clones, `submit_q4_k_soa_bf16in_m`, and as the
                            // Q6_K arm of the sibling fused Q4_K/Q6_K kernel.
                            //
                            // BATCHED METADATA: same transform (and the same
                            // safety argument) as the kernel this clones — see
                            // `submit_q4_k_soa_bf16in_m`'s LOAD ISSUE / BATCHED
                            // METADATA header for the full bit-exactness and
                            // row-straddle reasoning. This kernel's (VL,
                            // K_SPLIT) band ladder is copied verbatim from
                            // Q4_K's own `_m` FFI, so the required
                            // `(ncols / K_SPLIT) % VL == 0` invariant holds
                            // identically. Gate:
                            // `tests/kquant_batched_meta_bit_identity.rs`.
                            simd<uint8_t, BLOCKS_PER_ITER * 12> sc_vec =
                                block_load<uint8_t, BLOCKS_PER_ITER * 12>(
                                    sc_base + (size_t)n * blocks_per_row * 12 + blk_base * 12,
                                    properties{alignment<1>});
                            simd<sycl::half, BLOCKS_PER_ITER> d_h =
                                block_load<sycl::half, BLOCKS_PER_ITER>(
                                    d_base + (size_t)n * blocks_per_row + blk_base,
                                    properties{alignment<2>});
                            simd<sycl::half, BLOCKS_PER_ITER> dmin_h =
                                block_load<sycl::half, BLOCKS_PER_ITER>(
                                    dmin_base + (size_t)n * blocks_per_row + blk_base,
                                    properties{alignment<2>});
                            simd<float, BLOCKS_PER_ITER> d_f    = d_h;
                            simd<float, BLOCKS_PER_ITER> dmin_f = dmin_h;

                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                const int blk = blk_base + b;
                                const uint8_t* qs_p = qs_base + (size_t)n * blocks_per_row * 128 + blk * 128;
                                simd<uint8_t, 64> qs_a = block_load<uint8_t, 64>(qs_p + 0);
                                simd<uint8_t, 64> qs_b = block_load<uint8_t, 64>(qs_p + 64);

                                float sc[8], mn[8];
                                decode_q4k_scales_vec(
                                    sc_vec.template select<12, 1>(b * 12), sc, mn);
                                q4k_block_accum_m_sc<M_MAX>(
                                    sc, mn, qs_a, qs_b, d_f[b], dmin_f[b],
                                    input + k_base + b * QK_K, ncols, m, acc_v);
                            }
                        }
                    }
                }

                #pragma unroll
                for (int mi = 0; mi < M_MAX; mi++) {
                    if (mi >= m) break;
                    float s = detail::sum<float, float, 32>(acc_v[mi]);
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

template<int VL, int K_SPLIT, typename OutputT = float>
static inline int dispatch_q4k_q4k_bf16in_kv_m(
    sycl::queue& queue,
    const sycl::half* k_d, const sycl::half* k_dmin, const uint8_t* k_sc, const uint8_t* k_qs,
    const sycl::half* v_d, const sycl::half* v_dmin, const uint8_t* v_sc, const uint8_t* v_qs,
    const uint16_t* input, OutputT* k_out, OutputT* v_out,
    int nrows, int ncols, int m)
{
    // m>8 SPLITS into two <=8-row sub-launches over disjoint m ranges rather
    // than instantiating M_MAX=15: with the constant-trip m loop the M_MAX=15
    // accumulator array spills to scratch — the measured cliff on the
    // standalone `submit_q4_k_soa_bf16in_m` (m=9 7022 us vs m=8 1889 us before
    // its grid split existed) and the same mitigation already used by
    // `dispatch_q4k_q6k_bf16in_kv_m` below. This kernel's grid is already
    // multiplexed over the K/V axis, so we split the CALL rather than add a
    // second (m-sub) multiplex. Per-(row, m) math is untouched, so this is
    // bit-identity-neutral. Keeps the FFI contract rc==0 for all m in [2,15].
    if (m > 8) {
        const int half = m / 2;
        submit_q4k_q4k_soa_bf16in_kv_m<4, VL, K_SPLIT, 8, OutputT>(
            queue, k_d,k_dmin,k_sc,k_qs, v_d,v_dmin,v_sc,v_qs,
            input, k_out, v_out, nrows, ncols, half);
        submit_q4k_q4k_soa_bf16in_kv_m<4, VL, K_SPLIT, 8, OutputT>(
            queue, k_d,k_dmin,k_sc,k_qs, v_d,v_dmin,v_sc,v_qs,
            input + (size_t)half * ncols,
            k_out + (size_t)half * nrows, v_out + (size_t)half * nrows,
            nrows, ncols, m - half);
        return 0;
    }
    if (m <= 2) {
        submit_q4k_q4k_soa_bf16in_kv_m<4, VL, K_SPLIT, 2, OutputT>(queue, k_d,k_dmin,k_sc,k_qs, v_d,v_dmin,v_sc,v_qs, input, k_out, v_out, nrows, ncols, m);
    } else if (m <= 4) {
        submit_q4k_q4k_soa_bf16in_kv_m<4, VL, K_SPLIT, 4, OutputT>(queue, k_d,k_dmin,k_sc,k_qs, v_d,v_dmin,v_sc,v_qs, input, k_out, v_out, nrows, ncols, m);
    } else {
        submit_q4k_q4k_soa_bf16in_kv_m<4, VL, K_SPLIT, 8, OutputT>(queue, k_d,k_dmin,k_sc,k_qs, v_d,v_dmin,v_sc,v_qs, input, k_out, v_out, nrows, ncols, m);
    }
    return 0;
}

// Public FFI: fused K/V (K=Q4_K, V=Q4_K) multi-M matvec. Shared bf16 input
// [m, ncols] -> f32 output [m, nrows] each. m must be in [2,15]: m=1 uses
// the seq=1 fused kernel `_bf16in_kv` above; m>15 is split by the Rust
// caller (design-doc field 4/5). (VL, K_SPLIT) ladder copied verbatim from
// Q4_K's own SOA `_m` FFI (`laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m`,
// above), shared with the Q4_K/Q6_K combo below (field 4/11 item 3).
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_m(
    const void* k_d, const void* k_dmin, const void* k_scales, const void* k_qs,
    const void* v_d, const void* v_dmin, const void* v_scales, const void* v_qs,
    const uint16_t* input, float* k_out, float* v_out,
    int nrows, int ncols, int m)
{
    try {
        if (m < 2 || m > 15) return -1;
        if ((ncols % QK_K) != 0 || ncols <= 0) { std::fprintf(stderr, "[LAIATH] q4k_q4k_kv_m: bad ncols=%d\n", ncols); return -1; }
        auto& queue = get_queue();
        const sycl::half* kd = (const sycl::half*)k_d; const sycl::half* kdm = (const sycl::half*)k_dmin;
        const uint8_t* ksc = (const uint8_t*)k_scales; const uint8_t* kqs = (const uint8_t*)k_qs;
        const sycl::half* vd = (const sycl::half*)v_d; const sycl::half* vdm = (const sycl::half*)v_dmin;
        const uint8_t* vsc = (const uint8_t*)v_scales; const uint8_t* vqs = (const uint8_t*)v_qs;
        if (ncols >= 4096 && (ncols % 2048) == 0) {
            return dispatch_q4k_q4k_bf16in_kv_m<512, 4, float>(queue, kd,kdm,ksc,kqs, vd,vdm,vsc,vqs, input, k_out, v_out, nrows, ncols, m);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            return dispatch_q4k_q4k_bf16in_kv_m<512, 2, float>(queue, kd,kdm,ksc,kqs, vd,vdm,vsc,vqs, input, k_out, v_out, nrows, ncols, m);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            return dispatch_q4k_q4k_bf16in_kv_m<512, 1, float>(queue, kd,kdm,ksc,kqs, vd,vdm,vsc,vqs, input, k_out, v_out, nrows, ncols, m);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            return dispatch_q4k_q4k_bf16in_kv_m<256, 1, float>(queue, kd,kdm,ksc,kqs, vd,vdm,vsc,vqs, input, k_out, v_out, nrows, ncols, m);
        } else {
            std::fprintf(stderr, "[LAIATH] q4k_q4k_kv_m: unsupported ncols=%d\n", ncols);
            return -1;
        }
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4k_q4k_kv_m error: %s\n", e.what());
        return -1;
    }
}

// ============================================================================
// Fused multi-M Q4_K(K) + Q6_K(V) SOA GEMV (bf16 input, f32 output), M ∈ [2,15].
//
// WG-doubled clone of `submit_q4_k_soa_bf16in_m` (K arm) +
// `submit_q6_k_soa_bf16in_m` (V arm), using the K/V grid-doubling scheme of
// `submit_q4k_q6k_soa_bf16in_kv` (seq=1 fused KV, above) extended with the M
// axis. Both arms now use the SAME accumulator representation
// (`simd<float,32> acc_v[M_MAX]`, the seq=1-bit-identical parity form — the
// Q6_K arm's old `float partial[M_MAX][8]` + monolithic-dot form was the
// spec-decode-vs-AR divergence bug; see `q6k_block_accum_decoded`). Each arm
// still declares its accumulators/locals INSIDE its own
// `if (which==0){...} else {...}` branch scope -- non-overlapping live ranges
// let the compiler reuse registers instead of summing both arms' GRF
// pressure. Do NOT hoist a shared accumulator to function scope here.
// ============================================================================
template<int ROWS, int VL, int K_SPLIT, int M_MAX, typename OutputT = float>
static inline void submit_q4k_q6k_soa_bf16in_kv_m(
    sycl::queue& queue,
    const sycl::half* k_d, const sycl::half* k_dmin, const uint8_t* k_sc, const uint8_t* k_qs,
    const uint8_t* v_ql, const uint8_t* v_qh, const int8_t* v_sc, const sycl::half* v_d,
    const uint16_t*   input,   // [M, ncols] (shared K/V activation)
    OutputT*          k_out,   // [M, nrows]
    OutputT*          v_out,   // [M, nrows]
    int nrows, int ncols, int m)
{
    static_assert(VL == 256 || VL == 512, "Q4_K/Q6_K bf16in_kv_m only supports VL=256 or VL=512");
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    constexpr int BLOCKS_PER_ITER = VL / QK_K;

    const int blocks_per_row = ncols / QK_K;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    const int global_size    = 2 * num_groups * local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = ROWS * K_SPLIT * M_MAX * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id = (int)it.get_local_id(0);
                const int group_id = (int)it.get_group(0);
                const int which    = group_id / num_groups;   // 0 = K (Q4_K), 1 = V (Q6_K)
                const int wg       = group_id % num_groups;
                const int n_start  = wg * ROWS;
                if (n_start >= nrows) return;

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;
                OutputT* output = (which == 0) ? k_out : v_out;

                if (which == 0) {
                    // K arm: verbatim clone of `submit_q4_k_soa_bf16in_m`'s body.
                    simd<float, 32> acc_v[M_MAX];
                    #pragma unroll
                    for (int mi = 0; mi < M_MAX; mi++) acc_v[mi] = 0.0f;

                    if (row_tid < ROWS) {
                        const int n = n_start + row_tid;
                        if (n < nrows) {
                            const int k_start = k_tid * K_PER_THREAD;
                            const int k_end   = k_start + K_PER_THREAD;

                            for (int k_base = k_start; k_base < k_end; k_base += VL) {
                                const int blk_base = k_base / QK_K;

                                // Per block: load once, decode once, then fan over
                                // the m rows with a constant-trip loop — mirrors
                                // the V arm below (`q6k_block_accum_m`) and
                                // `submit_q4_k_soa_bf16in_m`.
                                //
                                // BATCHED METADATA: same transform + safety
                                // argument as `submit_q4_k_soa_bf16in_m` (see
                                // its LOAD ISSUE / BATCHED METADATA header).
                                // This kernel's (VL, K_SPLIT) ladder is copied
                                // verbatim from Q4_K's own `_m` FFI, so the
                                // required `(ncols / K_SPLIT) % VL == 0`
                                // invariant holds identically.
                                simd<uint8_t, BLOCKS_PER_ITER * 12> sc_vec =
                                    block_load<uint8_t, BLOCKS_PER_ITER * 12>(
                                        k_sc + (size_t)n * blocks_per_row * 12 + blk_base * 12,
                                        properties{alignment<1>});
                                simd<sycl::half, BLOCKS_PER_ITER> d_h =
                                    block_load<sycl::half, BLOCKS_PER_ITER>(
                                        k_d + (size_t)n * blocks_per_row + blk_base,
                                        properties{alignment<2>});
                                simd<sycl::half, BLOCKS_PER_ITER> dmin_h =
                                    block_load<sycl::half, BLOCKS_PER_ITER>(
                                        k_dmin + (size_t)n * blocks_per_row + blk_base,
                                        properties{alignment<2>});
                                simd<float, BLOCKS_PER_ITER> d_f    = d_h;
                                simd<float, BLOCKS_PER_ITER> dmin_f = dmin_h;

                                #pragma unroll
                                for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                    const int blk = blk_base + b;
                                    const uint8_t* qs_p = k_qs + (size_t)n * blocks_per_row * 128 + blk * 128;
                                    simd<uint8_t, 64> qs_a = block_load<uint8_t, 64>(qs_p + 0);
                                    simd<uint8_t, 64> qs_b = block_load<uint8_t, 64>(qs_p + 64);

                                    float sc[8], mn[8];
                                    decode_q4k_scales_vec(
                                        sc_vec.template select<12, 1>(b * 12), sc, mn);
                                    q4k_block_accum_m_sc<M_MAX>(
                                        sc, mn, qs_a, qs_b, d_f[b], dmin_f[b],
                                        input + k_base + b * QK_K, ncols, m, acc_v);
                                }
                            }
                        }
                    }

                    #pragma unroll
                    for (int mi = 0; mi < M_MAX; mi++) {
                        if (mi >= m) break;
                        float s = detail::sum<float, float, 32>(acc_v[mi]);
                        uint32_t slm_off =
                            ((row_tid * M_MAX + mi) * K_SPLIT + k_tid) * (uint32_t)sizeof(float);
                        simd<float, 1> sv = s;
                        slm_block_store<float, 1>(slm_off, sv);
                    }
                } else {
                    // V arm: verbatim clone of `submit_q6_k_soa_bf16in_m`'s body
                    // (including its seq=1-bit-identical lane-wise accumulator —
                    // see the parity contract on `q6k_block_accum_decoded`).
                    simd<float, 32> acc_v[M_MAX];
                    #pragma unroll
                    for (int mi = 0; mi < M_MAX; mi++) acc_v[mi] = 0.0f;

                    if (row_tid < ROWS) {
                        const int n = n_start + row_tid;
                        if (n < nrows) {
                            const int k_start = k_tid * K_PER_THREAD;
                            const int k_end   = k_start + K_PER_THREAD;

                            for (int k_base = k_start; k_base < k_end; k_base += VL) {
                                const int blk_base = k_base / QK_K;

                                // BATCHED METADATA: same transform + safety
                                // argument as `submit_q6_k_soa_bf16in_m`'s
                                // batched-metadata block (16 scalar int8
                                // `sc[j]` + 1 scalar half `d` per block ->
                                // 2 wide block_loads per K-chunk).
                                simd<int8_t, BLOCKS_PER_ITER * 16> sc_vec =
                                    block_load<int8_t, BLOCKS_PER_ITER * 16>(
                                        v_sc + (size_t)n * blocks_per_row * 16 + blk_base * 16,
                                        properties{alignment<1>});
                                simd<sycl::half, BLOCKS_PER_ITER> vd_h =
                                    block_load<sycl::half, BLOCKS_PER_ITER>(
                                        v_d + (size_t)n * blocks_per_row + blk_base,
                                        properties{alignment<2>});
                                simd<float, BLOCKS_PER_ITER> vd_f = vd_h;

                                #pragma unroll
                                for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                    const int blk = blk_base + b;
                                    const uint8_t* ql_p = v_ql + (size_t)n * blocks_per_row * 128 + blk * 128;
                                    const uint8_t* qh_p = v_qh + (size_t)n * blocks_per_row * 64  + blk *  64;
                                    simd<uint8_t, 64> ql_a = block_load<uint8_t, 64>(ql_p + 0);
                                    simd<uint8_t, 64> ql_b = block_load<uint8_t, 64>(ql_p + 64);
                                    simd<uint8_t, 64> qh   = block_load<uint8_t, 64>(qh_p);

                                    float scf[16];
                                    decode_q6k_scales_vec(
                                        sc_vec.template select<16, 1>(b * 16), scf);
                                    q6k_block_accum_m_sc<M_MAX>(
                                        ql_a, ql_b, qh, scf, vd_f[b],
                                        input + k_base + b * QK_K, ncols, m, acc_v);
                                }
                            }
                        }
                    }

                    #pragma unroll
                    for (int mi = 0; mi < M_MAX; mi++) {
                        if (mi >= m) break;
                        float s = detail::sum<float, float, 32>(acc_v[mi]);
                        uint32_t slm_off =
                            ((row_tid * M_MAX + mi) * K_SPLIT + k_tid) * (uint32_t)sizeof(float);
                        simd<float, 1> sv = s;
                        slm_block_store<float, 1>(slm_off, sv);
                    }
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

template<int VL, int K_SPLIT, typename OutputT = float>
static inline int dispatch_q4k_q6k_bf16in_kv_m(
    sycl::queue& queue,
    const sycl::half* k_d, const sycl::half* k_dmin, const uint8_t* k_sc, const uint8_t* k_qs,
    const uint8_t* v_ql, const uint8_t* v_qh, const int8_t* v_sc, const sycl::half* v_d,
    const uint16_t* input, OutputT* k_out, OutputT* v_out,
    int nrows, int ncols, int m)
{
    // m>8 DECLINES (-1) rather than instantiating M_MAX=15: the V arm's Q6_K
    // accumulator array hits the same measured GRF cliff as the standalone
    // kernel (per-work-item M=8 ok, M=10 spills 4.1x — see
    // `dispatch_q6_k_bf16in_m`). The fused kernel's grid is already multiplexed
    // over the K/V axis, so rather than add a second (m-sub) multiplex here we
    // SPLIT the call: m>8 becomes two <=8-row sub-launches over disjoint m
    // ranges. Per-(row, m) math is untouched, so this is bit-identity-neutral
    // (identical rationale to the m>15 balanced split in
    // `utils::quant_matvec_bf16in_kq_m`). Keeps the FFI contract rc==0 for all
    // m in [2,15] — do NOT turn this back into a `return -1` decline, that
    // breaks `gpu_fused_kv_multi_m_vs_2launch`'s rc assertion at m=15.
    if (m > 8) {
        const int half = m / 2;
        submit_q4k_q6k_soa_bf16in_kv_m<4, VL, K_SPLIT, 8, OutputT>(
            queue, k_d,k_dmin,k_sc,k_qs, v_ql,v_qh,v_sc,v_d,
            input, k_out, v_out, nrows, ncols, half);
        submit_q4k_q6k_soa_bf16in_kv_m<4, VL, K_SPLIT, 8, OutputT>(
            queue, k_d,k_dmin,k_sc,k_qs, v_ql,v_qh,v_sc,v_d,
            input + (size_t)half * ncols,
            k_out + (size_t)half * nrows, v_out + (size_t)half * nrows,
            nrows, ncols, m - half);
        return 0;
    }
    if (m <= 2) {
        submit_q4k_q6k_soa_bf16in_kv_m<4, VL, K_SPLIT, 2, OutputT>(queue, k_d,k_dmin,k_sc,k_qs, v_ql,v_qh,v_sc,v_d, input, k_out, v_out, nrows, ncols, m);
    } else if (m <= 4) {
        submit_q4k_q6k_soa_bf16in_kv_m<4, VL, K_SPLIT, 4, OutputT>(queue, k_d,k_dmin,k_sc,k_qs, v_ql,v_qh,v_sc,v_d, input, k_out, v_out, nrows, ncols, m);
    } else {
        submit_q4k_q6k_soa_bf16in_kv_m<4, VL, K_SPLIT, 8, OutputT>(queue, k_d,k_dmin,k_sc,k_qs, v_ql,v_qh,v_sc,v_d, input, k_out, v_out, nrows, ncols, m);
    }
    return 0;
}

// Public FFI: fused K/V (K=Q4_K, V=Q6_K) multi-M matvec. Shared bf16 input
// [m, ncols] -> f32 output [m, nrows] each. m must be in [2,15]: m=1 uses
// the seq=1 fused kernel `_bf16in_kv` above; m>15 is split by the Rust
// caller (design-doc field 4/5). (VL, K_SPLIT) ladder shared with the
// Q4_K/Q4_K combo above (both dtypes use the same 256/512/1024/2048 bands
// in their own SOA `_m` FFIs -- field 4/11 item 3). CRITICAL: this kernel's
// accumulators are scoped per-`which` branch (field 7) to avoid summing
// Q4_K + Q6_K GRF pressure.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_m(
    const void* k_d, const void* k_dmin, const void* k_scales, const void* k_qs,
    const void* v_ql, const void* v_qh, const void* v_scales, const void* v_d,
    const uint16_t* input, float* k_out, float* v_out,
    int nrows, int ncols, int m)
{
    try {
        if (m < 2 || m > 15) return -1;
        if ((ncols % QK_K) != 0 || ncols <= 0) { std::fprintf(stderr, "[LAIATH] q4k_q6k_kv_m: bad ncols=%d\n", ncols); return -1; }
        auto& queue = get_queue();
        const sycl::half* kd = (const sycl::half*)k_d; const sycl::half* kdm = (const sycl::half*)k_dmin;
        const uint8_t* ksc = (const uint8_t*)k_scales; const uint8_t* kqs = (const uint8_t*)k_qs;
        const uint8_t* vql = (const uint8_t*)v_ql; const uint8_t* vqh = (const uint8_t*)v_qh;
        const int8_t* vsc = (const int8_t*)v_scales; const sycl::half* vd = (const sycl::half*)v_d;
        if (ncols >= 4096 && (ncols % 2048) == 0) {
            return dispatch_q4k_q6k_bf16in_kv_m<512, 4, float>(queue, kd,kdm,ksc,kqs, vql,vqh,vsc,vd, input, k_out, v_out, nrows, ncols, m);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            return dispatch_q4k_q6k_bf16in_kv_m<512, 2, float>(queue, kd,kdm,ksc,kqs, vql,vqh,vsc,vd, input, k_out, v_out, nrows, ncols, m);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            return dispatch_q4k_q6k_bf16in_kv_m<512, 1, float>(queue, kd,kdm,ksc,kqs, vql,vqh,vsc,vd, input, k_out, v_out, nrows, ncols, m);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            return dispatch_q4k_q6k_bf16in_kv_m<256, 1, float>(queue, kd,kdm,ksc,kqs, vql,vqh,vsc,vd, input, k_out, v_out, nrows, ncols, m);
        } else {
            std::fprintf(stderr, "[LAIATH] q4k_q6k_kv_m: unsupported ncols=%d\n", ncols);
            return -1;
        }
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4k_q6k_kv_m error: %s\n", e.what());
        return -1;
    }
}


// ============================================================================
// Q5_K SOA bf16-in → f32-out decode GEMV (Phase-2 step 3).
//
// SOA layout per K-080 (deleted, no replacement -- see issue #1177) §4 (produced by `split_q5k_to_soa` in weights_int4.rs):
//   d:      fp16 [total_blocks]            (super-block scale)
//   dmin:   fp16 [total_blocks]            (super-block min scale)
//   scales: u8   [total_blocks * 12]       (packed 6-bit sub-block sc/mn × 8)
//   qh:     u8   [total_blocks * 32]       (high bits, raw — NOT pre-shuffled)
//   qs:     u8   [total_blocks * 128]      (low 4-bit nibbles)
//
// Inner dequant per K-080 (deleted, no replacement -- see issue #1177) §4: same as Q4_K but with 5th bit from qh:
//   for chunk c in 0..4:
//     decode sc[2c], mn[2c], sc[2c+1], mn[2c+1] (same pattern as Q4_K)
//     for l in 0..32:
//       lo_nibble = qs[c*32+l] & 0x0F
//       hi_nibble = (qs[c*32+l] >> 4) & 0x0F
//       qh_bit_lo = (qh[l] >> (2*c))   & 1
//       qh_bit_hi = (qh[l] >> (2*c+1)) & 1
//       w_lo = d * sc[2c]   * (lo_nibble + 16*qh_bit_lo) - dmin * mn[2c]
//       w_hi = d * sc[2c+1] * (hi_nibble + 16*qh_bit_hi) - dmin * mn[2c+1]
//
// NUMERICAL CAUTION (research.md §5, red-team Challenge 7): the existing
// ESIMD Q5_K AOS kernel was DISABLED due to argmax-flipping rounding
// divergence on Qwen3.6. This kernel must match CPU f64 reference to <1e-5.
// ============================================================================

// Inner helper: dot ONE Q5_K super-block's 256 weights against 256 bf16 input
// floats (already upcast to f32) and return the scalar sum.
static inline float q5k_block_dot_bf16in(
    const uint8_t* scales_ptr,
    simd<uint8_t, 64> qs_a,
    simd<uint8_t, 64> qs_b,
    simd<uint8_t, 32> qh_v,
    float d_val,
    float dmin_val,
    simd<float, 64> in0,
    simd<float, 64> in1,
    simd<float, 64> in2,
    simd<float, 64> in3)
{
    float sc[8], mn[8];
    decode_q4k_scales_inline(scales_ptr, sc, mn);

    float sum = 0.0f;

    // Chunk 0 (elements 0..63): qs_a[0..32], qh bits at positions (2*0) and (2*0+1)
    {
        simd<uint8_t, 32> packed = qs_a.select<32, 1>(0);
        simd<int32_t, 32> lo_nib = simd<int32_t, 32>(packed & 0x0F);
        simd<int32_t, 32> hi_nib = simd<int32_t, 32>((packed >> 4) & 0x0F);
        // Extract high bits from qh: bit 0 for lo, bit 1 for hi
        simd<int32_t, 32> qh_lo = simd<int32_t, 32>((qh_v >> 0) & 0x01);
        simd<int32_t, 32> qh_hi = simd<int32_t, 32>((qh_v >> 1) & 0x01);
        simd<float, 32> lo = convert<float>(lo_nib + qh_lo * 16);
        simd<float, 32> hi = convert<float>(hi_nib + qh_hi * 16);
        lo = lo * (d_val * sc[0]) - dmin_val * mn[0];
        hi = hi * (d_val * sc[1]) - dmin_val * mn[1];
        sum += detail::sum<float, float, 32>(lo * in0.select<32, 1>(0));
        sum += detail::sum<float, float, 32>(hi * in0.select<32, 1>(32));
    }

    // Chunk 1 (elements 64..127): qs_a[32..64], qh bits at positions 2 and 3
    {
        simd<uint8_t, 32> packed = qs_a.select<32, 1>(32);
        simd<int32_t, 32> lo_nib = simd<int32_t, 32>(packed & 0x0F);
        simd<int32_t, 32> hi_nib = simd<int32_t, 32>((packed >> 4) & 0x0F);
        simd<int32_t, 32> qh_lo = simd<int32_t, 32>((qh_v >> 2) & 0x01);
        simd<int32_t, 32> qh_hi = simd<int32_t, 32>((qh_v >> 3) & 0x01);
        simd<float, 32> lo = convert<float>(lo_nib + qh_lo * 16);
        simd<float, 32> hi = convert<float>(hi_nib + qh_hi * 16);
        lo = lo * (d_val * sc[2]) - dmin_val * mn[2];
        hi = hi * (d_val * sc[3]) - dmin_val * mn[3];
        sum += detail::sum<float, float, 32>(lo * in1.select<32, 1>(0));
        sum += detail::sum<float, float, 32>(hi * in1.select<32, 1>(32));
    }

    // Chunk 2 (elements 128..191): qs_b[0..32], qh bits at positions 4 and 5
    {
        simd<uint8_t, 32> packed = qs_b.select<32, 1>(0);
        simd<int32_t, 32> lo_nib = simd<int32_t, 32>(packed & 0x0F);
        simd<int32_t, 32> hi_nib = simd<int32_t, 32>((packed >> 4) & 0x0F);
        simd<int32_t, 32> qh_lo = simd<int32_t, 32>((qh_v >> 4) & 0x01);
        simd<int32_t, 32> qh_hi = simd<int32_t, 32>((qh_v >> 5) & 0x01);
        simd<float, 32> lo = convert<float>(lo_nib + qh_lo * 16);
        simd<float, 32> hi = convert<float>(hi_nib + qh_hi * 16);
        lo = lo * (d_val * sc[4]) - dmin_val * mn[4];
        hi = hi * (d_val * sc[5]) - dmin_val * mn[5];
        sum += detail::sum<float, float, 32>(lo * in2.select<32, 1>(0));
        sum += detail::sum<float, float, 32>(hi * in2.select<32, 1>(32));
    }

    // Chunk 3 (elements 192..255): qs_b[32..64], qh bits at positions 6 and 7
    {
        simd<uint8_t, 32> packed = qs_b.select<32, 1>(32);
        simd<int32_t, 32> lo_nib = simd<int32_t, 32>(packed & 0x0F);
        simd<int32_t, 32> hi_nib = simd<int32_t, 32>((packed >> 4) & 0x0F);
        simd<int32_t, 32> qh_lo = simd<int32_t, 32>((qh_v >> 6) & 0x01);
        simd<int32_t, 32> qh_hi = simd<int32_t, 32>((qh_v >> 7) & 0x01);
        simd<float, 32> lo = convert<float>(lo_nib + qh_lo * 16);
        simd<float, 32> hi = convert<float>(hi_nib + qh_hi * 16);
        lo = lo * (d_val * sc[6]) - dmin_val * mn[6];
        hi = hi * (d_val * sc[7]) - dmin_val * mn[7];
        sum += detail::sum<float, float, 32>(lo * in3.select<32, 1>(0));
        sum += detail::sum<float, float, 32>(hi * in3.select<32, 1>(32));
    }

    return sum;
}

// Vector-accumulator variant of q5k_block_dot_bf16in. FMA into simd<float, 32>& acc
// instead of scalar reduction. Eliminates 8 per-block reduces per row.
static inline void q5k_block_dot_bf16in_accum(
    const uint8_t* scales_ptr,
    simd<uint8_t, 64> qs_a,
    simd<uint8_t, 64> qs_b,
    simd<uint8_t, 32> qh_v,
    float d_val,
    float dmin_val,
    simd<float, 64> in0,
    simd<float, 64> in1,
    simd<float, 64> in2,
    simd<float, 64> in3,
    simd<float, 32>& acc)
{
    float sc[8], mn[8];
    decode_q4k_scales_inline(scales_ptr, sc, mn);

    {
        simd<uint8_t, 32> packed = qs_a.select<32, 1>(0);
        simd<int32_t, 32> lo_nib = simd<int32_t, 32>(packed & 0x0F);
        simd<int32_t, 32> hi_nib = simd<int32_t, 32>((packed >> 4) & 0x0F);
        simd<int32_t, 32> qh_lo = simd<int32_t, 32>((qh_v >> 0) & 0x01);
        simd<int32_t, 32> qh_hi = simd<int32_t, 32>((qh_v >> 1) & 0x01);
        simd<float, 32> lo = convert<float>(lo_nib + qh_lo * 16);
        simd<float, 32> hi = convert<float>(hi_nib + qh_hi * 16);
        lo = lo * (d_val * sc[0]) - dmin_val * mn[0];
        hi = hi * (d_val * sc[1]) - dmin_val * mn[1];
        acc += lo * in0.select<32, 1>(0);
        acc += hi * in0.select<32, 1>(32);
    }
    {
        simd<uint8_t, 32> packed = qs_a.select<32, 1>(32);
        simd<int32_t, 32> lo_nib = simd<int32_t, 32>(packed & 0x0F);
        simd<int32_t, 32> hi_nib = simd<int32_t, 32>((packed >> 4) & 0x0F);
        simd<int32_t, 32> qh_lo = simd<int32_t, 32>((qh_v >> 2) & 0x01);
        simd<int32_t, 32> qh_hi = simd<int32_t, 32>((qh_v >> 3) & 0x01);
        simd<float, 32> lo = convert<float>(lo_nib + qh_lo * 16);
        simd<float, 32> hi = convert<float>(hi_nib + qh_hi * 16);
        lo = lo * (d_val * sc[2]) - dmin_val * mn[2];
        hi = hi * (d_val * sc[3]) - dmin_val * mn[3];
        acc += lo * in1.select<32, 1>(0);
        acc += hi * in1.select<32, 1>(32);
    }
    {
        simd<uint8_t, 32> packed = qs_b.select<32, 1>(0);
        simd<int32_t, 32> lo_nib = simd<int32_t, 32>(packed & 0x0F);
        simd<int32_t, 32> hi_nib = simd<int32_t, 32>((packed >> 4) & 0x0F);
        simd<int32_t, 32> qh_lo = simd<int32_t, 32>((qh_v >> 4) & 0x01);
        simd<int32_t, 32> qh_hi = simd<int32_t, 32>((qh_v >> 5) & 0x01);
        simd<float, 32> lo = convert<float>(lo_nib + qh_lo * 16);
        simd<float, 32> hi = convert<float>(hi_nib + qh_hi * 16);
        lo = lo * (d_val * sc[4]) - dmin_val * mn[4];
        hi = hi * (d_val * sc[5]) - dmin_val * mn[5];
        acc += lo * in2.select<32, 1>(0);
        acc += hi * in2.select<32, 1>(32);
    }
    {
        simd<uint8_t, 32> packed = qs_b.select<32, 1>(32);
        simd<int32_t, 32> lo_nib = simd<int32_t, 32>(packed & 0x0F);
        simd<int32_t, 32> hi_nib = simd<int32_t, 32>((packed >> 4) & 0x0F);
        simd<int32_t, 32> qh_lo = simd<int32_t, 32>((qh_v >> 6) & 0x01);
        simd<int32_t, 32> qh_hi = simd<int32_t, 32>((qh_v >> 7) & 0x01);
        simd<float, 32> lo = convert<float>(lo_nib + qh_lo * 16);
        simd<float, 32> hi = convert<float>(hi_nib + qh_hi * 16);
        lo = lo * (d_val * sc[6]) - dmin_val * mn[6];
        hi = hi * (d_val * sc[7]) - dmin_val * mn[7];
        acc += lo * in3.select<32, 1>(0);
        acc += hi * in3.select<32, 1>(32);
    }
}

// Decode ONE Q5_K super-block's 256 weights into 8 dequantized simd<float,32>
// chunks, in the SAME layout/order the _accum helper consumes:
//   w0 <- chunk0 lo (qs_a[0:32], qh bit0, sc[0]/mn[0])  -> in0[0:32]
//   w1 <- chunk0 hi (qs_a[0:32], qh bit1, sc[1]/mn[1])  -> in0[32:64]
//   w2 <- chunk1 lo (qs_a[32:64],qh bit2, sc[2]/mn[2])  -> in1[0:32]
//   w3 <- chunk1 hi (qs_a[32:64],qh bit3, sc[3]/mn[3])  -> in1[32:64]
//   w4 <- chunk2 lo (qs_b[0:32], qh bit4, sc[4]/mn[4])  -> in2[0:32]
//   w5 <- chunk2 hi (qs_b[0:32], qh bit5, sc[5]/mn[5])  -> in2[32:64]
//   w6 <- chunk3 lo (qs_b[32:64],qh bit6, sc[6]/mn[6])  -> in3[0:32]
//   w7 <- chunk3 hi (qs_b[32:64],qh bit7, sc[7]/mn[7])  -> in3[32:64]
// This is the expensive part of the dequant (scale 6-bit unpack, nibble + qh
// bit extraction, convert<float>, scale/min apply). For the multi-M kernel it
// runs ONCE per block; the per-M loop then only does the FMA-accumulate via
// q5k_block_accum_decoded — making the dequant ALU amortized across M exactly
// like the now-fixed Q6_K _m kernel. Bit-identical to q5k_block_dot_bf16in_accum:
// same arithmetic, same per-lane ordering — only the decode is hoisted out.
// Body-only `_sc` form: takes sc[8]/mn[8] ALREADY decoded, so the caller may
// feed scales decoded from a VECTORIZED batched metadata load
// (`decode_q4k_scales_vec` -- Q5_K's 12-byte packed-scale block layout is
// IDENTICAL to Q4_K's, which is why this file's Q5_K path already reuses
// `decode_q4k_scales_inline`). Pure refactor: the arithmetic below is
// untouched, so both load paths stay bit-identical. Mirrors PR #1286's
// `q4k_block_decode_bf16in_sc`.
static inline void q5k_block_decode_bf16in_sc(
    const float sc[8], const float mn[8],
    simd<uint8_t, 64> qs_a,
    simd<uint8_t, 64> qs_b,
    simd<uint8_t, 32> qh_v,
    float d_val,
    float dmin_val,
    simd<float, 32>& w0, simd<float, 32>& w1,
    simd<float, 32>& w2, simd<float, 32>& w3,
    simd<float, 32>& w4, simd<float, 32>& w5,
    simd<float, 32>& w6, simd<float, 32>& w7)
{
    {
        simd<uint8_t, 32> packed = qs_a.select<32, 1>(0);
        simd<int32_t, 32> lo_nib = simd<int32_t, 32>(packed & 0x0F);
        simd<int32_t, 32> hi_nib = simd<int32_t, 32>((packed >> 4) & 0x0F);
        simd<int32_t, 32> qh_lo = simd<int32_t, 32>((qh_v >> 0) & 0x01);
        simd<int32_t, 32> qh_hi = simd<int32_t, 32>((qh_v >> 1) & 0x01);
        w0 = convert<float>(lo_nib + qh_lo * 16);
        w1 = convert<float>(hi_nib + qh_hi * 16);
        w0 = w0 * (d_val * sc[0]) - dmin_val * mn[0];
        w1 = w1 * (d_val * sc[1]) - dmin_val * mn[1];
    }
    {
        simd<uint8_t, 32> packed = qs_a.select<32, 1>(32);
        simd<int32_t, 32> lo_nib = simd<int32_t, 32>(packed & 0x0F);
        simd<int32_t, 32> hi_nib = simd<int32_t, 32>((packed >> 4) & 0x0F);
        simd<int32_t, 32> qh_lo = simd<int32_t, 32>((qh_v >> 2) & 0x01);
        simd<int32_t, 32> qh_hi = simd<int32_t, 32>((qh_v >> 3) & 0x01);
        w2 = convert<float>(lo_nib + qh_lo * 16);
        w3 = convert<float>(hi_nib + qh_hi * 16);
        w2 = w2 * (d_val * sc[2]) - dmin_val * mn[2];
        w3 = w3 * (d_val * sc[3]) - dmin_val * mn[3];
    }
    {
        simd<uint8_t, 32> packed = qs_b.select<32, 1>(0);
        simd<int32_t, 32> lo_nib = simd<int32_t, 32>(packed & 0x0F);
        simd<int32_t, 32> hi_nib = simd<int32_t, 32>((packed >> 4) & 0x0F);
        simd<int32_t, 32> qh_lo = simd<int32_t, 32>((qh_v >> 4) & 0x01);
        simd<int32_t, 32> qh_hi = simd<int32_t, 32>((qh_v >> 5) & 0x01);
        w4 = convert<float>(lo_nib + qh_lo * 16);
        w5 = convert<float>(hi_nib + qh_hi * 16);
        w4 = w4 * (d_val * sc[4]) - dmin_val * mn[4];
        w5 = w5 * (d_val * sc[5]) - dmin_val * mn[5];
    }
    {
        simd<uint8_t, 32> packed = qs_b.select<32, 1>(32);
        simd<int32_t, 32> lo_nib = simd<int32_t, 32>(packed & 0x0F);
        simd<int32_t, 32> hi_nib = simd<int32_t, 32>((packed >> 4) & 0x0F);
        simd<int32_t, 32> qh_lo = simd<int32_t, 32>((qh_v >> 6) & 0x01);
        simd<int32_t, 32> qh_hi = simd<int32_t, 32>((qh_v >> 7) & 0x01);
        w6 = convert<float>(lo_nib + qh_lo * 16);
        w7 = convert<float>(hi_nib + qh_hi * 16);
        w6 = w6 * (d_val * sc[6]) - dmin_val * mn[6];
        w7 = w7 * (d_val * sc[7]) - dmin_val * mn[7];
    }
}

static inline void q5k_block_decode_bf16in(
    const uint8_t* scales_ptr,
    simd<uint8_t, 64> qs_a,
    simd<uint8_t, 64> qs_b,
    simd<uint8_t, 32> qh_v,
    float d_val,
    float dmin_val,
    simd<float, 32>& w0, simd<float, 32>& w1,
    simd<float, 32>& w2, simd<float, 32>& w3,
    simd<float, 32>& w4, simd<float, 32>& w5,
    simd<float, 32>& w6, simd<float, 32>& w7)
{
    float sc[8], mn[8];
    decode_q4k_scales_inline(scales_ptr, sc, mn);
    q5k_block_decode_bf16in_sc(sc, mn, qs_a, qs_b, qh_v, d_val, dmin_val,
                               w0, w1, w2, w3, w4, w5, w6, w7);
}

// Accumulate one block's pre-decoded weights against one activation row's
// 256 floats (in0..in3). FMA ordering identical to q5k_block_dot_bf16in_accum.
static inline void q5k_block_accum_decoded(
    simd<float, 32> w0, simd<float, 32> w1,
    simd<float, 32> w2, simd<float, 32> w3,
    simd<float, 32> w4, simd<float, 32> w5,
    simd<float, 32> w6, simd<float, 32> w7,
    simd<float, 64> in0,
    simd<float, 64> in1,
    simd<float, 64> in2,
    simd<float, 64> in3,
    simd<float, 32>& acc)
{
    acc += w0 * in0.select<32, 1>(0);
    acc += w1 * in0.select<32, 1>(32);
    acc += w2 * in1.select<32, 1>(0);
    acc += w3 * in1.select<32, 1>(32);
    acc += w4 * in2.select<32, 1>(0);
    acc += w5 * in2.select<32, 1>(32);
    acc += w6 * in3.select<32, 1>(0);
    acc += w7 * in3.select<32, 1>(32);
}

// Multi-M accumulate for ONE Q5_K super-block: decode the block ONCE, then fan
// it out over the M activation rows into M persistent per-lane accumulators.
//
// PARITY: `acc_v[j]` receives w0..w7 against x0..x3 in exactly the order
// `q5k_block_dot_bf16in_accum` applies them, so per-(row, m) output is
// BIT-IDENTICAL to m sequential seq=1 launches. Moving the decode outside the
// M loop does not touch any individual accumulator's FMA sequence.
//
// GRF / CONSTANT-TRIP (the two properties that make this faster than the
// previous shape — see the same note on `q6k_block_accum_m`):
//   * `M_SUB` is a COMPILE-TIME row count and this m loop has NO runtime
//     `break`, so it fully unrolls and `acc_v[j]` becomes named registers
//     instead of an indirectly-addressed array. The previous version used
//     `for (mi=0; mi<M_MAX; mi++) if (mi>=m) break;`, whose runtime trip count
//     defeated the unroll.
//   * only ONE block's 8 decoded chunks are live at a time, so the decoded
//     weight set costs 8 (not 8*BLOCKS_PER_ITER) `simd<float,32>` registers.
//     The previous shape kept a `w0..w7[BLOCKS_PER_ITER]` cache live across
//     the whole K-chunk; the sibling Q4_K kernel MEASURED that exact shape as
//     a +15% REGRESSION (17408x5120, m=4: 1230 -> 1420 us) because IGC already
//     CSEs the loop-invariant decode and the extra live vectors only cost
//     scheduling. Do NOT reintroduce the per-K-chunk decoded-weight cache.
// Rows with `m_base + j >= m` are inert: the activation load is CLAMPED to a
// valid row so the loop stays branch-free and in-bounds, and the caller simply
// does not store those accumulators.
// `_sc` form: sc[8]/mn[8] arrive ALREADY decoded, so the caller may source them
// from a VECTORIZED batched metadata block_load instead of 12 scalar sub-dword
// global reads. This holds the ONE copy of the FMA-order-critical activation
// fanout; `q5k_block_accum_m` below just decodes scales the scalar way and
// delegates here, so the two paths can never drift out of bit-identity.
template<int M_SUB>
static inline void q5k_block_accum_m_sc(
    const float sc[8], const float mn[8],
    simd<uint8_t, 64> qs_a,
    simd<uint8_t, 64> qs_b,
    simd<uint8_t, 32> qh_v,
    float d_val,
    float dmin_val,
    const uint16_t* act_blk,   // &input[m_base * ncols + k_base + b * QK_K]
    int ncols, int n_valid,    // rows [0, n_valid) of this sub are real
    simd<float, 32> (&acc_v)[M_SUB])
{
    using sycl::ext::oneapi::bfloat16;
    simd<float, 32> w0, w1, w2, w3, w4, w5, w6, w7;
    q5k_block_decode_bf16in_sc(sc, mn, qs_a, qs_b, qh_v, d_val, dmin_val,
                               w0, w1, w2, w3, w4, w5, w6, w7);

    #pragma unroll
    for (int j = 0; j < M_SUB; j++) {
        // Clamp instead of break: keeps the trip count compile-time constant.
        const int jr = (j < n_valid) ? j : 0;
        const bfloat16* ib = reinterpret_cast<const bfloat16*>(
            act_blk + (size_t)jr * ncols);
        simd<float, 64> x0 = block_load<bfloat16, 64>(ib + 0 * 64);
        simd<float, 64> x1 = block_load<bfloat16, 64>(ib + 1 * 64);
        simd<float, 64> x2 = block_load<bfloat16, 64>(ib + 2 * 64);
        simd<float, 64> x3 = block_load<bfloat16, 64>(ib + 3 * 64);
        q5k_block_accum_decoded(w0, w1, w2, w3, w4, w5, w6, w7,
                                x0, x1, x2, x3, acc_v[j]);
    }
}

// seq=1 template: bf16 input, {f32 or bf16} output, Q5_K SOA layout.
// OutputT: float (default, bf16in->f32out) or uint16_t (bf16io variant).
template<int ROWS, int VL, int K_SPLIT, typename OutputT = float>
static inline void submit_q5_k_soa_bf16in(
    sycl::queue& queue,
    const sycl::half* d_base,
    const sycl::half* dmin_base,
    const uint8_t*    scales_base,
    const uint8_t*    qh_base,
    const uint8_t*    qs_base,
    const uint16_t*   input,
    OutputT*          output,
    int nrows, int ncols)
{
    static_assert(VL == 256 || VL == 512, "Q5_K bf16in seq=1 only supports VL=256 or VL=512");
    constexpr int BLOCKS_PER_ITER = VL / QK_K;
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;

    const int blocks_per_row = ncols / QK_K;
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

                // T6: persistent simd<float, 32> accumulator via _accum helper.
                simd<float, 32> acc = 0.0f;

                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / QK_K;

                            using sycl::ext::oneapi::bfloat16;

                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                const int blk = blk_base + b;
                                const uint8_t* sc_p = scales_base + (size_t)n * blocks_per_row * 12  + blk * 12;
                                const uint8_t* qh_p = qh_base    + (size_t)n * blocks_per_row * 32  + blk * 32;
                                const uint8_t* qs_p = qs_base    + (size_t)n * blocks_per_row * 128 + blk * 128;
                                float d_val    = (float)(d_base   [(size_t)n * blocks_per_row + blk]);
                                float dmin_val = (float)(dmin_base[(size_t)n * blocks_per_row + blk]);

                                simd<uint8_t, 64> qs_a = block_load<uint8_t, 64>(qs_p + 0);
                                simd<uint8_t, 64> qs_b = block_load<uint8_t, 64>(qs_p + 64);
                                simd<uint8_t, 32> qh_v = block_load<uint8_t, 32>(qh_p);

                                const bfloat16* ib = reinterpret_cast<const bfloat16*>(
                                    input + k_base + b * QK_K);
                                simd<float, 64> x0 = block_load<bfloat16, 64>(ib + 0 * 64);
                                simd<float, 64> x1 = block_load<bfloat16, 64>(ib + 1 * 64);
                                simd<float, 64> x2 = block_load<bfloat16, 64>(ib + 2 * 64);
                                simd<float, 64> x3 = block_load<bfloat16, 64>(ib + 3 * 64);

                                q5k_block_dot_bf16in_accum(
                                    sc_p, qs_a, qs_b, qh_v, d_val, dmin_val,
                                    x0, x1, x2, x3, acc);
                            }
                        }
                    }
                }

                float partial_sum = detail::sum<float, float, 32>(acc);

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
                            output[n] = result;
                        }
                    }
                }
            });
    });
}

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q5_k_soa_bf16in(
    const void* d_base,
    const void* dmin_base,
    const void* scales_base,
    const void* qh_base,
    const void* qs_base,
    const uint16_t* input,
    float* output,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const sycl::half* d    = (const sycl::half*)d_base;
        const sycl::half* dmin = (const sycl::half*)dmin_base;
        const uint8_t*    sc   = (const uint8_t*)scales_base;
        const uint8_t*    qh   = (const uint8_t*)qh_base;
        const uint8_t*    qs   = (const uint8_t*)qs_base;

        if (ncols >= 4096 && (ncols % 2048) == 0) {
            submit_q5_k_soa_bf16in<4, 512, 4>(queue, d, dmin, sc, qh, qs, input, output, nrows, ncols);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_q5_k_soa_bf16in<4, 512, 2>(queue, d, dmin, sc, qh, qs, input, output, nrows, ncols);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_q5_k_soa_bf16in<4, 512, 1>(queue, d, dmin, sc, qh, qs, input, output, nrows, ncols);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_q5_k_soa_bf16in<4, 256, 1>(queue, d, dmin, sc, qh, qs, input, output, nrows, ncols);
        } else {
            std::fprintf(stderr, "[LAIATH] q5_k_soa_bf16in: unsupported ncols=%d\n", ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_k_soa_bf16in error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_k_soa_bf16in error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q5_k_soa_bf16in unknown foreign exception\n");
        return -3;
    }
}

// Public FFI: Q5_K SOA bf16-in -> bf16-out (bf16io variant).
// Eliminates the separate f32_to_bf16_copy launch after the Q5_K GEMV in the
// GDN bf16 decode path. Internal compute is f32; only the final store rounds
// to bf16.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q5_k_soa_bf16io(
    const void* d_base,
    const void* dmin_base,
    const void* scales_base,
    const void* qh_base,
    const void* qs_base,
    const uint16_t* input,
    uint16_t* output,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const sycl::half* d    = (const sycl::half*)d_base;
        const sycl::half* dmin = (const sycl::half*)dmin_base;
        const uint8_t*    sc   = (const uint8_t*)scales_base;
        const uint8_t*    qh   = (const uint8_t*)qh_base;
        const uint8_t*    qs   = (const uint8_t*)qs_base;

        if (ncols >= 4096 && (ncols % 2048) == 0) {
            submit_q5_k_soa_bf16in<4, 512, 4, uint16_t>(queue, d, dmin, sc, qh, qs, input, output, nrows, ncols);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_q5_k_soa_bf16in<4, 512, 2, uint16_t>(queue, d, dmin, sc, qh, qs, input, output, nrows, ncols);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_q5_k_soa_bf16in<4, 512, 1, uint16_t>(queue, d, dmin, sc, qh, qs, input, output, nrows, ncols);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_q5_k_soa_bf16in<4, 256, 1, uint16_t>(queue, d, dmin, sc, qh, qs, input, output, nrows, ncols);
        } else {
            std::fprintf(stderr, "[LAIATH] q5_k_soa_bf16io: unsupported ncols=%d\n", ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_k_soa_bf16io error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_k_soa_bf16io error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q5_k_soa_bf16io unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Multi-M Q5_K SOA GEMV (bf16 input, {f32,bf16} output) for M in [1..15].
//
// Same shape as `submit_q4_k_soa_bf16in_m` / `submit_q6_k_soa_bf16in_m`: decode
// the Q5_K weight block ONCE per work-item (`q5k_block_accum_m`), then fan it
// out over the M activation rows on a COMPILE-TIME-trip clamped loop.
//
// Per-(row, m) math is BIT-IDENTICAL to m sequential seq=1 launches: the
// accumulator is a persistent per-m `simd<float,32>` FMA'd in the seq=1 chunk
// order, reduced by the same `detail::sum<float,float,32>` tree, then reduced
// across K_SPLIT identically. Guard: `tests/q5k_multi_m_bitexact.rs` asserts
// BITWISE equality vs seq=1 for EVERY m in 2..15 (the kernel's full dispatch
// band) on both (VL, K_SPLIT) ladder arms.
//
// HISTORY / MEASURED: the previous shape did BOTH halves of the Q4_K
// anti-pattern at once — it hoisted the decode into a per-K-chunk
// `simd<float,32> w0..w7[BLOCKS_PER_ITER]` cache AND drove the fan-out with a
// RUNTIME `for (mi=0; mi<M_MAX; mi++) if (mi>=m) break;`. On the sibling Q4_K
// kernel those two were measured SEPARATELY (see the HISTORY block on
// `submit_q4_k_soa_bf16in_m`):
//   * the decoded-weight cache alone was a +15% REGRESSION (17408x5120, m=4:
//     1230 -> 1420 us) — IGC already CSEs the loop-invariant decode, so the
//     extra 8*BLOCKS_PER_ITER live vectors only cost scheduling. Do NOT
//     reintroduce it.
//   * the RUNTIME `break` was the real cost: it defeats the full unroll, so
//     `acc_v[]` is indirectly addressed and the wide M bands spill to scratch.
// The m axis above M_SUB (<= 8) is split across the GRID inside one launch
// (Q4_K's in-kernel m-axis grid split, S3 KD); the earlier host-side tiling loop
// in `dispatch_q5_k_bf16in_m` issued one launch per 8-row tile.
// ============================================================================
template<int ROWS, int VL, int K_SPLIT, int M_SUB, typename OutputT = float>
static inline void submit_q5_k_soa_bf16in_m(
    sycl::queue& queue,
    const sycl::half* d_base,
    const sycl::half* dmin_base,
    const uint8_t*    scales_base,
    const uint8_t*    qh_base,
    const uint8_t*    qs_base,
    const uint16_t*   input,    // [M, ncols]
    OutputT*          output,   // [M, nrows]
    int nrows, int ncols, int m)
{
    static_assert(VL == 256 || VL == 512, "Q5_K bf16in_m only supports VL=256 or VL=512");
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    constexpr int BLOCKS_PER_ITER = VL / QK_K;

    const int blocks_per_row = ncols / QK_K;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    // S3 KD (M-axis GRID SPLIT, the `submit_q4_k_soa_bf16in_m` idiom): `n_subs`
    // work-groups per row-group, each owning up to M_SUB activation rows, so ONE
    // launch serves any m (was a host-side tiling loop: ceil(m/8) launches). The
    // per-row FMA order / reduction is unchanged, so every (row, m) output stays
    // bit-identical to the seq=1 kernel whatever m or the sub grouping is.
    const int n_subs         = (m + M_SUB - 1) / M_SUB;
    // FIX16-K: size_t grid (no m bound; see the file-head note).
    const size_t global_size = (size_t)n_subs * (size_t)num_groups * (size_t)local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = ROWS * K_SPLIT * M_SUB * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id = (int)it.get_local_id(0);
                const int group_id = (int)it.get_group(0);
                const int m_sub    = group_id / num_groups;   // which m-slice
                const int wg       = group_id % num_groups;   // which row-group
                const int n_start  = wg * ROWS;
                if (n_start >= nrows) return;
                const int m_base   = m_sub * M_SUB;
                const int n_valid  = m - m_base;              // >=1 by construction

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                // T6.2: per-M persistent simd<float, 32> accumulator. Same
                // final reduce pattern as Q4K/Q6K seq=1 (detail::sum<float,float,32>)
                // which preserves MTP accept rate on those paths. Q5_K had
                // historical sensitivity (comment below) — will verify with
                // correctness/E2E post-commit and revert if accept drops.
                simd<float, 32> acc_v[M_SUB];
                #pragma unroll
                for (int mi = 0; mi < M_SUB; mi++) acc_v[mi] = 0.0f;

                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / QK_K;

                            // Per block: load the raw Q5_K bytes once, decode
                            // once, then fan over the m rows with a
                            // CONSTANT-TRIP clamped loop (`q5k_block_accum_m`).
                            // Block order matches seq=1, so acc_v[j] evolves
                            // bit-for-bit like the seq=1 `acc`.
                            //
                            // BATCHED METADATA (Q4_K's
                            // load-issue transform; Q5_K's 12-byte packed-scale
                            // block layout is IDENTICAL to Q4_K's, so the same
                            // `decode_q4k_scales_vec` unpack is reused): the
                            // metadata path used to issue BLOCKS_PER_ITER * 14
                            // NARROW sub-dword sends -- 12 scalar `scales[j]`
                            // byte reads inside `decode_q4k_scales_inline` (the
                            // 12-byte block stride makes them un-coalescable
                            // for IGC) + 2 scalar `sycl::half` d/dmin reads --
                            // against only 3 sends (64/64/32 B) for the qs/qh
                            // payload this kernel is DRAM-bound on. They are now
                            // ONE `block_load<uint8_t, BLOCKS_PER_ITER*12>`
                            // plus ONE `block_load<half, BLOCKS_PER_ITER>` each
                            // for d/dmin per K-chunk, with the 6-bit sc/mn
                            // unpack vectorized. BIT-EXACT: every sc[j]/mn[j] is
                            // an integer in [0,63] (exactly representable in
                            // f32) and the mask/shift/or expressions are
                            // transcribed field for field from
                            // `decode_q4k_scales_inline`; no float op, no FMA
                            // order, no k-order and no reduction changed.
                            // SAFETY: the batched load spans BLOCKS_PER_ITER
                            // consecutive blocks starting at `blk_base`, so it
                            // must never straddle the end of row `n`. That
                            // requires `(ncols / K_SPLIT) % VL == 0`, which is
                            // EXACTLY what each band predicate in
                            // `laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m`
                            // asserts (its modulus is VL*K_SPLIT: 2048, 1024,
                            // 512, 256). Do NOT add an ncols band without that
                            // property. Gate:
                            // `tests/kquant_batched_meta_bit_identity.rs`.
                            simd<uint8_t, BLOCKS_PER_ITER * 12> sc_vec =
                                block_load<uint8_t, BLOCKS_PER_ITER * 12>(
                                    scales_base + (size_t)n * blocks_per_row * 12 + blk_base * 12,
                                    properties{alignment<1>});
                            simd<sycl::half, BLOCKS_PER_ITER> d_h =
                                block_load<sycl::half, BLOCKS_PER_ITER>(
                                    d_base + (size_t)n * blocks_per_row + blk_base,
                                    properties{alignment<2>});
                            simd<sycl::half, BLOCKS_PER_ITER> dmin_h =
                                block_load<sycl::half, BLOCKS_PER_ITER>(
                                    dmin_base + (size_t)n * blocks_per_row + blk_base,
                                    properties{alignment<2>});
                            simd<float, BLOCKS_PER_ITER> d_f    = d_h;
                            simd<float, BLOCKS_PER_ITER> dmin_f = dmin_h;

                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                const int blk = blk_base + b;
                                const uint8_t* qs_p = qs_base + (size_t)n * blocks_per_row * 128 + blk * 128;
                                const uint8_t* qh_p = qh_base + (size_t)n * blocks_per_row * 32  + blk * 32;
                                simd<uint8_t, 64> qs_a = block_load<uint8_t, 64>(qs_p + 0);
                                simd<uint8_t, 64> qs_b = block_load<uint8_t, 64>(qs_p + 64);
                                simd<uint8_t, 32> qh_v = block_load<uint8_t, 32>(qh_p);

                                float sc[8], mn[8];
                                decode_q4k_scales_vec(
                                    sc_vec.template select<12, 1>(b * 12), sc, mn);
                                q5k_block_accum_m_sc<M_SUB>(
                                    sc, mn, qs_a, qs_b, qh_v, d_f[b], dmin_f[b],
                                    input + (size_t)m_base * ncols + k_base + b * QK_K,
                                    ncols, n_valid, acc_v);
                            }
                        }
                    }
                }

                #pragma unroll
                for (int mi = 0; mi < M_SUB; mi++) {
                    if (mi >= n_valid) break;
                    float s = detail::sum<float, float, 32>(acc_v[mi]);
                    uint32_t slm_off =
                        ((row_tid * M_SUB + mi) * K_SPLIT + k_tid) * (uint32_t)sizeof(float);
                    simd<float, 1> sv = s;
                    slm_block_store<float, 1>(slm_off, sv);
                }
                barrier();

                if (k_tid == 0 && row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        #pragma unroll
                        for (int mi = 0; mi < M_SUB; mi++) {
                            if (mi >= n_valid) break;
                            uint32_t slm_base =
                                (row_tid * M_SUB + mi) * K_SPLIT * (uint32_t)sizeof(float);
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
                                ((uint16_t*)output)[(size_t)(m_base + mi) * nrows + n] =
                                    sycl::bit_cast<uint16_t>(bv);
                            } else {
                                ((float*)output)[(size_t)(m_base + mi) * nrows + n] = result;
                            }
                        }
                    }
                }
            });
    });
}

template<int VL, int K_SPLIT, typename OutputT = float>
static inline int dispatch_q5_k_bf16in_m(
    sycl::queue& queue,
    const sycl::half* d, const sycl::half* dmin,
    const uint8_t* sc, const uint8_t* qh, const uint8_t* qs,
    const uint16_t* input, OutputT* output,
    int nrows, int ncols, int m)
{
    // M_SUB = per-work-item activation-row count, capped at 8 (M_SUB>8 spills:
    // the fully-unrolled M loop + per-m simd<float,32> accumulators + the 8
    // decoded-weight vectors share the GRF budget; same cliff measured on the
    // sibling Q6_K kernel). The m axis above M_SUB is split across the GRID
    // inside ONE launch (`n_subs`, see `submit_q5_k_soa_bf16in_m`); the earlier
    // host-side tiling loop issued ceil(m/8) launches instead. Bands round m up
    // tightly (an unused M_SUB slot costs a wasted FMA on the constant-trip loop).
    const int want = (m < 8) ? m : 8;
    if (want <= 2) {
        submit_q5_k_soa_bf16in_m<4, VL, K_SPLIT, 2, OutputT>(queue, d, dmin, sc, qh, qs, input, output, nrows, ncols, m);
    } else if (want <= 4) {
        submit_q5_k_soa_bf16in_m<4, VL, K_SPLIT, 4, OutputT>(queue, d, dmin, sc, qh, qs, input, output, nrows, ncols, m);
    } else if (want <= 6) {
        submit_q5_k_soa_bf16in_m<4, VL, K_SPLIT, 6, OutputT>(queue, d, dmin, sc, qh, qs, input, output, nrows, ncols, m);
    } else {
        submit_q5_k_soa_bf16in_m<4, VL, K_SPLIT, 8, OutputT>(queue, d, dmin, sc, qh, qs, input, output, nrows, ncols, m);
    }
    return 0;
}

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m(
    const void* d_base,
    const void* dmin_base,
    const void* scales_base,
    const void* qh_base,
    const void* qs_base,
    const uint16_t* input,
    float* output,
    int nrows, int ncols, int m)
{
    try {
        // S3 KD: the m axis is grid-split in-kernel (M_SUB <= 8 per work-item), so
        // one launch serves ANY m >= 1. FIX16-K lifted the old upper bound
        // (LAIATH_SOA_M_GRID_MAX = 128, before that 15): a larger m only adds
        // work-groups (size_t grid), per-row math is unchanged (C-RILIFT).
        if (m <= 0) return -1;
        if (m == 1) {
            return laiath_esimd_dequant_matvec_q5_k_soa_bf16in(
                d_base, dmin_base, scales_base, qh_base, qs_base, input, output, nrows, ncols);
        }
        auto& queue = get_queue();
        const sycl::half* d    = (const sycl::half*)d_base;
        const sycl::half* dmin = (const sycl::half*)dmin_base;
        const uint8_t*    sc   = (const uint8_t*)scales_base;
        const uint8_t*    qh   = (const uint8_t*)qh_base;
        const uint8_t*    qs   = (const uint8_t*)qs_base;

        if (ncols >= 4096 && (ncols % 2048) == 0) {
            return dispatch_q5_k_bf16in_m<512, 4>(queue, d, dmin, sc, qh, qs, input, output, nrows, ncols, m);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            return dispatch_q5_k_bf16in_m<512, 2>(queue, d, dmin, sc, qh, qs, input, output, nrows, ncols, m);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            return dispatch_q5_k_bf16in_m<512, 1>(queue, d, dmin, sc, qh, qs, input, output, nrows, ncols, m);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            return dispatch_q5_k_bf16in_m<256, 1>(queue, d, dmin, sc, qh, qs, input, output, nrows, ncols, m);
        } else {
            std::fprintf(stderr, "[LAIATH] q5_k_soa_bf16in_m: unsupported ncols=%d\n", ncols);
            return -1;
        }
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_k_soa_bf16in_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_k_soa_bf16in_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q5_k_soa_bf16in_m unknown foreign exception\n");
        return -3;
    }
}

// Public FFI: bf16 input [m, ncols] → bf16 output [m, nrows], Q5_K SOA.
// Same math as _bf16in_m but stores the f32 result as bf16 (RTE rounding).
// M=1 routes to the seq=1 _bf16io kernel.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q5_k_soa_bf16io_m(
    const void* d_base,
    const void* dmin_base,
    const void* scales_base,
    const void* qh_base,
    const void* qs_base,
    const uint16_t* input,
    uint16_t* output,
    int nrows, int ncols, int m)
{
    try {
        // S3 KD: the m axis is grid-split in-kernel (M_SUB <= 8 per work-item), so
        // one launch serves ANY m >= 1. FIX16-K lifted the old upper bound
        // (LAIATH_SOA_M_GRID_MAX = 128, before that 15): a larger m only adds
        // work-groups (size_t grid), per-row math is unchanged (C-RILIFT).
        if (m <= 0) return -1;
        if (m == 1) {
            return laiath_esimd_dequant_matvec_q5_k_soa_bf16io(
                d_base, dmin_base, scales_base, qh_base, qs_base, input, output, nrows, ncols);
        }
        auto& queue = get_queue();
        const sycl::half* d    = (const sycl::half*)d_base;
        const sycl::half* dmin = (const sycl::half*)dmin_base;
        const uint8_t*    sc   = (const uint8_t*)scales_base;
        const uint8_t*    qh   = (const uint8_t*)qh_base;
        const uint8_t*    qs   = (const uint8_t*)qs_base;

        if (ncols >= 4096 && (ncols % 2048) == 0) {
            return dispatch_q5_k_bf16in_m<512, 4, uint16_t>(queue, d, dmin, sc, qh, qs, input, output, nrows, ncols, m);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            return dispatch_q5_k_bf16in_m<512, 2, uint16_t>(queue, d, dmin, sc, qh, qs, input, output, nrows, ncols, m);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            return dispatch_q5_k_bf16in_m<512, 1, uint16_t>(queue, d, dmin, sc, qh, qs, input, output, nrows, ncols, m);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            return dispatch_q5_k_bf16in_m<256, 1, uint16_t>(queue, d, dmin, sc, qh, qs, input, output, nrows, ncols, m);
        } else {
            std::fprintf(stderr, "[LAIATH] q5_k_soa_bf16io_m: unsupported ncols=%d\n", ncols);
            return -1;
        }
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_k_soa_bf16io_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_k_soa_bf16io_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q5_k_soa_bf16io_m unknown foreign exception\n");
        return -3;
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// Chunked-MoE Q4_K GGEMV — one submit covers all experts.
//
// Replaces the per-expert `submit_q4_k_soa_bf16in_m` launch loop used by the
// K-quant MoE Option A hybrid GGEMV arm. Collapses 12K+ kernel launches per
// forward (at seq=1348, 256 experts × 3 projs × ~ceil(nt/15)) into a single
// parallel_for.
//
// Inner per-work-item math is identical to `submit_q4_k_soa_bf16in_m` — same
// VL=512, ROWS=4, K_SPLIT=N, SLM tree reduce — so correctness carries over
// exactly. Only the outer dispatch grid differs: one extra dimension over
// chunks, with per-chunk pointer offsets read from the chunks[] array.
//
// Contract (matches Q4_0 LGRF chunked ggemm):
//   chunks[num_chunks][3] = {eid, t0, nt}
//     eid : expert id  (index into per-expert SOA arena)
//     t0  : first input row for this chunk
//     nt  : number of input rows (≤ M_MAX — caller splits larger nt)
//   input_bf16  [total_rows, ncols] — activations pre-gathered per expert
//   output_*    [total_rows, nrows]
// Per-expert stride bytes (same for all 4 K-quant dtypes):
//   d/dmin: nrows * bpr * sizeof(fp16)     (fp16)
//   scales: nrows * bpr * 12               (packed 6-bit)
//   qs:     nrows * bpr * 128              (nibble-packed)
//   qh:     nrows * bpr * 32               (Q5_K only)
//
// Primitive signature mirrors submit_q4_k_soa_bf16in_m's <ROWS, VL, K_SPLIT,
// M_MAX, OutputT> template params.
template<int ROWS, int VL, int K_SPLIT, int M_MAX, typename OutputT>
static inline void submit_q4_k_soa_bf16in_chunked(
    sycl::queue& queue,
    const int*        chunks,      // [num_chunks, 3]
    int               num_chunks,
    const sycl::half* d_base,      // per-expert stride = nrows*bpr
    const sycl::half* dmin_base,
    const uint8_t*    scales_base, // per-expert stride = nrows*bpr*12
    const uint8_t*    qs_base,     // per-expert stride = nrows*bpr*128
    const uint16_t*   input,       // [total_rows, ncols]
    OutputT*          output,      // [total_rows, nrows]
    int nrows, int ncols)
{
    static_assert(VL == 256 || VL == 512, "Q4_K chunked: VL must be 256 or 512");
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    constexpr int BLOCKS_PER_ITER = VL / QK_K;

    const int blocks_per_row = ncols / QK_K;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    const int groups_per_chunk = num_groups;
    const int total_groups     = num_chunks * groups_per_chunk;
    const int global_size      = total_groups * local_size;

    // Per-expert stride constants in bytes.
    const size_t exp_stride_d   = (size_t)nrows * blocks_per_row;
    const size_t exp_stride_sc  = (size_t)nrows * blocks_per_row * 12;
    const size_t exp_stride_qs  = (size_t)nrows * blocks_per_row * 128;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = ROWS * K_SPLIT * M_MAX * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id = (int)it.get_local_id(0);
                const int group_id = (int)it.get_group(0);
                const int chunk_id = group_id / groups_per_chunk;
                const int n_group  = group_id % groups_per_chunk;
                const int n_start  = n_group * ROWS;
                if (chunk_id >= num_chunks) return;
                if (n_start >= nrows) return;

                // Per-chunk dispatch: read {eid, t0, nt} once at top.
                const int eid = chunks[chunk_id * 3 + 0];
                const int t0  = chunks[chunk_id * 3 + 1];
                const int m   = chunks[chunk_id * 3 + 2];
                if (m <= 0) return;

                // Offset per-expert bases into this expert's weight slab.
                const sycl::half* d_e    = d_base    + (size_t)eid * exp_stride_d;
                const sycl::half* dmin_e = dmin_base + (size_t)eid * exp_stride_d;
                const uint8_t*    sc_e   = scales_base + (size_t)eid * exp_stride_sc;
                const uint8_t*    qs_e   = qs_base     + (size_t)eid * exp_stride_qs;
                // Offset input/output into this chunk's [t0..t0+m) row slice.
                const uint16_t*   input_c  = input  + (size_t)t0 * ncols;
                OutputT*          output_c = output + (size_t)t0 * nrows;

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                float partial[M_MAX][8];
                #pragma unroll
                for (int mi = 0; mi < M_MAX; mi++) {
                    #pragma unroll
                    for (int a = 0; a < 8; a++) partial[mi][a] = 0.0f;
                }
                int acc_idx = 0;

                // R97m: hoist `min(M_MAX, m)` out of the K-loop. The inner
                // M-loop bound becomes loop-invariant in K, letting the
                // compiler unroll cleanly without a per-iteration `break`
                // check polluting the dpas-dot-add critical path.
                const int m_eff = m < M_MAX ? m : M_MAX;
                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / QK_K;

                            simd<uint8_t, 64> qs_a_cache[BLOCKS_PER_ITER];
                            simd<uint8_t, 64> qs_b_cache[BLOCKS_PER_ITER];
                            const uint8_t*    sc_cache  [BLOCKS_PER_ITER];
                            float             d_cache   [BLOCKS_PER_ITER];
                            float             dmin_cache[BLOCKS_PER_ITER];

                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                const int blk = blk_base + b;
                                const uint8_t* qs_p = qs_e + (size_t)n * blocks_per_row * 128 + blk * 128;
                                sc_cache[b]   = sc_e + (size_t)n * blocks_per_row * 12 + blk * 12;
                                d_cache[b]    = (float)(d_e   [(size_t)n * blocks_per_row + blk]);
                                dmin_cache[b] = (float)(dmin_e[(size_t)n * blocks_per_row + blk]);
                                qs_a_cache[b] = block_load<uint8_t, 64>(qs_p + 0);
                                qs_b_cache[b] = block_load<uint8_t, 64>(qs_p + 64);
                            }

                            using sycl::ext::oneapi::bfloat16;
                            for (int mi = 0; mi < m_eff; mi++) {
                                float block_sum = 0.0f;
                                #pragma unroll
                                for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                    const bfloat16* ib = reinterpret_cast<const bfloat16*>(
                                        input_c + (size_t)mi * ncols + k_base + b * QK_K);
                                    simd<float, 64> x0 = block_load<bfloat16, 64>(ib + 0 * 64);
                                    simd<float, 64> x1 = block_load<bfloat16, 64>(ib + 1 * 64);
                                    simd<float, 64> x2 = block_load<bfloat16, 64>(ib + 2 * 64);
                                    simd<float, 64> x3 = block_load<bfloat16, 64>(ib + 3 * 64);
                                    block_sum += q4k_block_dot_bf16in(
                                        sc_cache[b], qs_a_cache[b], qs_b_cache[b],
                                        d_cache[b], dmin_cache[b],
                                        x0, x1, x2, x3);
                                }
                                partial[mi][acc_idx] += block_sum;
                            }
                            acc_idx = (acc_idx + 1) & 0x7;
                        }
                    }
                }

                for (int mi = 0; mi < m_eff; mi++) {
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
                                ((uint16_t*)output_c)[(size_t)mi * nrows + n] =
                                    sycl::bit_cast<uint16_t>(bv);
                            } else {
                                ((float*)output_c)[(size_t)mi * nrows + n] = result;
                            }
                        }
                    }
                }
            });
    });
}

template<int VL, int K_SPLIT, typename OutputT>
static inline int dispatch_q4_k_bf16in_chunked(
    sycl::queue& queue,
    const int* chunks, int num_chunks,
    const sycl::half* d, const sycl::half* dmin,
    const uint8_t* sc, const uint8_t* qs,
    const uint16_t* input, OutputT* output,
    int nrows, int ncols, int m_max_hint)
{
    // M_MAX template tiers. Power-of-2 aligned for clean GRF allocation
    // (R97m: removed legacy 15-tier in favor of 16, added 32-tier).
    // Inner kernel `if (mi >= m) break` ensures NO redundant compute for
    // chunks with nt < tier — at nt=27 with tier=32, only 27 iters fire.
    if (m_max_hint <= 2) {
        submit_q4_k_soa_bf16in_chunked<4, VL, K_SPLIT, 2, OutputT>(
            queue, chunks, num_chunks, d, dmin, sc, qs, input, output, nrows, ncols);
    } else if (m_max_hint <= 4) {
        submit_q4_k_soa_bf16in_chunked<4, VL, K_SPLIT, 4, OutputT>(
            queue, chunks, num_chunks, d, dmin, sc, qs, input, output, nrows, ncols);
    } else if (m_max_hint <= 8) {
        submit_q4_k_soa_bf16in_chunked<4, VL, K_SPLIT, 8, OutputT>(
            queue, chunks, num_chunks, d, dmin, sc, qs, input, output, nrows, ncols);
    } else if (m_max_hint <= 16) {
        submit_q4_k_soa_bf16in_chunked<4, VL, K_SPLIT, 16, OutputT>(
            queue, chunks, num_chunks, d, dmin, sc, qs, input, output, nrows, ncols);
    } else {
        submit_q4_k_soa_bf16in_chunked<4, VL, K_SPLIT, 32, OutputT>(
            queue, chunks, num_chunks, d, dmin, sc, qs, input, output, nrows, ncols);
    }
    return 0;
}

// Public FFI: chunked Q4_K GGEMV, bf16 in → bf16 out (matches LGRF contract).
extern "C" LAIATH_API
int laiath_esimd_ggemv_q4_k_soa_bf16io_chunked(
    const void* chunks_i32,      // [num_chunks, 3] int32 device ptr
    int         num_chunks,
    const void* d_base,          // fp16 [E, nrows, bpr]
    const void* dmin_base,       // fp16
    const void* scales_base,     // u8   [E, nrows, bpr, 12]
    const void* qs_base,         // u8   [E, nrows, bpr, 128]
    const uint16_t* input,       // [total_rows, ncols] bf16
    uint16_t* output,            // [total_rows, nrows] bf16
    int nrows, int ncols, int m_max_hint)
{
    try {
        if (num_chunks <= 0) return 0;
        auto& queue = get_queue();
        const int* chunks = reinterpret_cast<const int*>(chunks_i32);
        const sycl::half* d    = (const sycl::half*)d_base;
        const sycl::half* dmin = (const sycl::half*)dmin_base;
        const uint8_t*    sc   = (const uint8_t*)scales_base;
        const uint8_t*    qs   = (const uint8_t*)qs_base;

        if (ncols >= 4096 && (ncols % 2048) == 0) {
            return dispatch_q4_k_bf16in_chunked<512, 4, uint16_t>(
                queue, chunks, num_chunks, d, dmin, sc, qs, input, output,
                nrows, ncols, m_max_hint);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            return dispatch_q4_k_bf16in_chunked<512, 2, uint16_t>(
                queue, chunks, num_chunks, d, dmin, sc, qs, input, output,
                nrows, ncols, m_max_hint);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            return dispatch_q4_k_bf16in_chunked<512, 1, uint16_t>(
                queue, chunks, num_chunks, d, dmin, sc, qs, input, output,
                nrows, ncols, m_max_hint);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            return dispatch_q4_k_bf16in_chunked<256, 1, uint16_t>(
                queue, chunks, num_chunks, d, dmin, sc, qs, input, output,
                nrows, ncols, m_max_hint);
        } else {
            std::fprintf(stderr, "[LAIATH] q4_k chunked: unsupported ncols=%d\n", ncols);
            return -1;
        }
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k chunked error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k chunked error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4_k chunked unknown foreign exception\n");
        return -3;
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// Gemma 4 fused gate+up Q4_K chunked GGEMV.
//
// Same compute kernel as `submit_q4_k_soa_bf16in_chunked` but with explicit
// `(d_stride_elems, sc_stride_bytes, qs_stride_bytes, row_offset)` so the
// caller can target either the gate-half or up-half of Gemma 4's fused
// gate_up_exps_q4k_soa tensor (per-expert stride = 2*intermediate*bpr,
// gate at row_offset=0, up at row_offset=intermediate).
//
// Shape contract per chunk:
//   chunks[c] = (eid, t0, m)  — same as the un-strided variant
//   d_e    = d_base    + eid * exp_stride_d  + row_offset * blocks_per_row
//   dmin_e = dmin_base + eid * exp_stride_d  + row_offset * blocks_per_row
//   sc_e   = sc_base   + eid * exp_stride_sc + row_offset * blocks_per_row * 12
//   qs_e   = qs_base   + eid * exp_stride_qs + row_offset * blocks_per_row * 128
// Output: [total_rows, nrows] bf16  (= unchanged from un-strided variant —
// nrows is the per-chunk row count, e.g. 704 for gate or up half alone).
template<int ROWS, int VL, int K_SPLIT, int M_MAX, typename OutputT>
static inline void submit_q4_k_soa_bf16in_chunked_strided(
    sycl::queue& queue,
    const int*        chunks,
    int               num_chunks,
    const sycl::half* d_base,
    const sycl::half* dmin_base,
    const uint8_t*    scales_base,
    const uint8_t*    qs_base,
    const uint16_t*   input,
    OutputT*          output,
    int nrows, int ncols,
    size_t exp_stride_d_elems,    // typically 2*nrows*bpr for fused
    size_t exp_stride_sc_bytes,   // typically 2*nrows*bpr*12
    size_t exp_stride_qs_bytes,   // typically 2*nrows*bpr*128
    size_t row_off_blk)           // 0 for gate, nrows for up
{
    static_assert(VL == 256 || VL == 512, "Q4_K chunked-strided: VL must be 256 or 512");
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    constexpr int BLOCKS_PER_ITER = VL / QK_K;

    const int blocks_per_row = ncols / QK_K;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    const int groups_per_chunk = num_groups;
    const int total_groups     = num_chunks * groups_per_chunk;
    const int global_size      = total_groups * local_size;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = ROWS * K_SPLIT * M_MAX * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id = (int)it.get_local_id(0);
                const int group_id = (int)it.get_group(0);
                const int chunk_id = group_id / groups_per_chunk;
                const int n_group  = group_id % groups_per_chunk;
                const int n_start  = n_group * ROWS;
                if (chunk_id >= num_chunks) return;
                if (n_start >= nrows) return;

                const int eid = chunks[chunk_id * 3 + 0];
                const int t0  = chunks[chunk_id * 3 + 1];
                const int m   = chunks[chunk_id * 3 + 2];
                if (m <= 0) return;

                // Offset per-expert bases AND apply row_offset (gate vs up half).
                const sycl::half* d_e    = d_base    + (size_t)eid * exp_stride_d_elems + row_off_blk;
                const sycl::half* dmin_e = dmin_base + (size_t)eid * exp_stride_d_elems + row_off_blk;
                const uint8_t*    sc_e   = scales_base + (size_t)eid * exp_stride_sc_bytes + row_off_blk * 12;
                const uint8_t*    qs_e   = qs_base     + (size_t)eid * exp_stride_qs_bytes + row_off_blk * 128;
                const uint16_t*   input_c  = input  + (size_t)t0 * ncols;
                OutputT*          output_c = output + (size_t)t0 * nrows;

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                float partial[M_MAX][8];
                #pragma unroll
                for (int mi = 0; mi < M_MAX; mi++) {
                    #pragma unroll
                    for (int a = 0; a < 8; a++) partial[mi][a] = 0.0f;
                }
                int acc_idx = 0;
                const int m_eff = m < M_MAX ? m : M_MAX;
                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;
                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / QK_K;
                            simd<uint8_t, 64> qs_a_cache[BLOCKS_PER_ITER];
                            simd<uint8_t, 64> qs_b_cache[BLOCKS_PER_ITER];
                            const uint8_t*    sc_cache  [BLOCKS_PER_ITER];
                            float             d_cache   [BLOCKS_PER_ITER];
                            float             dmin_cache[BLOCKS_PER_ITER];
                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                const int blk = blk_base + b;
                                const uint8_t* qs_p = qs_e + (size_t)n * blocks_per_row * 128 + blk * 128;
                                sc_cache[b]   = sc_e + (size_t)n * blocks_per_row * 12 + blk * 12;
                                d_cache[b]    = (float)(d_e   [(size_t)n * blocks_per_row + blk]);
                                dmin_cache[b] = (float)(dmin_e[(size_t)n * blocks_per_row + blk]);
                                qs_a_cache[b] = block_load<uint8_t, 64>(qs_p + 0);
                                qs_b_cache[b] = block_load<uint8_t, 64>(qs_p + 64);
                            }
                            using sycl::ext::oneapi::bfloat16;
                            for (int mi = 0; mi < m_eff; mi++) {
                                float block_sum = 0.0f;
                                #pragma unroll
                                for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                    const bfloat16* ib = reinterpret_cast<const bfloat16*>(
                                        input_c + (size_t)mi * ncols + k_base + b * QK_K);
                                    simd<float, 64> x0 = block_load<bfloat16, 64>(ib + 0 * 64);
                                    simd<float, 64> x1 = block_load<bfloat16, 64>(ib + 1 * 64);
                                    simd<float, 64> x2 = block_load<bfloat16, 64>(ib + 2 * 64);
                                    simd<float, 64> x3 = block_load<bfloat16, 64>(ib + 3 * 64);
                                    block_sum += q4k_block_dot_bf16in(
                                        sc_cache[b], qs_a_cache[b], qs_b_cache[b],
                                        d_cache[b], dmin_cache[b],
                                        x0, x1, x2, x3);
                                }
                                partial[mi][acc_idx] += block_sum;
                            }
                            acc_idx = (acc_idx + 1) & 0x7;
                        }
                    }
                }
                for (int mi = 0; mi < m_eff; mi++) {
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
                                ((uint16_t*)output_c)[(size_t)mi * nrows + n] =
                                    sycl::bit_cast<uint16_t>(bv);
                            } else {
                                ((float*)output_c)[(size_t)mi * nrows + n] = result;
                            }
                        }
                    }
                }
            });
    });
}

template<int VL, int K_SPLIT, typename OutputT>
static inline int dispatch_q4_k_bf16in_chunked_strided(
    sycl::queue& queue,
    const int* chunks, int num_chunks,
    const sycl::half* d, const sycl::half* dmin,
    const uint8_t* sc, const uint8_t* qs,
    const uint16_t* input, OutputT* output,
    int nrows, int ncols, int m_max_hint,
    size_t exp_stride_d_elems, size_t exp_stride_sc_bytes,
    size_t exp_stride_qs_bytes, size_t row_off_blk)
{
    if (m_max_hint <= 2) {
        submit_q4_k_soa_bf16in_chunked_strided<4, VL, K_SPLIT, 2, OutputT>(
            queue, chunks, num_chunks, d, dmin, sc, qs, input, output, nrows, ncols,
            exp_stride_d_elems, exp_stride_sc_bytes, exp_stride_qs_bytes, row_off_blk);
    } else if (m_max_hint <= 4) {
        submit_q4_k_soa_bf16in_chunked_strided<4, VL, K_SPLIT, 4, OutputT>(
            queue, chunks, num_chunks, d, dmin, sc, qs, input, output, nrows, ncols,
            exp_stride_d_elems, exp_stride_sc_bytes, exp_stride_qs_bytes, row_off_blk);
    } else if (m_max_hint <= 8) {
        submit_q4_k_soa_bf16in_chunked_strided<4, VL, K_SPLIT, 8, OutputT>(
            queue, chunks, num_chunks, d, dmin, sc, qs, input, output, nrows, ncols,
            exp_stride_d_elems, exp_stride_sc_bytes, exp_stride_qs_bytes, row_off_blk);
    } else if (m_max_hint <= 16) {
        submit_q4_k_soa_bf16in_chunked_strided<4, VL, K_SPLIT, 16, OutputT>(
            queue, chunks, num_chunks, d, dmin, sc, qs, input, output, nrows, ncols,
            exp_stride_d_elems, exp_stride_sc_bytes, exp_stride_qs_bytes, row_off_blk);
    } else {
        submit_q4_k_soa_bf16in_chunked_strided<4, VL, K_SPLIT, 32, OutputT>(
            queue, chunks, num_chunks, d, dmin, sc, qs, input, output, nrows, ncols,
            exp_stride_d_elems, exp_stride_sc_bytes, exp_stride_qs_bytes, row_off_blk);
    }
    return 0;
}

// Public FFI: stride-aware chunked Q4_K GGEMV.
//
// Lets Gemma 4 reuse the chunked kernel against its FUSED gate+up SOA
// without splitting the tensor at load time. Caller passes:
//   exp_stride_d_elems  = 2 * nrows * blocks_per_row    (full per-expert d/dmin stride)
//   exp_stride_sc_bytes = 2 * nrows * blocks_per_row * 12
//   exp_stride_qs_bytes = 2 * nrows * blocks_per_row * 128
//   row_off_blocks      = 0 for gate-half, nrows for up-half
extern "C" LAIATH_API
int laiath_esimd_ggemv_q4_k_soa_bf16io_chunked_strided(
    const void* chunks_i32,
    int         num_chunks,
    const void* d_base,
    const void* dmin_base,
    const void* scales_base,
    const void* qs_base,
    const uint16_t* input,
    uint16_t* output,
    int nrows, int ncols, int m_max_hint,
    long long exp_stride_d_elems,
    long long exp_stride_sc_bytes,
    long long exp_stride_qs_bytes,
    long long row_off_blocks)
{
    try {
        if (num_chunks <= 0) return 0;
        auto& queue = get_queue();
        const int* chunks = reinterpret_cast<const int*>(chunks_i32);
        const sycl::half* d    = (const sycl::half*)d_base;
        const sycl::half* dmin = (const sycl::half*)dmin_base;
        const uint8_t*    sc   = (const uint8_t*)scales_base;
        const uint8_t*    qs   = (const uint8_t*)qs_base;
        size_t sd  = (size_t)exp_stride_d_elems;
        size_t ssc = (size_t)exp_stride_sc_bytes;
        size_t sqs = (size_t)exp_stride_qs_bytes;
        size_t roff = (size_t)row_off_blocks;

        if (ncols >= 4096 && (ncols % 2048) == 0) {
            return dispatch_q4_k_bf16in_chunked_strided<512, 4, uint16_t>(
                queue, chunks, num_chunks, d, dmin, sc, qs, input, output,
                nrows, ncols, m_max_hint, sd, ssc, sqs, roff);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            return dispatch_q4_k_bf16in_chunked_strided<512, 2, uint16_t>(
                queue, chunks, num_chunks, d, dmin, sc, qs, input, output,
                nrows, ncols, m_max_hint, sd, ssc, sqs, roff);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            return dispatch_q4_k_bf16in_chunked_strided<512, 1, uint16_t>(
                queue, chunks, num_chunks, d, dmin, sc, qs, input, output,
                nrows, ncols, m_max_hint, sd, ssc, sqs, roff);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            return dispatch_q4_k_bf16in_chunked_strided<256, 1, uint16_t>(
                queue, chunks, num_chunks, d, dmin, sc, qs, input, output,
                nrows, ncols, m_max_hint, sd, ssc, sqs, roff);
        } else {
            std::fprintf(stderr, "[LAIATH] q4_k chunked-strided: unsupported ncols=%d\n", ncols);
            return -1;
        }
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k chunked-strided error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k chunked-strided error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4_k chunked-strided unknown foreign exception\n");
        return -3;
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// Chunked-MoE Q5_K GGEMV — one submit covers all experts. Same pattern as
// the Q4_K chunked kernel above, plus the qh bit-plane (32 B/super-block).
// Per-expert stride for qh: nrows * bpr * 32 bytes.
template<int ROWS, int VL, int K_SPLIT, int M_MAX, typename OutputT>
static inline void submit_q5_k_soa_bf16in_chunked(
    sycl::queue& queue,
    const int*        chunks,
    int               num_chunks,
    const sycl::half* d_base,
    const sycl::half* dmin_base,
    const uint8_t*    scales_base,
    const uint8_t*    qh_base,
    const uint8_t*    qs_base,
    const uint16_t*   input,
    OutputT*          output,
    int nrows, int ncols)
{
    static_assert(VL == 256 || VL == 512, "Q5_K chunked: VL must be 256 or 512");
    constexpr bool bf16_out = std::is_same_v<OutputT, uint16_t>;
    constexpr int BLOCKS_PER_ITER = VL / QK_K;

    const int blocks_per_row = ncols / QK_K;
    const int K_PER_THREAD   = ncols / K_SPLIT;
    const int num_groups     = (nrows + ROWS - 1) / ROWS;
    const int local_size     = ROWS * K_SPLIT;
    const int groups_per_chunk = num_groups;
    const int total_groups     = num_chunks * groups_per_chunk;
    const int global_size      = total_groups * local_size;

    const size_t exp_stride_d   = (size_t)nrows * blocks_per_row;
    const size_t exp_stride_sc  = (size_t)nrows * blocks_per_row * 12;
    const size_t exp_stride_qh  = (size_t)nrows * blocks_per_row * 32;
    const size_t exp_stride_qs  = (size_t)nrows * blocks_per_row * 128;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(global_size, local_size),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_SIZE = ROWS * K_SPLIT * M_MAX * (int)sizeof(float);
                slm_init(SLM_SIZE);

                const int local_id = (int)it.get_local_id(0);
                const int group_id = (int)it.get_group(0);
                const int chunk_id = group_id / groups_per_chunk;
                const int n_group  = group_id % groups_per_chunk;
                const int n_start  = n_group * ROWS;
                if (chunk_id >= num_chunks) return;
                if (n_start >= nrows) return;

                const int eid = chunks[chunk_id * 3 + 0];
                const int t0  = chunks[chunk_id * 3 + 1];
                const int m   = chunks[chunk_id * 3 + 2];
                if (m <= 0) return;

                const sycl::half* d_e    = d_base    + (size_t)eid * exp_stride_d;
                const sycl::half* dmin_e = dmin_base + (size_t)eid * exp_stride_d;
                const uint8_t*    sc_e   = scales_base + (size_t)eid * exp_stride_sc;
                const uint8_t*    qh_e   = qh_base     + (size_t)eid * exp_stride_qh;
                const uint8_t*    qs_e   = qs_base     + (size_t)eid * exp_stride_qs;
                const uint16_t*   input_c  = input  + (size_t)t0 * ncols;
                OutputT*          output_c = output + (size_t)t0 * nrows;

                const int k_tid   = local_id % K_SPLIT;
                const int row_tid = local_id / K_SPLIT;

                float partial[M_MAX][8];
                #pragma unroll
                for (int mi = 0; mi < M_MAX; mi++) {
                    #pragma unroll
                    for (int a = 0; a < 8; a++) partial[mi][a] = 0.0f;
                }
                int acc_idx = 0;

                // R97m: hoist `min(M_MAX, m)` out of K-loop (no break in hot path).
                const int m_eff = m < M_MAX ? m : M_MAX;
                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / QK_K;

                            simd<uint8_t, 64> qs_a_cache[BLOCKS_PER_ITER];
                            simd<uint8_t, 64> qs_b_cache[BLOCKS_PER_ITER];
                            simd<uint8_t, 32> qh_cache  [BLOCKS_PER_ITER];
                            const uint8_t*    sc_cache  [BLOCKS_PER_ITER];
                            float             d_cache   [BLOCKS_PER_ITER];
                            float             dmin_cache[BLOCKS_PER_ITER];

                            #pragma unroll
                            for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                const int blk = blk_base + b;
                                const uint8_t* qs_p = qs_e + (size_t)n * blocks_per_row * 128 + blk * 128;
                                const uint8_t* qh_p = qh_e + (size_t)n * blocks_per_row * 32 + blk * 32;
                                sc_cache[b]   = sc_e + (size_t)n * blocks_per_row * 12 + blk * 12;
                                d_cache[b]    = (float)(d_e   [(size_t)n * blocks_per_row + blk]);
                                dmin_cache[b] = (float)(dmin_e[(size_t)n * blocks_per_row + blk]);
                                qs_a_cache[b] = block_load<uint8_t, 64>(qs_p + 0);
                                qs_b_cache[b] = block_load<uint8_t, 64>(qs_p + 64);
                                qh_cache[b]   = block_load<uint8_t, 32>(qh_p);
                            }

                            using sycl::ext::oneapi::bfloat16;
                            for (int mi = 0; mi < m_eff; mi++) {
                                float block_sum = 0.0f;
                                #pragma unroll
                                for (int b = 0; b < BLOCKS_PER_ITER; b++) {
                                    const bfloat16* ib = reinterpret_cast<const bfloat16*>(
                                        input_c + (size_t)mi * ncols + k_base + b * QK_K);
                                    simd<float, 64> x0 = block_load<bfloat16, 64>(ib + 0 * 64);
                                    simd<float, 64> x1 = block_load<bfloat16, 64>(ib + 1 * 64);
                                    simd<float, 64> x2 = block_load<bfloat16, 64>(ib + 2 * 64);
                                    simd<float, 64> x3 = block_load<bfloat16, 64>(ib + 3 * 64);
                                    block_sum += q5k_block_dot_bf16in(
                                        sc_cache[b], qs_a_cache[b], qs_b_cache[b],
                                        qh_cache[b], d_cache[b], dmin_cache[b],
                                        x0, x1, x2, x3);
                                }
                                partial[mi][acc_idx] += block_sum;
                            }
                            acc_idx = (acc_idx + 1) & 0x7;
                        }
                    }
                }

                for (int mi = 0; mi < m_eff; mi++) {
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
                        for (int mi = 0; mi < m_eff; mi++) {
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
                                ((uint16_t*)output_c)[(size_t)mi * nrows + n] =
                                    sycl::bit_cast<uint16_t>(bv);
                            } else {
                                ((float*)output_c)[(size_t)mi * nrows + n] = result;
                            }
                        }
                    }
                }
            });
    });
}

template<int VL, int K_SPLIT, typename OutputT>
static inline int dispatch_q5_k_bf16in_chunked(
    sycl::queue& queue,
    const int* chunks, int num_chunks,
    const sycl::half* d, const sycl::half* dmin,
    const uint8_t* sc, const uint8_t* qh, const uint8_t* qs,
    const uint16_t* input, OutputT* output,
    int nrows, int ncols, int m_max_hint)
{
    if (m_max_hint <= 2) {
        submit_q5_k_soa_bf16in_chunked<4, VL, K_SPLIT, 2, OutputT>(
            queue, chunks, num_chunks, d, dmin, sc, qh, qs, input, output, nrows, ncols);
    } else if (m_max_hint <= 4) {
        submit_q5_k_soa_bf16in_chunked<4, VL, K_SPLIT, 4, OutputT>(
            queue, chunks, num_chunks, d, dmin, sc, qh, qs, input, output, nrows, ncols);
    } else if (m_max_hint <= 8) {
        submit_q5_k_soa_bf16in_chunked<4, VL, K_SPLIT, 8, OutputT>(
            queue, chunks, num_chunks, d, dmin, sc, qh, qs, input, output, nrows, ncols);
    } else if (m_max_hint <= 15) {
        submit_q5_k_soa_bf16in_chunked<4, VL, K_SPLIT, 15, OutputT>(
            queue, chunks, num_chunks, d, dmin, sc, qh, qs, input, output, nrows, ncols);
    } else {
        // R97m: M_MAX=32 tier.
        submit_q5_k_soa_bf16in_chunked<4, VL, K_SPLIT, 32, OutputT>(
            queue, chunks, num_chunks, d, dmin, sc, qh, qs, input, output, nrows, ncols);
    }
    return 0;
}

extern "C" LAIATH_API
int laiath_esimd_ggemv_q5_k_soa_bf16io_chunked(
    const void* chunks_i32, int num_chunks,
    const void* d_base, const void* dmin_base,
    const void* scales_base, const void* qh_base, const void* qs_base,
    const uint16_t* input, uint16_t* output,
    int nrows, int ncols, int m_max_hint)
{
    try {
        if (num_chunks <= 0) return 0;
        auto& queue = get_queue();
        const int* chunks = reinterpret_cast<const int*>(chunks_i32);
        const sycl::half* d    = (const sycl::half*)d_base;
        const sycl::half* dmin = (const sycl::half*)dmin_base;
        const uint8_t*    sc   = (const uint8_t*)scales_base;
        const uint8_t*    qh   = (const uint8_t*)qh_base;
        const uint8_t*    qs   = (const uint8_t*)qs_base;

        if (ncols >= 4096 && (ncols % 2048) == 0) {
            return dispatch_q5_k_bf16in_chunked<512, 4, uint16_t>(
                queue, chunks, num_chunks, d, dmin, sc, qh, qs, input, output,
                nrows, ncols, m_max_hint);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            return dispatch_q5_k_bf16in_chunked<512, 2, uint16_t>(
                queue, chunks, num_chunks, d, dmin, sc, qh, qs, input, output,
                nrows, ncols, m_max_hint);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            return dispatch_q5_k_bf16in_chunked<512, 1, uint16_t>(
                queue, chunks, num_chunks, d, dmin, sc, qh, qs, input, output,
                nrows, ncols, m_max_hint);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            return dispatch_q5_k_bf16in_chunked<256, 1, uint16_t>(
                queue, chunks, num_chunks, d, dmin, sc, qh, qs, input, output,
                nrows, ncols, m_max_hint);
        } else {
            std::fprintf(stderr, "[LAIATH] q5_k chunked: unsupported ncols=%d\n", ncols);
            return -1;
        }
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_k chunked error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_k chunked error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q5_k chunked unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Q8_0 SOA sweep FFI — exposes (ROWS, VL, K_SPLIT) template instantiations
// as runtime choices so a ULT can benchmark every combo on the production
// shapes (2048x4096, 4096x2048, 8192x2048, 512x2048) without rebuilding.
//
// Only used by tests_ult/q8_0_soa_sweep/. NOT wired into the decode path.
// Production path continues to use `laiath_esimd_dequant_matvec_q8_0_soa_bf16io`
// above — this sweep is purely for picking new template params before we
// modify the dispatcher.
//
// config_id maps to one of the (ROWS, VL, K_SPLIT) tuples in the table below.
// Caller must ensure ncols % (VL * K_SPLIT) == 0 and nrows % ROWS == 0 or
// accept tail-masking via the template's `if (n < nrows)` guard.
// ============================================================================

// Compile-time table of (ROWS, VL, K_SPLIT). Keep `<=32` for local_size.
#define LAIATH_Q8_0_SWEEP_TABLE(F) \
    /* ROWS=4 */                       \
    F( 0,  4,  256, 1)                 \
    F( 1,  4,  256, 2)                 \
    F( 2,  4,  256, 4)                 \
    F( 3,  4,  256, 8)                 \
    F( 4,  4,  512, 1)                 \
    F( 5,  4,  512, 2)                 \
    F( 6,  4,  512, 4)                 \
    F( 7,  4,  512, 8)                 \
    F( 8,  4, 1024, 1)                 \
    F( 9,  4, 1024, 2)                 \
    F(10,  4, 1024, 4)                 \
    /* ROWS=8 */                       \
    F(11,  8,  256, 1)                 \
    F(12,  8,  256, 2)                 \
    F(13,  8,  256, 4)                 \
    F(14,  8,  512, 1)                 \
    F(15,  8,  512, 2)                 \
    F(16,  8,  512, 4)                 \
    F(17,  8, 1024, 1)                 \
    F(18,  8, 1024, 2)                 \
    F(19,  8, 1024, 4)                 \
    /* ROWS=16 */                      \
    F(20, 16,  256, 1)                 \
    F(21, 16,  256, 2)                 \
    F(22, 16,  512, 1)                 \
    F(23, 16,  512, 2)                 \
    F(24, 16, 1024, 1)                 \
    F(25, 16, 1024, 2)                 \
    /* ROWS=32 */                      \
    F(26, 32,  256, 1)                 \
    F(27, 32,  512, 1)                 \
    F(28, 32, 1024, 1)

// Callback used by ULT host to enumerate table entries without guessing IDs.
extern "C" LAIATH_API
int laiath_esimd_q8_0_soa_bf16io_sweep_query(
    int config_id, int* rows, int* vl, int* k_split)
{
    switch (config_id) {
#define CASE_ROW(id, R, V, K) case id: *rows = R; *vl = V; *k_split = K; return 0;
        LAIATH_Q8_0_SWEEP_TABLE(CASE_ROW)
#undef CASE_ROW
        default: return -1;
    }
}

extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q8_0_soa_bf16io_sweep(
    int config_id,
    const void* scales_base, const void* values_base,
    const uint16_t* input, uint16_t* output,
    int nrows, int ncols)
{
    try {
        auto& queue = get_queue();
        const sycl::half* scales = (const sycl::half*)scales_base;
        const int8_t* values = (const int8_t*)values_base;

        switch (config_id) {
#define CASE_ROW(id, R, V, K)                                                  \
            case id: {                                                          \
                if ((V) * (K) > ncols || ((ncols % ((V) * (K))) != 0)) {        \
                    /* Skip silently — ULT will treat rc=1 as "not applicable" */ \
                    return 1;                                                    \
                }                                                                \
                submit_q8_0_soa_typed<(R), (V), (K), uint16_t, uint16_t>(        \
                    queue, scales, values, input, output, nrows, ncols);         \
                return 0;                                                        \
            }
            LAIATH_Q8_0_SWEEP_TABLE(CASE_ROW)
#undef CASE_ROW
            default:
                std::fprintf(stderr, "[LAIATH] q8_0 sweep: bad config_id=%d\n", config_id);
                return -1;
        }
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0 sweep error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0 sweep error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q8_0 sweep unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Q5_1 chunked GGEMV — one launch over all `chunks[c] = (eid, t0, m)`.
//
// Mirrors the Q4_K chunked dispatch structure (`submit_q4_k_soa_bf16in_chunked`)
// but for the simpler Q5_1 block layout (no super-block 6-bit scales):
//   per 32-elem block: fp16 d, fp16 m, u8[4] qh, u8[16] qs.
//
// One thread per (chunk, row_in_chunk, output_row).
// Inputs:
//   chunks  : [num_chunks, 3] i32  (eid, t0, m)
//   d/m/qh/qs : per-expert SOA bases; per-expert stride =
//               nrows * blocks_per_row * (2 / 2 / 4 / 16) bytes.
//   input   : [total_rows, ncols] f32
//   output  : [total_rows, nrows] f32
// (Where total_rows = sum(chunk[c].m), and total_rows ≤ buffer
//  capacity. The kernel only touches rows in [t0, t0+m) per chunk.)
//
// Used by Gemma 4 down projection (layers 0..28). Replaces N per-expert
// oneDNN_moe_expert_q5_1_bf16io submits with ONE launch.
extern "C" LAIATH_API
int laiath_esimd_q5_1_soa_chunked_bf16io(
    const void* chunks_i32,        // [num_chunks, 3] i32
    int         num_chunks,
    const void* d_base,            // fp16 [E, nrows, bpr]
    const void* m_base,            // fp16
    const void* qh_base,           // u8 [E, nrows, bpr*4]
    const void* qs_base,           // u8 [E, nrows, bpr*16]
    const uint16_t* input,         // [total_rows, ncols] bf16
    uint16_t*       output,        // [total_rows, nrows] bf16
    int nrows, int ncols)
{
    constexpr int QK5_1 = 32;
    if (num_chunks <= 0) return 0;
    if (nrows <= 0 || ncols <= 0 || (ncols % QK5_1) != 0) return -1;
    try {
        auto& queue = get_queue();
        const int* chunks = reinterpret_cast<const int*>(chunks_i32);
        const sycl::half* d_g  = (const sycl::half*)d_base;
        const sycl::half* m_g  = (const sycl::half*)m_base;
        const uint8_t*    qh_g = (const uint8_t*)qh_base;
        const uint8_t*    qs_g = (const uint8_t*)qs_base;
        const int blocks_per_row = ncols / QK5_1;

        // Each chunk launches `m * nrows` threads. Total = sum(m)*nrows.
        // To launch a flat 1-D parallel_for we need a max bound — use
        // (num_chunks * max_m * nrows) and early-out per-thread.
        // BUT we don't have max_m on host (it's in the chunks descriptor on
        // GPU). So we encode `num_chunks * nrows` launch with each thread
        // looping over all `m` for its (chunk, local_row). Mirrors the
        // Q4_K chunked pattern (`groups_per_chunk` × `local_size`).
        //
        // Layout: 1 work-group per chunk. Each thread computes ALL `m` rows
        // for ONE (chunk, local_row) — same as the existing Q4_K chunked
        // kernel does (M_MAX=32 partial[mi][...] slots).
        //
        // For simplicity here we serialize over `m` inside each thread (no
        // SLM fanout). The kernel is BW-bound on the qh/qs dequant anyway.
        const int local_size = 32;
        const int num_groups_per_chunk = (nrows + local_size - 1) / local_size;
        const int total_groups = num_chunks * num_groups_per_chunk;
        const int global_size  = total_groups * local_size;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(global_size, local_size),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    const int local_id = (int)it.get_local_id(0);
                    const int group_id = (int)it.get_group(0);
                    const int chunk_id = group_id / num_groups_per_chunk;
                    const int n_group  = group_id % num_groups_per_chunk;
                    const int n_local  = n_group * local_size + local_id;
                    if (chunk_id >= num_chunks) return;
                    if (n_local >= nrows) return;

                    const int eid = chunks[chunk_id * 3 + 0];
                    const int t0  = chunks[chunk_id * 3 + 1];
                    const int m   = chunks[chunk_id * 3 + 2];
                    if (m <= 0) return;

                    const size_t scale_row_off = (size_t)eid * nrows * blocks_per_row
                                               + (size_t)n_local * blocks_per_row;
                    const size_t qh_row_off    = scale_row_off * 4;
                    const size_t qs_row_off    = scale_row_off * 16;

                    // Per-thread output position offset = (t0 + mi) * nrows + n_local
                    using sycl::ext::oneapi::bfloat16;
                    for (int mi = 0; mi < m; mi++) {
                        const bfloat16* in_row = reinterpret_cast<const bfloat16*>(
                            input + (size_t)(t0 + mi) * ncols);
                        float acc = 0.0f;
                        for (int b = 0; b < blocks_per_row; b++) {
                            const sycl::half d_h = d_g[scale_row_off + b];
                            const sycl::half m_h = m_g[scale_row_off + b];
                            const float d = (float)d_h;
                            const float mm = (float)m_h;

                            simd<uint8_t, 16> qs_v = block_load<uint8_t, 16>(
                                qs_g + qs_row_off + b * 16);
                            simd<uint8_t, 4>  qh_v = block_load<uint8_t, 4>(
                                qh_g + qh_row_off + b * 4);
                            uint32_t qh_u32 = (uint32_t)qh_v[0]
                                            | ((uint32_t)qh_v[1] << 8)
                                            | ((uint32_t)qh_v[2] << 16)
                                            | ((uint32_t)qh_v[3] << 24);
                            simd<int32_t, 16> lo_n = simd<int32_t, 16>(qs_v & (uint8_t)0x0F);
                            simd<int32_t, 16> hi_n = simd<int32_t, 16>((qs_v >> 4) & (uint8_t)0x0F);
                            simd<int32_t, 16> bit_idx_lo(0, 1);
                            simd<int32_t, 16> bit_idx_hi = bit_idx_lo + 16;
                            simd<int32_t, 16> qh_lo_bit =
                                (simd<int32_t, 16>((int32_t)qh_u32) >> bit_idx_lo) & 0x01;
                            simd<int32_t, 16> qh_hi_bit =
                                (simd<int32_t, 16>((int32_t)qh_u32) >> bit_idx_hi) & 0x01;
                            simd<int32_t, 16> q5_lo = lo_n | (qh_lo_bit << 4);
                            simd<int32_t, 16> q5_hi = hi_n | (qh_hi_bit << 4);

                            simd<float, 16> w_lo = convert<float>(q5_lo) * d + mm;
                            simd<float, 16> w_hi = convert<float>(q5_hi) * d + mm;
                            simd<float, 16> in_lo = block_load<bfloat16, 16>(in_row + b * QK5_1 + 0);
                            simd<float, 16> in_hi = block_load<bfloat16, 16>(in_row + b * QK5_1 + 16);
                            acc += reduce<float>(w_lo * in_lo, std::plus<>());
                            acc += reduce<float>(w_hi * in_hi, std::plus<>());
                        }
                        bfloat16 acc_bf = static_cast<bfloat16>(acc);
                        output[(size_t)(t0 + mi) * nrows + n_local] =
                            sycl::bit_cast<uint16_t>(acc_bf);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_1 chunked error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_1 chunked error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q5_1 chunked unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Q8_0 chunked GGEMV — one launch over all `chunks[c] = (eid, t0, m)`.
//
// Q8_0 layout per 32-elem block: fp16 d + 32 i8 values. SOA splits to:
//   d_g: per-expert stride = nrows * bpr  (fp16 elements)
//   v_g: per-expert stride = nrows * ncols (i8 bytes)
//
// Used by Gemma 4 down projection layer 29 (Q8_0 fallback).
extern "C" LAIATH_API
int laiath_esimd_q8_0_soa_chunked_bf16io(
    const void* chunks_i32,
    int         num_chunks,
    const void* scales_base,       // fp16 [E, nrows, bpr]
    const void* values_base,       // i8   [E, nrows, ncols]
    const uint16_t* input,         // [total_rows, ncols] bf16
    uint16_t*       output,        // [total_rows, nrows] bf16
    int nrows, int ncols)
{
    constexpr int QK8_0 = 32;
    if (num_chunks <= 0) return 0;
    if (nrows <= 0 || ncols <= 0 || (ncols % QK8_0) != 0) return -1;
    try {
        auto& queue = get_queue();
        const int* chunks = reinterpret_cast<const int*>(chunks_i32);
        const sycl::half* sc_g = (const sycl::half*)scales_base;
        const int8_t*     v_g  = (const int8_t*)values_base;
        const int blocks_per_row = ncols / QK8_0;

        const int local_size = 32;
        const int num_groups_per_chunk = (nrows + local_size - 1) / local_size;
        const int total_groups = num_chunks * num_groups_per_chunk;
        const int global_size  = total_groups * local_size;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(global_size, local_size),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    const int local_id = (int)it.get_local_id(0);
                    const int group_id = (int)it.get_group(0);
                    const int chunk_id = group_id / num_groups_per_chunk;
                    const int n_group  = group_id % num_groups_per_chunk;
                    const int n_local  = n_group * local_size + local_id;
                    if (chunk_id >= num_chunks) return;
                    if (n_local >= nrows) return;

                    const int eid = chunks[chunk_id * 3 + 0];
                    const int t0  = chunks[chunk_id * 3 + 1];
                    const int m   = chunks[chunk_id * 3 + 2];
                    if (m <= 0) return;

                    const size_t sc_row_off = (size_t)eid * nrows * blocks_per_row
                                            + (size_t)n_local * blocks_per_row;
                    const size_t v_row_off  = (size_t)eid * nrows * ncols
                                            + (size_t)n_local * ncols;

                    using sycl::ext::oneapi::bfloat16;
                    for (int mi = 0; mi < m; mi++) {
                        const bfloat16* in_row = reinterpret_cast<const bfloat16*>(
                            input + (size_t)(t0 + mi) * ncols);
                        float acc = 0.0f;
                        for (int b = 0; b < blocks_per_row; b++) {
                            const sycl::half d_h = sc_g[sc_row_off + b];
                            const float d = (float)d_h;
                            simd<int8_t, 32> qv = block_load<int8_t, 32>(
                                v_g + v_row_off + b * QK8_0);
                            simd<float, 32>  in_v = block_load<bfloat16, 32>(in_row + b * QK8_0);
                            simd<float, 32>  w_f = convert<float>(qv);
                            acc += d * reduce<float>(w_f * in_v, std::plus<>());
                        }
                        bfloat16 acc_bf = static_cast<bfloat16>(acc);
                        output[(size_t)(t0 + mi) * nrows + n_local] =
                            sycl::bit_cast<uint16_t>(acc_bf);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0 chunked error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0 chunked error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q8_0 chunked unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// WP-PF4K (task 11-24-minicpm5-15b-a25b-enable-s1-perf):
// m-grid Q4_K / Q6_K SoA f32-in GEMVs. One launch serves m tokens
// (input [m, ncols], output [m, nrows]); per token t, output[t] is bit-identical
// to the m=1 entry the prefill per-token loop calls for the same (nrows, ncols):
//   laiath_dequant_matvec_q4_k_soa_aosparity      -> submit_q4k_soa_m1_rows<BPR>
//   laiath_esimd_dequant_matvec_q6_k_soa_aosparity -> submit_q6k_soa_m1_ksplit<2,1>/<8,2>
//                                                     or Q6K_GEMV_SOA_Kernel<4,1>
// Each m-grid kernel is a COPY of the m=1 row body with the same per-row
// operation order: the weight block is dequantised once per work-item and then
// applied to a tile of TM tokens; each token keeps its own accumulator and the
// m=1 accumulation and reduction order. No atomics, no oneDNN, no DPAS.
//
// Reuse rationale (RT-43 / DA-25): the m=1 entries are NOT extended with an m
// parameter. m is a launch-shape change (token-tile grid axis, per-token
// accumulators), and the m=1 kernels (q4k_soa_m1_row also runs inside the DK2
// decode kernel) must stay byte-unchanged so decode cannot move. The m-grid is
// new functions only.
//
// Decision mirror (RT-41): each entry accepts exactly the (shape, alignment)
// set for which the m=1 entry picks the kernel this entry copies, and returns
// non-zero (launching nothing) otherwise, so the per-token loop and the m-grid
// launch never pick different kernels. Token t's input row is input + t*ncols
// with ncols*4 a multiple of 1024 for every accepted shape, so token 0's
// address decides the alignment for all tokens.
// ============================================================================
namespace {

constexpr int MGRID_WG = 16;   // work-items per work-group

// --- Q4_K: q4k_soa_m1_row<BPR> arithmetic over an RW-row x TM-token tile ----
// WP-PF6K (m-grid v2, hoisted dequant). Reuse-before-new: this is the WP-PF4K
// body of submit_q4k_soa_mgrid_rows changed in place (same entry, signature
// and launch contract); the m1 row function q4k_soa_m1_row stays byte-unchanged.
// v1 called q4k_soa_m1_row once per token (dequant redone per token). v2
// dequantises each (row, block, chunk c) ONCE per work-item and applies the
// weights to TM tokens and RW rows; every (row, token) keeps its own
// simd<float,16> accumulator, so the per-lane chain is the m1 chain.
//
// Bit identity with the compiled m1 row (q4k_soa_m1_row<2/8/16>, read from its
// PTL ISA and confirmed on 100% of rows by a host emulation on every shape):
//   w      = dsc*q - dmn          (exact product, one rounding: mul or mad agree)
//   chain  = block 0, chunk 0, half 0: acc = fma(wlo, ylo, whi*yhi)  [m1: acc=0 folded]
//            then, in (block, c, hh) order: acc = fma(wlo, ylo, acc); acc = fma(whi, yhi, acc)
//   reduce = fixed tree (8, 4, 2, 1)
// v2 writes that order explicitly (xesimd::fma, fp contract/reassociate off),
// so it does not depend on what the compiler would contract.
template<int BPR, int TM, int RW, bool FIRST>
__attribute__((always_inline)) inline void q4k_mgrid_v2_block(
    simd<float, 16 * RW * TM>& acc,
    const sycl::half* d_base, const sycl::half* dmin_base,
    const uint8_t* sc_base, const uint8_t* qs_base,
    const float* in_tile, int n0, int b, int nrows, int tc)
{
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
    constexpr int NCOLS = BPR * QK_K;
    simd<float, 8 * RW> dsc, dmn;     // row r: [8r, 8r+8)
    simd<uint8_t, 128 * RW> q;        // row r: [128r, 128r+128)
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int nr = (n0 + r) < nrows ? (n0 + r) : (nrows - 1);   // tail rows: clamped load, no store
        const size_t bi = (size_t)nr * BPR + b;
        const float d    = (float)d_base[bi];
        const float dmin = (float)dmin_base[bi];
        simd<uint32_t, 3> s32 = block_load<uint32_t, 3>((const uint32_t*)(sc_base + bi * 12));
        simd<uint8_t, 12> s = s32.template bit_cast_view<uint8_t>();
        simd<uint8_t, 4> s0 = s.template select<4, 1>(0);
        simd<uint8_t, 4> s4 = s.template select<4, 1>(4);
        simd<uint8_t, 4> s8 = s.template select<4, 1>(8);
        simd<uint8_t, 8> sc8, mn8;
        sc8.template select<4, 1>(0) = s0 & (uint8_t)63;
        mn8.template select<4, 1>(0) = s4 & (uint8_t)63;
        sc8.template select<4, 1>(4) = (s8 & (uint8_t)0x0F) | ((s0 >> 6) << 4);
        mn8.template select<4, 1>(4) = (s8 >> 4) | ((s4 >> 6) << 4);
        simd<float, 8> scf = sc8, mnf = mn8;
        dsc.template select<8, 1>(8 * r) = d * scf;
        dmn.template select<8, 1>(8 * r) = dmin * mnf;
        const uint8_t* qp = qs_base + bi * 128;
        q.template select<64, 1>(128 * r)      = block_load<uint8_t, 64>(qp);
        q.template select<64, 1>(128 * r + 64) = block_load<uint8_t, 64>(qp + 64);
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        // w index ((r*2 + hh)*2 + {0: lo, 1: hi}) * 16
        simd<float, 64 * RW> w;
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                simd<uint8_t, 16> by = q.template select<16, 1>(128 * r + c * 32 + hh * 16);
                simd<float, 16> lo = by & (uint8_t)0x0F;
                simd<float, 16> hi = by >> 4;
                w.template select<16, 1>(((r * 2 + hh) * 2 + 0) * 16) =
                    (float)dsc[8 * r + 2 * c] * lo - (float)dmn[8 * r + 2 * c];
                w.template select<16, 1>(((r * 2 + hh) * 2 + 1) * 16) =
                    (float)dsc[8 * r + 2 * c + 1] * hi - (float)dmn[8 * r + 2 * c + 1];
            }
        }
        #pragma unroll
        for (int t = 0; t < TM; ++t) {
            const int tt = t < tc ? t : (tc - 1);   // tile tail: clamped load, no store
            // m1 lo column (2c)*32 + hh*16 = c*64 + hh*16; hi column c*64 + 32 + hh*16.
            simd<float, 64> y = block_load<float, 64>(in_tile + (size_t)tt * NCOLS + b * QK_K + c * 64);
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                simd<float, 16> ylo = y.template select<16, 1>(hh * 16);
                simd<float, 16> yhi = y.template select<16, 1>(32 + hh * 16);
                #pragma unroll
                for (int r = 0; r < RW; ++r) {
                    simd<float, 16> wl = w.template select<16, 1>(((r * 2 + hh) * 2 + 0) * 16);
                    simd<float, 16> wh = w.template select<16, 1>(((r * 2 + hh) * 2 + 1) * 16);
                    simd<float, 16> a;
                    if (FIRST && c == 0 && hh == 0) {
                        // Chain start: the hi product is the addend of the lo fma.
                        simd<float, 16> ph = wh * yhi;
                        a = xesimd::fma(wl, ylo, ph);
                    } else {
                        a = acc.template select<16, 1>((r * TM + t) * 16);
                        a = xesimd::fma(wl, ylo, a);
                        a = xesimd::fma(wh, yhi, a);
                    }
                    acc.template select<16, 1>((r * TM + t) * 16) = a;
                }
            }
        }
    }
}

template<int BPR, int TM>
void submit_q4k_soa_mgrid_rows(
    sycl::queue& queue,
    const sycl::half* d_base, const sycl::half* dmin_base,
    const uint8_t* sc_base, const uint8_t* qs_base,
    const float* input, float* output, int nrows, int m)
{
    static_assert(BPR == 2 || BPR == 8 || BPR == 16,
                  "q4k mgrid: BPR must be 2, 8 or 16 (the m1 fast-path block counts)");
    static_assert(TM >= 1 && TM <= 16, "q4k mgrid v2: TM in 1..16 (TM*RW accumulators in GRF)");
    // rows per work-item (share each activation load). PF10 probe (TM=8, same-process A/B
    // at m=2048/1510): RW=3 is 1.5-1.75x over RW=4 for BPR 8/16; for BPR 2 every RW=3
    // variant was 0.85-0.96x, so BPR 2 keeps RW=4. Per-(row,token) fma order is unchanged.
    constexpr int RW = (BPR == 2) ? 4 : 3;
    constexpr int NCOLS = BPR * QK_K;
    const int rows_per_group = MGRID_WG * RW;
    const int row_groups = (nrows + rows_per_group - 1) / rows_per_group;
    const int tiles = (m + TM - 1) / TM;
    queue.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)row_groups * tiles * MGRID_WG, MGRID_WG),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
                const int g    = (int)it.get_group(0);
                const int rg   = g % row_groups;
                const int tile = g / row_groups;
                const int n0   = (rg * MGRID_WG + (int)it.get_local_id(0)) * RW;
                if (n0 >= nrows) return;   // tail work-items of the last row group
                const int t0 = tile * TM;
                const int tc = (m - t0) < TM ? (m - t0) : TM;
                const float* in_tile = input + (size_t)t0 * NCOLS;
                simd<float, 16 * RW * TM> acc = 0.0f;
                q4k_mgrid_v2_block<BPR, TM, RW, true>(acc, d_base, dmin_base, sc_base, qs_base,
                                                      in_tile, n0, 0, nrows, tc);
                #pragma unroll 1
                for (int b = 1; b < BPR; ++b)
                    q4k_mgrid_v2_block<BPR, TM, RW, false>(acc, d_base, dmin_base, sc_base, qs_base,
                                                           in_tile, n0, b, nrows, tc);
                #pragma unroll
                for (int r = 0; r < RW; ++r) {
                    #pragma unroll
                    for (int t = 0; t < TM; ++t) {
                        if (n0 + r < nrows && t < tc) {
                            simd<float, 16> a = acc.template select<16, 1>((r * TM + t) * 16);
                            simd<float, 8> s8 = a.template select<8, 1>(0) + a.template select<8, 1>(8);
                            simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
                            simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
                            output[(size_t)(t0 + t) * nrows + n0 + r] = s2[0] + s2[1];
                        }
                    }
                }
            });
    });
}

// --- Q6_K: submit_q6k_soa_m1_ksplit<BPR, KS> arithmetic over RW rows x TM tokens
// WP-PF6K (m-grid v2, hoisted dequant). Reuse-before-new: this is the WP-PF4K
// body of submit_q6k_soa_mgrid_ksplit changed in place (same entry, signature
// and launch contract); submit_q6k_soa_m1_ksplit stays byte-unchanged.
// v1 re-ran the m1 per-row statement list once per token. v2 keeps the m1
// thread split (KS work-items per row, work-item k owns blocks k, k+KS, ...),
// gives each work-item RW rows, and dequantises each (row, block, half c) ONCE
// for TM tokens; every (row, token, k) keeps its own accumulator.
//
// Bit identity with the compiled m1 ksplit<2,1>/<8,2> (host emulation of the
// m1 outputs: 100% of rows on both shapes):
//   w      = (f - 32) * ds        (one rounding: mul or mad agree, 32*ds exact)
//   chain  = j 0, c 0, hh 0: acc = fma(w1, y1, w2*y2), then fma(w3,y3), fma(w4,y4);
//            then in (j, c, hh, q) order: acc = fma(wq, yq, acc)
//   reduce = fixed tree (8, 4, 2, 1); KS > 1: k == 0 adds the KS partials in k order
// v2 writes that order explicitly (xesimd::fma, fp contract/reassociate off).
template<int BPR, int KS, int TM, int RW, bool FIRST>
__attribute__((always_inline)) inline void q6k_mgrid_v2_block(
    simd<float, 16 * RW * TM>& acc,
    const uint8_t* ql_base, const uint8_t* qh_base, const int8_t* sc_base,
    const sycl::half* d_base, const float* in_tile, int n0, int b, int nrows, int tc)
{
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
    constexpr int NCOLS = BPR * QK_K;
    simd<float, 16 * RW> ds;          // row r: [16r, 16r+16)
    simd<uint8_t, 128 * RW> ql;       // row r: [128r, 128r+128)
    simd<uint8_t, 64 * RW> qh;        // row r: [64r, 64r+64)
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int nr = (n0 + r) < nrows ? (n0 + r) : (nrows - 1);   // tail rows: clamped load, no store
        const size_t bi = (size_t)nr * BPR + b;
        const float d = (float)d_base[bi];
        simd<uint32_t, 4> s32 = block_load<uint32_t, 4>((const uint32_t*)(sc_base + bi * 16));
        simd<int8_t, 16> s8 = s32.template bit_cast_view<int8_t>();
        simd<float, 16> dsr = s8;
        dsr *= d;
        ds.template select<16, 1>(16 * r) = dsr;
        ql.template select<64, 1>(128 * r)      = block_load<uint8_t, 64>(ql_base + bi * 128);
        ql.template select<64, 1>(128 * r + 64) = block_load<uint8_t, 64>(ql_base + bi * 128 + 64);
        qh.template select<64, 1>(64 * r)       = block_load<uint8_t, 64>(qh_base + bi * 64);
    }
    #pragma unroll
    for (int c = 0; c < 2; ++c) {          // 128-element half of the block
        // w index ((r*2 + hh)*4 + q) * 16, q = 0..3 <-> m1 f1..f4
        simd<float, 128 * RW> w;
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                simd<uint8_t, 16> lo = ql.template select<16, 1>(128 * r + c * 64 + hh * 16);
                simd<uint8_t, 16> hi = ql.template select<16, 1>(128 * r + c * 64 + 32 + hh * 16);
                simd<uint8_t, 16> qv = qh.template select<16, 1>(64 * r + c * 32 + hh * 16);
                simd<float, 16> f1 = (lo & (uint8_t)0x0F) | ((qv & (uint8_t)0x03) << 4);
                simd<float, 16> f2 = (hi & (uint8_t)0x0F) | (((qv >> 2) & (uint8_t)0x03) << 4);
                simd<float, 16> f3 = (lo >> 4) | (((qv >> 4) & (uint8_t)0x03) << 4);
                simd<float, 16> f4 = (hi >> 4) | ((qv >> 6) << 4);
                const int s0 = 16 * r + c * 8 + hh;
                const int wi = (r * 2 + hh) * 4;
                w.template select<16, 1>((wi + 0) * 16) = (f1 - 32.0f) * (float)ds[s0 + 0];
                w.template select<16, 1>((wi + 1) * 16) = (f2 - 32.0f) * (float)ds[s0 + 2];
                w.template select<16, 1>((wi + 2) * 16) = (f3 - 32.0f) * (float)ds[s0 + 4];
                w.template select<16, 1>((wi + 3) * 16) = (f4 - 32.0f) * (float)ds[s0 + 6];
            }
        }
        #pragma unroll
        for (int t = 0; t < TM; ++t) {
            const int tt = t < tc ? t : (tc - 1);   // tile tail: clamped load, no store
            // m1 columns y0 + 32q, y0 = c*128 + hh*16: one 128-float load per (c, token).
            simd<float, 128> y = block_load<float, 128>(in_tile + (size_t)tt * NCOLS + b * QK_K + c * 128);
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                simd<float, 16> y1 = y.template select<16, 1>(hh * 16);
                simd<float, 16> y2 = y.template select<16, 1>(hh * 16 + 32);
                simd<float, 16> y3 = y.template select<16, 1>(hh * 16 + 64);
                simd<float, 16> y4 = y.template select<16, 1>(hh * 16 + 96);
                #pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const int wi = (r * 2 + hh) * 4;
                    simd<float, 16> w1 = w.template select<16, 1>((wi + 0) * 16);
                    simd<float, 16> w2 = w.template select<16, 1>((wi + 1) * 16);
                    simd<float, 16> w3 = w.template select<16, 1>((wi + 2) * 16);
                    simd<float, 16> w4 = w.template select<16, 1>((wi + 3) * 16);
                    simd<float, 16> a;
                    if (FIRST && c == 0 && hh == 0) {
                        // Chain start: the q=1 product is the addend of the q=0 fma.
                        simd<float, 16> p2 = w2 * y2;
                        a = xesimd::fma(w1, y1, p2);
                    } else {
                        a = acc.template select<16, 1>((r * TM + t) * 16);
                        a = xesimd::fma(w1, y1, a);
                        a = xesimd::fma(w2, y2, a);
                    }
                    a = xesimd::fma(w3, y3, a);
                    a = xesimd::fma(w4, y4, a);
                    acc.template select<16, 1>((r * TM + t) * 16) = a;
                }
            }
        }
    }
}

template<int BPR, int KS, int TM>
void submit_q6k_soa_mgrid_ksplit(
    sycl::queue& queue,
    const uint8_t* ql_base, const uint8_t* qh_base, const int8_t* sc_base,
    const sycl::half* d_base, const float* input, float* output, int nrows, int m)
{
    static_assert(KS == 1 || KS == 2 || KS == 4 || KS == 8 || KS == 16,
                  "q6k mgrid ksplit: KS must be 1, 2, 4, 8 or 16");
    static_assert(BPR % KS == 0, "q6k mgrid ksplit: KS must divide the blocks per row");
    static_assert(TM >= 1 && TM <= 16, "q6k mgrid ksplit v2: TM in 1..16 (TM*RW accumulators in GRF)");
    constexpr int RW = 4;               // rows per work-item (share each activation load)
    constexpr int WG = MGRID_WG;
    constexpr int R = WG / KS;          // row slots per group, RW rows each
    constexpr int NB = BPR / KS;
    constexpr int NCOLS = BPR * QK_K;
    const int rows_per_group = R * RW;
    const int row_groups = (nrows + rows_per_group - 1) / rows_per_group;
    const int tiles = (m + TM - 1) / TM;
    queue.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)row_groups * tiles * WG, WG),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
                // SLM: (local token tl, row r of the slot, work-item lid) at float
                // index (tl*RW + r)*WG + lid; the KS partials of one row are adjacent.
                if constexpr (KS > 1) slm_init(WG * TM * RW * sizeof(float));
                const int g    = (int)it.get_group(0);
                const int rg   = g % row_groups;
                const int tile = g / row_groups;
                const int lid  = (int)it.get_local_id(0);
                const int rl   = lid / KS;
                const int k    = lid % KS;
                const int n0   = (rg * R + rl) * RW;
                const int t0   = tile * TM;
                const int tc   = (m - t0) < TM ? (m - t0) : TM;
                if (n0 < nrows) {   // tail slots skip loads, still hit the barrier
                    const float* in_tile = input + (size_t)t0 * NCOLS;
                    simd<float, 16 * RW * TM> acc = 0.0f;
                    q6k_mgrid_v2_block<BPR, KS, TM, RW, true>(acc, ql_base, qh_base, sc_base, d_base,
                                                              in_tile, n0, k, nrows, tc);
                    #pragma unroll 1
                    for (int j = 1; j < NB; ++j)
                        q6k_mgrid_v2_block<BPR, KS, TM, RW, false>(acc, ql_base, qh_base, sc_base, d_base,
                                                                   in_tile, n0, k + j * KS, nrows, tc);
                    #pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        #pragma unroll
                        for (int t = 0; t < TM; ++t) {
                            simd<float, 16> a = acc.template select<16, 1>((r * TM + t) * 16);
                            simd<float, 8> t8 = a.template select<8, 1>(0) + a.template select<8, 1>(8);
                            simd<float, 4> t4 = t8.template select<4, 1>(0) + t8.template select<4, 1>(4);
                            simd<float, 2> t2 = t4.template select<2, 1>(0) + t4.template select<2, 1>(2);
                            simd<float, 1> p = t2.template select<1, 1>(0) + t2.template select<1, 1>(1);
                            if constexpr (KS == 1) {
                                if (n0 + r < nrows && t < tc)
                                    output[(size_t)(t0 + t) * nrows + n0 + r] = p[0];
                            } else {
                                slm_block_store<float, 1>((uint32_t)((t * RW + r) * WG + lid) * sizeof(float), p);
                            }
                        }
                    }
                }
                if constexpr (KS > 1) {
                    barrier();
                    if (n0 < nrows && k == 0) {
                        #pragma unroll 1
                        for (int tl = 0; tl < tc; ++tl) {
                            #pragma unroll
                            for (int r = 0; r < RW; ++r) {
                                if (n0 + r < nrows) {
                                    simd<float, KS> v = slm_block_load<float, KS>(
                                        (uint32_t)((tl * RW + r) * WG + rl * KS) * sizeof(float));
                                    float s = v[0];
                                    #pragma unroll
                                    for (int i = 1; i < KS; ++i) s += v[i];
                                    output[(size_t)(t0 + tl) * nrows + n0 + r] = s;
                                }
                            }
                        }
                    }
                }
            });
    });
}

// --- Q6_K: copy of Q6K_GEMV_SOA_Kernel<4,1> (K_SPLIT = 1) over RW rows x TM tokens.
// 8 rotating partial sums per (row, token), detail::sum per 32-lane chunk,
// final detail::sum<8>. The per-chunk statements are the m=1 kernel's.
// PF8 (RW rows per work-item): the parent body ran one row per work-item and
// reloaded the TM-token input tile per row; here each (block, half) dequant is
// done for RW rows, then each token's 128-float input chunk is loaded ONCE and
// applied to the RW rows. Per (row, token) accumulator the op sequence is the
// parent's: chunk order (block b half 0, half 1, block b+1 half 0, half 1), the
// four `ps += detail::sum<32>(fq * in)` adds per chunk, acc_idx rotation per
// block pair, fixed detail::sum<8> reduce. Tail rows (nrows % (WG*RW) != 0):
// clamped loads, no store.
template<int TM, int RW>
__attribute__((always_inline)) inline void q6k_mgrid_gemv_chunk(
    simd<float, 8 * TM * RW>& ps, int acc_idx,
    simd<uint8_t, 128 * RW>& ql, simd<uint8_t, 64 * RW>& qh, int half,
    const float* dd, const int8_t* const* sc, const float* in_tile, int ncols, int tc)
{
    simd<float, 128 * RW> fq;   // row r: [128r, 128r+128) = fq1 | fq2 | fq3 | fq4
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        simd<uint8_t, 32> ql_lo = ql.template select<32, 1>(128 * r + 64 * half);
        simd<uint8_t, 32> ql_hi = ql.template select<32, 1>(128 * r + 64 * half + 32);
        simd<uint8_t, 32> qh_v  = qh.template select<32, 1>(64 * r + 32 * half);
        simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) - 32);
        simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32);
        simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((ql_lo >> 4) & 0x0F) | (((qh_v >> 4) & 0x03) << 4)) - 32);
        simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((ql_hi >> 4) & 0x0F) | (((qh_v >> 6) & 0x03) << 4)) - 32);
        const int8_t* s = sc[r] + 8 * half;
        const float d = dd[r];
        fq1.select<16,1>(0) *= d*(float)s[0]; fq1.select<16,1>(16) *= d*(float)s[1];
        fq2.select<16,1>(0) *= d*(float)s[2]; fq2.select<16,1>(16) *= d*(float)s[3];
        fq3.select<16,1>(0) *= d*(float)s[4]; fq3.select<16,1>(16) *= d*(float)s[5];
        fq4.select<16,1>(0) *= d*(float)s[6]; fq4.select<16,1>(16) *= d*(float)s[7];
        fq.template select<32, 1>(128 * r)      = fq1;
        fq.template select<32, 1>(128 * r + 32) = fq2;
        fq.template select<32, 1>(128 * r + 64) = fq3;
        fq.template select<32, 1>(128 * r + 96) = fq4;
    }
    #pragma unroll
    for (int t = 0; t < TM; ++t) {
        if (t < tc) {
            const float* ip = in_tile + (size_t)t * ncols;
            simd<float, 64> inA = block_load<float, 64>(ip);
            simd<float, 64> inB = block_load<float, 64>(ip + 64);
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int pi = (r * TM + t) * 8 + acc_idx;
                simd<float, 32> fq1 = fq.template select<32, 1>(128 * r);
                simd<float, 32> fq2 = fq.template select<32, 1>(128 * r + 32);
                simd<float, 32> fq3 = fq.template select<32, 1>(128 * r + 64);
                simd<float, 32> fq4 = fq.template select<32, 1>(128 * r + 96);
                ps[pi] += detail::sum<float,float,32>(fq1 * inA.select<32,1>(0));
                ps[pi] += detail::sum<float,float,32>(fq2 * inA.select<32,1>(32));
                ps[pi] += detail::sum<float,float,32>(fq3 * inB.select<32,1>(0));
                ps[pi] += detail::sum<float,float,32>(fq4 * inB.select<32,1>(32));
            }
        }
    }
}

template<int TM>
void submit_q6k_soa_mgrid_gemv(
    sycl::queue& queue,
    const uint8_t* ql_base, const uint8_t* qh_base, const int8_t* sc_base,
    const sycl::half* d_base, const float* input, float* output,
    int nrows, int ncols, int m)
{
    static_assert(TM >= 1 && TM <= 32, "q6k mgrid gemv: TM in 1..32");
    // PF8 probe (2048 x 8192, PTL, 2100 MHz, same-process interleaved): RW 3 / TM 16
    // 1.56-1.70x over the one-row body at m=2048 and m=1510; RW 4 1.42-1.47x,
    // RW 8 spills or is slower.
    constexpr int RW = 3;
    const int rows_per_group = MGRID_WG * RW;
    const int row_groups = (nrows + rows_per_group - 1) / rows_per_group;
    const int tiles = (m + TM - 1) / TM;
    queue.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)row_groups * tiles * MGRID_WG, MGRID_WG),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int g    = (int)it.get_group(0);
                const int rg   = g % row_groups;
                const int tile = g / row_groups;
                const int r0   = (rg * MGRID_WG + (int)it.get_local_id(0)) * RW;
                if (r0 >= nrows) return;   // tail work-items of the last row group
                const int t0 = tile * TM;
                const int tc = (m - t0) < TM ? (m - t0) : TM;
                const int blocks_per_row = ncols / QK_K;   // even (entry gate)

                simd<float, 8 * TM * RW> ps(0.0f);   // (row r, token t): [(r*TM + t)*8, +8)
                int acc_idx = 0;
                const float* in_tile = input + (size_t)t0 * ncols;

                for (int b = 0; b < blocks_per_row; b += 2) {
                    #pragma unroll
                    for (int hb = 0; hb < 2; ++hb) {   // block b, then b + 1 (m=1 order)
                        simd<uint8_t, 128 * RW> ql;
                        simd<uint8_t, 64 * RW> qh;
                        float dd[RW];
                        const int8_t* sc[RW];
                        #pragma unroll
                        for (int r = 0; r < RW; ++r) {
                            const int nr = (r0 + r) < nrows ? (r0 + r) : (nrows - 1);   // tail rows: clamped load, no store
                            const size_t bi = (size_t)nr * blocks_per_row + b + hb;
                            ql.template select<64, 1>(128 * r)      = block_load<uint8_t, 64>(ql_base + bi * 128,      properties{alignment<1>});
                            ql.template select<64, 1>(128 * r + 64) = block_load<uint8_t, 64>(ql_base + bi * 128 + 64, properties{alignment<1>});
                            qh.template select<64, 1>(64 * r)       = block_load<uint8_t, 64>(qh_base + bi * 64,       properties{alignment<1>});
                            dd[r] = (float)d_base[bi];
                            sc[r] = sc_base + bi * 16;
                        }
                        const int col = (b + hb) * QK_K;
                        q6k_mgrid_gemv_chunk<TM, RW>(ps, acc_idx, ql, qh, 0, dd, sc, in_tile + col,       ncols, tc);
                        q6k_mgrid_gemv_chunk<TM, RW>(ps, acc_idx, ql, qh, 1, dd, sc, in_tile + col + 128, ncols, tc);
                    }
                    acc_idx = (acc_idx + 1) & 0x7;
                }

                #pragma unroll
                for (int r = 0; r < RW; ++r) {
                    #pragma unroll
                    for (int t = 0; t < TM; ++t) {
                        if (r0 + r < nrows && t < tc) {
                            simd<float, 8> p8 = ps.template select<8, 1>((r * TM + t) * 8);
                            output[(size_t)(t0 + t) * nrows + r0 + r] = detail::sum<float, float, 8>(p8);
                        }
                    }
                }
            });
    });
}

// ---------------------------------------------------------------------------
// m == 4 fast path (KO t145 node 5): lean body + PF-deep weight preload ring + RW rows per WI sharing
// each activation chunk load. Per-(row,token) fma chain and 8-4-2-1 tree identical to q4k_mgrid_v2_block.
// ---------------------------------------------------------------------------
template<int TM, int RW, int WG, int PF>
void submit_q4k_v5(
    sycl::queue& queue,
    const sycl::half* d_base, const sycl::half* dmin_base,
    const uint8_t* sc_base, const uint8_t* qs_base,
    const float* input, float* output, int nrows, int m)
{
    constexpr int BPR = 8;
    constexpr int NCOLS = BPR * QK_K;
    const int rows_per_group = WG * RW;
    const int row_groups = (nrows + rows_per_group - 1) / rows_per_group;
    queue.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)row_groups * WG, WG),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
                const int n0 = ((int)it.get_group(0) * WG + (int)it.get_local_id(0)) * RW;
                if (n0 >= nrows) return;
                // ---- issue the first PF blocks of qs for every row ----
                simd<uint32_t, 32 * PF * RW> ring;
                #pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const int nr = (n0 + r) < nrows ? (n0 + r) : (nrows - 1);
                    const uint8_t* qp = qs_base + (size_t)nr * BPR * 128;
                    #pragma unroll
                    for (int p = 0; p < PF; ++p)
                        ring.template select<32, 1>(32 * (p * RW + r)) =
                            block_load<uint32_t, 32>((const uint32_t*)(qp + p * 128), properties{alignment<4>});
                }
                // ---- per-row metadata ----
                simd<float, 128 * RW> meta;   // row r: dsc_lo[0,32) dsc_hi[32,64) dmn_lo[64,96) dmn_hi[96,128)
                #pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const int nr = (n0 + r) < nrows ? (n0 + r) : (nrows - 1);
                    const size_t rb = (size_t)nr * BPR;
                    simd<sycl::half, 8> dh = block_load<sycl::half, 8>(d_base + rb, properties{alignment<16>});
                    simd<sycl::half, 8> mh = block_load<sycl::half, 8>(dmin_base + rb, properties{alignment<16>});
                    simd<float, 8> df = dh, mf = mh;
                    simd<uint32_t, 24> s32;
                    const uint32_t* sp = (const uint32_t*)(sc_base + rb * 12);
                    s32.template select<16, 1>(0) = block_load<uint32_t, 16>(sp, properties{alignment<4>});
                    s32.template select<8, 1>(16) = block_load<uint32_t, 8>(sp + 16, properties{alignment<4>});
                    simd<uint32_t, 8> w0 = s32.template select<8, 3>(0);
                    simd<uint32_t, 8> w1 = s32.template select<8, 3>(1);
                    simd<uint32_t, 8> w2 = s32.template select<8, 3>(2);
                    simd<uint32_t, 8> sclo = w0 & 0x3F3F3F3Fu;
                    simd<uint32_t, 8> mnlo = w1 & 0x3F3F3F3Fu;
                    simd<uint32_t, 8> schi = (w2 & 0x0F0F0F0Fu) | (((w0 >> 6) & 0x03030303u) << 4);
                    simd<uint32_t, 8> mnhi = ((w2 >> 4) & 0x0F0F0F0Fu) | (((w1 >> 6) & 0x03030303u) << 4);
                    simd<float, 32> sclof = sclo.template bit_cast_view<uint8_t>();
                    simd<float, 32> schif = schi.template bit_cast_view<uint8_t>();
                    simd<float, 32> mnlof = mnlo.template bit_cast_view<uint8_t>();
                    simd<float, 32> mnhif = mnhi.template bit_cast_view<uint8_t>();
                    simd<float, 32> dx = df.template replicate_vs_w_hs<8, 1, 4, 0>(0);
                    simd<float, 32> mx = mf.template replicate_vs_w_hs<8, 1, 4, 0>(0);
                    meta.template select<32, 1>(128 * r +  0) = dx * sclof;
                    meta.template select<32, 1>(128 * r + 32) = dx * schif;
                    meta.template select<32, 1>(128 * r + 64) = mx * mnlof;
                    meta.template select<32, 1>(128 * r + 96) = mx * mnhif;
                }
                simd<float, 16 * TM * RW> acc = 0.0f;
                #pragma unroll
                for (int b = 0; b < BPR; ++b) {
                    // nibble extraction for the whole block (all rows); then the ring slot is free
                    simd<uint8_t, 128 * RW> lob, hib;
                    #pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        simd<uint32_t, 32> dw = ring.template select<32, 1>(32 * ((b % PF) * RW + r));
                        simd<uint32_t, 32> lo32 = dw & 0x0F0F0F0Fu;
                        simd<uint32_t, 32> hi32 = (dw >> 4) & 0x0F0F0F0Fu;
                        lob.template select<128, 1>(128 * r) = lo32.template bit_cast_view<uint8_t>();
                        hib.template select<128, 1>(128 * r) = hi32.template bit_cast_view<uint8_t>();
                    }
                    if (b + PF < BPR) {
                        #pragma unroll
                        for (int r = 0; r < RW; ++r) {
                            const int nr = (n0 + r) < nrows ? (n0 + r) : (nrows - 1);
                            const uint8_t* qp = qs_base + ((size_t)nr * BPR + (b + PF)) * 128;
                            ring.template select<32, 1>(32 * ((b % PF) * RW + r)) =
                                block_load<uint32_t, 32>((const uint32_t*)qp, properties{alignment<4>});
                        }
                    }
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int j0 = 2 * c, j1 = 2 * c + 1;
                        simd<float, 64 * RW> wv;   // row r: wl [64r,64r+32), wh [64r+32,64r+64)
                        #pragma unroll
                        for (int r = 0; r < RW; ++r) {
                            const int mo = 128 * r;
                            const float dsc0 = (j0 < 4) ? meta[mo +      4 * b + j0] : meta[mo + 32 + 4 * b + j0 - 4];
                            const float dsc1 = (j1 < 4) ? meta[mo +      4 * b + j1] : meta[mo + 32 + 4 * b + j1 - 4];
                            const float dmn0 = (j0 < 4) ? meta[mo + 64 + 4 * b + j0] : meta[mo + 96 + 4 * b + j0 - 4];
                            const float dmn1 = (j1 < 4) ? meta[mo + 64 + 4 * b + j1] : meta[mo + 96 + 4 * b + j1 - 4];
                            simd<float, 32> lof = lob.template select<32, 1>(128 * r + c * 32);
                            simd<float, 32> hif = hib.template select<32, 1>(128 * r + c * 32);
                            wv.template select<32, 1>(64 * r)      = dsc0 * lof - dmn0;
                            wv.template select<32, 1>(64 * r + 32) = dsc1 * hif - dmn1;
                        }
                        #pragma unroll
                        for (int t = 0; t < TM; ++t) {
                            simd<float, 64> y = block_load<float, 64>(input + (size_t)t * NCOLS + b * QK_K + c * 64);
                            #pragma unroll
                            for (int hh = 0; hh < 2; ++hh) {
                                simd<float, 16> ylo = y.template select<16, 1>(hh * 16);
                                simd<float, 16> yhi = y.template select<16, 1>(32 + hh * 16);
                                #pragma unroll
                                for (int r = 0; r < RW; ++r) {
                                    simd<float, 16> wlh = wv.template select<16, 1>(64 * r + hh * 16);
                                    simd<float, 16> whh = wv.template select<16, 1>(64 * r + 32 + hh * 16);
                                    simd<float, 16> a;
                                    if (b == 0 && c == 0 && hh == 0) {
                                        simd<float, 16> ph = whh * yhi;
                                        a = xesimd::fma(wlh, ylo, ph);
                                    } else {
                                        a = acc.template select<16, 1>((r * TM + t) * 16);
                                        a = xesimd::fma(wlh, ylo, a);
                                        a = xesimd::fma(whh, yhi, a);
                                    }
                                    acc.template select<16, 1>((r * TM + t) * 16) = a;
                                }
                            }
                        }
                    }
                }
                #pragma unroll
                for (int r = 0; r < RW; ++r) {
                    #pragma unroll
                    for (int t = 0; t < TM; ++t) {
                        if (n0 + r < nrows && t < m) {
                            simd<float, 16> a = acc.template select<16, 1>((r * TM + t) * 16);
                            simd<float, 8> s8 = a.template select<8, 1>(0) + a.template select<8, 1>(8);
                            simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
                            simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
                            output[(size_t)t * nrows + n0 + r] = s2[0] + s2[1];
                        }
                    }
                }
            });
    });
}

// m == 4 (DSpark verify), ncols 2048 (BPR 8): one row per work-item, WG 8, no PF ring.
// Needs 16-byte aligned d/dmin (block_load<half,8>); the caller falls back otherwise.
// Bit-identical to submit_q4k_soa_mgrid_rows<8, 8> (and so to the m1 row) per (row, token).
static void submit_q4k_mgrid_m4_bpr8(sycl::queue& q, const sycl::half* d, const sycl::half* dmin,
    const uint8_t* sc, const uint8_t* qs, const float* in, float* out, int nrows)
{ submit_q4k_v5<4, 1, 8, 1>(q, d, dmin, sc, qs, in, out, nrows, 4); }

constexpr int Q4K_MGRID_TM      = 8;
constexpr int Q6K_MGRID_KS_TM   = 8;
constexpr int Q6K_MGRID_GEMV_TM = 16;

} // namespace

// Reuse note: the m1 entries are not extended (m is a launch-shape change; RT-43
// keeps the decode m1 kernels byte-unchanged so decode P01 cannot move). See the
// WP-PF4K block comment above.
extern "C" LAIATH_API
int laiath_dequant_matvec_q4_k_soa_aosparity_m(
    const void* d_base, const void* dmin_base, const void* scales_base, const void* qs_base,
    const float* input, float* output, int nrows, int ncols, int m)
{
    if (m < 1 || nrows <= 0 || ncols <= 0 || input == nullptr || output == nullptr) return -1;
    // Mirror of laiath_q4k_soa_m1_fast_try (shape list + alignment), token 0.
    const bool shape_ok =
        (nrows == 4096 && ncols == 2048) || (nrows == 2048 && ncols == 4096) ||
        (nrows == 2048 && ncols == 512)  || (nrows == 512  && ncols == 2048) ||
        (nrows == 256  && ncols == 2048) ||
        (nrows == 1024 && ncols == 2048);
    if (!shape_ok) return -2;
    if (((uintptr_t)scales_base & 3u) != 0 || ((uintptr_t)qs_base & 15u) != 0 ||
        ((uintptr_t)input & 15u) != 0 || (((size_t)ncols * sizeof(float)) & 15u) != 0)
        return -2;
    try {
        auto& queue = get_queue();
        const sycl::half* d    = (const sycl::half*)d_base;
        const sycl::half* dmin = (const sycl::half*)dmin_base;
        const uint8_t*    sc   = (const uint8_t*)scales_base;
        const uint8_t*    qs   = (const uint8_t*)qs_base;
        switch (ncols / QK_K) {
            case 2:  submit_q4k_soa_mgrid_rows<2,  Q4K_MGRID_TM>(queue, d, dmin, sc, qs, input, output, nrows, m); return 0;
            case 8:
                if (m == 4 && (((uintptr_t)d_base | (uintptr_t)dmin_base) & 15u) == 0) {
                    submit_q4k_mgrid_m4_bpr8(queue, d, dmin, sc, qs, input, output, nrows); return 0;
                }
                submit_q4k_soa_mgrid_rows<8,  Q4K_MGRID_TM>(queue, d, dmin, sc, qs, input, output, nrows, m); return 0;
            case 16: submit_q4k_soa_mgrid_rows<16, Q4K_MGRID_TM>(queue, d, dmin, sc, qs, input, output, nrows, m); return 0;
            default: return -2;
        }
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_aosparity_m error: %s\n", e.what());
        return -3;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_aosparity_m error: %s\n", e.what());
        return -4;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_aosparity_m unknown foreign exception\n");
        return -5;
    }
}

// Reuse note: the m1 entries are not extended (m is a launch-shape change; RT-43
// keeps the decode m1 kernels byte-unchanged so decode P01 cannot move). See the
// WP-PF4K block comment above.
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q6_k_soa_aosparity_m(
    const void* ql_base, const void* qh_base, const void* scales_base, const void* d_base,
    const float* input, float* output, int nrows, int ncols, int m)
{
    if (m < 1 || nrows <= 0 || ncols <= 0 || (ncols % QK_K) != 0 ||
        input == nullptr || output == nullptr) return -1;
    const uint8_t*    qlp = (const uint8_t*)ql_base;
    const uint8_t*    qhp = (const uint8_t*)qh_base;
    const int8_t*     scp = (const int8_t*)scales_base;
    const sycl::half* dp  = (const sycl::half*)d_base;
    // Mirror of q6k_soa_m1_fast_try (shape + alignment), token 0. A ksplit shape
    // that fails its alignment gate runs Q6K_GEMV_SOA_Kernel<4,1> in the m1
    // entry; that combination is not served here (rc != 0, caller loops).
    const bool ksplit_shape = (nrows == 2048 && ncols == 512) || (nrows == 256 && ncols == 2048);
    // The m1 entry's GEMV_SOA<4,1> fallback (no alignment gate): dense down only.
    const bool gemv_shape = (nrows == 2048 && ncols == 8192);
    if (!ksplit_shape && !gemv_shape) return -2;
    if (ksplit_shape &&
        (((uintptr_t)ql_base & 15u) != 0 || ((uintptr_t)qh_base & 15u) != 0 ||
         ((uintptr_t)scales_base & 3u) != 0 || ((uintptr_t)d_base & 1u) != 0 ||
         ((uintptr_t)input & 15u) != 0 || (((size_t)ncols * sizeof(float)) & 15u) != 0))
        return -2;
    try {
        auto& queue = get_queue();
        if (ksplit_shape) {
            if (ncols == 512)
                submit_q6k_soa_mgrid_ksplit<2, 1, Q6K_MGRID_KS_TM>(queue, qlp, qhp, scp, dp, input, output, nrows, m);
            else
                submit_q6k_soa_mgrid_ksplit<8, 2, Q6K_MGRID_KS_TM>(queue, qlp, qhp, scp, dp, input, output, nrows, m);
        } else {
            submit_q6k_soa_mgrid_gemv<Q6K_MGRID_GEMV_TM>(queue, qlp, qhp, scp, dp, input, output, nrows, ncols, m);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q6_k_soa_aosparity_m error: %s\n", e.what());
        return -3;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q6_k_soa_aosparity_m error: %s\n", e.what());
        return -4;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q6_k_soa_aosparity_m unknown foreign exception\n");
        return -5;
    }
}

// TEST ONLY (WP-PF4K U2, RT-46): device time in ns (command_end - command_start)
// of the last command on the in-order main queue; waits for it. The product queue
// has no enable_profiling by default (WP-R4-A1): callers must set
// laiath_test_set_queue_profiling(1) before init (or LAIATH_QUEUE_PROFILING=1);
// otherwise this prints one loud error and returns -1. -1 also when the queue has
// no last event.
extern "C" bool laiath_queue_profiling_active(void);
extern "C" LAIATH_API
long long laiath_test_last_kernel_device_ns(void) {
    if (!laiath_queue_profiling_active()) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr, "[LAIATH] laiath_test_last_kernel_device_ns: main queue has no "
                                 "enable_profiling (default off); call laiath_test_set_queue_profiling(1) "
                                 "before init or set LAIATH_QUEUE_PROFILING=1\n");
        }
        return -1;
    }
    try {
        auto ev = get_queue().ext_oneapi_get_last_event();
        if (!ev.has_value()) return -1;
        ev->wait();
        const uint64_t s = ev->get_profiling_info<sycl::info::event_profiling::command_start>();
        const uint64_t e = ev->get_profiling_info<sycl::info::event_profiling::command_end>();
        return (long long)(e - s);
    } catch (...) {
        return -1;
    }
}
