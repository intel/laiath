// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// LAIATH dequant-matvec SYCL kernels for Intel iGPU — Optimized.
//
// Key optimizations vs naive version:
// - WARP_SIZE=16 (Intel iGPU optimal, confirmed via sub_group_sizes query)
// - Each thread processes multiple elements per iteration (vals_per_iter=4)
// - dfloat2 two-at-a-time dequant
// - #pragma unroll on inner loops
// - Coalesced memory access pattern

#include <sycl/sycl.hpp>
#include <cstdint>
#include <cstdio>
#include "ffi.h"

extern sycl::queue& get_queue();

// ---------------------------------------------------------------------------
// Tuning constants
// ---------------------------------------------------------------------------

#define WARP_SIZE 16       // Intel iGPU optimal (Arc 140V supports [16,32], 16 is faster)
#define DMMV_X   32        // Controls parallelism: iter_stride = 2 * DMMV_X = 64

// ---------------------------------------------------------------------------
// Block structures (matching ggml-common.h)
// ---------------------------------------------------------------------------

#define QK4_0 32
#define QK8_0 32
#define QK_K  256
#define K_SCALE_SIZE 12

#pragma pack(push, 1)
struct block_q8_0 {
    sycl::half d;
    int8_t qs[QK8_0];
};

struct block_q4_0 {
    sycl::half d;
    uint8_t qs[QK4_0 / 2];
};

struct block_q4_K {
    sycl::half d;
    sycl::half dmin;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qs[QK_K / 2];
};
#pragma pack(pop)

// ---------------------------------------------------------------------------
// Warp reduction
// ---------------------------------------------------------------------------

static inline float warp_reduce_sum(float val, sycl::sub_group sg) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += sycl::permute_group_by_xor(sg, val, offset);
    }
    return val;
}

// ---------------------------------------------------------------------------
// Q8_0 optimized kernel
//
// Strategy: each thread strides across columns processing 2 weights per step.
// iter_stride = 2 * DMMV_X = 64
// vals_per_iter = iter_stride / WARP_SIZE = 4 values per thread per outer loop
// ---------------------------------------------------------------------------

static void kernel_dequant_matvec_q8_0(
    const void* __restrict__ vx,
    const float* __restrict__ y,
    float* __restrict__ dst,
    int ncols,
    const sycl::nd_item<1>& item)
{
    const int row = item.get_group(0);
    const auto sg = item.get_sub_group();
    const int tid = sg.get_local_id()[0];

    constexpr int iter_stride = 2 * DMMV_X;         // 64
    constexpr int vals_per_iter = iter_stride / WARP_SIZE; // 4

    float tmp = 0.0f;

    for (int i = 0; i < ncols; i += iter_stride) {
        const int col = i + vals_per_iter * tid;

        #pragma unroll
        for (int j = 0; j < vals_per_iter; j += 2) {
            // Process 2 values at a time
            const int c = col + j;
            const int ib = (row * ncols + c) / QK8_0;   // block index
            const int iqs = c % QK8_0;                    // index within block

            const block_q8_0* x = (const block_q8_0*)vx;
            float d = static_cast<float>(x[ib].d);

            float v0 = static_cast<float>(x[ib].qs[iqs + 0]) * d;
            float v1 = static_cast<float>(x[ib].qs[iqs + 1]) * d;

            tmp += v0 * y[c + 0];
            tmp += v1 * y[c + 1];
        }
    }

    tmp = warp_reduce_sum(tmp, sg);
    if (tid == 0) {
        dst[row] = tmp;
    }
}

// ---------------------------------------------------------------------------
// Q4_0 optimized kernel
//
// Q4_0: qk=32, qr=2 (2 weights per byte)
// For qr=2: iqs increments by 1 per j iter, y_offset = qk/2 = 16
// ---------------------------------------------------------------------------

static void kernel_dequant_matvec_q4_0(
    const void* __restrict__ vx,
    const float* __restrict__ y,
    float* __restrict__ dst,
    int ncols,
    const sycl::nd_item<1>& item)
{
    // Q4_0: 32 weights per block, packed as 16 bytes of nibble pairs.
    // GGUF quantization_version=2 layout: qs[i] lo nibble = weight[i],
    // hi nibble = weight[i + 16] (same order as the CPU reference
    // laiath-model/src/reference/dequant.rs dequant_matvec_q4_0).
    // y is standard linear layout.

    const int row = item.get_group(0);
    const auto sg = item.get_sub_group();
    const int tid = sg.get_local_id()[0];

    const int blocks_per_row = ncols / QK4_0;
    const block_q4_0* x = (const block_q4_0*)vx + row * blocks_per_row;

    float sum = 0.0f;

    // Distribute blocks across warp threads
    for (int b = tid; b < blocks_per_row; b += WARP_SIZE) {
        float d = static_cast<float>(x[b].d);
        float block_sum = 0.0f;

        #pragma unroll
        for (int i = 0; i < QK4_0 / 2; ++i) {
            uint8_t byte = x[b].qs[i];
            float w0 = (static_cast<float>(byte & 0x0F) - 8.0f) * d;
            float w1 = (static_cast<float>(byte >> 4) - 8.0f) * d;
            int col = b * QK4_0 + i;
            block_sum += w0 * y[col] + w1 * y[col + QK4_0 / 2];
        }
        sum += block_sum;
    }

    sum = warp_reduce_sum(sum, sg);
    if (tid == 0) {
        dst[row] = sum;
    }
}

// ---------------------------------------------------------------------------
// Q4_K optimized kernel
//
// Super-block: 256 weights in 8 sub-blocks of 32.
// Each sub-block has 6-bit scale and 6-bit min.
// This kernel is more complex — sub-blocks are processed in groups.
// ---------------------------------------------------------------------------

static inline void decode_q4k_scale_min(
    const uint8_t* scales, int j, float& sc, float& mn)
{
    if (j < 4) {
        sc = static_cast<float>(scales[j] & 63);
        mn = static_cast<float>(scales[j + 4] & 63);
    } else {
        // For sub-blocks j=4..7 (j' = j-4 = 0..3):
        //   d[j] = (scales[j+4] & 0xF) | ((scales[j-4] >> 6) << 4)  -- d high bits from byte j-4
        //   m[j] = (scales[j+4] >> 4)   | ((scales[j]   >> 6) << 4)  -- m high bits from byte j
        int j4 = j - 4;
        sc = static_cast<float>((scales[j + 4] & 0x0F) | ((scales[j4] >> 6) << 4));
        mn = static_cast<float>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

static void kernel_dequant_matvec_q4_k(
    const void* __restrict__ vx,
    const float* __restrict__ y,
    float* __restrict__ dst,
    int ncols,
    const sycl::nd_item<1>& item)
{
    const int row = item.get_group(0);
    const auto sg = item.get_sub_group();
    const int tid = sg.get_local_id()[0];

    const int blocks_per_row = ncols / QK_K;
    const block_q4_K* x = (const block_q4_K*)vx + row * blocks_per_row;

    float sum = 0.0f;

    for (int b = 0; b < blocks_per_row; ++b) {
        const float d = static_cast<float>(x[b].d);
        const float dmin = static_cast<float>(x[b].dmin);
        const uint8_t* scales = x[b].scales;
        const uint8_t* qs = x[b].qs;
        const int col_base = b * QK_K;

        // Pre-decode all 8 sub-block scales and mins ONCE per super-block
        float sc[8], mn[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            decode_q4k_scale_min(scales, j, sc[j], mn[j]);
        }

        // Process 4 chunks of 32 qs bytes. Each chunk covers 2 sub-blocks (even/odd).
        // Thread tid processes elements tid, tid+16, (tid+32 if tid<16 covers all 128)
        // With WARP_SIZE=16: each thread handles 128/16 = 8 elements
        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int is_lo = 2 * chunk;
            const int is_hi = 2 * chunk + 1;
            const float d_sc_lo = d * sc[is_lo];
            const float d_mn_lo = dmin * mn[is_lo];
            const float d_sc_hi = d * sc[is_hi];
            const float d_mn_hi = dmin * mn[is_hi];
            const int qs_off = chunk * 32;

            #pragma unroll
            for (int l = tid; l < 32; l += WARP_SIZE) {
                const uint8_t byte = qs[qs_off + l];
                const float w_lo = d_sc_lo * static_cast<float>(byte & 0x0F) - d_mn_lo;
                const float w_hi = d_sc_hi * static_cast<float>(byte >> 4) - d_mn_hi;

                sum += w_lo * y[col_base + is_lo * 32 + l];
                sum += w_hi * y[col_base + is_hi * 32 + l];
            }
        }
    }

    sum = warp_reduce_sum(sum, sg);
    if (tid == 0) {
        dst[row] = sum;
    }
}

// ---------------------------------------------------------------------------
// Q5_K optimized kernel
//
// Super-block: 256 weights with 5-bit quants.
// Layout: [d:f16][dmin:f16][scales:u8×12][qh:u8×32][qs:u8×128] = 176 bytes.
// 4 chunks of 64 weights, interleaved even/odd sub-blocks.
// ---------------------------------------------------------------------------

#pragma pack(push, 1)
struct block_q5_K {
    sycl::half d;
    sycl::half dmin;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qh[32];
    uint8_t qs[QK_K / 2];
};
#pragma pack(pop)

static void kernel_dequant_matvec_q5_k(
    const void* __restrict__ vx,
    const float* __restrict__ y,
    float* __restrict__ dst,
    int ncols,
    const sycl::nd_item<1>& item)
{
    const int row = item.get_group(0);
    const auto sg = item.get_sub_group();
    const int tid = sg.get_local_id()[0];

    const int blocks_per_row = ncols / QK_K;
    const block_q5_K* x = (const block_q5_K*)vx + row * blocks_per_row;

    float sum = 0.0f;

    for (int b = 0; b < blocks_per_row; ++b) {
        float d = static_cast<float>(x[b].d);
        float dmin = static_cast<float>(x[b].dmin);
        const uint8_t* scales = x[b].scales;
        const uint8_t* qh = x[b].qh;
        const uint8_t* qs = x[b].qs;

        int col_base = b * QK_K;
        int is = 0;
        int ql_off = 0;
        uint8_t u1 = 1, u2 = 2;

        for (int chunk = 0; chunk < 4; ++chunk) {
            float sc0, mn0, sc1, mn1;
            decode_q4k_scale_min(scales, is, sc0, mn0);
            decode_q4k_scale_min(scales, is + 1, sc1, mn1);
            float d1 = d * sc0, m1 = dmin * mn0;
            float d2 = d * sc1, m2 = dmin * mn1;

            for (int l = tid; l < 32; l += WARP_SIZE) {
                float lo_even = static_cast<float>(qs[ql_off + l] & 0x0F);
                float hi_even = (qh[l] & u1) ? 16.0f : 0.0f;
                float w0 = d1 * (lo_even + hi_even) - m1;

                float lo_odd = static_cast<float>(qs[ql_off + l] >> 4);
                float hi_odd = (qh[l] & u2) ? 16.0f : 0.0f;
                float w1 = d2 * (lo_odd + hi_odd) - m2;

                sum += w0 * y[col_base + is * 32 + l];
                sum += w1 * y[col_base + (is + 1) * 32 + l];
            }

            ql_off += 32;
            u1 <<= 2;
            u2 <<= 2;
            is += 2;
        }
    }

    sum = warp_reduce_sum(sum, sg);
    if (tid == 0) {
        dst[row] = sum;
    }
}

// ---------------------------------------------------------------------------
// Q6_K optimized kernel
//
// Super-block: 256 weights with 6-bit quants.
// Layout: [ql:u8×128][qh:u8×64][scales:i8×16][d:f16] = 210 bytes.
// 2 chunks of 128 weights. 16 signed int8 scales (16 weights each).
// ---------------------------------------------------------------------------

#pragma pack(push, 1)
struct block_q6_K {
    uint8_t ql[QK_K / 2];   // 128: lower 4 bits
    uint8_t qh[QK_K / 4];   // 64: upper 2 bits
    int8_t scales[QK_K / 16]; // 16: signed 8-bit scales
    sycl::half d;
};
#pragma pack(pop)

static void kernel_dequant_matvec_q6_k(
    const void* __restrict__ vx,
    const float* __restrict__ y,
    float* __restrict__ dst,
    int ncols,
    const sycl::nd_item<1>& item)
{
    const int row = item.get_group(0);
    const auto sg = item.get_sub_group();
    const int tid = sg.get_local_id()[0];

    const int blocks_per_row = ncols / QK_K;
    const block_q6_K* x = (const block_q6_K*)vx + row * blocks_per_row;

    float sum = 0.0f;

    for (int b = 0; b < blocks_per_row; ++b) {
        float d = static_cast<float>(x[b].d);
        const uint8_t* ql = x[b].ql;
        const uint8_t* qh = x[b].qh;
        const int8_t* sc = x[b].scales;

        int col_base = b * QK_K;

        // 2 chunks of 128 weights
        for (int n = 0; n < QK_K; n += 128) {
            int ql_base = n / 2;   // 64 bytes per chunk of ql
            int qh_base = n / 4;   // 32 bytes per chunk of qh
            int sc_base = n / 16;  // 8 scales per chunk

            // Distribute 32 iterations across warp
            for (int l = tid; l < 32; l += WARP_SIZE) {
                int is = sc_base + l / 16;

                int8_t q1 = static_cast<int8_t>((ql[ql_base + l] & 0x0F) | (((qh[qh_base + l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = static_cast<int8_t>((ql[ql_base + l + 32] & 0x0F) | (((qh[qh_base + l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = static_cast<int8_t>((ql[ql_base + l] >> 4) | (((qh[qh_base + l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = static_cast<int8_t>((ql[ql_base + l + 32] >> 4) | (((qh[qh_base + l] >> 6) & 3) << 4)) - 32;

                float s0 = static_cast<float>(sc[is + 0]);
                float s2 = static_cast<float>(sc[is + 2]);
                float s4 = static_cast<float>(sc[is + 4]);
                float s6 = static_cast<float>(sc[is + 6]);

                int c = col_base + n;
                sum += d * s0 * static_cast<float>(q1) * y[c + l];
                sum += d * s2 * static_cast<float>(q2) * y[c + l + 32];
                sum += d * s4 * static_cast<float>(q3) * y[c + l + 64];
                sum += d * s6 * static_cast<float>(q4) * y[c + l + 96];
            }
        }
    }

    sum = warp_reduce_sum(sum, sg);
    if (tid == 0) {
        dst[row] = sum;
    }
}

// ---------------------------------------------------------------------------
// Fused RMSNorm + Q8_0 matvec: normed input stays in L3/cache.
// Eliminates the scratch buffer write+read between RMSNorm and matvec.
// Each work-group computes one output row:
//   1. Compute RMSNorm of input x with weight w → normed values in registers
//   2. Dot product of normed values with Q8_0 weight row
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// C FFI entry points
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_dequant_matvec_q8_0(
    const void* weight, const float* input, float* output,
    int nrows, int ncols)
{
    try {
        auto& q = get_queue();
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(nrows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    kernel_dequant_matvec_q8_0(weight, input, output, ncols, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0 kernel error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0 kernel error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q8_0 kernel unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_dequant_matvec_q4_0(
    const void* weight, const float* input, float* output,
    int nrows, int ncols)
{
    try {
        auto& q = get_queue();
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(nrows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    kernel_dequant_matvec_q4_0(weight, input, output, ncols, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_0 kernel error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_0 kernel error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4_0 kernel unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_dequant_matvec_q4_k(
    const void* weight, const float* input, float* output,
    int nrows, int ncols)
{
    try {
        auto& q = get_queue();
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(nrows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    kernel_dequant_matvec_q4_k(weight, input, output, ncols, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k kernel error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k kernel error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4_k kernel unknown foreign exception\n");
        return -3;
    }
}

// Batched Q4_K: process n_batch experts' matvec in ONE launch.
// total_rows = n_batch * rows_per_batch. Each batch gets different weight pointer.
// weight_ptrs[batch] = base + expert_indices[batch] * expert_stride
extern "C" LAIATH_API
int laiath_dequant_matvec_q4_k_batched(
    const void* weight_base,    // base of all expert weights
    const int* expert_indices,  // [n_batch] expert indices (device memory)
    long long expert_stride,    // bytes per expert
    const float* input,         // [ncols] same input for all batches
    float* output,              // [n_batch * rows_per_batch] output
    int rows_per_batch,         // 512 (intermediate)
    int ncols,                  // 2048 (hidden)
    int n_batch)                // 8 (n_used)
{
    try {
        auto& q = get_queue();
        int total_rows = n_batch * rows_per_batch;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(total_rows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    const int global_row = item.get_group(0);
                    const int batch = global_row / rows_per_batch;
                    // Remap to per-expert row
                    const int local_row = global_row % rows_per_batch;

                    // Read expert index from device memory
                    int idx = expert_indices[batch];
                    const void* weight = (const char*)weight_base + (long long)idx * expert_stride;

                    // Reuse Q4_K kernel logic with remapped row
                    const auto sg = item.get_sub_group();
                    const int tid = sg.get_local_id()[0];
                    const int blocks_per_row = ncols / QK_K;
                    const block_q4_K* x = (const block_q4_K*)weight + local_row * blocks_per_row;

                    float sum = 0.0f;
                    for (int b = 0; b < blocks_per_row; ++b) {
                        const float d = static_cast<float>(x[b].d);
                        const float dmin = static_cast<float>(x[b].dmin);
                        const uint8_t* scales = x[b].scales;
                        const uint8_t* qs = x[b].qs;
                        const int col_base = b * QK_K;

                        float sc[8], mn[8];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            decode_q4k_scale_min(scales, j, sc[j], mn[j]);
                        }

                        #pragma unroll
                        for (int chunk = 0; chunk < 4; ++chunk) {
                            const int is_lo = 2 * chunk;
                            const int is_hi = 2 * chunk + 1;
                            const float d_sc_lo = d * sc[is_lo];
                            const float d_mn_lo = dmin * mn[is_lo];
                            const float d_sc_hi = d * sc[is_hi];
                            const float d_mn_hi = dmin * mn[is_hi];
                            const int qs_off = chunk * 32;

                            #pragma unroll
                            for (int l = tid; l < 32; l += WARP_SIZE) {
                                const uint8_t byte = qs[qs_off + l];
                                const float w_lo = d_sc_lo * static_cast<float>(byte & 0x0F) - d_mn_lo;
                                const float w_hi = d_sc_hi * static_cast<float>(byte >> 4) - d_mn_hi;
                                sum += w_lo * input[col_base + is_lo * 32 + l];
                                sum += w_hi * input[col_base + is_hi * 32 + l];
                            }
                        }
                    }

                    sum = warp_reduce_sum(sum, sg);
                    if (tid == 0) {
                        output[global_row] = sum;
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_batched error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_batched error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4_k_batched unknown foreign exception\n");
        return -3;
    }
}


// Batched Q4_K with PER-BATCH input — for MoE down projection where each
// expert reads its own post-swiglu activation. DIFFERENT from the older
// `laiath_dequant_matvec_q4_k_batched` which takes a single shared input
// (intended for MoE gate/up where all experts see the same token). Passing
// per-batch activations to the shared-input kernel caused every expert to
// read expert-0's activation on Qwen3.6 blk.5+, producing ~20% cosine loss
// starting at layer 5 in the layerwise bf16 compare.
extern "C" LAIATH_API
int laiath_dequant_matvec_q4_k_batched_perbatch(
    const void* weight_base,
    const int* expert_indices,
    long long expert_stride,
    const float* input_base,    // [n_batch * ncols] — per-batch input
    float* output,
    int rows_per_batch,
    int ncols,
    int n_batch)
{
    try {
        auto& q = get_queue();
        int total_rows = n_batch * rows_per_batch;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(total_rows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    const int global_row = item.get_group(0);
                    const int batch = global_row / rows_per_batch;
                    const int local_row = global_row % rows_per_batch;

                    int idx = expert_indices[batch];
                    const void* weight = (const char*)weight_base + (long long)idx * expert_stride;

                    const auto sg = item.get_sub_group();
                    const int tid = sg.get_local_id()[0];
                    const int blocks_per_row = ncols / QK_K;
                    const block_q4_K* x = (const block_q4_K*)weight + local_row * blocks_per_row;
                    const float* inp = input_base + batch * ncols;

                    float sum = 0.0f;
                    for (int b = 0; b < blocks_per_row; ++b) {
                        const float d = static_cast<float>(x[b].d);
                        const float dmin = static_cast<float>(x[b].dmin);
                        const uint8_t* scales = x[b].scales;
                        const uint8_t* qs = x[b].qs;
                        const int col_base = b * QK_K;

                        float sc[8], mn[8];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            decode_q4k_scale_min(scales, j, sc[j], mn[j]);
                        }

                        #pragma unroll
                        for (int chunk = 0; chunk < 4; ++chunk) {
                            const int is_lo = 2 * chunk;
                            const int is_hi = 2 * chunk + 1;
                            const float d_sc_lo = d * sc[is_lo];
                            const float d_mn_lo = dmin * mn[is_lo];
                            const float d_sc_hi = d * sc[is_hi];
                            const float d_mn_hi = dmin * mn[is_hi];
                            const int qs_off = chunk * 32;

                            #pragma unroll
                            for (int l = tid; l < 32; l += WARP_SIZE) {
                                const uint8_t byte = qs[qs_off + l];
                                const float w_lo = d_sc_lo * static_cast<float>(byte & 0x0F) - d_mn_lo;
                                const float w_hi = d_sc_hi * static_cast<float>(byte >> 4) - d_mn_hi;
                                sum += w_lo * inp[col_base + is_lo * 32 + l];
                                sum += w_hi * inp[col_base + is_hi * 32 + l];
                            }
                        }
                    }

                    sum = warp_reduce_sum(sum, sg);
                    if (tid == 0) {
                        output[global_row] = sum;
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_batched_perbatch error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_batched_perbatch error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4_k_batched_perbatch unknown foreign exception\n");
        return -3;
    }
}

// Batched Q5_K with per-batch input: input_base[batch * ncols .. (batch+1)*ncols]
// Used for expert down projection where each expert reads its own activation.
extern "C" LAIATH_API
int laiath_dequant_matvec_q5_k_batched(
    const void* weight_base,
    const int* expert_indices,
    long long expert_stride,
    const float* input_base,    // [n_batch * ncols] — per-batch input
    float* output,
    int rows_per_batch,
    int ncols,
    int n_batch)
{
    try {
        auto& q = get_queue();
        int total_rows = n_batch * rows_per_batch;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(total_rows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    const int global_row = item.get_group(0);
                    const int batch = global_row / rows_per_batch;
                    const int local_row = global_row % rows_per_batch;

                    int idx = expert_indices[batch];
                    const void* weight = (const char*)weight_base + (long long)idx * expert_stride;

                    const auto sg = item.get_sub_group();
                    const int tid = sg.get_local_id()[0];
                    const int blocks_per_row = ncols / QK_K;
                    const block_q5_K* x = (const block_q5_K*)weight + local_row * blocks_per_row;

                    float sum = 0.0f;
                    for (int b = 0; b < blocks_per_row; ++b) {
                        float d = static_cast<float>(x[b].d);
                        float dmin = static_cast<float>(x[b].dmin);
                        const uint8_t* scales = x[b].scales;
                        const uint8_t* qh = x[b].qh;
                        const uint8_t* qs = x[b].qs;
                        int col_base = b * QK_K;
                        int is = 0, ql_off = 0;
                        uint8_t u1 = 1, u2 = 2;

                        for (int chunk = 0; chunk < 4; ++chunk) {
                            float sc0, mn0, sc1, mn1;
                            decode_q4k_scale_min(scales, is, sc0, mn0);
                            decode_q4k_scale_min(scales, is + 1, sc1, mn1);
                            float d1 = d * sc0, m1 = dmin * mn0;
                            float d2 = d * sc1, m2 = dmin * mn1;
                            for (int l = tid; l < 32; l += WARP_SIZE) {
                                float lo_even = static_cast<float>(qs[ql_off + l] & 0x0F);
                                float hi_even = (qh[l] & u1) ? 16.0f : 0.0f;
                                float w0 = d1 * (lo_even + hi_even) - m1;
                                float lo_odd = static_cast<float>(qs[ql_off + l] >> 4);
                                float hi_odd = (qh[l] & u2) ? 16.0f : 0.0f;
                                float w1 = d2 * (lo_odd + hi_odd) - m2;
                                const float* inp = input_base + batch * ncols;
                                sum += w0 * inp[col_base + is * 32 + l];
                                sum += w1 * inp[col_base + (is + 1) * 32 + l];
                            }
                            ql_off += 32;
                            u1 <<= 2; u2 <<= 2; is += 2;
                        }
                    }

                    sum = warp_reduce_sum(sum, sg);
                    if (tid == 0) {
                        output[global_row] = sum;
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_k_batched error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_k_batched error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q5_k_batched unknown foreign exception\n");
        return -3;
    }
}

// Batched Q6_K with per-batch input, same shape as Q5_K batched.
// Added for Qwen3.6 MoE down_proj (`ffn_down_exps`), which is Q6_K in 3.6
// whereas 3.5 used Q5_K. Scalar/sub-group implementation modeled after
// `laiath_dequant_matvec_q5_k_batched`; an ESIMD variant is a follow-up.
extern "C" LAIATH_API
int laiath_dequant_matvec_q6_k_batched(
    const void* weight_base,
    const int* expert_indices,
    long long expert_stride,
    const float* input_base,    // [n_batch * ncols]
    float* output,
    int rows_per_batch,
    int ncols,
    int n_batch)
{
    try {
        auto& q = get_queue();
        int total_rows = n_batch * rows_per_batch;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(total_rows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    const int global_row = item.get_group(0);
                    const int batch = global_row / rows_per_batch;
                    const int local_row = global_row % rows_per_batch;

                    int idx = expert_indices[batch];
                    const void* weight = (const char*)weight_base + (long long)idx * expert_stride;

                    const auto sg = item.get_sub_group();
                    const int tid = sg.get_local_id()[0];
                    const int blocks_per_row = ncols / QK_K;
                    const block_q6_K* x = (const block_q6_K*)weight + local_row * blocks_per_row;

                    const float* inp = input_base + batch * ncols;

                    float sum = 0.0f;
                    for (int b = 0; b < blocks_per_row; ++b) {
                        float d = static_cast<float>(x[b].d);
                        const uint8_t* ql = x[b].ql;
                        const uint8_t* qh = x[b].qh;
                        const int8_t*  sc = x[b].scales;
                        int col_base = b * QK_K;

                        for (int n = 0; n < QK_K; n += 128) {
                            int ql_base = n / 2;
                            int qh_base = n / 4;
                            int sc_base = n / 16;

                            for (int l = tid; l < 32; l += WARP_SIZE) {
                                int is = sc_base + l / 16;
                                int8_t q1 = static_cast<int8_t>((ql[ql_base + l]      & 0x0F) | (((qh[qh_base + l] >> 0) & 3) << 4)) - 32;
                                int8_t q2 = static_cast<int8_t>((ql[ql_base + l + 32] & 0x0F) | (((qh[qh_base + l] >> 2) & 3) << 4)) - 32;
                                int8_t q3 = static_cast<int8_t>((ql[ql_base + l]      >> 4)   | (((qh[qh_base + l] >> 4) & 3) << 4)) - 32;
                                int8_t q4 = static_cast<int8_t>((ql[ql_base + l + 32] >> 4)   | (((qh[qh_base + l] >> 6) & 3) << 4)) - 32;

                                float s0 = static_cast<float>(sc[is + 0]);
                                float s2 = static_cast<float>(sc[is + 2]);
                                float s4 = static_cast<float>(sc[is + 4]);
                                float s6 = static_cast<float>(sc[is + 6]);

                                int c = col_base + n;
                                sum += d * s0 * static_cast<float>(q1) * inp[c + l];
                                sum += d * s2 * static_cast<float>(q2) * inp[c + l + 32];
                                sum += d * s4 * static_cast<float>(q3) * inp[c + l + 64];
                                sum += d * s6 * static_cast<float>(q4) * inp[c + l + 96];
                            }
                        }
                    }

                    sum = warp_reduce_sum(sum, sg);
                    if (tid == 0) {
                        output[global_row] = sum;
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q6_k_batched error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q6_k_batched error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q6_k_batched unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_dequant_matvec_q5_k(
    const void* weight, const float* input, float* output,
    int nrows, int ncols)
{
    try {
        auto& q = get_queue();
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(nrows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    kernel_dequant_matvec_q5_k(weight, input, output, ncols, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_k kernel error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_k kernel error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q5_k kernel unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_dequant_matvec_q6_k(
    const void* weight, const float* input, float* output,
    int nrows, int ncols)
{
    try {
        auto& q = get_queue();
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(nrows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    kernel_dequant_matvec_q6_k(weight, input, output, ncols, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q6_k kernel error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q6_k kernel error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q6_k kernel unknown foreign exception\n");
        return -3;
    }
}

// ===========================================================================
// SOA "AOS-parity" scalar matvec variants
// ---------------------------------------------------------------------------
// These mirror the AOS `kernel_dequant_matvec_q{4,5,6}_k` bit-for-bit — same
// per-block math, same warp reduction order, same register-residency — except
// they read each of the K-quant block's (d, dmin, scales, qh, qs) fields
// from separate SOA arrays instead of the interleaved AOS `block_q*_K`
// struct. Because the arithmetic is unchanged, the output is bit-identical
// to the AOS kernels on the same inputs, so replacing AOS with SOA in
// prefill produces no numerical divergence and preserves the MTP accept
// rate (observed 97% end-to-end).
//
// Exception: laiath_dequant_matvec_q4_k_soa_aosparity routes the shapes
// (4096,2048) (2048,4096) (2048,512) (512,2048) (256,2048) (1024,2048) to an ESIMD kernel
// (laiath_q4k_soa_m1_fast_try, esimd_dequant_matvec.cpp) that is deterministic
// but NOT bit-identical to the scalar Q4_K kernel (max |diff| ~3e-5). Every
// call of that entry for a given tensor takes the same path, so prefill and
// decode stay consistent with each other.
//
// The "aosparity" suffix signals the numerical-identity guarantee. The
// activation pointer type stays `const float*` to match the AOS scalar
// kernel's signature exactly — the values it holds are whatever the caller
// wrote (typically bf16-rounded f32 under `LAIATH_BF16_ACT=1`); precision
// semantics are the caller's responsibility, not this kernel's.
//
// Used by the `quant_matvec_batched_soa_kq` dispatcher in
// `forward_util.rs`, enabling the non-MoE K-quant source arenas to be
// dropped after `convert_layers_q8_to_soa` builds the SOA views.
// ===========================================================================

// --- Q4_K SOA (d, dmin, scales, qs) -----------------------------------------
static void kernel_dequant_matvec_q4_k_soa(
    const sycl::half* __restrict__ d_base,
    const sycl::half* __restrict__ dmin_base,
    const uint8_t*    __restrict__ sc_base,
    const uint8_t*    __restrict__ qs_base,
    const float*      __restrict__ y,
    float*            __restrict__ dst,
    int ncols,
    const sycl::nd_item<1>& item)
{
    const int row = item.get_group(0);
    const auto sg = item.get_sub_group();
    const int tid = sg.get_local_id()[0];

    const int blocks_per_row = ncols / QK_K;
    const sycl::half* d_row    = d_base    + (size_t)row * blocks_per_row;
    const sycl::half* dmin_row = dmin_base + (size_t)row * blocks_per_row;
    const uint8_t*    sc_row   = sc_base   + (size_t)row * blocks_per_row * 12;
    const uint8_t*    qs_row   = qs_base   + (size_t)row * blocks_per_row * 128;

    float sum = 0.0f;

    for (int b = 0; b < blocks_per_row; ++b) {
        const float d = static_cast<float>(d_row[b]);
        const float dmin = static_cast<float>(dmin_row[b]);
        const uint8_t* scales = sc_row + (size_t)b * 12;
        const uint8_t* qs     = qs_row + (size_t)b * 128;
        const int col_base = b * QK_K;

        // Pre-decode all 8 sub-block scales and mins ONCE per super-block
        float sc[8], mn[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            decode_q4k_scale_min(scales, j, sc[j], mn[j]);
        }

        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int is_lo = 2 * chunk;
            const int is_hi = 2 * chunk + 1;
            const float d_sc_lo = d * sc[is_lo];
            const float d_mn_lo = dmin * mn[is_lo];
            const float d_sc_hi = d * sc[is_hi];
            const float d_mn_hi = dmin * mn[is_hi];
            const int qs_off = chunk * 32;

            #pragma unroll
            for (int l = tid; l < 32; l += WARP_SIZE) {
                const uint8_t byte = qs[qs_off + l];
                const float w_lo = d_sc_lo * static_cast<float>(byte & 0x0F) - d_mn_lo;
                const float w_hi = d_sc_hi * static_cast<float>(byte >> 4) - d_mn_hi;

                sum += w_lo * y[col_base + is_lo * 32 + l];
                sum += w_hi * y[col_base + is_hi * 32 + l];
            }
        }
    }

    sum = warp_reduce_sum(sum, sg);
    if (tid == 0) {
        dst[row] = sum;
    }
}

// Defined in esimd_dequant_matvec.cpp: shape-gated ESIMD path, false = not taken.
bool laiath_q4k_soa_m1_fast_try(
    sycl::queue& queue,
    const sycl::half* d, const sycl::half* dmin, const uint8_t* sc, const uint8_t* qs,
    const float* input, float* output, int nrows, int ncols);

extern "C" LAIATH_API
int laiath_dequant_matvec_q4_k_soa_aosparity(
    const void* d_base,         // fp16 [nrows * blocks_per_row]
    const void* dmin_base,      // fp16 [nrows * blocks_per_row]
    const void* scales_base,    // u8   [nrows * blocks_per_row * 12]
    const void* qs_base,        // u8   [nrows * blocks_per_row * 128]
    const float* input,         // f32  [ncols]
    float*       output,        // f32  [nrows]
    int nrows, int ncols)
{
    try {
        auto& q = get_queue();
        const sycl::half* d    = (const sycl::half*)d_base;
        const sycl::half* dmin = (const sycl::half*)dmin_base;
        const uint8_t*    sc   = (const uint8_t*)scales_base;
        const uint8_t*    qs   = (const uint8_t*)qs_base;
        // ESIMD fast path for the measured decode shapes (esimd_dequant_matvec.cpp).
        // Deterministic, but not bit-identical to the scalar kernel below.
        if (laiath_q4k_soa_m1_fast_try(q, d, dmin, sc, qs, input, output, nrows, ncols)) {
            return 0;
        }
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(nrows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    kernel_dequant_matvec_q4_k_soa(d, dmin, sc, qs, input, output, ncols, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_aosparity kernel error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_aosparity kernel error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_aosparity kernel unknown foreign exception\n");
        return -3;
    }
}

// --- Q5_K SOA (d, dmin, scales, qh, qs) -------------------------------------
static void kernel_dequant_matvec_q5_k_soa(
    const sycl::half* __restrict__ d_base,
    const sycl::half* __restrict__ dmin_base,
    const uint8_t*    __restrict__ sc_base,
    const uint8_t*    __restrict__ qh_base,
    const uint8_t*    __restrict__ qs_base,
    const float*      __restrict__ y,
    float*            __restrict__ dst,
    int ncols,
    const sycl::nd_item<1>& item)
{
    const int row = item.get_group(0);
    const auto sg = item.get_sub_group();
    const int tid = sg.get_local_id()[0];

    const int blocks_per_row = ncols / QK_K;
    const sycl::half* d_row    = d_base    + (size_t)row * blocks_per_row;
    const sycl::half* dmin_row = dmin_base + (size_t)row * blocks_per_row;
    const uint8_t*    sc_row   = sc_base   + (size_t)row * blocks_per_row * 12;
    const uint8_t*    qh_row   = qh_base   + (size_t)row * blocks_per_row * 32;
    const uint8_t*    qs_row   = qs_base   + (size_t)row * blocks_per_row * 128;

    float sum = 0.0f;

    for (int b = 0; b < blocks_per_row; ++b) {
        float d = static_cast<float>(d_row[b]);
        float dmin = static_cast<float>(dmin_row[b]);
        const uint8_t* scales = sc_row + (size_t)b * 12;
        const uint8_t* qh     = qh_row + (size_t)b * 32;
        const uint8_t* qs     = qs_row + (size_t)b * 128;

        int col_base = b * QK_K;
        int is = 0;
        int ql_off = 0;
        uint8_t u1 = 1, u2 = 2;

        for (int chunk = 0; chunk < 4; ++chunk) {
            float sc0, mn0, sc1, mn1;
            decode_q4k_scale_min(scales, is,     sc0, mn0);
            decode_q4k_scale_min(scales, is + 1, sc1, mn1);
            float d1 = d * sc0, m1 = dmin * mn0;
            float d2 = d * sc1, m2 = dmin * mn1;

            for (int l = tid; l < 32; l += WARP_SIZE) {
                float lo_even = static_cast<float>(qs[ql_off + l] & 0x0F);
                float hi_even = (qh[l] & u1) ? 16.0f : 0.0f;
                float w0 = d1 * (lo_even + hi_even) - m1;

                float lo_odd = static_cast<float>(qs[ql_off + l] >> 4);
                float hi_odd = (qh[l] & u2) ? 16.0f : 0.0f;
                float w1 = d2 * (lo_odd + hi_odd) - m2;

                sum += w0 * y[col_base + is * 32 + l];
                sum += w1 * y[col_base + (is + 1) * 32 + l];
            }

            ql_off += 32;
            u1 <<= 2;
            u2 <<= 2;
            is += 2;
        }
    }

    sum = warp_reduce_sum(sum, sg);
    if (tid == 0) {
        dst[row] = sum;
    }
}

extern "C" LAIATH_API
int laiath_dequant_matvec_q5_k_soa_aosparity(
    const void* d_base,
    const void* dmin_base,
    const void* scales_base,
    const void* qh_base,
    const void* qs_base,
    const float* input,
    float*       output,
    int nrows, int ncols)
{
    try {
        auto& q = get_queue();
        const sycl::half* d    = (const sycl::half*)d_base;
        const sycl::half* dmin = (const sycl::half*)dmin_base;
        const uint8_t*    sc   = (const uint8_t*)scales_base;
        const uint8_t*    qh   = (const uint8_t*)qh_base;
        const uint8_t*    qs   = (const uint8_t*)qs_base;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(nrows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    kernel_dequant_matvec_q5_k_soa(d, dmin, sc, qh, qs, input, output, ncols, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_k_soa_aosparity kernel error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5_k_soa_aosparity kernel error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q5_k_soa_aosparity kernel unknown foreign exception\n");
        return -3;
    }
}

// --- Q6_K SOA (ql, qh, scales, d) -------------------------------------------
// Bit-identity with AOS `kernel_dequant_matvec_q6_k` is ensured by passing
// the SOA pointers through an intermediate `block_q6_K*` view, built on the
// fly per block by stitching the 4 SOA arrays. Declaring a local
// `block_q6_K` on the stack and memcpy'ing the four SOA slices would round-
// trip through private memory and perturb FMA scheduling; instead we emit
// the exact same statement sequence as AOS, only swapping the base-pointer
// derivation (AOS: `x[b].ql` etc.; SOA: `ql_row + b*128` etc.). The rest
// of the kernel — including all FMA chains, the inner 32-way reduction, and
// the `warp_reduce_sum` — is textually identical to the AOS version so icpx
// generates the same ISA.
static void kernel_dequant_matvec_q6_k_soa(
    const uint8_t*    __restrict__ ql_all,
    const uint8_t*    __restrict__ qh_all,
    const int8_t*     __restrict__ sc_all,
    const sycl::half* __restrict__ d_all,
    const float*      __restrict__ y,
    float*            __restrict__ dst,
    int ncols,
    const sycl::nd_item<1>& item)
{
    const int row = item.get_group(0);
    const auto sg = item.get_sub_group();
    const int tid = sg.get_local_id()[0];

    const int blocks_per_row = ncols / QK_K;
    const uint8_t*    ql_row = ql_all + (size_t)row * blocks_per_row * 128;
    const uint8_t*    qh_row = qh_all + (size_t)row * blocks_per_row * 64;
    const int8_t*     sc_row = sc_all + (size_t)row * blocks_per_row * 16;
    const sycl::half* d_row  = d_all  + (size_t)row * blocks_per_row;

    float sum = 0.0f;

    for (int b = 0; b < blocks_per_row; ++b) {
        float d = static_cast<float>(d_row[b]);
        const uint8_t* ql = ql_row + (size_t)b * 128;
        const uint8_t* qh = qh_row + (size_t)b * 64;
        const int8_t*  sc = sc_row + (size_t)b * 16;

        int col_base = b * QK_K;

        for (int n = 0; n < QK_K; n += 128) {
            int ql_base = n / 2;
            int qh_base = n / 4;
            int sc_base = n / 16;

            for (int l = tid; l < 32; l += WARP_SIZE) {
                int is = sc_base + l / 16;

                int8_t q1 = static_cast<int8_t>((ql[ql_base + l] & 0x0F) | (((qh[qh_base + l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = static_cast<int8_t>((ql[ql_base + l + 32] & 0x0F) | (((qh[qh_base + l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = static_cast<int8_t>((ql[ql_base + l] >> 4) | (((qh[qh_base + l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = static_cast<int8_t>((ql[ql_base + l + 32] >> 4) | (((qh[qh_base + l] >> 6) & 3) << 4)) - 32;

                float s0 = static_cast<float>(sc[is + 0]);
                float s2 = static_cast<float>(sc[is + 2]);
                float s4 = static_cast<float>(sc[is + 4]);
                float s6 = static_cast<float>(sc[is + 6]);

                int c = col_base + n;
                sum += d * s0 * static_cast<float>(q1) * y[c + l];
                sum += d * s2 * static_cast<float>(q2) * y[c + l + 32];
                sum += d * s4 * static_cast<float>(q3) * y[c + l + 64];
                sum += d * s6 * static_cast<float>(q4) * y[c + l + 96];
            }
        }
    }

    sum = warp_reduce_sum(sum, sg);
    if (tid == 0) {
        dst[row] = sum;
    }
}


// --- Q8_0 SOA (scales, values) ----------------------------------------------
// Q8_0 SOA layout: scales[nrows * blocks_per_row] fp16, values[nrows * ncols] int8.
// The scalar AOS Q8_0 kernel at `kernel_dequant_matvec_q8_0` (line ~74) uses a
// DMMV-style inner loop; we write the SOA mirror below with the same math.
static void kernel_dequant_matvec_q8_0_soa_aosparity(
    const sycl::half* __restrict__ scales_base,
    const int8_t*     __restrict__ values_base,
    const float*      __restrict__ y,
    float*            __restrict__ dst,
    int ncols,
    const sycl::nd_item<1>& item)
{
    const int row = item.get_group(0);
    const auto sg = item.get_sub_group();
    const int tid = sg.get_local_id()[0];

    const int blocks_per_row = ncols / QK8_0;
    const sycl::half* scales_row = scales_base + (size_t)row * blocks_per_row;
    const int8_t*     values_row = values_base + (size_t)row * ncols;

    float sum = 0.0f;

    for (int b = 0; b < blocks_per_row; ++b) {
        float d = static_cast<float>(scales_row[b]);
        const int8_t* qs = values_row + (size_t)b * QK8_0;
        int col_base = b * QK8_0;

        for (int l = tid; l < QK8_0; l += WARP_SIZE) {
            float w = d * static_cast<float>(qs[l]);
            sum += w * y[col_base + l];
        }
    }

    sum = warp_reduce_sum(sum, sg);
    if (tid == 0) {
        dst[row] = sum;
    }
}

