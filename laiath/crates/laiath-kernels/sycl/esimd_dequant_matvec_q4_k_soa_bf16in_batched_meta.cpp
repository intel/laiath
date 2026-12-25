// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// kernel_optimizer run laiath_q4k_gemv_m1_n17408_k5120_b70_v2 -- integrated
// candidate (verify_node1, speedup_over_baseline=1.454x @ nrows=17408
// ncols=5120, m=1 on Arc Pro B70). Dispatched from `quant_matvec_bf16in_kq_m`
// ONLY when `GpuFamily::BmgB70` is detected at m==1 (kill-switch
// `LAIATH_Q4K_BMG_BATCHED_META=0`); every other GPU keeps the baseline path.
//
// Baseline (node 0): the production seq=1 template `submit_q4_k_soa_bf16in`
// in esimd_dequant_matvec.cpp (~L3892), reached at nrows=17408/ncols=5120 as
// `submit_q4_k_soa_bf16in<ROWS=4, VL=512, K_SPLIT=2>` via
// `laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m`'s m==1 forward.
//
// Delta over the baseline: the baseline's per-256-weight-block metadata read
// is 12 SCALAR `scales[j]` byte loads (inside `decode_q4k_scales_inline`,
// whose 12-byte block stride IGC cannot coalesce) plus 2 scalar `sycl::half`
// reads for d/dmin -- 14 narrow sub-dword sends per block against only 2
// (64B) `block_load`s for the qs weight payload the kernel is actually
// DRAM-bound on. This candidate ports the transform ALREADY SHIPPED and
// bit-exact in the sibling multi-M template `submit_q4_k_soa_bf16in_m` (see
// its "LOAD ISSUE / BATCHED METADATA" header, same file ~L4290): per K-chunk
// of BLOCKS_PER_ITER=VL/QK_K blocks, ONE `block_load<uint8_t,
// BLOCKS_PER_ITER*12>` for scales plus ONE `block_load<half,
// BLOCKS_PER_ITER>` each for d/dmin, with the 6-bit sc/mn unpack vectorized
// via `decode_q4k_scales_vec` (bit-identical to `decode_q4k_scales_inline`
// per that file's own comment + `tests/q4k_hoist_bit_identity_test.rs` /
// `tests/q4k_batched_meta_bit_identity.rs`). All of a chunk's loads (qs,
// scales, d, dmin, activation) are issued before any dequant math.
//
// BIT IDENTITY: per-block dequant + accumulate order (chunk0 lo, chunk0 hi,
// chunk1 lo, ... chunk3 hi, each `acc += w_j * in_j`) is IDENTICAL to
// `q4k_block_dot_bf16in_accum`'s (the baseline's per-block helper): both
// decode the same 12 packed scale bytes into the same sc[8]/mn[8], and both
// apply `w = nibble * (d*sc) - dmin*mn` then `acc += w * in` in the exact
// same chunk/lo-hi order. No FMA, no accumulator, no k-order, no reduction
// tree changed -- only WHERE the metadata bytes come from and HOW the 6-bit
// fields are unpacked (scalar vs vectorized, same bits either way). Same
// partition/launch shape, same SLM K-split reduction as the baseline.
//
// SAFETY (per the baseline's own "LOAD ISSUE / BATCHED METADATA" note): the
// batched metadata load spans BLOCKS_PER_ITER consecutive blocks starting at
// blk_base, so it must never straddle the end of a row -- requires
// (ncols / K_SPLIT) % VL == 0. True for every band in the dispatcher below,
// identical to the production `..._bf16in_m` dispatch gate.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include "ffi.h"

using namespace sycl::ext::intel::esimd;

extern sycl::queue& get_queue();

namespace {

constexpr int QK_K = 256;

// Vectorized decode of ONE Q4_K block's 12 packed 6-bit scale bytes.
// BIT-IDENTICAL to `decode_q4k_scales_inline` (the baseline's scalar
// version): every sc[j]/mn[j] is an exactly-representable integer in [0,63]
// and the mask/shift/or expressions are transcribed field for field.
inline void decode_q4k_scales_vec(simd<uint8_t, 12> b12, float sc[8], float mn[8]) {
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

// Decode ONE Q4_K super-block's 256 weights into 8 dequantized simd<float,32>
// chunks, given ALREADY-decoded sc[8]/mn[8] (from `decode_q4k_scales_vec`).
inline void q4k_block_decode_bf16in_sc(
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
// 256 floats (in0..in3). Order identical to `q4k_block_dot_bf16in_accum`'s
// tail: chunk0 lo, chunk0 hi, chunk1 lo, ..., chunk3 hi.
inline void q4k_block_accum_decoded(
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

// seq=1 (m=1) Q4_K SOA bf16in kernel, batched metadata load. Same
// partition/launch shape, same accumulator, same SLM K-split reduction as
// the baseline `submit_q4_k_soa_bf16in`; only the per-K-chunk metadata load
// issue changes (see file header).
template<int ROWS, int VL, int K_SPLIT>
inline void submit_q4_k_soa_bf16in_batched_meta(
    sycl::queue& queue,
    const sycl::half* d_base,
    const sycl::half* dmin_base,
    const uint8_t*    scales_base,
    const uint8_t*    qs_base,
    const uint16_t*   input,
    float*            output,
    int nrows, int ncols)
{
    static_assert(VL == 256 || VL == 512, "Q4_K bf16in seq=1 only supports VL=256 or VL=512");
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

                simd<float, 32> acc = 0.0f;

                if (row_tid < ROWS) {
                    const int n = n_start + row_tid;
                    if (n < nrows) {
                        const int k_start = k_tid * K_PER_THREAD;
                        const int k_end   = k_start + K_PER_THREAD;

                        for (int k_base = k_start; k_base < k_end; k_base += VL) {
                            const int blk_base = k_base / QK_K;

                            using sycl::ext::oneapi::bfloat16;

                            // BATCHED METADATA (per K-chunk, before the block
                            // loop): 3 wide block_loads replace
                            // BLOCKS_PER_ITER * 14 narrow sub-dword sends.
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

                                const bfloat16* ib = reinterpret_cast<const bfloat16*>(
                                    input + k_base + b * QK_K);
                                simd<float, 64> x0 = block_load<bfloat16, 64>(ib + 0 * 64);
                                simd<float, 64> x1 = block_load<bfloat16, 64>(ib + 1 * 64);
                                simd<float, 64> x2 = block_load<bfloat16, 64>(ib + 2 * 64);
                                simd<float, 64> x3 = block_load<bfloat16, 64>(ib + 3 * 64);

                                float sc[8], mn[8];
                                decode_q4k_scales_vec(
                                    sc_vec.template select<12, 1>(b * 12), sc, mn);

                                simd<float, 32> w0, w1, w2, w3, w4, w5, w6, w7;
                                q4k_block_decode_bf16in_sc(
                                    sc, mn, qs_a, qs_b, d_f[b], dmin_f[b],
                                    w0, w1, w2, w3, w4, w5, w6, w7);
                                q4k_block_accum_decoded(
                                    w0, w1, w2, w3, w4, w5, w6, w7,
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

} // namespace

// Public FFI: Q4_K SOA bf16-in -> f32-out, m=1 (seq=1) batched-metadata
// candidate. Mirrors `laiath_esimd_dequant_matvec_q4_k_soa_bf16in`'s band
// dispatch/error-code convention exactly (same ncols bands/gates).
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_q4_k_soa_bf16in_batched_meta(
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
            submit_q4_k_soa_bf16in_batched_meta<4, 512, 4>(queue, d, dmin, sc, qs, input, output, nrows, ncols);
        } else if (ncols >= 1024 && (ncols % 1024) == 0) {
            submit_q4_k_soa_bf16in_batched_meta<4, 512, 2>(queue, d, dmin, sc, qs, input, output, nrows, ncols);
        } else if (ncols >= 512 && (ncols % 512) == 0) {
            submit_q4_k_soa_bf16in_batched_meta<4, 512, 1>(queue, d, dmin, sc, qs, input, output, nrows, ncols);
        } else if (ncols >= 256 && (ncols % 256) == 0) {
            submit_q4_k_soa_bf16in_batched_meta<4, 256, 1>(queue, d, dmin, sc, qs, input, output, nrows, ncols);
        } else {
            std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16in_batched_meta: unsupported ncols=%d\n", ncols);
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16in_batched_meta error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16in_batched_meta error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4_k_soa_bf16in_batched_meta unknown foreign exception\n");
        return -3;
    }
}
