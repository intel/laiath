// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qk_max_pooling_esimd.cpp
//
// Sliding-window max pooling over attention block scores.
//   Input : [bsz, NUM_KV_HEADS, seq_len, num_blocks]  fp16
//   Output: [bsz, NUM_KV_HEADS, seq_len, num_pooled]  fp16
//   Window: [i*PS-1 .. i*PS+PS], clamped to [0, num_blocks-1]
//   where PS = POOLING_STRIDE = BLOCK_SIZE / STRIDE
//
// Compile:
//   icpx -fsycl -O3 qk_max_pooling_esimd.cpp -o qk_pool

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

// ── Compile-time constants ────────────────────────────────────────────────────
constexpr int NUM_KV_HEADS   = 2;
constexpr int BLOCK_SIZE     = 64;
constexpr int STRIDE         = 16;
constexpr int POOLING_STRIDE = BLOCK_SIZE / STRIDE;  // 4
constexpr int WINDOW_SIZE    = POOLING_STRIDE + 2;   // 6
constexpr int BS             = 32;                   // gather batch size

// ── Kernel ────────────────────────────────────────────────────────────────────
sycl::event qk_max_pooling(
    sycl::queue&       q,
    const sycl::half*  block_scores,   // [bsz, NKV, seq_len, num_blocks] fp16
    sycl::half*        pooled_scores,  // [bsz, NKV, seq_len, num_pooled] fp16
    int bsz, int seq_len, int num_blocks, int num_pooled)
{
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<class QKMaxPool>(
            sycl::range<3>((size_t)bsz, NUM_KV_HEADS, (size_t)seq_len),
            [=](sycl::id<3> idx) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;

                const size_t input_base  =
                    ((idx[0] * NUM_KV_HEADS + idx[1]) * (size_t)seq_len + idx[2])
                    * (size_t)num_blocks;
                const size_t output_base =
                    ((idx[0] * NUM_KV_HEADS + idx[1]) * (size_t)seq_len + idx[2])
                    * (size_t)num_pooled;

                // Relative batch offsets (hoisted outside pool loop)
                // [0, POOLING_STRIDE, 2*POOLING_STRIDE, ..., 31*POOLING_STRIDE]
                const simd<int, BS> batch_rel = simd<int, BS>(0, 1) * POOLING_STRIDE;

                for (int pool_idx = 0; pool_idx < num_pooled; pool_idx += BS) {
                    simd<sycl::half, BS> max_elems(sycl::half(-65504.f));  // FP16 -inf

                    // Base window start for each of the 32 outputs; clamp lower bound
                    simd<int, BS> base_win =
                        max(pool_idx * POOLING_STRIDE + batch_rel - 1, 0);

                    // Slide window: gather one element per output per position
                    #pragma unroll
                    for (int w = 0; w < WINDOW_SIZE; w++) {
                        simd<int, BS> elem_idx = min(base_win + w, num_blocks - 1);
                        simd<sycl::half, BS> loaded = gather<sycl::half, BS>(
                            block_scores + input_base,
                            simd<uint32_t, BS>(elem_idx) * (uint32_t)sizeof(sycl::half));
                        max_elems = max(max_elems, loaded);
                    }

                    // Store results
                    const int n = std::min(BS, num_pooled - pool_idx);
                    if (n == BS) {
                        block_store<sycl::half, BS>(
                            pooled_scores + output_base + pool_idx, max_elems);
                    } else {
                        for (int i = 0; i < n; i++)
                            pooled_scores[output_base + pool_idx + i] = max_elems[i];
                    }
                }
            });
    });
}
