// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qkv_gemm.cpp
// QKV GEMM: O[seq_len, HEAD_DIM] = Q[seq_len, HEAD_DIM] @ KV[HEAD_DIM, HEAD_DIM] per head
// M=8 row tiling; KV stays hot in GPU L3 cache (no SLM needed)
//
// Compile:
//   icpx -fsycl -O3 qkv_gemm.cpp -o qkv_gemm

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
using sycl::half;

template <int NUM_HEADS, int HEAD_DIM>
struct QKVGemmKernel {};

template <int NUM_HEADS, int HEAD_DIM>
sycl::event qkv_gemm(
    sycl::queue&  q,
    const half*   q_states,   // [bsz, NUM_HEADS, seq_len, HEAD_DIM]
    const half*   kv_states,  // [bsz, NUM_HEADS, HEAD_DIM, HEAD_DIM]
    half*         o_states,   // [bsz, NUM_HEADS, seq_len, HEAD_DIM]
    int bsz, int seq_len)
{
    constexpr int M = 8;  // q rows per work item; seq_len must be multiple of M

    sycl::nd_range<3> nd_rng(
        sycl::range<3>((size_t)bsz, (size_t)NUM_HEADS, (size_t)(seq_len / M)),
        sycl::range<3>(1, 1, 1));

    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<QKVGemmKernel<NUM_HEADS, HEAD_DIM>>(nd_rng,
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;

                const int b      = (int)item.get_global_id(0);
                const int h      = (int)item.get_global_id(1);
                const int t_base = (int)item.get_global_id(2) * M;

                const half* Q_bh  = q_states  + (size_t)(b * NUM_HEADS + h) * seq_len * HEAD_DIM;
                const half* KV_bh = kv_states + (size_t)(b * NUM_HEADS + h) * HEAD_DIM * HEAD_DIM;
                half*       O_bh  = o_states  + (size_t)(b * NUM_HEADS + h) * seq_len * HEAD_DIM;

                // ── 1. Load M q rows ──────────────────────────────────────────────
                simd<half, HEAD_DIM> q_vecs[M];
                #pragma unroll
                for (int m = 0; m < M; m++)
                    q_vecs[m] = block_load<half, HEAD_DIM>(
                        Q_bh + (size_t)(t_base + m) * HEAD_DIM);

                // ── 2. Compute matmul: acc[m] = q_vecs[m] @ KV ───────────────────
                simd<half, HEAD_DIM> acc[M];
                #pragma unroll
                for (int m = 0; m < M; m++) acc[m] = half(0);

                // Read each KV row from global (L3-cached); reuse across all M acc rows.
                #pragma unroll
                for (int i = 0; i < HEAD_DIM; i++) {
                    simd<half, HEAD_DIM> kv_row = block_load<half, HEAD_DIM>(
                        KV_bh + (size_t)i * HEAD_DIM);
                    #pragma unroll
                    for (int m = 0; m < M; m++) {
                        half q_val = q_vecs[m][i];
                        acc[m] += q_val * kv_row;
                    }
                }

                // ── 3. Write M output rows ────────────────────────────────────────
                #pragma unroll
                for (int m = 0; m < M; m++)
                    block_store<half, HEAD_DIM>(
                        O_bh + (size_t)(t_base + m) * HEAD_DIM, acc[m]);
            });
    });
}

// Invocation
// qkv_gemm<NUM_HEADS, HEAD_DIM>(q, q_states, kv_states, o_states, bsz, seq_len);
