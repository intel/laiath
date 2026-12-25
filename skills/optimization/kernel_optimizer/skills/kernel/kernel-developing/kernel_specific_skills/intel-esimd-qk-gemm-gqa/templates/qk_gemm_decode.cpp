// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qk_gemm_decode.cpp
// GQA Decode QK GEMM: scalar decode with K-reuse in registers
// Each thread: 1 K block × GQA_SIZE Q vectors → GQA_SIZE scores via scatter
//
// Compile:
//   icpx -fsycl -O3 qk_gemm_decode.cpp -o qk_gemm_decode

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

template<int HEAD_DIM, int GQA_SIZE, int KERNEL_STRIDE>
sycl::event qk_gemm_decode(
    sycl::queue&       q,
    const sycl::half*  query,        // [bsz, NUM_HEADS, seq_len, HEAD_DIM]
    const sycl::half*  key_pooled,   // [bsz, NUM_KV_HEADS, num_blocks, HEAD_DIM]
    sycl::half*        block_scores, // [bsz, NUM_KV_HEADS, seq_len, num_blocks]
    int bsz, int num_kv_heads, int seq_len, int num_blocks,
    float scale_val, bool causal, int cache_len)
{
    const int ts = (int)q.get_device()
                        .get_info<sycl::info::device::max_compute_units>() * 8;

    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<class QKDecodeKernel>(
            sycl::range<1>((size_t)ts),
            [=](sycl::id<1> tid_id) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;

                const int tid        = (int)tid_id[0];
                const int total_work = bsz * num_kv_heads * seq_len * num_blocks;

                for (int work_idx = tid; work_idx < total_work; work_idx += ts) {
                    const int blk_idx  = work_idx % num_blocks;
                    const int seq_idx  = (work_idx / num_blocks) % seq_len;
                    const int kv_head  = (work_idx / (num_blocks * seq_len)) % num_kv_heads;
                    const int batch    = work_idx / (num_blocks * seq_len * num_kv_heads);

                    const int boundary = causal
                        ? (cache_len + seq_idx) / KERNEL_STRIDE
                        : num_blocks - 1;
                    if (blk_idx > boundary) {
                        simd<sycl::half, GQA_SIZE> zeros(0.f);
                        const size_t base_hs =
                            (size_t)batch * num_kv_heads * seq_len + kv_head * seq_len + seq_idx;
                        const simd<uint32_t, GQA_SIZE> out_offsets(
                            0, (uint32_t)(seq_len * num_blocks * sizeof(sycl::half)));
                        scatter<sycl::half, GQA_SIZE>(
                            block_scores + base_hs * num_blocks + blk_idx,
                            out_offsets, zeros);
                        continue;
                    }

                    const size_t k_base =
                        ((size_t)batch * num_kv_heads + kv_head) * num_blocks + blk_idx;
                    simd<sycl::half, HEAD_DIM> k_scaled =
                        block_load<sycl::half, HEAD_DIM>(
                            key_pooled + k_base * HEAD_DIM)
                        * sycl::half(scale_val);

                    const size_t base_hs =
                        (size_t)batch * num_kv_heads * seq_len + kv_head * seq_len + seq_idx;
                    const size_t q_base = base_hs * (size_t)GQA_SIZE * HEAD_DIM;

                    // Separate load and compute loops
                    simd<sycl::half, HEAD_DIM> q_vecs[GQA_SIZE];
                    for (int i = 0; i < GQA_SIZE; i++)
                        q_vecs[i] = block_load<sycl::half, HEAD_DIM>(
                            query + q_base + (size_t)i * HEAD_DIM);

                    simd<sycl::half, GQA_SIZE> scores_out;
                    for (int i = 0; i < GQA_SIZE; i++)
                        scores_out[i] = sycl::ext::intel::esimd::detail::sum<
                            sycl::half, sycl::half, HEAD_DIM>(q_vecs[i] * k_scaled);

                    const simd<uint32_t, GQA_SIZE> out_offsets(
                        0, (uint32_t)(seq_len * num_blocks * sizeof(sycl::half)));
                    scatter<sycl::half, GQA_SIZE>(
                        block_scores + base_hs * num_blocks + blk_idx,
                        out_offsets, scores_out);
                }
            });
    });
}
