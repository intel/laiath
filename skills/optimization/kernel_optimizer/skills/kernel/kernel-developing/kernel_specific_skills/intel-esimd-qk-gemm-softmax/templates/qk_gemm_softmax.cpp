// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qk_gemm_softmax.cpp
// Standard attention QK GEMM + vectorized online softmax
// softmax(Q × K^T / sqrt(d)) for full sequence (seq > 1 tokens)
//
// Compile:
//   icpx -fsycl -O3 qk_gemm_softmax.cpp -o qk_gemm_softmax

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd.hpp>
using sycl::half;

template <int NUM_HEADS, int NUM_KV_HEADS, int HEAD_DIM>
struct QKGemmSoftmaxKernel;

template <int NUM_HEADS, int NUM_KV_HEADS, int HEAD_DIM>
sycl::event qk_gemm_softmax(
    sycl::queue& q,
    const half*  pooled_query_state,  // [bsz, NUM_HEADS,    seq_q,     HEAD_DIM]
    const half*  pooled_key_state,    // [bsz, NUM_KV_HEADS, kv_blocks, HEAD_DIM]
    half*        qk_scores,           // [bsz, NUM_HEADS,    seq_q,     kv_blocks]
    int bsz, int seq_q, int kv_blocks)
{
    constexpr int M  = 8;
    constexpr int K  = 16;
    constexpr int N  = 16;
    constexpr int KS = HEAD_DIM / K;

    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<QKGemmSoftmaxKernel<NUM_HEADS, NUM_KV_HEADS, HEAD_DIM>>(
            sycl::range<3>((size_t)bsz, (size_t)NUM_HEADS, (size_t)(seq_q / M)),
            [=](sycl::id<3> idx) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                using namespace sycl::ext::intel::experimental::esimd;
                namespace xmx = sycl::ext::intel::esimd::xmx;

                const int b      = (int)idx[0];
                const int head   = (int)idx[1];
                const int sq_grp = (int)idx[2];
                const int kv_head = head * NUM_KV_HEADS / NUM_HEADS;

                // Q surface
                const half* q_head =
                    pooled_query_state
                    + ((size_t)b * NUM_HEADS + head) * seq_q * HEAD_DIM;
                const uint32_t q_pitch = (uint32_t)(HEAD_DIM * sizeof(half));
                config_2d_mem_access<half, K, M, 1> q_payload(
                    q_head, q_pitch-1u, (uint32_t)(seq_q-1), q_pitch-1u, 0, 0);

                // Hoist Q loads — fixed across all kv_blocks iterations
                q_payload.set_y((uint32_t)(sq_grp * M));
                simd<half, M * K> q_tiles[KS];
                #pragma unroll
                for (int kt = 0; kt < KS; kt++) {
                    q_payload.set_x((uint32_t)(kt * K));
                    q_tiles[kt] = lsc_load_2d<half, K, M, 1, false, false,
                        cache_hint::streaming, cache_hint::uncached>(q_payload);
                }

                // K surface: VNNI transposed load
                const uint32_t* k_head = reinterpret_cast<const uint32_t*>(
                    pooled_key_state
                    + ((size_t)b * NUM_KV_HEADS + kv_head) * kv_blocks * HEAD_DIM);
                const uint32_t k_pitch = (uint32_t)(HEAD_DIM * sizeof(half));
                config_2d_mem_access<uint32_t, K/2, N, 1> k_payload(
                    k_head, k_pitch-1u, (uint32_t)(kv_blocks-1), k_pitch-1u, 0, 0);

                // Pass 1: vectorized online softmax
                simd<half,  M> max_f(half(-65504.f));
                simd<float, M> sum_f(0.f);

                for (int bs = 0; bs < kv_blocks; bs += N) {
                    simd<half, M * N> o(0.f);
                    k_payload.set_y(bs);
                    #pragma unroll
                    for (int kt = 0; kt < KS; kt++) {
                        k_payload.set_x((uint32_t)(kt * (K / 2)));
                        auto k_u32  = lsc_load_2d<uint32_t, K/2, N, 1,
                            true, false,
                            cache_hint::cached, cache_hint::cached>(k_payload);
                        auto k_tile = k_u32.template bit_cast_view<half>().read();
                        o = xmx::dpas<8, M, half, half, half, half>(o, k_tile, q_tiles[kt]);
                    }

                    simd<half, M> blk_max;
                    #pragma unroll
                    for (int m = 0; m < M; m++)
                        blk_max[m] = hmax<half>(o.template select<N,1>(m*N).read());

                    simd<half, M> new_max = max(max_f, blk_max);

                    simd<half, M> blk_sum;
                    #pragma unroll
                    for (int m = 0; m < M; m++)
                        blk_sum[m] = sycl::ext::intel::esimd::detail::sum<half, half, N>(
                            exp(o.template select<N,1>(m*N).read()
                                - static_cast<half>(new_max[m])));

                    sum_f = sum_f * convert<float>(exp(max_f - new_max))
                          + convert<float>(blk_sum);
                    max_f = new_max;
                }

                // Pass 2: recompute + normalize + store via lsc_store_2d
                const uint32_t sc_pitch = (uint32_t)(kv_blocks * sizeof(half));
                config_2d_mem_access<half, N, M, 1> out_payload(
                    qk_scores + ((size_t)b * NUM_HEADS + head) * (size_t)seq_q * kv_blocks,
                    sc_pitch - 1u,
                    (uint32_t)(seq_q - 1),
                    sc_pitch - 1u,
                    0, (uint32_t)(sq_grp * M));

                for (int bs = 0; bs < kv_blocks; bs += N) {
                    simd<half, M * N> o(0.f);
                    k_payload.set_y(bs);
                    #pragma unroll
                    for (int kt = 0; kt < KS; kt++) {
                        k_payload.set_x((uint32_t)(kt * (K / 2)));
                        auto k_u32  = lsc_load_2d<uint32_t, K/2, N, 1,
                            true, false,
                            cache_hint::cached, cache_hint::cached>(k_payload);
                        auto k_tile = k_u32.template bit_cast_view<half>().read();
                        o = xmx::dpas<8, M, half, half, half, half>(o, k_tile, q_tiles[kt]);
                    }

                    // Build M×N tile row-major, store as one lsc_store_block2d.ugm
                    simd<half, M * N> out_tile;
                    #pragma unroll
                    for (int m = 0; m < M; m++)
                        out_tile.template select<N, 1>(m * N) =
                            exp(o.template select<N, 1>(m * N).read()
                                - static_cast<half>(max_f[m]))
                            * half(1.f / sum_f[m]);
                    out_payload.set_x((uint32_t)bs);
                    lsc_store_2d(out_payload, out_tile);
                }
            });
    });
}
