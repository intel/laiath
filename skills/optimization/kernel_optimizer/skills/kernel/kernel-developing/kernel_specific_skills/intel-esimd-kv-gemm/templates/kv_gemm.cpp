// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// kv_gemm.cpp
// KV GEMM: O[HEAD_DIM, HEAD_DIM] = K^T[HEAD_DIM, kv_len] @ V[kv_len, HEAD_DIM] per head
//
// Compile:
//   icpx -fsycl -O3 kv_gemm.cpp -o kv_gemm

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
using sycl::half;

template <int NUM_HEADS, int HEAD_DIM, int VS = 16>
struct KVGemmKernel;

template <int NUM_HEADS, int HEAD_DIM, int VS = 16>
sycl::event kv_gemm(
    sycl::queue& q,
    const half*  K,    // [bsz, NUM_HEADS, kv_len, HEAD_DIM]
    const half*  V,    // [bsz, NUM_HEADS, kv_len, HEAD_DIM]
    half*        O,    // [bsz, NUM_HEADS, HEAD_DIM, HEAD_DIM]
    int bsz, int kv_len)
{
    constexpr int M         = 8;
    constexpr int GS        = HEAD_DIM / M;
    static_assert(VS % GS == 0, "VS must be divisible by GS");

    constexpr int V_ROWS    = VS / GS;
    constexpr int K_SLM_OFF = 0;
    constexpr int V_SLM_OFF = VS * HEAD_DIM * (int)sizeof(half);
    constexpr int SLM_SIZE  = 2 * VS * HEAD_DIM * (int)sizeof(half);

    sycl::nd_range<3> nd_rng(
        sycl::range<3>((size_t)bsz, (size_t)NUM_HEADS, (size_t)GS),
        sycl::range<3>(1, 1, (size_t)GS));

    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<KVGemmKernel<NUM_HEADS, HEAD_DIM, VS>>(nd_rng,
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;

                const int b      = (int)item.get_global_id(0);
                const int h      = (int)item.get_global_id(1);
                const int lid    = (int)item.get_local_id(2);
                const int i_base = lid * M;

                const half* K_bh = K + (size_t)(b * NUM_HEADS + h) * kv_len * HEAD_DIM;
                const half* V_bh = V + (size_t)(b * NUM_HEADS + h) * kv_len * HEAD_DIM;
                half*       O_bh = O + (size_t)(b * NUM_HEADS + h) * HEAD_DIM * HEAD_DIM;

                slm_init<SLM_SIZE>();

                // Two-level FP16 accumulation:
                //   sub_acc — resets each VS-tile (≤VS=16 terms per accumulator)
                //   acc     — accumulates flushed sub_acc (kv_len/VS terms total)
                simd<half, HEAD_DIM> acc[M];
                #pragma unroll
                for (int ii = 0; ii < M; ii++) acc[ii] = half(0);

                const int row_base = lid * V_ROWS;

                for (int t = 0; t < kv_len; t += VS) {
                    // K → SLM lower half, V → SLM upper half
                    #pragma unroll
                    for (int rr = 0; rr < V_ROWS; rr++) {
                        simd<half, HEAD_DIM> k_row = block_load<half, HEAD_DIM>(
                            K_bh + (size_t)(t + row_base + rr) * HEAD_DIM);
                        slm_block_store<half, HEAD_DIM>(
                            K_SLM_OFF + (row_base + rr) * HEAD_DIM * (int)sizeof(half), k_row);
                    }
                    #pragma unroll
                    for (int rr = 0; rr < V_ROWS; rr++) {
                        simd<half, HEAD_DIM> v_row = block_load<half, HEAD_DIM>(
                            V_bh + (size_t)(t + row_base + rr) * HEAD_DIM);
                        slm_block_store<half, HEAD_DIM>(
                            V_SLM_OFF + (row_base + rr) * HEAD_DIM * (int)sizeof(half), v_row);
                    }
                    barrier();

                    simd<half, HEAD_DIM> sub_acc[M];
                    #pragma unroll
                    for (int ii = 0; ii < M; ii++) sub_acc[ii] = half(0);

                    #pragma unroll
                    for (int tt = 0; tt < VS; tt++) {
                        simd<half, M>        k_slice = slm_block_load<half, M>(
                            K_SLM_OFF + (tt * HEAD_DIM + i_base) * (int)sizeof(half));
                        simd<half, HEAD_DIM> v_row   = slm_block_load<half, HEAD_DIM>(
                            V_SLM_OFF + tt * HEAD_DIM * (int)sizeof(half));
                        #pragma unroll
                        for (int ii = 0; ii < M; ii++) {
                            half k_val = k_slice[ii];
                            sub_acc[ii] += k_val * v_row;
                        }
                    }
                    #pragma unroll
                    for (int ii = 0; ii < M; ii++) acc[ii] += sub_acc[ii];
                    barrier();
                }

                #pragma unroll
                for (int ii = 0; ii < M; ii++)
                    block_store<half, HEAD_DIM>(
                        O_bh + (size_t)(i_base + ii) * HEAD_DIM, acc[ii]);
            });
    });
}

// Invocation (VS=16 optimal for HEAD_DIM=128)
// kv_gemm<NUM_HEADS, HEAD_DIM, /*VS=*/16>(q, K, V, O, bsz, kv_len);
