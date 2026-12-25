// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once
// doubleGRF kernel: Fused multiply-add with reduction
// Computes: result = sum(A[i] * B[i] + C[i]) for i in 0..N-1

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <algorithm>

using namespace sycl::ext::intel::esimd;

inline int my_min_int(int a, int b) { return a < b ? a : b; }

inline void run_fma_reduce(sycl::queue& q, const float* a, const float* b,
                           const float* c, float* result, int N) {
    constexpr int CHUNK = 512;
    constexpr int SIMD = 64;
    int num_groups = (N + CHUNK - 1) / CHUNK;

    float* partial = sycl::malloc_device<float>(num_groups, q);

    q.parallel_for(
        sycl::nd_range<1>({static_cast<size_t>(num_groups * 16)}, {16}),
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            int gid = item.get_group(0);
            int tid = item.get_local_id(0);
            int base = gid * CHUNK;
            int remaining = N - base;

            if (remaining <= 0) return;

            float local_sum = 0.0f;
            int chunks = (CHUNK < remaining) ? CHUNK : remaining;

            for (int offset = tid * SIMD; offset < chunks; offset += 16 * SIMD) {
                int valid_count = (SIMD < (chunks - offset)) ? SIMD : (chunks - offset);
                int global_offset = base + offset;

                simd<float, SIMD> va =
                    block_load<float, SIMD>(a + global_offset);
                simd<float, SIMD> vb =
                    block_load<float, SIMD>(b + global_offset);
                simd<float, SIMD> vc =
                    block_load<float, SIMD>(c + global_offset);

                simd<float, SIMD> vfma = va * vb + vc;
                local_sum += reduce<float>(vfma, std::plus<>());
            }

            if (tid == 0) {
                partial[gid] = local_sum;
            }
        }).wait();

    float final_result = 0.0f;
    for (int i = 0; i < num_groups; i++) {
        float val;
        q.memcpy(&val, partial + i, sizeof(float)).wait();
        final_result += val;
    }
    sycl::free(partial, q);
    q.memcpy(result, &final_result, sizeof(float)).wait();
}
