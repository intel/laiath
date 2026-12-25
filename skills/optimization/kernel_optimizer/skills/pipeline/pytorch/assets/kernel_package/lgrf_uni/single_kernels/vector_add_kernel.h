// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Non-doubleGRF kernel: Simple element-wise vector addition
// This is a standard GRF kernel that doesn't need extra register space.
//
// Usage: C[i] = A[i] + B[i] for i in 0..N-1
// Each work-item processes 32 elements at a time.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

using namespace sycl::ext::intel::esimd;

inline void run_vector_add(sycl::queue& q, const float* a, const float* b,
                           float* c, int N) {
    constexpr int SIMD = 32;
    int num_chunks = (N + SIMD - 1) / SIMD;

    q.parallel_for(sycl::nd_range<1>({static_cast<size_t>(num_chunks * 16)},
                                     {16}),
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            int gid = item.get_global_id(0);
            int chunk_start = gid * SIMD;
            if (chunk_start >= N) return;

            int valid = (SIMD < (N - chunk_start)) ? SIMD : (N - chunk_start);
            simd<float, SIMD> va = block_load<float, SIMD>(a + chunk_start);
            simd<float, SIMD> vb = block_load<float, SIMD>(b + chunk_start);
            simd<float, SIMD> vc = va + vb;
            block_store(c + chunk_start, vc);
        }).wait();
}
