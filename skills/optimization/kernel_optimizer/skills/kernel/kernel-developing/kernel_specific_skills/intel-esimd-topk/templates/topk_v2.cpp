// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
using sycl::half;

template <int TOP_K, int INPUT_DIM>
struct TopKV2Kernel {};

template <int TOP_K, int INPUT_DIM>
sycl::event topk_v2(
    sycl::queue& q,
    const half*  input,    // [num_rows, INPUT_DIM] fp16
    half*        out_vals, // [num_rows, TOP_K] fp16
    int*         out_idx,  // [num_rows, TOP_K] int32
    int          num_rows)
{
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<TopKV2Kernel<TOP_K, INPUT_DIM>>(
            sycl::range<1>(num_rows),
            [=](sycl::id<1> item_id) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                using namespace sycl::ext::intel::experimental::esimd;

                const int row = (int)item_id[0];

                // Load row
                simd<half, INPUT_DIM> data =
                    block_load<half, INPUT_DIM>(input + row * INPUT_DIM,
                                                properties{alignment<2>});

                // Seed heap with first TOP_K elements
                const simd<int, TOP_K> iota(0, 1);
                simd<half, TOP_K> heap;
                simd<int,  TOP_K> hidx;
                #pragma unroll
                for (int i = 0; i < TOP_K; i++) { heap[i] = data[i]; hidx[i] = i; }

                // Stream remaining elements
                #pragma unroll
                for (int i = TOP_K; i < INPUT_DIM; i++) {
                    half v  = data[i];
                    half mn = hmin<half>(heap);
                    if (v > mn) {
                        int pos = (int)fbl(pack_mask(heap == mn));
                        simd_mask<TOP_K> m = (iota == pos);
                        heap.merge(simd<half, TOP_K>(v), m);
                        hidx.merge(simd<int,  TOP_K>(i), m);
                    }
                }

                // Store
                const int ob = row * TOP_K;
                block_store<half, TOP_K>(out_vals + ob, heap, properties{alignment<2>});
                block_store<int,  TOP_K>(out_idx  + ob, hidx);
            });
    });
}
