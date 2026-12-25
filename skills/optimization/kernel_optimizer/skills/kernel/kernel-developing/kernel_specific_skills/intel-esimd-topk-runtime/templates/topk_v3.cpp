// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
using sycl::half;

template <int NUM_HEADS>
struct TopKV3Kernel {};

template <int NUM_HEADS>
sycl::event topk_v3(
    sycl::queue& q,
    const half*  qk_scores,  // [bsz, NUM_HEADS, q_blocks, kv_blocks] — read only
    half*        out_vals,   // [bsz, NUM_HEADS, q_blocks, top_k] fp16
    int*         out_idx,    // [bsz, NUM_HEADS, q_blocks, top_k] int32
    int bsz, int q_blocks, int kv_blocks, int top_k)
{
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<TopKV3Kernel<NUM_HEADS>>(
            sycl::range<3>(bsz, NUM_HEADS, q_blocks),
            [=](sycl::id<3> idx) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                using namespace sycl::ext::intel::experimental::esimd;

                constexpr int CS = 32;  // chunk size: heap ops + input scan

                const int b  = (int)idx[0];
                const int h  = (int)idx[1];
                const int qb = (int)idx[2];

                const size_t row_off =
                    ((size_t)b * NUM_HEADS + h) * q_blocks * kv_blocks
                    + (size_t)qb * kv_blocks;
                const size_t out_off =
                    ((size_t)b * NUM_HEADS + h) * q_blocks * top_k
                    + (size_t)qb * top_k;

                const half* row = qk_scores + row_off;
                half* hv = out_vals + out_off;  // heap values (global memory)
                int*  hi = out_idx  + out_off;  // heap indices (global memory)

                const int h_full = top_k / CS;

                // ── Phase 1: seed heap + compute heap_min ──
                simd<half, CS> heap_min_v(65504.f);
                for (int ci = 0; ci < h_full; ci++) {
                    simd<half, CS> chunk =
                        block_load<half, CS>(row + ci * CS, properties{alignment<2>});
                    block_store<half, CS>(hv + ci * CS, chunk, properties{alignment<2>});
                    block_store<int,  CS>(hi + ci * CS, simd<int, CS>(ci * CS, 1));
                    heap_min_v = min(heap_min_v, chunk);
                }
                half heap_min = hmin<half>(heap_min_v);
                // scalar tail (top_k % CS elements)
                for (int i = h_full * CS; i < top_k; i++) {
                    half v = row[i]; hv[i] = v; hi[i] = i;
                    heap_min = std::min(heap_min, v);
                }

                // ── heap_replace: single-pass find-min + replace + recompute ──
                auto heap_replace = [&](half v_new, int idx_new)
                    [[intel::sycl_explicit_simd]] {
                    int pos = -1;
                    simd<half, CS> new_min_v(65504.f);
                    for (int ci = 0; ci < h_full; ci++) {
                        simd<half, CS> chunk =
                            block_load<half, CS>(hv + ci * CS, properties{alignment<2>});
                        if (pos == -1) {
                            uint32_t m = pack_mask(chunk == heap_min);
                            if (m != 0) {
                                int lp    = (int)fbl(m);
                                pos       = ci * CS + lp;
                                chunk[lp] = v_new;  // virtual replace for min recompute
                            }
                        }
                        new_min_v = min(new_min_v, chunk);
                    }
                    half new_min = hmin<half>(new_min_v);
                    // scalar tail
                    for (int j = h_full * CS; j < top_k; j++) {
                        half hj = hv[j];
                        if (pos == -1 && hj == heap_min) { pos = j; hj = v_new; }
                        new_min = std::min(new_min, hj);
                    }
                    hv[pos]  = v_new;
                    hi[pos]  = idx_new;
                    heap_min = new_min;
                };

                // ── Phase 2: stream remaining elements ──
                int i = top_k;
                while (i + CS <= kv_blocks) {
                    simd<half, CS> chunk =
                        block_load<half, CS>(row + i, properties{alignment<2>});
                    #pragma unroll
                    for (int j = 0; j < CS; j++) {
                        half v = chunk[j];
                        if (v > heap_min) heap_replace(v, i + j);
                    }
                    i += CS;
                }
                for (; i < kv_blocks; i++) {
                    half v = row[i];
                    if (v > heap_min) heap_replace(v, i);
                }
            });
    });
}
