// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// decode_sdp_sparse.h
// Sparse decode SDP for GQA (q_len=1).
//
// flashAttnMha128GQAdecodeSparse:
//   Like flashAttnMha128GQAdecode but reads only a fixed set of kv_blocks
//   specified by a sparse mask instead of all kv_len tokens.
//
// Mask layout: [headKv, num_sparse_blocks]  uint32_t
//   mask[kv_head * num_sparse_blocks + i] = kv_block_id
//   Each kv_block_id refers to sp_blk_size consecutive tokens in the KV cache.
//
// Corresponds to prefill mask shape [headKv, q_len=1, 64] → [headKv, 64] for decode.
//
// KV layout (non-paged): [kv_len, headKv, HD]  fp16  (random access via mask)
// Intermediate:  [chunk_num, headQ, HD]  fp32   where chunk_num = num_sparse_blocks / sp_blk_num_per_t
// Final output:  [headQ, HD]  fp16
//
// flashAttnMha128GQADecodeReduce is reused from decode_sdp_gqa.h (chunk_num = num_sparse_blocks / sp_blk_num_per_t).

#pragma once
#include "decode_sdp_gqa.h"   // reuse flashAttnMha128GQADecodeReduce

// ---------------------------------------------------------------------------
// Sparse decode kernel
// ---------------------------------------------------------------------------
template<uint32_t HD, uint32_t headQ, uint32_t headKv,
         uint32_t Q_HEAD_PER_T, uint32_t sp_blk_size,
         uint32_t num_sparse_blocks, uint32_t chunk_size>
void flashAttnMha128GQAdecodeSparse(
    fp16*     qState,      // [headQ, HD]
    fp16*     kState,      // [kv_len, headKv, HD]
    fp16*     vState,      // [kv_len, headKv, HD]
    uint32_t* mask,        // [headKv, num_sparse_blocks] kv_block indices
    fp32*     out,         // [chunk_num, headQ, HD]  partial output
    fp32*     out_lse,     // [chunk_num, headQ]
    fp32*     out_max,     // [chunk_num, headQ]
    fp32      attscale,
    uint32_t  kv_len,      // actual KV length (may not be multiple of sp_blk_size)
    sycl::queue& dpcpp_queue)
{
    constexpr int q_head_num_per_kv_head = headQ / headKv;
    constexpr int head_groups_per_g      = q_head_num_per_kv_head / Q_HEAD_PER_T;
    constexpr int sp_blk_num_per_t       = chunk_size / sp_blk_size;
    constexpr int chunk_num              = num_sparse_blocks / sp_blk_num_per_t;
    static_assert(chunk_size % sp_blk_size == 0,
                  "chunk_size must be a multiple of sp_blk_size");
    static_assert(num_sparse_blocks % sp_blk_num_per_t == 0,
                  "num_sparse_blocks must be divisible by chunk_size/sp_blk_size");

    // GlobalRange: dim1 = num_sparse_blocks (= chunk_num * sp_blk_num_per_t)
    //             dim2 = headKv * head_groups_per_g
    sycl::range<3> GlobalRange(1,
                               (size_t)(chunk_num * sp_blk_num_per_t),
                               (size_t)(headKv * head_groups_per_g));
    sycl::range<3> LocalRange(1, (size_t)sp_blk_num_per_t, (size_t)head_groups_per_g);

    dpcpp_queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<3>(GlobalRange, LocalRange),
            [=](sycl::nd_item<3> ndi) SYCL_ESIMD_KERNEL {

            // SLM layout (identical to dense kernel):
            //   [0,              slm_reduce_size): output accumulators [hg, sp, Q_HEAD_PER_T, HD] fp32
            //   [slm_reduce_size, +slm_max_size) : per-block max        [hg, sp, Q_HEAD_PER_T]    fp32
            //   [+slm_max_size,  +slm_lse_size) : per-block lse         [hg, sp, Q_HEAD_PER_T]    fp32
            constexpr int slm_reduce_size = head_groups_per_g * sp_blk_num_per_t * Q_HEAD_PER_T * HD * (int)sizeof(fp32);
            constexpr int slm_max_size    = head_groups_per_g * sp_blk_num_per_t * Q_HEAD_PER_T * (int)sizeof(fp32);
            constexpr int slm_lse_size    = head_groups_per_g * sp_blk_num_per_t * Q_HEAD_PER_T * (int)sizeof(fp32);
            slm_init(slm_reduce_size + slm_max_size + slm_lse_size);

            int chunk_idx      = ndi.get_group(1);
            int kv_head_idx    = ndi.get_group(2);
            int sp_blk_idx     = ndi.get_local_id(1);
            int head_group_idx = ndi.get_local_id(2);
            int q_head_idx     = kv_head_idx * q_head_num_per_kv_head + head_group_idx * Q_HEAD_PER_T;

            // Sparse: look up which kv_block this thread processes
            // sparse_slot = global index into num_sparse_blocks for this workgroup + local sp_blk_idx
            int sparse_slot = chunk_idx * sp_blk_num_per_t + sp_blk_idx;
            simd<uint32_t, 1> kv_blk_v =
                block_load<uint32_t, 1>(mask + kv_head_idx * num_sparse_blocks + sparse_slot);
            uint32_t kv_block_id = kv_blk_v[0];
            // Byte offset to the first token of this kv_block in K/V
            uint32_t kvRealOffset = kv_block_id * sp_blk_size * headKv * HD + kv_head_idx * HD;

            // Read Q (same as dense)
            simd<fp16, Q_HEAD_PER_T * HD> qIn =
                block_load<fp16, Q_HEAD_PER_T * HD>(qState + q_head_idx * HD);
            qIn = qIn * attscale;

            simd<fp32, Q_HEAD_PER_T>      maxKq          = FP32_MIN_DEC;
            simd<fp32, Q_HEAD_PER_T>      old_maxKq      = FP32_MIN_DEC;
            simd<fp32, Q_HEAD_PER_T>      max_correction = FP32_MIN_DEC;
            simd<fp32, Q_HEAD_PER_T>      lse            = 0;
            simd<fp32, Q_HEAD_PER_T * HD> output         = 0;

            // Compute valid tokens for this sparse block (handles partial last block when
            // kv_len is not a multiple of sp_blk_size — avoids OOB reads beyond kv_len)
            int valid_t = (int)sp_blk_size;
            {
                int tok_end = (int)kv_len - (int)(kv_block_id * sp_blk_size);
                if (tok_end < valid_t) valid_t = tok_end > 0 ? tok_end : 0;
            }

            // Flash-attention over valid tokens of this sparse kv_block
            for (int t = 0; t < valid_t; t++) {
                simd<fp16, HD> kIn = block_load<fp16, HD>(kState + kvRealOffset + t * headKv * HD);
                simd<fp16, HD> vIn = block_load<fp16, HD>(vState + kvRealOffset + t * headKv * HD);

                // QK dot product for Q_HEAD_PER_T heads sharing this kv_head
                simd<fp32, Q_HEAD_PER_T> kq_out;
                #pragma unroll
                for (int h = 0; h < Q_HEAD_PER_T; h++) {
                    kq_out[h] = sycl::ext::intel::esimd::detail::sum<fp32, fp16, HD>(
                        qIn.template select<HD, 1>(h * HD) * kIn);
                }

                // Online softmax update
                old_maxKq = maxKq;
                maxKq = __ESIMD_NS::max<fp32, Q_HEAD_PER_T, fp32>(kq_out, old_maxKq);
                kq_out = kq_out - maxKq;
                kq_out = __ESIMD_NS::exp2<fp32, Q_HEAD_PER_T, fp32>(
                    kq_out * sycl::ext::intel::esimd::detail::log2e);

                if (t >= 1) {
                    max_correction = old_maxKq - maxKq;
                    max_correction = __ESIMD_NS::exp2<fp32, Q_HEAD_PER_T, fp32>(
                        max_correction * sycl::ext::intel::esimd::detail::log2e);
                    #pragma unroll
                    for (int h = 0; h < Q_HEAD_PER_T; h++) {
                        output.template select<HD, 1>(h * HD) =
                            output.template select<HD, 1>(h * HD) * max_correction[h];
                    }
                    lse = lse * max_correction;
                }
                lse = lse + kq_out;

                // Weighted V accumulation
                #pragma unroll
                for (int h = 0; h < Q_HEAD_PER_T; h++) {
                    simd<fp32, HD> vIn2 = vIn.template select<HD, 1>(0) * kq_out[h];
                    output.template select<HD, 1>(h * HD) =
                        output.template select<HD, 1>(h * HD) + vIn2;
                }
            }

            // Store sp_blk result to SLM (indexed by sparse_slot within this workgroup)
            int idx_slm = head_group_idx * sp_blk_num_per_t + sp_blk_idx;
            slm_block_store<fp32, Q_HEAD_PER_T>(
                slm_reduce_size + idx_slm * Q_HEAD_PER_T * (int)sizeof(fp32), maxKq);
            slm_block_store<fp32, Q_HEAD_PER_T>(
                slm_reduce_size + slm_max_size + idx_slm * Q_HEAD_PER_T * (int)sizeof(fp32), lse);
            slm_block_store<fp32, Q_HEAD_PER_T * HD>(
                idx_slm * Q_HEAD_PER_T * HD * (int)sizeof(fp32), output);
            output = 0;

            barrier();

            // Intra-workgroup reduction: sp_blk_idx==0 reduces all sp_blk_num_per_t blocks
            if (sp_blk_idx == 0) {
                int slm_r_h_offset   = (head_group_idx * sp_blk_num_per_t) * Q_HEAD_PER_T * (int)sizeof(fp32);
                int slm_r_o_h_offset = (head_group_idx * sp_blk_num_per_t) * Q_HEAD_PER_T * HD * (int)sizeof(fp32);

                simd<fp32, Q_HEAD_PER_T> max_final = FP32_MIN_DEC;
                simd<fp32, Q_HEAD_PER_T> lse_final = 0;

                // Pass 1: global max across sp_blks in this chunk
                for (int c = 0; c < sp_blk_num_per_t; c++) {
                    simd<fp32, Q_HEAD_PER_T> cur_max = slm_block_load<fp32, Q_HEAD_PER_T>(
                        slm_reduce_size + slm_r_h_offset + c * Q_HEAD_PER_T * (int)sizeof(fp32));
                    max_final = max<fp32, Q_HEAD_PER_T, fp32>(cur_max, max_final);
                }

                // Pass 2: accumulate with max correction
                for (int c = 0; c < sp_blk_num_per_t; c++) {
                    simd<fp32, Q_HEAD_PER_T> cur_max = slm_block_load<fp32, Q_HEAD_PER_T>(
                        slm_reduce_size + slm_r_h_offset + c * Q_HEAD_PER_T * (int)sizeof(fp32));
                    simd<fp32, Q_HEAD_PER_T> cur_lse = slm_block_load<fp32, Q_HEAD_PER_T>(
                        slm_reduce_size + slm_max_size + slm_r_h_offset + c * Q_HEAD_PER_T * (int)sizeof(fp32));
                    simd<fp32, Q_HEAD_PER_T> correction =
                        pow<fp32, Q_HEAD_PER_T, fp32>(2.718f, cur_max - max_final);
                    lse_final = lse_final + cur_lse * correction;

                    #pragma unroll
                    for (int h = 0; h < Q_HEAD_PER_T; h++) {
                        simd<fp32, HD> cur_o = slm_block_load<fp32, HD>(
                            slm_r_o_h_offset + (c * Q_HEAD_PER_T + h) * HD * (int)sizeof(fp32));
                        output.template select<HD, 1>(h * HD) =
                            cur_o.template select<HD, 1>(0) * correction[h] +
                            output.template select<HD, 1>(h * HD);
                    }
                }

                // Write chunk result to global memory (indexed by chunk_idx in sparse space)
                #pragma unroll
                for (int h = 0; h < Q_HEAD_PER_T; h++) {
                    block_store<fp32, 1>(out_max + chunk_idx * headQ + (q_head_idx + h), max_final[h]);
                    block_store<fp32, 1>(out_lse + chunk_idx * headQ + (q_head_idx + h), lse_final[h]);
                }
                #pragma unroll
                for (int h = 0; h < Q_HEAD_PER_T; h++) {
                    block_store<fp32, HD>(out + chunk_idx * headQ * HD + (q_head_idx + h) * HD,
                        output.template select<HD, 1>(h * HD));
                }
            }
        });
    });
}
