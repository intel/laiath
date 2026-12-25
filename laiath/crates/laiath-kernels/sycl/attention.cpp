// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// LAIATH GQA Attention SYCL kernel (naive, fused).
//
// One work-group (WARP_SIZE threads) per (q_head, query_position).
// Fused: Q*K^T → scale → causal mask → softmax → *V
//
// Layout:
//   Q:   [seq_q, n_q_heads, head_dim]
//   K:   [seq_k, n_kv_heads, head_dim]   (seq_k >= seq_q)
//   V:   [seq_k, n_kv_heads, head_dim]
//   dst: [seq_q, n_q_heads, head_dim]
//
// For prefill: seq_q == seq_k, q_start_pos == 0.
// For decode:  seq_q == 1,     seq_k == past_len+1, q_start_pos == past_len.

#include <sycl/sycl.hpp>
#include <cstdio>
#include <cmath>
#include "ffi.h"

extern sycl::queue& get_queue();

#define WARP_SIZE 16

// Max sequence length for local memory allocation.
// For longer sequences, we'd need a multi-pass approach.
#define MAX_SEQ_LEN 4096

// Optimized GQA attention: compute scores ONCE, cache softmax weights,
// then do weighted V sum. Uses local memory to store weights.
// One work-group per (query_position, query_head).
static void kernel_gqa_attention(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ dst,
    int seq_q,
    int seq_k,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float scale,
    int q_start_pos,
    const sycl::nd_item<1>& item,
    float* __restrict__ attn_weights)  // local memory [MAX_SEQ_LEN]
{
    const auto sg = item.get_sub_group();
    const int tid = sg.get_local_id()[0];
    const int gid = item.get_group(0);

    const int qi = gid / n_q_heads;
    const int qh = gid % n_q_heads;
    const int heads_per_kv = n_q_heads / n_kv_heads;
    const int kv_h = qh / heads_per_kv;

    const int abs_qi = q_start_pos + qi;
    const int attend_len = abs_qi + 1;

    const int q_off = (qi * n_q_heads + qh) * head_dim;

    // ---- Phase 1: Compute all scores Q·K, store to SLM ----
    // Split-dim: each thread handles head_dim/WARP_SIZE = 16 dims of dot product.
    // Warp-reduce for each ki position (all threads collaborate per dot product).
    const int dims_per_thread_qk = head_dim / WARP_SIZE; // 16
    const int d_start_qk = tid * dims_per_thread_qk;

    for (int ki = 0; ki < attend_len; ki++) {
        const int k_off = (ki * n_kv_heads + kv_h) * head_dim;
        float partial = 0.0f;
        #pragma unroll
        for (int d = d_start_qk; d < d_start_qk + dims_per_thread_qk; d++) {
            partial += q[q_off + d] * k[k_off + d];
        }
        // Warp reduce to get full dot product
        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            partial += sycl::permute_group_by_xor(sg, partial, offset);
        }
        if (tid == 0) {
            attn_weights[ki] = partial * scale;
        }
    }
    sycl::group_barrier(item.get_group());

    // ---- Phase 2: Online softmax (fused max + exp + sum + normalize) ----
    float max_score = -INFINITY;
    for (int ki = tid; ki < attend_len; ki += WARP_SIZE) {
        float s = attn_weights[ki];
        if (s > max_score) max_score = s;
    }
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        float other = sycl::permute_group_by_xor(sg, max_score, offset);
        if (other > max_score) max_score = other;
    }

    float local_sum = 0.0f;
    for (int ki = tid; ki < attend_len; ki += WARP_SIZE) {
        float e = sycl::exp(attn_weights[ki] - max_score);
        attn_weights[ki] = e;
        local_sum += e;
    }
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        local_sum += sycl::permute_group_by_xor(sg, local_sum, offset);
    }
    float inv_sum = 1.0f / local_sum;

    for (int ki = tid; ki < attend_len; ki += WARP_SIZE) {
        attn_weights[ki] *= inv_sum;
    }
    sycl::group_barrier(item.get_group());

    // ---- Phase 3: Weighted sum of V with register array accumulators ----
    // Each thread handles dims_per_thread consecutive output dims.
    // acc[] uses 32 slots max (covers head_dim up to 512 with WARP_SIZE=16).
    // Gemma 4 FA layers use head_dim=512 → dims_per_thread=32. Earlier
    // (head_dim ≤ 256) implementations used acc[16] which overflows on
    // the upper half — silent UB that corrupted Gemma 4 FA attention.
    const int dst_off = (qi * n_q_heads + qh) * head_dim;
    const int dims_per_thread = head_dim / WARP_SIZE;  // 4 for dim=64, 16 for dim=256, 32 for dim=512
    const int d_start = tid * dims_per_thread;

    float acc[32]; // max 32 slots (head_dim <= 512)
    for (int i = 0; i < dims_per_thread; i++) acc[i] = 0.0f;

    for (int ki = 0; ki < attend_len; ki++) {
        const float w = attn_weights[ki];
        const int v_off = (ki * n_kv_heads + kv_h) * head_dim + d_start;
        for (int i = 0; i < dims_per_thread; i++) {
            acc[i] += w * v[v_off + i];
        }
    }

    for (int i = 0; i < dims_per_thread; i++) {
        dst[dst_off + d_start + i] = acc[i];
    }
}

extern "C" LAIATH_API
int laiath_gqa_attention(
    const float* q, const float* k, const float* v, float* dst,
    int seq_q, int seq_k, int n_q_heads, int n_kv_heads, int head_dim,
    float scale, int q_start_pos)
{
    try {
        auto& queue = get_queue();

        const int n_groups = seq_q * n_q_heads;
        queue.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> local_weights(MAX_SEQ_LEN, h);
            h.parallel_for(
                sycl::nd_range<1>(n_groups * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    kernel_gqa_attention(q, k, v, dst,
                        seq_q, seq_k, n_q_heads, n_kv_heads, head_dim,
                        scale, q_start_pos, item, local_weights.get_pointer());
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] gqa_attention error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] gqa_attention error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] gqa_attention unknown foreign exception\n");
        return -3;
    }
}
