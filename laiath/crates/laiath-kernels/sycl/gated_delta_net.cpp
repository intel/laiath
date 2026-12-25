// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// LAIATH Gated DeltaNet (GDN) SYCL kernel — recurrent per-token.
//
// One warp per output column j, processes all tokens sequentially.
// Q/K are L2-normalized per head internally. State[h][i][j] = S[i][j].
//
// Layout:
//   Q, K: [n_tokens, n_heads, S_k]   (all heads unified, GQA pre-expanded)
//   V:    [n_tokens, n_heads, S_v]
//   g:    [n_tokens, n_heads]          (scalar log-gate)
//   beta: [n_tokens, n_heads]          (already sigmoid'd)
//   state: [n_heads, S_k, S_v]        (in/out, non-transposed)
//   dst:  [n_tokens, n_heads, S_v]

#include <sycl/sycl.hpp>
#include <cstdio>
#include "ffi.h"

extern sycl::queue& get_queue();

#define WARP_SIZE 16

template <int S_V>
static void kernel_gated_delta_net(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ state,   // [n_heads, S_k, S_v]
    float* __restrict__ dst,     // [n_tokens, n_heads, S_v]
    int n_tokens,
    int n_heads,
    int s_k,
    float scale,
    const sycl::nd_item<1>& item)
{
    const auto sg = item.get_sub_group();
    const int lane = sg.get_local_id()[0]; // 0..15
    const int gid = item.get_group(0);

    // One warp per (head, column j)
    const int h = gid / S_V;
    const int col = gid % S_V; // output column j

    constexpr int rows_per_lane = S_V / WARP_SIZE;
    static_assert(S_V % WARP_SIZE == 0, "S_V must be a multiple of WARP_SIZE");

    // State layout: state[h][i][j] at offset (h * s_k * S_V) + i * S_V + j
    // We own column j, so load state[h][i][col] for i = 0..s_k-1
    // Each lane loads rows_per_lane values: i = r*WARP + lane
    const int state_h_base = h * s_k * S_V;
    float s_shard[rows_per_lane];

    #pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * WARP_SIZE + lane;
        s_shard[r] = state[state_h_base + i * S_V + col];
    }

    for (int t = 0; t < n_tokens; t++) {
        const int qk_off = (t * n_heads + h) * s_k;
        const int v_off = (t * n_heads + h) * S_V;
        // exp2(x * log2(e)) is faster than exp(x) on Intel GPU (~3 fewer instructions)
        const float g_val = sycl::exp2(g[t * n_heads + h] * 1.4426950408889634f);
        const float beta_val = beta[t * n_heads + h];

        // L2 norm of Q and K: compute ||q||, ||k|| via warp reduce
        float q_sq = 0.0f, k_sq = 0.0f;
        #pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * WARP_SIZE + lane;
            float qi = q[qk_off + i];
            float ki = k[qk_off + i];
            q_sq += qi * qi;
            k_sq += ki * ki;
        }
        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            q_sq += sycl::permute_group_by_xor(sg, q_sq, offset);
            k_sq += sycl::permute_group_by_xor(sg, k_sq, offset);
        }
        const float q_inv = sycl::rsqrt(q_sq + 1e-12f);
        const float k_inv = sycl::rsqrt(k_sq + 1e-12f);

        // Fused: gate + kv = k_n @ S[:,col]
        float kv_partial = 0.0f;
        #pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * WARP_SIZE + lane;
            s_shard[r] *= g_val;
            kv_partial += s_shard[r] * (k[qk_off + i] * k_inv);
        }

        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            kv_partial += sycl::permute_group_by_xor(sg, kv_partial, offset);
        }

        // delta[col] = (v[col] - kv[col]) * beta
        float delta_col = (v[v_off + col] - kv_partial) * beta_val;

        // Fused: state update + output dot
        float attn_partial = 0.0f;
        #pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * WARP_SIZE + lane;
            float k_n_i = k[qk_off + i] * k_inv;
            s_shard[r] += k_n_i * delta_col;
            attn_partial += s_shard[r] * (q[qk_off + i] * q_inv);
        }

        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            attn_partial += sycl::permute_group_by_xor(sg, attn_partial, offset);
        }

        if (lane == 0) {
            dst[(t * n_heads + h) * S_V + col] = attn_partial * scale;
        }
    }

    // Write state back (non-transposed layout)
    #pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * WARP_SIZE + lane;
        state[state_h_base + i * S_V + col] = s_shard[r];
    }
}

extern "C" LAIATH_API
int laiath_gated_delta_net(
    const float* q, const float* k, const float* v,
    const float* g, const float* beta,
    float* state, float* dst,
    int n_tokens, int n_heads, int _n_qk_heads_unused,
    int s_k, int s_v, float scale)
{
    // n_qk_heads parameter kept for ABI compat but unused (all heads unified)
    (void)_n_qk_heads_unused;

    try {
        auto& queue = get_queue();
        const int n_groups = n_heads * s_v;

        switch (s_v) {
            case 128:
                queue.submit([&](sycl::handler& h) {
                    h.parallel_for(
                        sycl::nd_range<1>(n_groups * WARP_SIZE, WARP_SIZE),
                        [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                            kernel_gated_delta_net<128>(
                                q, k, v, g, beta, state, dst,
                                n_tokens, n_heads, s_k, scale, item);
                        });
                });
                break;
            case 64:
                queue.submit([&](sycl::handler& h) {
                    h.parallel_for(
                        sycl::nd_range<1>(n_groups * WARP_SIZE, WARP_SIZE),
                        [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                            kernel_gated_delta_net<64>(
                                q, k, v, g, beta, state, dst,
                                n_tokens, n_heads, s_k, scale, item);
                        });
                });
                break;
            default:
                std::fprintf(stderr, "[LAIATH] gated_delta_net: unsupported s_v=%d\n", s_v);
                return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] gated_delta_net error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] gated_delta_net error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] gated_delta_net unknown foreign exception\n");
        return -3;
    }
}
