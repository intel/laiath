// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// BF16 I/O variants of GDN helper kernels.
// State and weights stay f32; only activation I/O is bf16.
// Compiled into the laiath_kernels DLL alongside the f32 originals.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include "ffi.h"

namespace esimd = sycl::ext::intel::esimd;
namespace xmem  = sycl::ext::intel::experimental::esimd;
using esimd::simd;
using esimd::block_load;
using esimd::block_store;
using sycl::ext::oneapi::bfloat16;

extern sycl::queue& get_queue();

#define WARP_SIZE 16

// ============================================================================
// Helper: scalar bf16 <-> f32 conversion
// ============================================================================
static inline float bf16_to_f32(uint16_t v) {
    return sycl::bit_cast<float>((uint32_t)v << 16);
}
static inline uint16_t f32_to_bf16(float v) {
    bfloat16 bv = static_cast<bfloat16>(v);
    return sycl::bit_cast<uint16_t>(bv);
}

// ============================================================================
// Conv1d decode + SiLU (bf16 input/output, f32 state/weight)
//
// input: bf16 [channels] (from QKV projection)
// output: bf16 [channels] (conv1d + SiLU result)
// state/new_state: f32 [channels, 3] (conv history, persists across tokens)
// weight: f32 [4, channels] (conv weights)
// ============================================================================
extern "C" LAIATH_API
int laiath_conv1d_decode_silu_bf16(
    const uint16_t* state,
    const uint16_t* input,
    const float* weight,
    uint16_t* output,
    uint16_t* new_state,
    int channels)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid = (channels + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int c = item.get_global_id(0);
                    if (c >= channels) return;

                    float v0 = bf16_to_f32(state[c * 3 + 0]);
                    float v1 = bf16_to_f32(state[c * 3 + 1]);
                    float v2 = bf16_to_f32(state[c * 3 + 2]);
                    float v3 = bf16_to_f32(input[c]);

                    float acc = weight[c * 4 + 0] * v0
                              + weight[c * 4 + 1] * v1
                              + weight[c * 4 + 2] * v2
                              + weight[c * 4 + 3] * v3;

                    float silu = acc / (1.0f + sycl::exp(-acc));
                    output[c] = f32_to_bf16(silu);

                    new_state[c * 3 + 0] = f32_to_bf16(v1);
                    new_state[c * 3 + 1] = f32_to_bf16(v2);
                    new_state[c * 3 + 2] = f32_to_bf16(v3);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_decode_silu_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_decode_silu_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] conv1d_decode_silu_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Mega-fuse Stage 1: conv1d_decode_silu + QKV split + GQA expand
//
// Replaces 3 kernel launches (conv1d + 2× qkv_split_expand lambdas) with ONE.
// Each work-item handles one qkv_dim lane:
//   * computes conv1d_silu output for that lane
//   * writes new_state (3 prev elements for next tok)
//   * based on lane position, routes the silu output into q_exp / k_exp / v
//
// Layout (matches non-fused semantics):
//   qkv_dim = 2 * n_qk_heads * s_k + n_v_heads * s_k
//   lanes [0         .. q_dim)          → Q, expanded rep=n_v_heads/n_qk_heads ways into n_v_heads
//   lanes [q_dim     .. q_dim+k_dim)    → K, expanded rep=n_v_heads/n_qk_heads ways into n_v_heads
//   lanes [q_dim+k_dim .. qkv_dim)      → V (copy verbatim)
//
// M=1 decode only. For batched verify (M>1) the legacy path remains.
// ============================================================================

// ---------------------------------------------------------------------------
// Mega-fuse Stage 2: conv1d + split + gdn_gate + beta_sigmoid
//
// Extends Stage 1: the same qkv_dim grid also has the first n_v_heads lanes
// compute the per-head alpha-gate (softplus × ssm_a + dt_bias) and
// beta-sigmoid scalars. All 4 ops run in ONE kernel submit.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_conv1d_silu_split_gate_sigmoid_bf16(
    const uint16_t* state,       // conv state [qkv_dim, 3] bf16
    const uint16_t* input,       // QKV [qkv_dim] bf16 (conv input)
    const float*    conv_weight, // [qkv_dim, 4] f32
    uint16_t*       new_state,   // [qkv_dim, 3] bf16
    uint16_t*       q_exp,       // [n_v_heads, s_k] bf16 output
    uint16_t*       k_exp,       // [n_v_heads, s_k] bf16 output
    uint16_t*       v,           // [n_v_heads, s_k] bf16 output
    const uint16_t* alpha,       // [n_v_heads] bf16 (alpha projection output)
    const float*    ssm_a,       // [n_v_heads] f32
    const float*    dt_bias,     // [n_v_heads] f32
    uint16_t*       gate_out,    // [n_v_heads] bf16
    const uint16_t* beta_in,     // [n_v_heads] bf16 (beta projection output)
    uint16_t*       beta_out,    // [n_v_heads] bf16 (sigmoid of beta_in)
    int n_qk_heads, int n_v_heads, int s_k)
{
    try {
        if (n_qk_heads <= 0 || n_v_heads % n_qk_heads != 0) {
            std::fprintf(stderr, "[LAIATH] laiath_conv1d_silu_split_gate_sigmoid_bf16: n_v_heads %d not a multiple of n_qk_heads %d\n",
                         n_v_heads, n_qk_heads);
            return -4;
        }
        auto& q = get_queue();
        const int q_dim = n_qk_heads * s_k;
        const int k_dim = n_qk_heads * s_k;
        const int v_dim = n_v_heads * s_k;
        const int qkv_dim = q_dim + k_dim + v_dim;
        const int rep = n_v_heads / n_qk_heads;   // GDN Q/K expand factor (n_qk_heads>0 guaranteed above)
        constexpr int block = 256;
        int grid = (qkv_dim + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int c = item.get_global_id(0);

                    // Part A: first n_v_heads lanes → gate + sigmoid (32 lanes
                    // run ~8 scalar ops each; free on warp 0 while other warps
                    // do the bigger conv1d work).
                    if (c < n_v_heads) {
                        float ssm = ssm_a[c];
                        float x   = bf16_to_f32(alpha[c]) + dt_bias[c];
                        float sp  = (x > 20.0f) ? x : sycl::log(1.0f + sycl::exp(x));
                        gate_out[c] = f32_to_bf16(ssm * sp);
                        float b = bf16_to_f32(beta_in[c]);
                        beta_out[c] = f32_to_bf16(1.0f / (1.0f + sycl::exp(-b)));
                    }

                    // Part B: conv1d_silu + split+expand for this qkv_dim lane.
                    if (c >= qkv_dim) return;
                    float v0 = bf16_to_f32(state[c * 3 + 0]);
                    float v1 = bf16_to_f32(state[c * 3 + 1]);
                    float v2 = bf16_to_f32(state[c * 3 + 2]);
                    float v3 = bf16_to_f32(input[c]);
                    float acc = conv_weight[c * 4 + 0] * v0
                              + conv_weight[c * 4 + 1] * v1
                              + conv_weight[c * 4 + 2] * v2
                              + conv_weight[c * 4 + 3] * v3;
                    float silu = acc / (1.0f + sycl::exp(-acc));
                    uint16_t silu_bf16 = f32_to_bf16(silu);

                    new_state[c * 3 + 0] = f32_to_bf16(v1);
                    new_state[c * 3 + 1] = f32_to_bf16(v2);
                    new_state[c * 3 + 2] = f32_to_bf16(v3);

                    if (c < q_dim) {
                        int head = c / s_k;
                        int dim  = c % s_k;
                        for (int r = 0; r < rep; ++r)
                            q_exp[(r * n_qk_heads + head) * s_k + dim] = silu_bf16;
                    } else if (c < q_dim + k_dim) {
                        int ck = c - q_dim;
                        int head = ck / s_k;
                        int dim  = ck % s_k;
                        for (int r = 0; r < rep; ++r)
                            k_exp[(r * n_qk_heads + head) * s_k + dim] = silu_bf16;
                    } else {
                        v[c - q_dim - k_dim] = silu_bf16;
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_silu_split_gate_sigmoid_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_silu_split_gate_sigmoid_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] conv1d_silu_split_gate_sigmoid_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
extern "C" LAIATH_API
int laiath_conv1d_decode_silu_split_expand_bf16(
    const uint16_t* state,
    const uint16_t* input,
    const float* weight,
    uint16_t* new_state,
    uint16_t* q_exp,     // [n_v_heads, s_k] — expanded (each qk_head replicated rep=n_v_heads/n_qk_heads times)
    uint16_t* k_exp,     // [n_v_heads, s_k]
    uint16_t* v,         // [n_v_heads, s_k]
    int n_qk_heads, int n_v_heads, int s_k)
{
    try {
        if (n_qk_heads <= 0 || n_v_heads % n_qk_heads != 0) {
            std::fprintf(stderr, "[LAIATH] laiath_conv1d_decode_silu_split_expand_bf16: n_v_heads %d not a multiple of n_qk_heads %d\n",
                         n_v_heads, n_qk_heads);
            return -4;
        }
        auto& q = get_queue();
        const int q_dim = n_qk_heads * s_k;
        const int k_dim = n_qk_heads * s_k;
        const int v_dim = n_v_heads * s_k;
        const int qkv_dim = q_dim + k_dim + v_dim;
        const int rep = n_v_heads / n_qk_heads;   // GDN Q/K expand factor (n_qk_heads>0 guaranteed above)
        constexpr int block = 256;
        int grid = (qkv_dim + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int c = item.get_global_id(0);
                    if (c >= qkv_dim) return;

                    // conv1d_silu: same math as laiath_conv1d_decode_silu_bf16.
                    float v0 = bf16_to_f32(state[c * 3 + 0]);
                    float v1 = bf16_to_f32(state[c * 3 + 1]);
                    float v2 = bf16_to_f32(state[c * 3 + 2]);
                    float v3 = bf16_to_f32(input[c]);
                    float acc = weight[c * 4 + 0] * v0
                              + weight[c * 4 + 1] * v1
                              + weight[c * 4 + 2] * v2
                              + weight[c * 4 + 3] * v3;
                    float silu = acc / (1.0f + sycl::exp(-acc));
                    uint16_t silu_bf16 = f32_to_bf16(silu);

                    // State rotation (same as conv1d_decode_silu_bf16).
                    new_state[c * 3 + 0] = f32_to_bf16(v1);
                    new_state[c * 3 + 1] = f32_to_bf16(v2);
                    new_state[c * 3 + 2] = f32_to_bf16(v3);

                    // Route by lane to q/k/v (replaces qkv_split_expand_bf16).
                    if (c < q_dim) {
                        // Q lane: expand rep = n_v_heads / n_qk_heads ways.
                        int head = c / s_k;
                        int dim  = c % s_k;
                        int exp_dim = n_v_heads * s_k;
                        (void)exp_dim;
                        for (int r = 0; r < rep; ++r)
                            q_exp[(r * n_qk_heads + head) * s_k + dim] = silu_bf16;
                    } else if (c < q_dim + k_dim) {
                        int ck = c - q_dim;
                        int head = ck / s_k;
                        int dim  = ck % s_k;
                        for (int r = 0; r < rep; ++r)
                            k_exp[(r * n_qk_heads + head) * s_k + dim] = silu_bf16;
                    } else {
                        int cv = c - q_dim - k_dim;
                        v[cv] = silu_bf16;
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_decode_silu_split_expand_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_decode_silu_split_expand_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] conv1d_decode_silu_split_expand_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// QKV split + Q/K expansion (bf16 I/O)
// input: bf16 [qkv_dim], output: bf16 q_exp[n_v_heads*s_k], k_exp[n_v_heads*s_k], v[n_v_heads*s_k]
// ============================================================================
extern "C" LAIATH_API
int laiath_qkv_split_expand_bf16(
    const uint16_t* qkv,
    uint16_t* q_exp,
    uint16_t* k_exp,
    uint16_t* v,
    int n_qk_heads, int n_v_heads, int s_k)
{
    try {
        if (n_qk_heads <= 0 || n_v_heads % n_qk_heads != 0) {
            std::fprintf(stderr, "[LAIATH] laiath_qkv_split_expand_bf16: n_v_heads %d not a multiple of n_qk_heads %d\n",
                         n_v_heads, n_qk_heads);
            return -4;
        }
        auto& q_queue = get_queue();
        int q_dim = n_qk_heads * s_k;
        int k_dim = n_qk_heads * s_k;
        int v_dim = n_v_heads * s_k;
        int rep = n_v_heads / n_qk_heads;   // GDN Q/K expand factor (n_qk_heads>0 guaranteed above)

        constexpr int block = 256;

        // Copy V
        int v_grid = (v_dim + block - 1) / block * block;
        q_queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(v_grid, block),
                [=](sycl::nd_item<1> item) {
                    int i = item.get_global_id(0);
                    if (i < v_dim) {
                        v[i] = qkv[q_dim + k_dim + i];
                    }
                });
        });

        // Expand Q and K
        int exp_total = n_qk_heads * s_k;
        int exp_grid = (exp_total + block - 1) / block * block;
        q_queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(exp_grid, block),
                [=](sycl::nd_item<1> item) {
                    int i = item.get_global_id(0);
                    if (i >= n_qk_heads * s_k) return;
                    int head = i / s_k;
                    int dim = i % s_k;
                    uint16_t q_val = qkv[head * s_k + dim];
                    uint16_t k_val = qkv[q_dim + head * s_k + dim];
                    for (int r = 0; r < rep; ++r) {
                        q_exp[(r * n_qk_heads + head) * s_k + dim] = q_val;
                        k_exp[(r * n_qk_heads + head) * s_k + dim] = k_val;
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qkv_split_expand_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qkv_split_expand_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qkv_split_expand_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// QKV split + Q/K expansion (bf16 I/O) — multi-token variant.
//
// Processes M tokens in ONE launch (two parallel_for's, matching the
// single-token kernel structure). Math-identity: calling `_m` with m=1 must
// produce bit-identical output to the single-token kernel.
//
// Inputs:
//   qkv    bf16 [M, qkv_dim], qkv_dim = 2*n_qk_heads*s_k + n_v_heads*s_k
// Outputs:
//   q_exp  bf16 [M, n_v_heads, s_k]  (Q with each qk_head replicated rep = n_v_heads/n_qk_heads times)
//   k_exp  bf16 [M, n_v_heads, s_k]  (K with each qk_head replicated rep = n_v_heads/n_qk_heads times)
//   v      bf16 [M, n_v_heads, s_k]
// Note: n_v_heads must be an integer multiple of n_qk_heads (GQA expand factor = rep).
// ============================================================================
extern "C" LAIATH_API
int laiath_qkv_split_expand_bf16_m(
    const uint16_t* qkv,
    uint16_t* q_exp,
    uint16_t* k_exp,
    uint16_t* v,
    int n_qk_heads, int n_v_heads, int s_k, int m)
{
    try {
        if (n_qk_heads <= 0 || n_v_heads % n_qk_heads != 0) {
            std::fprintf(stderr, "[LAIATH] laiath_qkv_split_expand_bf16_m: n_v_heads %d not a multiple of n_qk_heads %d\n",
                         n_v_heads, n_qk_heads);
            return -4;
        }
        auto& q_queue = get_queue();
        int q_dim = n_qk_heads * s_k;
        int k_dim = n_qk_heads * s_k;
        int v_dim = n_v_heads * s_k;
        int qkv_dim = q_dim + k_dim + v_dim;
        int exp_dim = n_v_heads * s_k;  // per-token stride for q_exp / k_exp
        int rep = n_v_heads / n_qk_heads;   // GDN Q/K expand factor (n_qk_heads>0 guaranteed above)

        constexpr int block = 256;

        // Copy V — 2D grid: (m tokens, v_dim lanes)
        int v_grid = (v_dim + block - 1) / block * block;
        q_queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>(
                    sycl::range<2>(m, v_grid),
                    sycl::range<2>(1, block)),
                [=](sycl::nd_item<2> item) {
                    int t = (int)item.get_global_id(0);
                    int i = (int)item.get_global_id(1);
                    if (i < v_dim) {
                        v[t * v_dim + i] = qkv[t * qkv_dim + q_dim + k_dim + i];
                    }
                });
        });

        // Expand Q and K — 2D grid: (m tokens, n_qk_heads*s_k lanes)
        int exp_total = n_qk_heads * s_k;
        int exp_grid = (exp_total + block - 1) / block * block;
        q_queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>(
                    sycl::range<2>(m, exp_grid),
                    sycl::range<2>(1, block)),
                [=](sycl::nd_item<2> item) {
                    int t = (int)item.get_global_id(0);
                    int i = (int)item.get_global_id(1);
                    if (i >= n_qk_heads * s_k) return;
                    int head = i / s_k;
                    int dim = i % s_k;
                    const uint16_t* qkv_t = qkv + t * qkv_dim;
                    uint16_t* q_exp_t = q_exp + t * exp_dim;
                    uint16_t* k_exp_t = k_exp + t * exp_dim;
                    uint16_t q_val = qkv_t[head * s_k + dim];
                    uint16_t k_val = qkv_t[q_dim + head * s_k + dim];
                    for (int r = 0; r < rep; ++r) {
                        q_exp_t[(r * n_qk_heads + head) * s_k + dim] = q_val;
                        k_exp_t[(r * n_qk_heads + head) * s_k + dim] = k_val;
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qkv_split_expand_bf16_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qkv_split_expand_bf16_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qkv_split_expand_bf16_m unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// GDN gate (bf16 alpha input, f32 ssm_a/dt_bias weights, bf16 gate output)
// gate[i] = ssm_a[h] * softplus(alpha[i] + dt_bias[h])
// ============================================================================
extern "C" LAIATH_API
int laiath_gdn_gate_bf16(
    const uint16_t* alpha, const float* ssm_a, const float* dt_bias,
    uint16_t* gate, int total, int n_heads)
{
    try {
        if (n_heads <= 0) {
            std::fprintf(stderr, "[LAIATH] laiath_gdn_gate_bf16: n_heads %d must be > 0\n", n_heads);
            return -4;
        }
        auto& q = get_queue();
        constexpr int block = 256;
        int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int i = item.get_global_id(0);
                    if (i >= total) return;
                    int h_idx = i % n_heads;
                    float a_val = ssm_a[h_idx];
                    float x = bf16_to_f32(alpha[i]) + dt_bias[h_idx];
                    float sp = (x > 20.0f) ? x : sycl::log(1.0f + sycl::exp(x));
                    gate[i] = f32_to_bf16(a_val * sp);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] gdn_gate_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] gdn_gate_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] gdn_gate_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Sigmoid bf16: dst[i] = sigmoid(src[i])
// ============================================================================
extern "C" LAIATH_API
int laiath_sigmoid_bf16(const uint16_t* x, uint16_t* dst, int n)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid = (n + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int i = item.get_global_id(0);
                    if (i < n) {
                        float v = bf16_to_f32(x[i]);
                        dst[i] = f32_to_bf16(1.0f / (1.0f + sycl::exp(-v)));
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] sigmoid_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] sigmoid_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] sigmoid_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Fuse A (partial — gate + beta sigmoid): GDN alpha-gate + beta-sigmoid
// in a single kernel submit. Independent data streams (alpha vs beta), same
// grid size. Saves one kernel launch per GDN layer.
//
//   gate[i] = ssm_a[h] * softplus(alpha[i] + dt_bias[h])
//   beta_out[i] = sigmoid(beta_in[i])
//
// `total` and `n` are usually equal (both == seq_len * n_v_heads) but kept
// independent so the caller can mix shapes.
// ============================================================================
extern "C" LAIATH_API
int laiath_gdn_gate_sigmoid_bf16(
    const uint16_t* alpha, const float* ssm_a, const float* dt_bias,
    uint16_t* gate, int total,
    const uint16_t* beta_in, uint16_t* beta_out, int n,
    int n_heads)
{
    try {
        if (n_heads <= 0) {
            std::fprintf(stderr, "[LAIATH] laiath_gdn_gate_sigmoid_bf16: n_heads %d must be > 0\n", n_heads);
            return -4;
        }
        auto& q = get_queue();
        constexpr int block = 256;
        int max_n = (total > n) ? total : n;
        int grid = (max_n + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int i = item.get_global_id(0);
                    // Gate branch
                    if (i < total) {
                        int h_idx = i % n_heads;
                        float a_val = ssm_a[h_idx];
                        float x = bf16_to_f32(alpha[i]) + dt_bias[h_idx];
                        float sp = (x > 20.0f) ? x : sycl::log(1.0f + sycl::exp(x));
                        gate[i] = f32_to_bf16(a_val * sp);
                    }
                    // Sigmoid branch (independent data)
                    if (i < n) {
                        float v = bf16_to_f32(beta_in[i]);
                        beta_out[i] = f32_to_bf16(1.0f / (1.0f + sycl::exp(-v)));
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] gdn_gate_sigmoid_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] gdn_gate_sigmoid_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] gdn_gate_sigmoid_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// SwiGLU bf16: dst[i] = silu(gate[i]) * up[i]
// ============================================================================
extern "C" LAIATH_API
int laiath_swiglu_bf16(const uint16_t* gate, const uint16_t* up,
                       uint16_t* dst, int n)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid = (n + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int i = item.get_global_id(0);
                    if (i < n) {
                        float g = bf16_to_f32(gate[i]);
                        float u = bf16_to_f32(up[i]);
                        float silu = g / (1.0f + sycl::exp(-g));
                        dst[i] = f32_to_bf16(silu * u);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] swiglu_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] swiglu_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] swiglu_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// GeGLU bf16: dst[i] = gate[i] * gelu_tanh(up[i])
//
// Gemma 4's `GeluAndMul(approximate="tanh")` convention: out = gate * gelu(up)
// (NOT silu(gate) * up like Qwen's SwiGLU). gelu_tanh(x) =
//   0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
// computed as `1 - 2/(exp(2|arg|) + 1)` with a clamp to avoid exp overflow.
// ============================================================================
extern "C" LAIATH_API
int laiath_geglu_bf16(const uint16_t* gate, const uint16_t* up,
                      uint16_t* dst, int n)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid = (n + block - 1) / block * block;
        constexpr float K_SQRT_2_OVER_PI = 0.7978845608028654f;
        constexpr float K_GELU_C         = 0.044715f;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int i = item.get_global_id(0);
                    if (i < n) {
                        float g = bf16_to_f32(gate[i]);
                        float u = bf16_to_f32(up[i]);
                        float arg = K_SQRT_2_OVER_PI * (u + K_GELU_C * u * u * u);
                        float ax = arg < 0.0f ? -arg : arg;
                        if (ax > 20.0f) ax = 20.0f;
                        float ev = sycl::exp(2.0f * ax);
                        float t  = 1.0f - 2.0f / (ev + 1.0f);
                        float th = arg < 0.0f ? -t : t;
                        float gelu_u = 0.5f * u * (1.0f + th);
                        dst[i] = f32_to_bf16(g * gelu_u);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] geglu_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] geglu_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] geglu_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD Gated DeltaNet bf16 I/O (state stays f32)
//
// Q, K, V: bf16 [n_tokens, n_heads, 128]
// g, beta: bf16 [n_tokens, n_heads]
// state: f32 [n_heads, 128, 128] (read/write, persists across tokens)
// dst: bf16 [n_tokens, n_heads, 128]
// ============================================================================

static constexpr int HEAD_DIM = 128;
static constexpr int THREADS_PER_HEAD = 32;
static constexpr int V_PER_THREAD = HEAD_DIM / THREADS_PER_HEAD;
static constexpr float LOG2E = 1.4426950408889634f;

// Task 2b: alternative thread configs for B390 HW thread budget tuning.
// B390: 12 cores × 64 HW threads = 768 total. Current 32 threads/WG × 32 heads
// = 1024 threads → 1.33× over-subscription. Smaller WGs (16 or 8 threads)
// let more WGs co-resident per core.
//
// Each thread owns V_PER_THREAD disjoint v-rows (no inter-thread dep per skill
// xe2-linear-attention). State math same; just grid reshape.

// Helper: load 128 bf16 values → f32. ONE 256-byte coalesced block_load + ONE
// 128-wide widen (vs the old 2×64 split which doubled the send count and the
// widen-op count on the Q/K critical path of the recurrence).
static inline simd<float, HEAD_DIM> bf16_load_128(const uint16_t* ptr) {
    simd<uint16_t, HEAD_DIM> raw = block_load<uint16_t, HEAD_DIM>(ptr);
    simd<uint32_t, HEAD_DIM> bits = raw;
    bits = bits << 16;
    return bits.template bit_cast_view<float>();
}

extern "C" LAIATH_API
int laiath_esimd_gated_delta_net_bf16(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* g, const uint16_t* beta,
    uint16_t* state, uint16_t* dst,
    int n_tokens, int n_heads, int _n_qk_heads_unused,
    int s_k, int s_v, float scale)
{
    (void)_n_qk_heads_unused;
    if (s_k != 128 || s_v != 128) {
        laiath_kernel_fallback_event(2u, (uint32_t)s_k);  // K-084 (deleted, no replacement -- see issue #1177) §7: esimd_shape
        return -1;
    }

    // Task 2 (state prefetch): DISABLED by default — ULT A/B showed prefetch
    // hurts by ~6% on B390 (cache pollution evicts data before main loads).
    // Set LAIATH_GDN_PREFETCH=1 to opt in for other hardware.
    static int prefetch_cached = -1;
    if (prefetch_cached < 0) {
        const char* s = std::getenv("LAIATH_GDN_PREFETCH");
        prefetch_cached = (s && *s == '1') ? 1 : 0;
    }
    const bool do_prefetch = prefetch_cached != 0;

    // CORRECTNESS FIX (default ON): keep the recurrent state in full f32 across
    // the whole chunk — SKIP the per-token f32->bf16->f32 round-trip of the
    // [128,128] state that the old path applied after every token.
    //
    // Why the round-trip was wrong here: it existed ONLY to make an n_tokens=M
    // call bit-identical to M sequential n_tokens=1 calls (MTP-verify state
    // continuity). But THIS kernel (the non-verify, non-batch variant) is called
    // only by (a) GDN cold/chunked PREFILL (n_tokens = chunk > 1) and (b)
    // single-token decode (n_tokens = 1, where the loop below never runs). MTP
    // verify uses the separate *_verify / *_batch_n_m_verify kernels, so this
    // change cannot perturb the verify snapshot path. Prefill has no M==M*1
    // constraint (it is the cold accumulator), so rounding its cross-position
    // state to bf16 every token was pure precision loss that FEEDS BACK through
    // kv_mem->delta->state and COMPOUNDS with token count — the root cause of
    // the long-context (24K+) Qwen3.6 GDN prefill divergence (last-token L39 cos
    // 0.907 -> 0.971 vs HF; decision argmax flips back to <tool_call>). State is
    // [D,D] FP32-compute by the GDN convention (skill xe2-linear-attention).
    // Decode (n_tokens=1) is byte-identical either way. q/k/v/g/beta inputs and
    // the chunk-boundary state writeback stay bf16 (per-position, non-
    // compounding). Escape hatch: LAIATH_GDN_F32_RECUR_STATE=0 restores the old
    // per-token round-trip.
    static int f32_state_cached = -1;
    if (f32_state_cached < 0) {
        const char* s = std::getenv("LAIATH_GDN_F32_RECUR_STATE");
        f32_state_cached = (s && *s == '0') ? 0 : 1;
    }
    const bool f32_recur_state = f32_state_cached != 0;

    try {
        auto& queue = get_queue();
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>(n_heads, THREADS_PER_HEAD),
                    sycl::range<2>(1, THREADS_PER_HEAD)),
                [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;

                    const int h = (int)item.get_global_id(0);
                    const int tid = (int)item.get_local_id(1);

                    // Task 2 opt: prefetch state rows (xe2-linear-attention v2
                    // "Phase 0"). Overlaps state HBM->L2 with other setup.
                    if (do_prefetch) {
                        const uint16_t* sp = state + h * HEAD_DIM * HEAD_DIM
                                           + tid * V_PER_THREAD * HEAD_DIM;
                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            xmem::lsc_prefetch<uint16_t, HEAD_DIM,
                                xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                sp + vi * HEAD_DIM);
                        }
                    }

                    // State: loaded from bf16, accumulated in f32, stored back as bf16.
                    simd<float, V_PER_THREAD * HEAD_DIM> cur_state;

                    #pragma unroll
                    for (int vi = 0; vi < V_PER_THREAD; vi++) {
                        int v_idx = tid * V_PER_THREAD + vi;
                        cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) =
                            bf16_load_128(state + h * HEAD_DIM * HEAD_DIM + v_idx * HEAD_DIM);
                    }

                    for (int t = 0; t < n_tokens; t++) {
                        const int qk_off = (t * n_heads + h) * HEAD_DIM;
                        const int v_off = (t * n_heads + h) * HEAD_DIM;

                        // Load Q, K from bf16
                        simd<float, HEAD_DIM> q_cur = bf16_load_128(q + qk_off);
                        simd<float, HEAD_DIM> k_cur = bf16_load_128(k + qk_off);

                        // Load g, beta from bf16 scalars
                        float g_val = sycl::exp2(bf16_to_f32(g[t * n_heads + h]) * LOG2E);
                        float beta_val = bf16_to_f32(beta[t * n_heads + h]);

                        // L2 normalize Q and K
                        float q_sq = detail::sum<float, float, HEAD_DIM>(q_cur * q_cur);
                        float k_sq = detail::sum<float, float, HEAD_DIM>(k_cur * k_cur);
                        q_cur = q_cur * (1.0f / sycl::sqrt(q_sq + 1e-12f));
                        k_cur = k_cur * (1.0f / sycl::sqrt(k_sq + 1e-12f));

                        // Load V for this thread's rows
                        // Load this thread's V_PER_THREAD contiguous rows with ONE
                        // sub-dword block_load instead of V_PER_THREAD scalar u16
                        // gathers (scalar 2-byte loads take the slow sub-dword path
                        // on Xe2; one block_load issues a single coalesced send).
                        simd<float, V_PER_THREAD> v_cur;
                        {
                            simd<uint16_t, V_PER_THREAD> vraw = block_load<uint16_t, V_PER_THREAD>(
                                v + v_off + tid * V_PER_THREAD, properties{alignment<2>});
                            simd<uint32_t, V_PER_THREAD> vbits = vraw;
                            vbits = vbits << 16;
                            v_cur = vbits.template bit_cast_view<float>();
                        }

                        q_cur = q_cur * scale;

                        simd<float, V_PER_THREAD> kv_mem;
                        simd<float, V_PER_THREAD> attn_out;

                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) *= g_val;
                            kv_mem[vi] = detail::sum<float, float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read() * k_cur);
                        }

                        simd<float, V_PER_THREAD> delta = (v_cur - kv_mem) * beta_val;

                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            float d = delta[vi];
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) += k_cur * d;
                            attn_out[vi] = detail::sum<float, float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read() * q_cur);
                        }

                        // Store output as bf16: ONE sub-dword block_store (f32→bf16
                        // RTE) instead of V_PER_THREAD scalar u16 scatters (scalar
                        // 2-byte stores take the slow sub-dword path on Xe2).
                        {
                            simd<uint32_t, V_PER_THREAD> obits =
                                attn_out.template bit_cast_view<uint32_t>();
                            obits += ((obits >> 16) & 1) + 0x7FFF;
                            simd<uint16_t, V_PER_THREAD> oraw = (obits >> 16);
                            block_store<uint16_t, V_PER_THREAD>(
                                dst + (t * n_heads + h) * HEAD_DIM + tid * V_PER_THREAD, oraw,
                                properties{alignment<2>});
                        }

                        // Per-token bf16 round-trip on the state. This makes
                        // the n_tokens=M call bit-for-bit identical to M
                        // sequential n_tokens=1 calls (which bf16-round the
                        // state in their post-loop writeback + bf16 load). The
                        // round-trip is FP32 → bf16 rounding → back to FP32
                        // in register, applied per token except the last (the
                        // post-loop writeback handles the last token).
                        // SKIPPED under LAIATH_GDN_F32_RECUR_STATE=1 (keeps the
                        // accumulator in f32 across the chunk — see top of fn).
                        if (!f32_recur_state && t + 1 < n_tokens) {
                            #pragma unroll
                            for (int vi = 0; vi < V_PER_THREAD; vi++) {
                                simd<float, HEAD_DIM> row =
                                    cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read();
                                simd<uint32_t, HEAD_DIM> bits =
                                    row.template bit_cast_view<uint32_t>();
                                simd<uint32_t, HEAD_DIM> rounding = ((bits >> 16) & 1) + 0x7FFF;
                                bits = bits + rounding;
                                bits = bits & 0xFFFF0000u;
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) =
                                    bits.template bit_cast_view<float>();
                            }
                        }

                        if ((t & 7) == 7) {
                            fence<fence_mask::local_barrier>();
                        }
                    }

                    // Write state back as bf16
                    #pragma unroll
                    for (int vi = 0; vi < V_PER_THREAD; vi++) {
                        int v_idx = tid * V_PER_THREAD + vi;
                        simd<float, HEAD_DIM> row = cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read();
                        // Convert f32 → bf16 and store via block_store<uint16_t, 64> × 2
                        uint16_t* dst_row = state + h * HEAD_DIM * HEAD_DIM + v_idx * HEAD_DIM;
                        for (int c = 0; c < 2; c++) {
                            simd<uint32_t, 64> bits = row.template select<64, 1>(c * 64).template bit_cast_view<uint32_t>();
                            simd<uint32_t, 64> rounding = ((bits >> 16) & 1) + 0x7FFF;
                            bits = bits + rounding;
                            simd<uint16_t, 64> out = (bits >> 16);
                            block_store<uint16_t, 64>(dst_row + c * 64, out);
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_bf16 error: %s\n", e.what());
        laiath_kernel_fallback_event(0u, 0u);  // K-084 (deleted, no replacement -- see issue #1177) §7: esimd_unsupported, ncols unknown in catch
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD Gated DeltaNet bf16 with f32 persistent state.
//
// Identical math to laiath_esimd_gated_delta_net_bf16 but STATE is kept as f32
// across kernel invocations (the state pointer is float*, not uint16_t*).
// All other inputs (q, k, v, g, beta) and output (dst) remain bf16 (uint16_t*).
//
// Motivation: during AR decode the kernel is called once per token. With bf16
// state, each call truncates the [128,128] state matrix to bf16 on store; over
// hundreds of tokens this compounds precision loss that degrades model output.
// By keeping state as f32 persistently, the truncation is eliminated entirely.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_gated_delta_net_bf16_f32state(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* g, const uint16_t* beta,
    float* state,
    uint16_t* dst,
    int n_tokens, int n_heads, int _n_qk_heads_unused,
    int s_k, int s_v, float scale)
{
    (void)_n_qk_heads_unused;
    if (s_k != 128 || s_v != 128) {
        laiath_kernel_fallback_event(2u, (uint32_t)s_k);  // K-084 (deleted, no replacement -- see issue #1177) §7: esimd_shape
        return -1;
    }

    // Task 2 (state prefetch): same policy as the bf16 variant.
    static int prefetch_cached = -1;
    if (prefetch_cached < 0) {
        const char* s = std::getenv("LAIATH_GDN_PREFETCH");
        prefetch_cached = (s && *s == '1') ? 1 : 0;
    }
    const bool do_prefetch = prefetch_cached != 0;

    try {
        auto& queue = get_queue();
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>(n_heads, THREADS_PER_HEAD),
                    sycl::range<2>(1, THREADS_PER_HEAD)),
                [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;

                    const int h = (int)item.get_global_id(0);
                    const int tid = (int)item.get_local_id(1);

                    // Prefetch f32 state rows (2x64 floats per row; max vec=64).
                    if (do_prefetch) {
                        const float* sp = state + h * HEAD_DIM * HEAD_DIM
                                        + tid * V_PER_THREAD * HEAD_DIM;
                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            xmem::lsc_prefetch<float, 64,
                                xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                sp + vi * HEAD_DIM);
                            xmem::lsc_prefetch<float, 64,
                                xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                sp + vi * HEAD_DIM + 64);
                        }
                    }

                    // State: loaded from f32, accumulated in f32, stored back as f32.
                    simd<float, V_PER_THREAD * HEAD_DIM> cur_state;

                    #pragma unroll
                    for (int vi = 0; vi < V_PER_THREAD; vi++) {
                        int v_idx = tid * V_PER_THREAD + vi;
                        cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) =
                            block_load<float, HEAD_DIM>(state + h * HEAD_DIM * HEAD_DIM + v_idx * HEAD_DIM);
                    }

                    for (int t = 0; t < n_tokens; t++) {
                        const int qk_off = (t * n_heads + h) * HEAD_DIM;
                        const int v_off = (t * n_heads + h) * HEAD_DIM;

                        // Load Q, K from bf16
                        simd<float, HEAD_DIM> q_cur = bf16_load_128(q + qk_off);
                        simd<float, HEAD_DIM> k_cur = bf16_load_128(k + qk_off);

                        // Load g, beta from bf16 scalars
                        float g_val = sycl::exp2(bf16_to_f32(g[t * n_heads + h]) * LOG2E);
                        float beta_val = bf16_to_f32(beta[t * n_heads + h]);

                        // L2 normalize Q and K
                        float q_sq = detail::sum<float, float, HEAD_DIM>(q_cur * q_cur);
                        float k_sq = detail::sum<float, float, HEAD_DIM>(k_cur * k_cur);
                        q_cur = q_cur * (1.0f / sycl::sqrt(q_sq + 1e-12f));
                        k_cur = k_cur * (1.0f / sycl::sqrt(k_sq + 1e-12f));

                        // Load V for this thread's rows
                        simd<float, V_PER_THREAD> v_cur;
                        {
                            simd<uint16_t, V_PER_THREAD> vraw = block_load<uint16_t, V_PER_THREAD>(
                                v + v_off + tid * V_PER_THREAD, properties{alignment<2>});
                            simd<uint32_t, V_PER_THREAD> vbits = vraw;
                            vbits = vbits << 16;
                            v_cur = vbits.template bit_cast_view<float>();
                        }

                        q_cur = q_cur * scale;

                        simd<float, V_PER_THREAD> kv_mem;
                        simd<float, V_PER_THREAD> attn_out;

                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) *= g_val;
                            kv_mem[vi] = detail::sum<float, float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read() * k_cur);
                        }

                        simd<float, V_PER_THREAD> delta = (v_cur - kv_mem) * beta_val;

                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            float d = delta[vi];
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) += k_cur * d;
                            attn_out[vi] = detail::sum<float, float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read() * q_cur);
                        }

                        // Store output as bf16
                        {
                            simd<uint32_t, V_PER_THREAD> obits =
                                attn_out.template bit_cast_view<uint32_t>();
                            obits += ((obits >> 16) & 1) + 0x7FFF;
                            simd<uint16_t, V_PER_THREAD> oraw = (obits >> 16);
                            block_store<uint16_t, V_PER_THREAD>(
                                dst + (t * n_heads + h) * HEAD_DIM + tid * V_PER_THREAD, oraw,
                                properties{alignment<2>});
                        }

                        // No per-token bf16 round-trip: state is f32 persistently.

                        if ((t & 7) == 7) {
                            fence<fence_mask::local_barrier>();
                        }
                    }

                    // Write state back as f32
                    #pragma unroll
                    for (int vi = 0; vi < V_PER_THREAD; vi++) {
                        int v_idx = tid * V_PER_THREAD + vi;
                        block_store<float, HEAD_DIM>(
                            state + h * HEAD_DIM * HEAD_DIM + v_idx * HEAD_DIM,
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM));
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_bf16_f32state error: %s\n", e.what());
        laiath_kernel_fallback_event(0u, 0u);
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_bf16_f32state error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_bf16_f32state unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD Gated DeltaNet bf16 verify variant — emits per-token state snapshots.
//
// Identical math to laiath_esimd_gated_delta_net_bf16 but additionally writes
// `state_per_tok[t]` (bf16, layout [n_tokens, n_heads, s_v, s_k] = same shape
// as state) after each token t's recurrence update. Used by speculative
// decode verify: on rejection we rollback via a cheap D→D memcpy from
// state_per_tok[commit_idx - 1] into the persistent layer state, skipping a
// full fast_batched_verify(committed_prefix) replay.
//
// state_per_tok layout per token = same as `state`:
//   [n_heads, HEAD_DIM (v_dim), HEAD_DIM (k_dim)]  (bf16 = uint16_t)
// Total shape = [n_tokens, n_heads, HEAD_DIM, HEAD_DIM].
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_gated_delta_net_bf16_verify(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* g, const uint16_t* beta,
    uint16_t* state,
    uint16_t* state_per_tok,
    uint16_t* dst,
    int n_tokens, int n_heads, int _n_qk_heads_unused,
    int s_k, int s_v, float scale)
{
    (void)_n_qk_heads_unused;
    if (s_k != 128 || s_v != 128) {
        laiath_kernel_fallback_event(2u, (uint32_t)s_k);  // K-084 (deleted, no replacement -- see issue #1177) §7: esimd_shape
        return -1;
    }

    try {
        auto& queue = get_queue();
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>(n_heads, THREADS_PER_HEAD),
                    sycl::range<2>(1, THREADS_PER_HEAD)),
                [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;

                    const int h = (int)item.get_global_id(0);
                    const int tid = (int)item.get_local_id(1);
                    const int state_head_sz = HEAD_DIM * HEAD_DIM;  // per-head state size

                    simd<float, V_PER_THREAD * HEAD_DIM> cur_state;

                    #pragma unroll
                    for (int vi = 0; vi < V_PER_THREAD; vi++) {
                        int v_idx = tid * V_PER_THREAD + vi;
                        cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) =
                            bf16_load_128(state + h * state_head_sz + v_idx * HEAD_DIM);
                    }

                    for (int t = 0; t < n_tokens; t++) {
                        const int qk_off = (t * n_heads + h) * HEAD_DIM;
                        const int v_off = (t * n_heads + h) * HEAD_DIM;

                        simd<float, HEAD_DIM> q_cur = bf16_load_128(q + qk_off);
                        simd<float, HEAD_DIM> k_cur = bf16_load_128(k + qk_off);

                        float g_val = sycl::exp2(bf16_to_f32(g[t * n_heads + h]) * LOG2E);
                        float beta_val = bf16_to_f32(beta[t * n_heads + h]);

                        float q_sq = detail::sum<float, float, HEAD_DIM>(q_cur * q_cur);
                        float k_sq = detail::sum<float, float, HEAD_DIM>(k_cur * k_cur);
                        q_cur = q_cur * (1.0f / sycl::sqrt(q_sq + 1e-12f));
                        k_cur = k_cur * (1.0f / sycl::sqrt(k_sq + 1e-12f));

                        // Load this thread's V_PER_THREAD contiguous rows with ONE
                        // sub-dword block_load instead of V_PER_THREAD scalar u16
                        // gathers (scalar 2-byte loads take the slow sub-dword path
                        // on Xe2; one block_load issues a single coalesced send).
                        simd<float, V_PER_THREAD> v_cur;
                        {
                            simd<uint16_t, V_PER_THREAD> vraw = block_load<uint16_t, V_PER_THREAD>(
                                v + v_off + tid * V_PER_THREAD, properties{alignment<2>});
                            simd<uint32_t, V_PER_THREAD> vbits = vraw;
                            vbits = vbits << 16;
                            v_cur = vbits.template bit_cast_view<float>();
                        }

                        q_cur = q_cur * scale;

                        simd<float, V_PER_THREAD> kv_mem;
                        simd<float, V_PER_THREAD> attn_out;

                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) *= g_val;
                            kv_mem[vi] = detail::sum<float, float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read() * k_cur);
                        }

                        simd<float, V_PER_THREAD> delta = (v_cur - kv_mem) * beta_val;

                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            float d = delta[vi];
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) += k_cur * d;
                            attn_out[vi] = detail::sum<float, float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read() * q_cur);
                        }

                        // ONE sub-dword block_store (f32→bf16 RTE) instead of
                        // V_PER_THREAD scalar u16 scatters (slow sub-dword path).
                        {
                            simd<uint32_t, V_PER_THREAD> obits =
                                attn_out.template bit_cast_view<uint32_t>();
                            obits += ((obits >> 16) & 1) + 0x7FFF;
                            simd<uint16_t, V_PER_THREAD> oraw = (obits >> 16);
                            block_store<uint16_t, V_PER_THREAD>(
                                dst + (t * n_heads + h) * HEAD_DIM + tid * V_PER_THREAD, oraw,
                                properties{alignment<2>});
                        }

                        // Per-token bf16 round-trip on state (numerical parity
                        // with the M sequential single-token calls). The
                        // rounded bits are ALSO what we stash into
                        // state_per_tok[t], so a subsequent rollback read is
                        // bit-identical to a fresh bf16 state load.
                        // Apply the round-trip to every token (we want the
                        // captured state_per_tok[t] to be the *bf16-rounded*
                        // version so that rollback loads match what a fresh
                        // run at `t` would see). For the last token, the
                        // post-loop writeback to `state` also uses the same
                        // bf16-rounded value.
                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            simd<float, HEAD_DIM> row =
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read();
                            simd<uint32_t, HEAD_DIM> bits =
                                row.template bit_cast_view<uint32_t>();
                            simd<uint32_t, HEAD_DIM> rounding = ((bits >> 16) & 1) + 0x7FFF;
                            bits = bits + rounding;
                            bits = bits & 0xFFFF0000u;
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) =
                                bits.template bit_cast_view<float>();

                            // Write per-token snapshot (bf16) via block_store<uint16_t, 64> × 2
                            int v_idx = tid * V_PER_THREAD + vi;
                            uint16_t* slice = state_per_tok
                                + (size_t)t * n_heads * state_head_sz
                                + h * state_head_sz
                                + v_idx * HEAD_DIM;
                            simd<float, HEAD_DIM> row_tmp =
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read();
                            simd<uint32_t, HEAD_DIM> out_bits =
                                row_tmp.template bit_cast_view<uint32_t>();
                            for (int c = 0; c < 2; c++) {
                                simd<uint16_t, 64> out =
                                    (out_bits.template select<64, 1>(c * 64) >> 16);
                                block_store<uint16_t, 64>(slice + c * 64, out);
                            }
                        }

                        if ((t & 7) == 7) {
                            fence<fence_mask::local_barrier>();
                        }
                    }

                    // Write final state back as bf16 (for the always-committed
                    // final position). Each lane already holds the
                    // bf16-rounded bits in cur_state (applied above).
                    #pragma unroll
                    for (int vi = 0; vi < V_PER_THREAD; vi++) {
                        int v_idx = tid * V_PER_THREAD + vi;
                        uint16_t* dst_row = state + h * state_head_sz + v_idx * HEAD_DIM;
                        simd<float, HEAD_DIM> row_tmp =
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read();
                        simd<uint32_t, HEAD_DIM> bits =
                            row_tmp.template bit_cast_view<uint32_t>();
                        for (int c = 0; c < 2; c++) {
                            simd<uint16_t, 64> out = (bits.template select<64, 1>(c * 64) >> 16);
                            block_store<uint16_t, 64>(dst_row + c * 64, out);
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_bf16_verify error: %s\n", e.what());
        laiath_kernel_fallback_event(0u, 0u);  // K-084 (deleted, no replacement -- see issue #1177) §7: esimd_unsupported, ncols unknown in catch
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_bf16_verify error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_bf16_verify unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD Gated DeltaNet VERIFY variant with F32 PERSISTENT STATE (#819/#824
// parity for MTP verify). Same math and per-token snapshot semantics as
// `laiath_esimd_gated_delta_net_bf16_verify`, but the recurrent [128,128]
// state CARRIER is f32 (state pointer is float*, not uint16_t*) — NO per-token
// bf16 round-trip. This makes MTP batched verify carry the recurrent state at
// the SAME precision as the AR decode/prefill path (which uses the f32-state
// kernel `_bf16_f32state` after #819). The old bf16-carrier verify kernel
// diverged from AR by exactly the per-token truncation, flipping near-tie
// argmaxes (BFCL agent-client "tool_call without </think>" leak).
//
// Per-token snapshots `state_per_tok[t]` are also written as f32 (the buffer
// is float*), so a rollback into the f32 state shadow restores the recurrent
// carrier bit-exactly — no truncation is reintroduced at a rollback boundary.
// Inputs q/k/v/g/beta and output dst stay bf16 (per-position, non-compounding).
//
// state / state_per_tok layout (f32):
//   state         = [n_heads, HEAD_DIM (v), HEAD_DIM (k)]
//   state_per_tok = [n_tokens, n_heads, HEAD_DIM, HEAD_DIM]
//
// WP-P5a: the body is a `kSnap` template shared by two exports.
//   * `_verify_f32state`    (legacy)  = kSnap=true, state_in == state_out.
//   * `_verify_f32state_io` (P5a)     = separate state_in / state_out;
//     state_per_tok == nullptr selects kSnap=false (no snapshot stores, no
//     snapshot fence). Same per-token math; work split is (head, tid) only
//     and the token loop is sequential, so token t depends only on tokens
//     <= t and nothing depends on n_tokens -> a replay with n_tokens=c+1
//     reproduces snapshot[c] and dst rows 0..c byte-for-byte.
// Aliasing: each work-item loads ONLY its own V_PER_THREAD state rows of its
// head at kernel start and stores the SAME rows at kernel end, so
// state_out == state_in (in place) is race-free. Partial overlap between
// state_in and state_out is NOT supported (must be equal or disjoint).
// state_per_tok and dst must not alias any input.
// ============================================================================
template <bool kSnap>
static int gdn_bf16_verify_f32state_launch(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* g, const uint16_t* beta,
    const float* state_in,
    float* state_out,
    float* state_per_tok,
    uint16_t* dst,
    int n_tokens, int n_heads,
    int s_k, int s_v, float scale)
{
    if (s_k != 128 || s_v != 128) {
        laiath_kernel_fallback_event(2u, (uint32_t)s_k);  // K-084 (deleted, no replacement -- see issue #1177) §7: esimd_shape
        return -1;
    }

    try {
        auto& queue = get_queue();
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>(n_heads, THREADS_PER_HEAD),
                    sycl::range<2>(1, THREADS_PER_HEAD)),
                [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;

                    const int h = (int)item.get_global_id(0);
                    const int tid = (int)item.get_local_id(1);
                    const int state_head_sz = HEAD_DIM * HEAD_DIM;  // per-head state size

                    // State: loaded from f32, accumulated in f32, stored back f32.
                    simd<float, V_PER_THREAD * HEAD_DIM> cur_state;

                    #pragma unroll
                    for (int vi = 0; vi < V_PER_THREAD; vi++) {
                        int v_idx = tid * V_PER_THREAD + vi;
                        cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) =
                            block_load<float, HEAD_DIM>(state_in + h * state_head_sz + v_idx * HEAD_DIM);
                    }

                    for (int t = 0; t < n_tokens; t++) {
                        const int qk_off = (t * n_heads + h) * HEAD_DIM;
                        const int v_off = (t * n_heads + h) * HEAD_DIM;

                        simd<float, HEAD_DIM> q_cur = bf16_load_128(q + qk_off);
                        simd<float, HEAD_DIM> k_cur = bf16_load_128(k + qk_off);

                        float g_val = sycl::exp2(bf16_to_f32(g[t * n_heads + h]) * LOG2E);
                        float beta_val = bf16_to_f32(beta[t * n_heads + h]);

                        float q_sq = detail::sum<float, float, HEAD_DIM>(q_cur * q_cur);
                        float k_sq = detail::sum<float, float, HEAD_DIM>(k_cur * k_cur);
                        q_cur = q_cur * (1.0f / sycl::sqrt(q_sq + 1e-12f));
                        k_cur = k_cur * (1.0f / sycl::sqrt(k_sq + 1e-12f));

                        simd<float, V_PER_THREAD> v_cur;
                        {
                            simd<uint16_t, V_PER_THREAD> vraw = block_load<uint16_t, V_PER_THREAD>(
                                v + v_off + tid * V_PER_THREAD, properties{alignment<2>});
                            simd<uint32_t, V_PER_THREAD> vbits = vraw;
                            vbits = vbits << 16;
                            v_cur = vbits.template bit_cast_view<float>();
                        }

                        q_cur = q_cur * scale;

                        simd<float, V_PER_THREAD> kv_mem;
                        simd<float, V_PER_THREAD> attn_out;

                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) *= g_val;
                            kv_mem[vi] = detail::sum<float, float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read() * k_cur);
                        }

                        simd<float, V_PER_THREAD> delta = (v_cur - kv_mem) * beta_val;

                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            float d = delta[vi];
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) += k_cur * d;
                            attn_out[vi] = detail::sum<float, float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read() * q_cur);
                        }

                        // Output as bf16 (f32→bf16 RTE) — unchanged from bf16 verify.
                        {
                            simd<uint32_t, V_PER_THREAD> obits =
                                attn_out.template bit_cast_view<uint32_t>();
                            obits += ((obits >> 16) & 1) + 0x7FFF;
                            simd<uint16_t, V_PER_THREAD> oraw = (obits >> 16);
                            block_store<uint16_t, V_PER_THREAD>(
                                dst + (t * n_heads + h) * HEAD_DIM + tid * V_PER_THREAD, oraw,
                                properties{alignment<2>});
                        }

                        // Per-token snapshot as f32 — NO bf16 round-trip into
                        // cur_state (state carried f32 across the chunk to match
                        // the AR f32-state path). The snapshot is the exact f32
                        // recurrent state after committing token t, so rollback
                        // into the f32 state shadow is bit-exact.
                        if constexpr (kSnap) {
                            #pragma unroll
                            for (int vi = 0; vi < V_PER_THREAD; vi++) {
                                int v_idx = tid * V_PER_THREAD + vi;
                                float* slice = state_per_tok
                                    + (size_t)t * n_heads * state_head_sz
                                    + h * state_head_sz
                                    + v_idx * HEAD_DIM;
                                block_store<float, HEAD_DIM>(
                                    slice, cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM));
                            }

                            if ((t & 7) == 7) {
                                fence<fence_mask::local_barrier>();
                            }
                        }
                    }

                    // Write final state as f32 (for the always-committed
                    // final position). Matches state_per_tok[n_tokens-1].
                    // Same rows this work-item loaded -> in-place safe.
                    #pragma unroll
                    for (int vi = 0; vi < V_PER_THREAD; vi++) {
                        int v_idx = tid * V_PER_THREAD + vi;
                        block_store<float, HEAD_DIM>(
                            state_out + h * state_head_sz + v_idx * HEAD_DIM,
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM));
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_bf16_verify_f32state error: %s\n", e.what());
        laiath_kernel_fallback_event(0u, 0u);
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_bf16_verify_f32state error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_bf16_verify_f32state unknown foreign exception\n");
        return -3;
    }
}

// Legacy export: in-place state, snapshots always on. Unchanged contract.
extern "C" LAIATH_API
int laiath_esimd_gated_delta_net_bf16_verify_f32state(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* g, const uint16_t* beta,
    float* state,
    float* state_per_tok,
    uint16_t* dst,
    int n_tokens, int n_heads, int _n_qk_heads_unused,
    int s_k, int s_v, float scale)
{
    (void)_n_qk_heads_unused;
    return gdn_bf16_verify_f32state_launch<true>(
        q, k, v, g, beta, state, state, state_per_tok, dst,
        n_tokens, n_heads, s_k, s_v, scale);
}

// WP-P5a export: separate state_in / state_out (may be equal, must not
// partially overlap); state_per_tok nullable (nullptr = no snapshots). Serves
// both the no-snapshot DSpark verify and the bit-exact replay on partial
// accept (n_tokens = accept+1 from the untouched pre-verify state).
extern "C" LAIATH_API
int laiath_esimd_gated_delta_net_bf16_verify_f32state_io(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* g, const uint16_t* beta,
    const float* state_in,
    float* state_out,
    float* state_per_tok,
    uint16_t* dst,
    int n_tokens, int n_heads, int _n_qk_heads_unused,
    int s_k, int s_v, float scale)
{
    (void)_n_qk_heads_unused;
    if (state_per_tok != nullptr) {
        return gdn_bf16_verify_f32state_launch<true>(
            q, k, v, g, beta, state_in, state_out, state_per_tok, dst,
            n_tokens, n_heads, s_k, s_v, scale);
    }
    return gdn_bf16_verify_f32state_launch<false>(
        q, k, v, g, beta, state_in, state_out, nullptr, dst,
        n_tokens, n_heads, s_k, s_v, scale);
}

// ============================================================================
// Conv1d decode + SiLU bf16 — multi-token verify variant with per-token state.
//
// Processes M tokens in ONE kernel launch. Replaces the M-call inner loop in
// fast_batched_verify's conv1d stage. Also emits `state_per_tok[M, channels, 3]`
// (bf16) so rollback can restore to any committed position with a D→D memcpy.
//
// Inputs:
//   state         bf16 [channels, 3]  -- initial state (will be overwritten)
//   input         bf16 [M, channels]  -- per-token QKV input
//   weight        f32  [4, channels]  -- conv weights (GGUF layout)
// Outputs:
//   output        bf16 [M, channels]  -- conv1d+SiLU output
//   new_state     bf16 [channels, 3]  -- final state after M tokens
//   state_per_tok bf16 [M, channels, 3]  -- per-token state snapshots
//
// Parallelism: one thread per channel. Each thread sequentially walks M tokens
// keeping a 3-float running state in registers.
// ============================================================================
extern "C" LAIATH_API
int laiath_conv1d_decode_silu_bf16_verify_m(
    const uint16_t* state,
    const uint16_t* input,
    const float* weight,
    uint16_t* output,
    uint16_t* new_state,
    uint16_t* state_per_tok,
    int channels,
    int m)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid = (channels + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int c = item.get_global_id(0);
                    if (c >= channels) return;

                    float w0 = weight[c * 4 + 0];
                    float w1 = weight[c * 4 + 1];
                    float w2 = weight[c * 4 + 2];
                    float w3 = weight[c * 4 + 3];

                    float s0 = bf16_to_f32(state[c * 3 + 0]);
                    float s1 = bf16_to_f32(state[c * 3 + 1]);
                    float s2 = bf16_to_f32(state[c * 3 + 2]);

                    for (int t = 0; t < m; t++) {
                        float v3 = bf16_to_f32(input[t * channels + c]);
                        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * v3;
                        float silu = acc / (1.0f + sycl::exp(-acc));
                        output[t * channels + c] = f32_to_bf16(silu);

                        // Shift: new state = [s1, s2, v3]
                        s0 = s1;
                        s1 = s2;
                        s2 = v3;

                        // Write per-token state snapshot
                        uint16_t* slice = state_per_tok + (size_t)t * channels * 3 + c * 3;
                        slice[0] = f32_to_bf16(s0);
                        slice[1] = f32_to_bf16(s1);
                        slice[2] = f32_to_bf16(s2);
                    }

                    // Final state
                    new_state[c * 3 + 0] = f32_to_bf16(s0);
                    new_state[c * 3 + 1] = f32_to_bf16(s1);
                    new_state[c * 3 + 2] = f32_to_bf16(s2);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_decode_silu_bf16_verify_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_decode_silu_bf16_verify_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] conv1d_decode_silu_bf16_verify_m unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Mega-fuse Stage 2 (verify_m): conv1d_silu + qkv_split_expand + gate +
// beta_sigmoid in ONE kernel submit, with per-token conv-state snapshots.
//
// Grid: 1 work-item per (token, channel). channel ∈ [0, qkv_dim).
// First n_v_heads lanes also compute alpha-gate + beta-sigmoid scalars.
//
// Replaces 3 separate launches per GDN layer per round:
//   * laiath_conv1d_decode_silu_bf16_verify_m
//   * laiath_qkv_split_expand_bf16_m
//   * laiath_gdn_gate_sigmoid_bf16
// → 30 GDN layers × (3-1) saved launches = 60 launches/round saved on MTP.
//
// NOTE: gate_in (alpha) and beta_in are size [m, n_v_heads]. The same grid
// dimension `c < n_v_heads` lanes pick t from the outer loop and write
// per-token gate_out / beta_out.
// ============================================================================
extern "C" LAIATH_API
int laiath_conv1d_silu_split_gate_sigmoid_bf16_verify_m(
    const uint16_t* state,         // [qkv_dim, 3] bf16 (conv state)
    const uint16_t* input,         // [m, qkv_dim] bf16 (QKV from projection)
    const float*    conv_weight,   // [qkv_dim, 4] f32
    uint16_t*       new_state,     // [qkv_dim, 3] bf16 (final state)
    uint16_t*       state_per_tok, // [m, qkv_dim, 3] bf16
    uint16_t*       q_exp,         // [m, n_v_heads, s_k] bf16
    uint16_t*       k_exp,         // [m, n_v_heads, s_k] bf16
    uint16_t*       v,             // [m, n_v_heads, s_k] bf16
    const uint16_t* alpha,         // [m, n_v_heads] bf16
    const float*    ssm_a,         // [n_v_heads] f32
    const float*    dt_bias,       // [n_v_heads] f32
    uint16_t*       gate_out,      // [m, n_v_heads] bf16
    const uint16_t* beta_in,       // [m, n_v_heads] bf16
    uint16_t*       beta_out,      // [m, n_v_heads] bf16
    int n_qk_heads, int n_v_heads, int s_k, int m)
{
    try {
        if (n_qk_heads <= 0 || n_v_heads % n_qk_heads != 0) {
            std::fprintf(stderr, "[LAIATH] laiath_conv1d_silu_split_gate_sigmoid_bf16_verify_m: n_v_heads %d not a multiple of n_qk_heads %d\n",
                         n_v_heads, n_qk_heads);
            return -4;
        }
        auto& q = get_queue();
        const int q_dim = n_qk_heads * s_k;
        const int k_dim = n_qk_heads * s_k;
        const int v_dim = n_v_heads * s_k;
        const int qkv_dim = q_dim + k_dim + v_dim;
        const int exp_dim = n_v_heads * s_k;
        const int rep = n_v_heads / n_qk_heads;   // GDN Q/K expand factor (n_qk_heads>0 guaranteed above)
        constexpr int block = 256;
        int grid = (qkv_dim + block - 1) / block * block;

        // Single 1D grid sized by qkv_dim. Each work-item walks the M tokens
        // serially in t (carries conv state register-resident across t).
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int c = item.get_global_id(0);
                    if (c >= qkv_dim) return;

                    float w0 = conv_weight[c * 4 + 0];
                    float w1 = conv_weight[c * 4 + 1];
                    float w2 = conv_weight[c * 4 + 2];
                    float w3 = conv_weight[c * 4 + 3];

                    float s0 = bf16_to_f32(state[c * 3 + 0]);
                    float s1 = bf16_to_f32(state[c * 3 + 1]);
                    float s2 = bf16_to_f32(state[c * 3 + 2]);

                    for (int t = 0; t < m; t++) {
                        float v3 = bf16_to_f32(input[t * qkv_dim + c]);
                        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * v3;
                        float silu = acc / (1.0f + sycl::exp(-acc));
                        uint16_t silu_bf16 = f32_to_bf16(silu);

                        // Shift conv state: new = [s1, s2, v3]
                        s0 = s1; s1 = s2; s2 = v3;

                        // Per-token state snapshot (for rollback).
                        uint16_t* slice = state_per_tok + (size_t)t * qkv_dim * 3 + c * 3;
                        slice[0] = f32_to_bf16(s0);
                        slice[1] = f32_to_bf16(s1);
                        slice[2] = f32_to_bf16(s2);

                        // Split + expand: route silu(conv) into q_exp / k_exp / v.
                        uint16_t* q_exp_t = q_exp + (size_t)t * exp_dim;
                        uint16_t* k_exp_t = k_exp + (size_t)t * exp_dim;
                        uint16_t* v_t     = v     + (size_t)t * v_dim;
                        if (c < q_dim) {
                            int head = c / s_k;
                            int dim  = c % s_k;
                            for (int r = 0; r < rep; ++r)
                                q_exp_t[(r * n_qk_heads + head) * s_k + dim] = silu_bf16;
                        } else if (c < q_dim + k_dim) {
                            int ck = c - q_dim;
                            int head = ck / s_k;
                            int dim  = ck % s_k;
                            for (int r = 0; r < rep; ++r)
                                k_exp_t[(r * n_qk_heads + head) * s_k + dim] = silu_bf16;
                        } else {
                            v_t[c - q_dim - k_dim] = silu_bf16;
                        }

                        // Per-token gate + sigmoid for first n_v_heads lanes.
                        if (c < n_v_heads) {
                            float a_val = ssm_a[c];
                            float x = bf16_to_f32(alpha[t * n_v_heads + c]) + dt_bias[c];
                            float sp = (x > 20.0f) ? x : sycl::log(1.0f + sycl::exp(x));
                            gate_out[t * n_v_heads + c] = f32_to_bf16(a_val * sp);

                            float b = bf16_to_f32(beta_in[t * n_v_heads + c]);
                            beta_out[t * n_v_heads + c] = f32_to_bf16(1.0f / (1.0f + sycl::exp(-b)));
                        }
                    }

                    // Final state.
                    new_state[c * 3 + 0] = f32_to_bf16(s0);
                    new_state[c * 3 + 1] = f32_to_bf16(s1);
                    new_state[c * 3 + 2] = f32_to_bf16(s2);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_silu_split_gate_sigmoid_bf16_verify_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_silu_split_gate_sigmoid_bf16_verify_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] conv1d_silu_split_gate_sigmoid_bf16_verify_m unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Mega-fuse Stage 2 BATCH-N: same as the M=1 mega-fuse but processes N
// INDEPENDENT sessions in ONE kernel launch.
//
// Per-session conv state is passed as ARRAYS of N base pointers (state_ptrs,
// new_state_ptrs) since each session's conv state lives in its own USM
// allocation (gpu_caches[i].gdn_conv_states_bf16[layer_idx]).
// QKV input, q/k/v outputs, gate_out, alpha, beta are passed as contiguous
// `[N, ...]` buffers — the caller packs them into the [N, dim] scratch
// after the projection step.
// conv_weight, ssm_a, dt_bias remain shared layer constants.
//
// Grid: [N * qkv_dim]. Each work-item handles one (session, lane) pair.
// Math per session is bit-identical to the M=1 mega-fuse — we run the same
// computation N times on independent data.
// ============================================================================
extern "C" LAIATH_API
int laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n(
    const uint16_t* const* state_ptrs,     // N pointers → [qkv_dim, 3] bf16 each
    const uint16_t* input,                 // [N, qkv_dim] bf16   (stride: qkv_dim)
    const float*    conv_weight,           // [qkv_dim, 4] f32 (SHARED)
    uint16_t* const* new_state_ptrs,       // N pointers → [qkv_dim, 3] bf16 each
    uint16_t*       q_exp,                 // [N, n_v_heads, s_k] bf16
    uint16_t*       k_exp,                 // [N, n_v_heads, s_k] bf16
    uint16_t*       v,                     // [N, n_v_heads, s_k] bf16
    const uint16_t* alpha,                 // [N, n_v_heads] bf16
    const float*    ssm_a,                 // [n_v_heads] f32 (SHARED)
    const float*    dt_bias,               // [n_v_heads] f32 (SHARED)
    uint16_t*       gate_out,              // [N, n_v_heads] bf16
    const uint16_t* beta_in,               // [N, n_v_heads] bf16
    uint16_t*       beta_out,              // [N, n_v_heads] bf16
    int n_qk_heads, int n_v_heads, int s_k, int batch_n)
{
    try {
        if (n_qk_heads <= 0 || n_v_heads % n_qk_heads != 0) {
            std::fprintf(stderr, "[LAIATH] laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n: n_v_heads %d not a multiple of n_qk_heads %d\n",
                         n_v_heads, n_qk_heads);
            return -4;
        }
        auto& q = get_queue();
        const int q_dim = n_qk_heads * s_k;
        const int k_dim = n_qk_heads * s_k;
        const int v_dim = n_v_heads * s_k;
        const int qkv_dim = q_dim + k_dim + v_dim;
        const int exp_dim = n_v_heads * s_k;
        const int rep = n_v_heads / n_qk_heads;   // GDN Q/K expand factor (n_qk_heads>0 guaranteed above)
        constexpr int block = 256;
        const int total = batch_n * qkv_dim;
        int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int gid = item.get_global_id(0);
                    if (gid >= total) return;
                    int b = gid / qkv_dim;       // session index
                    int c = gid - b * qkv_dim;   // lane within qkv_dim

                    // Per-session pointers (state via array, others via stride).
                    const uint16_t* state_b     = state_ptrs[b];
                    const uint16_t* input_b     = input     + (size_t)b * qkv_dim;
                    uint16_t*       new_state_b = new_state_ptrs[b];
                    uint16_t*       q_exp_b     = q_exp     + (size_t)b * exp_dim;
                    uint16_t*       k_exp_b     = k_exp     + (size_t)b * exp_dim;
                    uint16_t*       v_b         = v         + (size_t)b * v_dim;
                    const uint16_t* alpha_b     = alpha     + (size_t)b * n_v_heads;
                    uint16_t*       gate_out_b  = gate_out  + (size_t)b * n_v_heads;
                    const uint16_t* beta_in_b   = beta_in   + (size_t)b * n_v_heads;
                    uint16_t*       beta_out_b  = beta_out  + (size_t)b * n_v_heads;

                    // Part A: first n_v_heads lanes per session compute gate + sigmoid.
                    if (c < n_v_heads) {
                        float ssm = ssm_a[c];
                        float x   = bf16_to_f32(alpha_b[c]) + dt_bias[c];
                        float sp  = (x > 20.0f) ? x : sycl::log(1.0f + sycl::exp(x));
                        gate_out_b[c] = f32_to_bf16(ssm * sp);
                        float bv = bf16_to_f32(beta_in_b[c]);
                        beta_out_b[c] = f32_to_bf16(1.0f / (1.0f + sycl::exp(-bv)));
                    }

                    // Part B: conv1d_silu + split + expand for this (session, lane).
                    float v0 = bf16_to_f32(state_b[c * 3 + 0]);
                    float v1 = bf16_to_f32(state_b[c * 3 + 1]);
                    float v2 = bf16_to_f32(state_b[c * 3 + 2]);
                    float v3 = bf16_to_f32(input_b[c]);
                    float acc = conv_weight[c * 4 + 0] * v0
                              + conv_weight[c * 4 + 1] * v1
                              + conv_weight[c * 4 + 2] * v2
                              + conv_weight[c * 4 + 3] * v3;
                    float silu = acc / (1.0f + sycl::exp(-acc));
                    uint16_t silu_bf16 = f32_to_bf16(silu);

                    new_state_b[c * 3 + 0] = f32_to_bf16(v1);
                    new_state_b[c * 3 + 1] = f32_to_bf16(v2);
                    new_state_b[c * 3 + 2] = f32_to_bf16(v3);

                    if (c < q_dim) {
                        int head = c / s_k;
                        int dim  = c % s_k;
                        for (int r = 0; r < rep; ++r)
                            q_exp_b[(r * n_qk_heads + head) * s_k + dim] = silu_bf16;
                    } else if (c < q_dim + k_dim) {
                        int ck = c - q_dim;
                        int head = ck / s_k;
                        int dim  = ck % s_k;
                        for (int r = 0; r < rep; ++r)
                            k_exp_b[(r * n_qk_heads + head) * s_k + dim] = silu_bf16;
                    } else {
                        v_b[c - q_dim - k_dim] = silu_bf16;
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_silu_split_gate_sigmoid_bf16_batch_n error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_silu_split_gate_sigmoid_bf16_batch_n error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] conv1d_silu_split_gate_sigmoid_bf16_batch_n unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// RMSNorm bf16 I/O (weight stays f32) — scalar version for GDN inner norm.
// This is a thin wrapper around the kernel in element_wise.cpp; duplicated
// here to keep the bf16 GDN kernels self-contained.
// ============================================================================
extern "C" LAIATH_API
int laiath_rms_norm_bf16_gdn(
    const uint16_t* x, const float* weight, uint16_t* dst,
    int nrows, int ncols, float eps)
{
    try {
        auto& q = get_queue();
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(nrows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    const int row = item.get_group(0);
                    const auto sg = item.get_sub_group();
                    const int tid = sg.get_local_id()[0];
                    const uint16_t* row_x = x + row * ncols;
                    uint16_t* row_dst = dst + row * ncols;

                    float ss = 0.0f;
                    for (int col = tid; col < ncols; col += WARP_SIZE) {
                        float v = bf16_to_f32(row_x[col]);
                        ss += v * v;
                    }
                    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                        ss += sycl::permute_group_by_xor(sg, ss, offset);
                    }
                    float sc = sycl::rsqrt(ss / (float)ncols + eps);
                    for (int col = tid; col < ncols; col += WARP_SIZE) {
                        float v = bf16_to_f32(row_x[col]);
                        row_dst[col] = f32_to_bf16(v * sc * weight[col]);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] rms_norm_bf16_gdn error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] rms_norm_bf16_gdn error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] rms_norm_bf16_gdn unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// GDN Fuse B: rms_norm_bf16_gdn + swiglu_bf16 fused.
//
// Layout per row (row index over nrows = seq_len * n_v_heads):
//   x[ncols]    bf16 : recurrence output (norm_buf)
//   weight[ncols] f32: ssm_norm weights (per-col)
//   gate[ncols] bf16 : swiglu gate (per-row-col, nrows == seq_len*n_v_heads,
//                      ncols == s_v; total gate size == seq_len * v_dim ==
//                      seq_len * n_v_heads * s_v, matches nrows*ncols).
//
// Output per row:  dst[col] = silu(gate[col]) * (x[col] * rsqrt(ss/ncols + eps)
//                                                        * weight[col])
// One kernel launch instead of (rms_norm_bf16_gdn + swiglu_bf16).
// Matches original semantics: rms_norm writes same `dst` that swiglu's `up`
// reads, then swiglu does `dst = silu(gate) * dst`. Here we produce the
// final value in one pass using the row-level rms scale.
// ============================================================================
extern "C" LAIATH_API
int laiath_rms_norm_swiglu_bf16_gdn(
    const uint16_t* x,       // [nrows, ncols] bf16 (recurrence output)
    const float*    weight,  // [ncols] f32 (ssm_norm weights)
    const uint16_t* gate,    // [nrows, ncols] bf16 (SwiGLU gate)
    uint16_t*       dst,     // [nrows, ncols] bf16 (final fused output)
    int nrows, int ncols, float eps)
{
    try {
        auto& q = get_queue();
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(nrows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    const int row = item.get_group(0);
                    const auto sg = item.get_sub_group();
                    const int tid = sg.get_local_id()[0];
                    const uint16_t* row_x    = x    + row * ncols;
                    const uint16_t* row_gate = gate + row * ncols;
                    uint16_t*       row_dst  = dst  + row * ncols;

                    // Pass 1: sum of squares (warp-reduced via xor-shuffle).
                    float ss = 0.0f;
                    for (int col = tid; col < ncols; col += WARP_SIZE) {
                        float v = bf16_to_f32(row_x[col]);
                        ss += v * v;
                    }
                    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                        ss += sycl::permute_group_by_xor(sg, ss, offset);
                    }
                    float sc = sycl::rsqrt(ss / (float)ncols + eps);

                    // Pass 2: normalize + SwiGLU in one store.
                    for (int col = tid; col < ncols; col += WARP_SIZE) {
                        float v = bf16_to_f32(row_x[col]);
                        float normed = v * sc * weight[col];
                        float g = bf16_to_f32(row_gate[col]);
                        float silu_g = g / (1.0f + sycl::exp(-g));
                        row_dst[col] = f32_to_bf16(silu_g * normed);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] rms_norm_swiglu_bf16_gdn error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] rms_norm_swiglu_bf16_gdn error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] rms_norm_swiglu_bf16_gdn unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// Round-31 GDN Fuse B': rms_norm + swiglu fused — F32 variant.
//
// F32 mirror of laiath_rms_norm_swiglu_bf16_gdn above. Used by GDN prefill
// (gdn_post_conv::<F32>) where x and gate are f32 (the recurrence output is
// f32 in the F32 trait path). Replaces (laiath_esimd_rms_norm + laiath_esimd_swiglu)
// = 2 launches per GDN layer with 1 fused launch.
//
// Math is BIT-IDENTICAL to the unfused (rms_norm then swiglu) sequence:
// each row computes ss = sum(x^2), sc = rsqrt(ss/ncols + eps), then
//   dst[col] = silu(gate[col]) * (x[col] * sc * weight[col])
// The only difference vs the original is fewer kernel launches and one
// less round-trip of the f32 dst buffer (no intermediate write+read of
// the rms_norm output before swiglu).
//
// Per Round-25/26: bf16 variant cannot be used here because the F32 GDN
// recurrence (laiath_esimd_gated_delta_net) writes raw f32 not pre-rounded
// to bf16-representable, so converting to bf16 would lose ~3e-3 rel_rms.
// This F32 variant preserves the f32 throughout — bit-identical correctness.
// ============================================================================
extern "C" LAIATH_API
int laiath_rms_norm_swiglu_f32_gdn(
    const float* x,         // [nrows, ncols] f32 (recurrence output)
    const float* weight,    // [ncols] f32 (ssm_norm weights)
    const float* gate,      // [nrows, ncols] f32 (SwiGLU gate)
    float*       dst,       // [nrows, ncols] f32 (final fused output)
    int nrows, int ncols, float eps)
{
    try {
        auto& q = get_queue();
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(nrows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    const int row = item.get_group(0);
                    const auto sg = item.get_sub_group();
                    const int tid = sg.get_local_id()[0];
                    const float* row_x    = x    + row * ncols;
                    const float* row_gate = gate + row * ncols;
                    float*       row_dst  = dst  + row * ncols;

                    // Pass 1: sum of squares (warp-reduced via xor-shuffle).
                    float ss = 0.0f;
                    for (int col = tid; col < ncols; col += WARP_SIZE) {
                        float v = row_x[col];
                        ss += v * v;
                    }
                    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                        ss += sycl::permute_group_by_xor(sg, ss, offset);
                    }
                    float sc = sycl::rsqrt(ss / (float)ncols + eps);

                    // Pass 2: normalize + SwiGLU in one store.
                    for (int col = tid; col < ncols; col += WARP_SIZE) {
                        float v = row_x[col];
                        float normed = v * sc * weight[col];
                        float g = row_gate[col];
                        float silu_g = g / (1.0f + sycl::exp(-g));
                        row_dst[col] = silu_g * normed;
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] rms_norm_swiglu_f32_gdn error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] rms_norm_swiglu_f32_gdn error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] rms_norm_swiglu_f32_gdn unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// CB Phase 4b Step 9: ESIMD Gated DeltaNet bf16 — BATCH-N + multi-M variant.
//
// Each session i runs M_i tokens through the recurrence kernel. The token
// dimension is INTRINSICALLY sequential per (session, head) — each step
// reads the state the previous step wrote — so the M loop lives INSIDE
// each (session, head) workgroup, not on the grid. The session dimension
// IS parallel, so it goes on the outer grid dim.
//
// Grid: [batch_n * n_heads, THREADS_PER_HEAD]. Each workgroup handles one
// (session, head) pair; each thread within the workgroup handles
// V_PER_THREAD rows of that head's state, looping over all M_i tokens.
//
// Args:
//   q,k,v,g,beta:    [M_total, n_heads, dim] flat across sessions
//                    (caller concatenated). Per-session offsets via
//                    `seq_q[]` array passed alongside.
//   state_ptrs:      N pointers, each → [n_heads, HEAD_DIM, HEAD_DIM] bf16
//   seq_q:           [batch_n] i32 — token count per session
//   cumsum:          [batch_n + 1] i32 — prefix-sum offsets (cumsum[0]=0)
//   dst:             [M_total, n_heads, dim] flat across sessions
//
// Math per (session, head, token) is bit-identical to
// `_bf16(n_tokens=seq_q[i])` invoked separately per session. Round-trips
// the state to bf16 between tokens to match `_bf16`'s sequential-call
// equivalence (see comment at the original kernel's per-token round-trip
// block for rationale).
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_gated_delta_net_bf16_batch_n_m(
    const uint16_t* q,                  // [M_total, n_heads, HEAD_DIM] bf16
    const uint16_t* k,                  // [M_total, n_heads, HEAD_DIM] bf16
    const uint16_t* v,                  // [M_total, n_heads, HEAD_DIM] bf16
    const uint16_t* g,                  // [M_total, n_heads]             bf16
    const uint16_t* beta,               // [M_total, n_heads]             bf16
    uint16_t* const* state_ptrs,        // [batch_n] → [n_heads, HEAD_DIM, HEAD_DIM]
    uint16_t*       dst,                // [M_total, n_heads, HEAD_DIM] bf16
    const int*      seq_q,              // [batch_n]
    const int*      cumsum,             // [batch_n + 1] (cumsum[0] = 0)
    int batch_n, int n_heads, int _n_qk_heads_unused,
    int s_k, int s_v, float scale)
{
    (void)_n_qk_heads_unused;
    if (s_k != 128 || s_v != 128) {
        laiath_kernel_fallback_event(2u, (uint32_t)s_k);
        return -1;
    }
    try {
        auto& queue = get_queue();
        const int state_head_sz = HEAD_DIM * HEAD_DIM;
        const int total_groups = batch_n * n_heads;
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>(total_groups, THREADS_PER_HEAD),
                    sycl::range<2>(1, THREADS_PER_HEAD)),
                [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;

                    const int gid = (int)item.get_global_id(0);
                    const int b = gid / n_heads;
                    const int h = gid - b * n_heads;
                    const int tid = (int)item.get_local_id(1);

                    const int m_b = seq_q[b];
                    const int t_off = cumsum[b];

                    // Per-session state base pointer.
                    uint16_t* state_b = state_ptrs[b];

                    // Load this thread's V_PER_THREAD rows of state.
                    simd<float, V_PER_THREAD * HEAD_DIM> cur_state;
                    #pragma unroll
                    for (int vi = 0; vi < V_PER_THREAD; vi++) {
                        int v_idx = tid * V_PER_THREAD + vi;
                        cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) =
                            bf16_load_128(state_b + h * state_head_sz + v_idx * HEAD_DIM);
                    }

                    for (int t_local = 0; t_local < m_b; t_local++) {
                        const int t = t_off + t_local;
                        const int qk_off = (t * n_heads + h) * HEAD_DIM;
                        const int v_off  = qk_off;

                        simd<float, HEAD_DIM> q_cur = bf16_load_128(q + qk_off);
                        simd<float, HEAD_DIM> k_cur = bf16_load_128(k + qk_off);

                        float g_val    = sycl::exp2(bf16_to_f32(g[t * n_heads + h]) * LOG2E);
                        float beta_val = bf16_to_f32(beta[t * n_heads + h]);

                        float q_sq = detail::sum<float, float, HEAD_DIM>(q_cur * q_cur);
                        float k_sq = detail::sum<float, float, HEAD_DIM>(k_cur * k_cur);
                        q_cur = q_cur * (1.0f / sycl::sqrt(q_sq + 1e-12f));
                        k_cur = k_cur * (1.0f / sycl::sqrt(k_sq + 1e-12f));

                        // Load this thread's V_PER_THREAD contiguous rows with ONE
                        // sub-dword block_load instead of V_PER_THREAD scalar u16
                        // gathers (scalar 2-byte loads take the slow sub-dword path
                        // on Xe2; one block_load issues a single coalesced send).
                        simd<float, V_PER_THREAD> v_cur;
                        {
                            simd<uint16_t, V_PER_THREAD> vraw = block_load<uint16_t, V_PER_THREAD>(
                                v + v_off + tid * V_PER_THREAD, properties{alignment<2>});
                            simd<uint32_t, V_PER_THREAD> vbits = vraw;
                            vbits = vbits << 16;
                            v_cur = vbits.template bit_cast_view<float>();
                        }

                        q_cur = q_cur * scale;

                        simd<float, V_PER_THREAD> kv_mem;
                        simd<float, V_PER_THREAD> attn_out;

                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) *= g_val;
                            kv_mem[vi] = detail::sum<float, float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read() * k_cur);
                        }

                        simd<float, V_PER_THREAD> delta = (v_cur - kv_mem) * beta_val;

                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            float d = delta[vi];
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) += k_cur * d;
                            attn_out[vi] = detail::sum<float, float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read() * q_cur);
                        }

                        // Store this thread's V_PER_THREAD outputs with ONE sub-dword
                        // block_store (f32→bf16 RTE), replacing the scalar u16 stores.
                        {
                            simd<uint32_t, V_PER_THREAD> obits =
                                attn_out.template bit_cast_view<uint32_t>();
                            obits += ((obits >> 16) & 1) + 0x7FFF;
                            simd<uint16_t, V_PER_THREAD> oraw = (obits >> 16);
                            block_store<uint16_t, V_PER_THREAD>(
                                dst + (t * n_heads + h) * HEAD_DIM + tid * V_PER_THREAD, oraw,
                                properties{alignment<2>});
                        }

                        // Per-token bf16 round-trip on the state — same as
                        // single-session multi-M kernel; ensures bit-equivalence
                        // to N×single-session-multi-M sequential calls.
                        // Done over the full V_PER_THREAD*HEAD_DIM register in ONE
                        // pass (not a per-row select loop): same bits, fewer region
                        // ops / wider SIMD, lets the allocator keep cur_state hot.
                        if (t_local + 1 < m_b) {
                            simd<uint32_t, V_PER_THREAD * HEAD_DIM> bits =
                                cur_state.template bit_cast_view<uint32_t>();
                            bits += ((bits >> 16) & 1) + 0x7FFF;
                            bits &= 0xFFFF0000u;
                            cur_state = bits.template bit_cast_view<float>();
                        }
                        if ((t_local & 7) == 7) {
                            fence<fence_mask::local_barrier>();
                        }
                    }

                    // Write final state back as bf16.
                    #pragma unroll
                    for (int vi = 0; vi < V_PER_THREAD; vi++) {
                        int v_idx = tid * V_PER_THREAD + vi;
                        uint16_t* dst_row = state_b + h * state_head_sz + v_idx * HEAD_DIM;
                        simd<float, HEAD_DIM> row =
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read();
                        for (int c = 0; c < 2; c++) {
                            simd<uint32_t, 64> bits =
                                row.template select<64, 1>(c * 64).template bit_cast_view<uint32_t>();
                            simd<uint32_t, 64> rounding = ((bits >> 16) & 1) + 0x7FFF;
                            bits = bits + rounding;
                            simd<uint16_t, 64> out = (bits >> 16);
                            block_store<uint16_t, 64>(dst_row + c * 64, out);
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_bf16_batch_n_m error: %s\n", e.what());
        laiath_kernel_fallback_event(0u, 0u);
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_bf16_batch_n_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_bf16_batch_n_m unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// CB Phase 4b: BATCH-N + multi-M GDN recurrence — VERIFY variant. Same math
// as `_batch_n_m` above, additionally writes per-token state snapshots to
// `state_per_tok_ptrs[b][t_local * n_heads * state_head_sz + ...]` so that
// MTP rejection rollback can restore each session's GDN state to any
// committed token via D→D memcpy. Mirrors `_verify_m` (single-session) but
// across N sessions × M tokens with per-session ptr-arrays for both the
// final state and per-token snapshots.
//
// Math per (session, head, token) is bit-identical to `_batch_n_m` — the
// only difference is that we ALSO emit the rounded state to
// `state_per_tok_ptrs[b]` after the per-token round-trip so subsequent
// rollback reads bit-match a fresh re-run at that token.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_gated_delta_net_bf16_batch_n_m_verify(
    const uint16_t* q,                         // [M_total, n_heads, HEAD_DIM] bf16
    const uint16_t* k,                         // [M_total, n_heads, HEAD_DIM] bf16
    const uint16_t* v,                         // [M_total, n_heads, HEAD_DIM] bf16
    const uint16_t* g,                         // [M_total, n_heads]             bf16
    const uint16_t* beta,                      // [M_total, n_heads]             bf16
    uint16_t* const* state_ptrs,               // [batch_n] → [n_heads, HEAD_DIM, HEAD_DIM]
    uint16_t* const* state_per_tok_ptrs,       // [batch_n] → [seq_q[b], n_heads, HEAD_DIM, HEAD_DIM]
    uint16_t*       dst,                       // [M_total, n_heads, HEAD_DIM] bf16
    const int*      seq_q,                     // [batch_n]
    const int*      cumsum,                    // [batch_n + 1] (cumsum[0] = 0)
    int batch_n, int n_heads, int _n_qk_heads_unused,
    int s_k, int s_v, float scale)
{
    (void)_n_qk_heads_unused;
    if (s_k != 128 || s_v != 128) {
        laiath_kernel_fallback_event(2u, (uint32_t)s_k);
        return -1;
    }
    try {
        auto& queue = get_queue();
        const int state_head_sz = HEAD_DIM * HEAD_DIM;
        const int total_groups = batch_n * n_heads;
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>(total_groups, THREADS_PER_HEAD),
                    sycl::range<2>(1, THREADS_PER_HEAD)),
                [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;

                    const int gid = (int)item.get_global_id(0);
                    const int b = gid / n_heads;
                    const int h = gid - b * n_heads;
                    const int tid = (int)item.get_local_id(1);

                    const int m_b = seq_q[b];
                    const int t_off = cumsum[b];

                    uint16_t* state_b = state_ptrs[b];
                    uint16_t* state_per_tok_b = state_per_tok_ptrs[b];

                    simd<float, V_PER_THREAD * HEAD_DIM> cur_state;
                    #pragma unroll
                    for (int vi = 0; vi < V_PER_THREAD; vi++) {
                        int v_idx = tid * V_PER_THREAD + vi;
                        cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) =
                            bf16_load_128(state_b + h * state_head_sz + v_idx * HEAD_DIM);
                    }

                    for (int t_local = 0; t_local < m_b; t_local++) {
                        const int t = t_off + t_local;
                        const int qk_off = (t * n_heads + h) * HEAD_DIM;
                        const int v_off  = qk_off;

                        simd<float, HEAD_DIM> q_cur = bf16_load_128(q + qk_off);
                        simd<float, HEAD_DIM> k_cur = bf16_load_128(k + qk_off);

                        float g_val    = sycl::exp2(bf16_to_f32(g[t * n_heads + h]) * LOG2E);
                        float beta_val = bf16_to_f32(beta[t * n_heads + h]);

                        float q_sq = detail::sum<float, float, HEAD_DIM>(q_cur * q_cur);
                        float k_sq = detail::sum<float, float, HEAD_DIM>(k_cur * k_cur);
                        q_cur = q_cur * (1.0f / sycl::sqrt(q_sq + 1e-12f));
                        k_cur = k_cur * (1.0f / sycl::sqrt(k_sq + 1e-12f));

                        // Load this thread's V_PER_THREAD contiguous rows with ONE
                        // sub-dword block_load instead of V_PER_THREAD scalar u16
                        // gathers (scalar 2-byte loads take the slow sub-dword path
                        // on Xe2; one block_load issues a single coalesced send).
                        simd<float, V_PER_THREAD> v_cur;
                        {
                            simd<uint16_t, V_PER_THREAD> vraw = block_load<uint16_t, V_PER_THREAD>(
                                v + v_off + tid * V_PER_THREAD, properties{alignment<2>});
                            simd<uint32_t, V_PER_THREAD> vbits = vraw;
                            vbits = vbits << 16;
                            v_cur = vbits.template bit_cast_view<float>();
                        }

                        q_cur = q_cur * scale;

                        simd<float, V_PER_THREAD> kv_mem;
                        simd<float, V_PER_THREAD> attn_out;

                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) *= g_val;
                            kv_mem[vi] = detail::sum<float, float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read() * k_cur);
                        }

                        simd<float, V_PER_THREAD> delta = (v_cur - kv_mem) * beta_val;

                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            float d = delta[vi];
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) += k_cur * d;
                            attn_out[vi] = detail::sum<float, float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read() * q_cur);
                        }

                        // ONE sub-dword block_store (f32→bf16 RTE) instead of
                        // V_PER_THREAD scalar u16 scatters (slow sub-dword path).
                        {
                            simd<uint32_t, V_PER_THREAD> obits =
                                attn_out.template bit_cast_view<uint32_t>();
                            obits += ((obits >> 16) & 1) + 0x7FFF;
                            simd<uint16_t, V_PER_THREAD> oraw = (obits >> 16);
                            block_store<uint16_t, V_PER_THREAD>(
                                dst + (t * n_heads + h) * HEAD_DIM + tid * V_PER_THREAD, oraw,
                                properties{alignment<2>});
                        }

                        // Per-token bf16 round-trip on state. Apply for EVERY
                        // token (not just t_local+1<m_b like the non-verify
                        // variant) — we need the rounded state to write into
                        // state_per_tok for each token. The final state writeback
                        // outside the loop also uses these rounded bits.
                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            simd<float, HEAD_DIM> row =
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read();
                            simd<uint32_t, HEAD_DIM> bits =
                                row.template bit_cast_view<uint32_t>();
                            simd<uint32_t, HEAD_DIM> rounding = ((bits >> 16) & 1) + 0x7FFF;
                            bits = bits + rounding;
                            bits = bits & 0xFFFF0000u;
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) =
                                bits.template bit_cast_view<float>();

                            // Write per-token snapshot. Layout: [m_b, n_heads, state_head_sz].
                            int v_idx = tid * V_PER_THREAD + vi;
                            uint16_t* slice = state_per_tok_b
                                + (size_t)t_local * n_heads * state_head_sz
                                + h * state_head_sz
                                + v_idx * HEAD_DIM;
                            simd<float, HEAD_DIM> row_tmp =
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read();
                            simd<uint32_t, HEAD_DIM> out_bits =
                                row_tmp.template bit_cast_view<uint32_t>();
                            for (int c = 0; c < 2; c++) {
                                simd<uint16_t, 64> out =
                                    (out_bits.template select<64, 1>(c * 64) >> 16);
                                block_store<uint16_t, 64>(slice + c * 64, out);
                            }
                        }
                        if ((t_local & 7) == 7) {
                            fence<fence_mask::local_barrier>();
                        }
                    }

                    // Write final state back as bf16 (already rounded above).
                    #pragma unroll
                    for (int vi = 0; vi < V_PER_THREAD; vi++) {
                        int v_idx = tid * V_PER_THREAD + vi;
                        uint16_t* dst_row = state_b + h * state_head_sz + v_idx * HEAD_DIM;
                        simd<float, HEAD_DIM> row =
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read();
                        simd<uint32_t, HEAD_DIM> bits =
                            row.template bit_cast_view<uint32_t>();
                        for (int c = 0; c < 2; c++) {
                            simd<uint16_t, 64> out =
                                (bits.template select<64, 1>(c * 64) >> 16);
                            block_store<uint16_t, 64>(dst_row + c * 64, out);
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_bf16_batch_n_m_verify error: %s\n", e.what());
        laiath_kernel_fallback_event(0u, 0u);
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_bf16_batch_n_m_verify error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_bf16_batch_n_m_verify unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// BATCH-N + multi-M GDN VERIFY variant with F32 PERSISTENT STATE (#819/#824
// parity, N-session). Same math and per-token snapshot semantics as
// `_batch_n_m_verify`, but the recurrent [128,128] carrier is f32 (per-session
// state pointers are float*, not uint16_t*) — NO per-token bf16 round-trip.
// Matches the AR decode/prefill f32-state path so N-session MTP batched verify
// carries the recurrent state at the same precision as AR. Per-token snapshots
// are f32 too, so rollback into the f32 state shadow is bit-exact.
// Inputs q/k/v/g/beta and output dst stay bf16.
//
// FIX7 2a-c1a (reuse before new): this kernel is ALSO the f32-carrier batch-N
// AR recurrence. Call it with seq_q[b] = 1 and `state_per_tok_ptrs == nullptr`
// (or a null entry for session b): the per-token snapshot store is skipped, so
// the step moves exactly the f32 state read+write of the solo
// `laiath_esimd_gated_delta_net_bf16_f32state` and the per-(session, head) math
// is the same op sequence (bit-equal, FAMILY_BITS gdn_ar_f32 in
// tests/gpu_gdn_f32_family_bits_test.rs). No separate `_batch_n_f32state` kernel.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_gated_delta_net_bf16_batch_n_m_verify_f32state(
    const uint16_t* q,                         // [M_total, n_heads, HEAD_DIM] bf16
    const uint16_t* k,                         // [M_total, n_heads, HEAD_DIM] bf16
    const uint16_t* v,                         // [M_total, n_heads, HEAD_DIM] bf16
    const uint16_t* g,                         // [M_total, n_heads]             bf16
    const uint16_t* beta,                      // [M_total, n_heads]             bf16
    float* const* state_ptrs,                  // [batch_n] → [n_heads, HEAD_DIM, HEAD_DIM] f32
    float* const* state_per_tok_ptrs,          // [batch_n] → [seq_q[b], n_heads, HEAD_DIM, HEAD_DIM] f32
    uint16_t*       dst,                       // [M_total, n_heads, HEAD_DIM] bf16
    const int*      seq_q,                     // [batch_n]
    const int*      cumsum,                    // [batch_n + 1] (cumsum[0] = 0)
    int batch_n, int n_heads, int _n_qk_heads_unused,
    int s_k, int s_v, float scale)
{
    (void)_n_qk_heads_unused;
    if (s_k != 128 || s_v != 128) {
        laiath_kernel_fallback_event(2u, (uint32_t)s_k);
        return -1;
    }
    try {
        auto& queue = get_queue();
        const int state_head_sz = HEAD_DIM * HEAD_DIM;
        const int total_groups = batch_n * n_heads;
        // Null sentinel: no snapshot array -> AR step, no per-token store.
        const bool has_snap = (state_per_tok_ptrs != nullptr);
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>(total_groups, THREADS_PER_HEAD),
                    sycl::range<2>(1, THREADS_PER_HEAD)),
                [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;

                    const int gid = (int)item.get_global_id(0);
                    const int b = gid / n_heads;
                    const int h = gid - b * n_heads;
                    const int tid = (int)item.get_local_id(1);

                    const int m_b = seq_q[b];
                    const int t_off = cumsum[b];

                    float* state_b = state_ptrs[b];
                    float* state_per_tok_b = has_snap ? state_per_tok_ptrs[b] : nullptr;

                    simd<float, V_PER_THREAD * HEAD_DIM> cur_state;
                    #pragma unroll
                    for (int vi = 0; vi < V_PER_THREAD; vi++) {
                        int v_idx = tid * V_PER_THREAD + vi;
                        cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) =
                            block_load<float, HEAD_DIM>(state_b + h * state_head_sz + v_idx * HEAD_DIM);
                    }

                    for (int t_local = 0; t_local < m_b; t_local++) {
                        const int t = t_off + t_local;
                        const int qk_off = (t * n_heads + h) * HEAD_DIM;
                        const int v_off  = qk_off;

                        simd<float, HEAD_DIM> q_cur = bf16_load_128(q + qk_off);
                        simd<float, HEAD_DIM> k_cur = bf16_load_128(k + qk_off);

                        float g_val    = sycl::exp2(bf16_to_f32(g[t * n_heads + h]) * LOG2E);
                        float beta_val = bf16_to_f32(beta[t * n_heads + h]);

                        float q_sq = detail::sum<float, float, HEAD_DIM>(q_cur * q_cur);
                        float k_sq = detail::sum<float, float, HEAD_DIM>(k_cur * k_cur);
                        q_cur = q_cur * (1.0f / sycl::sqrt(q_sq + 1e-12f));
                        k_cur = k_cur * (1.0f / sycl::sqrt(k_sq + 1e-12f));

                        simd<float, V_PER_THREAD> v_cur;
                        {
                            simd<uint16_t, V_PER_THREAD> vraw = block_load<uint16_t, V_PER_THREAD>(
                                v + v_off + tid * V_PER_THREAD, properties{alignment<2>});
                            simd<uint32_t, V_PER_THREAD> vbits = vraw;
                            vbits = vbits << 16;
                            v_cur = vbits.template bit_cast_view<float>();
                        }

                        q_cur = q_cur * scale;

                        simd<float, V_PER_THREAD> kv_mem;
                        simd<float, V_PER_THREAD> attn_out;

                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) *= g_val;
                            kv_mem[vi] = detail::sum<float, float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read() * k_cur);
                        }

                        simd<float, V_PER_THREAD> delta = (v_cur - kv_mem) * beta_val;

                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            float d = delta[vi];
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) += k_cur * d;
                            attn_out[vi] = detail::sum<float, float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read() * q_cur);
                        }

                        {
                            simd<uint32_t, V_PER_THREAD> obits =
                                attn_out.template bit_cast_view<uint32_t>();
                            obits += ((obits >> 16) & 1) + 0x7FFF;
                            simd<uint16_t, V_PER_THREAD> oraw = (obits >> 16);
                            block_store<uint16_t, V_PER_THREAD>(
                                dst + (t * n_heads + h) * HEAD_DIM + tid * V_PER_THREAD, oraw,
                                properties{alignment<2>});
                        }

                        // Per-token f32 snapshot — NO round-trip into cur_state.
                        // Skipped for the AR sentinel (uniform per work-group).
                        if (state_per_tok_b != nullptr) {
                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            int v_idx = tid * V_PER_THREAD + vi;
                            float* slice = state_per_tok_b
                                + (size_t)t_local * n_heads * state_head_sz
                                + h * state_head_sz
                                + v_idx * HEAD_DIM;
                            block_store<float, HEAD_DIM>(
                                slice, cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM));
                        }
                        }
                        if ((t_local & 7) == 7) {
                            fence<fence_mask::local_barrier>();
                        }
                    }

                    // Write final state back as f32.
                    #pragma unroll
                    for (int vi = 0; vi < V_PER_THREAD; vi++) {
                        int v_idx = tid * V_PER_THREAD + vi;
                        block_store<float, HEAD_DIM>(
                            state_b + h * state_head_sz + v_idx * HEAD_DIM,
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM));
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_bf16_batch_n_m_verify_f32state error: %s\n", e.what());
        laiath_kernel_fallback_event(0u, 0u);
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_bf16_batch_n_m_verify_f32state error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_bf16_batch_n_m_verify_f32state unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// CB Phase 4b Step 9: conv1d + silu + split + expand bf16 — BATCH-N + multi-M
// variant.
//
// Conv1d depthwise has a per-channel kernel of width K=4 (kernel_size). Each
// output position t reads inputs [t-3, t-2, t-1, t] for that channel. With M
// tokens per session, position t==0 reads from the conv state's 3 history
// taps; positions t>=1 read from in-session previous tokens (and the state's
// last `4-t-1` taps when t < 3).
//
// We implement this exactly like the M=1 mega-fuse but with an explicit
// per-token loop INSIDE each (session, lane) work-item. State updates after
// every token to the new last-3 inputs of this session's stream.
//
// Grid: [batch_n * qkv_dim]. Each work-item runs all M_i tokens for its
// (session, lane). Math per (session, token) is bit-identical to a single
// `_bf16` mega-fuse call — we implement the same arithmetic.
//
// NOTE: `gate_out` and `beta_out` are written ONCE per (session, lane<n_v_heads)
// — they are POSITION-INVARIANT (depend only on alpha[b, head] / beta_in[b, head],
// which are per-token in the input but the existing M=1 kernel uses the
// single-token alpha/beta. For multi-M we write per-token: gate_out and
// beta_out become [M_total, n_v_heads] flat across sessions.
// ============================================================================
extern "C" LAIATH_API
int laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m(
    const uint16_t* const* state_ptrs,     // [batch_n] → [qkv_dim, 3] bf16 each (initial 3 history taps)
    const uint16_t* input,                 // [M_total, qkv_dim] bf16 (flat across sessions)
    const float*    conv_weight,           // [qkv_dim, 4] f32 (SHARED)
    uint16_t* const* new_state_ptrs,       // [batch_n] → [qkv_dim, 3] bf16 each (last 3 input taps post-loop)
    uint16_t*       q_exp,                 // [M_total, n_v_heads, s_k] bf16
    uint16_t*       k_exp,                 // [M_total, n_v_heads, s_k] bf16
    uint16_t*       v,                     // [M_total, n_v_heads, s_k] bf16
    const uint16_t* alpha,                 // [M_total, n_v_heads] bf16
    const float*    ssm_a,                 // [n_v_heads] f32 (SHARED)
    const float*    dt_bias,               // [n_v_heads] f32 (SHARED)
    uint16_t*       gate_out,              // [M_total, n_v_heads] bf16
    const uint16_t* beta_in,               // [M_total, n_v_heads] bf16
    uint16_t*       beta_out,              // [M_total, n_v_heads] bf16
    const int*      seq_q,                 // [batch_n]
    const int*      cumsum,                // [batch_n + 1]
    int n_qk_heads, int n_v_heads, int s_k, int batch_n)
{
    try {
        if (n_qk_heads <= 0 || n_v_heads % n_qk_heads != 0) {
            std::fprintf(stderr, "[LAIATH] laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m: n_v_heads %d not a multiple of n_qk_heads %d\n",
                         n_v_heads, n_qk_heads);
            return -4;
        }
        auto& q = get_queue();
        const int q_dim   = n_qk_heads * s_k;
        const int k_dim   = n_qk_heads * s_k;
        const int v_dim   = n_v_heads * s_k;
        const int qkv_dim = q_dim + k_dim + v_dim;
        const int exp_dim = n_v_heads * s_k;
        const int rep = n_v_heads / n_qk_heads;   // GDN Q/K expand factor (n_qk_heads>0 guaranteed above)
        constexpr int block = 256;
        const int total = batch_n * qkv_dim;
        int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int gid = item.get_global_id(0);
                    if (gid >= total) return;
                    int b = gid / qkv_dim;       // session index
                    int c = gid - b * qkv_dim;   // lane within qkv_dim

                    const int m_b = seq_q[b];
                    const int t_off = cumsum[b];

                    // Per-session pointers.
                    const uint16_t* state_b     = state_ptrs[b];
                    uint16_t*       new_state_b = new_state_ptrs[b];

                    // Load this lane's three history taps from initial state
                    // and prime the rolling window in registers.
                    float h0 = bf16_to_f32(state_b[c * 3 + 0]);
                    float h1 = bf16_to_f32(state_b[c * 3 + 1]);
                    float h2 = bf16_to_f32(state_b[c * 3 + 2]);

                    for (int t_local = 0; t_local < m_b; t_local++) {
                        const int t = t_off + t_local;
                        const uint16_t* input_t = input  + (size_t)t * qkv_dim;
                        uint16_t*       q_exp_t = q_exp  + (size_t)t * exp_dim;
                        uint16_t*       k_exp_t = k_exp  + (size_t)t * exp_dim;
                        uint16_t*       v_t     = v      + (size_t)t * v_dim;
                        const uint16_t* alpha_t   = alpha    + (size_t)t * n_v_heads;
                        uint16_t*       gate_out_t = gate_out + (size_t)t * n_v_heads;
                        const uint16_t* beta_in_t  = beta_in  + (size_t)t * n_v_heads;
                        uint16_t*       beta_out_t = beta_out + (size_t)t * n_v_heads;

                        // Part A: gate + sigmoid for first n_v_heads lanes per token.
                        if (c < n_v_heads) {
                            float ssm = ssm_a[c];
                            float x   = bf16_to_f32(alpha_t[c]) + dt_bias[c];
                            float sp  = (x > 20.0f) ? x : sycl::log(1.0f + sycl::exp(x));
                            gate_out_t[c] = f32_to_bf16(ssm * sp);
                            float bv = bf16_to_f32(beta_in_t[c]);
                            beta_out_t[c] = f32_to_bf16(1.0f / (1.0f + sycl::exp(-bv)));
                        }

                        // Part B: conv1d_silu + split + expand for this (session, lane, t).
                        // Rolling window: [h0, h1, h2, x_t] where h0 is oldest.
                        float x_t = bf16_to_f32(input_t[c]);
                        float acc = conv_weight[c * 4 + 0] * h0
                                  + conv_weight[c * 4 + 1] * h1
                                  + conv_weight[c * 4 + 2] * h2
                                  + conv_weight[c * 4 + 3] * x_t;
                        float silu = acc / (1.0f + sycl::exp(-acc));
                        uint16_t silu_bf16 = f32_to_bf16(silu);

                        if (c < q_dim) {
                            int head = c / s_k;
                            int dim  = c % s_k;
                            for (int r = 0; r < rep; ++r)
                                q_exp_t[(r * n_qk_heads + head) * s_k + dim] = silu_bf16;
                        } else if (c < q_dim + k_dim) {
                            int ck = c - q_dim;
                            int head = ck / s_k;
                            int dim  = ck % s_k;
                            for (int r = 0; r < rep; ++r)
                                k_exp_t[(r * n_qk_heads + head) * s_k + dim] = silu_bf16;
                        } else {
                            v_t[c - q_dim - k_dim] = silu_bf16;
                        }

                        // Roll the window: drop h0, shift, append x_t.
                        h0 = h1;
                        h1 = h2;
                        h2 = x_t;
                    }

                    // Write final 3 history taps back as new_state.
                    new_state_b[c * 3 + 0] = f32_to_bf16(h0);
                    new_state_b[c * 3 + 1] = f32_to_bf16(h1);
                    new_state_b[c * 3 + 2] = f32_to_bf16(h2);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_silu_split_gate_sigmoid_bf16_batch_n_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_silu_split_gate_sigmoid_bf16_batch_n_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] conv1d_silu_split_gate_sigmoid_bf16_batch_n_m unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// PREFILL (seq>1) bf16 conv-chain kernels.
//
// These mirror the f32 seq-major prefill kernels used by the GDN
// "Forward/no-state path" (gdn.rs ~647-842):
//   * laiath_esimd_transpose_seq_chfirst_f32   (esimd_elementwise.cpp:528)
//   * laiath_conv1d_depthwise[_with_state]      (element_wise.cpp:1099/1135)
//   * laiath_esimd_silu                         (esimd_elementwise.cpp:87)
//   * laiath_esimd_qkv_split_expand_seq[_v2]    (esimd_elementwise.cpp:627/814)
//
// Difference vs the existing decode/_batch_n_m bf16 kernels: the decode kernels
// walk one token at a time keeping a 3-tap conv window in registers. For the
// seq=4096 prefill we operate channels-first over the whole sequence at once
// (one launch each), matching the f32 layout so the only difference vs f32 is
// the bf16 round at each store. State/weights stay f32-or-bf16 per the existing
// conventions; activations are bf16 (uint16_t) throughout.
//
// Math identity: with the same bf16-rounded inputs, each kernel below produces
// bit-identical output to the f32 kernel followed by an f32->bf16 round of each
// stored value (accumulate in f32, truncate once RTE at store).
// ============================================================================

// ----------------------------------------------------------------------------
// (1) Seq-major transpose: src[seq, qkv_dim] (bf16) -> dst[qkv_dim, seq] (bf16).
//
// SLM-tiled 64x64 transpose mirroring laiath_esimd_transpose_seq_chfirst_f32.
// This is a PURE DATA MOVE (reshape, no arithmetic), so the SLM tile stages the
// bf16 bits zero-extended to uint32 — NOT widened to f32. The old version
// widened bf16->f32 on load (bits<<16) and re-ROUNDED f32->bf16 on store
// (+0x7FFF RTE); for a transpose that round is a no-op (the value never
// changes) but cost a multiply-add + select per element across the whole tile.
// Staging the raw 16-bit pattern removes that per-element ALU work and the
// double bit-cast, leaving a straight load->SLM->gather->store reshape. The
// inner gather still runs at stride TILE over a 16 KB tile (identical to the
// proven f32 path). bf16 load/store carry properties{alignment<2>} (BUG1: a
// c0*seq*2 base for odd seq is only 2-byte aligned).
// ----------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_esimd_transpose_seq_chfirst_bf16(
    const uint16_t* src, uint16_t* dst, int seq, int qkv_dim)
{
    try {
        auto& queue = get_queue();
        constexpr int TILE = 64;
        constexpr int THREADS_PER_WG = 32;
        constexpr int ROWS_PER_THREAD = 2;
        int tiles_t = (seq + TILE - 1) / TILE;
        int tiles_c = (qkv_dim + TILE - 1) / TILE;
        sycl::range<2> global{(size_t)tiles_c, (size_t)tiles_t * THREADS_PER_WG};
        sycl::range<2> local {(size_t)1,       (size_t)THREADS_PER_WG};

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>(global, local),
                [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    // SLM staging is NATIVE uint16 (not zero-extended to uint32).
                    // The old version widened bf16->uint32 on every load
                    // (simd<uint32,64> w = raw  == 64 sub-reg movs/thread) and
                    // narrowed uint32->uint16 on every store (another 64
                    // movs/thread). For a pure data-move transpose those ~256
                    // movs/thread are dead weight the f32 path never pays — and
                    // they inflate GRF on the JIT (spir64) path that BMG runs,
                    // which is the source of the 4.3x regression vs the f32
                    // kernel. Staging native uint16 removes BOTH conversions:
                    // load->SLM->gather->store all stay 16-bit, so the gathered
                    // column vector IS the output (mirrors the f32 kernel's
                    // gather==store structure). The SLM tile also halves to 8 KB
                    // (2 WGs/XE-core occupancy vs 1). Bit-identical output: the
                    // raw 16-bit pattern is moved verbatim, transposed.
                    // bf16 access keeps alignment<2> (BUG1: a c0*seq base for odd
                    // seq is only 2-byte aligned).
                    constexpr int SLM_ROW = TILE;                 // uint16 per SLM row
                    constexpr int SLM_SIZE = TILE * SLM_ROW * (int)sizeof(uint16_t);
                    slm_init<SLM_SIZE>();

                    int tile_c = (int)it.get_group(0);
                    int tile_t = (int)it.get_group(1);
                    int tid    = (int)it.get_local_id(1);
                    int row_base = tile_t * TILE;
                    int col_base = tile_c * TILE;

                    int r0 = row_base + tid * ROWS_PER_THREAD;
                    int r1 = r0 + 1;
                    if (col_base + TILE <= qkv_dim) {
                        if (r0 < seq) {
                            simd<uint16_t, TILE> raw = block_load<uint16_t, TILE>(
                                src + (uint64_t)r0 * qkv_dim + col_base, properties{alignment<2>});
                            uint32_t slm_off = (uint32_t)((tid * ROWS_PER_THREAD + 0) * SLM_ROW * (int)sizeof(uint16_t));
                            slm_block_store<uint16_t, TILE>(slm_off, raw);
                        }
                        if (r1 < seq) {
                            simd<uint16_t, TILE> raw = block_load<uint16_t, TILE>(
                                src + (uint64_t)r1 * qkv_dim + col_base, properties{alignment<2>});
                            uint32_t slm_off = (uint32_t)((tid * ROWS_PER_THREAD + 1) * SLM_ROW * (int)sizeof(uint16_t));
                            slm_block_store<uint16_t, TILE>(slm_off, raw);
                        }
                    } else {
                        for (int rr = 0; rr < ROWS_PER_THREAD; rr++) {
                            int r = r0 + rr;
                            if (r >= seq) continue;
                            for (int cc = 0; cc < TILE && col_base + cc < qkv_dim; cc++) {
                                uint16_t v = src[(uint64_t)r * qkv_dim + col_base + cc];
                                uint32_t slm_off = (uint32_t)(((tid * ROWS_PER_THREAD + rr) * SLM_ROW + cc) * (int)sizeof(uint16_t));
                                slm_block_store<uint16_t, 1>(slm_off, simd<uint16_t, 1>(v));
                            }
                        }
                    }

                    barrier();

                    // Emit columns: gather a SLM column (stride SLM_ROW uint16)
                    // -> contiguous bf16 block_store. No narrowing: the gathered
                    // uint16 column vector is stored directly.
                    int c0 = col_base + tid * ROWS_PER_THREAD;
                    int c1 = c0 + 1;
                    if (row_base + TILE <= seq) {
                        if (c0 < qkv_dim) {
                            simd<uint32_t, TILE> row_ids(0, 1);
                            simd<uint32_t, TILE> offs = row_ids * (uint32_t)(SLM_ROW * sizeof(uint16_t))
                                                      + (uint32_t)(tid * ROWS_PER_THREAD + 0) * (uint32_t)sizeof(uint16_t);
                            // Explicit mask + zero pass_thru: the offsets-only overload feeds an undefined pass_thru.
                            simd<uint16_t, TILE> out = slm_gather<uint16_t, TILE>(offs, simd_mask<TILE>(1),
                                                                                  simd<uint16_t, TILE>(0));
                            block_store<uint16_t, TILE>(dst + (uint64_t)c0 * seq + row_base, out,
                                                        properties{alignment<2>});
                        }
                        if (c1 < qkv_dim) {
                            simd<uint32_t, TILE> row_ids(0, 1);
                            simd<uint32_t, TILE> offs = row_ids * (uint32_t)(SLM_ROW * sizeof(uint16_t))
                                                      + (uint32_t)(tid * ROWS_PER_THREAD + 1) * (uint32_t)sizeof(uint16_t);
                            // Explicit mask + zero pass_thru: the offsets-only overload feeds an undefined pass_thru.
                            simd<uint16_t, TILE> out = slm_gather<uint16_t, TILE>(offs, simd_mask<TILE>(1),
                                                                                  simd<uint16_t, TILE>(0));
                            block_store<uint16_t, TILE>(dst + (uint64_t)c1 * seq + row_base, out,
                                                        properties{alignment<2>});
                        }
                    } else {
                        for (int cc = 0; cc < ROWS_PER_THREAD; cc++) {
                            int c = c0 + cc;
                            if (c >= qkv_dim) continue;
                            for (int rr = 0; rr < TILE && row_base + rr < seq; rr++) {
                                uint32_t slm_off = (uint32_t)((rr * SLM_ROW + (tid * ROWS_PER_THREAD + cc)) * (int)sizeof(uint16_t));
                                simd<uint16_t, 1> w = slm_block_load<uint16_t, 1>(slm_off);
                                dst[(uint64_t)c * seq + row_base + rr] = w[0];
                            }
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_transpose_seq_chfirst_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_transpose_seq_chfirst_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_transpose_seq_chfirst_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ----------------------------------------------------------------------------
// (2) Depthwise causal conv1d over channels-first [qkv_dim, seq] (bf16).
//
// Mirrors kernel_conv1d_depthwise[_with_state]: per (channel, t) accumulate in
// f32 over kernel_size taps, truncate to bf16 at store. Left taps (src_t < 0)
// read from conv_states[c, hist_len+src_t] (bf16) when has_initial_state != 0,
// else zero. When conv_states != nullptr a second pass writes the last
// hist_len input columns back into conv_states (bf16). Requires seq >= hist_len
// for the writeback (caller routes seq < conv_pad to the host fallback, as in
// the f32 path).
// ----------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_conv1d_depthwise_bf16(
    const uint16_t* input, const float* weight, uint16_t* output,
    int channels, int seq_len, int kernel_size,
    uint16_t* conv_states, int has_initial_state)
{
    try {
        auto& q = get_queue();
        // Tiled ESIMD forward pass. The old kernel ran channels*seq_len threads,
        // each doing kernel_size SCALAR 2-byte loads at stride 1 — uncoalesced
        // and half-width (41 ms/layer at seq=4096). This version gives each
        // thread one channel × a 64-token output tile: it does ONE coalesced
        // block_load of the 64-token span (+ a tiny hist_len halo), widens to
        // f32 once, computes all 64 causal-conv outputs from the in-register
        // window via shifted selects, and does ONE coalesced bf16 block_store.
        // Loads/stores carry properties{alignment<2>} (BUG1). kernel_size is the
        // GDN conv width (typically 4); the halo loop runs kernel_size-1 times.
        constexpr int VL = 64;
        const int hist_len = kernel_size - 1;
        int t_tiles = (seq_len + VL - 1) / VL;
        sycl::range<2> global{(size_t)channels, (size_t)t_tiles};

        const uint16_t* input_c   = input;
        const float*    weight_c  = weight;
        uint16_t*       output_c  = output;
        const uint16_t* states_c  = conv_states;
        const bool      use_state = (conv_states != nullptr && has_initial_state != 0);

        auto fwd_ev = q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>(global, sycl::range<2>{1, 1}),
                [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int c  = (int)item.get_global_id(0);
                    int t0 = (int)item.get_global_id(1) * VL;
                    if (t0 >= seq_len) return;

                    const uint16_t* x = input_c + (uint64_t)c * seq_len;
                    const uint16_t* hst = use_state
                                          ? (states_c + (uint64_t)c * hist_len) : nullptr;

                    // Load the 64-token output window in f32.
                    int tlen = seq_len - t0; if (tlen > VL) tlen = VL;
                    simd<float, VL> cur(0.0f);
                    if (tlen == VL) {
                        simd<uint16_t, VL> raw = block_load<uint16_t, VL>(
                            x + t0, properties{alignment<2>});
                        simd<uint32_t, VL> bits = raw; bits = bits << 16;
                        cur = bits.template bit_cast_view<float>();
                    } else {
                        for (int i = 0; i < tlen; i++)
                            cur[i] = bf16_to_f32(x[t0 + i]);
                    }

                    // acc[i] = sum_k w[k] * value at (t0+i - hist_len + k).
                    // k == hist_len is the current token (cur, no shift); k < hist_len
                    // taps come from earlier tokens: prior block elements, then the
                    // initial conv state for src_t < 0.
                    simd<float, VL> acc = cur * weight_c[c * kernel_size + hist_len];
                    for (int k = 0; k < hist_len; k++) {
                        float wk = weight_c[c * kernel_size + k];
                        int shift = hist_len - k;           // how far back this tap reads
                        simd<float, VL> tap(0.0f);
                        // In-tile contribution: tap[i] = cur[i - shift] for i >= shift.
                        // Vectorized shifted copy (one block move per case) instead
                        // of a per-element scalar insert loop, which generated a
                        // VL-wide mov-storm — the dominant cost in the old kernel.
                        // GDN conv is kernel_size==4 (hist_len==3, shift in 1..3);
                        // those use compile-time-width template selects. Other
                        // kernel_size fall back to the scalar copy (rare path).
                        switch (shift) {
                            case 1: tap.template select<VL - 1, 1>(1) = cur.template select<VL - 1, 1>(0); break;
                            case 2: tap.template select<VL - 2, 1>(2) = cur.template select<VL - 2, 1>(0); break;
                            case 3: tap.template select<VL - 3, 1>(3) = cur.template select<VL - 3, 1>(0); break;
                            default:
                                for (int i = shift; i < VL; i++) tap[i] = cur[i - shift];
                                break;
                        }
                        // Halo: the first `shift` outputs read tokens before t0.
                        for (int i = 0; i < shift && i < VL; i++) {
                            int src_t = t0 + i - shift;     // < t0
                            if (src_t >= 0) {
                                tap[i] = bf16_to_f32(x[src_t]);
                            } else if (hst != nullptr) {
                                int hi = hist_len + src_t;  // index into conv state
                                if (hi >= 0) tap[i] = bf16_to_f32(hst[hi]);
                            }
                        }
                        acc += wk * tap;
                    }

                    // f32 -> bf16 RTE, coalesced store of the active tokens.
                    if (tlen == VL) {
                        simd<uint32_t, VL> bits = acc.template bit_cast_view<uint32_t>();
                        simd<uint32_t, VL> rounding = ((bits >> 16) & 1) + 0x7FFF;
                        bits = bits + rounding;
                        simd<uint16_t, VL> out = (bits >> 16);
                        block_store<uint16_t, VL>(output_c + (uint64_t)c * seq_len + t0, out,
                                                  properties{alignment<2>});
                    } else {
                        for (int i = 0; i < tlen; i++)
                            output_c[(uint64_t)c * seq_len + t0 + i] = f32_to_bf16(acc[i]);
                    }
                });
        });

        // Writeback the last hist_len input columns into conv_states (bf16 copy).
        if (conv_states != nullptr && hist_len > 0) {
            if (seq_len < hist_len) {
                std::fprintf(stderr,
                    "[LAIATH] conv1d_depthwise_bf16: seq_len=%d < hist_len=%d not supported\n",
                    seq_len, hist_len);
                return -2;
            }
            constexpr int wb_block = 256;
            int wb_total = channels * hist_len;
            int wb_grid = (wb_total + wb_block - 1) / wb_block * wb_block;
            q.submit([&](sycl::handler& h) {
                h.depends_on(fwd_ev);
                h.parallel_for(sycl::nd_range<1>(wb_grid, wb_block),
                    [=](sycl::nd_item<1> item) {
                        int idx = item.get_global_id(0);
                        if (idx >= wb_total) return;
                        int c = idx / hist_len;
                        int i = idx % hist_len;
                        // Writeback the INPUT (pre-conv) tail, mirroring the f32
                        // kernel_conv1d_state_writeback. Input is already bf16,
                        // so this is a straight bf16 copy (no re-round).
                        conv_states[(uint64_t)c * hist_len + i] =
                            input[(uint64_t)c * seq_len + (seq_len - hist_len + i)];
                    });
            });
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_depthwise_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_depthwise_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] conv1d_depthwise_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ----------------------------------------------------------------------------
// (3) In-place SiLU over a flat bf16 buffer. Mirrors laiath_esimd_silu but
// bf16 I/O: silu(x) = x / (1 + exp(-x)), accumulate in f32, truncate to bf16.
// ----------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_esimd_silu_bf16(const uint16_t* x, uint16_t* dst, int n)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid = (n + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int i = item.get_global_id(0);
                    if (i >= n) return;
                    float v = bf16_to_f32(x[i]);
                    dst[i] = f32_to_bf16(v / (1.0f + sycl::exp(-v)));
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_silu_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_silu_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_silu_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ----------------------------------------------------------------------------
// (4) Seq-major qkv_split_expand: channels-first [qkv_dim, seq] (bf16) ->
// seq-major q_exp/k_exp [seq, n_v, s_k] and v_out [seq, v_dim] (bf16).
//
// v1 (kept below as laiath_esimd_qkv_split_expand_seq_bf16_v1) owned one
// (head,dim,64-tile) per thread and did a strided 2 KB scatter<uint16_t,64> on
// the dst side — memory-pressure-bound (124 ms/layer at seq=4096). v2 ports the
// f32 SLM-tiled transpose (laiath_esimd_qkv_split_expand_seq_v2): load a 64x64
// src tile coalesced, stage in SLM, emit fully-coalesced contiguous block_stores
// (~13x faster). Pure data move (no arithmetic): SLM stages the 16-bit values
// zero-extended to 32-bit so the inner gather reuses the proven f32 stride-TILE
// gather path; bf16 load/store at the tile edges carry properties{alignment<2>}
// (BUG1: a c*seq*2 base for odd seq is only 2-byte aligned). Q/K reuse the same
// SLM tile to emit both GQA head-halves (n_v = 2*n_qk).
//
// Shared helper: transpose src_ch[n_ch, seq] (bf16) -> dst[seq, dst_row_stride]
// (bf16) at columns [dst_col_base .. +n_ch). dup_col_offset>=0 also writes the
// same tile to [dup_col_offset .. +n_ch) (the duplicated Q/K head-half).
// ----------------------------------------------------------------------------
static int launch_transpose_chfirst_to_seq_bf16(
    sycl::queue& queue,
    const uint16_t* src,
    uint16_t* dst,
    int n_ch,
    int seq,
    int dst_row_stride,
    int dst_col_base,
    int dup_col_offset)
{
    constexpr int TILE = 64;
    constexpr int THREADS_PER_WG = 32;
    constexpr int ROWS_PER_THREAD = 2;
    int tiles_t = (seq + TILE - 1) / TILE;
    int tiles_c = (n_ch + TILE - 1) / TILE;
    sycl::range<2> global{(size_t)tiles_c, (size_t)tiles_t * THREADS_PER_WG};
    sycl::range<2> local {(size_t)1,       (size_t)THREADS_PER_WG};

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                // SLM stages the bf16 bits zero-extended to uint32 (stride TILE),
                // matching the f32 kernel's 16 KB tile + stride-TILE gather.
                constexpr int SLM_SIZE = TILE * TILE * (int)sizeof(uint32_t);
                slm_init<SLM_SIZE>();

                int tile_c  = (int)it.get_group(0);
                int tile_t  = (int)it.get_group(1);
                int tid     = (int)it.get_local_id(1);
                int ch_base = tile_c * TILE;
                int t_base  = tile_t * TILE;

                // Phase 1: load 2 channels x 64 tokens (contiguous bf16) ->
                // zero-extend to uint32 -> SLM[c_in_tile, t_in_tile].
                int c0 = ch_base + tid * ROWS_PER_THREAD;
                int c1 = c0 + 1;
                bool seq_fullrow = (t_base + TILE <= seq);
                if (seq_fullrow) {
                    if (c0 < n_ch) {
                        simd<uint16_t, TILE> raw = block_load<uint16_t, TILE>(
                            src + (uint64_t)c0 * seq + t_base, properties{alignment<2>});
                        simd<uint32_t, TILE> w = raw;
                        uint32_t slm_off = (uint32_t)((tid * ROWS_PER_THREAD + 0) * TILE * (int)sizeof(uint32_t));
                        slm_block_store<uint32_t, TILE>(slm_off, w);
                    }
                    if (c1 < n_ch) {
                        simd<uint16_t, TILE> raw = block_load<uint16_t, TILE>(
                            src + (uint64_t)c1 * seq + t_base, properties{alignment<2>});
                        simd<uint32_t, TILE> w = raw;
                        uint32_t slm_off = (uint32_t)((tid * ROWS_PER_THREAD + 1) * TILE * (int)sizeof(uint32_t));
                        slm_block_store<uint32_t, TILE>(slm_off, w);
                    }
                } else {
                    int t_len = seq - t_base;
                    for (int rr = 0; rr < ROWS_PER_THREAD; rr++) {
                        int c = c0 + rr;
                        if (c >= n_ch) continue;
                        for (int tt = 0; tt < t_len; tt++) {
                            uint32_t v = (uint32_t)src[(uint64_t)c * seq + t_base + tt];
                            uint32_t slm_off = (uint32_t)(((tid * ROWS_PER_THREAD + rr) * TILE + tt) * (int)sizeof(uint32_t));
                            slm_block_store<uint32_t, 1>(slm_off, simd<uint32_t, 1>(v));
                        }
                    }
                }

                barrier();

                // Phase 2: emit 2 tokens. Gather SLM column (stride TILE) -> 64
                // channel values -> narrow uint32->uint16 -> contiguous bf16
                // block_store to dst[t*stride + col_base + ch_base] (+ dup half).
                int t0 = t_base + tid * ROWS_PER_THREAD;
                int t1 = t0 + 1;
                bool ch_fullrow = (ch_base + TILE <= n_ch);
                if (ch_fullrow) {
                    simd<uint32_t, TILE> c_ids(0, 1);
                    simd<uint32_t, TILE> offs0 = c_ids * (uint32_t)(TILE * sizeof(uint32_t))
                                                + (uint32_t)(tid * ROWS_PER_THREAD + 0) * (uint32_t)sizeof(uint32_t);
                    simd<uint32_t, TILE> offs1 = c_ids * (uint32_t)(TILE * sizeof(uint32_t))
                                                + (uint32_t)(tid * ROWS_PER_THREAD + 1) * (uint32_t)sizeof(uint32_t);
                    if (t0 < seq) {
                        simd<uint32_t, TILE> w = slm_gather<uint32_t, TILE>(offs0);
                        simd<uint16_t, TILE> row = w;
                        block_store<uint16_t, TILE>(dst + (uint64_t)t0 * dst_row_stride + dst_col_base + ch_base, row,
                                                    properties{alignment<2>});
                        if (dup_col_offset >= 0)
                            block_store<uint16_t, TILE>(dst + (uint64_t)t0 * dst_row_stride + dup_col_offset + ch_base, row,
                                                        properties{alignment<2>});
                    }
                    if (t1 < seq) {
                        simd<uint32_t, TILE> w = slm_gather<uint32_t, TILE>(offs1);
                        simd<uint16_t, TILE> row = w;
                        block_store<uint16_t, TILE>(dst + (uint64_t)t1 * dst_row_stride + dst_col_base + ch_base, row,
                                                    properties{alignment<2>});
                        if (dup_col_offset >= 0)
                            block_store<uint16_t, TILE>(dst + (uint64_t)t1 * dst_row_stride + dup_col_offset + ch_base, row,
                                                        properties{alignment<2>});
                    }
                } else {
                    int c_len = n_ch - ch_base;
                    for (int tr = 0; tr < ROWS_PER_THREAD; tr++) {
                        int t = t0 + tr;
                        if (t >= seq) continue;
                        for (int cc = 0; cc < c_len; cc++) {
                            uint32_t slm_off = (uint32_t)((cc * TILE + (tid * ROWS_PER_THREAD + tr)) * (int)sizeof(uint32_t));
                            simd<uint32_t, 1> w = slm_block_load<uint32_t, 1>(slm_off);
                            uint16_t v = (uint16_t)w[0];
                            dst[(uint64_t)t * dst_row_stride + dst_col_base + ch_base + cc] = v;
                            if (dup_col_offset >= 0)
                                dst[(uint64_t)t * dst_row_stride + dup_col_offset + ch_base + cc] = v;
                        }
                    }
                }
            });
    });
    return 0;
}

// v1 (scatter-based) — retained as fallback for non-divisible (n_v % n_qk != 0) layouts.
extern "C" LAIATH_API
int laiath_esimd_qkv_split_expand_seq_bf16_v1(
    const uint16_t* src, uint16_t* q_exp, uint16_t* k_exp, uint16_t* v_out,
    int seq, int n_qk, int n_v, int s_k)
{
    try {
        if (n_qk <= 0 || n_v % n_qk != 0) {
            std::fprintf(stderr, "[LAIATH] laiath_esimd_qkv_split_expand_seq_bf16_v1: n_v %d not a multiple of n_qk %d\n",
                         n_v, n_qk);
            return -4;
        }
        auto& queue = get_queue();
        constexpr int EPT = 64;
        int nv_s_k = n_v * s_k;
        int t_tiles = (seq + EPT - 1) / EPT;
        sycl::range<3> global{(size_t)n_v, (size_t)s_k, (size_t)t_tiles};

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<3>(global),
                [=](sycl::id<3> id) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int hh = (int)id[0];
                    int d  = (int)id[1];
                    int t0 = (int)id[2] * EPT;

                    int src_qk = hh % n_qk;
                    int q_ch = src_qk * s_k + d;
                    int k_ch = n_qk * s_k + src_qk * s_k + d;
                    int v_ch = 2 * n_qk * s_k + hh * s_k + d;

                    int dst_off0 = t0 * nv_s_k + hh * s_k + d;
                    simd<uint32_t, EPT> tvec(0, 1);
                    simd<uint32_t, EPT> dst_off_bytes = tvec * (uint32_t)(nv_s_k * sizeof(uint16_t))
                                                     + (uint32_t)(dst_off0 * sizeof(uint16_t));

                    if (t0 + EPT <= seq) {
                        // src row stride is `seq` (uint16). For odd `seq` the
                        // base byte offset ch*seq*2 is only 2-byte aligned, so
                        // the default block_load<uint16_t,64> (DWORD-aligned)
                        // silently mis-loads → corrupted split for non-even seq.
                        // alignment<2> selects the element-aligned load path.
                        simd<uint16_t, EPT> vq = block_load<uint16_t, EPT>(src + (uint64_t)q_ch * seq + t0, properties{alignment<2>});
                        simd<uint16_t, EPT> vk = block_load<uint16_t, EPT>(src + (uint64_t)k_ch * seq + t0, properties{alignment<2>});
                        simd<uint16_t, EPT> vv = block_load<uint16_t, EPT>(src + (uint64_t)v_ch * seq + t0, properties{alignment<2>});
                        scatter<uint16_t, EPT>(q_exp, dst_off_bytes, vq);
                        scatter<uint16_t, EPT>(k_exp, dst_off_bytes, vk);
                        scatter<uint16_t, EPT>(v_out, dst_off_bytes, vv);
                    } else {
                        int tail = seq - t0;
                        for (int i = 0; i < tail; i++) {
                            uint16_t q_v = src[(uint64_t)q_ch * seq + t0 + i];
                            uint16_t k_v = src[(uint64_t)k_ch * seq + t0 + i];
                            uint16_t v_v = src[(uint64_t)v_ch * seq + t0 + i];
                            int dst_off_i = (t0 + i) * nv_s_k + hh * s_k + d;
                            q_exp[dst_off_i] = q_v;
                            k_exp[dst_off_i] = k_v;
                            v_out[dst_off_i] = v_v;
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_qkv_split_expand_seq_bf16_v1 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_qkv_split_expand_seq_bf16_v1 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_qkv_split_expand_seq_bf16_v1 unknown foreign exception\n");
        return -3;
    }
}

// v2 entrypoint (SLM-tiled). Same signature/semantics as v1 and the f32 v2.
// GQA expand: src is channels-first [qkv_dim, seq] with qkv_dim = 2*q_dim + v_dim
// (q_dim=k_dim=n_qk*s_k, v_dim=rep*q_dim=n_v*s_k, rep=n_v/n_qk). q_exp/k_exp are
// [seq, n_v, s_k] with each of the n_qk src heads duplicated to dst heads
// hh, hh+n_qk, hh+2*n_qk, ... (rep copies).
extern "C" LAIATH_API
int laiath_esimd_qkv_split_expand_seq_bf16(
    const uint16_t* src, uint16_t* q_exp, uint16_t* k_exp, uint16_t* v_out,
    int seq, int n_qk, int n_v, int s_k)
{
    try {
        auto& queue = get_queue();
        int q_dim = n_qk * s_k;
        int v_dim = n_v * s_k;
        int rep   = (n_qk > 0) ? (n_v / n_qk) : 0;
        // The SLM-tiled fast path needs only that the dst head axis be an exact
        // tiling of the src head axis (n_v == rep*n_qk); the per-r column ranges
        // are then [r*q_dim, (r+1)*q_dim). Non-divisible layouts fall back to v1.
        // ORDERING IS LOAD-BEARING: `rep < 1` must stay the FIRST operand. n_qk==0
        // yields rep==0 above, so it short-circuits the `n_v % n_qk` divide-by-zero.
        if (rep < 1 || n_v % n_qk != 0) {
            return laiath_esimd_qkv_split_expand_seq_bf16_v1(
                src, q_exp, k_exp, v_out, seq, n_qk, n_v, s_k);
        }

        // V: transpose src_v[v_dim, seq] -> v_out[seq, v_dim]. No duplication.
        int rc = launch_transpose_chfirst_to_seq_bf16(
            queue, src + (uint64_t)2 * q_dim * seq, v_out,
            /*n_ch=*/v_dim, /*seq=*/seq,
            /*dst_row_stride=*/v_dim, /*dst_col_base=*/0, /*dup_col_offset=*/-1);
        if (rc != 0) return rc;

        // Q and K: emit the `rep` tiled copies two-at-a-time, reusing the
        // existing single-launch base+dup capability. ceil(rep/2) launches
        // per tensor.
        for (int r = 0; r < rep; r += 2) {
            int dup = (r + 1 < rep) ? (r + 1) * q_dim : -1;
            rc = launch_transpose_chfirst_to_seq_bf16(
                queue, src, q_exp,
                /*n_ch=*/q_dim, /*seq=*/seq,
                /*dst_row_stride=*/v_dim, /*dst_col_base=*/r * q_dim, /*dup_col_offset=*/dup);
            if (rc != 0) return rc;
            rc = launch_transpose_chfirst_to_seq_bf16(
                queue, src + (uint64_t)q_dim * seq, k_exp,
                /*n_ch=*/q_dim, /*seq=*/seq,
                /*dst_row_stride=*/v_dim, /*dst_col_base=*/r * q_dim, /*dup_col_offset=*/dup);
            if (rc != 0) return rc;
        }
        return rc;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_qkv_split_expand_seq_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_qkv_split_expand_seq_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_qkv_split_expand_seq_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// CB Phase 4b: BATCH-N + multi-M conv1d mega-fuse — VERIFY variant. Same math
// as `_batch_n_m` above plus per-token conv-state snapshots written to
// `state_per_tok_ptrs[b][t_local * qkv_dim * 3 + c * 3 + ..]` so MTP rejection
// rollback can restore the conv depthwise window to any committed token via
// D→D memcpy. Mirrors `_verify_m` (single-session) but per-session.
// ============================================================================
extern "C" LAIATH_API
int laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m_verify(
    const uint16_t* const* state_ptrs,         // [batch_n] → [qkv_dim, 3] bf16
    const uint16_t* input,                     // [M_total, qkv_dim] bf16
    const float*    conv_weight,               // [qkv_dim, 4] f32 (SHARED)
    uint16_t* const* new_state_ptrs,           // [batch_n] → [qkv_dim, 3] bf16
    uint16_t* const* state_per_tok_ptrs,       // [batch_n] → [seq_q[b], qkv_dim, 3] bf16
    uint16_t*       q_exp,                     // [M_total, n_v_heads, s_k] bf16
    uint16_t*       k_exp,                     // [M_total, n_v_heads, s_k] bf16
    uint16_t*       v,                         // [M_total, n_v_heads, s_k] bf16
    const uint16_t* alpha,                     // [M_total, n_v_heads] bf16
    const float*    ssm_a,                     // [n_v_heads] f32 (SHARED)
    const float*    dt_bias,                   // [n_v_heads] f32 (SHARED)
    uint16_t*       gate_out,                  // [M_total, n_v_heads] bf16
    const uint16_t* beta_in,                   // [M_total, n_v_heads] bf16
    uint16_t*       beta_out,                  // [M_total, n_v_heads] bf16
    const int*      seq_q,                     // [batch_n]
    const int*      cumsum,                    // [batch_n + 1]
    int n_qk_heads, int n_v_heads, int s_k, int batch_n)
{
    try {
        if (n_qk_heads <= 0 || n_v_heads % n_qk_heads != 0) {
            std::fprintf(stderr, "[LAIATH] laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m_verify: n_v_heads %d not a multiple of n_qk_heads %d\n",
                         n_v_heads, n_qk_heads);
            return -4;
        }
        auto& q = get_queue();
        const int q_dim   = n_qk_heads * s_k;
        const int k_dim   = n_qk_heads * s_k;
        const int v_dim   = n_v_heads * s_k;
        const int qkv_dim = q_dim + k_dim + v_dim;
        const int exp_dim = n_v_heads * s_k;
        const int rep = n_v_heads / n_qk_heads;   // GDN Q/K expand factor (n_qk_heads>0 guaranteed above)
        constexpr int block = 256;
        const int total = batch_n * qkv_dim;
        int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int gid = item.get_global_id(0);
                    if (gid >= total) return;
                    int b = gid / qkv_dim;
                    int c = gid - b * qkv_dim;

                    const int m_b = seq_q[b];
                    const int t_off = cumsum[b];

                    const uint16_t* state_b           = state_ptrs[b];
                    uint16_t*       new_state_b       = new_state_ptrs[b];
                    uint16_t*       state_per_tok_b   = state_per_tok_ptrs[b];

                    float h0 = bf16_to_f32(state_b[c * 3 + 0]);
                    float h1 = bf16_to_f32(state_b[c * 3 + 1]);
                    float h2 = bf16_to_f32(state_b[c * 3 + 2]);

                    for (int t_local = 0; t_local < m_b; t_local++) {
                        const int t = t_off + t_local;
                        const uint16_t* input_t   = input    + (size_t)t * qkv_dim;
                        uint16_t*       q_exp_t   = q_exp    + (size_t)t * exp_dim;
                        uint16_t*       k_exp_t   = k_exp    + (size_t)t * exp_dim;
                        uint16_t*       v_t       = v        + (size_t)t * v_dim;
                        const uint16_t* alpha_t   = alpha    + (size_t)t * n_v_heads;
                        uint16_t*       gate_out_t = gate_out + (size_t)t * n_v_heads;
                        const uint16_t* beta_in_t  = beta_in  + (size_t)t * n_v_heads;
                        uint16_t*       beta_out_t = beta_out + (size_t)t * n_v_heads;

                        if (c < n_v_heads) {
                            float ssm = ssm_a[c];
                            float x   = bf16_to_f32(alpha_t[c]) + dt_bias[c];
                            float sp  = (x > 20.0f) ? x : sycl::log(1.0f + sycl::exp(x));
                            gate_out_t[c] = f32_to_bf16(ssm * sp);
                            float bv = bf16_to_f32(beta_in_t[c]);
                            beta_out_t[c] = f32_to_bf16(1.0f / (1.0f + sycl::exp(-bv)));
                        }

                        float x_t = bf16_to_f32(input_t[c]);
                        float acc = conv_weight[c * 4 + 0] * h0
                                  + conv_weight[c * 4 + 1] * h1
                                  + conv_weight[c * 4 + 2] * h2
                                  + conv_weight[c * 4 + 3] * x_t;
                        float silu = acc / (1.0f + sycl::exp(-acc));
                        uint16_t silu_bf16 = f32_to_bf16(silu);

                        if (c < q_dim) {
                            int head = c / s_k;
                            int dim  = c % s_k;
                            for (int r = 0; r < rep; ++r)
                                q_exp_t[(r * n_qk_heads + head) * s_k + dim] = silu_bf16;
                        } else if (c < q_dim + k_dim) {
                            int ck = c - q_dim;
                            int head = ck / s_k;
                            int dim  = ck % s_k;
                            for (int r = 0; r < rep; ++r)
                                k_exp_t[(r * n_qk_heads + head) * s_k + dim] = silu_bf16;
                        } else {
                            v_t[c - q_dim - k_dim] = silu_bf16;
                        }

                        // Roll: drop h0, shift, append x_t.
                        h0 = h1;
                        h1 = h2;
                        h2 = x_t;

                        // Per-token conv-state snapshot. Layout per (session, t):
                        // [qkv_dim, 3]; one (h0, h1, h2) tap per channel.
                        uint16_t* slice = state_per_tok_b
                            + (size_t)t_local * qkv_dim * 3
                            + c * 3;
                        slice[0] = f32_to_bf16(h0);
                        slice[1] = f32_to_bf16(h1);
                        slice[2] = f32_to_bf16(h2);
                    }

                    new_state_b[c * 3 + 0] = f32_to_bf16(h0);
                    new_state_b[c * 3 + 1] = f32_to_bf16(h1);
                    new_state_b[c * 3 + 2] = f32_to_bf16(h2);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_silu_split_gate_sigmoid_bf16_batch_n_m_verify error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_silu_split_gate_sigmoid_bf16_batch_n_m_verify error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] conv1d_silu_split_gate_sigmoid_bf16_batch_n_m_verify unknown foreign exception\n");
        return -3;
    }
}
