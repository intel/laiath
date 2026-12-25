// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// LAIATH element-wise SYCL kernels: RMSNorm, SiLU, Add, Mul, SwiGLU.
//
// WARP_SIZE=16 for Intel iGPU.
// RMSNorm: one work-group per row, warp reduction for sum-of-squares.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <cstdio>
#include <cassert>
#include <cstdint>
#include "ffi.h"
#include "exec_ctx.h"
#include "kv_paged_nsess.h"

extern sycl::queue& get_queue();
// Access second queue via FFI helper (avoids C++ name mangling issues)
extern "C" int laiath_gpu_sync_all(void);

// Forward declarations for cross-file kernel calls (same DLL)
extern "C" int laiath_dequant_matvec_q4_k(const void*, const float*, float*, int, int);
extern "C" int laiath_dequant_matvec_q5_k(const void*, const float*, float*, int, int);
extern "C" int laiath_dequant_matvec_q8_0(const void*, const float*, float*, int, int);
extern "C" int laiath_esimd_dequant_matvec_q8_0(const void*, const float*, float*, int, int);
extern "C" int laiath_esimd_dequant_matvec_q6_k(const void*, const float*, float*, int, int);
extern "C" int laiath_dequant_matvec_q4_k_batched(const void*, const int*, long long, const float*, float*, int, int, int);
extern "C" int laiath_dequant_matvec_q4_k_batched_perbatch(const void*, const int*, long long, const float*, float*, int, int, int);
extern "C" int laiath_dequant_matvec_q5_k_batched(const void*, const int*, long long, const float*, float*, int, int, int);
extern "C" int laiath_dequant_matvec_q6_k_batched(const void*, const int*, long long, const float*, float*, int, int, int);
extern "C" int laiath_esimd_dequant_matvec_q5_k_batched(const void*, const int*, long long, const float*, float*, int, int, int);
extern "C" int laiath_esimd_moe_gate_up_swiglu_q4k_batched(const void*, const void*, const int*, long long, long long, const float*, float*, int, int, int);
extern "C" int laiath_esimd_dequant_matvec_q6_k_batched_perbatch(const void*, const int*, long long, const float*, float*, int, int, int);
extern "C" int laiath_esimd_dequant_matvec_q4_k_batched_perbatch(const void*, const int*, long long, const float*, float*, int, int, int);

#define WARP_SIZE 16

// ---------------------------------------------------------------------------
// RMSNorm: dst[i] = x[i] * rsqrt(mean(x^2) + eps) * weight[i]
// One work-group per row. For ncols <= 2048, WARP_SIZE threads suffice.
// ---------------------------------------------------------------------------

static void kernel_rms_norm(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ dst,
    int ncols,
    float eps,
    const sycl::nd_item<1>& item)
{
    const int row = item.get_group(0);
    const auto sg = item.get_sub_group();
    const int tid = sg.get_local_id()[0];

    const float* row_x = x + row * ncols;
    float* row_dst = dst + row * ncols;

    // Phase 1: compute sum of squares
    float ss = 0.0f;
    for (int col = tid; col < ncols; col += WARP_SIZE) {
        float v = row_x[col];
        ss += v * v;
    }

    // Warp reduction
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        ss += sycl::permute_group_by_xor(sg, ss, offset);
    }

    // Broadcast scale to all threads
    float scale = sycl::rsqrt(ss / static_cast<float>(ncols) + eps);

    // Phase 2: normalize and scale by weight
    // GGUF stores norm weights as (1 + original_weight), so no +1 needed here.
    for (int col = tid; col < ncols; col += WARP_SIZE) {
        row_dst[col] = row_x[col] * scale * weight[col];
    }
}

// ---------------------------------------------------------------------------
// SiLU: dst[i] = x[i] / (1 + exp(-x[i]))
// ---------------------------------------------------------------------------

static void kernel_silu(
    const float* __restrict__ x,
    float* __restrict__ dst,
    int n,
    const sycl::nd_item<1>& item)
{
    int i = item.get_global_id(0);
    if (i < n) {
        float v = x[i];
        dst[i] = v / (1.0f + sycl::exp(-v));
    }
}

// ---------------------------------------------------------------------------
// Element-wise Add: dst[i] = a[i] + b[i]
// ---------------------------------------------------------------------------

static void kernel_add(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ dst,
    int n,
    const sycl::nd_item<1>& item)
{
    int i = item.get_global_id(0);
    if (i < n) {
        dst[i] = a[i] + b[i];
    }
}

// ---------------------------------------------------------------------------
// Element-wise Mul: dst[i] = a[i] * b[i]
// ---------------------------------------------------------------------------

static void kernel_mul(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ dst,
    int n,
    const sycl::nd_item<1>& item)
{
    int i = item.get_global_id(0);
    if (i < n) {
        dst[i] = a[i] * b[i];
    }
}

// ---------------------------------------------------------------------------
// SwiGLU: dst[i] = silu(gate[i]) * up[i]
// ---------------------------------------------------------------------------

static void kernel_swiglu(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ dst,
    int n,
    const sycl::nd_item<1>& item)
{
    int i = item.get_global_id(0);
    if (i < n) {
        float g = gate[i];
        float s = g / (1.0f + sycl::exp(-g));
        dst[i] = s * up[i];
    }
}

// ---------------------------------------------------------------------------
// Softmax (row-wise): dst[i] = exp(x[i] - max) / sum(exp(x[j] - max))
// One work-group (WARP_SIZE threads) per row, warp reduction for max and sum.
// ---------------------------------------------------------------------------

// The body is shared through a loader template: `ld(col)` returns the row's input value at `col` as an f32
// (already rounded to f32). kernel_softmax (laiath_softmax) loads `row_x[col]`; laiath_softmax_cols_scaled
// (S4 perf r4, F1) loads `src[col*m + row] * scale`. The max / sum butterflies, sycl::exp and the normalize
// step are the same source for both, so the laiath_softmax instance keeps its bits.
template <typename Load>
static inline void kernel_softmax_body(
    Load ld,
    float* __restrict__ row_dst,
    int ncols,
    const sycl::nd_item<1>& item)
{
    const auto sg = item.get_sub_group();
    const int tid = sg.get_local_id()[0];

    // Phase 1: find row max
    float max_val = -INFINITY;
    for (int col = tid; col < ncols; col += WARP_SIZE) {
        float v = ld(col);
        if (v > max_val) max_val = v;
    }
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        float other = sycl::permute_group_by_xor(sg, max_val, offset);
        if (other > max_val) max_val = other;
    }

    // Phase 2: exp(x - max) and sum
    float sum = 0.0f;
    for (int col = tid; col < ncols; col += WARP_SIZE) {
        float e = sycl::exp(ld(col) - max_val);
        row_dst[col] = e;
        sum += e;
    }
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum += sycl::permute_group_by_xor(sg, sum, offset);
    }

    // Phase 3: normalize
    float inv_sum = 1.0f / sum;
    for (int col = tid; col < ncols; col += WARP_SIZE) {
        row_dst[col] *= inv_sum;
    }
}

static void kernel_softmax(
    const float* __restrict__ x,
    float* __restrict__ dst,
    int ncols,
    const sycl::nd_item<1>& item)
{
    const int row = item.get_group(0);
    const float* row_x = x + row * ncols;
    float* row_dst = dst + row * ncols;
    kernel_softmax_body([=](int col) -> float { return row_x[col]; }, row_dst, ncols, item);
}

// ---------------------------------------------------------------------------
// RoPE (NeoX-style): rotary position embedding with partial rotation.
//
// x: [n_tokens * n_heads, head_dim], positions: [n_tokens]
// For each head, first n_rot dims are rotated in NeoX pairs (i, i + n_rot/2).
// Remaining dims (n_rot..head_dim) are passed through unchanged.
// ---------------------------------------------------------------------------

static void kernel_rope_neox(
    const float* __restrict__ x,
    float* __restrict__ dst,
    const int* __restrict__ positions,
    int head_dim,
    int n_rot,
    int n_heads,
    float theta_base,
    const sycl::nd_item<1>& item)
{
    // One work-item per (token, head, half_rot_dim) triple
    const int half_rot = n_rot / 2;
    const int total = item.get_global_range(0);
    (void)total;

    const int idx = item.get_global_id(0);
    // Decompose idx into (token, head, i) where i < half_rot
    const int heads_half = n_heads * half_rot;
    const int t = idx / heads_half;
    const int rem = idx % heads_half;
    const int h = rem / half_rot;
    const int i = rem % half_rot;

    const int base = (t * n_heads + h) * head_dim;
    const float pos = static_cast<float>(positions[t]);
    const float freq = pos * sycl::pow(theta_base, -2.0f * static_cast<float>(i) / static_cast<float>(n_rot));
    const float cos_t = sycl::cos(freq);
    const float sin_t = sycl::sin(freq);

    const float x0 = x[base + i];
    const float x1 = x[base + i + half_rot];

    dst[base + i]            = x0 * cos_t - x1 * sin_t;
    dst[base + i + half_rot] = x0 * sin_t + x1 * cos_t;
}

// Pass-through kernel for non-rotated dimensions
static void kernel_rope_passthrough(
    const float* __restrict__ x,
    float* __restrict__ dst,
    int head_dim,
    int n_rot,
    int n_heads,
    const sycl::nd_item<1>& item)
{
    const int pass_dims = head_dim - n_rot;
    const int idx = item.get_global_id(0);
    // idx maps to (token*n_heads + head, dim_offset)
    const int th = idx / pass_dims;
    const int d = idx % pass_dims;
    const int base = th * head_dim;
    dst[base + n_rot + d] = x[base + n_rot + d];
}

// ---------------------------------------------------------------------------
// Gemma 4 proportional RoPE rotation kernel.
//
// Difference from `kernel_rope_neox`:
//   - Pairs are (i, i + head_dim/2), NOT (i, i + n_rot/2). For Gemma 4 FA
//     layers (head_dim=512, n_rot=128), partner offset is 256 not 64.
//   - Frequency exponent denominator is head_dim, NOT n_rot:
//     `freq = pos * theta^(-2i/head_dim)` for i in [0, n_rot/2).
//   - Dims `i in [n_rot/2, head_dim/2)` use identity rotation
//     (cos=1, sin=0) — implemented as a separate identity-pair pass.
//
// Matches vLLM `Gemma4RotaryEmbedding` (gemma4_rope.py): inv_freq has
// n_rot/2 non-zero entries followed by (head_dim - n_rot)/2 zeros, and
// the underlying RotaryEmbedding base applies neox-style pair rotation
// with rotary_dim = head_size (= head_dim).
//
// `theta_base` here is the ORIGINAL theta (e.g. 1e6 for Gemma 4 FA),
// NOT the substituted theta. The kernel uses `head_dim` as denominator
// directly.
// ---------------------------------------------------------------------------
static void kernel_rope_neox_proportional(
    const float* __restrict__ x,
    float* __restrict__ dst,
    const int* __restrict__ positions,
    int head_dim,
    int n_rot,
    int n_heads,
    float theta_base,
    const sycl::nd_item<1>& item)
{
    // One work-item per (token, head, dim_pair) where dim_pair < head_dim/2
    // covers BOTH rotated [0, n_rot/2) and identity [n_rot/2, head_dim/2).
    const int half_head = head_dim / 2;
    const int half_rot  = n_rot / 2;
    const int idx = item.get_global_id(0);

    // Decompose idx into (token, head, i)
    const int heads_half = n_heads * half_head;
    const int t = idx / heads_half;
    const int rem = idx % heads_half;
    const int h = rem / half_head;
    const int i = rem % half_head;

    const int base = (t * n_heads + h) * head_dim;
    const float pos = static_cast<float>(positions[t]);

    float cos_t, sin_t;
    if (i < half_rot) {
        // Rotated dim. Exponent denominator = head_dim (proportional).
        const float freq = pos * sycl::pow(theta_base,
            -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
        cos_t = sycl::cos(freq);
        sin_t = sycl::sin(freq);
    } else {
        // Identity rotation (inv_freq[i] = 0 → cos=1, sin=0).
        cos_t = 1.0f;
        sin_t = 0.0f;
    }

    const float x0 = x[base + i];
    const float x1 = x[base + i + half_head];
    dst[base + i]            = x0 * cos_t - x1 * sin_t;
    dst[base + i + half_head] = x0 * sin_t + x1 * cos_t;
}

// FFI entry for proportional RoPE (Gemma 4 FA layers).
extern "C" LAIATH_API
int laiath_rope_neox_proportional(
    const float* x, float* dst, const int* positions,
    int n_tokens, int n_heads, int head_dim, int n_rot, float theta_base)
{
    try {
        auto& q = get_queue();
        const int half_head = head_dim / 2;
        const int total = n_tokens * n_heads * half_head;
        constexpr int block = 256;
        int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    if (item.get_global_id(0) < static_cast<unsigned>(total))
                        kernel_rope_neox_proportional(x, dst, positions,
                            head_dim, n_rot, n_heads, theta_base, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] rope_neox_proportional error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] rope_neox_proportional std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] rope_neox_proportional unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Sigmoid: dst[i] = 1 / (1 + exp(-x[i]))
// ---------------------------------------------------------------------------

static void kernel_sigmoid(
    const float* __restrict__ x,
    float* __restrict__ dst,
    int n,
    const sycl::nd_item<1>& item)
{
    int i = item.get_global_id(0);
    if (i < n) {
        dst[i] = 1.0f / (1.0f + sycl::exp(-x[i]));
    }
}

// ---------------------------------------------------------------------------
// Softplus: dst[i] = log(1 + exp(x[i]))
// ---------------------------------------------------------------------------

static void kernel_softplus(
    const float* __restrict__ x,
    float* __restrict__ dst,
    int n,
    const sycl::nd_item<1>& item)
{
    int i = item.get_global_id(0);
    if (i < n) {
        float v = x[i];
        // Numerically stable: for large x, softplus(x) ≈ x
        dst[i] = (v > 20.0f) ? v : sycl::log(1.0f + sycl::exp(v));
    }
}

// ---------------------------------------------------------------------------
// Depthwise causal conv1d.
// input: [channels, seq_len], weight: [channels, kernel_size]
// output: [channels, seq_len]
// Causal: left-padded with zeros. For each position t:
//   out[c, t] = sum_{k=0}^{K-1} weight[c, k] * input[c, t - K + 1 + k]
// where out-of-bounds input values are 0.
// ---------------------------------------------------------------------------

static void kernel_conv1d_depthwise(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int channels,
    int seq_len,
    int kernel_size,
    const sycl::nd_item<1>& item)
{
    const int idx = item.get_global_id(0);
    const int total = channels * seq_len;
    if (idx >= total) return;

    const int c = idx / seq_len;
    const int t = idx % seq_len;

    float acc = 0.0f;
    const float* w = weight + c * kernel_size;
    const float* x = input + c * seq_len;

    for (int k = 0; k < kernel_size; ++k) {
        int src_t = t - kernel_size + 1 + k;
        if (src_t >= 0) {
            acc += w[k] * x[src_t];
        }
    }

    output[idx] = acc;
}

// ---------------------------------------------------------------------------
// Depthwise causal conv1d with pre-session conv history (for
// radix-hit suffix replay).
//
// Forward pass: same math as kernel_conv1d_depthwise, but out-of-bounds
// left taps (src_t < 0) read from `conv_states[c, hist_len + src_t]`
// when has_initial_state != 0. `hist_len = kernel_size - 1`.
// ---------------------------------------------------------------------------

static void kernel_conv1d_depthwise_with_state(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    const float* __restrict__ conv_states, // may be nullptr
    int channels,
    int seq_len,
    int kernel_size,
    int has_initial_state,
    const sycl::nd_item<1>& item)
{
    const int idx = item.get_global_id(0);
    const int total = channels * seq_len;
    if (idx >= total) return;

    const int c = idx / seq_len;
    const int t = idx % seq_len;
    const int hist_len = kernel_size - 1;

    float acc = 0.0f;
    const float* w = weight + c * kernel_size;
    const float* x = input + c * seq_len;
    const float* h = (conv_states != nullptr && has_initial_state != 0)
                         ? (conv_states + c * hist_len)
                         : nullptr;

    for (int k = 0; k < kernel_size; ++k) {
        int src_t = t - kernel_size + 1 + k;
        if (src_t >= 0) {
            acc += w[k] * x[src_t];
        } else if (h != nullptr) {
            int hi = hist_len + src_t;
            if (hi >= 0) {
                acc += w[k] * h[hi];
            }
        }
    }

    output[idx] = acc;
}

// Post-pass for kernel_conv1d_depthwise_with_state: write the last
// `hist_len = kernel_size-1` columns of `input` (pre-conv qkv, the
// kernel's input, not output) into `conv_states` so the next replay can
// resume. Channel-first layout [channels, hist_len]. Requires
// seq_len >= hist_len; for GDN (kernel_size=4, hist_len=3) prefill
// chunks satisfy this (seq=1 takes the separate decode path).
static void kernel_conv1d_state_writeback(
    const float* __restrict__ input,
    float* __restrict__ conv_states,
    int channels,
    int seq_len,
    int hist_len,
    const sycl::nd_item<1>& item)
{
    const int idx = item.get_global_id(0);
    const int total = channels * hist_len;
    if (idx >= total) return;

    const int c = idx / hist_len;
    const int i = idx % hist_len;
    conv_states[c * hist_len + i] = input[c * seq_len + (seq_len - hist_len + i)];
}

// ---------------------------------------------------------------------------
// Repeat KV heads: expand n_src_heads → n_dst_heads by repeating.
// src: [n_tokens, n_src_heads, head_dim]
// dst: [n_tokens, n_dst_heads, head_dim]
// Each src head is copied (n_dst_heads / n_src_heads) times.
// ---------------------------------------------------------------------------

static void kernel_repeat_kv(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int n_tokens,
    int n_src_heads,
    int n_dst_heads,
    int head_dim,
    const sycl::nd_item<1>& item)
{
    const int idx = item.get_global_id(0);
    const int total = n_tokens * n_dst_heads * head_dim;
    if (idx >= total) return;

    // Decompose into (token, dst_head, dim)
    const int dim = idx % head_dim;
    const int tmp = idx / head_dim;
    const int dst_head = tmp % n_dst_heads;
    const int token = tmp / n_dst_heads;

    // Map dst_head → src_head
    const int repeat = n_dst_heads / n_src_heads;
    const int src_head = dst_head / repeat;

    dst[idx] = src[(token * n_src_heads + src_head) * head_dim + dim];
}

// ---------------------------------------------------------------------------
// FFI entry points
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_rms_norm(
    const float* x, const float* weight, float* dst,
    int nrows, int ncols, float eps)
{
    try {
        auto& q = get_queue();
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(nrows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    kernel_rms_norm(x, weight, dst, ncols, eps, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] rms_norm error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] rms_norm std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] rms_norm unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_silu(const float* x, float* dst, int n)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid = (n + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) { kernel_silu(x, dst, n, item); });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] silu error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] silu std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] silu unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_add(const float* a, const float* b, float* dst, int n)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid = (n + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) { kernel_add(a, b, dst, n, item); });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] add error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] add std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] add unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_mul(const float* a, const float* b, float* dst, int n)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid = (n + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) { kernel_mul(a, b, dst, n, item); });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] mul error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] mul std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] mul unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_softmax(const float* x, float* dst, int nrows, int ncols)
{
    try {
        auto& q = get_queue();
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(nrows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    kernel_softmax(x, dst, ncols, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] softmax error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] softmax std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] softmax unknown foreign exception\n");
        return -3;
    }
}

// S4 perf r4 (F1): transpose + scale + row softmax in one launch.
// src is [ns][m] (state-major, as the mix logit GEMM writes it), dst is [m][ns]. Row t of the result is the
// laiath_softmax row of v(c) = src[c*m + t] * scale; the product is rounded to f32 (a named local, and the
// TUs build with -ffp-contract=off) before both the max compare and exp(v - max), exactly as HEAD's
// laiath_esimd_mul_scalar stored it. Bitwise equal per row to
// laiath_transpose_htd_to_thd_f32(src,tmp,ns,m,1) + laiath_esimd_mul_scalar(tmp,scale,ns*m) + laiath_softmax(tmp,dst,m,ns).
// src and dst must not overlap: work-group t reads column t of every state row, other groups write those cells.
extern "C" LAIATH_API
int laiath_softmax_cols_scaled(const float* src, float* dst, int m, int ns, float scale)
{
    if (m <= 0 || ns <= 0) return 0;
    if (!src || !dst) return -4;
    {
        const size_t n = (size_t)m * (size_t)ns;
        const uintptr_t a = reinterpret_cast<uintptr_t>(src), b = reinterpret_cast<uintptr_t>(dst);
        if (a < b + n * sizeof(float) && b < a + n * sizeof(float)) {
            std::fprintf(stderr, "[LAIATH] softmax_cols_scaled: src and dst overlap\n");
            return -4;
        }
    }
    try {
        auto& q = get_queue();
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>((size_t)m * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    const int row = item.get_group(0);
                    const float* col0 = src + row;
                    float* row_dst = dst + (size_t)row * ns;
                    kernel_softmax_body(
                        [=](int col) -> float {
                            const float v = col0[(size_t)col * m] * scale;
                            return v;
                        },
                        row_dst, ns, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] softmax_cols_scaled error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] softmax_cols_scaled std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] softmax_cols_scaled unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_rope_neox(
    const float* x, float* dst, const int* positions,
    int n_tokens, int n_heads, int head_dim, int n_rot, float theta_base)
{
    try {
        auto& q = get_queue();
        const int half_rot = n_rot / 2;

        // Launch rotation kernel: one work-item per (token, head, half_rot_dim)
        const int rot_total = n_tokens * n_heads * half_rot;
        constexpr int block = 256;
        int grid_rot = (rot_total + block - 1) / block * block;

        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid_rot, block),
                [=](sycl::nd_item<1> item) {
                    if (item.get_global_id(0) < static_cast<unsigned>(rot_total))
                        kernel_rope_neox(x, dst, positions, head_dim, n_rot, n_heads, theta_base, item);
                });
        });

        // Launch pass-through kernel for non-rotated dims (if any)
        const int pass_dims = head_dim - n_rot;
        if (pass_dims > 0) {
            const int pass_total = n_tokens * n_heads * pass_dims;
            int grid_pass = (pass_total + block - 1) / block * block;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(grid_pass, block),
                    [=](sycl::nd_item<1> item) {
                        if (item.get_global_id(0) < static_cast<unsigned>(pass_total))
                            kernel_rope_passthrough(x, dst, head_dim, n_rot, n_heads, item);
                    });
            });
        }

        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] rope_neox error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] rope_neox std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] rope_neox unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// M-RoPE (Qwen3.5/3.6-VL): 3-axis (temporal/height/width) NeoX RoPE.
//
// Derives, per frequency slot i in [0, n_rot/2), which of the 3 position
// axes (T=0, H=1, W=2) supplies that slot's angle, via a running-budget
// walk over `mrope_section = {n_T_slots, n_H_slots, n_W_slots}` (sums to
// n_rot/2). Baseline axis is `i % 3`; if that axis's budget is already
// exhausted, advance (mod 3) to the next axis that still has budget.
// Reproduces transformers' interleaved-mrope mapping, e.g. for
// {11,11,10} (Qwen3.5/3.6-VL, 32 slots): [0,1,2,0,1,2,...,0,1].
//
// Matches the host-side Rust `axis_of_slot` in
// crates/laiath-engine-base/src/model/forward/qwen/mrope.rs.
// ---------------------------------------------------------------------------
static inline int mrope_axis_of_slot(int i, const int* mrope_section)
{
    int count[3] = {0, 0, 0};
    int axis = 0;
    for (int s = 0; s <= i; s++) {
        axis = s % 3;
        if (count[axis] == mrope_section[axis]) {
            for (int k = 1; k < 3; k++) {
                int a2 = (axis + k) % 3;
                if (count[a2] < mrope_section[a2]) { axis = a2; break; }
            }
        }
        count[axis]++;
    }
    return axis;
}

// One work-item per (token, head, half_rot_dim) triple; `idx` is the flat
// triple index (the work-item's global id for the single-tensor entry, the
// global id minus the Q range for the K half of laiath_rope_neox_mrope_qk).
static inline void rope_neox_mrope_at(
    const float* __restrict__ x,
    float* __restrict__ dst,
    const int* __restrict__ positions,      // [3 * n_tokens], row-major by axis
    const int* __restrict__ mrope_section,  // [3]
    int n_tokens,
    int head_dim,
    int n_rot,
    int n_heads,
    float theta_base,
    int idx)
{
    const int half_rot = n_rot / 2;
    // Decompose idx into (token, head, i) where i < half_rot
    const int heads_half = n_heads * half_rot;
    const int t = idx / heads_half;
    const int rem = idx % heads_half;
    const int h = rem / half_rot;
    const int i = rem % half_rot;

    const int base = (t * n_heads + h) * head_dim;
    const int axis = mrope_axis_of_slot(i, mrope_section);
    const float pos = static_cast<float>(positions[axis * n_tokens + t]);
    const float freq = pos * sycl::pow(theta_base, -2.0f * static_cast<float>(i) / static_cast<float>(n_rot));
    const float cos_t = sycl::cos(freq);
    const float sin_t = sycl::sin(freq);

    const float x0 = x[base + i];
    const float x1 = x[base + i + half_rot];

    dst[base + i]            = x0 * cos_t - x1 * sin_t;
    dst[base + i + half_rot] = x0 * sin_t + x1 * cos_t;
}

static void kernel_rope_neox_mrope(
    const float* __restrict__ x,
    float* __restrict__ dst,
    const int* __restrict__ positions,
    const int* __restrict__ mrope_section,
    int n_tokens,
    int head_dim,
    int n_rot,
    int n_heads,
    float theta_base,
    const sycl::nd_item<1>& item)
{
    rope_neox_mrope_at(x, dst, positions, mrope_section, n_tokens, head_dim, n_rot,
                       n_heads, theta_base, (int)item.get_global_id(0));
}

extern "C" LAIATH_API
int laiath_rope_neox_mrope(
    const float* x, float* dst,
    const int* positions,      // [3 * n_tokens]
    const int* mrope_section,  // [3]
    int n_tokens, int n_heads, int head_dim, int n_rot, float theta_base)
{
    try {
        auto& q = get_queue();
        const int half_rot = n_rot / 2;

        // Launch rotation kernel: one work-item per (token, head, half_rot_dim)
        const int rot_total = n_tokens * n_heads * half_rot;
        constexpr int block = 256;
        int grid_rot = (rot_total + block - 1) / block * block;

        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid_rot, block),
                [=](sycl::nd_item<1> item) {
                    if (item.get_global_id(0) < static_cast<unsigned>(rot_total))
                        kernel_rope_neox_mrope(x, dst, positions, mrope_section, n_tokens, head_dim, n_rot, n_heads, theta_base, item);
                });
        });

        // Launch pass-through kernel for non-rotated dims (if any). No
        // positional dependence, so reuse the existing kernel unchanged.
        const int pass_dims = head_dim - n_rot;
        if (pass_dims > 0) {
            const int pass_total = n_tokens * n_heads * pass_dims;
            int grid_pass = (pass_total + block - 1) / block * block;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(grid_pass, block),
                    [=](sycl::nd_item<1> item) {
                        if (item.get_global_id(0) < static_cast<unsigned>(pass_total))
                            kernel_rope_passthrough(x, dst, head_dim, n_rot, n_heads, item);
                    });
            });
        }

        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] rope_neox_mrope error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] rope_neox_mrope std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] rope_neox_mrope unknown foreign exception\n");
        return -3;
    }
}

// Q and K M-RoPE in ONE launch, in place (MiniCPM5 decode, round 5): the
// work-item range is [Q triples | K triples], each half running the exact
// per-element code of laiath_rope_neox_mrope (rope_neox_mrope_at), so the
// result is bit-identical to rope(q) then rope(k). Q and K are disjoint
// buffers and every work-item owns its own (x0, x1) pair: no cross-item
// dependency. head_dim > n_rot (pass-through dims) keeps the two-call path.
extern "C" LAIATH_API
int laiath_rope_neox_mrope_qk(
    float* q, float* k,
    const int* positions,      // [3 * n_tokens]
    const int* mrope_section,  // [3]
    int n_tokens, int n_q_heads, int n_k_heads, int head_dim, int n_rot, float theta_base)
{
    if (n_tokens <= 0 || n_q_heads <= 0 || n_k_heads <= 0 || head_dim <= 0
        || n_rot <= 0 || (n_rot & 1) || n_rot > head_dim) return -4;
    if (!q || !k || !positions || !mrope_section) return -4;
    if (n_rot != head_dim) {
        int rc = laiath_rope_neox_mrope(q, q, positions, mrope_section,
                                        n_tokens, n_q_heads, head_dim, n_rot, theta_base);
        if (rc != 0) return rc;
        return laiath_rope_neox_mrope(k, k, positions, mrope_section,
                                      n_tokens, n_k_heads, head_dim, n_rot, theta_base);
    }
    try {
        auto& qu = get_queue();
        const int half_rot = n_rot / 2;
        // Prefill (S1 perf round 2): one work-item per (token, slot i) computes
        // pos/pow/cos/sin ONCE and rotates slot i of every Q then K head of that
        // token. The per-element expressions are the ones rope_neox_mrope_at runs
        // (same axis, same freq/cos/sin calls, same x0/x1 products), so the result
        // is bit-identical; the old kernel recomputed pow+cos+sin per head
        // (34x at MiniCPM5 32+2 heads) and was ALU-bound (~2x the DRAM floor).
        // Each work-item owns its (x0, x1) pairs: no cross-item dependency.
        // n_tokens <= 64 (decode, spec verify) keeps the per-triple launch below.
        if (n_tokens > 64) {
            const size_t total = (size_t)n_tokens * (size_t)half_rot;
            constexpr int block = 256;
            const size_t grid = (total + block - 1) / block * block;
            const size_t q_tok = (size_t)n_q_heads * (size_t)head_dim;
            const size_t k_tok = (size_t)n_k_heads * (size_t)head_dim;
            qu.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(grid, block),
                    [=](sycl::nd_item<1> item) {
                        const size_t gid = item.get_global_id(0);
                        if (gid >= total) return;
                        const int t = (int)(gid / (size_t)half_rot);
                        const int i = (int)(gid - (size_t)t * (size_t)half_rot);
                        const int axis = mrope_axis_of_slot(i, mrope_section);
                        const float pos = static_cast<float>(positions[axis * n_tokens + t]);
                        const float freq = pos * sycl::pow(theta_base, -2.0f * static_cast<float>(i) / static_cast<float>(n_rot));
                        const float cos_t = sycl::cos(freq);
                        const float sin_t = sycl::sin(freq);
                        float* qp = q + (size_t)t * q_tok + (size_t)i;
                        for (int hh = 0; hh < n_q_heads; ++hh) {
                            float* p = qp + (size_t)hh * (size_t)head_dim;
                            const float x0 = p[0];
                            const float x1 = p[half_rot];
                            p[0]        = x0 * cos_t - x1 * sin_t;
                            p[half_rot] = x0 * sin_t + x1 * cos_t;
                        }
                        float* kp = k + (size_t)t * k_tok + (size_t)i;
                        for (int hh = 0; hh < n_k_heads; ++hh) {
                            float* p = kp + (size_t)hh * (size_t)head_dim;
                            const float x0 = p[0];
                            const float x1 = p[half_rot];
                            p[0]        = x0 * cos_t - x1 * sin_t;
                            p[half_rot] = x0 * sin_t + x1 * cos_t;
                        }
                    });
            });
            return 0;
        }
        const int q_total = n_tokens * n_q_heads * half_rot;
        const int all_total = q_total + n_tokens * n_k_heads * half_rot;
        constexpr int block = 256;
        const int grid = (all_total + block - 1) / block * block;
        qu.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    const int gid = (int)item.get_global_id(0);
                    if (gid >= all_total) return;
                    if (gid < q_total)
                        rope_neox_mrope_at(q, q, positions, mrope_section, n_tokens,
                                           head_dim, n_rot, n_q_heads, theta_base, gid);
                    else
                        rope_neox_mrope_at(k, k, positions, mrope_section, n_tokens,
                                           head_dim, n_rot, n_k_heads, theta_base, gid - q_total);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] rope_neox_mrope_qk error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] rope_neox_mrope_qk std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] rope_neox_mrope_qk unknown foreign exception\n");
        return -3;
    }
}

// laiath_rope_neox_mrope_qk (n_tokens 1) plus the paged bf16 K/V write of
// laiath_kv_write_pos_bf16_paged_m_nsess (n_sessions 1, m 1) in ONE launch
// (MiniCPM5 m=1 decode, WP-DK2KB K4). q and k are roped in place exactly as
// the _qk entry does (same rope_neox_mrope_at per work-item); each K work-item
// then reads back the pair it just wrote (its own stores, program order) and
// writes those two values as bf16 into the K pool. V is copied by a
// grid-stride loop over the kv_stride elements. Slot address and f32 -> bf16
// conversion are the nsess kernel's (kv_paged_nsess.h), so the pool bytes
// equal the nsess call after the _qk call. No cross-item read: a work-item
// only reads K values it wrote itself and V (read-only). A row that the
// nsess kernel would skip (pos < 0, page >= nblk) is skipped here too.
// Reuse: a nullable bundle on the existing rope entry would add a branch to
// every rope caller's kernel for one consumer; a separate entry with the
// shared helper keeps one copy of the math. head_dim != n_rot (pass-through
// dims) runs the two existing entries back to back.
extern "C" LAIATH_API
int laiath_rope_neox_mrope_qk_kvw(
    float* q, float* k, const float* v,
    const int* positions,      // [3]
    const int* mrope_section,  // [3]
    int n_q_heads, int n_k_heads, int head_dim, int n_rot, float theta_base,
    const uint64_t* k_pool_arr, const uint64_t* v_pool_arr, const uint64_t* bt_arr,
    const uint64_t* pos_arr, const uint64_t* nblk_arr,
    int page_size, int kv_stride)
{
    if (n_q_heads <= 0 || n_k_heads <= 0 || head_dim <= 0
        || n_rot <= 0 || (n_rot & 1) || n_rot > head_dim) return -4;
    if (!q || !k || !v || !positions || !mrope_section) return -4;
    if (!k_pool_arr || !v_pool_arr || !bt_arr || !pos_arr || !nblk_arr) return -4;
    if (page_size <= 0 || kv_stride != n_k_heads * head_dim) return -4;
    if (n_rot != head_dim) {
        int rc = laiath_rope_neox_mrope_qk(q, k, positions, mrope_section, 1,
                                           n_q_heads, n_k_heads, head_dim, n_rot, theta_base);
        if (rc != 0) return rc;
        return laiath_kv_write_pos_bf16_paged_m_nsess(k_pool_arr, v_pool_arr, bt_arr, pos_arr,
                                                      nblk_arr, 1, page_size, kv_stride, 1, k, v);
    }
    try {
        auto& qu = get_queue();
        const int half_rot = n_rot / 2;
        const int q_total = n_q_heads * half_rot;
        const int all_total = q_total + n_k_heads * half_rot;
        constexpr int block = 256;
        const int grid = (all_total + block - 1) / block * block;
        qu.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    const int gid = (int)item.get_global_id(0);
                    size_t row = 0;
                    const bool row_ok = kv_nsess_pool_row(bt_arr, pos_arr, nblk_arr, 0, 0, page_size, row);
                    if (row_ok) {
                        uint16_t* vpool = reinterpret_cast<uint16_t*>(v_pool_arr[0]) + row * (size_t)kv_stride;
                        for (int i = gid; i < kv_stride; i += grid)
                            vpool[i] = kv_f32_to_bf16_bits(v[i]);
                    }
                    if (gid >= all_total) return;
                    if (gid < q_total) {
                        rope_neox_mrope_at(q, q, positions, mrope_section, 1,
                                           head_dim, n_rot, n_q_heads, theta_base, gid);
                        return;
                    }
                    const int kid = gid - q_total;
                    rope_neox_mrope_at(k, k, positions, mrope_section, 1,
                                       head_dim, n_rot, n_k_heads, theta_base, kid);
                    if (!row_ok) return;
                    const int e = (kid / half_rot) * head_dim + (kid % half_rot);
                    uint16_t* kpool = reinterpret_cast<uint16_t*>(k_pool_arr[0]) + row * (size_t)kv_stride;
                    kpool[e]            = kv_f32_to_bf16_bits(k[e]);
                    kpool[e + half_rot] = kv_f32_to_bf16_bits(k[e + half_rot]);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] rope_neox_mrope_qk_kvw error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] rope_neox_mrope_qk_kvw std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] rope_neox_mrope_qk_kvw unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// NeoX RoPE with explicit position offset (asymmetric Q/K).
//
// Used by the DFlash draft: Q sees positions [pos_offset .. pos_offset+T),
// while K sees [0 .. k_len) via this kernel with pos_offset=0 (which is
// bit-identical to the existing `laiath_rope_neox` fed with positions
// [0, 1, 2, ...]). Formula matches `kernel_rope_neox` above exactly —
// only the position source differs: `pos_offset + t` instead of
// `positions[t]`.
// ---------------------------------------------------------------------------

static void kernel_rope_neox_asymmetric(
    const float* __restrict__ x,
    float* __restrict__ dst,
    int head_dim,
    int n_rot,
    int n_heads,
    float theta_base,
    int pos_offset,
    const sycl::nd_item<1>& item)
{
    const int half_rot = n_rot / 2;
    const int idx = item.get_global_id(0);
    const int heads_half = n_heads * half_rot;
    const int t = idx / heads_half;
    const int rem = idx % heads_half;
    const int h = rem / half_rot;
    const int i = rem % half_rot;

    const int base = (t * n_heads + h) * head_dim;
    const float pos = static_cast<float>(pos_offset + t);
    const float freq = pos * sycl::pow(theta_base,
        -2.0f * static_cast<float>(i) / static_cast<float>(n_rot));
    const float cos_t = sycl::cos(freq);
    const float sin_t = sycl::sin(freq);

    const float x0 = x[base + i];
    const float x1 = x[base + i + half_rot];

    dst[base + i]            = x0 * cos_t - x1 * sin_t;
    dst[base + i + half_rot] = x0 * sin_t + x1 * cos_t;
}

extern "C" LAIATH_API
int laiath_rope_neox_asymmetric(
    const float* x, float* dst,
    int n_tokens, int n_heads, int head_dim, int n_rot,
    float theta_base, int pos_offset)
{
    try {
        auto& q = get_queue();
        const int half_rot = n_rot / 2;

        // Rotation kernel — one work-item per (token, head, half_rot_dim).
        const int rot_total = n_tokens * n_heads * half_rot;
        constexpr int block = 256;
        int grid_rot = (rot_total + block - 1) / block * block;

        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid_rot, block),
                [=](sycl::nd_item<1> item) {
                    if (item.get_global_id(0) < static_cast<unsigned>(rot_total))
                        kernel_rope_neox_asymmetric(
                            x, dst, head_dim, n_rot, n_heads,
                            theta_base, pos_offset, item);
                });
        });

        // Pass-through for non-rotated dims (head_dim - n_rot). Reuses the
        // existing kernel_rope_passthrough from the canonical laiath_rope_neox
        // since the passthrough has no positional dependence.
        const int pass_dims = head_dim - n_rot;
        if (pass_dims > 0) {
            const int pass_total = n_tokens * n_heads * pass_dims;
            int grid_pass = (pass_total + block - 1) / block * block;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(grid_pass, block),
                    [=](sycl::nd_item<1> item) {
                        if (item.get_global_id(0) < static_cast<unsigned>(pass_total))
                            kernel_rope_passthrough(x, dst, head_dim, n_rot, n_heads, item);
                    });
            });
        }

        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] rope_neox_asymmetric error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] rope_neox_asymmetric std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] rope_neox_asymmetric unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// NeoX RoPE with an explicit position offset AND a caller-supplied
// per-dimension inverse-frequency table (YaRN / any non-uniform RoPE).
//
// Difference from `kernel_rope_neox_asymmetric` (the ONLY two differences):
//   1. `freq = pos * inv_freq[i]` instead of
//      `freq = pos * theta_base^(-2i/n_rot)`. The table is precomputed on the
//      host (in f64) and uploaded once at model-load time, so any RoPE
//      variant that is expressible as "a modified inv_freq vector" needs no
//      new kernel.
//   2. `cos`/`sin` are multiplied by `out_scale`. This is HF's YaRN
//      `attention_scaling` (`mscale`), which `Qwen3RotaryEmbedding.forward`
//      applies as `cos = emb.cos() * self.attention_scaling` — an AMPLITUDE,
//      not a frequency, so it cannot be folded into `inv_freq`. Pass 1.0f for
//      RoPE variants that don't use it.
//
// `inv_freq` must be a DEVICE pointer with at least `n_rot/2` f32 elements.
// Dims `[n_rot .. head_dim)` pass through UNSCALED (matching HF, where
// `attention_scaling` only ever multiplies the rotated `emb`).
//
// Reference: transformers v5.12.1 `modeling_rope_utils._compute_yarn_parameters`
// + `models/qwen3/modeling_qwen3.Qwen3RotaryEmbedding.forward`.
// ---------------------------------------------------------------------------

static void kernel_rope_neox_invfreq(
    const float* __restrict__ x,
    float* __restrict__ dst,
    const float* __restrict__ inv_freq,
    int head_dim,
    int n_rot,
    int n_heads,
    int pos_offset,
    float out_scale,
    const sycl::nd_item<1>& item)
{
    const int half_rot = n_rot / 2;
    const int idx = item.get_global_id(0);
    const int heads_half = n_heads * half_rot;
    const int t = idx / heads_half;
    const int rem = idx % heads_half;
    const int h = rem / half_rot;
    const int i = rem % half_rot;

    const int base = (t * n_heads + h) * head_dim;
    const float pos = static_cast<float>(pos_offset + t);
    const float freq = pos * inv_freq[i];
    const float cos_t = sycl::cos(freq) * out_scale;
    const float sin_t = sycl::sin(freq) * out_scale;

    const float x0 = x[base + i];
    const float x1 = x[base + i + half_rot];

    dst[base + i]            = x0 * cos_t - x1 * sin_t;
    dst[base + i + half_rot] = x0 * sin_t + x1 * cos_t;
}

extern "C" LAIATH_API
int laiath_rope_neox_asymmetric_invfreq(
    const float* x, float* dst,
    int n_tokens, int n_heads, int head_dim, int n_rot,
    const float* inv_freq, int pos_offset, float out_scale)
{
    try {
        if (n_rot <= 0 || (n_rot & 1) != 0 || n_rot > head_dim) return -4;
        if (inv_freq == nullptr) return -5;
        auto& q = get_queue();
        const int half_rot = n_rot / 2;

        const int rot_total = n_tokens * n_heads * half_rot;
        constexpr int block = 256;
        if (rot_total > 0) {
            int grid_rot = (rot_total + block - 1) / block * block;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(grid_rot, block),
                    [=](sycl::nd_item<1> item) {
                        if (item.get_global_id(0) < static_cast<unsigned>(rot_total))
                            kernel_rope_neox_invfreq(
                                x, dst, inv_freq, head_dim, n_rot, n_heads,
                                pos_offset, out_scale, item);
                    });
            });
        }

        // Pass-through for non-rotated dims. Same reuse as
        // laiath_rope_neox_asymmetric; no positional dependence, no scaling.
        const int pass_dims = head_dim - n_rot;
        if (pass_dims > 0 && n_tokens > 0) {
            const int pass_total = n_tokens * n_heads * pass_dims;
            int grid_pass = (pass_total + block - 1) / block * block;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(grid_pass, block),
                    [=](sycl::nd_item<1> item) {
                        if (item.get_global_id(0) < static_cast<unsigned>(pass_total))
                            kernel_rope_passthrough(x, dst, head_dim, n_rot, n_heads, item);
                    });
            });
        }

        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] rope_neox_asymmetric_invfreq error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] rope_neox_asymmetric_invfreq std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] rope_neox_asymmetric_invfreq unknown foreign exception\n");
        return -3;
    }
}

// Launch shape of the four per-head fused RMSNorm+RoPE ESIMD kernels below
// (V12 chunk parity, task 11-10-qwen38-flash-next-iq2xs-s1-perf): explicit
// nd_range with a FIXED local size, global padded up to a multiple of it, and
// a `g >= total` guard in the kernel. With a plain range<1>(total) the runtime
// chooses how to launch per shape (a total that is not a multiple of its
// rounding factor runs a separately compiled rounded-range kernel), and the
// same row got different bits at n_tokens=112 vs 315 / 653. One nd_range
// kernel keeps a single binary and dispatch for every n_tokens, so a row's
// output depends only on its inputs. Test:
// gpu_r2r_determinism_test.rs rope_per_head_rows_launch_shape_invariant.
static constexpr int ROPE_PH_WG = 16;  // ESIMD threads per work-group
static inline sycl::nd_range<1> rope_ph_nd_range(int total) {
    const size_t g = (size_t)((total + ROPE_PH_WG - 1) / ROPE_PH_WG) * ROPE_PH_WG;
    return sycl::nd_range<1>(sycl::range<1>(g), sycl::range<1>(ROPE_PH_WG));
}

// Fuse D (Task 3): per-head RMSNorm + RoPE (NeoX variant) — ESIMD version.
// One work-item per (token, head). Each thread:
//   1. block_load head_dim f32 into simd<float, 256>
//   2. SIMD: sum of squares via detail::sum, rsqrt
//   3. SIMD: x *= rsqrt_scale * weight
//   4. SIMD: apply NeoX RoPE pair rotation (cos/sin gather for n_rot dims)
//   5. block_store head_dim f32
//
// HEAD_DIM is hard-coded to 256 (Qwen3.6 config). For other head dims,
// caller must match.

// M-RoPE form of the fused kernel described above (Qwen3.5/3.6-VL; the single-axis
// entry has no caller and was removed).
//
// Same RMSNorm + NeoX-pair-rotation math as the fused kernel above, but
// the 32-lane frequency vector's position source is now 3-axis
// (temporal/height/width) instead of a single scalar `positions[t]`.
//
// Per S-102's cost warning, this does NOT use a 32-wide `esimd::gather`
// to fetch positions. Instead:
//   1. 3 plain scalar loads: pT/pH/pW = positions[axis*n_tokens + t].
//   2. axis_vec (simd<int,32>) via the unrolled mrope_axis_of_slot loop
//      (32 iterations, no memory access, negligible cost).
//   3. pos_vec (simd<float,32>) built via masked merges: start from a
//      broadcast of pT, then merge in pH where axis==1, pW where axis==2
//      (same simd<T,K>::merge(value, mask) idiom as this file's existing
//      top-K heap code).
//   4. freq = pos_vec * exp(log_freq) (vector x vector instead of the
//      scalar x vector in the single-axis kernel) — cos/sin and
//      everything downstream unchanged.
extern "C" LAIATH_API
int laiath_rms_norm_rope_neox_per_head_mrope(
    const float* x,
    const float* weight,       // [head_dim] f32
    const int* positions,      // [3 * n_tokens]
    const int* mrope_section,  // [3]
    float* dst,
    int n_tokens, int n_heads, int head_dim, int n_rot, float theta_base,
    float eps)
{
    // Fast path: head_dim=256, n_rot=64 (Qwen3.6 shape).
    if (head_dim != 256 || n_rot != 64) {
        std::fprintf(stderr, "[LAIATH] rms_norm_rope_neox_per_head_mrope: unsupported head_dim=%d n_rot=%d\n", head_dim, n_rot);
        return -1;
    }
    try {
        auto& q = get_queue();
        const int total = n_tokens * n_heads;
        constexpr int HD = 256;
        constexpr int NR = 64;
        constexpr int HR = NR / 2;
        const float inv_hd = 1.0f / (float)HD;

        // KD-1 (11-10-qwen38-flash-next-iq2xs-s1-perf): mrope_section is a
        // GPU USM buffer (malloc_shared via laiath_gpu_malloc_device). It is
        // read INSIDE the kernel (3 scalar loads per work-item), never on the
        // host: a host dereference of shared USM faults the page back from the
        // device on every call (~100 us host stall per launch on discrete B70,
        // 24 launches per qwen4exp decode token). Same device-side read as
        // laiath_rope_neox_mrope. Reuse note: the existing entry is kept (no
        // new FFI / by-value ABI) so every caller keeps its device pointer.
        // Contract: mrope_section MUST be a USM pointer, never a host array.
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                rope_ph_nd_range(total),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    const int g = (int)it.get_global_id(0);
                    if (g >= total) return;  // padded tail of the fixed-WG launch
                    const int t = g / n_heads;
                    const int head = g % n_heads;
                    const float* x_row = x + (t * n_heads + head) * HD;
                    float* dst_row     = dst + (t * n_heads + head) * HD;

                    // Load the full 256-element head as 4×64-elem block loads.
                    simd<float, HD> v;
                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++) {
                        v.template select<64, 1>(c * 64) =
                            block_load<float, 64>(x_row + c * 64);
                    }

                    // RMSNorm: ss = sum(v^2); scale = 1/sqrt(ss/HD + eps); v *= scale * weight.
                    float ss = detail::sum<float, float, HD>(v * v);
                    float scale = 1.0f / sycl::sqrt(ss * inv_hd + eps);

                    simd<float, HD> w;
                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++) {
                        w.template select<64, 1>(c * 64) =
                            block_load<float, 64>(weight + c * 64);
                    }
                    v = v * scale * w;

                    // mrope_section: 3 scalar device loads (KD-1; no host read).
                    const int sec0 = mrope_section[0];
                    const int sec1 = mrope_section[1];
                    const int sec2 = mrope_section[2];

                    // Build the 32-lane axis table via the unrolled running-budget loop.
                    int count[3] = {0, 0, 0};
                    simd<int, HR> axis_vec;
                    #pragma unroll
                    for (int i = 0; i < HR; i++) {
                        int axis = i % 3;
                        int sec[3] = {sec0, sec1, sec2};
                        if (count[axis] == sec[axis]) {
                            for (int k = 1; k < 3; k++) {
                                int a2 = (axis + k) % 3;
                                if (count[a2] < sec[a2]) { axis = a2; break; }
                            }
                        }
                        count[axis]++;
                        axis_vec[i] = axis;
                    }

                    // 3 scalar position loads (NOT a 32-wide gather).
                    float pT = (float)positions[0 * n_tokens + t];
                    float pH = (float)positions[1 * n_tokens + t];
                    float pW = (float)positions[2 * n_tokens + t];

                    // pos_vec: broadcast pT, then masked-merge in pH/pW per axis_vec.
                    simd<float, HR> pos_vec(pT);
                    pos_vec.merge(simd<float, HR>(pH), axis_vec == 1);
                    pos_vec.merge(simd<float, HR>(pW), axis_vec == 2);

                    // Apply NeoX RoPE to first n_rot=64 elements (pairs at stride 32).
                    float log_theta = sycl::log(theta_base);
                    simd<float, HR> i_idx(0.0f, 1.0f);  // 0,1,2,...,31
                    simd<float, HR> log_freq = (-2.0f / (float)NR) * i_idx * log_theta;
                    simd<float, HR> freq = pos_vec * exp(log_freq);  // ADL to esimd::exp
                    simd<float, HR> cos_v = cos(freq);
                    simd<float, HR> sin_v = sin(freq);

                    simd<float, HR> lo = v.template select<HR, 1>(0);
                    simd<float, HR> hi = v.template select<HR, 1>(HR);
                    v.template select<HR, 1>(0)  = lo * cos_v - hi * sin_v;
                    v.template select<HR, 1>(HR) = lo * sin_v + hi * cos_v;

                    // Store the full 256 elements.
                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++) {
                        block_store<float, 64>(dst_row + c * 64,
                            v.template select<64, 1>(c * 64));
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] rms_norm_rope_neox_per_head_mrope error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] rms_norm_rope_neox_per_head_mrope std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] rms_norm_rope_neox_per_head_mrope unknown foreign exception\n");
        return -3;
    }
}

// bf16 I/O rules of the fused kernel (the single-axis bf16 entry has no caller and was
// removed; its M-RoPE variant below keeps these rules).
//   * x   (input activation)  : bf16  -> block_load (alignment<2>) -> widen to f32
//   * dst (output activation) : f32   -> round-to-nearest-even -> bf16 block_store (alignment<2>)
//   * weight stays f32 (small norm-weight tensor, kept for precision)
//   * positions stays i32
// The RMSNorm sum-of-squares, rsqrt, weight scaling and NeoX RoPE trig are all
// computed in f32 — byte-for-byte the SAME math as the f32 kernel above — so the
// only difference vs the f32 kernel is one bf16 round at the store (the
// representation-consistency rule). NO accumulation or trig in bf16.
//
// CRITICAL (BUG1 from the bf16 conv kernels): a head row base offset
// (t*n_heads+head)*256 is always a multiple of 256 elements, so each head row
// IS 4-byte aligned at the row start; but the 64-elem block_load/store stride
// stays element-granular. We pass properties{alignment<2>} on every bf16
// block_load/block_store to select the 2-byte element-aligned path and avoid
// the DWORD-default every-other-element corruption.

// M-RoPE bf16 variant (Qwen3.5/3.6-VL).
// Follows the bf16 rules above; it differs from the single-axis form only in that the position source is the
// same 3-axis masked-merge pos_vec construction used by
// laiath_rms_norm_rope_neox_per_head_mrope (f32 fused variant) — see that
// kernel's doc comment for the merge-not-gather rationale. Compute stays
// f32 throughout; only the load/store are bf16 (representation-consistency
// rule, same as the non-mrope bf16 kernel).
extern "C" LAIATH_API
int laiath_rms_norm_rope_neox_per_head_mrope_bf16(
    const uint16_t* x,
    const float* weight,       // [head_dim] f32
    const int* positions,      // [3 * n_tokens]
    const int* mrope_section,  // [3]
    uint16_t* dst,
    int n_tokens, int n_heads, int head_dim, int n_rot, float theta_base,
    float eps)
{
    // Fast path: head_dim=256, n_rot=64 (Qwen3.6 shape).
    if (head_dim != 256 || n_rot != 64) {
        std::fprintf(stderr, "[LAIATH] rms_norm_rope_neox_per_head_mrope_bf16: unsupported head_dim=%d n_rot=%d\n", head_dim, n_rot);
        return -1;
    }
    try {
        auto& q = get_queue();
        const int total = n_tokens * n_heads;
        constexpr int HD = 256;
        constexpr int NR = 64;
        constexpr int HR = NR / 2;
        const float inv_hd = 1.0f / (float)HD;

        // KD-1: mrope_section is read on the device, not the host (see the
        // f32 variant above for why).
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                rope_ph_nd_range(total),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    const int g = (int)it.get_global_id(0);
                    if (g >= total) return;  // padded tail of the fixed-WG launch
                    const int t = g / n_heads;
                    const int head = g % n_heads;
                    const uint16_t* x_row = x   + (t * n_heads + head) * HD;
                    uint16_t* dst_row     = dst + (t * n_heads + head) * HD;

                    // Load the full 256-element head as 4×64-elem bf16 block loads,
                    // widening each bf16 -> f32 (bits << 16). alignment<2> selects
                    // the element-aligned load path (BUG1 fix, same as non-mrope kernel).
                    simd<float, HD> v;
                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++) {
                        simd<uint16_t, 64> raw =
                            block_load<uint16_t, 64>(x_row + c * 64, properties{alignment<2>});
                        simd<uint32_t, 64> bits = raw;
                        bits = bits << 16;
                        v.template select<64, 1>(c * 64) = bits.template bit_cast_view<float>();
                    }

                    // RMSNorm: ss = sum(v^2); scale = 1/sqrt(ss/HD + eps); v *= scale * weight.
                    float ss = detail::sum<float, float, HD>(v * v);
                    float scale = 1.0f / sycl::sqrt(ss * inv_hd + eps);

                    simd<float, HD> w;
                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++) {
                        w.template select<64, 1>(c * 64) =
                            block_load<float, 64>(weight + c * 64);
                    }
                    v = v * scale * w;

                    // mrope_section: 3 scalar device loads (KD-1; no host read).
                    const int sec0 = mrope_section[0];
                    const int sec1 = mrope_section[1];
                    const int sec2 = mrope_section[2];

                    // Build the 32-lane axis table via the unrolled running-budget loop.
                    int count[3] = {0, 0, 0};
                    simd<int, HR> axis_vec;
                    #pragma unroll
                    for (int i = 0; i < HR; i++) {
                        int axis = i % 3;
                        int sec[3] = {sec0, sec1, sec2};
                        if (count[axis] == sec[axis]) {
                            for (int k = 1; k < 3; k++) {
                                int a2 = (axis + k) % 3;
                                if (count[a2] < sec[a2]) { axis = a2; break; }
                            }
                        }
                        count[axis]++;
                        axis_vec[i] = axis;
                    }

                    // 3 scalar position loads (NOT a 32-wide gather).
                    float pT = (float)positions[0 * n_tokens + t];
                    float pH = (float)positions[1 * n_tokens + t];
                    float pW = (float)positions[2 * n_tokens + t];

                    // pos_vec: broadcast pT, then masked-merge in pH/pW per axis_vec.
                    simd<float, HR> pos_vec(pT);
                    pos_vec.merge(simd<float, HR>(pH), axis_vec == 1);
                    pos_vec.merge(simd<float, HR>(pW), axis_vec == 2);

                    // Apply NeoX RoPE to first n_rot=64 elements (pairs at stride 32).
                    float log_theta = sycl::log(theta_base);
                    simd<float, HR> i_idx(0.0f, 1.0f);  // 0,1,2,...,31
                    simd<float, HR> log_freq = (-2.0f / (float)NR) * i_idx * log_theta;
                    simd<float, HR> freq = pos_vec * exp(log_freq);  // ADL to esimd::exp
                    simd<float, HR> cos_v = cos(freq);
                    simd<float, HR> sin_v = sin(freq);

                    simd<float, HR> lo = v.template select<HR, 1>(0);
                    simd<float, HR> hi = v.template select<HR, 1>(HR);
                    v.template select<HR, 1>(0)  = lo * cos_v - hi * sin_v;
                    v.template select<HR, 1>(HR) = lo * sin_v + hi * cos_v;

                    // Convert final f32 -> bf16 (round-to-nearest-even) and store
                    // via 4×64-elem bf16 block stores. alignment<2> (BUG1 fix).
                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++) {
                        simd<uint32_t, 64> bits =
                            v.template select<64, 1>(c * 64).template bit_cast_view<uint32_t>();
                        simd<uint32_t, 64> rounding = ((bits >> 16) & 1) + 0x7FFF;
                        bits = bits + rounding;
                        simd<uint16_t, 64> out = (bits >> 16);
                        block_store<uint16_t, 64>(dst_row + c * 64, out,
                                                  properties{alignment<2>});
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] rms_norm_rope_neox_per_head_mrope_bf16 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] rms_norm_rope_neox_per_head_mrope_bf16 std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] rms_norm_rope_neox_per_head_mrope_bf16 unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_swiglu(const float* gate, const float* up, float* dst, int n)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid = (n + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) { kernel_swiglu(gate, up, dst, n, item); });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] swiglu error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] swiglu std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] swiglu unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_sigmoid(const float* x, float* dst, int n)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid = (n + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) { kernel_sigmoid(x, dst, n, item); });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] sigmoid error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] sigmoid std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] sigmoid unknown foreign exception\n");
        return -3;
    }
}

// Fused gate-apply (bf16 I/O): dst[i] = sigmoid(gate[i]) * attn_out[i].
//
// Fuses the two ops the f32 FA path runs separately (laiath_esimd_sigmoid on
// the gate, then laiath_esimd_mul of gate*attn_out) into one elementwise pass
// for the bf16-width FA prefill path. Pure 1D elementwise over n elements
// (n = seq_len * n_heads * head_dim) — no head structure.
//
// In-place safe: dst may alias attn_out (the f32 path writes the mul result
// back into fa_out). Each work-item owns a disjoint 64-element tile, so
// aliasing is harmless.
//
// COMPUTE IN F32 (representation-consistency, same as rms_rope_bf16): widen
// bf16 gate+attn_out to f32, s = 1/(1+exp(-g)); r = s * out, then one
// round-to-nearest-even f32->bf16 at the store. No accumulation/trig in bf16.
//
// alignment<2> on every bf16 block_load/block_store (BUG1 lesson): an arbitrary
// flat element offset base is only 2-byte aligned, so the default
// block_load/store<uint16_t,64> (DWORD-aligned) would corrupt every-other
// element for non-DWORD-aligned base. The scalar tail covers n % 64 != 0.
extern "C" LAIATH_API
int laiath_fa_gate_apply_bf16(const uint16_t* gate, const uint16_t* attn_out,
                              uint16_t* dst, int n)
{
    try {
        auto& q = get_queue();
        constexpr int VL = 64;
        int nthreads = (n + VL - 1) / VL;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int base = (int)idx[0] * VL;
                    if (base + VL <= n) {
                        // Widen bf16 -> f32 (bits << 16). alignment<2> (BUG1 fix).
                        simd<uint16_t, VL> g_raw =
                            block_load<uint16_t, VL>(gate + base, properties{alignment<2>});
                        simd<uint16_t, VL> o_raw =
                            block_load<uint16_t, VL>(attn_out + base, properties{alignment<2>});
                        simd<uint32_t, VL> g_bits = g_raw; g_bits = g_bits << 16;
                        simd<uint32_t, VL> o_bits = o_raw; o_bits = o_bits << 16;
                        simd<float, VL> g = g_bits.template bit_cast_view<float>();
                        simd<float, VL> o = o_bits.template bit_cast_view<float>();

                        simd<float, VL> s = 1.0f / (1.0f + exp(-g));
                        simd<float, VL> r = s * o;

                        // f32 -> bf16, round-to-nearest-even.
                        simd<uint32_t, VL> bits = r.template bit_cast_view<uint32_t>();
                        simd<uint32_t, VL> rounding = ((bits >> 16) & 1) + 0x7FFF;
                        bits = bits + rounding;
                        simd<uint16_t, VL> out = (bits >> 16);
                        block_store<uint16_t, VL>(dst + base, out, properties{alignment<2>});
                    } else {
                        // Scalar tail (n % 64 != 0). Same f32 math + round.
                        for (int i = base; i < n; i++) {
                            float g = sycl::bit_cast<float>((uint32_t)gate[i] << 16);
                            float o = sycl::bit_cast<float>((uint32_t)attn_out[i] << 16);
                            float r = (1.0f / (1.0f + sycl::exp(-g))) * o;
                            uint32_t bits = sycl::bit_cast<uint32_t>(r);
                            uint32_t rounding = ((bits >> 16) & 1) + 0x7FFF;
                            dst[i] = (uint16_t)((bits + rounding) >> 16);
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] fa_gate_apply_bf16 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] fa_gate_apply_bf16 std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] fa_gate_apply_bf16 unknown foreign exception\n");
        return -3;
    }
}


// ---------------------------------------------------------------------------
// Transpose seq-major [seq, qkv_dim] -> channels-first [qkv_dim, seq] (f32).
// Eliminates a D->H + CPU-nested-transpose + H->D in GDN prefill.
// One work-item per output element.
// ---------------------------------------------------------------------------

static void kernel_transpose_seq_chfirst_f32(
    const float* __restrict__ src,   // [seq, qkv_dim]
    float* __restrict__ dst,         // [qkv_dim, seq]
    int seq,
    int qkv_dim,
    const sycl::nd_item<1>& item)
{
    const int idx = item.get_global_id(0);
    const int total = seq * qkv_dim;
    if (idx >= total) return;
    const int c = idx / seq;
    const int t = idx % seq;
    dst[idx] = src[t * qkv_dim + c];
}

extern "C" LAIATH_API
int laiath_transpose_seq_chfirst_f32(
    const float* src, float* dst, int seq, int qkv_dim)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int total = seq * qkv_dim;
        int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    kernel_transpose_seq_chfirst_f32(src, dst, seq, qkv_dim, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] transpose_seq_chfirst_f32 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] transpose_seq_chfirst_f32 std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] transpose_seq_chfirst_f32 unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Batched QKV split + head expansion for GDN prefill (seq_len > 1).
//
// Input layout (channels-first, from conv1d output):
//   src[qkv_dim, seq] where qkv_dim = n_qk*s_k + n_qk*s_k + n_v*s_v
//     channels [0 ..           n_qk*s_k) = Q
//     channels [n_qk*s_k .. 2*n_qk*s_k)  = K
//     channels [2*n_qk*s_k .. qkv_dim)   = V
// Output layouts (seq-major):
//   q_exp[seq, n_v*s_k]  — Q duplicated across rep = n_v/n_qk groups of n_qk heads
//   k_exp[seq, n_v*s_k]  — K duplicated across rep groups: same layout as q_exp
//   v[seq, n_v*s_v]      — V straight copy
//
// The "expand" duplicates each Q/K head to produce n_v heads by interleaving
// rep = n_v/n_qk copies of the n_qk-head block — matching the reference CPU
// path at lines 1842-1854 of the legacy branch.
// ---------------------------------------------------------------------------

static void kernel_qkv_split_expand_seq(
    const float* __restrict__ src,        // [qkv_dim, seq] channels-first
    float* __restrict__ q_exp,            // [seq, n_v, s_k]
    float* __restrict__ k_exp,            // [seq, n_v, s_k]
    float* __restrict__ v_out,            // [seq, n_v, s_v]
    int seq,
    int n_qk,
    int n_v,
    int s_k,
    const sycl::nd_item<1>& item)
{
    // Grid: [seq * n_v * s_k]. One work-item fills one element of q_exp/k_exp
    // (and of v_out when s_v == s_k, which holds for Qwen3.5/3.6 — we keep the
    // code guarded so a future arch with s_v != s_k still works via a separate
    // v-fill pass. Here we assume s_v == s_k and write v_out from the same grid.)
    const int idx = item.get_global_id(0);
    const int total = seq * n_v * s_k;
    if (idx >= total) return;

    const int d  = idx % s_k;                 // inner dim
    const int tmp = idx / s_k;
    const int h  = tmp % n_v;                 // dst v-head (0..n_v)
    const int t  = tmp / n_v;                 // token index (0..seq)

    // Map dst head -> src qk head (duplicated rep = n_v/n_qk times)
    const int src_qk_head = h % n_qk;

    // Src channels for Q and K in channels-first layout [qkv_dim, seq].
    const int q_ch = src_qk_head * s_k + d;
    const int k_ch = n_qk * s_k + src_qk_head * s_k + d;
    const int v_ch = 2 * n_qk * s_k + h * s_k + d;  // V uses full n_v heads directly

    q_exp[idx] = src[q_ch * seq + t];
    k_exp[idx] = src[k_ch * seq + t];
    v_out[idx] = src[v_ch * seq + t];
}

extern "C" LAIATH_API
int laiath_qkv_split_expand_seq(
    const float* src, float* q_exp, float* k_exp, float* v_out,
    int seq, int n_qk, int n_v, int s_k)
{
    try {
        if (n_qk <= 0 || n_v % n_qk != 0) {
            std::fprintf(stderr, "[LAIATH] laiath_qkv_split_expand_seq: n_v %d not a multiple of n_qk %d\n",
                         n_v, n_qk);
            return -4;
        }
        auto& q = get_queue();
        constexpr int block = 256;
        int total = seq * n_v * s_k;
        int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    kernel_qkv_split_expand_seq(src, q_exp, k_exp, v_out, seq, n_qk, n_v, s_k, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qkv_split_expand_seq error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qkv_split_expand_seq std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qkv_split_expand_seq unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// GDN conv-state save: extract the last (conv_pad) columns of a channels-first
// [channels, seq_len] buffer into a packed [channels, conv_pad] buffer.
//
// `src` layout: src[c*seq_len + t]  where t in [0, seq_len)
// `dst` layout: dst[c*conv_pad + i] where i in [0, conv_pad)
// Mapping:      dst[c, i] = src[c, seq_len - conv_pad + i]
//
// When seq_len < conv_pad, the leading slots are zero-padded so the decode
// conv1d still sees a kernel-aligned history. Mirrors the CPU fallback that
// previously ran after a full 215 MB D→H of `qkv_conv`.
// ---------------------------------------------------------------------------

static void kernel_gdn_save_conv_state(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int channels,
    int seq_len,
    int conv_pad,
    const sycl::nd_item<1>& item)
{
    const int idx = item.get_global_id(0);
    const int total = channels * conv_pad;
    if (idx >= total) return;

    const int c = idx / conv_pad;
    const int i = idx % conv_pad;
    // How many real tokens to load; the rest is zero-pad at the left.
    const int n_save = (seq_len < conv_pad) ? seq_len : conv_pad;
    const int lead_zero = conv_pad - n_save;
    if (i < lead_zero) {
        dst[idx] = 0.0f;
    } else {
        const int src_t = (seq_len - n_save) + (i - lead_zero);
        dst[idx] = src[c * seq_len + src_t];
    }
}

extern "C" LAIATH_API
int laiath_gdn_save_conv_state(
    const float* src, float* dst,
    int channels, int seq_len, int conv_pad)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int total = channels * conv_pad;
        int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    kernel_gdn_save_conv_state(src, dst, channels, seq_len, conv_pad, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] gdn_save_conv_state error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] gdn_save_conv_state std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] gdn_save_conv_state unknown foreign exception\n");
        return -3;
    }
}

// bf16-input variant of kernel_gdn_save_conv_state. `src` is channels-first
// bf16 [channels, seq_len]; `dst` stays f32 [channels, conv_pad]. Identical
// indexing/zero-pad logic; each loaded bf16 element is widened to f32 (bits<<16).
// Avoids the ~1365x over-conversion of reconstructing the whole qkv_conv slab
// to f32 just to read the last conv_pad columns.
static void kernel_gdn_save_conv_state_bf16(
    const uint16_t* __restrict__ src,
    float* __restrict__ dst,
    int channels,
    int seq_len,
    int conv_pad,
    const sycl::nd_item<1>& item)
{
    const int idx = item.get_global_id(0);
    const int total = channels * conv_pad;
    if (idx >= total) return;

    const int c = idx / conv_pad;
    const int i = idx % conv_pad;
    // How many real tokens to load; the rest is zero-pad at the left.
    const int n_save = (seq_len < conv_pad) ? seq_len : conv_pad;
    const int lead_zero = conv_pad - n_save;
    if (i < lead_zero) {
        dst[idx] = 0.0f;
    } else {
        const int src_t = (seq_len - n_save) + (i - lead_zero);
        const uint16_t bits = src[c * seq_len + src_t];
        dst[idx] = sycl::bit_cast<float>(((unsigned int)bits) << 16);
    }
}

extern "C" LAIATH_API
int laiath_gdn_save_conv_state_bf16(
    const uint16_t* src, float* dst,
    int channels, int seq_len, int conv_pad)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int total = channels * conv_pad;
        int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    kernel_gdn_save_conv_state_bf16(src, dst, channels, seq_len, conv_pad, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] gdn_save_conv_state_bf16 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] gdn_save_conv_state_bf16 std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] gdn_save_conv_state_bf16 unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_conv1d_depthwise(
    const float* input, const float* weight, float* output,
    int channels, int seq_len, int kernel_size)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int total = channels * seq_len;
        int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    kernel_conv1d_depthwise(input, weight, output, channels, seq_len, kernel_size, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] conv1d unknown foreign exception\n");
        return -3;
    }
}

// P2.1-b-tail (2026-05-08) — depthwise conv1d with pre-session history.
// Ports source-repo `laiath_conv1d_depthwise_with_state` used by
// prefill_from_pos(suffix, start_pos) under radix-hit. Replaces the
// zero-left-pad default of `laiath_conv1d_depthwise` which silently
// corrupts GDN output on the first `kernel_size-1` suffix tokens.
//
// conv_states layout: [channels, hist_len] where hist_len = kernel_size-1.
// has_initial_state=0: left of input reads as zero (same as
// `laiath_conv1d_depthwise`). has_initial_state=1: left reads from
// conv_states. Post-pass writes the last hist_len columns of INPUT
// back into conv_states, ready for the next call (whether decode-step
// or another chunk). Requires seq_len >= hist_len.
extern "C" LAIATH_API
int laiath_conv1d_depthwise_with_state(
    const float* input, const float* weight, float* output,
    int channels, int seq_len, int kernel_size,
    float* conv_states, int has_initial_state)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int total = channels * seq_len;
        int grid = (total + block - 1) / block * block;

        auto fwd_ev = q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    kernel_conv1d_depthwise_with_state(
                        input, weight, output, conv_states,
                        channels, seq_len, kernel_size, has_initial_state, item);
                });
        });

        const int hist_len = kernel_size - 1;
        if (conv_states != nullptr && hist_len > 0) {
            if (seq_len < hist_len) {
                std::fprintf(stderr,
                    "[LAIATH] conv1d_depthwise_with_state: seq_len=%d < hist_len=%d not supported\n",
                    seq_len, hist_len);
                return -2;
            }
            int wb_total = channels * hist_len;
            int wb_grid = (wb_total + block - 1) / block * block;
            q.submit([&](sycl::handler& h) {
                h.depends_on(fwd_ev);
                h.parallel_for(sycl::nd_range<1>(wb_grid, block),
                    [=](sycl::nd_item<1> item) {
                        kernel_conv1d_state_writeback(
                            input, conv_states, channels, seq_len, hist_len, item);
                    });
            });
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_with_state error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_with_state std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] conv1d_with_state unknown foreign exception\n");
        return -3;
    }
}


// ---------------------------------------------------------------------------
// F32 matrix-vector multiply: dst[i] = dot(weight[i,:], input[:])
// For MoE router: nrows=256 (experts), ncols=2048 (hidden)
// ---------------------------------------------------------------------------

static void kernel_matvec_f32(
    const float* __restrict__ weight,
    const float* __restrict__ input,
    float* __restrict__ dst,
    int ncols,
    sycl::nd_item<1> item)
{
    const int row = item.get_group(0);
    const int tid = item.get_local_id(0);
    auto sg = item.get_sub_group();

    float sum = 0.0f;
    const float* row_ptr = weight + row * ncols;
    for (int j = tid; j < ncols; j += WARP_SIZE) {
        sum += row_ptr[j] * input[j];
    }

    // Butterfly reduction (permute_group_by_xor): every lane exchanges with a
    // partner, no undefined-source lanes. Replaces a hand-rolled `shift_group_left`
    // ladder that had UB for upper lanes and was non-deterministic across runs
    // on Intel Xe. This kernel runs per-token per GDN layer on Qwen3.6 for
    // ssm_alpha/ssm_beta, so any run-to-run noise compounds through residual
    // adds into final logits. Butterfly is what dequant_matvec.cpp's `warp_reduce_sum`
    // already uses — stays bit-for-bit consistent with those kernels.
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum += sycl::permute_group_by_xor(sg, sum, offset);
    }

    if (tid == 0) {
        dst[row] = sum;
    }
}

// ESIMD K-split fast path (perf round 6, task 11-24-minicpm5-15b-a25b-enable-s1-perf),
// taken when ncols % 64 == 0. One work-group = R rows x KS hardware threads;
// thread (r, k) of a row reads the 64-float chunks k, k+KS, k+2KS, ... of the
// weight row and of the input with 256 B block loads into two independent
// simd<float,64> accumulators, folds them in a fixed tree (64->1), and thread
// k == 0 sums the KS partials from SLM in k order. Every reduction order is
// fixed by the code (no atomics), so the result is run-to-run bit-identical;
// it is not bit-identical to the scalar kernel above (different f32 summation
// order; measured max |diff vs f64| 2.5e-7 vs the scalar kernel's 7.5e-7 on
// 160x2048). The scalar kernel was latency-bound (one 16-lane sub-group per
// row, 128 dependent FMAs per lane): 160x2048 23.1 -> 13.9 us, 32x2048
// 21.7 -> 4.0 us, 128x4096 43.9 -> 20.7 us in the standalone bench
// (.laiath/tasks/11-24-minicpm5-15b-a25b-enable-s1-perf/scratch/ko_router/kdi).
template<int KS, int R>
static void submit_matvec_f32_ksplit_esimd(
    sycl::queue& q, const float* weight, const float* input, float* output,
    int nrows, int ncols)
{
    static_assert(KS == 2 || KS == 4 || KS == 8 || KS == 16,
                  "matvec_f32 K-split: KS must be 2, 4, 8 or 16 (slm_block_load width)");
    static_assert(KS * R == 16, "matvec_f32 K-split: work-group must be 16 threads (KS * R == 16)");
    constexpr int WG = KS * R;
    const int ngroups = (nrows + R - 1) / R;
    const int nch = ncols / 64;   // 64-float chunks per row (gate: ncols % 64 == 0)
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)ngroups * WG, WG),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                slm_init(WG * sizeof(float));
                const int lid = (int)it.get_local_id(0);
                const int rl  = lid / KS;
                const int k   = lid % KS;
                const int row = (int)it.get_group(0) * R + rl;
                if (row < nrows) {   // tail rows of the last group skip loads, still hit the barrier
                    const float* wp = weight + (size_t)row * ncols;
                    simd<float, 64> a0 = 0.0f, a1 = 0.0f;
                    int c = k;
                    for (; c + KS < nch; c += 2 * KS) {
                        simd<float, 64> w0 = block_load<float, 64>(wp + (size_t)c * 64);
                        simd<float, 64> w1 = block_load<float, 64>(wp + (size_t)(c + KS) * 64);
                        simd<float, 64> x0 = block_load<float, 64>(input + (size_t)c * 64);
                        simd<float, 64> x1 = block_load<float, 64>(input + (size_t)(c + KS) * 64);
                        a0 += w0 * x0;
                        a1 += w1 * x1;
                    }
                    if (c < nch) {
                        simd<float, 64> w0 = block_load<float, 64>(wp + (size_t)c * 64);
                        simd<float, 64> x0 = block_load<float, 64>(input + (size_t)c * 64);
                        a0 += w0 * x0;
                    }
                    simd<float, 64> s64 = a0 + a1;
                    simd<float, 32> s32 = s64.select<32, 1>(0) + s64.select<32, 1>(32);
                    simd<float, 16> s16 = s32.select<16, 1>(0) + s32.select<16, 1>(16);
                    simd<float, 8>  s8  = s16.select<8, 1>(0) + s16.select<8, 1>(8);
                    simd<float, 4>  s4  = s8.select<4, 1>(0) + s8.select<4, 1>(4);
                    simd<float, 2>  s2  = s4.select<2, 1>(0) + s4.select<2, 1>(2);
                    simd<float, 1>  p   = s2.select<1, 1>(0) + s2.select<1, 1>(1);
                    slm_block_store<float, 1>(lid * sizeof(float), p);
                }
                barrier();
                if (row < nrows && k == 0) {
                    simd<float, KS> v = slm_block_load<float, KS>(rl * KS * sizeof(float));
                    float t = v[0];
                    #pragma unroll
                    for (int i = 1; i < KS; ++i) t += v[i];
                    output[row] = t;
                }
            });
    });
}

// ESIMD ncols == 64 rows-in-lanes path (kernel_optimizer run s2p_decode4k_matvec_f32_r1,
// task 12-08-inkling-2-mini-enable-s2-perf: inkling2 MessageGate forget/gain 2304 x 64).
// With ncols == 64 the K-split body above has one chunk per row, so 14 of its 16
// threads per work-group load nothing. Here each HW thread owns RPT = 8 contiguous
// rows: eight transposed d32 2D block loads (8 cols x 8 rows each, L1 streaming +
// L3 cached, all issued before the input load) give per column a vector whose lane
// r is weight[row0 + r][col]; the fold below runs on those vectors, and one store
// writes 8 outputs. Rows past nrows are clipped by the 2D surface (read as 0) and
// masked on the store.
// Bit-identical to the K-split path at ncols == 64 (V25, task
// 12-08-inkling-2-mini-enable-s2-quality: the earlier in-order FMA chain over the
// columns changed the gate bits and flipped a greedy token). The K-split, with one
// 64-float chunk, computes per row: p[c] = w[c] * x[c] (a separate rounded mul;
// here an inline-vISA mul, see below), then the fold s32[i] = p[i] + p[i+32],
// s16[i] = s32[i] + s32[i+16], then +8, +4, +2, +1; its +0.0f partials (a1, the
// other KS-1 threads) only turn a -0.0 result into +0.0. Here the same steps run
// with rows in lanes: tt[b] lane (cc * RPT + r) holds column b * 8 + cc, so the
// +32 / +16 / +8 steps are tt[b] + tt[b+4] / tt[b+2] / tt[b+1] and the +4 / +2 / +1
// steps are halves of tt[0]; one add of a +0.0f the compiler cannot fold restores
// the zero sign. Fixed order, no atomics, no SLM: run-to-run bit-identical.
// Needs a 64 B aligned weight base and nrows <= 2^24 (2D surface limits) and a
// 16 B aligned output (block_store without an alignment property); the caller
// keeps the K-split path otherwise. Test: pytorch_reference_test.rs
// matvec_f32_ncols64_matches_ksplit (bit-equal, timing line MATVEC-NC64-TIME).
// a * b lane-wise as one inline-vISA `mul`, so the backend cannot contract it into a
// following add (the K-split rounds every product before its fold).
static inline SYCL_ESIMD_FUNCTION sycl::ext::intel::esimd::simd<float, 16> matvec_f32_mul_nc16(
    sycl::ext::intel::esimd::simd<float, 16> a, sycl::ext::intel::esimd::simd<float, 16> b)
{
#ifdef __SYCL_DEVICE_ONLY__
    sycl::ext::intel::esimd::simd<float, 16> r;
    __asm__ volatile("mul (M1, 16) %0 %1 %2\n"
                     : "=rw"(r.data_ref())
                     : "rw"(a.data_ref()), "rw"(b.data_ref()));
    return r;
#else
    return a * b;
#endif
}

static void submit_matvec_f32_ncols64_t2d_esimd(
    sycl::queue& q, const float* weight, const float* input, float* output,
    int nrows)
{
    constexpr int RPT = 8;   // rows per thread
    constexpr int WGT = 2;   // threads per work-group
    static_assert(RPT == 8, "matvec_f32 ncols64: the zero-sign mov below is 8 wide");
    const int nthreads = (nrows + RPT - 1) / RPT;
    const int ngroups  = (nthreads + WGT - 1) / WGT;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)ngroups * WGT, WGT),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                const int row0 = (int)it.get_global_id(0) * RPT;
                if (row0 >= nrows) return;   // over-provisioned last group
                const unsigned surfW = 64 * sizeof(float) - 1;   // row bytes - 1
                const unsigned surfH = (unsigned)nrows - 1;
                simd<float, 8 * RPT> tt[8];
                #pragma unroll
                for (int b = 0; b < 8; ++b)
                    tt[b] = load_2d<float, 8, RPT, 1, true, false, 8 * RPT>(
                        weight, surfW, surfH, surfW, b * 8, row0,
                        properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::cached>});
                simd<float, 64> x = block_load<float, 64>(input);
                // Products: lane (cc * RPT + r) of tt[b] times x[b * 8 + cc], as inline-vISA
                // muls: IGC otherwise fuses a mul into the next fold add as a mad (seen on
                // box51: the earlier chain compiled to an FMA chain despite -ffp-contract=off).
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    simd<float, 8 * RPT> xr = x.template replicate_vs_w_hs<8, 1, RPT, 0>(b * 8);
                    #pragma unroll
                    for (int h = 0; h < 8 * RPT; h += 16)
                        tt[b].template select<16, 1>(h) =
                            matvec_f32_mul_nc16(tt[b].template select<16, 1>(h), xr.template select<16, 1>(h));
                }
                // K-split fold, column c with c + 32, + 16, + 8 (whole vectors) ...
                #pragma unroll
                for (int b = 0; b < 4; ++b) tt[b] = tt[b] + tt[b + 4];
                tt[0] = tt[0] + tt[2];
                tt[1] = tt[1] + tt[3];
                tt[0] = tt[0] + tt[1];
                // ... then + 4, + 2, + 1 (halves of tt[0]; lane cc * RPT + r is s8[cc] of row r).
                simd<float, 4 * RPT> s4 = tt[0].template select<4 * RPT, 1>(0)
                                        + tt[0].template select<4 * RPT, 1>(4 * RPT);
                simd<float, 2 * RPT> s2 = s4.template select<2 * RPT, 1>(0)
                                        + s4.template select<2 * RPT, 1>(2 * RPT);
                simd<float, RPT> acc = s2.template select<RPT, 1>(0) + s2.template select<RPT, 1>(RPT);
                // +0.0f the compiler cannot fold (no signed-zero guarantee under the icpx
                // default fp model): a -0.0 sum becomes +0.0 as in the K-split.
                simd<float, RPT> zero0(0.0f);
#ifdef __SYCL_DEVICE_ONLY__
                {
                    simd<float, RPT> zt;
                    __asm__ volatile("mov (M1, 8) %0 %1\n" : "=rw"(zt.data_ref()) : "rw"(zero0.data_ref()));
                    zero0 = zt;
                }
#endif
                acc = acc + zero0;
                if (row0 + RPT <= nrows) {
                    block_store<float, RPT>(output + row0, acc);
                    return;
                }
                #pragma unroll
                for (int r = 0; r < RPT; ++r)
                    if (row0 + r < nrows) output[row0 + r] = acc[r];
            });
    });
}

extern "C" LAIATH_API
int laiath_matvec_f32(
    const float* weight, const float* input, float* output,
    int nrows, int ncols)
{
    try {
        auto& q = get_queue();
        // 2D surface base needs a 64 B aligned weight; the full-thread block_store of
        // 8 outputs (row0 % 8 == 0) needs a 16 B aligned output. Otherwise K-split.
        if (nrows >= 1 && nrows <= (1 << 24) && ncols == 64
            && (reinterpret_cast<uintptr_t>(weight) & 63u) == 0
            && (reinterpret_cast<uintptr_t>(output) & 15u) == 0) {
            submit_matvec_f32_ncols64_t2d_esimd(q, weight, input, output, nrows);
            return 0;
        }
        if (nrows >= 1 && ncols >= 64 && ncols % 64 == 0) {
            submit_matvec_f32_ksplit_esimd<8, 2>(q, weight, input, output, nrows, ncols);
            return 0;
        }
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(nrows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    kernel_matvec_f32(weight, input, output, ncols, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32 std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] matvec_f32 unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// laiath_matvec_f32_m  (KB5, task 12-12-bonsai27b-batch-decode)
//
// Row-invariant M-token form of `laiath_matvec_f32`: ONE launch computes
// output[t, :] = weight @ input[t, :] for t in [0, m). Every token runs the
// exact per-row body of the m = 1 entry above (copied expression for
// expression, same TU and FP flags): the ncols == 64 t2d body under the solo
// gate (64 B aligned weight, 16 B aligned base `output`), else the K-split
// ESIMD body (KS=8, R=2) when ncols % 64 == 0, else the sub-group scalar body.
// The token index only offsets the input/output pointers, so token t's output
// is bit-identical to `laiath_matvec_f32(weight, input + t*ncols, out, ...)`
// with `out` of the same 16 B alignment as `output` (for ncols == 64 with
// nrows % 4 != 0 that is not the alignment of output + t*nrows: the t2d path
// then stores such a token with scalar stores rather than falling back)
// (unlike `laiath_matvec_f32_batched`, whose summation order differs).
// Used by the batched rotated GDN route for F32 ssm_alpha/ssm_beta instead of
// a per-row host loop. Race: each work-group owns R output rows of one token
// and its own SLM; no cross-group dependency. OOB: tail rows (row >= nrows)
// skip loads and stores but still reach the barrier.
// rc: 0 ok (m == 0 launches nothing), -4 bad args, -1/-2/-3 launch error.
// ---------------------------------------------------------------------------
// NMAT = 2 (laiath_matvec_f32_m2, t265): the group axis is doubled; groups
// [0, ngroups) run (weight, output), groups [ngroups, 2*ngroups) run
// (weight2, output2) on the same input. Only the base pointers and the group
// index differ; the per-row body is the same instructions, so every output is
// bit-identical to the NMAT = 1 launch on that matrix.
template<int KS, int R, int NMAT = 1>
static void submit_matvec_f32_ksplit_esimd_m(
    sycl::queue& q, const float* weight, const float* input, float* output,
    int m, int nrows, int ncols,
    const float* weight2 = nullptr, float* output2 = nullptr)
{
    static_assert(KS == 2 || KS == 4 || KS == 8 || KS == 16,
                  "matvec_f32_m K-split: KS must be 2, 4, 8 or 16 (slm_block_load width)");
    static_assert(KS * R == 16, "matvec_f32_m K-split: work-group must be 16 threads (KS * R == 16)");
    static_assert(NMAT == 1 || NMAT == 2, "matvec_f32_m K-split: NMAT must be 1 or 2");
    constexpr int WG = KS * R;
    const int ngroups = (nrows + R - 1) / R;
    const int nch = ncols / 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)m, (size_t)NMAT * ngroups * WG),
                                         sycl::range<2>(1, WG)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                slm_init(WG * sizeof(float));
                const int tok = (int)it.get_group(0);
                const int lid = (int)it.get_local_id(1);
                const int rl  = lid / KS;
                const int k   = lid % KS;
                int g = (int)it.get_group(1);
                const float* wmat = weight;
                float* omat = output;
                if constexpr (NMAT == 2) {
                    if (g >= ngroups) { g -= ngroups; wmat = weight2; omat = output2; }
                }
                const int row = g * R + rl;
                const float* in_t = input + (size_t)tok * ncols;
                float* out_t = omat + (size_t)tok * nrows;
                if (row < nrows) {
                    const float* wp = wmat + (size_t)row * ncols;
                    simd<float, 64> a0 = 0.0f, a1 = 0.0f;
                    int c = k;
                    for (; c + KS < nch; c += 2 * KS) {
                        simd<float, 64> w0 = block_load<float, 64>(wp + (size_t)c * 64);
                        simd<float, 64> w1 = block_load<float, 64>(wp + (size_t)(c + KS) * 64);
                        simd<float, 64> x0 = block_load<float, 64>(in_t + (size_t)c * 64);
                        simd<float, 64> x1 = block_load<float, 64>(in_t + (size_t)(c + KS) * 64);
                        a0 += w0 * x0;
                        a1 += w1 * x1;
                    }
                    if (c < nch) {
                        simd<float, 64> w0 = block_load<float, 64>(wp + (size_t)c * 64);
                        simd<float, 64> x0 = block_load<float, 64>(in_t + (size_t)c * 64);
                        a0 += w0 * x0;
                    }
                    simd<float, 64> s64 = a0 + a1;
                    simd<float, 32> s32 = s64.select<32, 1>(0) + s64.select<32, 1>(32);
                    simd<float, 16> s16 = s32.select<16, 1>(0) + s32.select<16, 1>(16);
                    simd<float, 8>  s8  = s16.select<8, 1>(0) + s16.select<8, 1>(8);
                    simd<float, 4>  s4  = s8.select<4, 1>(0) + s8.select<4, 1>(4);
                    simd<float, 2>  s2  = s4.select<2, 1>(0) + s4.select<2, 1>(2);
                    simd<float, 1>  p   = s2.select<1, 1>(0) + s2.select<1, 1>(1);
                    slm_block_store<float, 1>(lid * sizeof(float), p);
                }
                barrier();
                if (row < nrows && k == 0) {
                    simd<float, KS> v = slm_block_load<float, KS>(rl * KS * sizeof(float));
                    float t = v[0];
                    #pragma unroll
                    for (int i = 1; i < KS; ++i) t += v[i];
                    out_t[row] = t;
                }
            });
    });
}

// M-token form of submit_matvec_f32_ncols64_t2d_esimd (ncols == 64): the group's
// first axis is the token; the per-row body (eight transposed 2D loads, input
// load, inline-vISA muls, the K-split fold and the +0.0f zero-sign add) is copied
// expression for expression from the solo kernel with token-offset input/output
// pointers, so token t's values are bit-identical to the solo t2d launch (S4 perf
// r7: the earlier in-order FMA chain here had not followed the solo fold and
// differed by ulps; K-T1 matvec_f32_m_ncols64_matches_solo_rows). Store: the solo
// full-thread block_store needs a 16 B aligned destination; out_t + row0 is
// aligned for every token only when nrows % 4 == 0, so a token whose out_t is
// not 16 B aligned stores its 8 outputs with scalar stores (same values).
// Race: each thread owns RPT rows of one token, no SLM, no cross-thread
// dependency. OOB: rows past nrows are clipped by the 2D surface (read as 0)
// and masked on the store; over-provisioned threads return before any access.
static void submit_matvec_f32_ncols64_t2d_esimd_m(
    sycl::queue& q, const float* weight, const float* input, float* output,
    int m, int nrows)
{
    constexpr int RPT = 8;   // rows per thread
    constexpr int WGT = 2;   // threads per work-group
    static_assert(RPT == 8, "matvec_f32_m ncols64: the zero-sign mov below is 8 wide");
    const int nthreads = (nrows + RPT - 1) / RPT;
    const int ngroups  = (nthreads + WGT - 1) / WGT;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)m, (size_t)ngroups * WGT),
                                         sycl::range<2>(1, WGT)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                const int tok  = (int)it.get_group(0);
                const int row0 = (int)it.get_global_id(1) * RPT;
                if (row0 >= nrows) return;   // over-provisioned last group
                const float* in_t = input + (size_t)tok * 64;
                float* out_t = output + (size_t)tok * nrows;
                const unsigned surfW = 64 * sizeof(float) - 1;   // row bytes - 1
                const unsigned surfH = (unsigned)nrows - 1;
                simd<float, 8 * RPT> tt[8];
                #pragma unroll
                for (int b = 0; b < 8; ++b)
                    tt[b] = load_2d<float, 8, RPT, 1, true, false, 8 * RPT>(
                        weight, surfW, surfH, surfW, b * 8, row0,
                        properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::cached>});
                simd<float, 64> x = block_load<float, 64>(in_t);
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    simd<float, 8 * RPT> xr = x.template replicate_vs_w_hs<8, 1, RPT, 0>(b * 8);
                    #pragma unroll
                    for (int h = 0; h < 8 * RPT; h += 16)
                        tt[b].template select<16, 1>(h) =
                            matvec_f32_mul_nc16(tt[b].template select<16, 1>(h), xr.template select<16, 1>(h));
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) tt[b] = tt[b] + tt[b + 4];
                tt[0] = tt[0] + tt[2];
                tt[1] = tt[1] + tt[3];
                tt[0] = tt[0] + tt[1];
                simd<float, 4 * RPT> s4 = tt[0].template select<4 * RPT, 1>(0)
                                        + tt[0].template select<4 * RPT, 1>(4 * RPT);
                simd<float, 2 * RPT> s2 = s4.template select<2 * RPT, 1>(0)
                                        + s4.template select<2 * RPT, 1>(2 * RPT);
                simd<float, RPT> acc = s2.template select<RPT, 1>(0) + s2.template select<RPT, 1>(RPT);
                simd<float, RPT> zero0(0.0f);
#ifdef __SYCL_DEVICE_ONLY__
                {
                    simd<float, RPT> zt;
                    __asm__ volatile("mov (M1, 8) %0 %1\n" : "=rw"(zt.data_ref()) : "rw"(zero0.data_ref()));
                    zero0 = zt;
                }
#endif
                acc = acc + zero0;
                if (row0 + RPT <= nrows && (reinterpret_cast<uintptr_t>(out_t) & 15u) == 0) {
                    block_store<float, RPT>(out_t + row0, acc);
                    return;
                }
                #pragma unroll
                for (int r = 0; r < RPT; ++r)
                    if (row0 + r < nrows) out_t[row0 + r] = acc[r];
            });
    });
}

extern "C" LAIATH_API
int laiath_matvec_f32_m(
    const float* weight, const float* input, float* output,
    int m, int nrows, int ncols)
{
    if (weight == nullptr || input == nullptr || output == nullptr
        || m < 0 || nrows <= 0 || ncols <= 0) {
        std::fprintf(stderr, "[LAIATH] matvec_f32_m: bad args (m=%d nrows=%d ncols=%d)\n", m, nrows, ncols);
        return -4;
    }
    if (m == 0) return 0;
    try {
        auto& q = get_queue();
        // Same gate as the solo entry, evaluated on the base output pointer: with a
        // 16 B aligned `output` every token matches a solo call into a 16 B aligned
        // buffer (the t2d path); with an unaligned `output` every token runs the
        // K-split body, as the solo call into an unaligned buffer does.
        if (nrows <= (1 << 24) && ncols == 64
            && (reinterpret_cast<uintptr_t>(weight) & 63u) == 0
            && (reinterpret_cast<uintptr_t>(output) & 15u) == 0) {
            submit_matvec_f32_ncols64_t2d_esimd_m(q, weight, input, output, m, nrows);
            return 0;
        }
        if (ncols >= 64 && ncols % 64 == 0) {
            submit_matvec_f32_ksplit_esimd_m<8, 2>(q, weight, input, output, m, nrows, ncols);
            return 0;
        }
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>((size_t)m, (size_t)nrows * WARP_SIZE),
                                  sycl::range<2>(1, WARP_SIZE)),
                [=](sycl::nd_item<2> item) [[intel::reqd_sub_group_size(16)]] {
                    // Same body as kernel_matvec_f32, token-offset pointers.
                    const int tok = (int)item.get_group(0);
                    const int row = (int)item.get_group(1);
                    const int tid = (int)item.get_local_id(1);
                    auto sg = item.get_sub_group();
                    const float* in_t = input + (size_t)tok * ncols;
                    float* out_t = output + (size_t)tok * nrows;

                    float sum = 0.0f;
                    const float* row_ptr = weight + row * ncols;
                    for (int j = tid; j < ncols; j += WARP_SIZE) {
                        sum += row_ptr[j] * in_t[j];
                    }
                    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                        sum += sycl::permute_group_by_xor(sg, sum, offset);
                    }
                    if (tid == 0) {
                        out_t[row] = sum;
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32_m error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32_m std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] matvec_f32_m unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// laiath_matvec_f32_m2  (t265, task 12-12-bonsai27b-batch-decode)
//
// Two same-shape f32 matrices on one input in ONE launch (Bonsai GDN
// ssm_alpha + ssm_beta [48 x 5120] on the same normed rows):
//   output_a[t, :] = weight_a @ input[t, :],  output_b[t, :] = weight_b @ input[t, :]
// bit-identical to laiath_matvec_f32_m(weight_a, ...) + laiath_matvec_f32_m(weight_b, ...)
// (same K-split body, NMAT = 2 only doubles the group axis). Shapes off the
// K-split path (ncols % 64 != 0) and ncols == 64 (t2d or K-split per matrix)
// run the two single launches.
// Race: each work-group owns R rows of one (token, matrix) and its own SLM.
// OOB: tail rows skip loads/stores but reach the barrier; output_a and
// output_b must be distinct (-4 otherwise).
// rc: 0 ok (m == 0 launches nothing), -4 bad args, -1/-2/-3 launch error.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_matvec_f32_m2(
    const float* weight_a, const float* weight_b, const float* input,
    float* output_a, float* output_b, int m, int nrows, int ncols)
{
    if (weight_a == nullptr || weight_b == nullptr || input == nullptr
        || output_a == nullptr || output_b == nullptr || output_a == output_b
        || m < 0 || nrows <= 0 || ncols <= 0) {
        std::fprintf(stderr, "[LAIATH] matvec_f32_m2: bad args (m=%d nrows=%d ncols=%d)\n", m, nrows, ncols);
        return -4;
    }
    if (m == 0) return 0;
    // ncols == 64 runs the two single launches too: laiath_matvec_f32_m picks the
    // t2d or K-split body per matrix from its own weight/output alignment.
    if (ncols == 64 || !(ncols >= 64 && ncols % 64 == 0)) {
        int rc = laiath_matvec_f32_m(weight_a, input, output_a, m, nrows, ncols);
        if (rc != 0) return rc;
        return laiath_matvec_f32_m(weight_b, input, output_b, m, nrows, ncols);
    }
    try {
        auto& q = get_queue();
        submit_matvec_f32_ksplit_esimd_m<8, 2, 2>(q, weight_a, input, output_a, m, nrows, ncols,
                                                  weight_b, output_b);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32_m2 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32_m2 std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] matvec_f32_m2 unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Top-K selection + softmax: find top-k indices from logits, softmax weights
// Single work-group kernel for small n (n=256, k=8)
// ---------------------------------------------------------------------------

// ESIMD V2 streaming-heap TopK + softmax-over-top-K (single work-item,
// vectorized register-file ops). Compile-time N and K. Preserves the
// existing semantic: top-K by logit value, THEN softmax over those K
// (not softmax over N then top-K).
//
// Rewrite follows `intel-esimd-topk-softmax` skill V2 template, adapted to
// our f32 I/O and "topk-then-softmax" semantic. For N=256 K=8 the heap
// fits in 8 registers, one pack_mask call does min-slot detection
// (K <= 32 constraint), and the whole kernel becomes a single ESIMD thread.
//
// Pre-rewrite: single_task scalar ~40us/call at n=256,k=8.
// Post-rewrite target: <10us/call per skill perf table.
//
// K2 (task 11-24-minicpm5-15b-a25b-enable-s1-quality): the single-row body is
// shared by every ESIMD top-K router below and carries a compile-time gating
// mode, so the softmax router and the sigmoid+bias router are one kernel body.
//   TOPK_GATING_SOFTMAX      : top-K by logit, softmax over the K survivors
//                              (the original semantic; token-identical code).
//   TOPK_GATING_SIGMOID_BIAS : s = sigmoid(logit); top-K by s + bias (bias is
//                              used for SELECTION ONLY); w = s_sel /
//                              (sum(s_sel) + 1e-20) * scale (HF MiniCPM5
//                              modeling_minicpm.py:142-152 order: renorm, then
//                              routed_scaling_factor).
// Output slot order is the heap order (NOT sorted by value) in both modes.
enum TopKGatingMode : int {
    TOPK_GATING_SOFTMAX      = 0,
    TOPK_GATING_SIGMOID_BIAS = 1,
};

template<int N, int K, int MODE>
static inline void top_k_gating_row_esimd(
    const float* logits_r, const float* bias, int* indices_r, float* weights_r, float scale)
    SYCL_ESIMD_FUNCTION
{
    using namespace sycl::ext::intel::esimd;
    static_assert(K <= 32, "V2 heap requires K <= 32 (single pack_mask call)");
    static_assert(N % 16 == 0, "block_load requires N to be a multiple of 16");
    static_assert(K <= N, "top-K requires K <= N");
    static_assert(MODE == TOPK_GATING_SOFTMAX || MODE == TOPK_GATING_SIGMOID_BIAS,
                  "unknown top-K gating mode");

    // 1. Load N logits into register file (single wide block_load).
    simd<float, N> x_f = block_load<float, N>(logits_r);
    const simd<int, K> iota(0, 1);

    if constexpr (MODE == TOPK_GATING_SOFTMAX) {
        // 2. V2 streaming min-replacement heap on the raw logits.
        //    Seed heap with real data (first K elements), not -inf,
        //    so there are no wasted replacements at startup.
        simd<float, K> heap;
        simd<int,   K> hidx;
        #pragma unroll
        for (int i = 0; i < K; i++) { heap[i] = x_f[i]; hidx[i] = i; }

        #pragma unroll
        for (int i = K; i < N; i++) {
            float v  = x_f[i];
            float mn = hmin<float>(heap);
            if (v > mn) {
                // Branchless min-slot replacement via pack_mask+fbl.
                int pos = (int)fbl(pack_mask(heap == mn));
                simd_mask<K> m = (iota == pos);
                heap.merge(simd<float, K>(v), m);
                hidx.merge(simd<int,   K>(i), m);
            }
        }

        // 3. Softmax over top-K (preserve original semantic).
        float max_v = hmax<float>(heap);
        simd<float, K> ex = exp(heap - max_v);
        float sum_e = sycl::ext::intel::esimd::detail::sum<float, float, K>(ex);
        simd<float, K> w = ex / sum_e;

        // 4. Store indices + normalized weights.
        block_store<int,   K>(indices_r, hidx);
        block_store<float, K>(weights_r, w);
    } else {
        // 2. s = sigmoid(logit) (same form as laiath_esimd_sigmoid); the
        //    selection key is s + bias. The heap keeps the key (selection),
        //    the unbiased s (weights) and the expert id in lockstep slots.
        simd<float, N> s   = 1.0f / (1.0f + exp(-x_f));
        simd<float, N> key = s + block_load<float, N>(bias);

        simd<float, K> heap;
        simd<float, K> hs;
        simd<int,   K> hidx;
        #pragma unroll
        for (int i = 0; i < K; i++) { heap[i] = key[i]; hs[i] = s[i]; hidx[i] = i; }

        #pragma unroll
        for (int i = K; i < N; i++) {
            float v  = key[i];
            float mn = hmin<float>(heap);
            if (v > mn) {
                int pos = (int)fbl(pack_mask(heap == mn));
                simd_mask<K> m = (iota == pos);
                heap.merge(simd<float, K>(v),    m);
                hs.merge(  simd<float, K>(s[i]), m);
                hidx.merge(simd<int,   K>(i),    m);
            }
        }

        // 3. Renormalise the unbiased sigmoid scores, then scale.
        float sum_s = sycl::ext::intel::esimd::detail::sum<float, float, K>(hs);
        simd<float, K> w = (hs / (sum_s + 1e-20f)) * scale;

        block_store<int,   K>(indices_r, hidx);
        block_store<float, K>(weights_r, w);
    }
}

template<int N, int K>
static inline void submit_top_k_softmax_esimd(
    sycl::queue& q,
    const float* logits, int* indices, float* weights)
{
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::range<1>(1),
            [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
                top_k_gating_row_esimd<N, K, TOPK_GATING_SOFTMAX>(
                    logits, nullptr, indices, weights, 1.0f);
            });
    });
}

// KD-11 (11-10-qwen38-flash-next-iq2xs-s1-perf, kd/KD-10-11-design.md):
// upper bound of k for every laiath_top_k_softmax arm. The private arrays of
// the scalar arm and the SLM top-k slots of the rank arm are sized by it, and
// laiath_top_k_softmax returns -4 for k < 1 or k > LAIATH_TOPK_K_MAX, so no
// arm ever indexes a fixed array with an index >= its size (the old scalar
// arm had top_val[8] and wrote top_val[k-1] = [9] at k = 10).
constexpr int LAIATH_TOPK_K_MAX = 16;

// KD-11 fast tier: rank-select top-k + softmax-over-top-k, one work-group of
// N work-items (one per logit). Work-item i computes
//   rank_i = #{ j : x_j > x_i } + #{ j < i : x_j == x_i }
// i.e. its position in a stable descending sort (ties to the lower index),
// the exact order of the host route_top_k / the scalar arm. The (value,
// index) order is total once NaN is mapped to -FLT_MAX, so the ranks are a
// permutation of 0..N-1 and each top-k slot is written by exactly one
// work-item (no race, no atomics, deterministic). Requires 1 <= k <= K_MAX
// (checked by the entry) and N >= K_MAX (static_assert), so every slot
// 0..k-1 is written before the second barrier.
template<int N>
static inline void submit_top_k_softmax_rank(
    sycl::queue& q,
    const float* logits, int* indices, float* weights, int k)
{
    static_assert(N >= LAIATH_TOPK_K_MAX && N <= 1024 && N % 16 == 0,
                  "rank top-k: N must be in [K_MAX, 1024] and a multiple of 16");
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_x(sycl::range<1>(N), h);
        sycl::local_accessor<float, 1> s_v(sycl::range<1>(LAIATH_TOPK_K_MAX), h);
        sycl::local_accessor<int, 1>   s_i(sycl::range<1>(LAIATH_TOPK_K_MAX), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(N), sycl::range<1>(N)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int i = (int)it.get_local_id(0);
                // NaN -> -FLT_MAX by bit test (fast-math safe; no isnan).
                const uint32_t b = sycl::bit_cast<uint32_t>(logits[i]);
                const float xi = ((b & 0x7fffffffu) > 0x7f800000u)
                    ? sycl::bit_cast<float>(0xff7fffffu) : sycl::bit_cast<float>(b);
                s_x[i] = xi;
                sycl::group_barrier(it.get_group());
                int rank = 0;
                #pragma unroll 16
                for (int j = 0; j < N; ++j) {
                    const float xj = s_x[j];   // uniform address: SLM broadcast
                    rank += ((xj > xi) | ((xj == xi) & (j < i))) ? 1 : 0;
                }
                if (rank < k) { s_v[rank] = xi; s_i[rank] = i; }
                sycl::group_barrier(it.get_group());
                if (i < k) {
                    const float mx = s_v[0];
                    float sum = 0.0f;           // same order on every lane
                    for (int t = 0; t < k; ++t) sum += sycl::exp(s_v[t] - mx);
                    indices[i] = s_i[i];
                    weights[i] = sycl::exp(s_v[i] - mx) / sum;
                }
            });
    });
}

#ifdef LAIATH_TOPK_NEGCTRL
// Negative control (KD-10-11-design.md field 10): N = 520 is not a multiple
// of 16 and must fail the static_assert above.
template void submit_top_k_softmax_rank<520>(sycl::queue&, const float*, int*, float*, int);
#endif

// Scalar single_task fallback (used for non-fast-path shapes).
// KD-11: arrays sized LAIATH_TOPK_K_MAX; the entry guarantees 1 <= k <= K_MAX.
static inline void submit_top_k_softmax_scalar(
    sycl::queue& q,
    const float* logits, int* indices, float* weights,
    int n, int k)
{
    q.submit([&](sycl::handler& h) {
        h.single_task([=]() {
            float top_val[LAIATH_TOPK_K_MAX];
            int   top_idx[LAIATH_TOPK_K_MAX];
            for (int i = 0; i < k; i++) { top_val[i] = -1e30f; top_idx[i] = 0; }
            for (int i = 0; i < n; i++) {
                float val = logits[i];
                if (val > top_val[k-1]) {
                    top_val[k-1] = val;
                    top_idx[k-1] = i;
                    for (int j = k-2; j >= 0; j--) {
                        if (top_val[j+1] > top_val[j]) {
                            float tv = top_val[j]; top_val[j] = top_val[j+1]; top_val[j+1] = tv;
                            int ti = top_idx[j]; top_idx[j] = top_idx[j+1]; top_idx[j+1] = ti;
                        } else break;
                    }
                }
            }
            float max_v = top_val[0];
            float sum = 0.0f;
            for (int i = 0; i < k; i++) {
                top_val[i] = sycl::exp(top_val[i] - max_v);
                sum += top_val[i];
            }
            // k >= 1 (entry check) so sum >= exp(0) = 1; guard kept local.
            float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            for (int i = 0; i < k; i++) {
                indices[i] = top_idx[i];
                weights[i] = top_val[i] * inv_sum;
            }
        });
    });
}

extern "C" LAIATH_API
int laiath_top_k_softmax(
    const float* logits, int* indices, float* weights,
    int n, int k)
{
    try {
        // KD-11: k outside [1, K_MAX] would index past the fixed-size arrays.
        if (k < 1 || k > LAIATH_TOPK_K_MAX) {
            std::fprintf(stderr, "[LAIATH] top_k_softmax: k=%d outside [1, %d]\n",
                         k, LAIATH_TOPK_K_MAX);
            return -4;
        }
        auto& q = get_queue();
        // Fast path for the Qwen3.6 MoE decode shape (n=256, k=8): ESIMD V2
        // streaming heap + fused softmax. Covers n_experts=256 n_used=8.
        if (n == 256 && k == 8) {
            submit_top_k_softmax_esimd<256, 8>(q, logits, indices, weights);
        } else if (n == 512) {
            // KD-11 fast tier: qwen4exp decode router (512 experts, top-10).
            submit_top_k_softmax_rank<512>(q, logits, indices, weights, k);
        } else {
            submit_top_k_softmax_scalar(q, logits, indices, weights, n, k);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] top_k_softmax error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] top_k_softmax std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] top_k_softmax unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// RT2 (task 12-11-qwen38-flash-iq2-mtp, perf round, hotspot matvec_f32_batched = the qwen4exp
// MoE router, F32 [513, 2560], decode M = 1 and verify M = 2..5).
//
// (a) laiath_matvec_f32_batched_rt2: ESIMD form of laiath_matvec_f32_batched (element_wise_int4
//     kernel_matvec_f32_batched_row) with every output BIT-EQUAL to it. The SYCL body fixes the
//     value of output (t, row): lane l (sub-group 16) sums `sum += w[j] * x[j]` for
//     j = l, l + 16, ... ascending from 0.0f, then the xor butterfly offset 8, 4, 2, 1 and lane 0
//     stores, i.e. ((s0+s8)+(s4+s12)) + ((s2+s10)+(s6+s14)) ... with operands in that order.
//     RT2: one thread = RT rows x MT tokens; a 16-lane accumulator per (row, token) receives
//     w[j0 + 16u + l] * x[j0 + 16u + l] for u ascending inside each 128-float chunk j0 ascending
//     (the same per-lane sequence; the SYCL body compiles to an UNFUSED mul + add, so RT2 rounds
//     the product before the add, see the accumulate), then the butterfly as a halving tree
//     (lane 0's operand pairs). Weight rows are read ONCE for the MT tokens (the SYCL form re-reads
//     them per token), as 512-byte block loads with an LSC prefetch 4 chunks ahead. fp32, no SLM,
//     no barrier, no atomics. The compilers' fusion choices are the guard
//     (gpu_q38_qd2_down_router_test.rs proves RT2 == the SYCL kernel bit-exact on this build; re-run
//     it after an IGC / compiler-flag change). Tails: rows past nrows / tokens past M re-read the
//     last valid one and are not stored.
// (b) laiath_top_k_softmax_rows: m rows of logits (row stride `stride` floats) -> [m, k]; row r's
//     indices / weights are bit-equal to laiath_top_k_softmax on row r alone. n == 512 runs the
//     KD-11 rank body (copied verbatim from submit_top_k_softmax_rank, which stays untouched so the
//     decode router's code does not change) with one work-group per row; any other n loops the
//     decode entry per row.
// LAIATH_RT2=0 (read per call) routes both entries to the decode kernels (rollback).
// ---------------------------------------------------------------------------
namespace rt2 {
namespace xe = sycl::ext::intel::experimental::esimd;
constexpr int RT2_CH = 128;   // floats per chunk (512 B block load)
constexpr int RT2_PF = 4;     // prefetch distance in chunks

template <int MT, int RT>
struct RouterRt2Kernel {
    static_assert(MT >= 1 && MT <= 8, "RouterRt2Kernel: MT (tokens per thread) must be 1..8");
    static_assert(RT == 1 || RT == 2 || RT == 4, "RouterRt2Kernel: RT (rows per thread) must be 1, 2 or 4");
    const float* weight;
    const float* input;
    float* output;
    int M, nrows, ncols;
    uint32_t nofuse;            // always 0 (host): see the accumulate below

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        // The SYCL kernel's `sum += w * x` compiles to a separate mul and add on this toolchain
        // (measured in gpu_q38_qd2_down_router_test.rs: its outputs equal the unfused lane chain,
        // not the fma chain), so RT2 must not fuse either.
        using namespace sycl::ext::intel::esimd;
        const int gid = (int)item.get_global_id(0);
        const int tg = (M + MT - 1) / MT;
        const int rgi = gid / tg;
        const int t0 = (gid - rgi * tg) * MT;
        const int r0 = rgi * RT;
        if (r0 >= nrows) return;   // no SLM / barrier: return is safe
        const float* wr[RT];
        const float* xr[MT];
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            const int row = (r0 + r) < nrows ? (r0 + r) : (nrows - 1);
            wr[r] = weight + (size_t)row * ncols;
        }
#pragma unroll
        for (int a = 0; a < MT; ++a) {
            const int t = (t0 + a) < M ? (t0 + a) : (M - 1);
            xr[a] = input + (size_t)t * ncols;
        }
        simd<float, RT * MT * 16> acc(0.0f);   // acc[(r * MT + a) * 16 + l]
#pragma unroll
        for (int p = 0; p < RT2_PF; ++p) {
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                if (p * RT2_CH < ncols) {
                    xe::lsc_prefetch<float, 64, xe::lsc_data_size::u32, xe::cache_hint::cached, xe::cache_hint::cached>(wr[r] + p * RT2_CH);
                    xe::lsc_prefetch<float, 64, xe::lsc_data_size::u32, xe::cache_hint::cached, xe::cache_hint::cached>(wr[r] + p * RT2_CH + 64);
                }
            }
        }
#pragma unroll 1
        for (int j0 = 0; j0 < ncols; j0 += RT2_CH) {
            const int jp = j0 + RT2_PF * RT2_CH;
            if (jp < ncols) {
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    xe::lsc_prefetch<float, 64, xe::lsc_data_size::u32, xe::cache_hint::cached, xe::cache_hint::cached>(wr[r] + jp);
                    xe::lsc_prefetch<float, 64, xe::lsc_data_size::u32, xe::cache_hint::cached, xe::cache_hint::cached>(wr[r] + jp + 64);
                }
            }
            simd<float, RT * RT2_CH> w;
#pragma unroll
            for (int r = 0; r < RT; ++r)
                w.template select<RT2_CH, 1>(r * RT2_CH) = block_load<float, RT2_CH>(wr[r] + j0, properties{alignment<4>});
            simd<float, MT * RT2_CH> x;
#pragma unroll
            for (int a = 0; a < MT; ++a)
                x.template select<RT2_CH, 1>(a * RT2_CH) = block_load<float, RT2_CH>(xr[a] + j0, properties{alignment<4>});
#pragma unroll
            for (int u = 0; u < RT2_CH / 16; ++u) {
#pragma unroll
                for (int r = 0; r < RT; ++r) {
#pragma unroll
                    for (int a = 0; a < MT; ++a) {
                        // A rounded fp32 product, then the add (the SYCL body's unfused mul + add).
                        // The ESIMD (VC) backend fuses a mul feeding an add into mad whatever the
                        // contract flags, so the product passes through an integer OR with the
                        // runtime zero `nofuse` (bit identity, not foldable) before the add.
                        simd<float, 16> p = w.template select<16, 1>(r * RT2_CH + 16 * u) *
                                            x.template select<16, 1>(a * RT2_CH + 16 * u);
                        simd<uint32_t, 16> pb = p.template bit_cast_view<uint32_t>();
                        pb |= nofuse;
                        simd<float, 16> s = acc.template select<16, 1>((r * MT + a) * 16);
                        s += pb.template bit_cast_view<float>();
                        acc.template select<16, 1>((r * MT + a) * 16) = s;
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            const int row = r0 + r;
#pragma unroll
            for (int a = 0; a < MT; ++a) {
                const int t = t0 + a;
                simd<float, 16> s = acc.template select<16, 1>((r * MT + a) * 16);
                simd<float, 8> h8 = s.template select<8, 1>(0) + s.template select<8, 1>(8);
                simd<float, 4> h4 = h8.template select<4, 1>(0) + h8.template select<4, 1>(4);
                simd<float, 2> h2 = h4.template select<2, 1>(0) + h4.template select<2, 1>(2);
                const float v = (float)h2[0] + (float)h2[1];
                if (row < nrows && t < M) output[(size_t)t * nrows + row] = v;
            }
        }
    }
};

#ifdef LAIATH_RT2_NEGCTRL
// Negative control: MT = 9 and RT = 3 must fail the static_asserts above.
template struct RouterRt2Kernel<9, 1>;
template struct RouterRt2Kernel<1, 3>;
#endif

template <int MT, int RT>
static void submit_rt2(sycl::queue& q, const float* w, const float* x, float* out, int M, int nrows, int ncols) {
    const int tg = (M + MT - 1) / MT;
    const int rg = (nrows + RT - 1) / RT;
    const size_t n_thr = (size_t)tg * rg;
    const size_t local = 16;
    const size_t global = (n_thr + local - 1) / local * local;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(local)),
                       RouterRt2Kernel<MT, RT>{w, x, out, M, nrows, ncols, 0u});
    });
}

template <int RT>
static void submit_rt2_m(sycl::queue& q, const float* w, const float* x, float* out, int M, int nrows, int ncols) {
    switch (M) {
        case 1: submit_rt2<1, RT>(q, w, x, out, M, nrows, ncols); break;
        case 2: submit_rt2<2, RT>(q, w, x, out, M, nrows, ncols); break;
        case 3: submit_rt2<3, RT>(q, w, x, out, M, nrows, ncols); break;
        case 4: submit_rt2<4, RT>(q, w, x, out, M, nrows, ncols); break;
        // 5..8: one 8-token tile; at most 2 rows per thread there (<8, 4> spills on the B70 JIT).
        default: submit_rt2<8, (RT > 2 ? 2 : RT)>(q, w, x, out, M, nrows, ncols); break;
    }
}

static int rt2_env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return dflt;
    return std::atoi(v);
}
} // namespace rt2

extern "C" int laiath_matvec_f32_batched(const float* weight, const float* input, float* output,
                                         int M, int nrows, int ncols);

extern "C" LAIATH_API
int laiath_matvec_f32_batched_rt2(const float* weight, const float* input, float* output,
                                  int M, int nrows, int ncols)
{
    if (M <= 0 || nrows <= 0 || ncols <= 0) return -4;
    if (rt2::rt2_env_int("LAIATH_RT2", 1) == 0 || M > 8 || (ncols % rt2::RT2_CH) != 0 ||
        weight == nullptr || input == nullptr || output == nullptr)
        return laiath_matvec_f32_batched(weight, input, output, M, nrows, ncols);
    try {
        auto& q = get_queue();
        static std::once_flag tier;
        std::call_once(tier, [] { std::fprintf(stderr, "[laiath] KERNEL-TIER op=router_matvec_f32 tier=fast kernel=rt2\n"); });
        // LAIATH_RT2_RT = rows per thread (1, 2 or 4; launch shape only, outputs identical; default 1).
        const int rt = rt2::rt2_env_int("LAIATH_RT2_RT", 1);
        if (rt == 4)      rt2::submit_rt2_m<4>(q, weight, input, output, M, nrows, ncols);
        else if (rt == 2) rt2::submit_rt2_m<2>(q, weight, input, output, M, nrows, ncols);
        else              rt2::submit_rt2_m<1>(q, weight, input, output, M, nrows, ncols);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32_batched_rt2 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32_batched_rt2 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] matvec_f32_batched_rt2 unknown foreign exception\n");
        return -3;
    }
}

// RT2 (b): rank top-k over m rows; the body below is submit_top_k_softmax_rank<N>'s, token for
// token, plus the row offsets (group g = row g: logits at g * stride, outputs at g * k).
template<int N>
static inline void submit_top_k_softmax_rank_rows(
    sycl::queue& q,
    const float* logits_all, int stride, int* indices_all, float* weights_all, int k, int m)
{
    static_assert(N >= LAIATH_TOPK_K_MAX && N <= 1024 && N % 16 == 0,
                  "rank top-k rows: N must be in [K_MAX, 1024] and a multiple of 16");
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_x(sycl::range<1>(N), h);
        sycl::local_accessor<float, 1> s_v(sycl::range<1>(LAIATH_TOPK_K_MAX), h);
        sycl::local_accessor<int, 1>   s_i(sycl::range<1>(LAIATH_TOPK_K_MAX), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)m * N), sycl::range<1>(N)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const size_t g = it.get_group(0);
                const float* logits = logits_all + g * (size_t)stride;
                int* indices = indices_all + g * (size_t)k;
                float* weights = weights_all + g * (size_t)k;
                const int i = (int)it.get_local_id(0);
                // NaN -> -FLT_MAX by bit test (fast-math safe; no isnan).
                const uint32_t b = sycl::bit_cast<uint32_t>(logits[i]);
                const float xi = ((b & 0x7fffffffu) > 0x7f800000u)
                    ? sycl::bit_cast<float>(0xff7fffffu) : sycl::bit_cast<float>(b);
                s_x[i] = xi;
                sycl::group_barrier(it.get_group());
                int rank = 0;
                #pragma unroll 16
                for (int j = 0; j < N; ++j) {
                    const float xj = s_x[j];   // uniform address: SLM broadcast
                    rank += ((xj > xi) | ((xj == xi) & (j < i))) ? 1 : 0;
                }
                if (rank < k) { s_v[rank] = xi; s_i[rank] = i; }
                sycl::group_barrier(it.get_group());
                if (i < k) {
                    const float mx = s_v[0];
                    float sum = 0.0f;           // same order on every lane
                    for (int t = 0; t < k; ++t) sum += sycl::exp(s_v[t] - mx);
                    indices[i] = s_i[i];
                    weights[i] = sycl::exp(s_v[i] - mx) / sum;
                }
            });
    });
}

extern "C" LAIATH_API
int laiath_top_k_softmax_rows(
    const float* logits, int stride, int* indices, float* weights,
    int n, int k, int m)
{
    if (m <= 0 || stride < n || k < 1 || k > LAIATH_TOPK_K_MAX) {
        std::fprintf(stderr, "[LAIATH] top_k_softmax_rows: bad args n=%d k=%d m=%d stride=%d\n", n, k, m, stride);
        return -4;
    }
    if (n != 512 || rt2::rt2_env_int("LAIATH_RT2", 1) == 0) {
        for (int r = 0; r < m; ++r) {
            const int rc = laiath_top_k_softmax(logits + (size_t)r * stride, indices + (size_t)r * k,
                                                weights + (size_t)r * k, n, k);
            if (rc != 0) return rc;
        }
        return 0;
    }
    try {
        auto& q = get_queue();
        submit_top_k_softmax_rank_rows<512>(q, logits, stride, indices, weights, k, m);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] top_k_softmax_rows error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] top_k_softmax_rows std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] top_k_softmax_rows unknown foreign exception\n");
        return -3;
    }
}

// R2R batch-invariance fix: decode-order m-row top-K + softmax.
// ONE launch for m rows; row r's indices / weights are bit-equal to
// `laiath_top_k_softmax` on row r alone (the seq=1 decode router): the body is
// `submit_top_k_softmax_esimd<N, K>`'s single work-item body token for token
// (same streaming min-heap, so the same heap ORDER of the K slots, same esimd
// exp / detail::sum / division softmax). The only additions: a range of m
// work-items (one per row) and the row offset. `laiath_top_k_softmax_batched`
// is NOT this order (sorted slots, scalar exp, sequential sum, reciprocal
// multiply), so the routed accumulation order and weights differ from decode.
template<int N, int K, int MODE>
static inline void submit_top_k_gating_esimd_m(
    sycl::queue& q,
    const float* logits, const float* bias, int* indices, float* weights,
    int m, float scale)
{
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::range<1>((size_t)m),
            [=](sycl::id<1> rid) SYCL_ESIMD_KERNEL {
                const size_t r = rid[0];
                top_k_gating_row_esimd<N, K, MODE>(
                    logits + r * N, bias, indices + r * K, weights + r * K, scale);
            });
    });
}

#ifdef LAIATH_TOPK_GATING_NEGCTRL
// Negative control (KD4 design doc field 10): N = 120 is not a multiple of 16
// and must fail the block_load static_assert of top_k_gating_row_esimd.
template void submit_top_k_gating_esimd_m<120, 8, TOPK_GATING_SIGMOID_BIAS>(
    sycl::queue&, const float*, const float*, int*, float*, int, float);
#endif

template<int N, int K>
static inline void submit_top_k_softmax_esimd_decode_order_m(
    sycl::queue& q,
    const float* logits, int* indices, float* weights, int m)
{
    submit_top_k_gating_esimd_m<N, K, TOPK_GATING_SOFTMAX>(
        q, logits, nullptr, indices, weights, m, 1.0f);
}

// Public FFI: m rows of [n] logits -> [m, k] indices / weights in the seq=1
// decode order. Only the decode fast-path shape (n=256, k=8) has a seq=1 ESIMD
// form; any other shape returns -1 (the seq=1 router uses a scalar single_task
// there, which has no m-row decode-order form here).
extern "C" LAIATH_API
int laiath_top_k_softmax_decode_order_m(
    const float* logits, int* indices, float* weights,
    int n, int k, int m)
{
    if (n != 256 || k != 8 || m <= 0) {
        std::fprintf(stderr,
            "[LAIATH] top_k_softmax_decode_order_m: unsupported shape n=%d k=%d m=%d (need n=256 k=8)\n",
            n, k, m);
        return -1;
    }
    try {
        auto& q = get_queue();
        submit_top_k_softmax_esimd_decode_order_m<256, 8>(q, logits, indices, weights, m);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] top_k_softmax_decode_order_m error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] top_k_softmax_decode_order_m std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] top_k_softmax_decode_order_m unknown foreign exception\n");
        return -3;
    }
}

// Public FFI (K2, task 11-24-minicpm5-15b-a25b-enable-s1-quality): the top-K
// router with a gating-mode parameter. m rows of [n] logits -> [m, k] indices
// / weights, one ESIMD work-item per row (no SLM, no barrier, no atomic: rows
// are independent and each row's result does not depend on m, so decode (m=1)
// and prefill (m>1) rows are bit-equal for equal logits).
//   mode 0 (TOPK_GATING_SOFTMAX)     : n=256 k=8 only; bias / scale ignored
//                                      (may be null); bit-equal to
//                                      laiath_top_k_softmax_decode_order_m.
//   mode 1 (TOPK_GATING_SIGMOID_BIAS): (n=160, k=16) MiniCPM5 router, or
//                                      (n=128, k=8) Inkling-2 router (KD4,
//                                      task 12-08-inkling-2-mini-enable-s1-quality,
//                                      HF Inkling2Loop router: same order,
//                                      scale = route scale 8);
//                                      bias [n] f32 required (non-null).
// Any other (mode, n, k) or m <= 0 returns -1 (no scalar fallback: the only
// callers are the shapes above; a new shape adds an instantiation here).
extern "C" LAIATH_API
int laiath_top_k_gating(
    const float* logits, const float* bias, int* indices, float* weights,
    int m, int n, int k, int mode, float scale)
{
    const bool softmax_ok = (mode == TOPK_GATING_SOFTMAX && n == 256 && k == 8);
    const bool sig_160_16 = (n == 160 && k == 16);
    const bool sig_128_8  = (n == 128 && k == 8);
    const bool sigmoid_ok = (mode == TOPK_GATING_SIGMOID_BIAS && (sig_160_16 || sig_128_8) && bias != nullptr);
    if (m <= 0 || !(softmax_ok || sigmoid_ok)) {
        std::fprintf(stderr,
            "[LAIATH] top_k_gating: unsupported call mode=%d n=%d k=%d m=%d bias=%s "
            "(need mode 0 n=256 k=8, or mode 1 n=160 k=16 / n=128 k=8 with bias)\n",
            mode, n, k, m, bias ? "set" : "null");
        return -1;
    }
    try {
        auto& q = get_queue();
        if (softmax_ok) {
            submit_top_k_gating_esimd_m<256, 8, TOPK_GATING_SOFTMAX>(
                q, logits, nullptr, indices, weights, m, 1.0f);
        } else if (sig_160_16) {
            submit_top_k_gating_esimd_m<160, 16, TOPK_GATING_SIGMOID_BIAS>(
                q, logits, bias, indices, weights, m, scale);
        } else {
            submit_top_k_gating_esimd_m<128, 8, TOPK_GATING_SIGMOID_BIAS>(
                q, logits, bias, indices, weights, m, scale);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] top_k_gating error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] top_k_gating std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] top_k_gating unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Scaled add: dst[i] += scale * src[i]
// For accumulating weighted expert outputs on GPU
// ---------------------------------------------------------------------------

static void kernel_scaled_add(
    float* __restrict__ dst,
    const float* __restrict__ src,
    float scale,
    int n,
    sycl::nd_item<1> item)
{
    int idx = item.get_global_id(0);
    if (idx < n) {
        dst[idx] += scale * src[idx];
    }
}

extern "C" LAIATH_API
int laiath_scaled_add(float* dst, const float* src, float scale, int n)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid = (n + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) { kernel_scaled_add(dst, src, scale, n, item); });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] scaled_add error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] scaled_add std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] scaled_add unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Zero: dst[0..n-1] = 0, as a KERNEL on the in-order queue (not q.memset).
//
// A `q.memset` with its event discarded is a non-kernel USM command, the same
// class as the async-copy defect documented in gpu_runtime.cpp ("Async copies"):
// on the Level-Zero v2 UR adapter, an in-order queue created WITHOUT
// enable_profiling does not order it against the next kernel, so the classic
// `zero(dst); scaled_add(dst, src, 1)` copy idiom (inkling2_loop copy_f32 /
// mix zero) read dst before the zero landed -> run-to-run divergence
// (V05, kernel-debug-handoff.json; 16/16 with profiling on or per-kernel sync).
// A kernel is ordered kernel->kernel by the in-order queue, the order the
// whole engine relies on. 16-byte lanes when dst and n allow, else 4-byte.
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_zero(float* dst, int n)
{
    try {
        if (n <= 0) return 0;
        auto& q = get_queue();
        constexpr int block = 256;
        if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0 && (n & 3) == 0) {
            const int n4 = n >> 2;
            sycl::float4* d4 = reinterpret_cast<sycl::float4*>(dst);
            const size_t grid = ((size_t)n4 + block - 1) / block * block;
            q.parallel_for(sycl::nd_range<1>(grid, block), [=](sycl::nd_item<1> it) {
                const size_t i = it.get_global_id(0);
                if (i < (size_t)n4) d4[i] = sycl::float4(0.0f);
            });
        } else {
            const size_t grid = ((size_t)n + block - 1) / block * block;
            q.parallel_for(sycl::nd_range<1>(grid, block), [=](sycl::nd_item<1> it) {
                const size_t i = it.get_global_id(0);
                if (i < (size_t)n) dst[i] = 0.0f;
            });
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] zero error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] zero std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] zero unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Shared expert gate: sigmoid(dot(weight, input))
// Single scalar output
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_dot_sigmoid(
    const float* weight, const float* input, float* output,
    int n)
{
    try {
        auto& q = get_queue();
        // Single work-group reduction
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    int tid = item.get_local_id(0);
                    auto sg = item.get_sub_group();
                    float sum = 0.0f;
                    for (int j = tid; j < n; j += WARP_SIZE) {
                        sum += weight[j] * input[j];
                    }
                    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                        sum += sycl::shift_group_left(sg, sum, offset);
                    }
                    if (tid == 0) {
                        output[0] = 1.0f / (1.0f + sycl::exp(-sum));
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] dot_sigmoid error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] dot_sigmoid std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] dot_sigmoid unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Scaled add with scalar scale from device: dst[i] += scale[0] * src[i]
// For shared expert gating where scale is computed on GPU
// ---------------------------------------------------------------------------

static void kernel_scaled_add_ptr(
    float* __restrict__ dst,
    const float* __restrict__ src,
    const float* __restrict__ scale_ptr,
    int n,
    sycl::nd_item<1> item)
{
    int idx = item.get_global_id(0);
    if (idx < n) {
        dst[idx] += scale_ptr[0] * src[idx];
    }
}

extern "C" LAIATH_API
int laiath_scaled_add_ptr(float* dst, const float* src, const float* scale_ptr, int n)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid = (n + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) { kernel_scaled_add_ptr(dst, src, scale_ptr, n, item); });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] scaled_add_ptr error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] scaled_add_ptr std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] scaled_add_ptr unknown foreign exception\n");
        return -3;
    }
}

// Batched per-row scaled-add: dst[t, i] += scale_vec[t] * src[t, i] for all
// 0<=t<m, 0<=i<n. One launch replaces seq_len-many laiath_scaled_add_ptr calls
// — used by the shared-expert full-batch oneDNN path at prefill where the
// per-token loop previously burned wall-clock on launch overhead.
//
// KD-10 sentinel m < 0 (rows = -m): weighted row combine into ONE row,
//   dst[i] = sum_{t=0..rows-1} scale_vec[t] * src[t*n + i]   (overwrite),
// one launch, bit-equal to laiath_zero(dst) followed by rows sequential
// laiath_scaled_add_ptr(dst, src + t*n, scale_vec + t) for t = 0..rows-1:
// one work-item owns each dst element, starts from +0.0f and applies
// acc = acc + scale * src in t order (a rounded product, then a rounded add:
// every SYCL TU here is built with -ffp-contract=off, build.rs
// deterministic_fp_args, so `dst += scale*src` is never fused), no atomics.
// The m >= 0 contract is unchanged.
extern "C" LAIATH_API
int laiath_scaled_add_ptr_m(float* dst, const float* src, const float* scale_vec, int m, int n)
{
    try {
        auto& q = get_queue();
        if (m < 0) {
            if (m == INT32_MIN || n < 0) return -4;
            if (n == 0) return 0;
            const int rows = -m;
            constexpr int rblock = 128;
            const size_t nn = (size_t)n;
            const size_t rgrid = (nn + rblock - 1) / rblock * rblock;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(rgrid, rblock),
                    [=](sycl::nd_item<1> item) {
                        const size_t i = item.get_global_id(0);
                        if (i >= nn) return;
                        float acc = 0.0f;
                        for (int t = 0; t < rows; ++t)
                            acc = acc + scale_vec[t] * src[(size_t)t * nn + i];
                        dst[i] = acc;
                    });
            });
            return 0;
        }
        constexpr int block = 256;
        size_t total = (size_t)m * (size_t)n;
        size_t grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    size_t gid = item.get_global_id(0);
                    if (gid >= total) return;
                    int t = (int)(gid / (size_t)n);
                    dst[gid] += scale_vec[t] * src[gid];
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] scaled_add_ptr_m error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] scaled_add_ptr_m std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] scaled_add_ptr_m unknown foreign exception\n");
        return -3;
    }
}

// MoE routed-expert weighted sum in ONE launch (MiniCPM5 decode, round 5).
//
//   dst[t, i] = sum_{j=0..k-1} w[t*k + j] * src[(t*k + j)*n + i]   (j ascending)
//               (+ add[t*n + i] when add != nullptr, added last)
//   dst_bf16[t, i] = RNE-bf16(dst[t, i])                           (when non-null)
//
// Replaces laiath_zero(dst) + k x laiath_scaled_add(dst, src_j, w_j) per token
// (+ one laiath_scaled_add(dst, add, 1.0f) + an f32->bf16 mirror copy). The
// per-element expression and the j order are the ones those launches ran
// (`acc += w * x` starting from 0, then `acc += 1.0f * add`), so the f32
// result is bit-identical; the weights are read on device, so the caller
// needs no device->host copy of the router weights. The bf16 mirror uses
// the integer RNE formula of `bf16_store` (laiath_esimd_f32_to_bf16_copy).
// No cross-work-item dependency: each work-item owns one (t, i) element.
//
// WP-PF5K (plan 8.8 rank 3): the body is shared with laiath_moe_weighted_sum_f32_m_rows.
// ROWS=false reads src row (t*k + j) (today's address); ROWS=true reads src row
// row_idx[t*k + j] (the MoE sorted buffer through its inverse permutation, so the
// prefill un-sort gather is skipped). Same j order, same expression, same add-last and
// bf16 RNE mirror, so `_rows` equals the old entry applied to the gathered rows bitwise.
// Reuse considered: a new parameter on the old extern would change its signature for
// its decode callers and two test files; the sentinel body keeps one kernel source.
//
// WP-PERF-R10K (plan §29.2 C-WSBF): S is the src element type. S = float is the code above
// unchanged; S = uint16_t (bf16) widens each src element by the exact bit cast
// `(uint32_t)x << 16` (the same `<< 16` as ESIMD bf16_load / laiath_esimd_bf16_to_f32_copy's
// vector path), so the f32 value entering `acc += scale * x` is the one the widened f32
// buffer holds and the result is bit-identical to bf16_to_f32_copy(src) + the f32 entry.
static inline float wsum_src_f32(const float* p) { return *p; }
static inline float wsum_src_f32(const uint16_t* p) { return sycl::bit_cast<float>((uint32_t)*p << 16); }

template <bool ROWS, typename S>
static int moe_weighted_sum_f32_m_impl(const S* src, const int* row_idx, const float* w,
                                       const float* add, float* dst, uint16_t* dst_bf16,
                                       int m, int k, int n)
{
    if (m <= 0 || k <= 0 || n <= 0) return -4;
    if (!src || !w || !dst) return -4;
    if (ROWS && !row_idx) return -4;
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        const size_t total = (size_t)m * (size_t)n;
        const size_t grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    const size_t gid = item.get_global_id(0);
                    if (gid >= total) return;
                    const size_t t = gid / (size_t)n;
                    const size_t i = gid - t * (size_t)n;
                    const float* wt = w + t * (size_t)k;
                    [[maybe_unused]] const S* st = src + t * (size_t)k * (size_t)n + i;
                    float acc = 0.0f;
                    for (int j = 0; j < k; ++j) {
                        float scale = wt[j];
                        if constexpr (ROWS) {
                            const size_t r = (size_t)row_idx[t * (size_t)k + j];
                            acc += scale * wsum_src_f32(src + r * (size_t)n + i);
                        } else {
                            acc += scale * wsum_src_f32(st + (size_t)j * (size_t)n);
                        }
                    }
                    // 1.0f * a + acc == acc + a exactly (fma or not).
                    if (add) acc += add[gid];
                    dst[gid] = acc;
                    if (dst_bf16) {
                        uint32_t b = sycl::bit_cast<uint32_t>(acc);
                        b += ((b >> 16) & 1u) + 0x7FFFu;
                        dst_bf16[gid] = (uint16_t)(b >> 16);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_weighted_sum_f32_m error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_weighted_sum_f32_m std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_weighted_sum_f32_m unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_moe_weighted_sum_f32_m(const float* src, const float* w, const float* add,
                                  float* dst, uint16_t* dst_bf16, int m, int k, int n)
{
    return moe_weighted_sum_f32_m_impl<false, float>(src, nullptr, w, add, dst, dst_bf16, m, k, n);
}

// dst[t,i] = sum_j w[t*k+j] * src[row_idx[t*k+j]*n + i] (+ add[t*n+i]); optional bf16
// mirror. row_idx must be non-null (-4) and each entry a valid src row (caller contract).
extern "C" LAIATH_API
int laiath_moe_weighted_sum_f32_m_rows(const float* src, const int* row_idx, const float* w,
                                       const float* add, float* dst, uint16_t* dst_bf16,
                                       int m, int k, int n)
{
    return moe_weighted_sum_f32_m_impl<true, float>(src, row_idx, w, add, dst, dst_bf16, m, k, n);
}

// WP-PERF-R10K (task 12-08-inkling-2-mini-enable-s1-perf, plan §29.2 C-WSBF):
// laiath_moe_weighted_sum_f32_m_rows with bf16 (u16) src rows; same arguments, checks (-4)
// and semantics otherwise. Bit-identical to laiath_esimd_bf16_to_f32_copy(src) followed by
// laiath_moe_weighted_sum_f32_m_rows on the widened rows (same body, same j order).
// Existing entry considered (C-NEWFFI): laiath_moe_weighted_sum_f32_m_rows takes f32 src; a
// dtype argument would change its signature for the qwen, inkling2 decode and mix callers,
// and keeping it costs the bf16 -> f32 widening copy of the whole down output per wave.
extern "C" LAIATH_API
int laiath_moe_weighted_sum_m_rows_bf16src(const uint16_t* src, const int* row_idx, const float* w,
                                           const float* add, float* dst, uint16_t* dst_bf16,
                                           int m, int k, int n)
{
    return moe_weighted_sum_f32_m_impl<true, uint16_t>(src, row_idx, w, add, dst, dst_bf16, m, k, n);
}

// S4 perf r8 M1 (task 12-08-inkling-2-mini-enable-s4-perf): multi-query form of
// laiath_moe_weighted_sum_f32_m_rows for the inkling2 prefill mix (msg 4-query, global 3-query).
// For q in 0..nq: dst_q[t,i] = sum_j w[q*w_qstride + t*k+j] * src[row_idx[t*k+j]*n + i].
// Each work-item owns one (t, i): it loads the k src values once into registers, then per query
// runs the `_m_impl` accumulation verbatim (acc = 0, j ascending, acc += scale * x; no add, no
// bf16 mirror), so dst_q is bit-identical to one `_m_rows` call with weights w + q*w_qstride
// (K-T1 test_inkling2_r8_mix_wsum_mq_bitwise). Saves (nq-1) reads of the k src rows per launch.
// No cross-work-item dependency. dst_q must not overlap src (the host checks it). K is a
// template constant so the k register values are not dynamically indexed.
// Existing entry considered: `_m_rows` serves decode and the MoE combine; a query loop in its
// body would change that shared kernel, which the round brief forbids.
template <int K>
static void mix_wsum_mq_submit(sycl::queue& q, const float* src, const int* row_idx, const float* w,
                               size_t w_qstride, float* d0, float* d1, float* d2, float* d3,
                               int nq, int m, int n, float zero)
{
    constexpr int block = 256;
    const size_t total = (size_t)m * (size_t)n;
    const size_t grid = (total + block - 1) / block * block;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(grid, block),
            [=](sycl::nd_item<1> item) {
                const size_t gid = item.get_global_id(0);
                if (gid >= total) return;
                const size_t t = gid / (size_t)n;
                const size_t i = gid - t * (size_t)n;
                float v[K];
#pragma unroll
                for (int j = 0; j < K; ++j) {
                    const size_t r = (size_t)row_idx[t * (size_t)K + j];
                    v[j] = src[r * (size_t)n + i];
                }
#pragma unroll
                for (int qq = 0; qq < 4; ++qq) {
                    if (qq >= nq) break;
                    const float* wt = w + (size_t)qq * w_qstride + t * (size_t)K;
                    // `zero` is a runtime kernel argument (+0.0f): the default icpx fp model allows
                    // no-signed-zeros, and with K unrolled a literal `0.0f + p0` is folded to p0
                    // (-0.0 where `_m_impl`'s dynamic loop keeps +0.0; K-T1 saw 10 of 2304).
                    float acc = zero;
#pragma unroll
                    for (int j = 0; j < K; ++j) {
                        float scale = wt[j];
                        acc += scale * v[j];
                    }
                    float* d = qq == 0 ? d0 : qq == 1 ? d1 : qq == 2 ? d2 : d3;
                    d[gid] = acc;
                }
            });
    });
}

extern "C" LAIATH_API
int laiath_mix_wsum_f32_mq_rows(const float* src, const int* row_idx, const float* w, int w_qstride,
                                float* d0, float* d1, float* d2, float* d3,
                                int nq, int m, int k, int n)
{
    if (m <= 0 || k <= 0 || n <= 0 || nq < 1 || nq > 4 || w_qstride < m * k) return -4;
    if (!src || !row_idx || !w || !d0) return -4;
    if ((nq > 1 && !d1) || (nq > 2 && !d2) || (nq > 3 && !d3)) return -4;
    try {
        auto& q = get_queue();
        const size_t ws = (size_t)w_qstride;
        const float zero = 0.0f;
        switch (k) {
        case 1: mix_wsum_mq_submit<1>(q, src, row_idx, w, ws, d0, d1, d2, d3, nq, m, n, zero); break;
        case 2: mix_wsum_mq_submit<2>(q, src, row_idx, w, ws, d0, d1, d2, d3, nq, m, n, zero); break;
        case 3: mix_wsum_mq_submit<3>(q, src, row_idx, w, ws, d0, d1, d2, d3, nq, m, n, zero); break;
        case 4: mix_wsum_mq_submit<4>(q, src, row_idx, w, ws, d0, d1, d2, d3, nq, m, n, zero); break;
        case 5: mix_wsum_mq_submit<5>(q, src, row_idx, w, ws, d0, d1, d2, d3, nq, m, n, zero); break;
        case 6: mix_wsum_mq_submit<6>(q, src, row_idx, w, ws, d0, d1, d2, d3, nq, m, n, zero); break;
        case 7: mix_wsum_mq_submit<7>(q, src, row_idx, w, ws, d0, d1, d2, d3, nq, m, n, zero); break;
        case 8: mix_wsum_mq_submit<8>(q, src, row_idx, w, ws, d0, d1, d2, d3, nq, m, n, zero); break;
        default: return -4;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] mix_wsum_f32_mq_rows error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] mix_wsum_f32_mq_rows std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] mix_wsum_f32_mq_rows unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Conv1d decode + SiLU (fused, single token)
//
// For each channel c in 0..channels:
//   padded = [state[c*3+0], state[c*3+1], state[c*3+2], input[c]]
//   conv_out = sum(weight[c*4+k] * padded[k] for k=0..3)
//   output[c] = conv_out * sigmoid(conv_out)  // SiLU
//   new_state[c*3+0] = state[c*3+1]
//   new_state[c*3+1] = state[c*3+2]
//   new_state[c*3+2] = input[c]
//
// state layout: [channels, kernel_size-1] = [8192, 3] channels-first
// weight layout: [channels, kernel_size] = [8192, 4] (stored as [4, 8192] in GGUF but transposed)
// Actually GGUF stores conv1d as [kernel_size, channels] = [4, 8192]
// So weight[k * channels + c] for kernel tap k, channel c
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_conv1d_decode_silu(
    const float* state,      // [channels, 3] conv history
    const float* input,      // [channels] new token QKV
    const float* weight,     // [4, channels] conv weights (GGUF layout)
    float* output,           // [channels] conv1d + SiLU output
    float* new_state,        // [channels, 3] updated state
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

                    // Gather 4 values: 3 from history + 1 new
                    float v0 = state[c * 3 + 0];
                    float v1 = state[c * 3 + 1];
                    float v2 = state[c * 3 + 2];
                    float v3 = input[c];

                    // Conv1d: weight is [channels, 4], so weight[c][k] = weight[c*4+k]
                    float acc = weight[c * 4 + 0] * v0
                              + weight[c * 4 + 1] * v1
                              + weight[c * 4 + 2] * v2
                              + weight[c * 4 + 3] * v3;

                    // SiLU
                    output[c] = acc / (1.0f + sycl::exp(-acc));

                    // Update state: shift left, append new
                    new_state[c * 3 + 0] = v1;
                    new_state[c * 3 + 1] = v2;
                    new_state[c * 3 + 2] = v3;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_decode_silu error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_decode_silu std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] conv1d_decode_silu unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// laiath_conv1d_decode_silu_batch_n  (KB2, task 12-12-bonsai27b-batch-decode,
// decision pr-bd-kb-f32-extend)
//
// N-session x M-row form of `laiath_conv1d_decode_silu` for the batched
// rotated (Bonsai) decode/verify route, ONE launch for all rows. Work-item
// (b, c) owns channel c of session b and walks that session's rows
// j = 0..seq_q[b]-1 (row = cumsum[b] + j) in order, carrying the 3-tap window
// in registers:
//   * reads the history once from conv_state_ptrs[b] ([channels,3] f32);
//   * per row: output[row] = SiLU(conv) with the SAME expression as the solo
//     kernel above, then shifts the window;
//   * when conv_pertok_ptrs != nullptr and its entry b is non-null, writes the
//     post-row window to conv_pertok_ptrs[b] + j*channels*3 (GdnPertokPool f32
//     conv row layout, channels-first [C,3]) - the window the solo per-token
//     loop writes as its `new_state` for row j;
//   * finally writes the post-last-row window back into conv_state_ptrs[b]
//     (the solo route's d2d copy of row m-1 into the live conv state; for an
//     AR step with seq_q[b] = 1 this is the solo in-place update).
// One work-item per (session, channel) owns every read and write of that
// channel's window, so there is no cross-item dependency (in place is safe).
// Each row is bit-identical to the solo per-token `laiath_conv1d_decode_silu`
// loop on that session (same TU, deterministic FP flags in build.rs);
// proven by pytorch_reference_test.rs `conv_f32_batch_n_m_matches_reference`.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_conv1d_decode_silu_batch_n(
    float* const* conv_state_ptrs,   // [batch_n] -> [channels, 3] (read, then final window)
    float* const* conv_pertok_ptrs,  // nullable; [batch_n] -> [seq_q[b], channels, 3]
    const float* input,              // [rows, channels]
    const float* weight,             // [channels, 4]
    float* output,                   // [rows, channels]
    const int* seq_q,                // [batch_n]
    const int* cumsum,               // [batch_n + 1], cumsum[0] = 0
    int batch_n,
    int channels)
{
    if (conv_state_ptrs == nullptr || seq_q == nullptr || cumsum == nullptr
        || batch_n < 0 || channels <= 0) {
        std::fprintf(stderr, "[LAIATH] conv1d_decode_silu_batch_n: bad args (state_ptrs=%p seq_q=%p cumsum=%p batch_n=%d channels=%d)\n",
                     (const void*)conv_state_ptrs, (const void*)seq_q, (const void*)cumsum, batch_n, channels);
        return -1;
    }
    if (batch_n == 0) return 0;
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        const int grid = (channels + block - 1) / block * block;
        const bool has_pertok = (conv_pertok_ptrs != nullptr);
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>(batch_n, grid), sycl::range<2>(1, block)),
                [=](sycl::nd_item<2> item) {
                    const int b = (int)item.get_global_id(0);
                    const int c = (int)item.get_global_id(1);
                    if (c >= channels) return;

                    float* st = conv_state_ptrs[b];
                    float* pt = has_pertok ? conv_pertok_ptrs[b] : nullptr;
                    const int m_b = seq_q[b];
                    const int r0 = cumsum[b];
                    const size_t row_conv = (size_t)channels * 3;

                    const float w0 = weight[c * 4 + 0];
                    const float w1 = weight[c * 4 + 1];
                    const float w2 = weight[c * 4 + 2];
                    const float w3 = weight[c * 4 + 3];

                    float v0 = st[c * 3 + 0];
                    float v1 = st[c * 3 + 1];
                    float v2 = st[c * 3 + 2];
                    for (int j = 0; j < m_b; j++) {
                        const size_t row = (size_t)(r0 + j);
                        float v3 = input[row * channels + c];

                        float acc = w0 * v0
                                  + w1 * v1
                                  + w2 * v2
                                  + w3 * v3;

                        output[row * channels + c] = acc / (1.0f + sycl::exp(-acc));

                        v0 = v1;
                        v1 = v2;
                        v2 = v3;
                        if (pt != nullptr) {
                            float* pr = pt + (size_t)j * row_conv;
                            pr[c * 3 + 0] = v0;
                            pr[c * 3 + 1] = v1;
                            pr[c * 3 + 2] = v2;
                        }
                    }
                    st[c * 3 + 0] = v0;
                    st[c * 3 + 1] = v1;
                    st[c * 3 + 2] = v2;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_decode_silu_batch_n error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] conv1d_decode_silu_batch_n std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] conv1d_decode_silu_batch_n unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// QKV split + Q/K head expansion for single token
//
// Input: qkv[qkv_dim] = [Q(n_qk_heads*s_k), K(n_qk_heads*s_k), V(n_v_heads*s_k)]
// Output: q_exp[n_v_heads*s_k], k_exp[n_v_heads*s_k], v[n_v_heads*s_k]
//
// Q head h → q_exp[h], q_exp[n_qk_heads+h], ... (rep = n_v_heads/n_qk_heads copies)
// K head h → k_exp[h], k_exp[n_qk_heads+h], ... (same rep copies)
// V passes through directly
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_qkv_split_expand(
    const float* qkv,       // [qkv_dim] input
    float* q_exp,            // [n_v_heads*s_k] Q expanded
    float* k_exp,            // [n_v_heads*s_k] K expanded
    float* v,                // [n_v_heads*s_k] V pass-through
    int n_qk_heads,
    int n_v_heads,
    int s_k)
{
    try {
        if (n_qk_heads <= 0 || n_v_heads % n_qk_heads != 0) {
            std::fprintf(stderr, "[LAIATH] laiath_qkv_split_expand: n_v_heads %d not a multiple of n_qk_heads %d\n",
                         n_v_heads, n_qk_heads);
            return -4;
        }
        auto& q_queue = get_queue();
        int q_dim = n_qk_heads * s_k;
        int k_dim = n_qk_heads * s_k;
        int v_dim = n_v_heads * s_k;
        int rep = n_v_heads / n_qk_heads;   // GDN Q/K expand factor (n_qk_heads>0 guaranteed above)

        // Copy V directly
        constexpr int block = 256;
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

        // Expand Q and K: each of n_qk_heads heads → duplicate to rep positions
        int exp_total = n_qk_heads * s_k;
        int exp_grid = (exp_total + block - 1) / block * block;
        q_queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(exp_grid, block),
                [=](sycl::nd_item<1> item) {
                    int i = item.get_global_id(0);
                    if (i >= n_qk_heads * s_k) return;

                    int head = i / s_k;
                    int dim = i % s_k;

                    float q_val = qkv[head * s_k + dim];          // Q from offset 0
                    float k_val = qkv[q_dim + head * s_k + dim];  // K from offset q_dim

                    for (int r = 0; r < rep; ++r) {
                        q_exp[(r * n_qk_heads + head) * s_k + dim] = q_val;
                        k_exp[(r * n_qk_heads + head) * s_k + dim] = k_val;
                    }
                });
        });

        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qkv_split_expand error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qkv_split_expand std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qkv_split_expand unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// laiath_qkv_split_expand_m  (KB4)
//
// Row-major M-row f32 form of `laiath_qkv_split_expand`, ONE launch:
//   qkv   [m, qkv_dim], qkv_dim = 2*n_qk_heads*s_k + n_v_heads*s_k
//   q_exp [m, n_v_heads, s_k], k_exp [m, n_v_heads, s_k], v [m, n_v_heads, s_k]
// Work-item (t, i), i < n_v_heads*s_k, writes element i of row t of all three
// outputs (dst head h = i / s_k reads src qk head h % n_qk_heads, the same map
// as the solo kernel's (r*n_qk_heads + head) store). Pure copies, so each row
// is bit-identical to the solo kernel on that row. Writes are coalesced; no
// cross-item dependency (outputs must not alias qkv). Tail lanes guarded.
// (`laiath_qkv_split_expand_seq` is not usable here: it reads channels-first.)
// rc: 0 ok (m == 0 launches nothing), -4 bad args, -1/-2/-3 launch error.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_qkv_split_expand_m(
    const float* qkv,
    float* q_exp,
    float* k_exp,
    float* v,
    int n_qk_heads,
    int n_v_heads,
    int s_k,
    int m)
{
    if (qkv == nullptr || q_exp == nullptr || k_exp == nullptr || v == nullptr
        || n_qk_heads <= 0 || n_v_heads <= 0 || s_k <= 0 || m < 0
        || n_v_heads % n_qk_heads != 0) {
        std::fprintf(stderr, "[LAIATH] laiath_qkv_split_expand_m: bad args (n_qk_heads=%d n_v_heads=%d s_k=%d m=%d)\n",
                     n_qk_heads, n_v_heads, s_k, m);
        return -4;
    }
    if (m == 0) return 0;
    try {
        auto& q_queue = get_queue();
        const int q_dim = n_qk_heads * s_k;
        const int exp_dim = n_v_heads * s_k;           // per-row stride of q_exp / k_exp / v
        const int qkv_dim = 2 * q_dim + exp_dim;
        constexpr int block = 256;
        const int grid = (exp_dim + block - 1) / block * block;
        q_queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)m, (size_t)grid),
                                             sycl::range<2>(1, block)),
                [=](sycl::nd_item<2> item) {
                    const int t = (int)item.get_global_id(0);
                    const int i = (int)item.get_global_id(1);
                    if (i >= exp_dim) return;
                    const int head = (i / s_k) % n_qk_heads;
                    const int dim = i % s_k;
                    const float* qkv_t = qkv + (size_t)t * qkv_dim;
                    const size_t o = (size_t)t * exp_dim + i;
                    q_exp[o] = qkv_t[head * s_k + dim];
                    k_exp[o] = qkv_t[q_dim + head * s_k + dim];
                    v[o]     = qkv_t[2 * q_dim + i];
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qkv_split_expand_m error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qkv_split_expand_m std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qkv_split_expand_m unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Round-71: split fused α+β output [nrows, 2*ncols] into two [nrows, ncols].
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_split_cols_f32(
    const float* src,       // [nrows, 2*ncols] fused
    float* dst_a,           // [nrows, ncols] first half
    float* dst_b,           // [nrows, ncols] second half
    int nrows,
    int ncols)              // columns per output
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int total = nrows * ncols;
        int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int i = item.get_global_id(0);
                    if (i >= total) return;
                    int row = i / ncols;
                    int col = i % ncols;
                    dst_a[i] = src[row * (2 * ncols) + col];
                    dst_b[i] = src[row * (2 * ncols) + ncols + col];
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] split_cols_f32 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] split_cols_f32 std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] split_cols_f32 unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// GDN gate: gate = ssm_a * softplus(alpha + dt_bias)
// ssm_a stores -exp(A_log) (already negated and exponentiated)
//
// ADR-007 Phase 3 provenance: the "byte-identical at ratio=2" claim in the
// design doc / ADR covers only the T1/T2/T3 pure-data-movement kernels, which
// were bit-compared against their pre-generalization versions. This T4 gate
// kernel is sound by construction but UNMEASURED: its ratio-2 output has never
// been bit-compared old-vs-new. (The doc's 1.9e-6 figure is GPU-vs-CPU-reference
// divergence, not an old-vs-new identity comparison.) Do not cite it as
// evidence of ratio-2 identity for this kernel.
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_gdn_gate(
    const float* alpha,      // [total] from alpha projection (seq*n_heads)
    const float* ssm_a,      // [n_heads] constant per layer
    const float* dt_bias,    // [n_heads] constant per layer
    float* gate,             // [total] output
    int total,                // seq_len * n_v_heads
    int n_heads)              // n_v_heads
{
    try {
        if (n_heads <= 0) {
            std::fprintf(stderr, "[LAIATH] laiath_gdn_gate: n_heads %d must be > 0\n", n_heads);
            return -4;
        }
        auto& q = get_queue();
        constexpr int block = 256;
        int grid = (total + block - 1) / block * block;
        // ssm_a and dt_bias are [n_heads], indexed by i % n_heads
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int i = item.get_global_id(0);
                    if (i >= total) return;
                    int h_idx = i % n_heads;
                    float a_val = ssm_a[h_idx];
                    float x = alpha[i] + dt_bias[h_idx];
                    float sp = (x > 20.0f) ? x : sycl::log(1.0f + sycl::exp(x));
                    gate[i] = a_val * sp;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] gdn_gate error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] gdn_gate std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] gdn_gate unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Interleaved split: deinterleave [Q(dim), Gate(dim)] × n_heads
// Input: qg[h * 2*dim + 0..dim] = Q_h, qg[h * 2*dim + dim..2*dim] = Gate_h
// Output: q[h*dim..(h+1)*dim] = Q_h, gate[h*dim..(h+1)*dim] = Gate_h
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_interleaved_split(
    const float* qg, float* q, float* gate,
    int n_heads, int head_dim)
{
    try {
        auto& queue = get_queue();
        int total = n_heads * head_dim;
        constexpr int block = 256;
        int grid = (total + block - 1) / block * block;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int i = item.get_global_id(0);
                    if (i >= total) return;
                    int head = i / head_dim;
                    int dim = i % head_dim;
                    int src_off = head * 2 * head_dim;
                    q[i] = qg[src_off + dim];
                    gate[i] = qg[src_off + head_dim + dim];
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] interleaved_split error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] interleaved_split std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] interleaved_split unknown foreign exception\n");
        return -3;
    }
}

// bf16 I/O variant of laiath_interleaved_split. Pure 2-byte data movement
// (no math), so this is a bit-for-bit copy/reshape of bf16 elements — no f32
// round-trip and no rounding. Same per-element scalar layout as the f32
// sibling above (one work-item per output element). bf16-in -> bf16-out.
extern "C" LAIATH_API
int laiath_interleaved_split_bf16(
    const uint16_t* qg, uint16_t* q, uint16_t* gate,
    int n_heads, int head_dim)
{
    try {
        auto& queue = get_queue();
        int total = n_heads * head_dim;
        constexpr int block = 256;
        int grid = (total + block - 1) / block * block;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int i = item.get_global_id(0);
                    if (i >= total) return;
                    int head = i / head_dim;
                    int dim = i % head_dim;
                    int src_off = head * 2 * head_dim;
                    q[i] = qg[src_off + dim];
                    gate[i] = qg[src_off + head_dim + dim];
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] interleaved_split_bf16 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] interleaved_split_bf16 std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] interleaved_split_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// KV write at position: dst[pos * stride .. pos * stride + stride] = src[0..stride]
// For appending one token's K/V to GPU-resident KV cache
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_kv_write_pos(
    float* dst, const float* src, int pos, int stride)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid = (stride + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int i = item.get_global_id(0);
                    if (i < stride) {
                        dst[pos * stride + i] = src[i];
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] kv_write_pos error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] kv_write_pos std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] kv_write_pos unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Fused MoE: all 8 experts + shared expert in ONE FFI call.
// Eliminates ~45 Rust↔C FFI round-trips per layer.
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_moe_fused(
    // Expert weights (all experts packed)
    const void* gate_exps,       // [n_experts, intermediate, hidden] Q4_K
    const void* up_exps,         // [n_experts, intermediate, hidden] Q4_K
    const void* down_exps,       // [n_experts, hidden, intermediate] Q5_K
    // Shared expert weights
    const void* gate_shexp,      // [shared_intermediate, hidden] Q8_0
    const void* up_shexp,        // [shared_intermediate, hidden] Q8_0
    const void* down_shexp,      // [hidden, shared_intermediate] Q8_0
    const float* gate_inp_shexp, // [hidden] F32 for dot_sigmoid
    // Input
    const float* input,          // [hidden_size] normed hidden
    // Output
    float* accum,                // [hidden_size] accumulated output
    // Expert selection (from CPU top-k)
    const int* expert_indices,   // [n_used] expert indices
    const float* expert_weights, // [n_used] softmax weights
    int n_used,                  // 8
    // Dimensions
    int intermediate,            // 512
    int hidden_size,             // 2048
    int shared_intermediate,     // 512
    long long gate_exp_bytes,    // bytes per expert in gate_exps
    long long up_exp_bytes,      // bytes per expert in up_exps
    long long down_exp_bytes,    // bytes per expert in down_exps
    // Scratch buffers (pre-allocated on GPU)
    float* s_gate,               // [intermediate]
    float* s_up,                 // [intermediate]
    float* s_act,                // [intermediate]
    float* s_down,               // [hidden_size]
    float* s_sg,                 // [shared_intermediate] shared gate
    float* s_su,                 // [shared_intermediate] shared up
    float* s_sa,                 // [shared_intermediate] shared act
    float* s_sd,                 // [hidden_size] shared down
    float* s_scalar,             // [1] shared gate scalar
    int down_dtype,              // GGML dtype for down_exps (12=Q4_K, 13=Q5_K, 14=Q6_K)
    int shexp_dtype)             // GGML dtype for shared expert trio (8=Q8_0, 14=Q6_K)
{
    auto& q = get_queue();

    // Zero accumulator (async)
    q.memset(accum, 0, hidden_size * sizeof(float));

    // NO q.wait() needed! All batched kernels read expert_indices/weights
    // directly from GPU device memory (written by GPU top-k kernel).
    // The in_order queue guarantees top-k completes before batched kernels start.

    // Batched scratch buffers (allocated once, cached as static)
    LAIATH_EXEC_CTX_GUARD("element_wise.cpp:batch_act");  // KD2b: process-static device scratch, not per-card
    static float* batch_act = nullptr;
    static float* batch_down = nullptr;
    static int batch_alloc_n = 0;

    if (batch_alloc_n < n_used) {
        if (batch_act) { sycl::free(batch_act, q); sycl::free(batch_down, q); }
        batch_act  = sycl::malloc_shared<float>(n_used * intermediate, q);
        batch_down = sycl::malloc_shared<float>(n_used * hidden_size, q);
        batch_alloc_n = n_used;
    }

    // === PARALLEL EXECUTION: selected experts on Queue A, shared expert on Queue B ===
    // Selected experts — try ESIMD Q4K, keep old Q5K for now
    laiath_esimd_moe_gate_up_swiglu_q4k_batched(
        gate_exps, up_exps, expert_indices,
        gate_exp_bytes, up_exp_bytes,
        input, batch_act,
        intermediate, hidden_size, n_used);

    // down_exps dtype varies per-layer in Qwen3.6 Q4_K_M:
    //   12 = Q4_K (blk.5+ mixed), 13 = Q5_K (all of Qwen3.5), 14 = Q6_K (blk.0 in 3.6).
    if (down_dtype == 14) {
        // Q6_K ESIMD per-batch variant — 2-3x faster than the scalar sub-group
        // `laiath_dequant_matvec_q6_k_batched` via ESIMD block_load + SIMD dequant.
        laiath_esimd_dequant_matvec_q6_k_batched_perbatch(
            down_exps, expert_indices, down_exp_bytes,
            batch_act, batch_down,
            hidden_size, intermediate, n_used);
    } else if (down_dtype == 12) {
        // Q4_K ESIMD per-batch variant — replaces the scalar sub-group path.
        // MUST be the per-batch variant. The plain `laiath_dequant_matvec_q4_k_batched`
        // takes a SINGLE shared input (designed for gate/up). Using it here gives
        // every expert expert-0's activation, which was the root cause of the
        // layer-5 cosine drop on Qwen3.6 Single 9.
        laiath_esimd_dequant_matvec_q4_k_batched_perbatch(
            down_exps, expert_indices, down_exp_bytes,
            batch_act, batch_down,
            hidden_size, intermediate, n_used);
    } else {
        // Default: Q5_K ESIMD path (fast) — Qwen3.5 and Qwen3.6 blk.0.
        laiath_esimd_dequant_matvec_q5_k_batched(
            down_exps, expert_indices, down_exp_bytes,
            batch_act, batch_down,
            hidden_size, intermediate, n_used);
    }

    // Batched weighted accumulate on Queue A
    {
        constexpr int block = 256;
        int grid = (hidden_size + block - 1) / block * block;
        float* bd = batch_down;
        auto& qq = get_queue();
        qq.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int j = item.get_global_id(0);
                    if (j < hidden_size) {
                        float sum = 0.0f;
                        for (int i = 0; i < n_used; i++) {
                            sum += expert_weights[i] * bd[i * hidden_size + j];
                        }
                        accum[j] += sum;
                    }
                });
        });
    }

    // Shared expert — dtype-aware: Q8_0 in blk.0 (both Qwen3.5 and 3.6) but Q6_K
    // from blk.5+ in Qwen3.6 Q4_K_M. All three shexp tensors share `shexp_dtype`.
    if (shexp_dtype == 14) {
        // Q6_K path — use the existing ESIMD Q6_K GEMV kernel.
        laiath_esimd_dequant_matvec_q6_k(gate_shexp, input, s_sg, shared_intermediate, hidden_size);
        laiath_esimd_dequant_matvec_q6_k(up_shexp, input, s_su, shared_intermediate, hidden_size);
        laiath_swiglu(s_sg, s_su, s_sa, shared_intermediate);
        laiath_esimd_dequant_matvec_q6_k(down_shexp, s_sa, s_sd, hidden_size, shared_intermediate);
    } else {
        // Default Q8_0 path (both Qwen3.5 and 3.6 blk.0).
        laiath_esimd_dequant_matvec_q8_0(gate_shexp, input, s_sg, shared_intermediate, hidden_size);
        laiath_esimd_dequant_matvec_q8_0(up_shexp, input, s_su, shared_intermediate, hidden_size);
        laiath_swiglu(s_sg, s_su, s_sa, shared_intermediate);
        laiath_esimd_dequant_matvec_q8_0(down_shexp, s_sa, s_sd, hidden_size, shared_intermediate);
    }
    laiath_dot_sigmoid(gate_inp_shexp, input, s_scalar, hidden_size);
    laiath_scaled_add_ptr(accum, s_sd, s_scalar, hidden_size);

    return 0;
}

// ===========================================================================
// Qwen3-8B dense-path helpers
// ===========================================================================

// ---------------------------------------------------------------------------
// F32 -> BF16 elementwise (round-to-nearest-even)
//
// Stored as u16 bit pattern (same layout as safetensors BF16). Host-side
// rounding matches the one used in tests/gpu_onednn_test.rs::f32_to_bf16.
// NaN/Inf are passed through as whatever the bit manipulation yields — OK
// for well-behaved activations from RMSNorm/RoPE/softmax.
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_f32_to_bf16(const float* src, unsigned short* dst, int n) {
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid = (n + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int i = item.get_global_id(0);
                    if (i >= n) return;
                    unsigned int bits = sycl::bit_cast<unsigned int>(src[i]);
                    unsigned int rounding_bias = 0x7FFF + ((bits >> 16) & 1);
                    dst[i] = (unsigned short)((bits + rounding_bias) >> 16);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] f32_to_bf16 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] f32_to_bf16 std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] f32_to_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Strided F32 -> BF16 (RNE), DFlash2 capture (task 12-11 plan.md sec. 9 K2).
//
// Parameterised form of laiath_f32_to_bf16 for one capture layer per launch:
//   for r in 0..rows, c in 0..row_len:
//     v = (sum_{s=0..n_avg-1} src[r*srs + s*row_len + c]) * (1.0f / n_avg)  (in order;
//         the reciprocal is rounded on the host, exact for power-of-two n_avg)
//     dst[r*drs + c] = rne_bf16(v)
// srs / drs are the src / dst row strides in elements; 0 means contiguous
// (= row_len for dst, = n_avg*row_len for src). n_avg = 1 is a plain cast and
// is bit-identical to laiath_f32_to_bf16 on the same elements; n_avg > 1 is
// the C-CAP `mean` over n_avg streams laid side by side in one src row.
// Bandwidth-bound: same 256-wide SYCL nd_range form as laiath_f32_to_bf16.
// Returns 0 ok, 1 invalid arguments (nothing submitted), -1/-2/-3 exception.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_f32_to_bf16_strided(const float* src, int src_row_stride,
                               unsigned short* dst, int dst_row_stride,
                               int row_len, int rows, int n_avg) {
    if (src == nullptr || dst == nullptr) return 1;
    if (row_len <= 0 || rows < 0 || n_avg < 1) return 1;
    if (rows == 0) return 0;
    const long long srs = src_row_stride == 0 ? (long long)n_avg * row_len : (long long)src_row_stride;
    const long long drs = dst_row_stride == 0 ? (long long)row_len : (long long)dst_row_stride;
    if (src_row_stride < 0 || dst_row_stride < 0) return 1;
    if (rows > 1 && (srs < (long long)n_avg * row_len || drs < row_len)) return 1;
    try {
        auto& q = get_queue();
        constexpr size_t block = 256;
        const size_t total = (size_t)rows * (size_t)row_len;
        const size_t grid = (total + block - 1) / block * block;
        const float inv_n = 1.0f / (float)n_avg;   // host-rounded reciprocal
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    const size_t i = item.get_global_id(0);
                    if (i >= total) return;
                    const size_t r = i / (size_t)row_len;
                    const size_t c = i - r * (size_t)row_len;
                    const float* sp = src + r * (size_t)srs + c;
                    float v = sp[0];
                    for (int s = 1; s < n_avg; s++) v += sp[(size_t)s * (size_t)row_len];
                    if (n_avg > 1) v = v * inv_n;
                    unsigned int bits = sycl::bit_cast<unsigned int>(v);
                    unsigned int rounding_bias = 0x7FFF + ((bits >> 16) & 1);
                    dst[r * (size_t)drs + c] = (unsigned short)((bits + rounding_bias) >> 16);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] f32_to_bf16_strided error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] f32_to_bf16_strided std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] f32_to_bf16_strided unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Fused scale + softmax + F32→BF16 — row-major over [rows, kv_len].
//
// Two flavors share the same warp-per-row structure; they differ only in
// whether a causal mask is applied (dense target attention uses the causal
// variant with `start_pos` offset; DFlash draft non-causal cross-attention
// uses the mask-free variant). Both write BF16 directly — the pre-fusion
// F32-output siblings were removed in task #83 because nothing called them.
//
// `rows` is n_heads * q_len. Round-to-nearest-even bit layout matches
// `laiath_f32_to_bf16`.
// ---------------------------------------------------------------------------

static inline unsigned short softmax_bf16_store(float x) {
    unsigned int bits = sycl::bit_cast<unsigned int>(x);
    unsigned int bias = 0x7FFF + ((bits >> 16) & 1);
    return static_cast<unsigned short>((bits + bias) >> 16);
}

static void kernel_causal_scale_softmax_bf16_out(
    const float* __restrict__ x,
    unsigned short* __restrict__ dst,
    int q_len,
    int kv_len,
    int start_pos,
    float scale,
    const sycl::nd_item<1>& item)
{
    const int row = item.get_group(0);
    const int qi = row % q_len;
    const int abs_pos = start_pos + qi;
    const auto sg = item.get_sub_group();
    const int tid = sg.get_local_id()[0];

    const float* row_x = x + row * kv_len;
    unsigned short* row_dst = dst + row * kv_len;

    // Phase 1: scaled + masked max.
    float max_val = -INFINITY;
    for (int col = tid; col < kv_len; col += WARP_SIZE) {
        float v = (col > abs_pos) ? -INFINITY : row_x[col] * scale;
        if (v > max_val) max_val = v;
    }
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        float other = sycl::permute_group_by_xor(sg, max_val, offset);
        if (other > max_val) max_val = other;
    }

    // Phase 2: exp + sum. Intermediate exp values stored in BF16 now —
    // the sum must happen in F32 before we know the normalizer, so we
    // recompute exp in phase 3. This matches the 2-pass structure of
    // the F32 variant but avoids an auxiliary F32 scratch buffer.
    float sum = 0.0f;
    for (int col = tid; col < kv_len; col += WARP_SIZE) {
        float v = (col > abs_pos) ? -INFINITY : row_x[col] * scale;
        sum += sycl::exp(v - max_val);
    }
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum += sycl::permute_group_by_xor(sg, sum, offset);
    }
    float inv_sum = 1.0f / sum;

    // Phase 3: re-exp + normalize + BF16 store.
    for (int col = tid; col < kv_len; col += WARP_SIZE) {
        float v = (col > abs_pos) ? -INFINITY : row_x[col] * scale;
        float p = sycl::exp(v - max_val) * inv_sum;
        row_dst[col] = softmax_bf16_store(p);
    }
}

extern "C" LAIATH_API
int laiath_causal_scale_softmax_bf16_out(
    const float* scores, unsigned short* dst,
    int n_heads, int q_len, int kv_len,
    int start_pos, float scale)
{
    try {
        auto& q = get_queue();
        const int rows = n_heads * q_len;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(rows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    kernel_causal_scale_softmax_bf16_out(
                        scores, dst, q_len, kv_len, start_pos, scale, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] causal_scale_softmax_bf16_out error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] causal_scale_softmax_bf16_out std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] causal_scale_softmax_bf16_out unknown foreign exception\n");
        return -3;
    }
}

static void kernel_scale_softmax_bf16_out(
    const float* __restrict__ x,
    unsigned short* __restrict__ dst,
    int kv_len,
    float scale,
    const sycl::nd_item<1>& item)
{
    const int row = item.get_group(0);
    const auto sg = item.get_sub_group();
    const int tid = sg.get_local_id()[0];

    const float* row_x = x + row * kv_len;
    unsigned short* row_dst = dst + row * kv_len;

    float max_val = -INFINITY;
    for (int col = tid; col < kv_len; col += WARP_SIZE) {
        float v = row_x[col] * scale;
        if (v > max_val) max_val = v;
    }
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        float other = sycl::permute_group_by_xor(sg, max_val, offset);
        if (other > max_val) max_val = other;
    }

    float sum = 0.0f;
    for (int col = tid; col < kv_len; col += WARP_SIZE) {
        sum += sycl::exp(row_x[col] * scale - max_val);
    }
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum += sycl::permute_group_by_xor(sg, sum, offset);
    }
    float inv_sum = 1.0f / sum;

    for (int col = tid; col < kv_len; col += WARP_SIZE) {
        float p = sycl::exp(row_x[col] * scale - max_val) * inv_sum;
        row_dst[col] = softmax_bf16_store(p);
    }
}

extern "C" LAIATH_API
int laiath_scale_softmax_bf16_out(
    const float* scores, unsigned short* dst,
    int n_heads, int q_len, int kv_len, float scale)
{
    try {
        auto& q = get_queue();
        const int rows = n_heads * q_len;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(rows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    kernel_scale_softmax_bf16_out(scores, dst, kv_len, scale, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] scale_softmax_bf16_out error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] scale_softmax_bf16_out std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] scale_softmax_bf16_out unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// F32 [T, H, D] → BF16 [H, T, D] (transpose the outer two dims + cast).
//
// Used for Q before attention (head-major needed for per-head batched matmul)
// and for K/V cache writes. For cache writes, `dst_head_stride_elems` lets
// the caller address `cache[h, pos..pos+T, :]` — the stride along the head
// dim in the DESTINATION buffer, in elements. For pure Q scratch where
// dst is freshly allocated [H, T, D], pass `T * D`.
// ---------------------------------------------------------------------------

static inline unsigned short f32_to_bf16_bits(float x) {
    unsigned int bits = sycl::bit_cast<unsigned int>(x);
    unsigned int bias = 0x7FFF + ((bits >> 16) & 1);
    return (unsigned short)((bits + bias) >> 16);
}

static void kernel_f32_to_bf16_thd_to_htd(
    const float* __restrict__ src,
    unsigned short* __restrict__ dst,
    int T, int H, int D,
    int dst_head_stride_elems,
    const sycl::nd_item<1>& item)
{
    const int idx = item.get_global_id(0);
    const int total = T * H * D;
    if (idx >= total) return;

    // Decompose src idx [T, H, D]:
    const int d = idx % D;
    const int tmp = idx / D;
    const int h = tmp % H;
    const int t = tmp / H;

    // Dst index [H, T, D] with per-head stride = dst_head_stride_elems:
    const int dst_idx = h * dst_head_stride_elems + t * D + d;
    dst[dst_idx] = f32_to_bf16_bits(src[idx]);
}

extern "C" LAIATH_API
int laiath_f32_to_bf16_transpose_thd_to_htd(
    const float* src, unsigned short* dst,
    int T, int H, int D, int dst_head_stride_elems)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        const int total = T * H * D;
        int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    kernel_f32_to_bf16_thd_to_htd(
                        src, dst, T, H, D, dst_head_stride_elems, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] f32_to_bf16_thd_to_htd error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] f32_to_bf16_thd_to_htd std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] f32_to_bf16_thd_to_htd unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// F32 [H, T, D] → BF16 [T, H*D] (inverse transpose + cast).
//
// Used on attention output: attn_out lives as [H, T, D] F32 after the
// scores@V matmul; o_proj expects [T, H*D] = [T, hidden_size] BF16.
// ---------------------------------------------------------------------------

static void kernel_f32_to_bf16_htd_to_thd(
    const float* __restrict__ src,
    unsigned short* __restrict__ dst,
    int H, int T, int D,
    const sycl::nd_item<1>& item)
{
    const int idx = item.get_global_id(0);
    const int total = H * T * D;
    if (idx >= total) return;

    // src [H, T, D]:
    const int d = idx % D;
    const int tmp = idx / D;
    const int t = tmp % T;
    const int h = tmp / T;

    // dst [T, H, D] (flat [T, H*D]):
    const int dst_idx = t * H * D + h * D + d;
    dst[dst_idx] = f32_to_bf16_bits(src[idx]);
}

extern "C" LAIATH_API
int laiath_f32_to_bf16_transpose_htd_to_thd(
    const float* src, unsigned short* dst,
    int H, int T, int D)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        const int total = H * T * D;
        int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    kernel_f32_to_bf16_htd_to_thd(src, dst, H, T, D, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] f32_to_bf16_htd_to_thd error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] f32_to_bf16_htd_to_thd std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] f32_to_bf16_htd_to_thd unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// F32 [H, T, D] → F32 [T, H, D] (pure layout transpose, no dtype change).
//
// Mirror of laiath_f32_to_bf16_transpose_htd_to_thd but f32→f32. Used by
// the Gemma 4 FA HD=512 prefill path: oneDNN BMM2 produces attn_out as
// [n_heads, q_len, head_dim] f32, but the o_proj matmul expects
// [seq, n_heads*head_dim] = [seq, hidden] f32 = THD layout.
// ---------------------------------------------------------------------------
static void kernel_transpose_htd_to_thd_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int H, int T, int D,
    const sycl::nd_item<1>& item)
{
    const int idx = item.get_global_id(0);
    const int total = H * T * D;
    if (idx >= total) return;
    const int d = idx % D;
    const int tmp = idx / D;
    const int t = tmp % T;
    const int h = tmp / T;
    dst[t * H * D + h * D + d] = src[idx];
}

extern "C" LAIATH_API
int laiath_transpose_htd_to_thd_f32(
    const float* src, float* dst, int H, int T, int D)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        const int total = H * T * D;
        int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    kernel_transpose_htd_to_thd_f32(src, dst, H, T, D, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] transpose_htd_to_thd_f32 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] transpose_htd_to_thd_f32 std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] transpose_htd_to_thd_f32 unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// GQA expansion on BF16 KV cache: replicate source head n_dst/n_src times.
//
// Layout (both src and dst are head-major):
//   src: [n_src_heads,  T, D]  with stride (src_head_stride_elems, D, 1)
//   dst: [n_dst_heads,  T, D]  with stride (T*D, D, 1) — fresh scratch
//
// `src_head_stride_elems` lets the caller point at a KV cache where heads
// are strided by `max_ctx * head_dim` but only `T` tokens are live.
// ---------------------------------------------------------------------------

// Fast path (kernel_optimizer run mc5-repeatkv-t129): contiguous-chunk fan-out
// copy, each work-item loads a CHUNK of one src head's live T*D span once and
// block-stores it to HPT replica dst heads. Pure u16 copy => bit-identical to
// the per-element kernel above. Falls back to the per-element kernel when
// src/dst/stride/span are not 4-byte aligned (production passes
// src = cache + win_start*D, only 2-byte aligned in general).
namespace laiath_rkv {
using namespace sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;

#ifndef CHUNK_ELEMS
#define CHUNK_ELEMS 2048
#endif
#ifndef MSG_ELEMS
#define MSG_ELEMS 256
#endif
#ifndef STORE_CACHE_HINT
#define STORE_CACHE_HINT 0   // 0 default, 2 = L1 uncached + L2 write-back (hint 1 crashes icpx; excluded)
#endif
#ifndef HEADS_PER_THREAD
#define HEADS_PER_THREAD 16
#endif
#ifndef WG_SIZE
#define WG_SIZE 16
#endif

static_assert(CHUNK_ELEMS % MSG_ELEMS == 0, "chunk multiple of msg");
static_assert(STORE_CACHE_HINT == 0 || MSG_ELEMS <= 128, "hinted store needs N<=128");

template <int N, int HINT, int ALN>
static inline void st(uint16_t* p, simd<uint16_t, N> v) {
  if constexpr (HINT == 2) {
    properties sp{alignment<ALN>, cache_hint_L1<esx::cache_hint::uncached>,
                  cache_hint_L2<esx::cache_hint::write_back>};
    block_store<uint16_t, N>(p, v, sp);
  } else {
    properties sp{alignment<ALN>};
    block_store<uint16_t, N>(p, v, sp);
  }
}

// copy one piece of N elements at element offset off of the head span to hn heads
template <int N, int HINT, int ALN>
static inline void piece(const uint16_t* s, uint16_t* d, size_t hstride, int hn) {
  properties lp{alignment<ALN>};
  simd<uint16_t, N> v = block_load<uint16_t, N>(s, lp);
  for (int hh = 0; hh < hn; ++hh) st<N, HINT, ALN>(d + hh * hstride, v);
}

template <int CH, int MSG, int HPT, int HINT, int ALN>
static void launch_fast(sycl::queue& q, const uint16_t* src, uint16_t* dst, int n_src, int n_dst,
                        int T, int D, int src_stride) {
  const int repeat = n_dst / n_src;
  const int splits = (repeat + HPT - 1) / HPT;
  const long long L = (long long)T * D;
  const int nch = (int)((L + CH - 1) / CH);
  const int g0 = (nch + WG_SIZE - 1) / WG_SIZE * WG_SIZE;
  const int g1 = n_src * splits;
  q.submit([&](sycl::handler& h) {
    h.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(g0, g1), sycl::range<2>(WG_SIZE, 1)),
        [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
          const int c = (int)it.get_global_id(0);
          const int ss = (int)it.get_global_id(1);
          if (c >= nch) return;
          const int sh = ss / splits;
          const int sp = ss - sh * splits;
          const int h0 = sp * HPT;
          const int hn = (repeat - h0) < HPT ? (repeat - h0) : HPT;
          const long long off = (long long)c * CH;
          const uint16_t* s = src + (size_t)sh * src_stride + off;
          uint16_t* d = dst + (size_t)(sh * repeat + h0) * (size_t)L + off;
          const size_t hstride = (size_t)L;
          if (off + CH <= L) {
            simd<uint16_t, CH> v;
            properties lp{alignment<ALN>};
#pragma unroll
            for (int m = 0; m < CH; m += MSG)
              v.template select<MSG, 1>(m) = block_load<uint16_t, MSG>(s + m, lp);
            for (int hh = 0; hh < hn; ++hh) {
#pragma unroll
              for (int m = 0; m < CH; m += MSG)
                st<MSG, HINT, ALN>(d + hh * hstride + m, v.template select<MSG, 1>(m));
            }
          } else {
            int rem = (int)(L - off);
            int pos = 0;
            while (rem >= 128) { piece<128, HINT, ALN>(s + pos, d + pos, hstride, hn); pos += 128; rem -= 128; }
            if (rem >= 64) { piece<64, HINT, ALN>(s + pos, d + pos, hstride, hn); pos += 64; rem -= 64; }
            if (rem >= 32) { piece<32, HINT, ALN>(s + pos, d + pos, hstride, hn); pos += 32; rem -= 32; }
            if (rem >= 16) { piece<16, HINT, ALN>(s + pos, d + pos, hstride, hn); pos += 16; rem -= 16; }
            if (rem >= 8) { piece<8, HINT, ALN>(s + pos, d + pos, hstride, hn); pos += 8; rem -= 8; }
            for (int i = 0; i < rem; ++i) {
              uint16_t x = s[pos + i];
              for (int hh = 0; hh < hn; ++hh) d[hh * hstride + pos + i] = x;
            }
          }
        });
  });
}

// Generic fallback: one work-item per element (any D, any alignment), identical to baseline.
static void launch_generic(sycl::queue& q, const uint16_t* src, uint16_t* dst, int n_src, int n_dst,
                           int T, int D, int src_stride) {
  constexpr int block = 256;
  const long long total = (long long)n_dst * T * D;
  const long long grid = (total + block - 1) / block * block;
  const int repeat = n_dst / n_src;
  q.submit([&](sycl::handler& h) {
    h.parallel_for(sycl::nd_range<1>((size_t)grid, block), [=](sycl::nd_item<1> item) {
      const long long idx = item.get_global_id(0);
      if (idx >= total) return;
      const int d = (int)(idx % D);
      const long long tmp = idx / D;
      const int t = (int)(tmp % T);
      const int dh = (int)(tmp / T);
      const int s = dh / repeat;
      dst[idx] = src[(long long)s * src_stride + (long long)t * D + d];
    });
  });
}

static void repeat_kv(sycl::queue& q, const uint16_t* src, uint16_t* dst, int n_src, int n_dst,
                      int T, int D, int src_stride) {
  const uintptr_t span_b = (uintptr_t)T * D * 2;
  const bool a16 = (((uintptr_t)src | (uintptr_t)dst | ((uintptr_t)src_stride * 2) | span_b) & 15) == 0;
  const bool a4 = (((uintptr_t)src | (uintptr_t)dst | ((uintptr_t)src_stride * 2) | span_b) & 3) == 0;
  if (T >= 1 && D >= 1 && a4 && n_src > 0 && (n_dst % n_src) == 0) {
    if (a16) {
      launch_fast<CHUNK_ELEMS, MSG_ELEMS, HEADS_PER_THREAD, STORE_CACHE_HINT, 16>(q, src, dst, n_src, n_dst, T, D, src_stride);
    } else {
      launch_fast<CHUNK_ELEMS, MSG_ELEMS, HEADS_PER_THREAD, STORE_CACHE_HINT, 4>(q, src, dst, n_src, n_dst, T, D, src_stride);
    }
    return;
  }
  launch_generic(q, src, dst, n_src, n_dst, T, D, src_stride);
}
}  // namespace laiath_rkv

extern "C" LAIATH_API
int laiath_repeat_kv_bf16(
    const unsigned short* src, unsigned short* dst,
    int n_src_heads, int n_dst_heads,
    int T, int D, int src_head_stride_elems)
{
    try {
        auto& q = get_queue();
        laiath_rkv::repeat_kv(q, src, dst, n_src_heads, n_dst_heads, T, D,
                              src_head_stride_elems);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] repeat_kv_bf16 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] repeat_kv_bf16 std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] repeat_kv_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Embedding lookup from BF16 table: gather rows for a list of token IDs,
// decoding BF16→F32 on the way out. Used at the start of dense_prefill so
// downstream norm/proj kernels get F32 inputs without a separate cast step.
//
// embed:      [vocab, hidden] BF16 (GPU-resident, ~1.25 GB for Qwen3-8B)
// input_ids:  [seq_len] int32 (GPU-resident)
// out_f32:    [seq_len, hidden] F32
// ---------------------------------------------------------------------------

static void kernel_embed_bf16_to_f32(
    const unsigned short* __restrict__ embed,
    const int* __restrict__ input_ids,
    float* __restrict__ out,
    int seq_len,
    int hidden,
    int vocab,
    const sycl::nd_item<1>& item)
{
    const int idx = item.get_global_id(0);
    const int total = seq_len * hidden;
    if (idx >= total) return;

    const int t = idx / hidden;
    const int d = idx % hidden;
    int tok_id = input_ids[t];
    // Defensive clamp against OOB token ids (e.g. the DFlash mask token
    // lands in a reserved row but not strictly beyond vocab_size).
    if (tok_id < 0 || tok_id >= vocab) tok_id = 0;
    unsigned short bits = embed[tok_id * hidden + d];
    unsigned int f32_bits = ((unsigned int)bits) << 16;
    out[idx] = sycl::bit_cast<float>(f32_bits);
}

extern "C" LAIATH_API
int laiath_embed_bf16_to_f32(
    const unsigned short* embed,
    const int* input_ids,
    float* out,
    int seq_len,
    int hidden,
    int vocab)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        const int total = seq_len * hidden;
        int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    kernel_embed_bf16_to_f32(
                        embed, input_ids, out, seq_len, hidden, vocab, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] embed_bf16_to_f32 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] embed_bf16_to_f32 std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] embed_bf16_to_f32 unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Split per-head interleaved [Q(head_dim), Gate(head_dim)] into separate
// compact Q and Gate buffers.
//
// Source layout per token t: [ Q_h0(head_dim), Gate_h0(head_dim),
//                              Q_h1(head_dim), Gate_h1(head_dim),
//                              ..., Q_h{N-1}(head_dim), Gate_h{N-1}(head_dim) ]
// `src` total: [seq, n_heads * head_dim * 2]
//
// Dst layouts (compact, per-head contiguous):
//   q_out[seq, n_heads, head_dim]
//   gate_out[seq, n_heads, head_dim]
//
// Used by FA's pre-attention split — replaces the legacy CPU shuffle
// (D2H qg, host loop, 2x H2D for q + gate) with a single in-USM kernel
// dispatch on UMA hardware.
// ---------------------------------------------------------------------------
static void kernel_interleaved_split_qg(
    const float* __restrict__ src,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    int seq, int n_heads, int head_dim,
    const sycl::nd_item<1>& item)
{
    const int idx = item.get_global_id(0);
    const int total = seq * n_heads * head_dim;
    if (idx >= total) return;

    // Decode flat idx -> (t, h, d) over the compact dst layout.
    const int d   = idx % head_dim;
    const int tmp = idx / head_dim;
    const int h   = tmp % n_heads;
    const int t   = tmp / n_heads;

    // Source channel within token t: head h's Q starts at h*2*head_dim,
    // its Gate at h*2*head_dim + head_dim.
    const int qg_dim   = n_heads * head_dim * 2;
    const int q_src    = t * qg_dim + h * (2 * head_dim) + d;
    const int gate_src = t * qg_dim + h * (2 * head_dim) + head_dim + d;

    q_out[idx]    = src[q_src];
    gate_out[idx] = src[gate_src];
}

extern "C" LAIATH_API
int laiath_interleaved_split_qg(
    const float* src, float* q_out, float* gate_out,
    int seq, int n_heads, int head_dim)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        const int total = seq * n_heads * head_dim;
        int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    kernel_interleaved_split_qg(
                        src, q_out, gate_out, seq, n_heads, head_dim, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] interleaved_split_qg error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] interleaved_split_qg std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] interleaved_split_qg unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Concat two [seq, h] f32 buffers into a [seq, 2h] buffer, placing the first
// at column offset e_off and the second at h_off within each 2h-wide row.
// Replaces a per-token loop of 2 small D2D memcpys (~2*seq launches,
// launch-bound) in MTP prefill's enorm/hnorm interleave step with a single
// fully-coalesced kernel launch.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_concat_halves_2h(
    const float* e_src, const float* h_src, float* dst,
    int seq, int h, int e_off, int h_off)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        const int two_h = 2 * h;
        const int total = seq * h;
        int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& hd) {
            hd.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    const int idx = item.get_global_id(0);
                    if (idx >= total) return;
                    const int d = idx % h;
                    const int t = idx / h;
                    const int row = t * two_h;
                    dst[row + e_off + d] = e_src[idx];
                    dst[row + h_off + d] = h_src[idx];
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] concat_halves_2h error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] concat_halves_2h std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] concat_halves_2h unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Qwen3.5/3.6-VL ViT kernels (Phase 4). Design doc: kernel-design-impl,
// two-pass session 2026-07-20 (base + bf16-out-GEMM addendum). §2-§7 +
// §A4 (laiath_add_row_bias_bf16in) of that doc. The flash/tiled attention
// kernel (§1) and the bf16-out GEMM (§A1-A3) are handled elsewhere
// (vit_flash_attn_noncausal_lgrf.cpp / onednn_ops.cpp respectively).
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// laiath_vit_layer_norm — true LayerNorm (mean+var+affine), NOT RMSNorm and
// NOT the GGUF (1+w) convention. eps is a runtime param (shape-generic
// contract, design doc §2).
//
// One work-group (WARP_SIZE lanes) per row, warp-xor reduction — structure
// copied from kernel_rms_norm above, but computing BOTH sum(x) and sum(x^2)
// in the same sweep (var = E[x^2] - E[x]^2) per doc §2's "two-pass-in-one-
// sweep" instruction, then normalizing + applying weight(gamma)/bias(beta).
// ---------------------------------------------------------------------------

static void kernel_vit_layer_norm(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ dst,
    int ncols,
    float eps,
    const sycl::nd_item<1>& item)
{
    const int row = item.get_group(0);
    const auto sg = item.get_sub_group();
    const int tid = sg.get_local_id()[0];

    const float* row_x = x + row * ncols;
    float* row_dst = dst + row * ncols;

    // Phase 1: sum(x) and sum(x^2) in one sweep.
    float sum_x = 0.0f;
    float sum_x2 = 0.0f;
    for (int col = tid; col < ncols; col += WARP_SIZE) {
        float v = row_x[col];
        sum_x += v;
        sum_x2 += v * v;
    }

    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum_x  += sycl::permute_group_by_xor(sg, sum_x, offset);
        sum_x2 += sycl::permute_group_by_xor(sg, sum_x2, offset);
    }

    const float inv_n = 1.0f / static_cast<float>(ncols);
    const float mean = sum_x * inv_n;
    const float var = sum_x2 * inv_n - mean * mean;
    const float inv_std = sycl::rsqrt(var + eps);

    // Phase 2: normalize + affine (true LayerNorm: y = (x-mean)*inv_std*gamma + beta).
    for (int col = tid; col < ncols; col += WARP_SIZE) {
        row_dst[col] = (row_x[col] - mean) * inv_std * weight[col] + bias[col];
    }
}

extern "C" LAIATH_API
int laiath_vit_layer_norm(
    const float* x, const float* weight, const float* bias,
    float* dst, int nrows, int ncols, float eps)
{
    if (nrows <= 0 || ncols <= 0) return -2;
    try {
        auto& q = get_queue();
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(nrows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    kernel_vit_layer_norm(x, weight, bias, dst, ncols, eps, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] vit_layer_norm error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] vit_layer_norm std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] vit_layer_norm unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// laiath_gelu_tanh_bias_bf16 — fused broadcast-bias-add + gelu_pytorch_tanh,
// bf16-src / f32-bias / bf16-dst. Consumes the bf16-out FFN-up GEMM result
// (laiath_onednn_matmul_bf16_bt_f32in_bf16out) directly and produces a bf16
// activation for the bf16-A FFN-down GEMM (laiath_onednn_matmul_bf16_bt),
// keeping the whole [P,4304] FFN intermediate at bf16 width (ViT scratch-budget
// fix; avoids the two separate f32 [P,4304] buffers of add_row_bias + gelu_tanh).
// Math: y = 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3))), computed in f32 after widening the
// bf16 src (bits<<16), then RTE-truncated back to bf16 on store. dst may alias
// src (same bf16 width, per-element). bias broadcast over columns: bias[i % n].
// ---------------------------------------------------------------------------

static inline uint16_t f32_to_bf16_rte(float f) {
    uint32_t bits = sycl::bit_cast<uint32_t>(f);
    // round-to-nearest-even, matching laiath_f32_to_bf16 convention.
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t round_bias = 0x7fffu + lsb;
    bits += round_bias;
    return static_cast<uint16_t>(bits >> 16);
}

static void kernel_gelu_tanh_bias_bf16(
    const uint16_t* __restrict__ src_bf16,
    const float* __restrict__ bias,
    uint16_t* __restrict__ dst_bf16,
    int n,
    int total,
    const sycl::nd_item<1>& item)
{
    int idx = item.get_global_id(0);
    if (idx < total) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        constexpr float kCoeff = 0.044715f;
        uint32_t bits = static_cast<uint32_t>(src_bf16[idx]) << 16;
        float v = sycl::bit_cast<float>(bits) + bias[idx % n];
        float inner = kSqrt2OverPi * (v + kCoeff * v * v * v);
        float y = 0.5f * v * (1.0f + sycl::tanh(inner));
        dst_bf16[idx] = f32_to_bf16_rte(y);
    }
}

extern "C" LAIATH_API
int laiath_gelu_tanh_bias_bf16(
    const uint16_t* src_bf16, const float* bias, uint16_t* dst_bf16, int m, int n)
{
    if (m <= 0 || n <= 0) return -2;
    try {
        auto& q = get_queue();
        const int total = m * n;
        constexpr int block = 256;
        int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    kernel_gelu_tanh_bias_bf16(src_bf16, bias, dst_bf16, n, total, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] gelu_tanh_bias_bf16 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] gelu_tanh_bias_bf16 std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] gelu_tanh_bias_bf16 unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// laiath_gelu_erf — plain erf GELU (merger). Separate kernel from the tanh
// GELU (laiath_gelu_tanh_bias_bf16) per design doc §4 (different formula/call site).
// y = 0.5*x*(1 + erf(x/sqrt(2)))
// Structure copied from kernel_silu.
// ---------------------------------------------------------------------------

static void kernel_gelu_erf(
    const float* __restrict__ x,
    float* __restrict__ dst,
    int n,
    const sycl::nd_item<1>& item)
{
    int i = item.get_global_id(0);
    if (i < n) {
        constexpr float kInvSqrt2 = 0.7071067811865476f;
        float v = x[i];
        dst[i] = 0.5f * v * (1.0f + sycl::erf(v * kInvSqrt2));
    }
}

extern "C" LAIATH_API
int laiath_gelu_erf(const float* x, float* dst, int n)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid = (n + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) { kernel_gelu_erf(x, dst, n, item); });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] gelu_erf error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] gelu_erf std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] gelu_erf unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// laiath_vit_rope_2d_cast_htd — 2D vision RoPE (Qwen3.5/3.6-VL, design doc §5)
// fused with laiath_f32_to_bf16_transpose_thd_to_htd. rotate_half split-half over
// the FULL head_dim (pair (i, i+head_dim/2)), cos/sin READ from a precomputed
// [P, head_dim] table (no on-device theta computation), cos/sin per patch and
// shared across heads; the caller invokes it once for Q and once for K. The
// result is cast to bf16 (f32_to_bf16_bits) and stored directly to the HTD
// (head-major) layout instead of round-tripping through a THD f32 buffer.
//
// One WI per (patch p, head h, pair i), i in [0, half_dim). Source x is
// THD [p, n_heads, head_dim] f32 (seq-major); dst is HTD [n_heads, p,
// head_dim] bf16 (head-major), with `dst_head_stride_elems` = p*head_dim
// for a fresh scratch destination.
// ---------------------------------------------------------------------------

static void kernel_vit_rope_2d_cast_htd(
    const float* __restrict__ x,
    unsigned short* __restrict__ dst,
    const float* __restrict__ cos_t,
    const float* __restrict__ sin_t,
    int n_heads,
    int head_dim,
    int half_dim,
    int dst_head_stride_elems,
    const sycl::nd_item<1>& item)
{
    const int idx = item.get_global_id(0);

    // Decompose idx into (p, h, i) where i < half_dim.
    const int heads_half = n_heads * half_dim;
    const int p_idx = idx / heads_half;
    const int rem = idx % heads_half;
    const int h = rem / half_dim;
    const int i = rem % half_dim;

    const int base = (p_idx * n_heads + h) * head_dim;
    const int cs_base = p_idx * head_dim;

    const float x0 = x[base + i];
    const float x1 = x[base + i + half_dim];
    const float c0 = cos_t[cs_base + i];
    const float s0 = sin_t[cs_base + i];
    const float c1 = cos_t[cs_base + i + half_dim];
    const float s1 = sin_t[cs_base + i + half_dim];

    const float out0 = x0 * c0 - x1 * s0;
    const float out1 = x1 * c1 + x0 * s1;

    const int dst_base = h * dst_head_stride_elems + p_idx * head_dim;
    dst[dst_base + i]            = f32_to_bf16_bits(out0);
    dst[dst_base + i + half_dim] = f32_to_bf16_bits(out1);
}

extern "C" LAIATH_API
int laiath_vit_rope_2d_cast_htd(
    const float* x, unsigned short* dst, const float* cos, const float* sin,
    int p, int n_heads, int head_dim, int dst_head_stride_elems)
{
    if (p <= 0 || n_heads <= 0 || head_dim <= 0 || (head_dim % 2) != 0) return -2;
    try {
        auto& q = get_queue();
        const int half_dim = head_dim / 2;
        const int total = p * n_heads * half_dim;
        constexpr int block = 256;
        int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    if (item.get_global_id(0) < static_cast<unsigned>(total))
                        kernel_vit_rope_2d_cast_htd(
                            x, dst, cos, sin, n_heads, head_dim, half_dim,
                            dst_head_stride_elems, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] vit_rope_2d_cast_htd error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] vit_rope_2d_cast_htd std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] vit_rope_2d_cast_htd unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// laiath_vit_pos_embed_gather_add — 4-tap bilinear gather + add. Design doc §6.
//
// pos_table rows are CONTIGUOUS `width`-element vectors at offset idx*width
// (GGUF dim-reversal of PyTorch's nn.Embedding row-major layout) — NOT
// strided by num_pos. indices/weights are tap-major [4, P]: idx[t*P+p],
// w[t*P+p]. One WG (WARP_SIZE lanes) per output row p; each lane strides
// c += WARP_SIZE across `width` columns. 4 taps unrolled. In-place add into
// `hidden`. Debug bounds-assert on idx (0 <= idx < num_pos).
// ---------------------------------------------------------------------------

static void kernel_vit_pos_embed_gather_add(
    float* __restrict__ hidden,
    const float* __restrict__ pos_table,
    const int* __restrict__ indices,
    const float* __restrict__ weights,
    int p_count,
    int width,
    int num_pos,
    const sycl::nd_item<1>& item)
{
    const int p = item.get_group(0);
    const auto sg = item.get_sub_group();
    const int tid = sg.get_local_id()[0];

    // Load the 4 (index, weight) taps for this row once.
    int idx0 = indices[0 * p_count + p];
    int idx1 = indices[1 * p_count + p];
    int idx2 = indices[2 * p_count + p];
    int idx3 = indices[3 * p_count + p];
    float w0 = weights[0 * p_count + p];
    float w1 = weights[1 * p_count + p];
    float w2 = weights[2 * p_count + p];
    float w3 = weights[3 * p_count + p];

#ifndef NDEBUG
    assert(idx0 >= 0 && idx0 < num_pos);
    assert(idx1 >= 0 && idx1 < num_pos);
    assert(idx2 >= 0 && idx2 < num_pos);
    assert(idx3 >= 0 && idx3 < num_pos);
#else
    (void)num_pos;
#endif

    float* row_hidden = hidden + (size_t)p * width;
    const float* row0 = pos_table + (size_t)idx0 * width;
    const float* row1 = pos_table + (size_t)idx1 * width;
    const float* row2 = pos_table + (size_t)idx2 * width;
    const float* row3 = pos_table + (size_t)idx3 * width;

    for (int c = tid; c < width; c += WARP_SIZE) {
        float acc = row_hidden[c];
        acc += w0 * row0[c];
        acc += w1 * row1[c];
        acc += w2 * row2[c];
        acc += w3 * row3[c];
        row_hidden[c] = acc;
    }
}

extern "C" LAIATH_API
int laiath_vit_pos_embed_gather_add(
    float* hidden, const float* pos_table,
    const int* indices, const float* weights,
    int p, int width, int num_pos)
{
    if (p <= 0 || width <= 0 || num_pos <= 0) return -2;
    try {
        auto& q = get_queue();
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(p * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    kernel_vit_pos_embed_gather_add(
                        hidden, pos_table, indices, weights, p, width, num_pos, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] vit_pos_embed_gather_add error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] vit_pos_embed_gather_add std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] vit_pos_embed_gather_add unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// laiath_add_row_bias — broadcast [N] bias into [M,N] rows. Design doc §7.
// dst[m,n] = src[m,n] + bias[n]. In-place allowed (dst may equal src).
// Structure copied from kernel_add with modulo broadcast (one WI per flat
// element idx over M*N, block=256).
// ---------------------------------------------------------------------------

static void kernel_add_row_bias(
    const float* __restrict__ src,
    const float* __restrict__ bias,
    float* __restrict__ dst,
    int n,
    int total,
    const sycl::nd_item<1>& item)
{
    int idx = item.get_global_id(0);
    if (idx < total) {
        dst[idx] = src[idx] + bias[idx % n];
    }
}

extern "C" LAIATH_API
int laiath_add_row_bias(const float* src, const float* bias, float* dst, int m, int n)
{
    if (m <= 0 || n <= 0) return -2;
    try {
        auto& q = get_queue();
        const int total = m * n;
        constexpr int block = 256;
        int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    kernel_add_row_bias(src, bias, dst, n, total, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] add_row_bias error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] add_row_bias std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] add_row_bias unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// laiath_add_row_bias_bf16in — bf16-src / f32-bias / f32-dst sibling of
// laiath_add_row_bias (design doc §A4). Consumes the bf16-out GEMM outputs
// (qkv-proj, ffn-up-proj) directly, avoiding a materialized f32 copy of the
// raw matmul output. NOT in-place (src is bf16 width, dst is f32 width —
// different sizes, cannot alias). bf16->f32 widen: bits << 16 (standard
// bf16 bit-pattern placement in the upper 16 bits of an f32, lower 16 zero).
// ---------------------------------------------------------------------------

static void kernel_add_row_bias_bf16in(
    const uint16_t* __restrict__ src_bf16,
    const float* __restrict__ bias,
    float* __restrict__ dst,
    int n,
    int total,
    const sycl::nd_item<1>& item)
{
    int idx = item.get_global_id(0);
    if (idx < total) {
        uint32_t bits = static_cast<uint32_t>(src_bf16[idx]) << 16;
        float v = sycl::bit_cast<float>(bits);
        dst[idx] = v + bias[idx % n];
    }
}

extern "C" LAIATH_API
int laiath_add_row_bias_bf16in(
    const uint16_t* src_bf16, const float* bias, float* dst, int m, int n)
{
    if (m <= 0 || n <= 0) return -2;
    try {
        auto& q = get_queue();
        const int total = m * n;
        constexpr int block = 256;
        int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    kernel_add_row_bias_bf16in(src_bf16, bias, dst, n, total, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] add_row_bias_bf16in error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] add_row_bias_bf16in std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] add_row_bias_bf16in unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// laiath_vit_qkv_split_f32 — split concatenated [p, qkv_dim] f32 QKV matmul
// output into three contiguous [p, hidden_size] f32 buffers (Q, K, V).
// Pure copy, no math, no cast. qkv_dim = 3*hidden_size; column bands:
// [0,H)=Q, [H,2H)=K, [2H,3H)=V. One WI per idx in [0, p*hidden_size).
// ---------------------------------------------------------------------------

static void kernel_vit_qkv_split_f32(
    const float* __restrict__ qkv,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int hidden_size,
    int total,
    const sycl::nd_item<1>& item)
{
    const int idx = item.get_global_id(0);
    if (idx >= total) return;

    const int row = idx / hidden_size;
    const int c = idx % hidden_size;
    const int row_base = row * (3 * hidden_size);

    q_out[idx] = qkv[row_base + c];
    k_out[idx] = qkv[row_base + hidden_size + c];
    v_out[idx] = qkv[row_base + 2 * hidden_size + c];
}

extern "C" LAIATH_API
int laiath_vit_qkv_split_f32(
    const float* qkv, float* q_out, float* k_out, float* v_out,
    int p, int hidden_size)
{
    if (p <= 0 || hidden_size <= 0) return -2;
    try {
        auto& q = get_queue();
        const int total = p * hidden_size;
        constexpr int block = 256;
        int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    kernel_vit_qkv_split_f32(
                        qkv, q_out, k_out, v_out, hidden_size, total, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] vit_qkv_split_f32 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] vit_qkv_split_f32 std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] vit_qkv_split_f32 unknown foreign exception\n");
        return -3;
    }
}


// ---------------------------------------------------------------------------
// Q5_K blocks -> f32 (embedding rows gathered on the host as packed bytes). One work-item per 256-value
// block (176 B: d, dmin fp16, scales 12, qh 32, qs 128). Every value is d*sc*q - dmin*m with d*sc*q and dmin*m
// exact in f32, so the single rounding matches the f64 reference dequant cast to f32 (bit-identical).
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_q5k_blocks_to_f32(const uint8_t* packed, float* out, int nblocks)
{
    try {
        auto& q = get_queue();
        q.parallel_for(sycl::range<1>((size_t)nblocks), [=](sycl::id<1> id) {
            const size_t b = id[0];
            const uint8_t* blk = packed + b * 176;
            const float d = (float)sycl::bit_cast<sycl::half>((uint16_t)(blk[0] | (blk[1] << 8)));
            const float dmin = (float)sycl::bit_cast<sycl::half>((uint16_t)(blk[2] | (blk[3] << 8)));
            const uint8_t* sc = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* qs = blk + 48;
            float* y = out + b * 256;
            for (int chunk = 0; chunk < 4; ++chunk) {
                const int is = chunk * 2;
                const uint8_t u1 = (uint8_t)(1 << (chunk * 2)), u2 = (uint8_t)(2 << (chunk * 2));
                int s0, m0, s1, m1;
                if (is < 4) { s0 = sc[is] & 63; m0 = sc[is + 4] & 63; }
                else { s0 = (sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4); m0 = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4); }
                const int j = is + 1;
                if (j < 4) { s1 = sc[j] & 63; m1 = sc[j + 4] & 63; }
                else { s1 = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m1 = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
                const float d1 = d * (float)s0, mm1 = dmin * (float)m0, d2 = d * (float)s1, mm2 = dmin * (float)m1;
                const uint8_t* ql = qs + chunk * 32;
                for (int l = 0; l < 32; ++l) {
                    const float lo = (float)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0));
                    const float hi = (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0));
                    y[is * 32 + l] = d1 * lo - mm1;
                    y[(is + 1) * 32 + l] = d2 * hi - mm2;
                }
            }
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q5k_blocks_to_f32: %s\n", e.what());
        return -1;
    } catch (...) {
        return -2;
    }
}
