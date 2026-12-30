// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// LAIATH element-wise SYCL kernels: RMSNorm, SiLU, Add, Mul, SwiGLU.
//
// WARP_SIZE=16 for Intel iGPU.
// RMSNorm: one work-group per row, warp reduction for sum-of-squares.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <limits>
#include "ffi.h"
#include "exec_ctx.h"
#include "kv_paged_nsess.h"

extern sycl::queue& get_queue();
// Access second queue via FFI helper (avoids C++ name mangling issues)
extern "C" int laiath_gpu_sync_all(void);

// Forward declarations for cross-file kernel calls (same DLL)
extern "C" int laiath_dequant_matvec_q4_k(const void*, const float*, float*, int, int);
// Q4_K SOA (d, dmin, scales, qs) single-matvec — bit-identical to the AOS
// laiath_dequant_matvec_q4_k. Consumed by the Q4_K shared-expert branch.
extern "C" int laiath_dequant_matvec_q4_k_soa_aosparity(const void*, const void*, const void*, const void*, const float*, float*, int, int);
extern "C" int laiath_dequant_matvec_q5_k(const void*, const float*, float*, int, int);
extern "C" int laiath_dequant_matvec_q8_0(const void*, const float*, float*, int, int);
extern "C" int laiath_esimd_dequant_matvec_q8_0(const void*, const float*, float*, int, int);
extern "C" int laiath_esimd_dequant_matvec_q6_k(const void*, const float*, float*, int, int);
// Single-expert Q5_K ESIMD matvec — used as the AOS per-token fallback in the
// multi-M MoE fused kernel when down_dtype==13 (Q5_K on UD-Q4_K_M experts).
extern "C" int laiath_esimd_dequant_matvec_q5_k(const void*, const float*, float*, int, int);
extern "C" int laiath_esimd_dequant_matvec_q6_k_soa_aosparity(
    const void* ql, const void* qh, const void* scales, const void* d,
    const float* input, float* output, int nrows, int ncols);
// Q4_K SOA (d, dmin, scales, qs) ESIMD f32-in/f32-out matvec — replaces the
// scalar laiath_dequant_matvec_q4_k_soa_aosparity above in the Q4_K shexp
// f32 fallback (design: qwen36-pruned-v2-q4k-shexp-esimd-fallback-2026-07-22).
extern "C" int laiath_esimd_dequant_matvec_q4_k_soa_aosparity(
    const void* d_base, const void* dmin_base, const void* scales_base,
    const void* qs_base, const float* input, float* output,
    int nrows, int ncols);
extern "C" int laiath_esimd_dequant_matvec_q8_0_soa(
    const void* scales, const void* values,
    const float* input, float* output, int nrows, int ncols);
extern "C" int laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(
    const void* scales, const void* values,
    const float* input, float* output, int nrows, int ncols);
extern "C" int laiath_esimd_dequant_matvec_q4_0(const void*, const float*, float*, int, int);
extern "C" int laiath_esimd_dequant_matvec_q4_0_soa(const void*, const void*, const float*, float*, int, int);
extern "C" int laiath_dequant_matvec_q4_k_batched(const void*, const int*, long long, const float*, float*, int, int, int);
extern "C" int laiath_dequant_matvec_q4_k_batched_perbatch(const void*, const int*, long long, const float*, float*, int, int, int);
extern "C" int laiath_dequant_matvec_q5_k_batched(const void*, const int*, long long, const float*, float*, int, int, int);
extern "C" int laiath_dequant_matvec_q6_k_batched(const void*, const int*, long long, const float*, float*, int, int, int);
extern "C" int laiath_esimd_dequant_matvec_q5_k_batched(const void*, const int*, long long, const float*, float*, int, int, int);
extern "C" int laiath_esimd_moe_gate_up_swiglu_q4k_batched(const void*, const void*, const int*, long long, long long, const float*, float*, int, int, int);
extern "C" int laiath_esimd_moe_gate_up_swiglu_q4k_batched_bf16in(const void*, const void*, const int*, long long, long long, const uint16_t*, float*, int, int, int);
extern "C" int laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused(const void*, const void*, const void*, const void*, const void*, const void*, const void*, const void*, const int*, const float*, float*, int, int, int);
extern "C" int laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in(const void*, const void*, const void*, const void*, const void*, const void*, const void*, const void*, const int*, const uint16_t*, float*, int, int, int);
extern "C" int laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit(const void*, const void*, const void*, const void*, const void*, const void*, const void*, const void*, const int*, const uint16_t*, float*, int, int, int);
extern "C" int laiath_esimd_dequant_matvec_q6_k_batched_perbatch(const void*, const int*, long long, const float*, float*, int, int, int);
extern "C" int laiath_esimd_dequant_matvec_q4_k_batched_perbatch(const void*, const int*, long long, const float*, float*, int, int, int);
// SOA batched down kernels for routed experts (aligned block_load).
extern "C" int laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch(const void*, const void*, const void*, const void*, const int*, const float*, float*, int, int, int);
extern "C" int laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch(const void*, const void*, const void*, const void*, const int*, const float*, float*, int, int, int);
// Multi-M variants of Q4_K_M MoE routed-expert kernels (eliminate per-token M-loop).
extern "C" int laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit_m(
    const void*, const void*, const void*, const void*,
    const void*, const void*, const void*, const void*,
    const int*, const uint16_t*, float*, int, int, int, int);
// Q5_K SOA MoE routed gate+up fused kernels (Q5_K_M gate/up experts).
extern "C" int laiath_esimd_moe_gate_up_swiglu_q5_k_soa_fused(
    const void*, const void*, const void*, const void*, const void*,
    const void*, const void*, const void*, const void*, const void*,
    const int*, const float*, float*, int, int, int);
extern "C" int laiath_esimd_moe_gate_up_swiglu_q5_k_soa_fused_bf16in(
    const void*, const void*, const void*, const void*, const void*,
    const void*, const void*, const void*, const void*, const void*,
    const int*, const uint16_t*, float*, int, int, int);
extern "C" int laiath_esimd_moe_gate_up_swiglu_q5_k_soa_fused_bf16in_ksplit_m(
    const void*, const void*, const void*, const void*, const void*,
    const void*, const void*, const void*, const void*, const void*,
    const int*, const uint16_t*, float*, int, int, int, int);
// Q8_0 SOA bf16in seq=1 and multi-M kernels — used for Q8_0 routed down experts
// in Q5_K_M (3 anomalous layers use Q8_0 down instead of Q6_K).
extern "C" int laiath_esimd_dequant_matvec_q8_0_soa_bf16in(
    const void*, const void*, const uint16_t*, float*, int, int);
// Q8_0 SOA batched-per-expert down (f32-in). AR seq=1 + multi-M variants
// replace the per-expert AOS `laiath_esimd_dequant_matvec_q8_0` loop used on
// the 3 Q5_K_M layers whose routed down is Q8_0 instead of Q6_K.
extern "C" int laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch(
    const void*, const void*,
    const int*, const float*, float*, int, int, int);
extern "C" int laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch_m(
    const void*, const void*,
    const int*, const float*, float*, int, int, int, int);
extern "C" int laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch_m(
    const void*, const void*, const void*, const void*,
    const int*, const float*, float*, int, int, int, int);
extern "C" int laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_m(
    const void*, const void*, const void*, const void*,
    const int*, const float*, float*, int, int, int, int);
// Q5_K SOA MoE down — 5-view (d, dmin, scales, qh, qs). seq=1 + multi-M.
// Required for UD-Q4_K_M (ffn_down_exps=Q5_K, not Q6_K).
extern "C" int laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch(
    const void*, const void*, const void*, const void*, const void*,
    const int*, const float*, float*, int, int, int);
extern "C" int laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_m(
    const void*, const void*, const void*, const void*, const void*,
    const int*, const float*, float*, int, int, int, int);
extern "C" int laiath_esimd_moe_gate_up_swiglu_q4_0_batched(const void*, const void*, const int*, long long, long long, const float*, float*, int, int, int);
extern "C" int laiath_esimd_dequant_matvec_q4_0_batched(const void*, const int*, long long, const float*, float*, int, int, int);
extern "C" int laiath_esimd_moe_gate_up_swiglu_q4_0_soa_batched(const void*, const void*, const void*, const void*, const int*, const float*, float*, int, int, int);
extern "C" int laiath_esimd_dequant_matvec_q4_0_soa_batched(const void*, const void*, const int*, const float*, float*, int, int, int);
extern "C" int laiath_esimd_moe_gate_up_swiglu_q4_0_soa_batched_bf16(const void*, const void*, const void*, const void*, const int*, const uint16_t*, uint16_t*, int, int, int);
extern "C" int laiath_esimd_dequant_matvec_q4_0_soa_batched_bf16(const void*, const void*, const int*, const uint16_t*, uint16_t*, int, int, int);
// Design A: M-batched variants (same math per-(t,e,row); one grid over all M tokens × n_used experts × rows_per_batch rows).
extern "C" int laiath_esimd_moe_gate_up_swiglu_q4_0_soa_batched_bf16_m(const void*, const void*, const void*, const void*, const int*, const uint16_t*, uint16_t*, int, int, int, int);
extern "C" int laiath_esimd_dequant_matvec_q4_0_soa_batched_bf16_m(const void*, const void*, const int*, const uint16_t*, uint16_t*, int, int, int, int);
extern "C" int laiath_esimd_dot_sigmoid_bf16(const float*, const uint16_t*, float*, int);
// Forward declarations for fused shexp SOA bf16in + dot_sigmoid kernels (defined in esimd_moe_batched.cpp).
// These fuse dot_sigmoid into the same kernel launch as gate+up+SwiGLU,
// matching the Q4_0 2-launch pattern (gate+up+swiglu+dot_sigmoid + down+scaled_accum).
extern "C" int laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in(
    const void*, const void*, const void*, const void*,
    const uint16_t*, float*,
    const float*, float*,
    int, int);
extern "C" int laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in(
    const void*, const void*, const void*, const void*,
    const void*, const void*, const void*, const void*,
    const uint16_t*, float*,
    const float*, float*,
    int, int);
extern "C" int laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in(
    const void*, const void*, const void*, const void*,
    const void*, const void*, const void*, const void*,
    const uint16_t*, float*,
    const float*, float*,
    int, int);
extern "C" int laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16(
    const void*, const void*, const float*, uint16_t*, const float*, int, int);
extern "C" int laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16(
    const void*, const void*, const void*, const void*,
    const float*, uint16_t*, const float*, int, int);
extern "C" int laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16(
    const void*, const void*, const void*, const void*,
    const float*, uint16_t*, const float*, int, int);
// Task 1 fused shared-expert kernels (dot_sigmoid fused into gate+up+swiglu,
// and scaled-accum bf16 fused into the down projection).
extern "C" int laiath_esimd_moe_gate_up_swiglu_dot_sigmoid_q4_0_soa_bf16(
    const void*, const void*, const void*, const void*,
    const int*, const uint16_t*, uint16_t*,
    const float*, float*,
    int, int, int);
extern "C" int laiath_esimd_dequant_matvec_q4_0_soa_bf16in_scaled_accum_bf16(
    const void*, const void*, const uint16_t*, uint16_t*, const float*,
    int, int);
// M-batched shared-expert fused kernels (one launch for all M tokens).
extern "C" int laiath_esimd_moe_gate_up_swiglu_dot_sigmoid_q4_0_soa_bf16_m(
    const void*, const void*, const void*, const void*,
    const uint16_t*, uint16_t*,
    const float*, float*,
    int, int, int);
extern "C" int laiath_esimd_dequant_matvec_q4_0_soa_bf16in_scaled_accum_bf16_m(
    const void*, const void*, const uint16_t*, uint16_t*, const float*,
    int, int, int);
// M-batched Q8_0/Q6_K shexp SOA bf16in kernels (one launch for all M tokens).
extern "C" int laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in_m(
    const void*, const void*, const void*, const void*,
    const uint16_t*, float*,
    const float*, float*,
    int, int, int);
extern "C" int laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in_m(
    const void*, const void*, const void*, const void*,
    const void*, const void*, const void*, const void*,
    const uint16_t*, float*,
    const float*, float*,
    int, int, int);
extern "C" int laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in_m(
    const void*, const void*, const void*, const void*,
    const void*, const void*, const void*, const void*,
    const uint16_t*, float*,
    const float*, float*,
    int, int, int);
extern "C" int laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16_m(
    const void*, const void*, const float*, uint16_t*, const float*,
    int, int, int);
extern "C" int laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16_m(
    const void*, const void*, const void*, const void*,
    const float*, uint16_t*, const float*,
    int, int, int);
extern "C" int laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16_m(
    const void*, const void*, const void*, const void*,
    const float*, uint16_t*, const float*,
    int, int, int);

// forward declarations for helpers the moe_fused_int4 body
// calls. These are defined in mergeback's element_wise.cpp / esimd_fused.cpp
// and are linked into the same DLL.
extern "C" int laiath_fused_scaled_add_f32_to_bf16(
    uint16_t* dst_bf16, const float* src_f32, const float* scalar_ptr, int n);
extern "C" int laiath_dot_sigmoid(
    const float* weight, const float* input, float* output, int n);
extern "C" int laiath_scaled_add_ptr(
    float* dst, const float* src, const float* scale_ptr, int n);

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
// Step-2.2: bf16-native RMSNorm: reads bf16 x, writes bf16 dst.
// Weight stays f32 (it's a small vector, not worth the precision loss).
// Identical numerics to kernel_rms_norm modulo a bf16 round-trip on x and
// one on each output lane.
// ---------------------------------------------------------------------------

static void kernel_rms_norm_bf16(
    const uint16_t* __restrict__ x,
    const float*    __restrict__ weight,
    uint16_t*       __restrict__ dst,
    int ncols,
    float eps,
    const sycl::nd_item<1>& item)
{
    using sycl::ext::oneapi::bfloat16;
    const int row = item.get_group(0);
    const auto sg = item.get_sub_group();
    const int tid = sg.get_local_id()[0];

    const uint16_t* row_x = x + row * ncols;
    uint16_t*       row_dst = dst + row * ncols;

    float ss = 0.0f;
    for (int col = tid; col < ncols; col += WARP_SIZE) {
        float v = static_cast<float>(sycl::bit_cast<bfloat16>(row_x[col]));
        ss += v * v;
    }
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        ss += sycl::permute_group_by_xor(sg, ss, offset);
    }
    float scale = sycl::rsqrt(ss / static_cast<float>(ncols) + eps);

    for (int col = tid; col < ncols; col += WARP_SIZE) {
        float v = static_cast<float>(sycl::bit_cast<bfloat16>(row_x[col]));
        float r = v * scale * weight[col];
        bfloat16 bv = static_cast<bfloat16>(r);
        row_dst[col] = sycl::bit_cast<uint16_t>(bv);
    }
}


// ---------------------------------------------------------------------------
// Step-2.2: bf16-native elementwise add: dst[i] = a[i] + b[i] with all three
// operands as bf16. Internally computes in f32 and rounds on store.
// Used by the residual-add step in the decode layer loop.
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// BF16 round-trip (Step 1 of the BF16-activation migration):
//   buf[i] = float(bfloat16(buf[i]))
// In-place, scalar, used to simulate bf16 activation / KV precision without
// changing any kernel signature. Relies on sycl::ext::oneapi::bfloat16 for
// IEEE round-to-nearest-even. Gated at the Rust call site by LAIATH_BF16_ACT.
// ---------------------------------------------------------------------------

static void kernel_bf16_roundtrip(
    float* __restrict__ buf,
    int n,
    const sycl::nd_item<1>& item)
{
    using sycl::ext::oneapi::bfloat16;
    int i = item.get_global_id(0);
    if (i < n) {
        buf[i] = static_cast<float>(static_cast<bfloat16>(buf[i]));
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

static void kernel_softmax(
    const float* __restrict__ x,
    float* __restrict__ dst,
    int ncols,
    const sycl::nd_item<1>& item)
{
    const int row = item.get_group(0);
    const auto sg = item.get_sub_group();
    const int tid = sg.get_local_id()[0];

    const float* row_x = x + row * ncols;
    float* row_dst = dst + row * ncols;

    // Phase 1: find row max
    float max_val = -INFINITY;
    for (int col = tid; col < ncols; col += WARP_SIZE) {
        float v = row_x[col];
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
        float e = sycl::exp(row_x[col] - max_val);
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

// Step-3 Task 2: bf16 weight + bf16 input router matvec.
// Weight is packed bf16 (u16), input is bf16 (u16), output is f32.
// Accumulation in f32 for precision.
static void kernel_matvec_bf16w_bf16in(
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ input,
    float* __restrict__ dst,
    int ncols,
    sycl::nd_item<1> item)
{
    using sycl::ext::oneapi::bfloat16;
    const int row = item.get_group(0);
    const int tid = item.get_local_id(0);
    auto sg = item.get_sub_group();

    float sum = 0.0f;
    const uint16_t* row_ptr = weight + row * ncols;
    for (int j = tid; j < ncols; j += WARP_SIZE) {
        float w = static_cast<float>(sycl::bit_cast<bfloat16>(row_ptr[j]));
        float x = static_cast<float>(sycl::bit_cast<bfloat16>(input[j]));
        sum += w * x;
    }

    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum += sycl::permute_group_by_xor(sg, sum, offset);
    }

    if (tid == 0) {
        dst[row] = sum;
    }
}


// f32 weight × f32 input, bf16 output. For alpha/beta F32 projections
// where the consumer is a bf16 kernel.
static void kernel_matvec_f32_out_bf16(
    const float* __restrict__ weight,
    const float* __restrict__ input,
    uint16_t* __restrict__ dst,
    int ncols,
    sycl::nd_item<1> item)
{
    using sycl::ext::oneapi::bfloat16;
    const int row = item.get_group(0);
    const int tid = item.get_local_id(0);
    auto sg = item.get_sub_group();

    float sum = 0.0f;
    const float* row_ptr = weight + row * ncols;
    for (int j = tid; j < ncols; j += WARP_SIZE) {
        sum += row_ptr[j] * input[j];
    }
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum += sycl::permute_group_by_xor(sg, sum, offset);
    }
    if (tid == 0) {
        dst[row] = sycl::bit_cast<uint16_t>(static_cast<bfloat16>(sum));
    }
}

// f32 weight × bf16 input → bf16 output. For alpha/beta projections
// where input is bf16 scratch and output feeds bf16 GDN gate/sigmoid.
static void kernel_matvec_f32w_bf16io(
    const float* __restrict__ weight,
    const uint16_t* __restrict__ input,
    uint16_t* __restrict__ dst,
    int ncols,
    sycl::nd_item<1> item)
{
    using sycl::ext::oneapi::bfloat16;
    const int row = item.get_group(0);
    const int tid = item.get_local_id(0);
    auto sg = item.get_sub_group();

    float sum = 0.0f;
    const float* row_ptr = weight + row * ncols;
    for (int j = tid; j < ncols; j += WARP_SIZE) {
        float x = static_cast<float>(sycl::bit_cast<bfloat16>(input[j]));
        sum += row_ptr[j] * x;
    }
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum += sycl::permute_group_by_xor(sg, sum, offset);
    }
    if (tid == 0) {
        dst[row] = sycl::bit_cast<uint16_t>(static_cast<bfloat16>(sum));
    }
}

// Work-item body of the router matvec (f32 weight x bf16 input -> f32), for an explicit `row`.
// Shared by laiath_matvec_f32w_bf16in (row = group id) and laiath_matvec_f32w_bf16in_dual
// (WP-F2, plan §17.11.4: row = group id modulo nrows) so both compute every element with the
// identical reduction order.
static inline void kernel_matvec_f32w_bf16in_row(
    const float* __restrict__ weight,
    const uint16_t* __restrict__ input,
    float* __restrict__ dst,
    int ncols,
    int row,
    sycl::nd_item<1> item)
{
    using sycl::ext::oneapi::bfloat16;
    const int tid = item.get_local_id(0);
    auto sg = item.get_sub_group();

    float sum = 0.0f;
    const float* row_ptr = weight + row * ncols;
    for (int j = tid; j < ncols; j += WARP_SIZE) {
        float x = static_cast<float>(sycl::bit_cast<bfloat16>(input[j]));
        sum += row_ptr[j] * x;
    }
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum += sycl::permute_group_by_xor(sg, sum, offset);
    }
    if (tid == 0) {
        dst[row] = sum;
    }
}

static void kernel_matvec_f32w_bf16in(
    const float* __restrict__ weight,
    const uint16_t* __restrict__ input,
    float* __restrict__ dst,
    int ncols,
    sycl::nd_item<1> item)
{
    kernel_matvec_f32w_bf16in_row(weight, input, dst, ncols, (int)item.get_group(0), item);
}

// WP-F2 dual router (plan §17.11.4, DA-28): ONE launch computes out0 = w0 x in (this layer's
// router) and out1 = w1 x in (next layer's prediction, same input). Groups [0, nrows) take
// (w0, out0), groups [nrows, 2*nrows) take (w1, out1); each element uses the single kernel's
// work-item body, so out0 / out1 are bit-identical to two laiath_matvec_f32w_bf16in calls.
extern "C" LAIATH_API
int laiath_matvec_f32w_bf16in_dual(
    const float* w0, const float* w1, const uint16_t* input,
    float* out0, float* out1,
    int nrows, int ncols)
{
    if (nrows <= 0 || ncols <= 0) return -1;
    try {
        auto& q = get_queue();
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>((size_t)2 * nrows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    const int g     = (int)item.get_group(0);
                    const int which = g >= nrows ? 1 : 0;
                    const int row   = g - which * nrows;
                    kernel_matvec_f32w_bf16in_row(which ? w1 : w0, input, which ? out1 : out0,
                                                  ncols, row, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32w_bf16in_dual error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32w_bf16in_dual error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] matvec_f32w_bf16in_dual unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_matvec_f32w_bf16in(
    const float* weight, const uint16_t* input, float* output,
    int nrows, int ncols)
{
    try {
        auto& q = get_queue();
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(nrows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    kernel_matvec_f32w_bf16in(weight, input, output, ncols, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32w_bf16in error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32w_bf16in error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] matvec_f32w_bf16in unknown foreign exception\n");
        return -3;
    }
}

// ESIMD path for seq=1 at production shape (nrows=32, ncols=2048 divisible by 64).
// Layout: one WG per row; K_SPLIT=32 threads per WG cooperate on the row's dot.
// Each thread block_loads simd<float,64> weights + simd<bf16,64> inputs for
// ncols/K_SPLIT = 64 elements → one 256B aligned load per op. Partial sums
// reduced via SLM; thread 0 writes bf16 output with RTE rounding matching the
// previous kernel's `static_cast<bfloat16>(f32)` path.
//
// Occupancy: 32 WGs × 32 threads = 1024 HW threads (up from 32×16=512 in the
// legacy sub-group path). Launch-bound workload at nrows=32 benefits most from
// the K-split because each WG now does ~32× less serial work per thread.
static void laiath_matvec_f32w_bf16io_esimd_k32(
    sycl::queue& q,
    const float* weight, const uint16_t* input, uint16_t* output,
    int nrows, int ncols)
{
    using namespace sycl::ext::intel::esimd;
    using bfloat16 = sycl::ext::oneapi::bfloat16;
    constexpr int K_SPLIT = 16;
    constexpr int VL      = 128;  // 512 B block_load per thread
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(nrows * K_SPLIT, K_SPLIT),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr uint32_t SLM_SIZE = K_SPLIT * (uint32_t)sizeof(float);
                slm_init(SLM_SIZE);

                const int row   = (int)it.get_group(0);
                const int k_tid = (int)it.get_local_id(0);
                const int k_per_thread = ncols / K_SPLIT;   // 64 at prod shape
                const int k_start      = k_tid * k_per_thread;

                simd<float, VL> acc = 0.0f;
                const float*    row_ptr = weight + (size_t)row * ncols;
                const uint16_t* in_ptr  = input;

                // At production shape k_per_thread == VL so this is one iter.
                // Tolerate larger ncols with a K_SPLIT*VL-strided loop.
                #pragma unroll 1
                for (int k = k_start; k < k_start + k_per_thread; k += VL) {
                    simd<float,    VL> w = block_load<float,    VL>(row_ptr + k);
                    simd<uint16_t, VL> xb = block_load<uint16_t, VL>(in_ptr  + k);
                    // bit_cast<bf16>(uint16) then convert to f32 — matches the
                    // per-lane bit_cast<bfloat16>(uint16_t) in the legacy path.
                    simd<bfloat16, VL> xbf = xb.bit_cast_view<bfloat16>();
                    simd<float,    VL> xf  = convert<float>(xbf);
                    acc += w * xf;
                }

                float partial = detail::sum<float, float, VL>(acc);

                uint32_t slm_off = (uint32_t)k_tid * (uint32_t)sizeof(float);
                slm_block_store<float, 1>(slm_off, simd<float,1>(partial));
                barrier();

                if (k_tid == 0) {
                    simd<float, K_SPLIT> parts = slm_block_load<float, K_SPLIT>(0);
                    float full = detail::sum<float, float, K_SPLIT>(parts);
                    // RTE bf16 round matching `static_cast<bfloat16>(f32)`.
                    uint32_t rbits    = sycl::bit_cast<uint32_t>(full);
                    uint32_t rounding = ((rbits >> 16) & 1u) + 0x7FFFu;
                    rbits = rbits + rounding;
                    output[row] = (uint16_t)(rbits >> 16);
                }
            });
    });
}

extern "C" LAIATH_API
int laiath_matvec_f32w_bf16io(
    const float* weight, const uint16_t* input, uint16_t* output,
    int nrows, int ncols)
{
    try {
        auto& q = get_queue();
        // ESIMD fast path: ncols divisible by (K_SPLIT=32)*(VL=64)=2048 and
        // aligned loads satisfied. Production shape (ncols=2048) hits this.
        if (ncols >= 2048 && (ncols % 2048) == 0) {
            laiath_matvec_f32w_bf16io_esimd_k32(q, weight, input, output, nrows, ncols);
            return 0;
        }
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(nrows * WARP_SIZE, WARP_SIZE),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                    kernel_matvec_f32w_bf16io(weight, input, output, ncols, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32w_bf16io error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32w_bf16io error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] matvec_f32w_bf16io unknown foreign exception\n");
        return -3;
    }
}

// Multi-M variant: one launch handles m tokens x nrows outputs.
// weight [nrows, ncols] shared across all m; input [m, ncols] bf16;
// output [m, nrows] bf16. Math-identical to m sequential
// `laiath_matvec_f32w_bf16io(weight, input+t*ncols, output+t*nrows, ...)`
// calls -- same tid partition, same warp-reduce, same bf16 rounding.
// Used by fast_batched_verify GDN alpha/beta projections to eliminate the
// per-token submit launch overhead (launch-bound at nrows=32, ncols=2048).
// ESIMD multi-M path: mirrors the seq=1 ESIMD kernel but with an outer
// (group) dimension over m tokens. Launch: nd_range<2>(m*nrows, K_SPLIT)
// via range<2>(m, nrows*K_SPLIT). Each WG handles one (t,row); each of
// K_SPLIT threads covers ncols/K_SPLIT cols via block_load.
static void laiath_matvec_f32w_bf16io_m_esimd_k32(
    sycl::queue& q,
    const float* weight, const uint16_t* input, uint16_t* output,
    int nrows, int ncols, int m)
{
    using namespace sycl::ext::intel::esimd;
    using bfloat16 = sycl::ext::oneapi::bfloat16;
    constexpr int K_SPLIT = 16;
    constexpr int VL      = 128;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(
                sycl::range<2>(m, nrows * K_SPLIT),
                sycl::range<2>(1, K_SPLIT)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                constexpr uint32_t SLM_SIZE = K_SPLIT * (uint32_t)sizeof(float);
                slm_init(SLM_SIZE);

                const int t     = (int)it.get_group(0);
                const int row   = (int)it.get_group(1);
                const int k_tid = (int)it.get_local_id(1);
                const int k_per_thread = ncols / K_SPLIT;
                const int k_start      = k_tid * k_per_thread;

                const float*    row_ptr = weight + (size_t)row * ncols;
                const uint16_t* in_ptr  = input  + (size_t)t   * ncols;

                simd<float, VL> acc = 0.0f;
                #pragma unroll 1
                for (int k = k_start; k < k_start + k_per_thread; k += VL) {
                    simd<float,    VL> w  = block_load<float,    VL>(row_ptr + k);
                    simd<uint16_t, VL> xb = block_load<uint16_t, VL>(in_ptr  + k);
                    simd<bfloat16, VL> xbf = xb.bit_cast_view<bfloat16>();
                    simd<float,    VL> xf  = convert<float>(xbf);
                    acc += w * xf;
                }

                float partial = detail::sum<float, float, VL>(acc);
                uint32_t slm_off = (uint32_t)k_tid * (uint32_t)sizeof(float);
                slm_block_store<float, 1>(slm_off, simd<float,1>(partial));
                barrier();

                if (k_tid == 0) {
                    simd<float, K_SPLIT> parts = slm_block_load<float, K_SPLIT>(0);
                    float full = detail::sum<float, float, K_SPLIT>(parts);
                    uint32_t rbits    = sycl::bit_cast<uint32_t>(full);
                    uint32_t rounding = ((rbits >> 16) & 1u) + 0x7FFFu;
                    rbits = rbits + rounding;
                    output[(size_t)t * nrows + row] = (uint16_t)(rbits >> 16);
                }
            });
    });
}

// T6-β multi-M variant of the fused α+β kernel (the seq=1 fused entry was
// removed: no caller). Launch: 2 * m * nrows groups; outer m×α split selects (t, row, which).
static void laiath_matvec_f32w_bf16io_m_esimd_k32_ab(
    sycl::queue& q,
    const float* alpha_weight, const float* beta_weight,
    const uint16_t* input,
    uint16_t* alpha_out, uint16_t* beta_out,
    int nrows, int ncols, int m)
{
    using namespace sycl::ext::intel::esimd;
    using bfloat16 = sycl::ext::oneapi::bfloat16;
    constexpr int K_SPLIT = 16;
    constexpr int VL      = 128;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(
                sycl::range<2>(m, 2 * nrows * K_SPLIT),
                sycl::range<2>(1, K_SPLIT)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                constexpr uint32_t SLM_SIZE = K_SPLIT * (uint32_t)sizeof(float);
                slm_init(SLM_SIZE);

                const int t         = (int)it.get_group(0);
                const int row_group = (int)it.get_group(1);
                const int which     = row_group / nrows;      // 0 = α, 1 = β
                const int row       = row_group % nrows;
                const int k_tid     = (int)it.get_local_id(1);
                const int k_per_thread = ncols / K_SPLIT;
                const int k_start      = k_tid * k_per_thread;

                const float* wt_base = (which == 0) ? alpha_weight : beta_weight;
                uint16_t*    out_bf  = (which == 0) ? alpha_out    : beta_out;

                const float*    row_ptr = wt_base + (size_t)row * ncols;
                const uint16_t* in_ptr  = input  + (size_t)t   * ncols;

                simd<float, VL> acc = 0.0f;
                #pragma unroll 1
                for (int k = k_start; k < k_start + k_per_thread; k += VL) {
                    simd<float,    VL> w  = block_load<float,    VL>(row_ptr + k);
                    simd<uint16_t, VL> xb = block_load<uint16_t, VL>(in_ptr  + k);
                    simd<bfloat16, VL> xbf = xb.bit_cast_view<bfloat16>();
                    simd<float,    VL> xf  = convert<float>(xbf);
                    acc += w * xf;
                }

                float partial = detail::sum<float, float, VL>(acc);
                uint32_t slm_off = (uint32_t)k_tid * (uint32_t)sizeof(float);
                slm_block_store<float, 1>(slm_off, simd<float,1>(partial));
                barrier();

                if (k_tid == 0) {
                    simd<float, K_SPLIT> parts = slm_block_load<float, K_SPLIT>(0);
                    float full = detail::sum<float, float, K_SPLIT>(parts);
                    uint32_t rbits    = sycl::bit_cast<uint32_t>(full);
                    uint32_t rounding = ((rbits >> 16) & 1u) + 0x7FFFu;
                    rbits = rbits + rounding;
                    out_bf[(size_t)t * nrows + row] = (uint16_t)(rbits >> 16);
                }
            });
    });
}

// Public FFI: fused α+β multi-M. Same I/O layout as calling _m twice.
extern "C" LAIATH_API
int laiath_matvec_f32w_bf16io_m_ab(
    const float* alpha_weight, const float* beta_weight,
    const uint16_t* input,
    uint16_t* alpha_out, uint16_t* beta_out,
    int nrows, int ncols, int m)
{
    try {
        auto& q = get_queue();
        if (ncols >= 2048 && (ncols % 2048) == 0) {
            laiath_matvec_f32w_bf16io_m_esimd_k32_ab(
                q, alpha_weight, beta_weight, input,
                alpha_out, beta_out, nrows, ncols, m);
            return 0;
        }
        // Fallback: two separate sub-group launches (same as _m default path).
        using bfloat16 = sycl::ext::oneapi::bfloat16;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>(m, nrows * WARP_SIZE),
                    sycl::range<2>(1, WARP_SIZE)),
                [=](sycl::nd_item<2> item) [[intel::reqd_sub_group_size(16)]] {
                    const int t   = (int)item.get_group(0);
                    const int row = (int)item.get_group(1);
                    const int tid = (int)item.get_local_id(1);
                    auto sg = item.get_sub_group();
                    const float*    row_ptr = alpha_weight + (size_t)row * ncols;
                    const uint16_t* in_ptr  = input        + (size_t)t   * ncols;
                    float sum = 0.0f;
                    for (int j = tid; j < ncols; j += WARP_SIZE) {
                        float x = static_cast<float>(sycl::bit_cast<bfloat16>(in_ptr[j]));
                        sum += row_ptr[j] * x;
                    }
                    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                        sum += sycl::permute_group_by_xor(sg, sum, offset);
                    }
                    if (tid == 0) {
                        alpha_out[(size_t)t * nrows + row] =
                            sycl::bit_cast<uint16_t>(static_cast<bfloat16>(sum));
                    }
                });
        });
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>(m, nrows * WARP_SIZE),
                    sycl::range<2>(1, WARP_SIZE)),
                [=](sycl::nd_item<2> item) [[intel::reqd_sub_group_size(16)]] {
                    const int t   = (int)item.get_group(0);
                    const int row = (int)item.get_group(1);
                    const int tid = (int)item.get_local_id(1);
                    auto sg = item.get_sub_group();
                    const float*    row_ptr = beta_weight + (size_t)row * ncols;
                    const uint16_t* in_ptr  = input       + (size_t)t   * ncols;
                    float sum = 0.0f;
                    for (int j = tid; j < ncols; j += WARP_SIZE) {
                        float x = static_cast<float>(sycl::bit_cast<bfloat16>(in_ptr[j]));
                        sum += row_ptr[j] * x;
                    }
                    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                        sum += sycl::permute_group_by_xor(sg, sum, offset);
                    }
                    if (tid == 0) {
                        beta_out[(size_t)t * nrows + row] =
                            sycl::bit_cast<uint16_t>(static_cast<bfloat16>(sum));
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32w_bf16io_m_ab error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32w_bf16io_m_ab error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] matvec_f32w_bf16io_m_ab unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_matvec_f32w_bf16io_m(
    const float* weight, const uint16_t* input, uint16_t* output,
    int nrows, int ncols, int m)
{
    using sycl::ext::oneapi::bfloat16;
    try {
        auto& q = get_queue();
        if (ncols >= 2048 && (ncols % 2048) == 0) {
            laiath_matvec_f32w_bf16io_m_esimd_k32(q, weight, input, output, nrows, ncols, m);
            return 0;
        }
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>(m, nrows * WARP_SIZE),
                    sycl::range<2>(1, WARP_SIZE)),
                [=](sycl::nd_item<2> item) [[intel::reqd_sub_group_size(16)]] {
                    const int t   = (int)item.get_group(0);       // 0..m-1
                    const int row = (int)item.get_group(1);       // 0..nrows-1
                    const int tid = (int)item.get_local_id(1);    // 0..WARP_SIZE-1
                    auto sg = item.get_sub_group();

                    const float* row_ptr   = weight + (size_t)row * ncols;
                    const uint16_t* in_ptr = input  + (size_t)t   * ncols;
                    float sum = 0.0f;
                    for (int j = tid; j < ncols; j += WARP_SIZE) {
                        float x = static_cast<float>(sycl::bit_cast<bfloat16>(in_ptr[j]));
                        sum += row_ptr[j] * x;
                    }
                    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                        sum += sycl::permute_group_by_xor(sg, sum, offset);
                    }
                    if (tid == 0) {
                        output[(size_t)t * nrows + row] =
                            sycl::bit_cast<uint16_t>(static_cast<bfloat16>(sum));
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32w_bf16io_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32w_bf16io_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] matvec_f32w_bf16io_m unknown foreign exception\n");
        return -3;
    }
}


// Batched matvec f32: one kernel launch handles all M tokens × nrows outputs.
// Layout: weight [nrows, ncols] shared across all M rows; input [M, ncols];
// output [M, nrows]. One workgroup per (token, row) pair, WARP_SIZE threads
// each. Replaces M separate laiath_matvec_f32 calls with one submit —
// eliminates M-1 kernel launch latencies (~20 us each on PTL). Used by the
// MoE prefill router so seq_len router-matvec calls collapse to one.
//
// Work-item body for one (token t, row) pair, shared by laiath_matvec_f32_batched and
// laiath_matvec_f32_batched_dual (WP-F2) so both use the identical reduction order.
static inline void kernel_matvec_f32_batched_row(
    const float* __restrict__ weight, const float* __restrict__ input, float* __restrict__ output,
    int nrows, int ncols, int t, int row, sycl::nd_item<2> item)
{
    const int tid = (int)item.get_local_id(1);    // 0..WARP_SIZE-1
    auto sg = item.get_sub_group();

    const float* row_ptr = weight + (size_t)row * ncols;
    const float* in_ptr  = input  + (size_t)t   * ncols;
    float sum = 0.0f;
    for (int j = tid; j < ncols; j += WARP_SIZE) {
        sum += row_ptr[j] * in_ptr[j];
    }
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum += sycl::permute_group_by_xor(sg, sum, offset);
    }
    if (tid == 0) {
        output[(size_t)t * nrows + row] = sum;
    }
}

extern "C" LAIATH_API
int laiath_matvec_f32_batched(
    const float* weight, const float* input, float* output,
    int M, int nrows, int ncols)
{
    try {
        auto& q = get_queue();
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>(M, nrows * WARP_SIZE),
                    sycl::range<2>(1, WARP_SIZE)),
                [=](sycl::nd_item<2> item) [[intel::reqd_sub_group_size(16)]] {
                    const int t   = (int)item.get_group(0);       // 0..M-1
                    const int row = (int)item.get_group(1);       // 0..nrows-1
                    kernel_matvec_f32_batched_row(weight, input, output, nrows, ncols, t, row, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32_batched error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32_batched error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] matvec_f32_batched unknown foreign exception\n");
        return -3;
    }
}

// WP-F2 dual router (plan §17.11.4, DA-28): ONE launch computes out0 = in x w0^T (this layer's
// router, [M, nrows]) and out1 = in x w1^T (next layer's prediction, same input). Dim-0 groups
// [0, M) take (w0, out0), [M, 2M) take (w1, out1); each element uses the single kernel's body,
// so out0 / out1 are bit-identical to two laiath_matvec_f32_batched calls.
extern "C" LAIATH_API
int laiath_matvec_f32_batched_dual(
    const float* w0, const float* w1, const float* input,
    float* out0, float* out1,
    int M, int nrows, int ncols)
{
    if (M <= 0 || nrows <= 0 || ncols <= 0) return -1;
    try {
        auto& q = get_queue();
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>((size_t)2 * M, (size_t)nrows * WARP_SIZE),
                    sycl::range<2>(1, WARP_SIZE)),
                [=](sycl::nd_item<2> item) [[intel::reqd_sub_group_size(16)]] {
                    const int g     = (int)item.get_group(0);     // 0..2M-1
                    const int which = g >= M ? 1 : 0;
                    const int t     = g - which * M;              // 0..M-1
                    const int row   = (int)item.get_group(1);     // 0..nrows-1
                    kernel_matvec_f32_batched_row(which ? w1 : w0, input, which ? out1 : out0,
                                                  nrows, ncols, t, row, item);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32_batched_dual error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32_batched_dual error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] matvec_f32_batched_dual unknown foreign exception\n");
        return -3;
    }
}

// WP-PF5K (plan 8.8 rank 2): token x row tiled batched f32 matvec. Same signature and the
// same result BIT FOR BIT as laiath_matvec_f32_batched: every output (t, row) is computed by
// the same sub-group expression as kernel_matvec_f32_batched_row - lane `tid` accumulates
// `sum += row[j] * in[j]` for j = tid, tid + WARP_SIZE, ... from 0.0f (same FP contraction,
// no explicit fma), then the xor butterfly offset = WARP_SIZE/2 .. 1, lane 0 stores. The only
// change is that one sub-group owns a TT x RT tile of outputs, so each weight element is read
// once per TT tokens and each input element once per RT rows (the old entry re-reads the 8 KB
// weight row and the 8 KB input row for every single output: ~1.3 GB of cache traffic at
// m=512, nrows=160, ncols=2048, vs ~0.16 GB here).
// Reuse considered: the old entry (13 callers across arches and decode, and the off path of
// the A/B) is not re-tiled in place, so other arches' timing and the A/B stay unchanged; the
// dual entry shares the old body for the same reason. No SLM, no atomics, no cross-WG
// reduction: each work-group is one sub-group writing a disjoint output tile.
// Tails: tile rows/tokens past nrows/M are clamped to the last valid row/token for the
// loads (in bounds) and their stores are skipped.
template <int TT, int RT>
static inline void kernel_matvec_f32_batched_tile(
    const float* __restrict__ weight, const float* __restrict__ input, float* __restrict__ output,
    int M, int nrows, int ncols, int t0, int r0, sycl::nd_item<2> item)
{
    const int tid = (int)item.get_local_id(1);    // 0..WARP_SIZE-1
    auto sg = item.get_sub_group();

    const float* row_ptr[RT];
    const float* in_ptr[TT];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
        const int row = sycl::min(r0 + r, nrows - 1);
        row_ptr[r] = weight + (size_t)row * ncols;
    }
#pragma unroll
    for (int a = 0; a < TT; ++a) {
        const int t = sycl::min(t0 + a, M - 1);
        in_ptr[a] = input + (size_t)t * ncols;
    }
    float sum[TT][RT];
#pragma unroll
    for (int a = 0; a < TT; ++a)
#pragma unroll
        for (int r = 0; r < RT; ++r) sum[a][r] = 0.0f;

    for (int j = tid; j < ncols; j += WARP_SIZE) {
        float wv[RT];
#pragma unroll
        for (int r = 0; r < RT; ++r) wv[r] = row_ptr[r][j];
#pragma unroll
        for (int a = 0; a < TT; ++a) {
            const float x = in_ptr[a][j];
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                sum[a][r] += wv[r] * x;
            }
        }
    }
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
#pragma unroll
        for (int a = 0; a < TT; ++a)
#pragma unroll
            for (int r = 0; r < RT; ++r)
                sum[a][r] += sycl::permute_group_by_xor(sg, sum[a][r], offset);
    }
    if (tid == 0) {
#pragma unroll
        for (int a = 0; a < TT; ++a) {
            const int t = t0 + a;
            if (t >= M) break;
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                const int row = r0 + r;
                if (row < nrows) output[(size_t)t * nrows + row] = sum[a][r];
            }
        }
    }
}

template <int TT, int RT>
static void launch_matvec_f32_batched_tiled(
    sycl::queue& q, const float* weight, const float* input, float* output,
    int M, int nrows, int ncols)
{
    const size_t gt = (size_t)((M + TT - 1) / TT);
    const size_t gr = (size_t)((nrows + RT - 1) / RT);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(
                sycl::range<2>(gt, gr * WARP_SIZE),
                sycl::range<2>(1, WARP_SIZE)),
            [=](sycl::nd_item<2> item) [[intel::reqd_sub_group_size(16)]] {
                const int t0 = (int)item.get_group(0) * TT;
                const int r0 = (int)item.get_group(1) * RT;
                kernel_matvec_f32_batched_tile<TT, RT>(weight, input, output, M, nrows, ncols,
                                                       t0, r0, item);
            });
    });
}

// S2 perf round 2 (kernel_optimizer run s2p_prefill4k_matvec_f32_tiled_r2, node 6, config
// UT=2 WG=8 M_MIN=16): two ESIMD bodies for the inkling2 prefill shapes, each computing every
// output (t, r) with the SAME arithmetic and order as kernel_matvec_f32_batched_tile above:
// 16 order-partials p[l] (l = 0..15), p[l] accumulates w[r][j] * x[t][j] for j = l, l+16, ...
// in increasing j starting from +0.0f (separate mul then add: the mul is an inline-vISA `mul`
// so it cannot be contracted into a mad), then the xor butterfly 8, 4, 2, 1 into p[0].
// -> bit-identical to laiath_matvec_f32_batched (pf5_router_wsum_ult *_tiled_bitexact).
// No SLM, no atomics, no scratch, every output written by exactly one thread.
//  * ncols64: ncols == 64 (MessageGate forget/gain 2304x64). One HW thread owns 16 rows x
//    8 tokens; the 16x64 weight tile is loaded once with 8 transposed d32 2D block loads
//    (lane r = row) and stays in GRF; partials are simd<float,16> over rows, 2 tokens at a
//    time; one 64 B block store per (token, 16 rows).
//  * lanepartial: ncols % 16 == 0, ncols >= 1024 (mix logits 1x2304, gate down 64x4608,
//    router 128x2304 / 160x2048, conv taps 32x2304). Lane l of a simd<float,16> accumulator is
//    order-partial l of one (t, r); a thread owns RT rows x TT tokens; block loads of 64 floats.
// Gates (host side): shape inside the range the run verified (M <= 512 and the row/column
// ranges of its focus and support cases) and the pointer alignment each body's loads/stores
// need; everything else, and M < 8 always, runs the <8,8> / <1,4> body unchanged.
namespace matvec_f32_tiled_r2 {
using namespace sycl::ext::intel::esimd;
#define MVT_R2_FP_PRAGMA _Pragma("clang fp contract(off) reassociate(off)")

constexpr int NC64_TT = 8;      // tokens per HW thread
constexpr int NC64_WG = 8;      // HW threads per work-group (consecutive token blocks)
constexpr int NC64_UT = 2;      // tokens in flight per inner step
constexpr int NC64_M_MIN = 16;
constexpr int LP_KB = 4;        // 16-column blocks per load step
constexpr int LP_A_WG = 8;      // nrows < 8: 1 row x 1 token per thread, 8 threads per WG
constexpr int LP_B_RT = 8;      // nrows >= 8: 8 rows x 4 tokens per thread, 4x4 threads per WG
constexpr int LP_B_TT = 4;
constexpr int LP_B_WGR = 4;
constexpr int LP_B_WGT = 4;
constexpr int R2_M_MAX = 512;   // largest M the run verified

static inline SYCL_ESIMD_FUNCTION simd<float, 16> mul_nc(simd<float, 16> w, simd<float, 1> xs)
{
#ifdef __SYCL_DEVICE_ONLY__
    simd<float, 16> r;
    __asm__ volatile("mul (M1, 16) %0 %1 %2\n"
                     : "=rw"(r.data_ref())
                     : "rw"(w.data_ref()), "rw"(xs.data_ref()));
    return r;
#else
    return w * (float)xs[0];
#endif
}

static inline SYCL_ESIMD_FUNCTION simd<float, 16> mul_vv(simd<float, 16> a, simd<float, 16> b)
{
#ifdef __SYCL_DEVICE_ONLY__
    simd<float, 16> r;
    __asm__ volatile("mul (M1, 16) %0 %1 %2\n"
                     : "=rw"(r.data_ref())
                     : "rw"(a.data_ref()), "rw"(b.data_ref()));
    return r;
#else
    return a * b;
#endif
}

template <int TT, int WG, int UT>
static void submit_ncols64(sycl::queue& q, const float* weight, const float* input, float* output,
                           int M, int nrows)
{
    const int nrb = (nrows + 15) / 16;
    const int ntb = (M + TT - 1) / TT;
    const int ntg = (ntb + WG - 1) / WG;
    const size_t ngroups = (size_t)nrb * ntg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(ngroups * WG, WG),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                MVT_R2_FP_PRAGMA
                const int g = (int)it.get_group(0);
                const int rb = g % nrb;
                const int tb = (g / nrb) * WG + (int)it.get_local_id(0);
                const int row0 = rb * 16;
                const int t0 = tb * TT;
                if (t0 >= M) return;
                const int tn = (M - t0) < TT ? (M - t0) : TT;
                const unsigned surfW = 64 * sizeof(float) - 1;
                const unsigned surfH = (unsigned)nrows - 1;
                simd<float, 128> tt[8];
#pragma unroll
                for (int b = 0; b < 8; ++b)
                    tt[b] = load_2d<float, 8, 16, 1, true, false, 128>(
                        weight, surfW, surfH, surfW, b * 8, row0,
                        properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>});
                const bool full = row0 + 16 <= nrows;
                // A +0.0f the compiler cannot fold: the reference partials start from +0.0f, so
                // an all-(-0.0) product chain stores +0.0; adding this at the end restores it.
                simd<float, 16> zero0(0.0f);
#ifdef __SYCL_DEVICE_ONLY__
                {
                    simd<float, 16> zt;
                    __asm__ volatile("mov (M1, 16) %0 %1\n" : "=rw"(zt.data_ref()) : "rw"(zero0.data_ref()));
                    zero0 = zt;
                }
#endif
                using V = typename simd<float, 16>::raw_vector_type;
#pragma unroll 1
                for (int a = 0; a < tn; a += UT) {
                    simd<float, 64> xc[UT];
#pragma unroll
                    for (int u = 0; u < UT; ++u) {
                        const int au = (a + u < tn) ? (a + u) : (tn - 1);
                        xc[u] = block_load<float, 64>(input + (size_t)(t0 + au) * 64);
                    }
                    V p[UT][16];
#pragma unroll
                    for (int l = 0; l < 16; ++l) {
                        simd<float, 16> wc = tt[l >> 3].template select<16, 1>((l & 7) * 16);
#pragma unroll
                        for (int u = 0; u < UT; ++u)
                            p[u][l] = mul_nc(wc, xc[u].template select<1, 1>(l)).data();
                    }
#pragma unroll
                    for (int k = 1; k < 4; ++k) {
#pragma unroll
                        for (int l = 0; l < 16; ++l) {
                            const int j = k * 16 + l;
                            simd<float, 16> wc = tt[j >> 3].template select<16, 1>((j & 7) * 16);
#pragma unroll
                            for (int u = 0; u < UT; ++u) {
                                V m = mul_nc(wc, xc[u].template select<1, 1>(j)).data();
                                p[u][l] = p[u][l] + m;
                            }
                        }
                    }
#pragma unroll
                    for (int u = 0; u < UT; ++u) {
                        V q8[8];
#pragma unroll
                        for (int l = 0; l < 8; ++l) q8[l] = p[u][l] + p[u][l + 8];
                        V r4[4];
#pragma unroll
                        for (int l = 0; l < 4; ++l) r4[l] = q8[l] + q8[l + 4];
                        V s2[2];
#pragma unroll
                        for (int l = 0; l < 2; ++l) s2[l] = r4[l] + r4[l + 2];
                        simd<float, 16> o(s2[0] + s2[1]);
                        o = o + zero0;
                        if (a + u < tn) {
                            float* op = output + (size_t)(t0 + a + u) * nrows + row0;
                            if (full) {
                                block_store<float, 16>(op, o,
                                    properties{cache_hint_L1<cache_hint::streaming>,
                                               cache_hint_L2<cache_hint::write_back>});
                            } else {
#pragma unroll
                                for (int r = 0; r < 16; ++r)
                                    if (row0 + r < nrows) op[r] = o[r];
                            }
                        }
                    }
                }
            });
    });
}

static bool ncols64_ok(const float* w, const float* x, const float* o, int M, int nrows, int ncols)
{
    if (!(ncols == 64 && M >= NC64_M_MIN && M <= R2_M_MAX && nrows >= 16 && nrows <= 2304
          && (nrows & 3) == 0                                  // 16 B aligned output row blocks
          && (reinterpret_cast<uintptr_t>(w) & 63u) == 0       // 2D block load base
          && (reinterpret_cast<uintptr_t>(x) & 15u) == 0       // block_load of a 64-float row
          && (reinterpret_cast<uintptr_t>(o) & 15u) == 0))     // block_store of 16 floats
        return false;
    const long nthreads = (long)((nrows + 15) / 16) * (long)((M + NC64_TT - 1) / NC64_TT);
    return nthreads >= 768;   // at least one full PTL wave (12 Xe cores x 64 threads)
}

template <int RT, int TT, int KB>
static inline SYCL_ESIMD_FUNCTION void lp_step(const float* const* wp, const float* const* xp, int k,
                                               simd<float, 16> (&acc)[TT][RT])
{
    simd<float, 16 * KB> wv[RT];
    simd<float, 16 * KB> xv[TT];
#pragma unroll
    for (int r = 0; r < RT; ++r)
        wv[r] = block_load<float, 16 * KB>(wp[r] + k, properties{alignment<16>});
#pragma unroll
    for (int t = 0; t < TT; ++t)
        xv[t] = block_load<float, 16 * KB>(xp[t] + k, properties{alignment<16>});
#pragma unroll
    for (int s = 0; s < KB; ++s)
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            simd<float, 16> xs = xv[t].template select<16, 1>(s * 16);
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                simd<float, 16> m = mul_vv(wv[r].template select<16, 1>(s * 16), xs);
                acc[t][r] = acc[t][r] + m;
            }
        }
}

// WG_R x WG_T threads per work-group (thread = RT rows x TT tokens); local id -> (lid % WG_R,
// lid / WG_R). Every thread walks K in the same order.
template <int RT, int TT, int WG_R, int WG_T, int KB>
static void submit_lanepartial(sycl::queue& q, const float* weight, const float* input, float* output,
                               int M, int nrows, int ncols)
{
    const int nrb = (nrows + RT - 1) / RT;
    const int ntb = (M + TT - 1) / TT;
    const int nrg = (nrb + WG_R - 1) / WG_R;
    const int ntg = (ntb + WG_T - 1) / WG_T;
    constexpr int WG = WG_R * WG_T;
    const size_t ngroups = (size_t)nrg * ntg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(ngroups * WG, WG),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                MVT_R2_FP_PRAGMA
                const int g = (int)it.get_group(0);
                const int lid = (int)it.get_local_id(0);
                const int rb = (g % nrg) * WG_R + (lid % WG_R);
                const int tb = (g / nrg) * WG_T + (lid / WG_R);
                const int r0 = rb * RT;
                const int t0 = tb * TT;
                if (t0 >= M || r0 >= nrows) return;
                const float* wp[RT];
                const float* xp[TT];
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    const int row = (r0 + r < nrows) ? (r0 + r) : (nrows - 1);
                    wp[r] = weight + (size_t)row * ncols;
                }
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const int tk = (t0 + t < M) ? (t0 + t) : (M - 1);
                    xp[t] = input + (size_t)tk * ncols;
                }
                simd<float, 16> acc[TT][RT];
#pragma unroll
                for (int t = 0; t < TT; ++t)
#pragma unroll
                    for (int r = 0; r < RT; ++r) acc[t][r] = simd<float, 16>(0.0f);
                const int kmain = ncols - (ncols % (16 * KB));
#pragma unroll 1
                for (int k = 0; k < kmain; k += 16 * KB)
                    lp_step<RT, TT, KB>(wp, xp, k, acc);
                if constexpr (KB > 1) {
#pragma unroll 1
                    for (int k = kmain; k < ncols; k += 16)
                        lp_step<RT, TT, 1>(wp, xp, k, acc);
                }
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    if (t0 + t < M) {
                        float res[RT];
#pragma unroll
                        for (int r = 0; r < RT; ++r) {
                            simd<float, 8> a8 = acc[t][r].template select<8, 1>(0) + acc[t][r].template select<8, 1>(8);
                            simd<float, 4> a4 = a8.template select<4, 1>(0) + a8.template select<4, 1>(4);
                            simd<float, 2> a2 = a4.template select<2, 1>(0) + a4.template select<2, 1>(2);
                            res[r] = a2[0] + a2[1];
                        }
                        float* op = output + (size_t)(t0 + t) * nrows + r0;
#pragma unroll
                        for (int r = 0; r < RT; ++r)
                            if (r0 + r < nrows) op[r] = res[r];
                    }
                }
            });
    });
}

static bool lanepartial_ok(const float* w, const float* x, int M, int nrows, int ncols)
{
    return M >= 8 && M <= R2_M_MAX && nrows >= 1 && nrows <= 160
        && ncols >= 1024 && ncols <= 4608 && (ncols & 15) == 0          // rows 64 B multiples
        && (reinterpret_cast<uintptr_t>(w) & 15u) == 0                   // alignment<16> loads
        && (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
}
#undef MVT_R2_FP_PRAGMA
}  // namespace matvec_f32_tiled_r2

extern "C" LAIATH_API
int laiath_matvec_f32_batched_tiled(
    const float* weight, const float* input, float* output,
    int M, int nrows, int ncols)
{
    if (M <= 0 || nrows <= 0 || ncols <= 0) return -4;
    if (!weight || !input || !output) return -4;
    try {
        auto& q = get_queue();
        namespace r2 = matvec_f32_tiled_r2;
        if (r2::ncols64_ok(weight, input, output, M, nrows, ncols)) {
            r2::submit_ncols64<r2::NC64_TT, r2::NC64_WG, r2::NC64_UT>(q, weight, input, output, M, nrows);
        } else if (r2::lanepartial_ok(weight, input, M, nrows, ncols)) {
            if (nrows < 8)
                r2::submit_lanepartial<1, 1, 1, r2::LP_A_WG, r2::LP_KB>(q, weight, input, output, M, nrows, ncols);
            else
                r2::submit_lanepartial<r2::LP_B_RT, r2::LP_B_TT, r2::LP_B_WGR, r2::LP_B_WGT, r2::LP_KB>(
                    q, weight, input, output, M, nrows, ncols);
        } else if (M >= 8) {
            launch_matvec_f32_batched_tiled<8, 8>(q, weight, input, output, M, nrows, ncols);
        } else {
            launch_matvec_f32_batched_tiled<1, 4>(q, weight, input, output, M, nrows, ncols);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32_batched_tiled error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] matvec_f32_batched_tiled error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] matvec_f32_batched_tiled unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Top-K selection + softmax: find top-k indices from logits, softmax weights
// Single work-group kernel for small n (n=256, k=8)
// ---------------------------------------------------------------------------

// GPU top-k + softmax. Optimized for n=256, k=8 (Qwen3.6 router),
// with a generic single-task fallback for other shapes.
//
// Fast path (n==256, k==8):
//   * 1 workgroup of 32 threads, sub-group size 32.
//   * Each thread scans 8 logits (stride 32) and maintains a local
//     sorted top-8 in registers.
//   * SLM tree-merge: at each stride = 16, 8, 4, 2, 1, thread `tid` merges
//     its top-8 with SLM[tid + stride]'s top-8 into its local registers,
//     then writes the result back to SLM. Barrier between stages.
//   * Thread 0 applies softmax over the final top-8 and writes output.
//
// Generic path: fallback to the original single_task insertion sort.

// Merge two sorted-descending top-K lists (a, b) into a sorted-descending
// top-K list stored in (out_v, out_i). K is a compile-time constant (8).
template<int K>
static inline void merge_topk(
    const float a_v[K], const int a_i[K],
    const float b_v[K], const int b_i[K],
    float out_v[K], int out_i[K])
{
    int ai = 0, bi = 0;
    for (int out = 0; out < K; out++) {
        // Pick whichever head is larger; advance that cursor.
        bool take_a = (a_v[ai] >= b_v[bi]);
        if (take_a) {
            out_v[out] = a_v[ai];
            out_i[out] = a_i[ai];
            ai++;
            if (ai == K) {
                // Drain remaining slots from b.
                for (int r = out + 1; r < K; r++, bi++) {
                    out_v[r] = b_v[bi];
                    out_i[r] = b_i[bi];
                }
                return;
            }
        } else {
            out_v[out] = b_v[bi];
            out_i[out] = b_i[bi];
            bi++;
            if (bi == K) {
                for (int r = out + 1; r < K; r++, ai++) {
                    out_v[r] = a_v[ai];
                    out_i[r] = a_i[ai];
                }
                return;
            }
        }
    }
}

// Work-group body of the batched top-8 + softmax for ONE row of logits (32 work-items, the
// `slm_v` / `slm_i` NT*K local scratch of this work-group). Shared by laiath_top_k_softmax_batched
// and laiath_top_k_softmax_batched_dual (WP-F2) so both produce bit-identical indices / weights.
template<int K, int NT, class SlmV, class SlmI>
static inline void top_k_softmax_row_wg(
    const float* logits_t, int* indices_t, float* weights_t,
    int n, int ELEM_PER_T, int tid, const sycl::nd_item<1>& item,
    const SlmV& slm_v, const SlmI& slm_i)
{
    float t_v[K];
    int   t_i[K];
    for (int j = 0; j < K; j++) {
        t_v[j] = -std::numeric_limits<float>::infinity();
        t_i[j] = 0;
    }

    // No #pragma unroll here: ELEM_PER_T is now a runtime
    // value (5, 6, or 8), so a fixed unroll count no longer
    // applies. The K-width loops below stay unrolled (K is
    // still a compile-time constant).
    for (int e = 0; e < ELEM_PER_T; e++) {
        int idx = tid + e * NT;
        int sidx = (idx < n) ? idx : 0;  // ALWAYS in-bounds
        float v = logits_t[sidx];        // unconditional, never OOB
        if (idx < n && v > t_v[K - 1]) {
            t_v[K - 1] = v;
            t_i[K - 1] = idx;
            for (int j = K - 2; j >= 0; j--) {
                if (t_v[j + 1] > t_v[j]) {
                    float tv = t_v[j]; t_v[j] = t_v[j + 1]; t_v[j + 1] = tv;
                    int ti = t_i[j]; t_i[j] = t_i[j + 1]; t_i[j + 1] = ti;
                } else break;
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < K; j++) {
        slm_v[tid * K + j] = t_v[j];
        slm_i[tid * K + j] = t_i[j];
    }
    item.barrier(sycl::access::fence_space::local_space);

    #pragma unroll
    for (int stride = 16; stride >= 1; stride >>= 1) {
        if (tid < stride) {
            float o_v[K];
            int   o_i[K];
            float b_v[K];
            int   b_i[K];
            #pragma unroll
            for (int j = 0; j < K; j++) {
                b_v[j] = slm_v[(tid + stride) * K + j];
                b_i[j] = slm_i[(tid + stride) * K + j];
            }
            merge_topk<K>(t_v, t_i, b_v, b_i, o_v, o_i);
            #pragma unroll
            for (int j = 0; j < K; j++) {
                t_v[j] = o_v[j];
                t_i[j] = o_i[j];
            }
        }
        item.barrier(sycl::access::fence_space::local_space);
        if (tid < stride) {
            #pragma unroll
            for (int j = 0; j < K; j++) {
                slm_v[tid * K + j] = t_v[j];
                slm_i[tid * K + j] = t_i[j];
            }
        }
        item.barrier(sycl::access::fence_space::local_space);
    }

    if (tid == 0) {
        float max_v = t_v[0];
        float sum = 0.0f;
        float ex[K];
        #pragma unroll
        for (int j = 0; j < K; j++) {
            ex[j] = sycl::exp(t_v[j] - max_v);
            sum += ex[j];
        }
        float inv_sum = 1.0f / sum;
        #pragma unroll
        for (int j = 0; j < K; j++) {
            indices_t[j] = t_i[j];
            weights_t[j] = ex[j] * inv_sum;
        }
    }
}

// Batched top-k+softmax: one kernel launch for M independent rows of logits.
// Each workgroup (32 threads) handles one token, mirroring the fast-path
// above. Supports n in {256 (Qwen3.6 router), 192 (REAP-pruned Qwen3.6
// router), 144 (Qwen3.6-Lite-Pruned-v1 router)}, k=8. n need not divide
// evenly by NT=32 — ELEM_PER_T is ceil(n/NT) and the per-lane scan loop
// clamps the load index and gates the top-k insertion on idx < n (see
// below), so lanes past the end of a row's real elements simply contribute
// no candidate. Other shapes fall through to the per-token generic path in
// the caller.
extern "C" LAIATH_API
int laiath_top_k_softmax_batched(
    const float* logits,  // [M, n]
    int*         indices, // [M, 8]
    float*       weights, // [M, 8]
    int M, int n, int k)
{
    if ((n != 256 && n != 192 && n != 144) || k != 8 || M <= 0) {
        std::fprintf(stderr,
            "[LAIATH] top_k_softmax_batched: unsupported shape "
            "M=%d n=%d k=%d (need n in {144,192,256} k=8)\n", M, n, k);
        return -1;
    }
    try {
        auto& q = get_queue();
        constexpr int K  = 8;
        constexpr int NT = 32;
        // Runtime (n in {144,192,256}: ceil(n/32) = 5, 6, or 8). Kept as a
        // runtime const rather than a template/duplicate kernel so a single
        // body serves all router widths. Ceil (not exact) division: for
        // n=144 this leaves padding lanes/slots that the clamp-then-gate
        // load below never lets contribute a candidate.
        const int ELEM_PER_T = (n + NT - 1) / NT;

        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float,   1> slm_v(NT * K, h);
            sycl::local_accessor<int32_t, 1> slm_i(NT * K, h);
            h.parallel_for(
                sycl::nd_range<1>((size_t)M * NT, NT),
                [=](sycl::nd_item<1> item) {
                    const int wg  = (int)item.get_group(0);
                    const int tid = (int)item.get_local_id(0);
                    const float* logits_t  = logits + (size_t)wg * n;
                    int*         indices_t = indices + (size_t)wg * K;
                    float*       weights_t = weights + (size_t)wg * K;

                    top_k_softmax_row_wg<K, NT>(logits_t, indices_t, weights_t, n, ELEM_PER_T, tid,
                                                item, slm_v, slm_i);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] top_k_softmax_batched error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] top_k_softmax_batched error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] top_k_softmax_batched unknown foreign exception\n");
        return -3;
    }
}

// WP-F2 dual router (plan §17.11.4, DA-28): ONE launch runs the batched top-8 + softmax on
// (l0 -> idx0, wgt0) (this layer's routing) and (l1 -> idx1, wgt1) (next layer's prediction).
// Work-groups [0, M) take row t of l0, [M, 2M) row t of l1; each uses the single kernel's
// work-group body with its own SLM, so the outputs are bit-identical to two
// laiath_top_k_softmax_batched calls. Same shape guards and rc convention.
extern "C" LAIATH_API
int laiath_top_k_softmax_batched_dual(
    const float* l0, int* idx0, float* wgt0,
    const float* l1, int* idx1, float* wgt1,
    int M, int n, int k)
{
    if ((n != 256 && n != 192 && n != 144) || k != 8 || M <= 0) {
        std::fprintf(stderr,
            "[LAIATH] top_k_softmax_batched_dual: unsupported shape "
            "M=%d n=%d k=%d (need n in {144,192,256} k=8)\n", M, n, k);
        return -1;
    }
    try {
        auto& q = get_queue();
        constexpr int K  = 8;
        constexpr int NT = 32;
        const int ELEM_PER_T = (n + NT - 1) / NT;

        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float,   1> slm_v(NT * K, h);
            sycl::local_accessor<int32_t, 1> slm_i(NT * K, h);
            h.parallel_for(
                sycl::nd_range<1>((size_t)2 * M * NT, NT),
                [=](sycl::nd_item<1> item) {
                    const int g     = (int)item.get_group(0);   // 0..2M-1
                    const int which = g >= M ? 1 : 0;
                    const int t     = g - which * M;            // 0..M-1
                    const int tid   = (int)item.get_local_id(0);
                    const float* logits_t  = (which ? l1   : l0)   + (size_t)t * n;
                    int*         indices_t = (which ? idx1 : idx0) + (size_t)t * K;
                    float*       weights_t = (which ? wgt1 : wgt0) + (size_t)t * K;

                    top_k_softmax_row_wg<K, NT>(logits_t, indices_t, weights_t, n, ELEM_PER_T, tid,
                                                item, slm_v, slm_i);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] top_k_softmax_batched_dual error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] top_k_softmax_batched_dual error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] top_k_softmax_batched_dual unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// SMOE top-16 ESIMD V1 iterative max: no simd<float,256>, no SLM.
// CS=32 chunks, hmax to find max, pack_mask+fbl for position,
// merge to replace max with -inf. Repeat K=16 times.
// Supported widths: n in {144, 192, 256}, with n <= NC*CS = 256. K=16.
struct SmoeTop16K {};

extern "C" LAIATH_API
int laiath_top_k_softmax_batched_smoe(
    const float* logits, int* indices, float* weights, float* raw_logits, int M, int n)
{
    using namespace sycl::ext::intel::esimd;
    if ((n != 256 && n != 192 && n != 144) || M <= 0) return -1;
    try {
        auto& q = get_queue();
        constexpr int K = 16;
        constexpr int CS = 32;
        // Fixed chunk count covering the LARGEST supported n (NC*CS = 256).
        // NOT ceil(n/CS): for n < 256 the tail chunks are simply -inf-filled by
        // the guarded load below, which is what makes this body width-generic
        // for every n <= 256. Do NOT derive NC from n.
        constexpr int NC = 8;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)M), sycl::range<1>(1)),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int row = (int)it.get_global_id(0);
                const float* L = logits + (size_t)row * n;
                const int ob = row * K;

                // Load data into 8 independent simd<float,32> (no 256-wide simd)
                simd<float, CS> data[NC];
                for (int c = 0; c < NC; c++)
                    for (int j = 0; j < CS; j++) {
                        const int  idx  = c * CS + j;
                        const int  sidx = (idx < n) ? idx : 0;   // ALWAYS in-bounds
                        const float v   = L[sidx];               // unconditional, never OOB
                        data[c][j] = (idx < n) ? v : -std::numeric_limits<float>::infinity();
                    }

                // V1 iterative max: find max K times, merge with -inf
                simd<float, K> top_v; simd<int, K> top_i;
                for (int k = 0; k < K; k++) {
                    float best_v = -std::numeric_limits<float>::infinity();
                    int best_c = 0, best_pos = 0;
                    for (int c = 0; c < NC; c++) {
                        float cm = hmax<float>(data[c]);
                        if (cm > best_v) { best_v = cm; best_c = c; }
                    }
                    uint32_t mbits = pack_mask(data[best_c] == best_v);
                    best_pos = (int)fbl(mbits) + best_c * CS;
                    top_v[k] = best_v;
                    top_i[k] = best_pos;
                    // Merge -inf at max position
                    data[best_c].merge(simd<float, CS>(-std::numeric_limits<float>::infinity()),
                                       data[best_c] == best_v);
                }

                // Softmax on top-K values for weights
                float mx = hmax<float>(top_v);
                simd<float, K> shifted = top_v - mx;
                simd<float, K> ex = exp(shifted);
                float s = detail::sum<float, float, K>(ex);
                simd<float, K> wgt = ex * (1.0f / s);

                block_store<float, K>(raw_logits + ob, top_v);
                block_store<int,   K>(indices    + ob, top_i);
                block_store<float, K>(weights    + ob, wgt);
            });
        });
        return 0;
    } catch (...) { return -1; }
}

// ============================================================================
// Gemma 4 routing: softmax over ALL experts → top-k → renormalize.
//
// Different from Qwen's `laiath_top_k_softmax_batched`, which does
// top-k FIRST and softmax over only the surviving k weights. Gemma 4 must:
//   1. softmax(logits) over all n experts
//   2. take top-k by softmax weight
//   3. renormalize: w_i /= sum(top_k_weights)
//   4. (optional) fold per_expert_scale into the routing weight:
//      w_i *= per_expert_scale[topk_idx_i]
//
// Fast-path shape: n_experts=128, top_k=8 (Gemma 4 26B-A4B).
//
// Layout: 1 workgroup per row, NT=32 threads, each thread covers
// ELEM_PER_T = n / NT = 4 logits (n=128).
//   pass 1: each thread's local max + per-thread sum of exp(logit - max)
//   pass 2: workgroup-wide max via SLM reduction
//   pass 3: each thread re-exps with the final max, sums into thread total
//   pass 4: workgroup-wide sum via SLM reduction
//   pass 5: each thread normalizes its 4 weights, runs local sorted top-K,
//           then SLM merge-tree (same as Qwen's kernel) for top-K across
//           threads
//   pass 6: thread 0 renormalizes the top-K and (optionally) folds the
//           per_expert_scale. Writes outputs.
// ============================================================================
extern "C" LAIATH_API
int laiath_softmax_then_topk_renorm_batched(
    const float* logits,            // [M, n]
    const float* per_expert_scale,  // [n] (or NULL — no scale fold)
    int*         indices,           // [M, k]
    float*       weights,           // [M, k]
    int M, int n, int k)
{
    if (n != 128 || k != 8 || M <= 0) {
        std::fprintf(stderr,
            "[LAIATH] softmax_then_topk_renorm_batched: unsupported shape "
            "M=%d n=%d k=%d (Stage B.3 fast-path is fixed at n=128 k=8 for "
            "Gemma 4 26B-A4B)\n", M, n, k);
        return -1;
    }
    try {
        auto& q = get_queue();
        constexpr int K          = 8;
        constexpr int NT         = 32;
        constexpr int ELEM_PER_T = 128 / NT;   // 4

        q.submit([&](sycl::handler& h) {
            // SLM scratch:
            //   reduce[NT]              — workgroup-wide max / sum reductions
            //   slm_v[NT*K], slm_i[NT*K] — top-K merge tree (same as
            //                              top_k_softmax_batched)
            sycl::local_accessor<float,   1> reduce(NT, h);
            sycl::local_accessor<float,   1> slm_v(NT * K, h);
            sycl::local_accessor<int32_t, 1> slm_i(NT * K, h);

            h.parallel_for(
                sycl::nd_range<1>((size_t)M * NT, NT),
                [=](sycl::nd_item<1> item) {
                    const int wg  = (int)item.get_group(0);
                    const int tid = (int)item.get_local_id(0);

                    const float* logits_t  = logits + (size_t)wg * 128;
                    int*         indices_t = indices + (size_t)wg * K;
                    float*       weights_t = weights + (size_t)wg * K;

                    // -----------------------------------------------------
                    // Pass 1: per-thread max over its 4 logits.
                    // -----------------------------------------------------
                    float my_logits[ELEM_PER_T];
                    int   my_indices[ELEM_PER_T];
                    float my_max = -std::numeric_limits<float>::infinity();
                    #pragma unroll
                    for (int e = 0; e < ELEM_PER_T; e++) {
                        int idx = tid + e * NT;
                        float v = logits_t[idx];
                        my_logits[e]  = v;
                        my_indices[e] = idx;
                        if (v > my_max) my_max = v;
                    }
                    reduce[tid] = my_max;
                    item.barrier(sycl::access::fence_space::local_space);

                    // -----------------------------------------------------
                    // Pass 2: workgroup-wide max via SLM tree reduction.
                    // -----------------------------------------------------
                    #pragma unroll
                    for (int stride = 16; stride >= 1; stride >>= 1) {
                        if (tid < stride) {
                            float a = reduce[tid];
                            float b = reduce[tid + stride];
                            reduce[tid] = a > b ? a : b;
                        }
                        item.barrier(sycl::access::fence_space::local_space);
                    }
                    float global_max = reduce[0];
                    item.barrier(sycl::access::fence_space::local_space);

                    // -----------------------------------------------------
                    // Pass 3: per-thread sum of exp(logit - max).
                    // -----------------------------------------------------
                    float my_exp[ELEM_PER_T];
                    float my_sum = 0.0f;
                    #pragma unroll
                    for (int e = 0; e < ELEM_PER_T; e++) {
                        float ex = sycl::exp(my_logits[e] - global_max);
                        my_exp[e] = ex;
                        my_sum += ex;
                    }
                    reduce[tid] = my_sum;
                    item.barrier(sycl::access::fence_space::local_space);

                    // -----------------------------------------------------
                    // Pass 4: workgroup-wide sum via SLM tree reduction.
                    // -----------------------------------------------------
                    #pragma unroll
                    for (int stride = 16; stride >= 1; stride >>= 1) {
                        if (tid < stride) {
                            reduce[tid] = reduce[tid] + reduce[tid + stride];
                        }
                        item.barrier(sycl::access::fence_space::local_space);
                    }
                    float global_sum = reduce[0];
                    float inv_sum = 1.0f / global_sum;
                    item.barrier(sycl::access::fence_space::local_space);

                    // -----------------------------------------------------
                    // Pass 5: normalize per-thread weights, build local top-K.
                    // (4 elements per thread; local sorted insertion sort.)
                    // -----------------------------------------------------
                    float my_w[ELEM_PER_T];
                    #pragma unroll
                    for (int e = 0; e < ELEM_PER_T; e++) {
                        my_w[e] = my_exp[e] * inv_sum;
                    }

                    float t_v[K];
                    int   t_i[K];
                    #pragma unroll
                    for (int j = 0; j < K; j++) {
                        t_v[j] = -std::numeric_limits<float>::infinity();
                        t_i[j] = 0;
                    }

                    #pragma unroll
                    for (int e = 0; e < ELEM_PER_T; e++) {
                        float w = my_w[e];
                        int   idx = my_indices[e];
                        if (w > t_v[K - 1]) {
                            t_v[K - 1] = w;
                            t_i[K - 1] = idx;
                            for (int j = K - 2; j >= 0; j--) {
                                if (t_v[j + 1] > t_v[j]) {
                                    float tv = t_v[j]; t_v[j] = t_v[j + 1]; t_v[j + 1] = tv;
                                    int ti = t_i[j]; t_i[j] = t_i[j + 1]; t_i[j + 1] = ti;
                                } else break;
                            }
                        }
                    }

                    // Stash this thread's local top-K into SLM.
                    #pragma unroll
                    for (int j = 0; j < K; j++) {
                        slm_v[tid * K + j] = t_v[j];
                        slm_i[tid * K + j] = t_i[j];
                    }
                    item.barrier(sycl::access::fence_space::local_space);

                    // -----------------------------------------------------
                    // Pass 5b: SLM merge tree (same shape as
                    // laiath_top_k_softmax_batched).
                    // -----------------------------------------------------
                    #pragma unroll
                    for (int stride = 16; stride >= 1; stride >>= 1) {
                        if (tid < stride) {
                            float o_v[K];
                            int   o_i[K];
                            float b_v[K];
                            int   b_i[K];
                            #pragma unroll
                            for (int j = 0; j < K; j++) {
                                b_v[j] = slm_v[(tid + stride) * K + j];
                                b_i[j] = slm_i[(tid + stride) * K + j];
                            }
                            merge_topk<K>(t_v, t_i, b_v, b_i, o_v, o_i);
                            #pragma unroll
                            for (int j = 0; j < K; j++) {
                                t_v[j] = o_v[j];
                                t_i[j] = o_i[j];
                            }
                        }
                        item.barrier(sycl::access::fence_space::local_space);
                        if (tid < stride) {
                            #pragma unroll
                            for (int j = 0; j < K; j++) {
                                slm_v[tid * K + j] = t_v[j];
                                slm_i[tid * K + j] = t_i[j];
                            }
                        }
                        item.barrier(sycl::access::fence_space::local_space);
                    }

                    // -----------------------------------------------------
                    // Pass 6: thread 0 renormalizes top-K + folds per_expert_scale.
                    // After softmax-then-topk the t_v[] values are already
                    // probabilities in [0, 1] but they don't sum to 1 (the
                    // tail of n-K experts was dropped). Renormalize.
                    // -----------------------------------------------------
                    if (tid == 0) {
                        float ksum = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < K; j++) ksum += t_v[j];
                        float inv_ksum = 1.0f / ksum;
                        #pragma unroll
                        for (int j = 0; j < K; j++) {
                            float w = t_v[j] * inv_ksum;
                            if (per_expert_scale != nullptr) {
                                w = w * per_expert_scale[t_i[j]];
                            }
                            indices_t[j] = t_i[j];
                            weights_t[j] = w;
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] softmax_then_topk_renorm_batched error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] softmax_then_topk_renorm_batched error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] softmax_then_topk_renorm_batched unknown foreign exception\n");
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

// ---------------------------------------------------------------------------
// Memset zero: dst[0..n-1] = 0
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// QKV split + Q/K head expansion (16→32) for single token
//
// Input: qkv[8192] = [Q(16*128), K(16*128), V(32*128)]
// Output: q_exp[32*128], k_exp[32*128], v[32*128]
//
// Q head h (0..15) → q_exp[h] and q_exp[16+h]
// K head h (0..15) → k_exp[h] and k_exp[16+h]
// V passes through directly
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// GDN gate: gate = ssm_a * softplus(alpha + dt_bias)
// ssm_a stores -exp(A_log) (already negated and exponentiated)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Interleaved split: deinterleave [Q(dim), Gate(dim)] × n_heads
// Input: qg[h * 2*dim + 0..dim] = Q_h, qg[h * 2*dim + dim..2*dim] = Gate_h
// Output: q[h*dim..(h+1)*dim] = Q_h, gate[h*dim..(h+1)*dim] = Gate_h
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// KV write at position: dst[pos * stride .. pos * stride + stride] = src[0..stride]
// For appending one token's K/V to GPU-resident KV cache
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Step-2.1: bf16 KV cache helpers.
//   * laiath_kv_write_pos_bf16_out: append one token's f32 K/V to a bf16
//     cache, converting with IEEE round-to-nearest-even. Replaces the
//     fp32->bf16 round-trip + fp32 write pair in the bf16-activation path.
//   * laiath_esimd_f32_to_bf16_copy: bulk f32 -> bf16 copy, used to migrate a
//     prefilled f32 KV slice (from host) into the bf16 GPU cache at session
//     construction time.
// Dst is a u16 array reinterpreted as bf16 (same memory layout as
// sycl::ext::oneapi::bfloat16 on XPU).
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_kv_write_pos_bf16_out(
    uint16_t* dst, const float* src, int pos, int stride)
{
    using sycl::ext::oneapi::bfloat16;
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid = (stride + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int i = item.get_global_id(0);
                    if (i < stride) {
                        bfloat16 bv = static_cast<bfloat16>(src[i]);
                        dst[pos * stride + i] = sycl::bit_cast<uint16_t>(bv);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] kv_write_pos_bf16_out error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] kv_write_pos_bf16_out error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] kv_write_pos_bf16_out unknown foreign exception\n");
        return -3;
    }
}

// Multi-M variant: writes M consecutive positions in ONE launch.
//   src: [M, stride] f32 (row t is the K or V for pos_start+t)
//   dst: [max_ctx, stride] u16 (persistent KV cache)
// Semantics: for t in [0,M), for i in [0,stride),
//   dst[(pos_start+t)*stride + i] = bf16(src[t*stride + i]).
// Bit-identical to a loop of M calls to laiath_kv_write_pos_bf16_out,
// but amortizes launch overhead in fast_batched_verify.
extern "C" LAIATH_API
int laiath_kv_write_pos_bf16_out_m(
    uint16_t* dst, const float* src, int pos_start, int stride, int m)
{
    using sycl::ext::oneapi::bfloat16;
    if (m <= 0) return 0;
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid_single = (stride + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>((size_t)m, (size_t)grid_single),
                    sycl::range<2>(1, block)),
                [=](sycl::nd_item<2> item) {
                    int t = (int)item.get_global_id(0);
                    int i = (int)item.get_global_id(1);
                    if (i < stride) {
                        bfloat16 bv = static_cast<bfloat16>(src[t * stride + i]);
                        dst[(pos_start + t) * stride + i] =
                            sycl::bit_cast<uint16_t>(bv);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] kv_write_pos_bf16_out_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] kv_write_pos_bf16_out_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] kv_write_pos_bf16_out_m unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Paged KV write (P2.2-b).
//
// Writes one token's f32 K or V into a multi-layer paged pool at logical
// position `pos`. Pool layout:
//   [n_fa_layers × n_blocks_per_session × page_size × kv_stride] (u16 bf16).
//
// Row addressing:
//   row = (fa_layer_rank * n_blocks_per_session
//          + block_table[pos / page_size]) * page_size
//       + (pos % page_size)
//
// `block_table` is a per-session device buffer mapping logical page index →
// pool block id. The writer does the per-layer offset inside the kernel so
// the caller passes the shared pool base pointer. This is the single kernel
// where Option X (caller pre-offset) is NOT used; all readers continue to
// consume pre-offset pool pointers.
//
// Perf fix: `block_table[page]` and `row` are computed INSIDE the kernel
// lambda. Host-side reads of device memory trigger a synchronizing H→D
// access on UMA (PTL/LNL) iGPU that costs ~8% decode tps across the 10 FA
// × 2 K/V writes per decode step. The GPU scheduler hides the kernel-side
// load behind compute.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_kv_write_pos_bf16_paged(
    uint16_t*       kv_pool,
    const int32_t*  block_table,
    int             fa_layer_rank,
    int             n_blocks_per_session,
    int             page_size,
    int             pos,
    int             kv_stride,
    const float*    src_f32)
{
    using sycl::ext::oneapi::bfloat16;
    if (page_size <= 0 || n_blocks_per_session <= 0 || kv_stride <= 0) return -2;
    if (pos < 0) return -3;
    const int page = pos / page_size;
    const int slot = pos - page * page_size;
    if (page >= n_blocks_per_session) return -4;
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid = (kv_stride + block - 1) / block * block;
        const int fa_layer_rank_c = fa_layer_rank;
        const int n_blocks_c = n_blocks_per_session;
        const int page_size_c = page_size;
        const int page_c = page;
        const int slot_c = slot;
        const int kv_stride_c = kv_stride;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int i = item.get_global_id(0);
                    if (i < kv_stride_c) {
                        const int32_t blk_id = block_table[page_c];
                        const size_t row =
                            ((size_t)fa_layer_rank_c * (size_t)n_blocks_c
                             + (size_t)blk_id) * (size_t)page_size_c
                            + (size_t)slot_c;
                        uint16_t* dst = kv_pool + row * (size_t)kv_stride_c;
                        bfloat16 bv = static_cast<bfloat16>(src_f32[i]);
                        dst[i] = sycl::bit_cast<uint16_t>(bv);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] kv_write_pos_bf16_paged error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] kv_write_pos_bf16_paged error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] kv_write_pos_bf16_paged unknown foreign exception\n");
        return -3;
    }
}

// Multi-M paged variant: writes M consecutive positions [pos_start, pos_start+M)
// in ONE launch. Used by `fast_batched_verify` (MTP) and batched prefill
// continuation to amortize launch overhead.
//
// Semantics:
//   for t in [0, M), for i in [0, kv_stride):
//     page = (pos_start+t) / page_size
//     slot = (pos_start+t) % page_size
//     row  = (fa_layer_rank * n_blocks_per_session
//             + block_table[page]) * page_size + slot
//     kv_pool[row * kv_stride + i] = bf16(src_f32[t * kv_stride + i])
//
// Bit-identical to M sequential calls of `laiath_kv_write_pos_bf16_paged`.
extern "C" LAIATH_API
int laiath_kv_write_pos_bf16_paged_m(
    uint16_t*       kv_pool,
    const int32_t*  block_table,
    int             fa_layer_rank,
    int             n_blocks_per_session,
    int             page_size,
    int             pos_start,
    int             kv_stride,
    int             m,
    const float*    src_f32)
{
    using sycl::ext::oneapi::bfloat16;
    if (m <= 0) return 0;
    if (page_size <= 0 || n_blocks_per_session <= 0 || kv_stride <= 0) return -2;
    if (pos_start < 0) return -3;
    // Final page bound: last written pos is (pos_start + m - 1).
    const int last_page = (pos_start + m - 1) / page_size;
    if (last_page >= n_blocks_per_session) return -4;
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid_single = (kv_stride + block - 1) / block * block;
        const int fa_layer_rank_c = fa_layer_rank;
        const int n_blocks_c = n_blocks_per_session;
        const int page_size_c = page_size;
        const int pos_start_c = pos_start;
        const int kv_stride_c = kv_stride;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>((size_t)m, (size_t)grid_single),
                    sycl::range<2>(1, block)),
                [=](sycl::nd_item<2> item) {
                    int t = (int)item.get_global_id(0);
                    int i = (int)item.get_global_id(1);
                    if (i < kv_stride_c) {
                        const int abs_pos = pos_start_c + t;
                        const int page = abs_pos / page_size_c;
                        const int slot = abs_pos - page * page_size_c;
                        const int32_t blk_id = block_table[page];
                        const size_t row =
                            ((size_t)fa_layer_rank_c * (size_t)n_blocks_c
                             + (size_t)blk_id) * (size_t)page_size_c
                            + (size_t)slot;
                        uint16_t* dst = kv_pool + row * (size_t)kv_stride_c;
                        bfloat16 bv = static_cast<bfloat16>(src_f32[t * kv_stride_c + i]);
                        dst[i] = sycl::bit_cast<uint16_t>(bv);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] kv_write_pos_bf16_paged_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] kv_write_pos_bf16_paged_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] kv_write_pos_bf16_paged_m unknown foreign exception\n");
        return -3;
    }
}

// N-session paged K+V write in ONE launch (S3 KD fused N x M verify; was two
// laiath_kv_write_pos_bf16_paged_m launches per session per FA layer). Session
// s writes its m rows k_src/v_src[(s*m + t) * kv_stride ..] at positions
// pos_arr[s] + t into its OWN layer-sliced pools k_pool_arr[s] / v_pool_arr[s]
// through its own block table bt_arr[s] (fa_layer_rank 0: pools are
// pre-offset by the caller). Per element the math is
// laiath_kv_write_pos_bf16_paged_m's (bf16 RTE of the same f32), so the
// written bytes equal the 2n per-session calls.
// The per-session arrays are DEVICE arrays of u64 (pointers, pos, n_blocks).
// OOB: a row whose page >= nblk_arr[s] (or pos < 0) is skipped on device; the
// host checks the same bound before the call and returns an error instead.
// Since the Gemma 4 ragged form was added this entry forwards to
// laiath_kv_write_pos_bf16_paged_m_nsess_ragged with null m_valid / skip_row0
// arrays: same ND-range, same per-element store, same bytes.
extern "C" LAIATH_API
int laiath_kv_write_pos_bf16_paged_m_nsess(
    const uint64_t* k_pool_arr,
    const uint64_t* v_pool_arr,
    const uint64_t* bt_arr,
    const uint64_t* pos_arr,
    const uint64_t* nblk_arr,
    int             n_sessions,
    int             page_size,
    int             kv_stride,
    int             m,
    const float*    k_src,
    const float*    v_src)
{
    return laiath_kv_write_pos_bf16_paged_m_nsess_ragged(
        k_pool_arr, v_pool_arr, bt_arr, pos_arr, nblk_arr, nullptr, nullptr,
        n_sessions, page_size, kv_stride, m, k_src, v_src);
}

// ---------------------------------------------------------------------------
// Gemma 4 batched speculative path: ragged N-session K/V write and device row
// gathers. Every entry has a `<name>_items(<same args>)` host query that
// returns the global work-item count of the ND-range the entry submits; both
// read the same geometry helper, so the count is the launched one.
// Loop axes: none. Sessions, rows, K/V plane and lanes are ND-range dimensions.
// ---------------------------------------------------------------------------

// Geometry of the ragged write. Returns 0 (launch, g0 x g1 global), 1 (no-op)
// or a negative rc (bad args; same codes as the pre-ragged entry).
static int kvw_nsess_ragged_geom(const uint64_t* k_pool_arr, const uint64_t* v_pool_arr,
                                 const uint64_t* bt_arr, const uint64_t* pos_arr,
                                 const uint64_t* nblk_arr, int n_sessions, int page_size,
                                 int kv_stride, int mx, const float* k_src, const float* v_src,
                                 size_t& g0, size_t& g1, int& block)
{
    block = 256;
    g0 = g1 = 0;
    if (mx <= 0 || n_sessions <= 0) return 1;
    if (page_size <= 0 || kv_stride <= 0) return -2;
    if (!k_pool_arr || !v_pool_arr || !bt_arr || !pos_arr || !nblk_arr || !k_src || !v_src) return -3;
    g0 = (size_t)n_sessions * (size_t)mx * 2;                       // (s, j, plane)
    g1 = ((size_t)kv_stride + (size_t)block - 1) / (size_t)block * (size_t)block;
    return 0;
}

// Ragged N-session paged K+V write (one launch). Session s owns source rows
// [s*mx, s*mx + mx) of k_src / v_src ([n_sessions*mx, kv_stride] f32,
// session-major padded rows). Row j of session s is written at pos_arr[s] + j
// only when j < m_valid_arr[s] and not (j == 0 and skip_row0_arr[s] != 0).
// m_valid_arr / skip_row0_arr are DEVICE u64 arrays of n_sessions, each
// nullable: null m_valid = all mx rows, null skip_row0 = no skip. Per element
// the store is laiath_kv_write_pos_bf16_paged_m_nsess's (kv_paged_nsess.h), so
// a written row has the same bytes; a skipped row leaves the pool untouched.
// OOB: as the pre-ragged entry (page >= nblk_arr[s] or pos < 0 -> skipped).
extern "C" LAIATH_API
int laiath_kv_write_pos_bf16_paged_m_nsess_ragged(
    const uint64_t* k_pool_arr,
    const uint64_t* v_pool_arr,
    const uint64_t* bt_arr,
    const uint64_t* pos_arr,
    const uint64_t* nblk_arr,
    const uint64_t* m_valid_arr,
    const uint64_t* skip_row0_arr,
    int             n_sessions,
    int             page_size,
    int             kv_stride,
    int             mx,
    const float*    k_src,
    const float*    v_src)
{
    size_t g0, g1;
    int block;
    const int grc = kvw_nsess_ragged_geom(k_pool_arr, v_pool_arr, bt_arr, pos_arr, nblk_arr,
                                          n_sessions, page_size, kv_stride, mx, k_src, v_src,
                                          g0, g1, block);
    if (grc != 0) return grc > 0 ? 0 : grc;
    try {
        auto& q = get_queue();
        const int page_size_c = page_size;
        const int kv_stride_c = kv_stride;
        const int m_c = mx;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(g0, g1), sycl::range<2>(1, (size_t)block)),
                [=](sycl::nd_item<2> item) {
                    const int r = (int)item.get_global_id(0);   // (s, t, plane)
                    const int i = (int)item.get_global_id(1);
                    if (i >= kv_stride_c) return;
                    const int plane = r & 1;                     // 0 = K, 1 = V
                    const int st    = r >> 1;                    // s * m + t
                    const int s     = st / m_c;
                    const int t     = st - s * m_c;
                    // Ragged rows: padding rows (t >= m_valid[s]) and the seed
                    // row (t == 0 with skip_row0[s]) are never written.
                    if (m_valid_arr && (unsigned long long)t >= (unsigned long long)m_valid_arr[s]) return;
                    if (skip_row0_arr && t == 0 && skip_row0_arr[s] != 0) return;
                    // Slot address + bf16 conversion shared with
                    // laiath_rope_neox_mrope_qk_kvw (kv_paged_nsess.h).
                    size_t row;
                    if (!kv_nsess_pool_row(bt_arr, pos_arr, nblk_arr, s, t, page_size_c, row)) return;
                    uint16_t* pool = reinterpret_cast<uint16_t*>(plane == 0 ? k_pool_arr[s] : v_pool_arr[s]);
                    const float* src = plane == 0 ? k_src : v_src;
                    pool[row * (size_t)kv_stride_c + i] = kv_f32_to_bf16_bits(src[(size_t)st * kv_stride_c + i]);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] kv_write_pos_bf16_paged_m_nsess_ragged error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] kv_write_pos_bf16_paged_m_nsess_ragged error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] kv_write_pos_bf16_paged_m_nsess_ragged unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int64_t laiath_kv_write_pos_bf16_paged_m_nsess_ragged_items(
    const uint64_t* k_pool_arr, const uint64_t* v_pool_arr, const uint64_t* bt_arr,
    const uint64_t* pos_arr, const uint64_t* nblk_arr, const uint64_t* m_valid_arr,
    const uint64_t* skip_row0_arr, int n_sessions, int page_size, int kv_stride, int mx,
    const float* k_src, const float* v_src)
{
    (void)m_valid_arr; (void)skip_row0_arr;
    size_t g0, g1;
    int block;
    const int grc = kvw_nsess_ragged_geom(k_pool_arr, v_pool_arr, bt_arr, pos_arr, nblk_arr,
                                          n_sessions, page_size, kv_stride, mx, k_src, v_src,
                                          g0, g1, block);
    if (grc != 0) return grc > 0 ? 0 : (int64_t)grc;
    return (int64_t)(g0 * g1);
}

// f16 bits -> f32, exact for every f16 (subnormals decoded in software so no
// device FTZ applies). Same decode as laiath_kg1_iq4xs::f16_bits_to_f32.
static inline float g4k2_f16_bits_to_f32(uint32_t h)
{
    const uint32_t sign = (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1f;
    const uint32_t mant = h & 0x3ff;
    if (exp == 0) {
        const float v = (float)mant * (1.0f / 16777216.0f);  // 2^-24, exact
        return sign ? -v : v;
    }
    if (exp == 31) return sycl::bit_cast<float>(sign | 0x7f800000u | (mant << 13));
    return sycl::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

// Geometry of the Q8_0 row gathers: one 32-lane work-group per (row, block).
static int g4k2_q8_gather_geom(const void* a, const void* b, const int32_t* ids, int n_rows,
                               int cols, int vocab, const float* dst, int dst_ld, int dst_col0,
                               size_t& g0, size_t& g1)
{
    g0 = g1 = 0;
    if (!a || !b || !ids || !dst) return -4;
    if (n_rows < 0 || cols <= 0 || cols % 32 != 0 || vocab <= 0 || dst_col0 < 0
        || dst_ld < dst_col0 + cols) return -4;
    if (n_rows == 0) return 1;
    g0 = (size_t)n_rows;
    g1 = (size_t)cols;            // (cols / 32) work-groups of 32 lanes per row
    return 0;
}

// Shared launch of the two Q8_0 layouts. AOS: `a` = packed 34-byte blocks
// (f16 d + 32 i8), `b` unused (== a). SOA (split_q8_to_soa): `a` = f16 scales
// [rows * cols/32], `b` = i8 values [rows * cols]. Per element
// dst = (float(d) * float(q)) * scale: d*q is exact in f32 (11-bit x 8-bit),
// so it equals the host's f32(f64(q) * f64(d)) and then `*= scale` in f32.
// An id outside [0, vocab) writes quiet NaN over the row (IQ4_XS gather rule).
template <bool SOA>
static int g4k2_q8_gather_launch(const char* name, const void* a, const void* b,
                                 const int32_t* ids, int n_rows, int cols, int vocab, float scale,
                                 float* dst, int dst_ld, int dst_col0)
{
    size_t g0, g1;
    const int grc = g4k2_q8_gather_geom(a, b, ids, n_rows, cols, vocab, dst, dst_ld, dst_col0, g0, g1);
    if (grc != 0) return grc > 0 ? 0 : grc;
    try {
        auto& q = get_queue();
        const uint8_t* pa = reinterpret_cast<const uint8_t*>(a);
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(b);
        const size_t nblk = (size_t)cols / 32;
        const size_t ld = (size_t)dst_ld;
        const size_t col0 = (size_t)dst_col0;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(g0, g1), sycl::range<2>(1, 32)),
                [=](sycl::nd_item<2> item) {
                    const size_t r = item.get_global_id(0);
                    const size_t c = item.get_global_id(1);
                    float* out = dst + r * ld + col0 + c;
                    const int id = ids[r];
                    if (id < 0 || id >= vocab) {
                        *out = sycl::bit_cast<float>(0x7fc00000u);
                        return;
                    }
                    const size_t blk = (size_t)id * nblk + c / 32;
                    const size_t lane = c & 31;
                    uint32_t dbits;
                    int8_t qv;
                    if constexpr (SOA) {
                        dbits = (uint32_t)pa[blk * 2] | ((uint32_t)pa[blk * 2 + 1] << 8);
                        qv = (int8_t)pb[blk * 32 + lane];
                    } else {
                        const uint8_t* bp = pa + blk * 34;
                        dbits = (uint32_t)bp[0] | ((uint32_t)bp[1] << 8);
                        qv = (int8_t)bp[2 + lane];
                    }
                    const float dq = g4k2_f16_bits_to_f32(dbits) * (float)qv;
                    *out = dq * scale;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] %s error: %s\n", name, e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] %s error: %s\n", name, e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] %s unknown foreign exception\n", name);
        return -3;
    }
}

// Q8_0 (packed AOS table, e.g. the gemma4-assistant draft `token_embd` on
// device) row gather: dst[r * dst_ld + dst_col0 + c] = dequant(table row
// ids[r])[c] * scale, f32. ids: DEVICE int32 [n_rows]. -4 on bad args.
extern "C" LAIATH_API
int laiath_gather_rows_q8_0_scaled_f32(const uint8_t* table_q8_0, const int32_t* ids, int n_rows,
                                       int cols, int vocab, float scale, float* dst, int dst_ld,
                                       int dst_col0)
{
    return g4k2_q8_gather_launch<false>("gather_rows_q8_0_scaled_f32", table_q8_0, table_q8_0, ids,
                                        n_rows, cols, vocab, scale, dst, dst_ld, dst_col0);
}

extern "C" LAIATH_API
int64_t laiath_gather_rows_q8_0_scaled_f32_items(const uint8_t* table_q8_0, const int32_t* ids,
                                                 int n_rows, int cols, int vocab, float scale,
                                                 float* dst, int dst_ld, int dst_col0)
{
    (void)scale;
    size_t g0, g1;
    const int grc = g4k2_q8_gather_geom(table_q8_0, table_q8_0, ids, n_rows, cols, vocab, dst,
                                        dst_ld, dst_col0, g0, g1);
    if (grc != 0) return grc > 0 ? 0 : (int64_t)grc;
    return (int64_t)(g0 * g1);
}

// Same gather over the SOA split Q8_0 layout (weights.rs split_q8_to_soa: the
// tied Gemma 4 LM head `output_soa` = (scales f16, values i8)), so the target
// `token_embd` is read from the device copy the LM head already holds.
extern "C" LAIATH_API
int laiath_gather_rows_q8_0_soa_scaled_f32(const uint8_t* scales_f16, const uint8_t* qs_i8,
                                           const int32_t* ids, int n_rows, int cols, int vocab,
                                           float scale, float* dst, int dst_ld, int dst_col0)
{
    return g4k2_q8_gather_launch<true>("gather_rows_q8_0_soa_scaled_f32", scales_f16, qs_i8, ids,
                                       n_rows, cols, vocab, scale, dst, dst_ld, dst_col0);
}

extern "C" LAIATH_API
int64_t laiath_gather_rows_q8_0_soa_scaled_f32_items(const uint8_t* scales_f16,
                                                     const uint8_t* qs_i8, const int32_t* ids,
                                                     int n_rows, int cols, int vocab, float scale,
                                                     float* dst, int dst_ld, int dst_col0)
{
    (void)scale;
    size_t g0, g1;
    const int grc = g4k2_q8_gather_geom(scales_f16, qs_i8, ids, n_rows, cols, vocab, dst, dst_ld,
                                        dst_col0, g0, g1);
    if (grc != 0) return grc > 0 ? 0 : (int64_t)grc;
    return (int64_t)(g0 * g1);
}

// Geometry of the strided f32 row gather: n_rows x round_up(cols, 256) lanes.
static int g4k2_f32_gather_geom(const float* src, int src_ld, int n_rows, int cols,
                                const float* dst, int dst_ld, int dst_col0,
                                size_t& g0, size_t& g1, int& block)
{
    block = 256;
    g0 = g1 = 0;
    if (!src || !dst) return -4;
    if (n_rows < 0 || cols <= 0 || src_ld < cols || dst_col0 < 0 || dst_ld < dst_col0 + cols) return -4;
    if (n_rows == 0) return 1;
    g0 = (size_t)n_rows;
    g1 = ((size_t)cols + (size_t)block - 1) / (size_t)block * (size_t)block;
    return 0;
}

// Plain f32 row copy: dst[r * dst_ld + dst_col0 + c] = src[row * src_ld + c],
// row = idx_or_null ? idx_or_null[r] : r (DEVICE int32 [n_rows]; the caller
// guarantees every index is a valid source row). -4 on bad args.
extern "C" LAIATH_API
int laiath_gather_rows_f32_strided(const float* src, int src_ld, const int32_t* idx_or_null,
                                   int n_rows, int cols, float* dst, int dst_ld, int dst_col0)
{
    size_t g0, g1;
    int block;
    const int grc = g4k2_f32_gather_geom(src, src_ld, n_rows, cols, dst, dst_ld, dst_col0, g0, g1, block);
    if (grc != 0) return grc > 0 ? 0 : grc;
    try {
        auto& q = get_queue();
        const size_t sld = (size_t)src_ld;
        const size_t dld = (size_t)dst_ld;
        const size_t col0 = (size_t)dst_col0;
        const size_t ncols = (size_t)cols;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(g0, g1), sycl::range<2>(1, (size_t)block)),
                [=](sycl::nd_item<2> item) {
                    const size_t r = item.get_global_id(0);
                    const size_t c = item.get_global_id(1);
                    if (c >= ncols) return;
                    const size_t sr = idx_or_null ? (size_t)idx_or_null[r] : r;
                    dst[r * dld + col0 + c] = src[sr * sld + c];
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] gather_rows_f32_strided error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] gather_rows_f32_strided error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] gather_rows_f32_strided unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int64_t laiath_gather_rows_f32_strided_items(const float* src, int src_ld, const int32_t* idx_or_null,
                                             int n_rows, int cols, float* dst, int dst_ld, int dst_col0)
{
    (void)idx_or_null;
    size_t g0, g1;
    int block;
    const int grc = g4k2_f32_gather_geom(src, src_ld, n_rows, cols, dst, dst_ld, dst_col0, g0, g1, block);
    if (grc != 0) return grc > 0 ? 0 : (int64_t)grc;
    return (int64_t)(g0 * g1);
}

// Paged-KV gather → contiguous bf16 [n_kv, seq_k, head_dim] head-major layout.
//
// Mirrors the inverse of `laiath_kv_write_pos_bf16_paged_m` for reads:
// reads `kv_pool` at every absolute position in [0, seq_k) (each position's
// row is found via `block_table`) and writes to `dst_htd_bf16` reshaped from
// per-position rows [t,n_kv,head_dim] into head-major [n_kv,t,head_dim].
//
// Used by Gemma 4 chunk-N FA-layer attention (and any chunked-prefill caller
// that needs the entire [0..pos_start+seq_q) KV range as a contiguous bf16
// HTD buffer to feed the chunk-0 oneDNN BMM ladder, instead of falling
// through to the per-token paged-decode SDP loop).
//
// Semantics (per (t in [0,seq_k), kv in [0,n_kv), d in [0,head_dim))):
//   page = t / page_size
//   slot = t - page * page_size
//   row  = (fa_layer_rank * n_blocks_per_session + block_table[page])
//          * page_size + slot
//   src  = kv_pool[row * kv_stride + kv * head_dim + d]
//   dst_htd_bf16[(kv * seq_k + t) * head_dim + d] = src
extern "C" LAIATH_API
int laiath_kv_read_paged_to_htd_bf16(
    const uint16_t* kv_pool,
    const int32_t*  block_table,
    int             fa_layer_rank,
    int             n_blocks_per_session,
    int             page_size,
    int             seq_k,
    int             n_kv,
    int             head_dim,
    uint16_t*       dst_htd_bf16)
{
    if (seq_k <= 0 || n_kv <= 0 || head_dim <= 0) return 0;
    if (page_size <= 0 || n_blocks_per_session <= 0) return -2;
    const int kv_stride = n_kv * head_dim;
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid_d = (head_dim + block - 1) / block * block;
        const int fa_layer_rank_c = fa_layer_rank;
        const int n_blocks_c = n_blocks_per_session;
        const int page_size_c = page_size;
        const int kv_stride_c = kv_stride;
        const int n_kv_c = n_kv;
        const int head_dim_c = head_dim;
        const int seq_k_c = seq_k;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<3>(
                    sycl::range<3>((size_t)n_kv_c, (size_t)seq_k_c, (size_t)grid_d),
                    sycl::range<3>(1, 1, block)),
                [=](sycl::nd_item<3> item) {
                    int kv = (int)item.get_global_id(0);
                    int t  = (int)item.get_global_id(1);
                    int d  = (int)item.get_global_id(2);
                    if (d >= head_dim_c) return;
                    const int page = t / page_size_c;
                    const int slot = t - page * page_size_c;
                    const int32_t blk_id = block_table[page];
                    const size_t row =
                        ((size_t)fa_layer_rank_c * (size_t)n_blocks_c
                         + (size_t)blk_id) * (size_t)page_size_c
                        + (size_t)slot;
                    const size_t src_idx = row * (size_t)kv_stride_c
                        + (size_t)(kv * head_dim_c + d);
                    const size_t dst_idx =
                        ((size_t)kv * (size_t)seq_k_c + (size_t)t)
                        * (size_t)head_dim_c + (size_t)d;
                    dst_htd_bf16[dst_idx] = kv_pool[src_idx];
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] kv_read_paged_to_htd_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] kv_read_paged_to_htd_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] kv_read_paged_to_htd_bf16 unknown foreign exception\n");
        return -3;
    }
}

// Paged-KV gather → contiguous bf16 [seq_k, n_kv, head_dim] token-major
// layout. Counterpart of `laiath_kv_read_paged_to_htd_bf16` for callers that
// need the K/V re-assembled in the same `[T, n_kv, head_dim]` shape that
// chunk-0 prefill produces in `buf.fa_k` / `buf.fa_v`. Gemma 4 chunk-N SWA
// fast path uses this so it can feed the existing contiguous-K/V
// `laiath_esimd_sdp_hd256_bf16_band_swa` kernel (chunk-0's SDP) instead of
// the per-Q-tile paged-indirection band-SWA kernel (since removed).
//
// Semantics (per (t in [0,seq_k), kv in [0,n_kv), d in [0,head_dim))):
//   page = t / page_size; slot = t - page * page_size
//   row  = (fa_layer_rank * n_blocks_per_session + block_table[page])
//          * page_size + slot
//   src  = kv_pool[row * (n_kv*head_dim) + kv * head_dim + d]
//   dst_thd_bf16[t * (n_kv*head_dim) + kv * head_dim + d] = src
extern "C" LAIATH_API
int laiath_kv_read_paged_to_thd_bf16(
    const uint16_t* kv_pool,
    const int32_t*  block_table,
    int             fa_layer_rank,
    int             n_blocks_per_session,
    int             page_size,
    int             seq_k,
    int             n_kv,
    int             head_dim,
    uint16_t*       dst_thd_bf16)
{
    if (seq_k <= 0 || n_kv <= 0 || head_dim <= 0) return 0;
    if (page_size <= 0 || n_blocks_per_session <= 0) return -2;
    const int kv_stride = n_kv * head_dim;
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid_d = (kv_stride + block - 1) / block * block;
        const int fa_layer_rank_c = fa_layer_rank;
        const int n_blocks_c = n_blocks_per_session;
        const int page_size_c = page_size;
        const int kv_stride_c = kv_stride;
        const int seq_k_c = seq_k;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>((size_t)seq_k_c, (size_t)grid_d),
                    sycl::range<2>(1, block)),
                [=](sycl::nd_item<2> item) {
                    int t = (int)item.get_global_id(0);
                    int i = (int)item.get_global_id(1);
                    if (i >= kv_stride_c) return;
                    const int page = t / page_size_c;
                    const int slot = t - page * page_size_c;
                    const int32_t blk_id = block_table[page];
                    const size_t row =
                        ((size_t)fa_layer_rank_c * (size_t)n_blocks_c
                         + (size_t)blk_id) * (size_t)page_size_c
                        + (size_t)slot;
                    const size_t src_idx = row * (size_t)kv_stride_c + (size_t)i;
                    const size_t dst_idx =
                        (size_t)t * (size_t)kv_stride_c + (size_t)i;
                    dst_thd_bf16[dst_idx] = kv_pool[src_idx];
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] kv_read_paged_to_thd_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] kv_read_paged_to_thd_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] kv_read_paged_to_thd_bf16 unknown foreign exception\n");
        return -3;
    }
}


// Inverse of laiath_esimd_f32_to_bf16_copy — needed wherever a helper still has an
// f32 interior (gdn_forward / fa_forward_kv_only / moe_forward) but its
// caller has migrated the producing buffer to bf16.
extern "C" LAIATH_API
int laiath_bf16_to_f32_copy(const uint16_t* src, float* dst, int n)
{
    using sycl::ext::oneapi::bfloat16;
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid = (n + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
                    int i = item.get_global_id(0);
                    if (i < n) {
                        bfloat16 bv = sycl::bit_cast<bfloat16>(src[i]);
                        dst[i] = static_cast<float>(bv);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] bf16_to_f32_copy error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] bf16_to_f32_copy error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] bf16_to_f32_copy unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Fused MoE: all 8 experts + shared expert in ONE FFI call.
// Eliminates ~45 Rust↔C FFI round-trips per layer.
// ---------------------------------------------------------------------------

// ============================================================================
// Design A: M-batched MoE fused (Q4_0 SOA routed + shared-expert per-token).
//
// One kernel launch per stage for ALL M tokens — the EU array processes every
// (token, expert_slot, row) tile concurrently. Per-(t,e,row) math is
// bit-identical to a single-token laiath_moe_fused call, so numerical output
// matches the M-loop bit-for-bit when LAIATH_BATCHED_MOE_BF16=1 is set.
//
// Pipeline:
//   1. ONE gate_up_swiglu_m over [M * n_used * intermediate] rows  → batch_act_bf16_m [M, n_used*inter]
//   2. ONE down_m over [M * n_used * hidden] rows                  → batch_down_bf16_m [M, n_used*hidden]
//   3. ONE weighted_accum_m over [M, hidden]                       → accum_bf16 [M, hidden]
//   4. Per-token shared-expert loop (M iterations, kernel stays seq_len=1).
//
// Shared expert is kept per-token because (a) its workload per token is small
// relative to the 8 routed experts, and (b) its fused Q4_0 SOA kernels use
// static scratch (shexp_sa_bf16, s_scalar) that aren't safe to reuse across
// concurrent tokens without per-token offsets. Batch-amortizing the shared
// expert is a future task.
// ============================================================================

// Weighted-accumulate for M tokens: reduces [M, n_used, hidden] bf16 using
// per-token weights [M, n_used] into [M, hidden] bf16.
static void laiath_moe_weighted_accum_bf16_m(
    sycl::queue& q,
    const uint16_t* batch_down_bf16,   // [m * n_used * hidden_size]
    const float* expert_weights,        // [m * n_used]
    uint16_t* accum_bf16,               // [m * hidden_size]
    int hidden_size, int n_used, int m)
{
    constexpr int block = 256;
    const int grid_per_tok = (hidden_size + block - 1) / block * block;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>(
                sycl::range<2>(m, grid_per_tok),
                sycl::range<2>(1, block)),
            [=](sycl::nd_item<2> item) {
                using sycl::ext::oneapi::bfloat16;
                int tok = item.get_global_id(0);
                int j   = item.get_global_id(1);
                if (j < hidden_size) {
                    float sum = 0.0f;
                    const uint16_t* bd_tok = batch_down_bf16 + (size_t)tok * n_used * hidden_size;
                    const float* w_tok = expert_weights + (size_t)tok * n_used;
                    for (int i = 0; i < n_used; i++) {
                        float val = static_cast<float>(
                            sycl::bit_cast<bfloat16>(bd_tok[i * hidden_size + j]));
                        sum += w_tok[i] * val;
                    }
                    // accum was zeroed before call; this is a pure write.
                    accum_bf16[(size_t)tok * hidden_size + j] =
                        sycl::bit_cast<uint16_t>(static_cast<bfloat16>(sum));
                }
            });
    });
}

extern "C" LAIATH_API
int laiath_moe_fused_m(
    // Routed-expert Q4_0 SOA (REQUIRED for this entry — caller guarantees dtype)
    const void* gate_exps_sc, const void* gate_exps_qs,
    const void* up_exps_sc,   const void* up_exps_qs,
    const void* down_exps_sc, const void* down_exps_qs,
    // Shared-expert weights (dtype-aware, passed through to per-token path).
    const void* gate_shexp,   const void* up_shexp,   const void* down_shexp,
    const float* gate_inp_shexp,
    // Optional Q4_0 SOA shared-expert (enables the Task-1 fused seq=1 path).
    const void* gate_shexp_sc, const void* gate_shexp_qs,
    const void* up_shexp_sc,   const void* up_shexp_qs,
    const void* down_shexp_sc, const void* down_shexp_qs,
    // Inputs / outputs (bf16 only at M>1)
    const uint16_t* input_bf16,   // [m, hidden_size]
    uint16_t* accum_bf16,         // [m, hidden_size]
    // Expert dispatch
    const int* expert_indices,    // [m, n_used]
    const float* expert_weights,  // [m, n_used]
    int n_used,
    // Dimensions
    int intermediate, int hidden_size, int shared_intermediate,
    int shexp_dtype,
    // Shared-expert per-token scratch (reused across M iterations)
    float* s_sg, float* s_su, float* s_sa, float* s_sd, float* s_scalar,
    // Token count
    int m)
{
    auto& q = get_queue();

    // Per-M batched scratch for routed-expert pipeline. Cache across calls.
    LAIATH_EXEC_CTX_GUARD("element_wise_int4.cpp:batch_act_bf16_m");  // KD2b: process-static device scratch, not per-card
    static uint16_t* batch_act_bf16_m = nullptr;
    static uint16_t* batch_down_bf16_m = nullptr;
    // Shared-expert M-batched scratch: shexp_sa_bf16_m is [M, shared_intermediate],
    // shexp_scalar_m is [M] — allocated here since the caller's s_scalar is
    // sized [1] for the seq=1 path.
    LAIATH_EXEC_CTX_GUARD("element_wise_int4.cpp:shexp_sa_bf16_m");  // KD2b: process-static device scratch, not per-card
    static uint16_t* shexp_sa_bf16_m = nullptr;
    static float*    shexp_scalar_m  = nullptr;
    static int       alloc_m = 0;
    static int       alloc_n_used = 0;
    if (alloc_m < m || alloc_n_used < n_used) {
        if (batch_act_bf16_m)  { sycl::free(batch_act_bf16_m, q);  batch_act_bf16_m  = nullptr; }
        if (batch_down_bf16_m) { sycl::free(batch_down_bf16_m, q); batch_down_bf16_m = nullptr; }
        if (shexp_sa_bf16_m)   { sycl::free(shexp_sa_bf16_m, q);   shexp_sa_bf16_m   = nullptr; }
        if (shexp_scalar_m)    { sycl::free(shexp_scalar_m, q);    shexp_scalar_m    = nullptr; }
        batch_act_bf16_m  = sycl::malloc_shared<uint16_t>((size_t)m * n_used * intermediate, q);
        batch_down_bf16_m = sycl::malloc_shared<uint16_t>((size_t)m * n_used * hidden_size, q);
        shexp_sa_bf16_m   = sycl::malloc_shared<uint16_t>((size_t)m * shared_intermediate, q);
        shexp_scalar_m    = sycl::malloc_shared<float>((size_t)m, q);
        alloc_m = m;
        alloc_n_used = n_used;
    }

    // Zero the output accumulator for all M tokens — downstream shared-expert
    // tail ADDS into accum_bf16, and the weighted-accum kernel WRITES (not
    // adds) the routed contribution.
    q.memset(accum_bf16, 0, (size_t)m * hidden_size * sizeof(uint16_t));

    // --- Stage 1: routed gate+up+SwiGLU for all M tokens in ONE dispatch. ---
    {
        int rc = laiath_esimd_moe_gate_up_swiglu_q4_0_soa_batched_bf16_m(
            gate_exps_sc, gate_exps_qs, up_exps_sc, up_exps_qs,
            expert_indices, input_bf16, batch_act_bf16_m,
            intermediate, hidden_size, n_used, m);
        if (rc != 0) return rc;
    }

    // --- Stage 2: routed down projection for all M tokens in ONE dispatch. ---
    {
        int rc = laiath_esimd_dequant_matvec_q4_0_soa_batched_bf16_m(
            down_exps_sc, down_exps_qs,
            expert_indices, batch_act_bf16_m, batch_down_bf16_m,
            hidden_size, intermediate, n_used, m);
        if (rc != 0) return rc;
    }

    // --- Stage 3: weighted-accumulate [M, n_used, hidden] → [M, hidden]. ---
    laiath_moe_weighted_accum_bf16_m(
        q, batch_down_bf16_m, expert_weights, accum_bf16,
        hidden_size, n_used, m);

    // --- Stage 4: shared expert M-batched (TWO kernel launches for all M tokens). ---
    //
    // Replaces the prior per-token loop (2 × M launches) with just 2 launches
    // total for the shared expert. Each kernel loads its weight ONCE from
    // DRAM and fans out across M tokens — same weight-amortization pattern
    // as the routed-expert multi-M path.
    //
    //   Kernel 1: laiath_esimd_moe_gate_up_swiglu_dot_sigmoid_q4_0_soa_bf16_m
    //     Input:  input_bf16[M, hidden]
    //     Output: shexp_sa_bf16_m[M, shared_intermediate] (swiglu result)
    //             shexp_scalar_m[M]                        (dot_sigmoid per token)
    //
    //   Kernel 2: laiath_esimd_dequant_matvec_q4_0_soa_bf16in_scaled_accum_bf16_m
    //     Input:  shexp_sa_bf16_m[M, shared_intermediate], shexp_scalar_m[M]
    //     In-place: accum_bf16[M, hidden] += shexp_scalar_m[t] * W·shexp_sa_m[t]
    //
    // Math is identical per-token to the seq=1 path (same weight, same
    // multiply-add semantics); only the dispatch pattern changes.
    const bool shexp_q4_0_soa = (shexp_dtype == 2) &&
        gate_shexp_sc && gate_shexp_qs &&
        up_shexp_sc   && up_shexp_qs   &&
        down_shexp_sc && down_shexp_qs;

    (void)s_scalar; (void)s_sg; (void)s_su; (void)s_sa; (void)s_sd;
    (void)gate_shexp; (void)up_shexp; (void)down_shexp;  // legacy f32 scratch

    if (shexp_q4_0_soa) {
        int rc = laiath_esimd_moe_gate_up_swiglu_dot_sigmoid_q4_0_soa_bf16_m(
            gate_shexp_sc, gate_shexp_qs, up_shexp_sc, up_shexp_qs,
            input_bf16, shexp_sa_bf16_m,
            gate_inp_shexp, shexp_scalar_m,
            shared_intermediate, hidden_size, m);
        if (rc != 0) return rc;
        rc = laiath_esimd_dequant_matvec_q4_0_soa_bf16in_scaled_accum_bf16_m(
            down_shexp_sc, down_shexp_qs, shexp_sa_bf16_m,
            accum_bf16, shexp_scalar_m,
            hidden_size, shared_intermediate, m);
        if (rc != 0) return rc;
    } else {
        // Fallback: non-Q4_0 SOA shared expert. M>1 not supported here —
        // caller falls back to per-token moe_forward loop.
        return -2;
    }

    return 0;
}

// ============================================================================
// Multi-M fused MoE for Q4_K_M models (Q4_K SOA routed experts).
//
// Mirrors `laiath_moe_fused_m` (the Q4_0 multi-M fused MoE) but dispatches
// Q4_K SOA gate+up+SwiGLU and Q4_K/Q6_K SOA/AOS down for the routed experts.
// Shared expert is NOT handled here — the caller dispatches it externally via
// the multi-M Q8_0/Q6_K shexp `_m` kernels (same pattern as `skip_shexp=1`
// in the per-token `laiath_moe_fused_int4`).
//
// The routed-expert pipeline per token:
//   1. Q4_K SOA fused gate+up+SwiGLU bf16in → batch_act f32 [n_used, intermediate]
//   2. Q4_K/Q6_K SOA/AOS down bf16in/f32 → batch_down f32 [n_used, hidden_size]
//   3. f32→bf16 convert batch_down (one launch for ALL m*n_used*hidden elements)
//   4. Weighted accumulate bf16 [m, n_used, hidden] → [m, hidden]
//
// Steps 1+2 loop per-token (GPU kernels, no Rust↔C FFI overhead per token).
// Steps 3+4 are batched across all M tokens (one launch each).
//
// Saves M-1 Rust↔C FFI round-trips vs the per-token moe_forward loop, and
// batches the f32→bf16 conversion + weighted accumulate that were previously
// done M times.
// ============================================================================

// Stage 3 helper: f32→bf16 convert [M * n_used * hidden_size] elements.
// Extracted so unitrace names the kernel `f32_to_bf16_batched` instead of
// showing the parent `laiath_moe_fused_q4km_m` lambda.
static void f32_to_bf16_batched(float* src, uint16_t* dst, int total) {
    auto& q = get_queue();
    constexpr int cvt_block = 256;
    int cvt_grid = (total + cvt_block - 1) / cvt_block * cvt_block;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(cvt_grid, cvt_block),
            [=](sycl::nd_item<1> item) {
                using sycl::ext::oneapi::bfloat16;
                int i = item.get_global_id(0);
                if (i < total) {
                    dst[i] = sycl::bit_cast<uint16_t>(static_cast<bfloat16>(src[i]));
                }
            });
    });
}

extern "C" LAIATH_API
int laiath_moe_fused_q4km_m(
    // Q4_K SOA routed gate+up weights (from Q4kSoaExperts). Null when gate_up_dtype != 12.
    const void* gate_exps_q4k_d,      const void* gate_exps_q4k_dmin,
    const void* gate_exps_q4k_scales, const void* gate_exps_q4k_qs,
    const void* up_exps_q4k_d,        const void* up_exps_q4k_dmin,
    const void* up_exps_q4k_scales,   const void* up_exps_q4k_qs,
    // Q5_K SOA routed gate+up (from Q5kSoaExperts). Null when gate_up_dtype != 13.
    const void* gate_exps_q5k_d,      const void* gate_exps_q5k_dmin,
    const void* gate_exps_q5k_scales, const void* gate_exps_q5k_qh,
    const void* gate_exps_q5k_qs,
    const void* up_exps_q5k_d,        const void* up_exps_q5k_dmin,
    const void* up_exps_q5k_scales,   const void* up_exps_q5k_qh,
    const void* up_exps_q5k_qs,
    // Down-proj weights — dispatch by down_dtype (8=Q8_0, 12=Q4_K, 14=Q6_K).
    // AOS pointers (used when SOA is unavailable or dtype is Q8_0):
    const void* down_exps,         long long down_exp_bytes,
    // Optional Q4_K SOA down pointers (4-view from Q4kSoaExperts):
    const void* down_exps_q4k_d,      const void* down_exps_q4k_dmin,
    const void* down_exps_q4k_scales, const void* down_exps_q4k_qs,
    // Optional Q6_K SOA down pointers (4-view from Q6kSoaExperts):
    const void* down_exps_q6k_ql,     const void* down_exps_q6k_qh,
    const void* down_exps_q6k_scales, const void* down_exps_q6k_d,
    // Optional Q8_0 SOA down pointers (2-view: scales + values).
    // Non-null when down_dtype==8 AND the loader populated the SOA arrays.
    // Routes the 3 Q5_K_M Q8_0-down layers through the batched SOA kernel
    // `laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch_m` instead of the
    // per-expert AOS loop (which required `q.wait()` for host index reads).
    const void* down_exps_q8_0_scales, const void* down_exps_q8_0_values,
    // Optional Q5_K SOA down pointers (5-view from Q5kSoaExperts):
    // (d, dmin, scales, qh, qs). Non-null when down_dtype==13 AND loader
    // populated Q5_K SOA (UD-Q4_K_M case).
    const void* down_exps_q5k_d,      const void* down_exps_q5k_dmin,
    const void* down_exps_q5k_scales, const void* down_exps_q5k_qh,
    const void* down_exps_q5k_qs,
    // Inputs / outputs (bf16, M tokens)
    const uint16_t* input_bf16,    // [m, hidden_size] bf16
    uint16_t* accum_bf16,          // [m, hidden_size] bf16
    // Expert dispatch (pre-computed by batched router + top-k)
    const int* expert_indices,     // [m, n_used]
    const float* expert_weights,   // [m, n_used]
    int n_used,
    // Dimensions
    int intermediate,    // 512
    int hidden_size,     // 2048
    int gate_up_dtype,   // 12=Q4_K, 13=Q5_K
    int down_dtype,      // 8=Q8_0, 12=Q4_K, 14=Q6_K
    // Token count
    int m)
{
    auto& q = get_queue();

    // Per-M batched scratch for routed-expert pipeline. Cached across calls.
    // batch_act: f32 because the Q4_K gate+up+SwiGLU kernel outputs f32.
    // batch_down: f32 because the Q4_K/Q6_K down kernels output f32.
    // batch_down_bf16: converted from batch_down for the bf16 weighted accum.
    LAIATH_EXEC_CTX_GUARD("element_wise_int4.cpp:batch_act_q4km");  // KD2b: process-static device scratch, not per-card
    static float*    batch_act_q4km  = nullptr;
    static float*    batch_down_q4km = nullptr;
    static uint16_t* batch_down_bf16_q4km = nullptr;
    static int       alloc_m_q4km = 0;
    static int       alloc_n_used_q4km = 0;
    if (alloc_m_q4km < m || alloc_n_used_q4km < n_used) {
        if (batch_act_q4km)       { sycl::free(batch_act_q4km, q);       batch_act_q4km = nullptr; }
        if (batch_down_q4km)      { sycl::free(batch_down_q4km, q);      batch_down_q4km = nullptr; }
        if (batch_down_bf16_q4km) { sycl::free(batch_down_bf16_q4km, q); batch_down_bf16_q4km = nullptr; }
        batch_act_q4km       = sycl::malloc_shared<float>((size_t)m * n_used * intermediate, q);
        batch_down_q4km      = sycl::malloc_shared<float>((size_t)m * n_used * hidden_size, q);
        batch_down_bf16_q4km = sycl::malloc_shared<uint16_t>((size_t)m * n_used * hidden_size, q);
        alloc_m_q4km = m;
        alloc_n_used_q4km = n_used;
    }

    // Zero the output accumulator for all M tokens.
    q.memset(accum_bf16, 0, (size_t)m * hidden_size * sizeof(uint16_t));

    // --- Stages 1+2: ALL M tokens' routed gate+up+SwiGLU + down in ONE
    // dispatch each. Eliminates M-1 kernel launch round-trips vs the former
    // per-token loop. The multi-M kernels dispatch m * n_used * rows work
    // items in a single sycl::submit; each thread decomposes its global index
    // into (tok, batch, local_row) to find the right input row and expert.
    // expert_indices layout is [m * n_used] flat (from the batched router+topk).
    {
        // Stage 1: SOA fused gate+up+SwiGLU bf16in for ALL M tokens.
        // Output is f32 batch_act [m * n_used * intermediate].
        // Use K_SPLIT=2 multi-M variant when hidden_size >= 2048.
        // Dispatch on gate_up_dtype (12=Q4_K, 13=Q5_K).
        int rc;
        if (gate_up_dtype == 12) {
            // Q4_K gate/up (e.g. Q4_K_M routed experts)
            if (hidden_size >= 2048 && (hidden_size % 512) == 0) {
                rc = laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit_m(
                    gate_exps_q4k_d, gate_exps_q4k_dmin,
                    gate_exps_q4k_scales, gate_exps_q4k_qs,
                    up_exps_q4k_d, up_exps_q4k_dmin,
                    up_exps_q4k_scales, up_exps_q4k_qs,
                    expert_indices, input_bf16, batch_act_q4km,
                    intermediate, hidden_size, n_used, m);
            } else {
                // Fallback: per-token loop for small hidden_size (not expected
                // on Qwen3.6 but kept for robustness).
                for (int t = 0; t < m; t++) {
                    rc = laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in(
                        gate_exps_q4k_d, gate_exps_q4k_dmin,
                        gate_exps_q4k_scales, gate_exps_q4k_qs,
                        up_exps_q4k_d, up_exps_q4k_dmin,
                        up_exps_q4k_scales, up_exps_q4k_qs,
                        expert_indices + (size_t)t * n_used,
                        input_bf16 + (size_t)t * hidden_size,
                        batch_act_q4km + (size_t)t * n_used * intermediate,
                        intermediate, hidden_size, n_used);
                    if (rc != 0) return rc;
                }
                rc = 0;
            }
        } else if (gate_up_dtype == 13) {
            // Q5_K gate/up (e.g. Q5_K_M routed experts)
            if (hidden_size >= 2048 && (hidden_size % 512) == 0) {
                rc = laiath_esimd_moe_gate_up_swiglu_q5_k_soa_fused_bf16in_ksplit_m(
                    gate_exps_q5k_d, gate_exps_q5k_dmin,
                    gate_exps_q5k_scales, gate_exps_q5k_qh, gate_exps_q5k_qs,
                    up_exps_q5k_d, up_exps_q5k_dmin,
                    up_exps_q5k_scales, up_exps_q5k_qh, up_exps_q5k_qs,
                    expert_indices, input_bf16, batch_act_q4km,
                    intermediate, hidden_size, n_used, m);
            } else {
                for (int t = 0; t < m; t++) {
                    rc = laiath_esimd_moe_gate_up_swiglu_q5_k_soa_fused_bf16in(
                        gate_exps_q5k_d, gate_exps_q5k_dmin,
                        gate_exps_q5k_scales, gate_exps_q5k_qh, gate_exps_q5k_qs,
                        up_exps_q5k_d, up_exps_q5k_dmin,
                        up_exps_q5k_scales, up_exps_q5k_qh, up_exps_q5k_qs,
                        expert_indices + (size_t)t * n_used,
                        input_bf16 + (size_t)t * hidden_size,
                        batch_act_q4km + (size_t)t * n_used * intermediate,
                        intermediate, hidden_size, n_used);
                    if (rc != 0) return rc;
                }
                rc = 0;
            }
        } else {
            return -4;  // unsupported gate_up_dtype
        }
        if (rc != 0) return rc;

        // Stage 2: down projection for ALL M tokens in ONE dispatch.
        // Dispatch by down_dtype: prefer SOA multi-M when pointers are available.
        if (down_dtype == 12) {
            // Q4_K down
            const bool have_q4k_soa = down_exps_q4k_d && down_exps_q4k_dmin &&
                                      down_exps_q4k_scales && down_exps_q4k_qs;
            if (have_q4k_soa) {
                rc = laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch_m(
                    down_exps_q4k_d, down_exps_q4k_dmin,
                    down_exps_q4k_scales, down_exps_q4k_qs,
                    expert_indices, batch_act_q4km, batch_down_q4km,
                    hidden_size, intermediate, n_used, m);
            } else {
                // AOS fallback: per-token loop (no multi-M AOS variant exists).
                for (int t = 0; t < m; t++) {
                    rc = laiath_esimd_dequant_matvec_q4_k_batched_perbatch(
                        down_exps,
                        expert_indices + (size_t)t * n_used,
                        down_exp_bytes,
                        batch_act_q4km + (size_t)t * n_used * intermediate,
                        batch_down_q4km + (size_t)t * n_used * hidden_size,
                        hidden_size, intermediate, n_used);
                    if (rc != 0) return rc;
                }
                rc = 0;
            }
        } else if (down_dtype == 14) {
            // Q6_K down
            const bool have_q6k_soa = down_exps_q6k_ql && down_exps_q6k_qh &&
                                      down_exps_q6k_scales && down_exps_q6k_d;
            if (have_q6k_soa) {
                rc = laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_m(
                    down_exps_q6k_ql, down_exps_q6k_qh,
                    down_exps_q6k_scales, down_exps_q6k_d,
                    expert_indices, batch_act_q4km, batch_down_q4km,
                    hidden_size, intermediate, n_used, m);
            } else {
                // AOS fallback: per-token loop.
                for (int t = 0; t < m; t++) {
                    rc = laiath_esimd_dequant_matvec_q6_k_batched_perbatch(
                        down_exps,
                        expert_indices + (size_t)t * n_used,
                        down_exp_bytes,
                        batch_act_q4km + (size_t)t * n_used * intermediate,
                        batch_down_q4km + (size_t)t * n_used * hidden_size,
                        hidden_size, intermediate, n_used);
                    if (rc != 0) return rc;
                }
                rc = 0;
            }
        } else if (down_dtype == 8) {
            // Q8_0 down (3 anomalous Q5_K_M layers use Q8_0 instead of Q6_K).
            // Prefer the batched-per-expert SOA multi-M kernel when SOA
            // pointers are populated (no host-side index read, no q.wait()).
            // Falls back to the legacy per-expert AOS loop if SOA is absent.
            const bool have_q8_0_soa = down_exps_q8_0_scales && down_exps_q8_0_values;
            if (have_q8_0_soa) {
                rc = laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch_m(
                    down_exps_q8_0_scales, down_exps_q8_0_values,
                    expert_indices, batch_act_q4km, batch_down_q4km,
                    hidden_size, intermediate, n_used, m);
            } else {
                // AOS fallback: per-expert/per-token loop. Host-side read of
                // expert_indices requires sync: the preceding top-k softmax
                // kernel must have finished before we read the indices.
                q.wait();
                for (int t = 0; t < m; t++) {
                    for (int e = 0; e < n_used; e++) {
                        int eidx = expert_indices[t * n_used + e];
                        const uint8_t* w = (const uint8_t*)down_exps
                                         + (size_t)eidx * (size_t)down_exp_bytes;
                        const float* in_p = batch_act_q4km
                                          + (size_t)t * n_used * intermediate
                                          + (size_t)e * intermediate;
                        float* out_p = batch_down_q4km
                                     + (size_t)t * n_used * hidden_size
                                     + (size_t)e * hidden_size;
                        rc = laiath_esimd_dequant_matvec_q8_0(
                            w, in_p, out_p, hidden_size, intermediate);
                        if (rc != 0) return rc;
                    }
                }
                rc = 0;
            }
        } else if (down_dtype == 13) {
            // Q5_K down (new on UD-Q4_K_M — UD variant downgrades
            // ffn_down_exps from Q6_K to Q5_K). Prefer the batched-per-expert
            // SOA multi-M kernel when SOA pointers are populated (no
            // host-side index read, no q.wait()). Falls back to the AOS
            // per-expert loop if SOA is absent.
            const bool have_q5k_down_soa = down_exps_q5k_d && down_exps_q5k_dmin &&
                                           down_exps_q5k_scales &&
                                           down_exps_q5k_qh && down_exps_q5k_qs;
            if (have_q5k_down_soa) {
                rc = laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_m(
                    down_exps_q5k_d, down_exps_q5k_dmin,
                    down_exps_q5k_scales,
                    down_exps_q5k_qh, down_exps_q5k_qs,
                    expert_indices, batch_act_q4km, batch_down_q4km,
                    hidden_size, intermediate, n_used, m);
            } else {
                // AOS fallback. Host-side read of expert_indices requires
                // queue sync: the preceding top-k softmax kernel must have
                // finished. Only safe when the caller kept the AOS arena
                // alive — not the case post-dedup, so SOA is required in
                // steady state.
                q.wait();
                for (int t = 0; t < m; t++) {
                    for (int e = 0; e < n_used; e++) {
                        int eidx = expert_indices[t * n_used + e];
                        const uint8_t* w = (const uint8_t*)down_exps
                                         + (size_t)eidx * (size_t)down_exp_bytes;
                        const float* in_p = batch_act_q4km
                                          + (size_t)t * n_used * intermediate
                                          + (size_t)e * intermediate;
                        float* out_p = batch_down_q4km
                                     + (size_t)t * n_used * hidden_size
                                     + (size_t)e * hidden_size;
                        rc = laiath_esimd_dequant_matvec_q5_k(
                            w, in_p, out_p, hidden_size, intermediate);
                        if (rc != 0) return rc;
                    }
                }
                rc = 0;
            }
        } else {
            // Unsupported down_dtype for this fused kernel.
            return -3;
        }
        if (rc != 0) return rc;
    }

    // --- Stage 3: f32→bf16 convert ALL m*n_used*hidden batch_down elements. ---
    f32_to_bf16_batched(batch_down_q4km, batch_down_bf16_q4km, m * n_used * hidden_size);

    // --- Stage 4: weighted-accumulate [M, n_used, hidden] → [M, hidden] bf16. ---
    laiath_moe_weighted_accum_bf16_m(
        q, batch_down_bf16_q4km, expert_weights, accum_bf16,
        hidden_size, n_used, m);

    return 0;
}

// ============================================================================
// R2R batch-invariance fix: decode-order m-row MoE (routed +
// Q8_0 shared expert) for the batched N-session AR decode.
//
// Contract: token t's accum_bf16 row is bit-equal to `laiath_moe_fused_int4`
// run on token t alone with bf16 I/O (the seq=1 decode MoE), given the same
// expert_indices / expert_weights rows (callers produce those with
// `laiath_top_k_softmax_decode_order_m`, the seq=1 router order). Each stage
// runs the seq=1 kernel's body with a token axis, ONE launch per stage:
//   1. gate+up+SwiGLU : `_ksplit_decode_order_m` (= the seq=1 `_ksplit` body)
//   2. down           : the seq=1 SOA `_batched_perbatch` kernel itself with
//                       n_batch = m * n_used (its per-row math reads only the
//                       flat batch index, so token-major flat layout IS the
//                       seq=1 math per (t, e, row))
//   3. f32 -> bf16    : elementwise RNE cast (same as seq=1)
//   4. weighted accum : bf16(prev + sum_e w[e] * down[e]) with prev = +0 from
//                       the memset, in slot order (the seq=1 expression)
//   5. shared expert  : Q8_0 `_decode_order_m` gate_up+dot_sigmoid, then
//                       down+scaled_accum (the seq=1 bodies, token axis)
// Supported (else -4/-5/-6, no fallback): gate/up Q4_K SOA, down Q5_K or Q6_K
// SOA, shexp Q8_0 SOA (Qwen3.6 UD-Q4_K_M). Scratch is cached per process like
// `laiath_moe_fused_q4km_m` (single queue, in-order use).
// ============================================================================
extern "C" int laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit_decode_order_m(
    const void*, const void*, const void*, const void*,
    const void*, const void*, const void*, const void*,
    const int*, const uint16_t*, float*, int, int, int, int);
extern "C" int laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in_decode_order_m(
    const void*, const void*, const void*, const void*,
    const uint16_t*, float*, const float*, float*, int, int, int);
extern "C" int laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16_decode_order_m(
    const void*, const void*, const float*, uint16_t*, const float*, int, int, int);

extern "C" LAIATH_API
int laiath_moe_fused_decode_order_m(
    // Q4_K SOA routed gate+up.
    const void* gate_exps_q4k_d,      const void* gate_exps_q4k_dmin,
    const void* gate_exps_q4k_scales, const void* gate_exps_q4k_qs,
    const void* up_exps_q4k_d,        const void* up_exps_q4k_dmin,
    const void* up_exps_q4k_scales,   const void* up_exps_q4k_qs,
    // Routed down SOA: Q5_K (5-view) or Q6_K (4-view) by down_dtype.
    const void* down_exps_q5k_d,      const void* down_exps_q5k_dmin,
    const void* down_exps_q5k_scales, const void* down_exps_q5k_qh,
    const void* down_exps_q5k_qs,
    const void* down_exps_q6k_ql,     const void* down_exps_q6k_qh,
    const void* down_exps_q6k_scales, const void* down_exps_q6k_d,
    // Q8_0 SOA shared expert + its f32 gate_inp.
    const void* gate_shexp_q8_scales, const void* gate_shexp_q8_values,
    const void* up_shexp_q8_scales,   const void* up_shexp_q8_values,
    const void* down_shexp_q8_scales, const void* down_shexp_q8_values,
    const float* gate_inp_shexp,
    // I/O
    const uint16_t* input_bf16,    // [m, hidden_size]
    uint16_t* accum_bf16,          // [m, hidden_size]
    const int* expert_indices,     // [m, n_used]
    const float* expert_weights,   // [m, n_used]
    int n_used, int intermediate, int hidden_size, int shared_intermediate,
    int gate_up_dtype, int down_dtype, int shexp_dtype,
    int m)
{
  try {
    if (m <= 0 || n_used <= 0) return -1;
    if (gate_up_dtype != 12) return -4;
    if (shexp_dtype != 8) return -6;
    const bool gu_ok = gate_exps_q4k_d && gate_exps_q4k_dmin && gate_exps_q4k_scales && gate_exps_q4k_qs
                    && up_exps_q4k_d && up_exps_q4k_dmin && up_exps_q4k_scales && up_exps_q4k_qs;
    const bool sh_ok = gate_shexp_q8_scales && gate_shexp_q8_values && up_shexp_q8_scales
                    && up_shexp_q8_values && down_shexp_q8_scales && down_shexp_q8_values;
    if (!gu_ok || !sh_ok) return -4;
    // The seq=1 decode takes `_ksplit` only at hidden >= 2048 && hidden % 512 == 0.
    if (!(hidden_size >= 2048 && (hidden_size % 512) == 0)) return -4;

    auto& q = get_queue();

    LAIATH_EXEC_CTX_GUARD("element_wise_int4.cpp:d_act");  // KD2b: process-static device scratch, not per-card
    static float*    d_act      = nullptr;   // [m * n_used * intermediate]
    static float*    d_down     = nullptr;   // [m * n_used * hidden]
    static uint16_t* d_down_bf  = nullptr;   // [m * n_used * hidden]
    static float*    d_sh_act   = nullptr;   // [m * shared_intermediate]
    static float*    d_sh_scal  = nullptr;   // [m]
    static size_t    cap_act = 0, cap_down = 0, cap_sh = 0, cap_m = 0;
    const size_t need_act  = (size_t)m * n_used * intermediate;
    const size_t need_down = (size_t)m * n_used * hidden_size;
    const size_t need_sh   = (size_t)m * shared_intermediate;
    // Growth frees scratch an earlier, possibly still running, call reads:
    // drain the (in-order) queue first. Happens only when m grows.
    if (cap_act < need_act || cap_down < need_down || cap_sh < need_sh || cap_m < (size_t)m) {
        q.wait();
    }
    if (cap_act < need_act) {
        if (d_act) sycl::free(d_act, q);
        d_act = sycl::malloc_device<float>(need_act, q); cap_act = need_act;
    }
    if (cap_down < need_down) {
        if (d_down) sycl::free(d_down, q);
        if (d_down_bf) sycl::free(d_down_bf, q);
        d_down = sycl::malloc_device<float>(need_down, q);
        d_down_bf = sycl::malloc_device<uint16_t>(need_down, q);
        cap_down = need_down;
    }
    if (cap_sh < need_sh) {
        if (d_sh_act) sycl::free(d_sh_act, q);
        d_sh_act = sycl::malloc_device<float>(need_sh, q); cap_sh = need_sh;
    }
    if (cap_m < (size_t)m) {
        if (d_sh_scal) sycl::free(d_sh_scal, q);
        d_sh_scal = sycl::malloc_device<float>((size_t)m, q); cap_m = (size_t)m;
    }
    if (!d_act || !d_down || !d_down_bf || !d_sh_act || !d_sh_scal) return -2;

    // seq=1 zeroes accum_bf16 first; the weighted accum adds onto +0.
    q.memset(accum_bf16, 0, (size_t)m * hidden_size * sizeof(uint16_t));

    // 1. gate+up+SwiGLU.
    int rc = laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit_decode_order_m(
        gate_exps_q4k_d, gate_exps_q4k_dmin, gate_exps_q4k_scales, gate_exps_q4k_qs,
        up_exps_q4k_d, up_exps_q4k_dmin, up_exps_q4k_scales, up_exps_q4k_qs,
        expert_indices, input_bf16, d_act,
        intermediate, hidden_size, n_used, m);
    if (rc != 0) return rc;

    // 2. down: the seq=1 kernel over the flat (token, slot) batch axis.
    if (down_dtype == 13) {
        if (!(down_exps_q5k_d && down_exps_q5k_dmin && down_exps_q5k_scales && down_exps_q5k_qh && down_exps_q5k_qs)) return -5;
        rc = laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch(
            down_exps_q5k_d, down_exps_q5k_dmin, down_exps_q5k_scales,
            down_exps_q5k_qh, down_exps_q5k_qs,
            expert_indices, d_act, d_down,
            hidden_size, intermediate, m * n_used);
    } else if (down_dtype == 14) {
        if (!(down_exps_q6k_ql && down_exps_q6k_qh && down_exps_q6k_scales && down_exps_q6k_d)) return -5;
        rc = laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch(
            down_exps_q6k_ql, down_exps_q6k_qh, down_exps_q6k_scales, down_exps_q6k_d,
            expert_indices, d_act, d_down,
            hidden_size, intermediate, m * n_used);
    } else {
        return -5;
    }
    if (rc != 0) return rc;

    // 3. f32 -> bf16 (RNE, the seq=1 cast).
    {
        const int total = m * n_used * hidden_size;
        constexpr int cvt_block = 256;
        const int cvt_grid = (total + cvt_block - 1) / cvt_block * cvt_block;
        float* src = d_down;
        uint16_t* dst = d_down_bf;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(cvt_grid, cvt_block),
                [=](sycl::nd_item<1> item) {
                    using sycl::ext::oneapi::bfloat16;
                    int i = item.get_global_id(0);
                    if (i < total) {
                        dst[i] = sycl::bit_cast<uint16_t>(static_cast<bfloat16>(src[i]));
                    }
                });
        });
    }

    // 4. weighted accumulate, the seq=1 expression per (token, j).
    {
        constexpr int block = 256;
        const int grid = (hidden_size + block - 1) / block * block;
        const uint16_t* bd16 = d_down_bf;
        uint16_t* acc16 = accum_bf16;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)m, grid), sycl::range<2>(1, block)),
                [=](sycl::nd_item<2> item) {
                    using sycl::ext::oneapi::bfloat16;
                    const int tok = (int)item.get_global_id(0);
                    const int j   = (int)item.get_global_id(1);
                    if (j < hidden_size) {
                        const uint16_t* bd_t = bd16 + (size_t)tok * n_used * hidden_size;
                        const float*    w_t  = expert_weights + (size_t)tok * n_used;
                        uint16_t*       a_t  = acc16 + (size_t)tok * hidden_size;
                        float sum = 0.0f;
                        for (int i = 0; i < n_used; i++) {
                            float val = static_cast<float>(
                                sycl::bit_cast<bfloat16>(bd_t[i * hidden_size + j]));
                            sum += w_t[i] * val;
                        }
                        float prev = static_cast<float>(sycl::bit_cast<bfloat16>(a_t[j]));
                        a_t[j] = sycl::bit_cast<uint16_t>(static_cast<bfloat16>(prev + sum));
                    }
                });
        });
    }

    // 5. shared expert (Q8_0), scaled-accumulated into accum_bf16.
    rc = laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in_decode_order_m(
        gate_shexp_q8_scales, gate_shexp_q8_values,
        up_shexp_q8_scales, up_shexp_q8_values,
        input_bf16, d_sh_act, gate_inp_shexp, d_sh_scal,
        shared_intermediate, hidden_size, m);
    if (rc != 0) return rc;
    rc = laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16_decode_order_m(
        down_shexp_q8_scales, down_shexp_q8_values,
        d_sh_act, accum_bf16, d_sh_scal,
        hidden_size, shared_intermediate, m);
    if (rc != 0) return rc;
    return 0;
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH] moe_fused_decode_order_m sycl::exception: %s\n", e.what());
    return -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH] moe_fused_decode_order_m std::exception: %s\n", e.what());
    return -1;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH] moe_fused_decode_order_m unknown exception\n");
    return -1;
  }
}

// ---------------------------------------------------------------------------
// Argmax (f32): GPU-resident argmax over an n-element vector.
// Used for the decode-tail sampling path to avoid a 993 KB logits D->H plus a
// CPU scan per token. Optional eos-mask lets callers (thinking-mode prompts)
// suppress EOS before the reduction without a second kernel.
//
// Single workgroup (256 threads) + SLM tree reduction is sufficient for
// n ~= 250k. Tie-break matches the CPU argmax in generate.rs: on equal
// values, the thread with the lower global index wins (first-occurrence
// semantics).
// ---------------------------------------------------------------------------

// Phase 1 kernel names must be at namespace scope so SYCL can forward-
// declare them for kernel registration.
namespace laiath_argmax_kernels {
    class argmax_f32_phase1;
    class argmax_f32_m_phase1;
    class logprobs_topk_rows_kernel;
    class topk_rows_k16_phase1;
    class topk_rows_k16_phase2;
}

// Two-phase parallel argmax: phase 1 dispatches N_WG workgroups each handling
// a chunk of the vector, emitting (val, idx) partials into scratch; phase 2
// runs a single workgroup over N_WG partials for the final reduce. This
// parallelizes the scan across BMG's XVE threads (vs the original single-WG
// kernel which serialized 256 K elements through one WG / 8 XVE threads).
//
// Tie-break is preserved: `(ov > mv) || (ov == mv && oi < mi)` — lower index
// wins on equal value — bit-identical semantics to the single-WG kernel.
//
// Scratch is static-allocated lazily per-process; ~8 KB for N_WG=64.
extern "C" LAIATH_API
int laiath_argmax_f32(
    const float* logits, int n, int eos_id, int mask_eos, int* out_token)
{
    try {
        auto& q = get_queue();
        constexpr int WG  = 256;
        // N_WG tuned for BMG: n≈250K → 250K/256=977 elems/thread/WG in the
        // single-WG design → ~120 µs best-case memory scan + tree reduce.
        // Split into 32 WGs → 30 elems/thread/WG → ~15 µs scan + 1 µs phase 2.
        constexpr int N_WG = 32;

        // Lazy-init scratch (partial val/idx vectors).
        float* val_scratch = nullptr;
        int*   idx_scratch = nullptr;
        if (laiath_exec_tls_ctx) {
            // Multi-card (KD2b, S9): this card's own partials.
            val_scratch = static_cast<float*>(laiath_ctx_scratch("argmax_f32.val", N_WG * sizeof(float)));
            idx_scratch = static_cast<int*>(laiath_ctx_scratch("argmax_f32.idx", N_WG * sizeof(int)));
            if (!val_scratch || !idx_scratch) return -1;
        } else {
            static float* d_val  = nullptr;
            static int*   d_idx  = nullptr;
            if (!d_val) {
                d_val = sycl::malloc_device<float>(N_WG, q);
                d_idx = sycl::malloc_device<int>(N_WG, q);
            }
            val_scratch = d_val;
            idx_scratch = d_idx;
        }

        // Phase 1: N_WG workgroups, each scans its strided slice of logits
        // and emits (best_v, best_i) for that WG. Named via a distinct class
        // so the decode-boundary marker `laiath_argmax_f32` only fires on
        // phase 2 (exactly once per decode step — preserves the established
        // unitrace bucketing contract).
        {
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> s_val(WG, h);
                sycl::local_accessor<int, 1>   s_idx(WG, h);
                h.parallel_for<laiath_argmax_kernels::argmax_f32_phase1>(
                    sycl::nd_range<1>(N_WG * WG, WG),
                    [=](sycl::nd_item<1> item) {
                        const int wg  = item.get_group(0);
                        const int tid = item.get_local_id(0);
                        const int total = N_WG * WG;
                        const int gid0  = wg * WG + tid;

                        float best_v = -std::numeric_limits<float>::infinity();
                        int   best_i = 0;
                        for (int i = gid0; i < n; i += total) {
                            float v = logits[i];
                            if (mask_eos != 0 && i == eos_id) {
                                v = -std::numeric_limits<float>::infinity();
                            }
                            if (v > best_v) {
                                best_v = v;
                                best_i = i;
                            }
                        }
                        s_val[tid] = best_v;
                        s_idx[tid] = best_i;
                        sycl::group_barrier(item.get_group());

                        for (int stride = WG / 2; stride > 0; stride >>= 1) {
                            if (tid < stride) {
                                float ov = s_val[tid + stride];
                                int   oi = s_idx[tid + stride];
                                float mv = s_val[tid];
                                int   mi = s_idx[tid];
                                bool take = (ov > mv) || (ov == mv && oi < mi);
                                if (take) {
                                    s_val[tid] = ov;
                                    s_idx[tid] = oi;
                                }
                            }
                            sycl::group_barrier(item.get_group());
                        }

                        if (tid == 0) {
                            val_scratch[wg] = s_val[0];
                            idx_scratch[wg] = s_idx[0];
                        }
                    });
            });
        }

        // Phase 2: single WG over N_WG partials → final out_token[0].
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> s_val(N_WG, h);
            sycl::local_accessor<int, 1>   s_idx(N_WG, h);
            h.parallel_for(
                sycl::nd_range<1>(N_WG, N_WG),
                [=](sycl::nd_item<1> item) {
                    const int tid = item.get_local_id(0);
                    s_val[tid] = val_scratch[tid];
                    s_idx[tid] = idx_scratch[tid];
                    sycl::group_barrier(item.get_group());

                    for (int stride = N_WG / 2; stride > 0; stride >>= 1) {
                        if (tid < stride) {
                            float ov = s_val[tid + stride];
                            int   oi = s_idx[tid + stride];
                            float mv = s_val[tid];
                            int   mi = s_idx[tid];
                            bool take = (ov > mv) || (ov == mv && oi < mi);
                            if (take) {
                                s_val[tid] = ov;
                                s_idx[tid] = oi;
                            }
                        }
                        sycl::group_barrier(item.get_group());
                    }

                    if (tid == 0) {
                        out_token[0] = s_idx[0];
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] argmax_f32 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] argmax_f32 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] argmax_f32 unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Multi-row argmax over logits[m, n] row-major. One workgroup per row.
// Writes out_tokens[row] = argmax over logits[row*n .. (row+1)*n].
// Same tie-break (lower index wins) and same EOS masking as laiath_argmax_f32.
// Used by fast_batched_verify to produce M argmaxes in a single launch after
// the batched LM head GEMM.
// ---------------------------------------------------------------------------

// Multi-row argmax: two-phase design for each row. Phase 1 dispatches
// (m × N_WG) workgroups — each reduces a chunk of its row. Phase 2
// runs m workgroups (one per row) over the N_WG partials to emit each
// row's final argmax into out_tokens[row].
//
// This parallelizes across BMG's XVE threads much better than the prior
// single-WG-per-row kernel: at m=4, n=252K and WG=256 the old kernel
// used only 4 WGs (~32 XVE threads of 160), limiting row scan throughput.
// New kernel uses 4 × 32 = 128 WGs in phase 1.
// Shared body of laiath_argmax_f32_m / laiath_argmax_f32_m_sessmask. Row r
// masks `eos_id` when bit (r / rows_per_mask) of `mask_bits` is set (bit index
// clamped to 63). laiath_argmax_f32_m passes (mask_eos ? ~0 : 0, 1), which is
// the old per-call flag exactly; every other line is the old kernel unchanged.
static int argmax_f32_m_impl(
    const float* logits, int n, int eos_id, unsigned long long mask_bits, int rows_per_mask,
    int* out_tokens, int m)
{
    try {
        if (m <= 0) return 0;
        auto& q = get_queue();
        constexpr int WG   = 256;
        constexpr int N_WG = 32;   // workgroups per row (phase 1)

        // Lazy-grown scratch: [M_alloc_cap, N_WG] partials.
        float* val_scratch = nullptr;
        int*   idx_scratch = nullptr;
        if (laiath_exec_tls_ctx) {
            // Multi-card (KD2b, S9): this card's own grow-only partials.
            val_scratch = static_cast<float*>(
                laiath_ctx_scratch("argmax_f32_m.val", static_cast<size_t>(m) * N_WG * sizeof(float)));
            idx_scratch = static_cast<int*>(
                laiath_ctx_scratch("argmax_f32_m.idx", static_cast<size_t>(m) * N_WG * sizeof(int)));
            if (!val_scratch || !idx_scratch) return -1;
        } else {
            static float* d_val = nullptr;
            static int*   d_idx = nullptr;
            static int    alloc_cap = 0;
            if (alloc_cap < m) {
                if (d_val) sycl::free(d_val, q);
                if (d_idx) sycl::free(d_idx, q);
                d_val = sycl::malloc_device<float>(static_cast<size_t>(m) * N_WG, q);
                d_idx = sycl::malloc_device<int>(static_cast<size_t>(m) * N_WG, q);
                alloc_cap = m;
            }
            val_scratch = d_val;
            idx_scratch = d_idx;
        }

        // Phase 1: (m × N_WG) workgroups. WG (row, chunk) emits partial.
        // Distinct class so only phase 2 carries the argmax_f32_m marker.
        {
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> s_val(WG, h);
                sycl::local_accessor<int, 1>   s_idx(WG, h);
                h.parallel_for<laiath_argmax_kernels::argmax_f32_m_phase1>(
                    sycl::nd_range<1>(static_cast<size_t>(m) * N_WG * WG, WG),
                    [=](sycl::nd_item<1> item) {
                        const int gwg = item.get_group(0);
                        const int row = gwg / N_WG;
                        const int ch  = gwg % N_WG;
                        const int tid = item.get_local_id(0);
                        const int total = N_WG * WG;
                        const int gid0  = ch * WG + tid;

                        const float* row_logits = logits + static_cast<size_t>(row) * n;
                        int mbit = row / rows_per_mask;
                        if (mbit > 63) mbit = 63;
                        const bool mask_eos = ((mask_bits >> mbit) & 1ull) != 0;

                        float best_v = -std::numeric_limits<float>::infinity();
                        int   best_i = 0;
                        for (int i = gid0; i < n; i += total) {
                            float v = row_logits[i];
                            if (mask_eos && i == eos_id) {
                                v = -std::numeric_limits<float>::infinity();
                            }
                            if (v > best_v) {
                                best_v = v;
                                best_i = i;
                            }
                        }
                        s_val[tid] = best_v;
                        s_idx[tid] = best_i;
                        sycl::group_barrier(item.get_group());

                        for (int stride = WG / 2; stride > 0; stride >>= 1) {
                            if (tid < stride) {
                                float ov = s_val[tid + stride];
                                int   oi = s_idx[tid + stride];
                                float mv = s_val[tid];
                                int   mi = s_idx[tid];
                                bool take = (ov > mv) || (ov == mv && oi < mi);
                                if (take) {
                                    s_val[tid] = ov;
                                    s_idx[tid] = oi;
                                }
                            }
                            sycl::group_barrier(item.get_group());
                        }

                        if (tid == 0) {
                            val_scratch[row * N_WG + ch] = s_val[0];
                            idx_scratch[row * N_WG + ch] = s_idx[0];
                        }
                    });
            });
        }

        // Phase 2: m workgroups, each reduces N_WG partials → out_tokens[row].
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> s_val(N_WG, h);
            sycl::local_accessor<int, 1>   s_idx(N_WG, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(m) * N_WG, N_WG),
                [=](sycl::nd_item<1> item) {
                    const int row = item.get_group(0);
                    const int tid = item.get_local_id(0);
                    s_val[tid] = val_scratch[row * N_WG + tid];
                    s_idx[tid] = idx_scratch[row * N_WG + tid];
                    sycl::group_barrier(item.get_group());

                    for (int stride = N_WG / 2; stride > 0; stride >>= 1) {
                        if (tid < stride) {
                            float ov = s_val[tid + stride];
                            int   oi = s_idx[tid + stride];
                            float mv = s_val[tid];
                            int   mi = s_idx[tid];
                            bool take = (ov > mv) || (ov == mv && oi < mi);
                            if (take) {
                                s_val[tid] = ov;
                                s_idx[tid] = oi;
                            }
                        }
                        sycl::group_barrier(item.get_group());
                    }

                    if (tid == 0) {
                        out_tokens[row] = s_idx[0];
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] argmax_f32_m error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] argmax_f32_m error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] argmax_f32_m unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_argmax_f32_m(
    const float* logits, int n, int eos_id, int mask_eos, int* out_tokens, int m)
{
    return argmax_f32_m_impl(logits, n, eos_id, mask_eos != 0 ? ~0ull : 0ull, 1, out_tokens, m);
}

// Multi-row argmax over the pooled rows of n_sessions co-batched sessions in
// ONE call (S3 KD fused N x M verify; was one laiath_argmax_f32_m call per
// session). Row r belongs to session r / rows_per_sess; that session's EOS is
// masked when bit (r / rows_per_sess) of `mask_bits` is set (sessions >= 64
// share bit 63). Per-row result == laiath_argmax_f32_m on that row.
extern "C" LAIATH_API
int laiath_argmax_f32_m_sessmask(
    const float* logits, int n, int eos_id, unsigned long long mask_bits, int rows_per_sess,
    int* out_tokens, int m)
{
    if (rows_per_sess <= 0) return -4;
    return argmax_f32_m_impl(logits, n, eos_id, mask_bits, rows_per_sess, out_tokens, m);
}

// ---------------------------------------------------------------------------
// Streaming logprobs / top_logprobs (issue #512, Option C).
//
// For each row of logits[m, n] (row-major), compute:
//   - out_logsumexp[row]            = log(sum_j exp(logit_j - max)) + max
//     (the full-vocab log-sum-exp normalizer — host derives any token's
//      logprob as `logit - logsumexp`).
//   - out_topk_ids[row*k + j]       = id of the j-th largest logit (j<k)
//   - out_topk_logits[row*k + j]    = the corresponding logit value
// sorted descending; ties broken by lower index (matches argmax semantics).
//
// One workgroup (WG=256) per row. Phase A: strided local max + SLM reduction
// → full-vocab row max (identical tie-break to laiath_argmax_f32_m). Phase B:
// each thread re-strides accumulating a numerically-stable partial sum
// `sum += exp(logit - max)` AND maintains a local top-K candidate set; thread 0
// then SLM-reduces the K*WG candidates → row top-K and the partial sums →
// logsumexp.
//
// CRITICAL: cross-lane reduction is done via SLM + thread-0 sequential reduce
// (NOT sycl::group_broadcast — that broadcasts FROM one lane TO all and is
// undefined for per-lane src_id; see kernel-opt-verify-draft argmax-bug.md).
//
// Copies back only m*(1 + 2k) small entries (no 993 KB full-logits D->H).
//
// MAX_K bounds the SLM top-K scratch; the API caps top_logprobs at 20.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_logprobs_topk_rows(
    const float* logits, int n, int eos_id, int mask_eos, int k,
    float* out_logsumexp /* [m] */,
    int* out_topk_ids /* [m*k] */,
    float* out_topk_logits /* [m*k] */,
    int m)
{
    try {
        if (m <= 0 || k <= 0) return 0;
        constexpr int WG    = 256;
        constexpr int MAX_K = 20;
        if (k > MAX_K) return -2;
        auto& q = get_queue();

        const int kk = k;
        const int eos = eos_id;
        const int meos = mask_eos;
        const int nn = n;

        q.submit([&](sycl::handler& h) {
            // Per-thread top-K candidates (val,idx), then thread-0 reduction.
            sycl::local_accessor<float, 1> s_val(WG * MAX_K, h);
            sycl::local_accessor<int, 1>   s_idx(WG * MAX_K, h);
            // Per-thread row max + partial exp-sum, for SLM reduction.
            sycl::local_accessor<float, 1> s_max(WG, h);
            sycl::local_accessor<float, 1> s_sum(WG, h);
            // Per-lane running best for the k-way merge's tree reduction.
            sycl::local_accessor<float, 1> r_val(WG, h);
            sycl::local_accessor<int, 1>   r_idx(WG, h);
            h.parallel_for<laiath_argmax_kernels::logprobs_topk_rows_kernel>(
                sycl::nd_range<1>(static_cast<size_t>(m) * WG, WG),
                [=](sycl::nd_item<1> item) {
                    const int row = item.get_group(0);
                    const int tid = item.get_local_id(0);
                    const float* row_logits = logits + static_cast<size_t>(row) * nn;
                    const float NEG_INF = -std::numeric_limits<float>::infinity();

                    // -- Phase A: local max over strided slice --
                    float local_max = NEG_INF;
                    for (int i = tid; i < nn; i += WG) {
                        float v = row_logits[i];
                        if (meos != 0 && i == eos) v = NEG_INF;
                        if (v > local_max) local_max = v;
                    }
                    s_max[tid] = local_max;
                    sycl::group_barrier(item.get_group());

                    // Thread-0 reduces WG partial maxes → row max (broadcast via SLM).
                    if (tid == 0) {
                        float mx = s_max[0];
                        for (int s = 1; s < WG; s++) {
                            if (s_max[s] > mx) mx = s_max[s];
                        }
                        s_max[0] = mx;
                    }
                    sycl::group_barrier(item.get_group());
                    const float row_max = s_max[0];

                    // -- Phase B: partial exp-sum + local top-K --
                    float local_sum = 0.0f;
                    float cand_v[MAX_K];
                    int   cand_i[MAX_K];
                    // Initialize ALL MAX_K slots (not just kk) so the unused
                    // tail written to SLM below is a filtered sentinel (-1),
                    // never uninitialized garbage scanned by the thread-0 merge.
                    for (int j = 0; j < MAX_K; j++) { cand_v[j] = NEG_INF; cand_i[j] = -1; }

                    for (int i = tid; i < nn; i += WG) {
                        float v = row_logits[i];
                        if (meos != 0 && i == eos) v = NEG_INF;
                        if (v != NEG_INF) local_sum += sycl::exp(v - row_max);
                        // Insert (v,i) into the descending top-K list; ties broken
                        // by lower index (matches argmax tie-break).
                        if (v > cand_v[kk - 1] ||
                            (v == cand_v[kk - 1] && i < cand_i[kk - 1])) {
                            int p = kk - 1;
                            while (p > 0 &&
                                   (v > cand_v[p - 1] ||
                                    (v == cand_v[p - 1] && i < cand_i[p - 1]))) {
                                cand_v[p] = cand_v[p - 1];
                                cand_i[p] = cand_i[p - 1];
                                p--;
                            }
                            cand_v[p] = v;
                            cand_i[p] = i;
                        }
                    }
                    s_sum[tid] = local_sum;
                    for (int j = 0; j < MAX_K; j++) {
                        s_val[tid * MAX_K + j] = cand_v[j];
                        s_idx[tid * MAX_K + j] = cand_i[j];
                    }
                    sycl::group_barrier(item.get_group());

                    // Thread 0 reduces the exp-sums → logsumexp. Kept serial
                    // (256 adds): reassociating this float sum would change
                    // out_logsumexp's bits for the four production decode
                    // paths that consume it.
                    if (tid == 0) {
                        float total = 0.0f;
                        for (int s = 0; s < WG; s++) total += s_sum[s];
                        out_logsumexp[row] = row_max + sycl::log(total);
                    }

                    // k passes over the WG*kk candidate SLM buffer. Each pass
                    // picks the global best candidate that ranks strictly
                    // below the previous pick in (val desc, idx asc) order —
                    // no per-thread cursor array (keeps private memory small).
                    //
                    // The pass is a full-workgroup reduction, not a single-lane
                    // scan: each lane reduces only its OWN kk slots, then a
                    // log2(WG) SLM tree combines the 256 lane-bests. This is
                    // bit-identical to a serial scan, not merely equivalent —
                    // every candidate index in the buffer is distinct (each
                    // lane scans the disjoint stride `i = tid; i < nn; i += WG`),
                    // so (val desc, idx asc) is a strict total order with no
                    // ties, and max under a total order is associative and
                    // commutative. Slots [kk, MAX_K) are always the (NEG_INF,-1)
                    // sentinel, so restricting the lane scan to [0, kk) drops no
                    // candidate.
                    {
                        float prev_v = std::numeric_limits<float>::infinity();
                        int   prev_i = -1;       // -1 => no lower bound yet
                        for (int j = 0; j < kk; j++) {
                            float best_v = NEG_INF;
                            int   best_i = -1;
                            const int base = tid * MAX_K;
                            for (int c = base; c < base + kk; c++) {
                                int   ci = s_idx[c];
                                if (ci < 0) continue;
                                float cv = s_val[c];
                                // Must rank strictly below the previous pick.
                                bool below_prev = (prev_i < 0) ||
                                    (cv < prev_v) ||
                                    (cv == prev_v && ci > prev_i);
                                if (!below_prev) continue;
                                if (cv > best_v || (cv == best_v && ci < best_i)) {
                                    best_v = cv; best_i = ci;
                                }
                            }
                            // Barrier before the write, not after the read: the
                            // previous pass's broadcast read of r_*[0] must
                            // complete before any lane overwrites r_*[tid].
                            // `j` and the `break` below are workgroup-uniform,
                            // so every lane reaches every barrier.
                            sycl::group_barrier(item.get_group());
                            r_val[tid] = best_v;
                            r_idx[tid] = best_i;
                            sycl::group_barrier(item.get_group());
                            for (int s = WG / 2; s > 0; s >>= 1) {
                                if (tid < s) {
                                    const int   oi = r_idx[tid + s];
                                    const float ov = r_val[tid + s];
                                    if (oi >= 0 &&
                                        (r_idx[tid] < 0 || ov > r_val[tid] ||
                                         (ov == r_val[tid] && oi < r_idx[tid]))) {
                                        r_val[tid] = ov;
                                        r_idx[tid] = oi;
                                    }
                                }
                                sycl::group_barrier(item.get_group());
                            }
                            best_v = r_val[0];
                            best_i = r_idx[0];
                            if (tid == 0) {
                                out_topk_ids[row * kk + j]    = best_i;
                                out_topk_logits[row * kk + j] = best_v;
                            }
                            prev_v = best_v;
                            prev_i = best_i;
                            if (best_i < 0) break;
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] logprobs_topk_rows error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] logprobs_topk_rows error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] logprobs_topk_rows unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Top-16 ids + logits per row, no log-sum-exp (S1/perf t267, DFlash2 draft
// selector). laiath_logprobs_topk_rows runs ONE work-group per row (7 WGs for
// the DFlash2 draft's 7 rows over the full vocab), keeps a private top-K list
// with a dynamically indexed insertion (private memory), and also computes the
// log-sum-exp the DFlash2 draft never reads: ~1.6 ms per round.
//
// Result contract: out_ids / out_logits are BIT-IDENTICAL to
// laiath_logprobs_topk_rows(..., mask_eos = 0, k = 16) on the same row: the
// top-16 under the strict total order (value desc, index asc) is unique, both
// kernels exclude exactly the same elements (NaN and -inf are never inserted
// by either: every comparison against them is false), output values are the
// element's own bits, and a row with fewer than 16 eligible elements gets
// (-1, -inf) in the first empty slot with later slots left unwritten, exactly
// as the old kernel's `break`. -0.0 and +0.0 compare equal in the old kernel
// (ties then by index); topk16_key maps -0.0 to +0.0 so the key order agrees.
//
// Phase 1: grid (m * NCH) WGs of 256 lanes; WG (row, chunk) scans a
//   contiguous 1/NCH of the row, each lane keeps a sorted register top-16
//   (fully unrolled compare/shift, no private memory), then 16
//   reduce_over_group(max) passes emit the chunk's top-16 (key, value) to
//   scratch, the winning lane (unique key) writing and popping its head.
// Phase 2: grid m WGs of NCH*16 lanes (one candidate per lane); 16
//   reduce_over_group(max) passes emit the row's top-16.
// Race surface: phase-1 scratch slots of one WG are written by one lane per
//   pass (unique key) or by lane 0 (empty fill); phase 2 reads them after the
//   in-order launch boundary. No atomics; the passes are group-uniform loops
//   (best is the group reduction result), so every lane reaches every
//   collective.
// ---------------------------------------------------------------------------
namespace {
constexpr int TOPK16_K   = 16;
constexpr int TOPK16_NCH = 32;    // chunks per row (phase 1 WGs per row)
constexpr int TOPK16_WG  = 256;

inline uint64_t topk16_key(float v, int i) {
    uint32_t u = sycl::bit_cast<uint32_t>(v);
    if (u == 0x80000000u) u = 0u;                       // -0.0 == +0.0
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);     // order-preserving map
    return (static_cast<uint64_t>(u) << 32) |
           static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(i));
}
}  // namespace

extern "C" LAIATH_API
int laiath_topk_rows_k16(
    const float* logits, int n, int k,
    int* out_topk_ids /* [m*16] */,
    float* out_topk_logits /* [m*16] */,
    int m)
{
    try {
        if (m <= 0) return 0;
        if (k != TOPK16_K || n <= 0) return 1;
        auto& q = get_queue();
        constexpr int K = TOPK16_K, NCH = TOPK16_NCH, WG = TOPK16_WG;

        static uint64_t* d_key = nullptr;
        static float*    d_val = nullptr;
        static int       cap   = 0;
        if (cap < m) {
            q.wait();   // earlier launches may still read the old scratch
            if (d_key) sycl::free(d_key, q);
            if (d_val) sycl::free(d_val, q);
            d_key = nullptr; d_val = nullptr; cap = 0;   // never leave a freed pointer behind
            d_key = sycl::malloc_device<uint64_t>(static_cast<size_t>(m) * NCH * K, q);
            d_val = sycl::malloc_device<float>(static_cast<size_t>(m) * NCH * K, q);
            if (!d_key || !d_val) {   // free the half that succeeded (no leak, next call retries)
                if (d_key) sycl::free(d_key, q);
                if (d_val) sycl::free(d_val, q);
                d_key = nullptr; d_val = nullptr;
                return -4;
            }
            cap = m;
        }
        uint64_t* sk_all = d_key;
        float*    sv_all = d_val;
        const int nn = n;
        // q4m_dec D (12-22): on a dGPU, m * 32 phase-1 WGs of 256 lanes overflow one wave once m >= 5 on B70 (128
        // co-resident WGs = max_compute_units / 2): measured m=4 88 us -> m=5 156 us (2 waves). Shrink the chunk
        // count so phase 1 stays one wave (fewer, longer chunks). The output is unchanged bit for bit: the top-16
        // under the strict (value desc, index asc) order is unique for any chunking. iGPU keeps NCH = 32.
        static const int wg_slots = [&] {
            if (laiath_gpu_is_integrated() != 0) return 0;
            return (int)q.get_device().get_info<sycl::info::device::max_compute_units>() / 2;
        }();
        const int nch = (wg_slots > 0 && m * NCH > wg_slots) ? std::max(1, wg_slots / m) : NCH;
        const int clen = (n + nch - 1) / nch;

        q.submit([&](sycl::handler& h) {
            h.parallel_for<laiath_argmax_kernels::topk_rows_k16_phase1>(
                sycl::nd_range<1>(static_cast<size_t>(m) * nch * WG, WG),
                [=](sycl::nd_item<1> item) {
                    const int gwg = item.get_group(0);
                    const int row = gwg / nch;
                    const int ch  = gwg % nch;
                    const int tid = item.get_local_id(0);
                    const float* rl = logits + static_cast<size_t>(row) * nn;
                    const int c0 = ch * clen;
                    const int c1 = (c0 + clen < nn) ? (c0 + clen) : nn;

                    uint64_t lk[K];
                    float    lv[K];
                    #pragma unroll
                    for (int j = 0; j < K; j++) { lk[j] = 0; lv[j] = 0.0f; }

                    for (int i = c0 + tid; i < c1; i += WG) {
                        const float v = rl[i];
                        // NaN and -inf are never candidates (old kernel: never inserted).
                        if (!(v > -std::numeric_limits<float>::infinity())) continue;
                        const uint64_t key = topk16_key(v, i);
                        if (key > lk[K - 1]) {
                            #pragma unroll
                            for (int j = K - 1; j >= 1; j--) {
                                if (key > lk[j - 1]) { lk[j] = lk[j - 1]; lv[j] = lv[j - 1]; }
                                else if (key > lk[j]) { lk[j] = key; lv[j] = v; }
                            }
                            if (key > lk[0]) { lk[0] = key; lv[0] = v; }
                        }
                    }

                    uint64_t* sk = sk_all + static_cast<size_t>(gwg) * K;
                    float*    sv = sv_all + static_cast<size_t>(gwg) * K;
                    for (int j = 0; j < K; j++) {
                        const uint64_t best = sycl::reduce_over_group(
                            item.get_group(), lk[0], sycl::maximum<uint64_t>());
                        if (best == 0) {   // group-uniform
                            if (tid == 0) for (int jj = j; jj < K; jj++) sk[jj] = 0;
                            break;
                        }
                        if (lk[0] == best) {   // exactly one lane (keys are unique)
                            sk[j] = best;
                            sv[j] = lv[0];
                            #pragma unroll
                            for (int t = 0; t < K - 1; t++) { lk[t] = lk[t + 1]; lv[t] = lv[t + 1]; }
                            lk[K - 1] = 0;
                        }
                    }
                });
        });

        q.submit([&](sycl::handler& h) {
            h.parallel_for<laiath_argmax_kernels::topk_rows_k16_phase2>(
                sycl::nd_range<1>(static_cast<size_t>(m) * nch * K, nch * K),
                [=](sycl::nd_item<1> item) {
                    const int row = item.get_group(0);
                    const int tid = item.get_local_id(0);
                    const size_t slot = static_cast<size_t>(row) * nch * K + tid;
                    uint64_t key = sk_all[slot];
                    const float val = (key != 0) ? sv_all[slot] : 0.0f;
                    for (int j = 0; j < K; j++) {
                        const uint64_t best = sycl::reduce_over_group(
                            item.get_group(), key, sycl::maximum<uint64_t>());
                        if (best == 0) {   // group-uniform: old kernel's (-1, -inf) + break
                            if (tid == 0) {
                                out_topk_ids[row * K + j]    = -1;
                                out_topk_logits[row * K + j] = -std::numeric_limits<float>::infinity();
                            }
                            break;
                        }
                        if (key == best) {
                            out_topk_ids[row * K + j] =
                                static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(best));
                            out_topk_logits[row * K + j] = val;
                            key = 0;
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] topk_rows_k16 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] topk_rows_k16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] topk_rows_k16 unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_bf16_roundtrip(float* buf, int n)
{
    try {
        auto& q = get_queue();
        constexpr int block = 256;
        int grid = (n + block - 1) / block * block;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) { kernel_bf16_roundtrip(buf, n, item); });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] bf16_roundtrip error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] bf16_roundtrip error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] bf16_roundtrip unknown foreign exception\n");
        return -3;
    }
}

// Fused MoE: all 8 experts + shared expert in ONE FFI call.
// Eliminates ~45 Rust↔C FFI round-trips per layer.
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_moe_fused_int4(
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
    int down_dtype,              // GGML dtype for down_exps (2=Q4_0, 12=Q4_K, 13=Q5_K, 14=Q6_K)
    int shexp_dtype,             // GGML dtype for gate/up_shexp (2=Q4_0, 8=Q8_0, 12=Q4_K, 14=Q6_K)
    int gate_up_dtype,           // GGML dtype for gate/up_exps (2=Q4_0, 12=Q4_K). 0 = default Q4_K.
    // down_shexp's OWN dtype — independent of shexp_dtype. Qwen3.6-pruned-v2
    // requantizes down_shexp to Q6_K (14) while gate/up_shexp stay Q4_K (12);
    // reusing shexp_dtype for down there reinterprets Q6_K super-blocks (210
    // bytes) as Q4_K ones (144 bytes) -> silent numerical garbage (not a
    // crash, since both AOS and SOA buffers are correctly sized/allocated —
    // just the WRONG dequant format applied to valid bytes).
    int down_shexp_dtype,
    // Optional shared-expert SOA pairs. When shexp_dtype==2 (Q4_0) and these
    // are non-null, the ESIMD SOA kernel is used instead of the AOS kernel
    // (~77% vs ~24% of PTL peak BW on [512,2048]/[2048,512]).
    const void* gate_shexp_sc,   const void* gate_shexp_qs,
    const void* up_shexp_sc,     const void* up_shexp_qs,
    const void* down_shexp_sc,   const void* down_shexp_qs,
    // Optional routed-expert SOA triples. When gate_up_dtype==2 / down_dtype==2
    // (Q4_0) and these are non-null, the batched SOA kernels replace the AOS
    // batched kernels (~2x BW on per-expert [512,2048] and [2048,512] shapes).
    const void* gate_exps_sc,    const void* gate_exps_qs,
    const void* up_exps_sc,      const void* up_exps_qs,
    const void* down_exps_sc,    const void* down_exps_qs,
    // Optional bf16 activation I/O. When non-null, the Q4_0 SOA batched kernels
    // use bf16 input (from scratch2_bf16) and bf16 output (to batch_act_bf16 /
    // batch_down_bf16). Halves activation bandwidth on the MoE decode hot path.
    const uint16_t* input_bf16,
    uint16_t* accum_bf16,
    // Optional Q4_K SOA pointers for gate/up experts. When all 8 are non-null
    // AND gate_up_dtype == 12 (Q4_K), the SOA fused bf16in kernel
    // (`laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in`) replaces the
    // AOS batched kernel — aligned block_load vs 144-byte AOS stride.
    const void* gate_exps_q4k_d,     const void* gate_exps_q4k_dmin,
    const void* gate_exps_q4k_scales,const void* gate_exps_q4k_qs,
    const void* up_exps_q4k_d,       const void* up_exps_q4k_dmin,
    const void* up_exps_q4k_scales,  const void* up_exps_q4k_qs,
    // Optional Q5_K SOA pointers for gate/up experts. Non-null when
    // gate_up_dtype == 13 (Q5_K). 5-view per tensor: (d, dmin, scales, qh, qs).
    const void* gate_exps_q5k_d,     const void* gate_exps_q5k_dmin,
    const void* gate_exps_q5k_scales,const void* gate_exps_q5k_qh,
    const void* gate_exps_q5k_qs,
    const void* up_exps_q5k_d,       const void* up_exps_q5k_dmin,
    const void* up_exps_q5k_scales,  const void* up_exps_q5k_qh,
    const void* up_exps_q5k_qs,
    // Optional shexp Q8_0 SOA pointers (2-view: scales + values, for gate/up/down = 6).
    // Non-null when shexp_dtype==8 and KQuantSoa::Q8_0 is populated.
    const void* gate_shexp_q8_scales, const void* gate_shexp_q8_values,
    const void* up_shexp_q8_scales,   const void* up_shexp_q8_values,
    const void* down_shexp_q8_scales, const void* down_shexp_q8_values,
    // Optional shexp Q6_K SOA pointers (4-view: ql/qh/scales/d, for gate/up/down = 12).
    // Non-null when shexp_dtype==14 and KQuantSoa::Q6K is populated.
    const void* gate_shexp_q6k_ql,    const void* gate_shexp_q6k_qh,
    const void* gate_shexp_q6k_scales,const void* gate_shexp_q6k_d,
    const void* up_shexp_q6k_ql,      const void* up_shexp_q6k_qh,
    const void* up_shexp_q6k_scales,  const void* up_shexp_q6k_d,
    const void* down_shexp_q6k_ql,    const void* down_shexp_q6k_qh,
    const void* down_shexp_q6k_scales,const void* down_shexp_q6k_d,
    // Optional Q4_K SOA pointers for routed down experts. When all 4 are non-null
    // AND down_dtype==12, the SOA batched kernel replaces the AOS batched kernel.
    const void* down_exps_q4k_d,      const void* down_exps_q4k_dmin,
    const void* down_exps_q4k_scales, const void* down_exps_q4k_qs,
    // Optional Q6_K SOA pointers for routed down experts. When all 4 are non-null
    // AND down_dtype==14, the SOA batched kernel replaces the AOS batched kernel.
    const void* down_exps_q6k_ql,     const void* down_exps_q6k_qh,
    const void* down_exps_q6k_scales, const void* down_exps_q6k_d,
    // Optional Q8_0 SOA pointers for routed down experts (2-view: scales+values).
    // Non-null when down_dtype==8 AND the loader populated Q8_0 SOA; routes
    // the Q8_0-down branch through the batched-perbatch SOA kernel instead of
    // the per-expert AOS loop.
    const void* down_exps_q8_0_scales, const void* down_exps_q8_0_values,
    // Optional Q5_K SOA pointers for routed down experts (5-view:
    // d, dmin, scales, qh, qs). Non-null when down_dtype==13 AND the loader
    // populated Q5_K SOA (UD-Q4_K_M case). Required when the AOS arena has
    // been dropped at dedup time — otherwise `down_exps` is dangling.
    const void* down_exps_q5k_d,      const void* down_exps_q5k_dmin,
    const void* down_exps_q5k_scales, const void* down_exps_q5k_qh,
    const void* down_exps_q5k_qs,
    // When nonzero, skip ALL shared-expert computation (gate/up/down/dot_sigmoid/
    // scaled_add). The caller handles shexp externally via multi-M _m kernels.
    // The routed-expert pipeline (gate/up→SwiGLU→down→weighted_accum) still runs.
    int skip_shexp,
    // Optional Q4_K SOA pointers for the shared-expert trio (4-view each:
    // d, dmin, scales, qs). Non-null when shexp_dtype==12 (Q4_K). Required
    // because the K-quant shexp AOS handle is freed at load time (kq_arena
    // drop) — the Q4_K shexp branch reads these retained SOA planes instead.
    const void* gate_shexp_q4k_d,     const void* gate_shexp_q4k_dmin,
    const void* gate_shexp_q4k_scales,const void* gate_shexp_q4k_qs,
    const void* up_shexp_q4k_d,        const void* up_shexp_q4k_dmin,
    const void* up_shexp_q4k_scales,   const void* up_shexp_q4k_qs,
    const void* down_shexp_q4k_d,      const void* down_shexp_q4k_dmin,
    const void* down_shexp_q4k_scales, const void* down_shexp_q4k_qs)
{
  try {
    auto& q = get_queue();
    const bool use_bf16 = (input_bf16 != nullptr && accum_bf16 != nullptr);

    // Zero accumulators. f32 accum is always zeroed because the shared expert
    // writes to it even in bf16 mode (shared expert stays f32).
    q.memset(accum, 0, hidden_size * sizeof(float));
    if (use_bf16) {
        q.memset(accum_bf16, 0, hidden_size * sizeof(uint16_t));
    }

    // Batched scratch buffers (allocated once, cached as static)
    LAIATH_EXEC_CTX_GUARD("element_wise_int4.cpp:batch_act");  // KD2b: process-static device scratch, not per-card
    static float* batch_act = nullptr;
    static float* batch_down = nullptr;
    static uint16_t* batch_act_bf16 = nullptr;
    static uint16_t* batch_down_bf16 = nullptr;
    // Shared expert bf16 scratch (gate, up, act — small, shared_intermediate=512)
    LAIATH_EXEC_CTX_GUARD("element_wise_int4.cpp:shexp_sg_bf16");  // KD2b: process-static device scratch, not per-card
    static uint16_t* shexp_sg_bf16 = nullptr;
    static uint16_t* shexp_su_bf16 = nullptr;
    static uint16_t* shexp_sa_bf16 = nullptr;
    // Single-element index buffer for shared-expert batched kernel (always [0]).
    LAIATH_EXEC_CTX_GUARD("element_wise_int4.cpp:shexp_idx");  // KD2b: process-static device scratch, not per-card
    static int* shexp_idx = nullptr;
    static int batch_alloc_n = 0;

    if (batch_alloc_n < n_used) {
        if (batch_act) { sycl::free(batch_act, q); sycl::free(batch_down, q); }
        if (batch_act_bf16) { sycl::free(batch_act_bf16, q); sycl::free(batch_down_bf16, q); }
        batch_act  = sycl::malloc_shared<float>(n_used * intermediate, q);
        batch_down = sycl::malloc_shared<float>(n_used * hidden_size, q);
        batch_act_bf16  = sycl::malloc_shared<uint16_t>(n_used * intermediate, q);
        batch_down_bf16 = sycl::malloc_shared<uint16_t>(n_used * hidden_size, q);
        batch_alloc_n = n_used;
    }
    if (!shexp_sg_bf16 && use_bf16) {
        shexp_sg_bf16 = sycl::malloc_shared<uint16_t>(shared_intermediate, q);
        shexp_su_bf16 = sycl::malloc_shared<uint16_t>(shared_intermediate, q);
        shexp_sa_bf16 = sycl::malloc_shared<uint16_t>(shared_intermediate, q);
    }
    if (!shexp_idx) {
        shexp_idx = sycl::malloc_shared<int>(1, q);
        shexp_idx[0] = 0;
    }

    // === PARALLEL EXECUTION: selected experts on Queue A, shared expert on Queue B ===
    // Track whether the routed-expert pipeline used bf16 intermediates.
    // When gate/up is Q4_K, the pipeline stays f32 throughout (gate_up→act→down),
    // so the weighted-accumulate must also read from the f32 batch_down buffer.
    // Only Q4_0 SOA + bf16 writes batch_act_bf16/batch_down_bf16.
    bool routed_used_bf16 = false;
    if (gate_up_dtype == 2) {
        const bool have_gu_soa = gate_exps_sc && gate_exps_qs &&
                                 up_exps_sc  && up_exps_qs;
        if (have_gu_soa && use_bf16) {
            laiath_esimd_moe_gate_up_swiglu_q4_0_soa_batched_bf16(
                gate_exps_sc, gate_exps_qs, up_exps_sc, up_exps_qs,
                expert_indices, input_bf16, batch_act_bf16,
                intermediate, hidden_size, n_used);
            routed_used_bf16 = true;
        } else if (have_gu_soa) {
            laiath_esimd_moe_gate_up_swiglu_q4_0_soa_batched(
                gate_exps_sc, gate_exps_qs, up_exps_sc, up_exps_qs,
                expert_indices, input, batch_act,
                intermediate, hidden_size, n_used);
        } else {
            laiath_esimd_moe_gate_up_swiglu_q4_0_batched(
                gate_exps, up_exps, expert_indices,
                gate_exp_bytes, up_exp_bytes,
                input, batch_act,
                intermediate, hidden_size, n_used);
        }
    } else if (gate_up_dtype == 13) {
        // Q5_K gate/up (Q5_K_M routed experts). Prefer SOA fused bf16in; fall
        // back to f32-in when bf16 input isn't available.
        const bool have_q5k_soa = gate_exps_q5k_d && gate_exps_q5k_dmin &&
                                  gate_exps_q5k_scales && gate_exps_q5k_qh &&
                                  gate_exps_q5k_qs &&
                                  up_exps_q5k_d && up_exps_q5k_dmin &&
                                  up_exps_q5k_scales && up_exps_q5k_qh &&
                                  up_exps_q5k_qs;
        if (have_q5k_soa && use_bf16) {
            laiath_esimd_moe_gate_up_swiglu_q5_k_soa_fused_bf16in(
                gate_exps_q5k_d, gate_exps_q5k_dmin,
                gate_exps_q5k_scales, gate_exps_q5k_qh, gate_exps_q5k_qs,
                up_exps_q5k_d, up_exps_q5k_dmin,
                up_exps_q5k_scales, up_exps_q5k_qh, up_exps_q5k_qs,
                expert_indices, input_bf16, batch_act,
                intermediate, hidden_size, n_used);
        } else if (have_q5k_soa) {
            laiath_esimd_moe_gate_up_swiglu_q5_k_soa_fused(
                gate_exps_q5k_d, gate_exps_q5k_dmin,
                gate_exps_q5k_scales, gate_exps_q5k_qh, gate_exps_q5k_qs,
                up_exps_q5k_d, up_exps_q5k_dmin,
                up_exps_q5k_scales, up_exps_q5k_qh, up_exps_q5k_qs,
                expert_indices, input, batch_act,
                intermediate, hidden_size, n_used);
        } else {
            // No AOS Q5_K fused variant exists; this branch should not be taken
            // in practice (loader must populate Q5_K SOA). Return -5 to signal
            // a wiring bug so the Rust side can fall back gracefully.
            std::fprintf(stderr,
                "[LAIATH] moe_fused Q5_K gate/up: SOA pointers missing\n");
            return -5;
        }
    } else {
        // Q4_K gate/up: prefer SOA fused bf16in when SOA pointers are available.
        // SOA layout enables aligned block_load<uint8_t, 128> per block (vs AOS
        // 144-byte stride). Falls back to AOS bf16in / AOS f32 when SOA is absent.
        const bool have_q4k_soa = gate_exps_q4k_d && gate_exps_q4k_dmin &&
                                  gate_exps_q4k_scales && gate_exps_q4k_qs &&
                                  up_exps_q4k_d && up_exps_q4k_dmin &&
                                  up_exps_q4k_scales && up_exps_q4k_qs;
        if (have_q4k_soa && use_bf16) {
            // K_SPLIT=2 variant when ncols >= 2048: two threads per row with
            // SLM reduction. At ncols=2048, blocks_per_row=8, each k-thread
            // processes 4 blocks — matches the per-row GEMV K_SPLIT=2 pattern.
            // Falls back to 1-thread-per-row for ncols < 2048.
            if (hidden_size >= 2048 && (hidden_size % 512) == 0) {
                laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit(
                    gate_exps_q4k_d, gate_exps_q4k_dmin,
                    gate_exps_q4k_scales, gate_exps_q4k_qs,
                    up_exps_q4k_d, up_exps_q4k_dmin,
                    up_exps_q4k_scales, up_exps_q4k_qs,
                    expert_indices, input_bf16, batch_act,
                    intermediate, hidden_size, n_used);
            } else {
                laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in(
                    gate_exps_q4k_d, gate_exps_q4k_dmin,
                    gate_exps_q4k_scales, gate_exps_q4k_qs,
                    up_exps_q4k_d, up_exps_q4k_dmin,
                    up_exps_q4k_scales, up_exps_q4k_qs,
                    expert_indices, input_bf16, batch_act,
                    intermediate, hidden_size, n_used);
            }
        } else if (have_q4k_soa) {
            laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused(
                gate_exps_q4k_d, gate_exps_q4k_dmin,
                gate_exps_q4k_scales, gate_exps_q4k_qs,
                up_exps_q4k_d, up_exps_q4k_dmin,
                up_exps_q4k_scales, up_exps_q4k_qs,
                expert_indices, input, batch_act,
                intermediate, hidden_size, n_used);
        } else if (use_bf16) {
            laiath_esimd_moe_gate_up_swiglu_q4k_batched_bf16in(
                gate_exps, up_exps, expert_indices,
                gate_exp_bytes, up_exp_bytes,
                input_bf16, batch_act,
                intermediate, hidden_size, n_used);
        } else {
            laiath_esimd_moe_gate_up_swiglu_q4k_batched(
                gate_exps, up_exps, expert_indices,
                gate_exp_bytes, up_exp_bytes,
                input, batch_act,
                intermediate, hidden_size, n_used);
        }
    }

    // down_exps dtype: 2=Q4_0, 12=Q4_K, 13=Q5_K, 14=Q6_K.
    if (down_dtype == 2) {
        const bool have_d_soa = down_exps_sc && down_exps_qs;
        if (have_d_soa && use_bf16 && routed_used_bf16) {
            laiath_esimd_dequant_matvec_q4_0_soa_batched_bf16(
                down_exps_sc, down_exps_qs, expert_indices,
                batch_act_bf16, batch_down_bf16,
                hidden_size, intermediate, n_used);
        } else if (have_d_soa) {
            laiath_esimd_dequant_matvec_q4_0_soa_batched(
                down_exps_sc, down_exps_qs, expert_indices,
                batch_act, batch_down,
                hidden_size, intermediate, n_used);
        } else {
            laiath_esimd_dequant_matvec_q4_0_batched(
                down_exps, expert_indices, down_exp_bytes,
                batch_act, batch_down,
                hidden_size, intermediate, n_used);
        }
    } else if (down_dtype == 14) {
        // Q6_K: prefer SOA batched kernel when Q6kSoaExperts pointers are available.
        // Falls back to AOS ESIMD per-batch variant.
        const bool have_q6k_down_soa = down_exps_q6k_ql && down_exps_q6k_qh &&
                                       down_exps_q6k_scales && down_exps_q6k_d;
        if (have_q6k_down_soa) {
            laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch(
                down_exps_q6k_ql, down_exps_q6k_qh,
                down_exps_q6k_scales, down_exps_q6k_d,
                expert_indices,
                batch_act, batch_down,
                hidden_size, intermediate, n_used);
        } else {
            laiath_esimd_dequant_matvec_q6_k_batched_perbatch(
                down_exps, expert_indices, down_exp_bytes,
                batch_act, batch_down,
                hidden_size, intermediate, n_used);
        }
    } else if (down_dtype == 12) {
        // Q4_K: prefer SOA batched kernel when Q4kSoaExperts pointers are available.
        // Falls back to AOS ESIMD per-batch variant.
        // MUST be the per-batch variant. The plain `laiath_dequant_matvec_q4_k_batched`
        // takes a SINGLE shared input (designed for gate/up). Using it here gives
        // every expert expert-0's activation, which was the root cause of the
        // layer-5 cosine drop on Qwen3.6 Single 9.
        const bool have_q4k_down_soa = down_exps_q4k_d && down_exps_q4k_dmin &&
                                       down_exps_q4k_scales && down_exps_q4k_qs;
        if (have_q4k_down_soa) {
            laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch(
                down_exps_q4k_d, down_exps_q4k_dmin,
                down_exps_q4k_scales, down_exps_q4k_qs,
                expert_indices,
                batch_act, batch_down,
                hidden_size, intermediate, n_used);
        } else {
            laiath_esimd_dequant_matvec_q4_k_batched_perbatch(
                down_exps, expert_indices, down_exp_bytes,
                batch_act, batch_down,
                hidden_size, intermediate, n_used);
        }
    } else if (down_dtype == 8) {
        // Q8_0 down (3 Q5_K_M layers use Q8_0 instead of Q6_K). Prefer the
        // batched-per-expert SOA kernel (single dispatch reads
        // `expert_indices` device-side — no q.wait() needed). Falls back to
        // the per-expert AOS loop when SOA pointers are absent.
        const bool have_q8_0_soa = down_exps_q8_0_scales && down_exps_q8_0_values;
        if (have_q8_0_soa) {
            int rc_q8 = laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch(
                down_exps_q8_0_scales, down_exps_q8_0_values,
                expert_indices, batch_act, batch_down,
                hidden_size, intermediate, n_used);
            if (rc_q8 != 0) return rc_q8;
        } else {
            // AOS fallback. Host-side read of expert_indices requires queue sync.
            q.wait();
            for (int e = 0; e < n_used; e++) {
                int eidx = expert_indices[e];
                const uint8_t* w = (const uint8_t*)down_exps
                                 + (size_t)eidx * (size_t)down_exp_bytes;
                const float* in_p = batch_act + (size_t)e * intermediate;
                float* out_p = batch_down + (size_t)e * hidden_size;
                int rc_q8 = laiath_esimd_dequant_matvec_q8_0(
                    w, in_p, out_p, hidden_size, intermediate);
                if (rc_q8 != 0) return rc_q8;
            }
        }
    } else {
        // Default: Q5_K path — Qwen3.5/Qwen3.6 blk.0 and UD-Q4_K_M all layers.
        // Prefer the SOA batched-per-expert kernel (new, same pattern as
        // Q4_K/Q6_K) when the 5-view SOA pointers are populated. Falls back
        // to the AOS `laiath_esimd_dequant_matvec_q5_k_batched` when SOA is
        // absent — safe only if the caller kept the K-quant AOS arena alive.
        const bool have_q5k_down_soa = down_exps_q5k_d && down_exps_q5k_dmin &&
                                       down_exps_q5k_scales &&
                                       down_exps_q5k_qh && down_exps_q5k_qs;
        if (have_q5k_down_soa) {
            laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch(
                down_exps_q5k_d, down_exps_q5k_dmin,
                down_exps_q5k_scales,
                down_exps_q5k_qh, down_exps_q5k_qs,
                expert_indices, batch_act, batch_down,
                hidden_size, intermediate, n_used);
        } else {
            laiath_esimd_dequant_matvec_q5_k_batched(
                down_exps, expert_indices, down_exp_bytes,
                batch_act, batch_down,
                hidden_size, intermediate, n_used);
        }
    }

    // Batched weighted accumulate on Queue A.
    // Q4_K gate/up→down stays f32 — batch_down_bf16 is stale. Convert f32→bf16
    // so the bf16 accumulate path reads correct data. This is the root cause of
    // the Q4_K_M repetition-collapse bug: stale batch_down_bf16 produced garbage
    // MoE output, flipping expert routing downstream.
    if (use_bf16 && !routed_used_bf16) {
        // Convert batch_down (f32) → batch_down_bf16 for the bf16 accumulate.
        auto& qq = get_queue();
        int total = n_used * hidden_size;
        constexpr int cvt_block = 256;
        int cvt_grid = (total + cvt_block - 1) / cvt_block * cvt_block;
        qq.submit([&](sycl::handler& h) {
            float* src = batch_down;
            uint16_t* dst = batch_down_bf16;
            h.parallel_for(sycl::nd_range<1>(cvt_grid, cvt_block),
                [=](sycl::nd_item<1> item) {
                    using sycl::ext::oneapi::bfloat16;
                    int i = item.get_global_id(0);
                    if (i < total) {
                        dst[i] = sycl::bit_cast<uint16_t>(static_cast<bfloat16>(src[i]));
                    }
                });
        });
    }
    {
        constexpr int block = 256;
        int grid = (hidden_size + block - 1) / block * block;
        auto& qq = get_queue();
        if (use_bf16) {
            uint16_t* bd16 = batch_down_bf16;
            uint16_t* acc16 = accum_bf16;
            qq.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(grid, block),
                    [=](sycl::nd_item<1> item) {
                        using sycl::ext::oneapi::bfloat16;
                        int j = item.get_global_id(0);
                        if (j < hidden_size) {
                            float sum = 0.0f;
                            for (int i = 0; i < n_used; i++) {
                                float val = static_cast<float>(
                                    sycl::bit_cast<bfloat16>(bd16[i * hidden_size + j]));
                                sum += expert_weights[i] * val;
                            }
                            float prev = static_cast<float>(sycl::bit_cast<bfloat16>(acc16[j]));
                            acc16[j] = sycl::bit_cast<uint16_t>(
                                static_cast<bfloat16>(prev + sum));
                        }
                    });
            });
        } else {
            float* bd = batch_down;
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
    }

    // skip_shexp: caller will handle shared-expert externally via multi-M _m
    // kernels. Return now — routed-expert accum is fully written.
    if (skip_shexp) return 0;

    // Shared expert — dtype-aware: 2=Q4_0, 8=Q8_0, 14=Q6_K.
    // When use_bf16 and Q4_0 SOA, use bf16in variants to avoid the caller
    // needing a bf16→f32 sync of the input activation.
    // When Task 1 fused shared-expert kernels are used, the dot_sigmoid and
    // scaled-accumulate-into-bf16 tail steps have already been performed by
    // the fused kernels — skip the standalone calls below.
    bool shexp_tail_done = false;
    if (shexp_dtype == 2) {
        const bool have_soa = gate_shexp_sc && gate_shexp_qs &&
                              up_shexp_sc   && up_shexp_qs   &&
                              down_shexp_sc && down_shexp_qs;
        if (have_soa && use_bf16) {
            // Task 1 fused shared-expert path (bf16 + Q4_0 SOA only):
            //   1) gate+up+swiglu AND dot_sigmoid in a single kernel launch
            //      (extra ESIMD thread for the sigmoid reduction, shares the
            //      same bf16 input activation as the gate/up rows).
            //   2) down GEMV AND scaled-accumulate into accum_bf16 in a single
            //      kernel launch (epilogue loads s_scalar + previous bf16 value).
            // Replaces the old four-kernel chain:
            //   gate_up_swiglu_bf16 → down_bf16in → dot_sigmoid_bf16 → fused_scaled_add.
            laiath_esimd_moe_gate_up_swiglu_dot_sigmoid_q4_0_soa_bf16(
                gate_shexp_sc, gate_shexp_qs, up_shexp_sc, up_shexp_qs,
                shexp_idx, input_bf16, shexp_sa_bf16,
                gate_inp_shexp, s_scalar,
                shared_intermediate, hidden_size, 1);
            laiath_esimd_dequant_matvec_q4_0_soa_bf16in_scaled_accum_bf16(
                down_shexp_sc, down_shexp_qs, shexp_sa_bf16,
                accum_bf16, s_scalar,
                hidden_size, shared_intermediate);
            shexp_tail_done = true;
        } else if (have_soa) {
            laiath_esimd_dequant_matvec_q4_0_soa(
                gate_shexp_sc, gate_shexp_qs, input, s_sg, shared_intermediate, hidden_size);
            laiath_esimd_dequant_matvec_q4_0_soa(
                up_shexp_sc, up_shexp_qs, input, s_su, shared_intermediate, hidden_size);
            laiath_swiglu(s_sg, s_su, s_sa, shared_intermediate);
            laiath_esimd_dequant_matvec_q4_0_soa(
                down_shexp_sc, down_shexp_qs, s_sa, s_sd, hidden_size, shared_intermediate);
        } else {
            laiath_esimd_dequant_matvec_q4_0(gate_shexp, input, s_sg, shared_intermediate, hidden_size);
            laiath_esimd_dequant_matvec_q4_0(up_shexp, input, s_su, shared_intermediate, hidden_size);
            laiath_swiglu(s_sg, s_su, s_sa, shared_intermediate);
            laiath_esimd_dequant_matvec_q4_0(down_shexp, s_sa, s_sd, hidden_size, shared_intermediate);
        }
    } else if (shexp_dtype == 14) {
        // Q6_K shared expert: prefer fused SOA bf16in path when SOA pointers available.
        const bool have_q6k_soa = gate_shexp_q6k_ql && gate_shexp_q6k_qh &&
                                   gate_shexp_q6k_scales && gate_shexp_q6k_d &&
                                   up_shexp_q6k_ql && up_shexp_q6k_qh &&
                                   up_shexp_q6k_scales && up_shexp_q6k_d &&
                                   down_shexp_q6k_ql && down_shexp_q6k_qh &&
                                   down_shexp_q6k_scales && down_shexp_q6k_d;
        if (have_q6k_soa && use_bf16) {
            // Fused gate+up+SwiGLU+dot_sigmoid (1 launch, bf16 input, Q6_K SOA weights)
            // Extra thread computes scalar[0] = sigmoid(dot(gate_inp_shexp, input_bf16))
            // alongside the gate/up/SwiGLU rows — eliminates the standalone dot_sigmoid call.
            laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in(
                gate_shexp_q6k_ql, gate_shexp_q6k_qh, gate_shexp_q6k_scales, gate_shexp_q6k_d,
                up_shexp_q6k_ql, up_shexp_q6k_qh, up_shexp_q6k_scales, up_shexp_q6k_d,
                input_bf16, s_sa,  // SwiGLU result → s_sa (f32)
                gate_inp_shexp, s_scalar,
                shared_intermediate, hidden_size);
            // Fused down+scaled_accum (1 launch, f32 input from SwiGLU, bf16 accum)
            laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16(
                down_shexp_q6k_ql, down_shexp_q6k_qh, down_shexp_q6k_scales, down_shexp_q6k_d,
                s_sa, accum_bf16, s_scalar,
                hidden_size, shared_intermediate);
            shexp_tail_done = true;
        } else if (have_q6k_soa) {
            // f32-input SOA fallback (prefill path, use_bf16=false). The
            // aosparity SOA kernel is bit-identical to the AOS ESIMD kernel,
            // so the shexp AOS arena can be dropped at weight load time.
            laiath_esimd_dequant_matvec_q6_k_soa_aosparity(
                gate_shexp_q6k_ql, gate_shexp_q6k_qh, gate_shexp_q6k_scales, gate_shexp_q6k_d,
                input, s_sg, shared_intermediate, hidden_size);
            laiath_esimd_dequant_matvec_q6_k_soa_aosparity(
                up_shexp_q6k_ql, up_shexp_q6k_qh, up_shexp_q6k_scales, up_shexp_q6k_d,
                input, s_su, shared_intermediate, hidden_size);
            laiath_swiglu(s_sg, s_su, s_sa, shared_intermediate);
            laiath_esimd_dequant_matvec_q6_k_soa_aosparity(
                down_shexp_q6k_ql, down_shexp_q6k_qh, down_shexp_q6k_scales, down_shexp_q6k_d,
                s_sa, s_sd, hidden_size, shared_intermediate);
        } else {
            // Fallback: AOS f32 path (legacy — requires AOS ptr alive).
            laiath_esimd_dequant_matvec_q6_k(gate_shexp, input, s_sg, shared_intermediate, hidden_size);
            laiath_esimd_dequant_matvec_q6_k(up_shexp, input, s_su, shared_intermediate, hidden_size);
            laiath_swiglu(s_sg, s_su, s_sa, shared_intermediate);
            laiath_esimd_dequant_matvec_q6_k(down_shexp, s_sa, s_sd, hidden_size, shared_intermediate);
        }
    } else if (shexp_dtype == 12) {
        // Q4_K shared expert gate/up (Qwen3.6 pruned-v2 ships gate/up_shexp as
        // Q4_K, dtype 12). This dtype was NOT covered by the Q4_0/Q6_K branches
        // above nor the Q8_0 branch below, so it fell into the Q8_0 `else`,
        // found all Q8_0 shexp SOA pointers null, and reinterpreted the
        // 144-byte Q4_K super-blocks as 34-byte Q8_0 blocks via
        // laiath_esimd_dequant_matvec_q8_0(gate_shexp,…) — an ~1.9x over-read of
        // the shexp weight buffer. That over-read hit adjacent mapped VRAM for
        // interior layers (silent wrong output) but ran off the end of the last
        // layer's shexp allocation into unmapped memory → invalid-PTE GPU page
        // fault / TDR (surfaced downstream as OUT_OF_DEVICE_MEMORY /
        // DEVICE_LOST). The K-quant shexp AOS handle is freed at load time
        // (kq_arena drop), so this branch consumes the RETAINED Q4_K SOA planes
        // via the bit-identical aosparity kernel.
        //
        // down_shexp is dispatched SEPARATELY, on `down_shexp_dtype`, NOT
        // `shexp_dtype` — pruned-v2 requantizes down_shexp to Q6_K (14) while
        // gate/up_shexp stay Q4_K (12). Reusing shexp_dtype==12 for down here
        // originally reinterpreted its Q6_K super-blocks (210 bytes) as Q4_K
        // ones (144 bytes): no crash (both buffers are correctly sized), just
        // silent numerical garbage (huge/NaN values) — the bug this fixes.
        const bool have_q4k_gateup_soa = gate_shexp_q4k_d && gate_shexp_q4k_dmin &&
                                        gate_shexp_q4k_scales && gate_shexp_q4k_qs &&
                                        up_shexp_q4k_d && up_shexp_q4k_dmin &&
                                        up_shexp_q4k_scales && up_shexp_q4k_qs;
        if (!have_q4k_gateup_soa) {
            // SOA pointers missing = a Rust-side wiring bug. Fail loudly rather
            // than dereferencing the freed AOS handle (the crash this fixes).
            std::fprintf(stderr,
                "[LAIATH] moe_fused Q4_K shexp: gate/up SOA pointers missing\n");
            return -6;
        }
        const bool have_q6k_down_soa = down_shexp_q6k_ql && down_shexp_q6k_qh &&
                                        down_shexp_q6k_scales && down_shexp_q6k_d;
        const bool have_q4k_down_soa = down_shexp_q4k_d && down_shexp_q4k_dmin &&
                                        down_shexp_q4k_scales && down_shexp_q4k_qs;
        const bool down_fused_ok = use_bf16 && (
            (down_shexp_dtype == 14 && have_q6k_down_soa) ||
            (down_shexp_dtype == 12 && have_q4k_down_soa));
        if (down_fused_ok) {
            // Fused gate+up+SwiGLU+dot_sigmoid (1 launch, bf16 input, Q4_K SOA
            // weights) + fused down+scaled_accum (1 launch, Q6_K or Q4_K per
            // down_shexp_dtype), mirroring the shexp_dtype==14 branch verbatim
            // above. down_shexp for pruned-v2 is a per-layer Q6_K/Q4_K mix and
            // is dispatched on down_shexp_dtype, NOT shexp_dtype.
            laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in(
                gate_shexp_q4k_d, gate_shexp_q4k_dmin, gate_shexp_q4k_scales, gate_shexp_q4k_qs,
                up_shexp_q4k_d, up_shexp_q4k_dmin, up_shexp_q4k_scales, up_shexp_q4k_qs,
                input_bf16, s_sa,  // SwiGLU result -> s_sa (f32)
                gate_inp_shexp, s_scalar,
                shared_intermediate, hidden_size);
            if (down_shexp_dtype == 14) {
                laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16(
                    down_shexp_q6k_ql, down_shexp_q6k_qh, down_shexp_q6k_scales, down_shexp_q6k_d,
                    s_sa, accum_bf16, s_scalar,
                    hidden_size, shared_intermediate);
            } else { // down_shexp_dtype == 12 (NEW Q4_K down)
                laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16(
                    down_shexp_q4k_d, down_shexp_q4k_dmin, down_shexp_q4k_scales, down_shexp_q4k_qs,
                    s_sa, accum_bf16, s_scalar,
                    hidden_size, shared_intermediate);
            }
            shexp_tail_done = true;
        } else {
            // Scalar fallback: !use_bf16 (prefill), or missing-SOA edge cases.
            // Now reached for either down dtype only when SOA planes are absent.
            laiath_esimd_dequant_matvec_q4_k_soa_aosparity(
                gate_shexp_q4k_d, gate_shexp_q4k_dmin, gate_shexp_q4k_scales, gate_shexp_q4k_qs,
                input, s_sg, shared_intermediate, hidden_size);
            laiath_esimd_dequant_matvec_q4_k_soa_aosparity(
                up_shexp_q4k_d, up_shexp_q4k_dmin, up_shexp_q4k_scales, up_shexp_q4k_qs,
                input, s_su, shared_intermediate, hidden_size);
            laiath_swiglu(s_sg, s_su, s_sa, shared_intermediate);
            if (laiath_diag_getenv("LAIATH_DBG_SHEXP_Q4K")) {
                static int dbg_dtype_calls = 0;
                if (dbg_dtype_calls++ < 4) {
                    std::fprintf(stderr, "[Q4K-shexp down_shexp_dtype=%d]\n", down_shexp_dtype);
                }
            }
            if (down_shexp_dtype == 14) {
                // Q6_K down_shexp (pruned-v2's actual case). The K-quant shexp AOS
                // handle is freed at load time (kq_arena drop), so `down_shexp` is a
                // dangling AOS pointer here — use the RETAINED Q6_K SOA planes via the
                // bit-identical aosparity kernel, exactly as the shexp_dtype==14 sibling
                // branch does for its down GEMV (lines ~3960-3962).
                if (!have_q6k_down_soa) {
                    std::fprintf(stderr,
                        "[LAIATH] moe_fused Q4_K shexp: Q6_K down SOA pointers missing\n");
                    return -6;
                }
                int rc_down = laiath_esimd_dequant_matvec_q6_k_soa_aosparity(
                    down_shexp_q6k_ql, down_shexp_q6k_qh, down_shexp_q6k_scales, down_shexp_q6k_d,
                    s_sa, s_sd, hidden_size, shared_intermediate);
                if (laiath_diag_getenv("LAIATH_DBG_SHEXP_Q4K")) {
                    static int dbg_rc_calls = 0;
                    if (dbg_rc_calls++ < 4) {
                        std::fprintf(stderr, "[Q4K-shexp down q6k rc=%d]\n", rc_down);
                    }
                }
            } else if (down_shexp_dtype == 12) {
                // Q4_K down_shexp (matches gate/up — the originally-assumed case).
                const bool have_q4k_down_soa = down_shexp_q4k_d && down_shexp_q4k_dmin &&
                                                down_shexp_q4k_scales && down_shexp_q4k_qs;
                if (!have_q4k_down_soa) {
                    std::fprintf(stderr,
                        "[LAIATH] moe_fused Q4_K shexp: down SOA pointers missing\n");
                    return -6;
                }
                laiath_esimd_dequant_matvec_q4_k_soa_aosparity(
                    down_shexp_q4k_d, down_shexp_q4k_dmin, down_shexp_q4k_scales, down_shexp_q4k_qs,
                    s_sa, s_sd, hidden_size, shared_intermediate);
            } else {
                std::fprintf(stderr,
                    "[LAIATH] moe_fused Q4_K shexp: unsupported down_shexp_dtype=%d\n", down_shexp_dtype);
                return -6;
            }
            if (laiath_diag_getenv("LAIATH_DBG_SHEXP_Q4K")) {
                static int dbg_calls = 0;
                if (dbg_calls++ < 4) {
                    q.wait();
                    auto scan = [&](const char* name, const float* p, int n) {
                        std::vector<float> hv(n);
                        q.memcpy(hv.data(), p, n * sizeof(float)).wait();
                        int nnan = 0, ninf = 0; float mx = 0.0f;
                        for (int i = 0; i < n; ++i) {
                            if (std::isnan(hv[i])) nnan++;
                            else if (std::isinf(hv[i])) ninf++;
                            else { float a = std::fabs(hv[i]); if (a > mx) mx = a; }
                        }
                        std::fprintf(stderr,
                            "[Q4K-shexp c%d] %-4s n=%d nan=%d inf=%d maxabs=%g first=[%g %g %g]\n",
                            dbg_calls - 1, name, n, nnan, ninf, mx, hv[0], hv[1], hv[2]);
                    };
                    scan("s_sg", s_sg, shared_intermediate);
                    scan("s_su", s_su, shared_intermediate);
                    scan("s_sa", s_sa, shared_intermediate);
                    scan("s_sd", s_sd, hidden_size);
                }
            }
        }
    } else {
        // Q8_0 shared expert (shexp_dtype == 8): prefer fused SOA bf16in path.
        const bool have_q8_soa = gate_shexp_q8_scales && gate_shexp_q8_values &&
                                  up_shexp_q8_scales && up_shexp_q8_values &&
                                  down_shexp_q8_scales && down_shexp_q8_values;
        if (have_q8_soa && use_bf16) {
            // Fused gate+up+SwiGLU+dot_sigmoid (1 launch, bf16 input, Q8_0 SOA weights)
            // Extra thread computes scalar[0] = sigmoid(dot(gate_inp_shexp, input_bf16))
            // alongside the gate/up/SwiGLU rows — eliminates the standalone dot_sigmoid call.
            laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in(
                gate_shexp_q8_scales, gate_shexp_q8_values,
                up_shexp_q8_scales, up_shexp_q8_values,
                input_bf16, s_sa,  // SwiGLU result → s_sa (f32)
                gate_inp_shexp, s_scalar,
                shared_intermediate, hidden_size);
            // Fused down+scaled_accum (1 launch, f32 input from SwiGLU, bf16 accum)
            laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16(
                down_shexp_q8_scales, down_shexp_q8_values,
                s_sa, accum_bf16, s_scalar,
                hidden_size, shared_intermediate);
            shexp_tail_done = true;
        } else if (have_q8_soa) {
            // f32-input SOA fallback (prefill path, use_bf16=false). The
            // aosparity variant mirrors the AOS ESIMD kernel's scalar
            // `sum` accumulator exactly — bit-identical output. Distinct
            // from `laiath_esimd_dequant_matvec_q8_0_soa` which has a
            // different reduction tree (8 rotating partials).
            laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(
                gate_shexp_q8_scales, gate_shexp_q8_values,
                input, s_sg, shared_intermediate, hidden_size);
            laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(
                up_shexp_q8_scales, up_shexp_q8_values,
                input, s_su, shared_intermediate, hidden_size);
            laiath_swiglu(s_sg, s_su, s_sa, shared_intermediate);
            laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(
                down_shexp_q8_scales, down_shexp_q8_values,
                s_sa, s_sd, hidden_size, shared_intermediate);
        } else {
            // Fallback: AOS f32 path (legacy — requires AOS ptr alive).
            laiath_esimd_dequant_matvec_q8_0(gate_shexp, input, s_sg, shared_intermediate, hidden_size);
            laiath_esimd_dequant_matvec_q8_0(up_shexp, input, s_su, shared_intermediate, hidden_size);
            laiath_swiglu(s_sg, s_su, s_sa, shared_intermediate);
            laiath_esimd_dequant_matvec_q8_0(down_shexp, s_sa, s_sd, hidden_size, shared_intermediate);
        }
    }
    if (shexp_tail_done) {
        // Task 1 fused path already produced s_scalar AND accumulated into
        // accum_bf16 inside the GEMV epilogue. Nothing left to do.
    } else if (use_bf16) {
        // Task 3: ESIMD-vectorized dot_sigmoid on bf16 input. ~5× faster than
        // the scalar bit_cast-per-element variant.
        laiath_esimd_dot_sigmoid_bf16(gate_inp_shexp, input_bf16, s_scalar, hidden_size);
        // Fused: accum_bf16[i] += s_scalar[0] * s_sd[i].
        // Replaces: scaled_add_ptr(accum, s_sd, s_scalar) + merge(accum → accum_bf16)
        // → single kernel launch, avoids touching f32 accum.
        laiath_fused_scaled_add_f32_to_bf16(accum_bf16, s_sd, s_scalar, hidden_size);
    } else {
        laiath_dot_sigmoid(gate_inp_shexp, input, s_scalar, hidden_size);
        laiath_scaled_add_ptr(accum, s_sd, s_scalar, hidden_size);
    }

    if (laiath_diag_getenv("LAIATH_DBG_SHEXP_Q4K") && shexp_dtype == 12) {
        static int dbg_tail = 0;
        if (dbg_tail++ < 4) {
            q.wait();
            float sc = 0.0f; q.memcpy(&sc, s_scalar, sizeof(float)).wait();
            std::vector<float> ha(hidden_size);
            q.memcpy(ha.data(), accum, hidden_size * sizeof(float)).wait();
            int nnan = 0, ninf = 0; float mx = 0.0f;
            for (int i = 0; i < hidden_size; ++i) {
                if (std::isnan(ha[i])) nnan++;
                else if (std::isinf(ha[i])) ninf++;
                else { float a = std::fabs(ha[i]); if (a > mx) mx = a; }
            }
            std::fprintf(stderr,
                "[Q4K-shexp tail c%d] use_bf16=%d s_scalar=%g accum nan=%d inf=%d maxabs=%g\n",
                dbg_tail - 1, (int)use_bf16, sc, nnan, ninf, mx);
        }
    }

    return 0;
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH] moe_fused_int4 uncaught sycl::exception: %s\n", e.what());
    return -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH] moe_fused_int4 uncaught std::exception: %s\n", e.what());
    return -1;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH] moe_fused_int4 uncaught unknown exception\n");
    return -1;
  }
}

// ============================================================================
// Design A: M-batched MoE fused (Q4_0 SOA routed + shared-expert per-token).
//
// One kernel launch per stage for ALL M tokens — the EU array processes every
// (token, expert_slot, row) tile concurrently. Per-(t,e,row) math is
// bit-identical to a single-token laiath_moe_fused call, so numerical output
// matches the M-loop bit-for-bit when LAIATH_BATCHED_MOE_BF16=1 is set.
//
// Pipeline:
//   1. ONE gate_up_swiglu_m over [M * n_used * intermediate] rows  → batch_act_bf16_m [M, n_used*inter]
//   2. ONE down_m over [M * n_used * hidden] rows                  → batch_down_bf16_m [M, n_used*hidden]
//   3. ONE weighted_accum_m over [M, hidden]                       → accum_bf16 [M, hidden]
//   4. Per-token shared-expert loop (M iterations, kernel stays seq_len=1).
//
// Shared expert is kept per-token because (a) its workload per token is small
// relative to the 8 routed experts, and (b) its fused Q4_0 SOA kernels use
// static scratch (shexp_sa_bf16, s_scalar) that aren't safe to reuse across
// concurrent tokens without per-token offsets. Batch-amortizing the shared
// expert is a future task.
// ============================================================================


// R97h: GPU-side MoE bucket pass.
//
// Replaces the host round-trip in moe_forward_prefill_kquant_hybrid:
//   D2H topk_idx + topk_wgt → CPU bucket → H2D flat_tokidx + flat_wgt
//   + inv_perm + inv_wgt + expert_offset
//
// Inputs:
//   topk_idx:    [M, K] i32   (per-token expert ids)
//   topk_wgt:    [M, K] f32   (per-token expert weights)
//   M, K, n_experts
//
// Outputs (device USM, all caller-allocated):
//   flat_tokidx:    [M*K] i32   (expert-major)
//   flat_wgt:       [M*K] f32
//   inv_perm:       [M*K] i32   (token-major: pos in flat[] for (t,k))
//   inv_wgt:        [M*K] f32   (mirror of topk_wgt)
//   expert_offset:  [n_experts+1] i32 (exclusive prefix sum)
//   expert_counts:  [n_experts] i32 (transient counter, reused as write_pos)
//
// Limitation: n_experts <= 256 (single-WG Hillis-Steele scan).
//
// Global sizes of the five submits, shared by the launch and by
// laiath_moe_bucket_topk_active_items (C-ITEMS): passes 1 and 4 cover
// n_experts rounded up to 256, passes 2 and 5 cover M*K rounded up to 256,
// pass 3 is one 256-lane work-group.
static inline int moe_bucket_experts_grid(int n_experts) { return ((n_experts + 255) / 256) * 256; }
static inline int moe_bucket_pairs_grid(int M, int K) { return (M * K + 255) / 256 * 256; }

static int moe_bucket_topk_impl(
    const int*    topk_idx,
    const float*  topk_wgt,
    int*          flat_tokidx,
    float*        flat_wgt,
    int*          inv_perm,
    float*        inv_wgt,
    int*          expert_offset,
    int*          expert_counts,
    int*          expert_indices_per_row,
    int*          active_experts,
    int*          active_count,
    int M, int K, int n_experts)
{
    if (M <= 0 || K <= 0 || n_experts <= 0 || n_experts > 256) return -1;
    try {
        auto& q = get_queue();
        // Uniform for the whole launch: the active-list scan (and its
        // barriers) runs only when a caller asked for one of its outputs.
        const bool want_active = (active_experts != nullptr) || (active_count != nullptr);

        // Pass 1: clear expert_counts.
        q.submit([&](sycl::handler& h) {
            int total = moe_bucket_experts_grid(n_experts);
            h.parallel_for(sycl::nd_range<1>(total, 256),
                [=](sycl::nd_item<1> it) {
                    int i = (int)it.get_global_id(0);
                    if (i < n_experts) expert_counts[i] = 0;
                });
        });

        // Pass 2: histogram via atomic_ref.
        {
            int grid = moe_bucket_pairs_grid(M, K);
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(grid, 256),
                    [=](sycl::nd_item<1> it) {
                        int i = (int)it.get_global_id(0);
                        if (i < M * K) {
                            int e = topk_idx[i];
                            sycl::atomic_ref<int,
                                sycl::memory_order::relaxed,
                                sycl::memory_scope::device,
                                sycl::access::address_space::global_space>
                                ar(expert_counts[e]);
                            ar.fetch_add(1);
                        }
                    });
            });
        }

        // Pass 3: single-WG exclusive scan over expert_counts → expert_offset.
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int, 1> slm(256, h);
            // Active-list scan buffer (1 int when the scan is off).
            sycl::local_accessor<int, 1> slm_act(want_active ? 256 : 1, h);
            h.parallel_for(
                sycl::nd_range<1>(256, 256),
                [=](sycl::nd_item<1> it) {
                    int tid = (int)it.get_local_id(0);
                    int v = (tid < n_experts) ? expert_counts[tid] : 0;
                    slm[tid] = v;
                    it.barrier(sycl::access::fence_space::local_space);
                    for (int off = 1; off < 256; off <<= 1) {
                        int t = (tid >= off) ? slm[tid - off] : 0;
                        it.barrier(sycl::access::fence_space::local_space);
                        slm[tid] += t;
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                    if (tid == 0) expert_offset[0] = 0;
                    if (tid < n_experts) expert_offset[tid + 1] = slm[tid];
                    if (want_active) {
                        // Second Hillis-Steele scan, over the hit flags
                        // (count > 0; 0 past n_experts): the inclusive sum at
                        // a hit expert e is its 1-based slot, so the active
                        // list comes out in ascending e; lane 255 holds the
                        // number of hit experts.
                        int f = (v > 0) ? 1 : 0;
                        slm_act[tid] = f;
                        it.barrier(sycl::access::fence_space::local_space);
                        for (int off = 1; off < 256; off <<= 1) {
                            int t = (tid >= off) ? slm_act[tid - off] : 0;
                            it.barrier(sycl::access::fence_space::local_space);
                            slm_act[tid] += t;
                            it.barrier(sycl::access::fence_space::local_space);
                        }
                        if (f != 0 && active_experts != nullptr) active_experts[slm_act[tid] - 1] = tid;
                        if (tid == 255 && active_count != nullptr) active_count[0] = slm_act[255];
                    }
                });
        });

        // Pass 4: reset write counters (reuse expert_counts).
        q.submit([&](sycl::handler& h) {
            int total = moe_bucket_experts_grid(n_experts);
            h.parallel_for(sycl::nd_range<1>(total, 256),
                [=](sycl::nd_item<1> it) {
                    int i = (int)it.get_global_id(0);
                    if (i < n_experts) expert_counts[i] = 0;
                });
        });

        // Pass 5: scatter.
        {
            int grid = moe_bucket_pairs_grid(M, K);
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(grid, 256),
                    [=](sycl::nd_item<1> it) {
                        int i = (int)it.get_global_id(0);
                        if (i < M * K) {
                            int e = topk_idx[i];
                            float w = topk_wgt[i];
                            sycl::atomic_ref<int,
                                sycl::memory_order::relaxed,
                                sycl::memory_scope::device,
                                sycl::access::address_space::global_space>
                                ar(expert_counts[e]);
                            int local_pos = ar.fetch_add(1);
                            int pos = expert_offset[e] + local_pos;
                            int t = i / K;
                            flat_tokidx[pos] = t;
                            flat_wgt[pos] = w;
                            inv_perm[i] = pos;
                            inv_wgt[i] = w;
                            if (expert_indices_per_row != nullptr) {
                                expert_indices_per_row[pos] = e;
                            }
                        }
                    });
            });
        }

        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_bucket_topk error: %s\n", e.what());
        return -3;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_bucket_topk error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_bucket_topk unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_moe_bucket_topk(
    const int*    topk_idx,
    const float*  topk_wgt,
    int*          flat_tokidx,
    float*        flat_wgt,
    int*          inv_perm,
    float*        inv_wgt,
    int*          expert_offset,
    int*          expert_counts,
    // Optional: when non-null, also write expert_indices_per_row[pos] = e
    // (the expert assigned to gathered row `pos`). NULL skips this write.
    // Used by Gemma 4's batched MoE which feeds expert_indices to the
    // per-batch fused-gate-up-geglu kernel.
    int*          expert_indices_per_row,
    int M, int K, int n_experts)
{
    return moe_bucket_topk_impl(topk_idx, topk_wgt, flat_tokidx, flat_wgt, inv_perm, inv_wgt,
                                expert_offset, expert_counts, expert_indices_per_row,
                                nullptr, nullptr, M, K, n_experts);
}

// laiath_moe_bucket_topk plus the device list of hit experts, for the Gemma 4
// grouped MoE (slot s of the grouped kernels serves expert active_experts[s]
// and exits when s >= active_count[0]).
//   active_experts: [n_experts] i32, nullable; slots [0, active_count) get the
//                   experts with count > 0 in ascending expert id.
//   active_count:   [1] i32, nullable; number of experts with count > 0.
// Rationale: this extends the existing single-work-group pass 3 (the counts
// are already in SLM there) by two nullable outputs and a second scan over the
// hit flags; it adds no launch (same five submits) and no host read. The old
// entry forwards here with both null, so the prefill callers run the same
// kernels with the same outputs.
extern "C" LAIATH_API
int laiath_moe_bucket_topk_active(
    const int* topk_idx, const float* topk_wgt,
    int* flat_tokidx, float* flat_wgt,
    int* inv_perm, float* inv_wgt,
    int* expert_offset, int* expert_counts,
    int* expert_indices_per_row,
    int* active_experts, int* active_count,
    int M, int K, int n_experts)
{
    return moe_bucket_topk_impl(topk_idx, topk_wgt, flat_tokidx, flat_wgt, inv_perm, inv_wgt,
                                expert_offset, expert_counts, expert_indices_per_row,
                                active_experts, active_count, M, K, n_experts);
}

// Total global work-items of the five submits of laiath_moe_bucket_topk(_active)
// (C-ITEMS): 2 x round256(n_experts) + 2 x round256(M*K) + 256; -1 on the
// arguments the launch refuses.
extern "C" LAIATH_API
int64_t laiath_moe_bucket_topk_active_items(int M, int K, int n_experts)
{
    if (M <= 0 || K <= 0 || n_experts <= 0 || n_experts > 256) return -1;
    return 2 * (int64_t)moe_bucket_experts_grid(n_experts)
         + 2 * (int64_t)moe_bucket_pairs_grid(M, K) + 256;
}
