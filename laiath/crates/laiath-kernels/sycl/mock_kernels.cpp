// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// mock_kernels.cpp — Empty kernel stubs for SW latency measurement.
//
// Each function submits a single no-op work-item to the SYCL in-order queue,
// exercising the real queue submission path with zero GPU compute.
// Used with the `mock-kernels` Cargo feature to isolate CPU pipeline overhead.

#include <sycl/sycl.hpp>
#include "ffi.h"

extern sycl::queue& get_queue();

// gpu_runtime.cpp's laiath_gpu_shutdown calls this (real one: prefill_gemm_quant.cpp).
void laiath_pgq_free_scale_cache(sycl::queue&) {}
// C-DET (real one: prefill_gemm_quant.cpp).
extern "C" LAIATH_API void laiath_set_prefill_onednn_deterministic(int) {}
extern "C" LAIATH_API int laiath_get_prefill_onednn_deterministic(void) { return 0; }

// Helper: submit a single no-op kernel to the active queue.
static inline void submit_noop() {
    get_queue().parallel_for(sycl::range<1>(1), [=](sycl::id<1>) {});
}

extern "C" {

// ===========================================================================
// Dequant-Matvec Kernels (from dequant_matvec.cpp)
// ===========================================================================

LAIATH_API int laiath_dequant_matvec_q8_0(
    const void*, const float*, float*, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_dequant_matvec_q4_0(
    const void*, const float*, float*, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_dequant_matvec_q4_k(
    const void*, const float*, float*, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_dequant_matvec_q5_k(
    const void*, const float*, float*, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_dequant_matvec_q5_k(
    const void*, const float*, float*, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_dequant_matvec_q6_k(
    const void*, const float*, float*, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_dequant_matvec_q6_k(
    const void*, const float*, float*, int, int) {
    submit_noop(); return 0;
}


LAIATH_API int laiath_esimd_dequant_matvec_q8_0(
    const void*, const float*, float*, int, int) {
    submit_noop(); return 0;
}

// rc 1 = unsupported shape: callers fall back to the unfused chain.
LAIATH_API int laiath_esimd_gdn_prep_f32(
    const float*, const float*, float*, int, float*, float*, float*,
    int, int, int, int, int, int) {
    return 1;
}

LAIATH_API int laiath_esimd_gemm_ptq1_0(
    const unsigned char*, const float*, float*, int, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_gemm_ptq1_0_ex(
    const unsigned char*, const float*, float*, int, int, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_dequant_matvec_q8_0_soa(
    const void*, const void*, const float*, float*, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_dequant_matvec_q4_k_batched(
    const void*, const int*, long long,
    const float*, float*, int, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_dequant_matvec_q4_k_batched_perbatch(
    const void*, const int*, long long,
    const float*, float*, int, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_dequant_matvec_q5_k_batched(
    const void*, const int*, long long,
    const float*, float*, int, int, int) {
    submit_noop(); return 0;
}

// ===========================================================================
// Element-wise Kernels (from element_wise.cpp)
// ===========================================================================

LAIATH_API int laiath_rms_norm(
    const float*, const float*, float*, int, int, float) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_silu(const float*, float*, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_add(const float*, const float*, float*, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_mul(const float*, const float*, float*, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_swiglu(const float*, const float*, float*, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_softmax(const float*, float*, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_rope_neox(
    const float*, float*, const int*, int, int, int, int, float) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_sigmoid(const float*, float*, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_add(const float*, const float*, float*, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_mul(const float*, const float*, float*, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_hadamard_rotate(float*, const float*, int, int, int, int, int, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_dequant_matvec_ptq1_0(const uint8_t*, const float*, float*, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_dequant_matvec_ptq1_0_m(const uint8_t*, const float*, float*, int, int, int) {
    submit_noop(); return 0;
}

// 12-10 WP-S1qK2 (C-K143G): non-zero -> the MTP draft embed falls back to the host helper.
LAIATH_API int laiath_esimd_embed_gather_ptq1_0(const uint8_t*, const uint32_t*, int, int, float*) {
    return -1;
}

LAIATH_API int laiath_esimd_hadamard_rotate_oop(const float*, float*, const float*, int, int, int, int, int, int, int) {
    return -1;
}

LAIATH_API int laiath_esimd_swiglu_hadamard_rotate(const float*, const float*, float*, const float*, int, int, int) {
    return -1;
}

// t265 glue Stage 2: non-zero -> the caller keeps the add_rms f32out + rotate chain.
LAIATH_API int laiath_fused_add_rms_norm_bf16_f32out_rot(uint16_t*, const uint16_t*, const float*, uint16_t*, float*, float*, const float*, int, int, float) {
    return -1;
}

LAIATH_API int laiath_fused_add_rms_norm_f32add_bf16_f32out_rot(uint16_t*, const float*, const float*, uint16_t*, float*, uint16_t*, float*, const float*, int, int, float) {
    return -1;
}

// 12-10 S1 item B: non-zero -> the prefill runs the unfused add/rms_norm/cast/rotate chain.
LAIATH_API int laiath_esimd_add_rms_norm_hadamard(float*, const float*, const float*, float*, uint16_t*, float*,
                                                  const float*, int, int, int, float) {
    return -1;
}

// 12-10 S1 item C: non-zero / 0 -> no bf16 X-stage fold; the GEMM stages X itself.
LAIATH_API int laiath_esimd_add_rms_norm_hadamard_stage(float*, const float*, const float*, float*, uint16_t*,
                                                        float*, uint16_t*, const float*, int, int, int, float) {
    return -1;
}

LAIATH_API int laiath_esimd_swiglu_hadamard_rotate_stage(const float*, const float*, float*, uint16_t*,
                                                         const float*, int, int, int) {
    return -1;
}
LAIATH_API int laiath_esimd_fa_gate_hadamard_stage(const uint16_t*, const float*, float*, uint16_t*,
                                                   const float*, int, int) {
    return -1;
}
LAIATH_API int laiath_esimd_gdn_norm_swiglu_hadamard_stage(const float*, const float*, const float*, float*,
                                                           uint16_t*, const float*, int, int, int, int, int,
                                                           float) {
    return -1;
}

LAIATH_API int laiath_esimd_gemm_ptq1_0_lgrf_shape(int, int, int) {
    return 0;
}

// Muse-Glimmer prefill IQ3_XXS GEMM (LGRF): 1 = not served, the caller runs the shared IQ entry.
LAIATH_API int laiath_muse_glimmer_prefill_iq3xxs_gemm_f32in(int, const void*, const float*, void*, int, int, int, int) {
    return 1;
}

// Muse-Glimmer IQ3_XXS decode attn q + attn output gate pair GEMV: -1 = not served, the caller runs the two
// laiath_dequant_matvec_iq3_xxs calls.
LAIATH_API int laiath_muse_glimmer_iq3xxs_decode_m1_pair(const void*, const void*, const float*, float*, float*, int, int) {
    return -1;
}

// Muse-Glimmer IQ3_XXS decode attn output GEMV: -1 = not served, the caller runs laiath_dequant_matvec_iq3_xxs.
LAIATH_API int laiath_muse_glimmer_iq3xxs_decode_m1_attn_out(const void*, const float*, float*, int, int) {
    return -1;
}

// Muse-Glimmer IQ3_XXS decode FFN gate + FFN up pair GEMV: -1 = not served, the caller runs the two
// laiath_dequant_matvec_iq3_xxs calls.
LAIATH_API int laiath_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up(const void*, const void*, const float*, float*, float*, int, int) {
    return -1;
}

// Muse-Glimmer IQ3_XXS m-row verify GEMVs: -1 = declined (nothing launched), the verify forward reports the decline.
LAIATH_API int laiath_muse_glimmer_verify_iq3xxs_qgate_pair(const void*, const void*, const float*, float*, float*, int, int, int) {
    return -1;
}

LAIATH_API int laiath_muse_glimmer_verify_iq3xxs_attn_out(const void*, const float*, float*, int, int, int) {
    return -1;
}

LAIATH_API int laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up(const void*, const void*, const float*, float*, float*, int, int, int) {
    return -1;
}

LAIATH_API int laiath_muse_glimmer_verify_iq3xxs_ffn_down(const void*, const float*, float*, int, int, int) {
    return -1;
}

// The four entries on the LGRF DLL in the real build: -1 = declined (nothing launched).
LAIATH_API int laiath_muse_glimmer_verify_iq3xxs_qgate_pair_lgrf(const void*, const void*, const float*, float*, float*, int, int, int) {
    return -1;
}

LAIATH_API int laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_lgrf(const void*, const void*, const float*, float*, float*, int, int, int) {
    return -1;
}

LAIATH_API int laiath_muse_glimmer_verify_iq3xxs_attn_out_lgrf(const void*, const float*, float*, int, int, int) {
    return -1;
}

LAIATH_API int laiath_muse_glimmer_verify_iq3xxs_ffn_down_lgrf(const void*, const float*, float*, int, int, int) {
    return -1;
}

// The four DPAS verify entries on the LGRF DLL in the real build: -1 = declined (nothing launched).
LAIATH_API int laiath_muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf(const void*, const void*, const float*, float*, float*, int, int, int) {
    return -1;
}

LAIATH_API int laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_dpas_lgrf(const void*, const void*, const float*, float*, float*, int, int, int) {
    return -1;
}

LAIATH_API int laiath_muse_glimmer_verify_iq3xxs_attn_out_dpas_lgrf(const void*, const float*, float*, int, int, int) {
    return -1;
}

LAIATH_API int laiath_muse_glimmer_verify_iq3xxs_ffn_down_dpas_lgrf(const void*, const float*, float*, float*, int, int, int, int) {
    return -1;
}

// Muse-Glimmer DFlash2 drafter Q4_K m-row GEMV and its input pack: -1 = declined (nothing launched).
LAIATH_API int laiath_muse_glimmer_draft_q4k_m16_lgrf(const void*, const void*, const void*, const void*, const uint16_t*, const uint16_t*, float*, int, int, int) {
    return -1;
}

LAIATH_API int laiath_muse_glimmer_draft_q4k_m16_pack_lgrf(const uint16_t*, uint16_t*, int, int) {
    return -1;
}

// Muse-Glimmer Q4_K lm_head m-row verify GEMV: -1 = declined (nothing launched).
LAIATH_API int laiath_muse_glimmer_verify_q4k_lm_head(const void*, const void*, const void*, const void*, const float*, float*, int, int, int) {
    return -1;
}

// Muse-Glimmer verify K/V m-row Q8_0 GEMV and verify hidden RMSNorm: declined (nothing launched).
LAIATH_API int laiath_muse_glimmer_verify_q8_0_kv_soa(const void*, const void*, const float*, float*, int, int, int) {
    return -4;
}

LAIATH_API int laiath_muse_glimmer_verify_rms_norm_f32_6656(const float*, const float*, float*, int, int, float) {
    return -1;
}

// Muse-Glimmer m-row verify attention (LGRF in the real build): -1 = declined (nothing launched).
LAIATH_API int laiath_muse_glimmer_verify_attn_gated_lgrf(const float*, float*, float*, float*, float*, int, int, int,
                                                          int, int, float, int, const uint16_t*, const uint16_t*,
                                                          const int32_t*, int, int, const float*) {
    return -1;
}
LAIATH_API int laiath_muse_glimmer_verify_attn_rows_gated_lgrf(const float*, float*, float*, float*, float*, int, int,
                                                               int, int, int, float, int, const uint16_t*,
                                                               const uint16_t*, const int32_t*, int, int, const float*) {
    return -1;
}

LAIATH_API void laiath_esimd_gemm_ptq1_0_seed_x(const float*, int, int, uint8_t*, uint64_t) {}

LAIATH_API uint8_t* laiath_pgq_staging_scratch(size_t) {
    return nullptr;
}

LAIATH_API uint64_t laiath_pgq_staging_generation(void) {
    return 0;
}

LAIATH_API int laiath_esimd_silu(const float*, float*, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_sigmoid(const float*, float*, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_sigmoid_rows(const float*, float*, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_swiglu(const float*, const float*, float*, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_rms_norm(
    const float*, const float*, float*, int, int, float) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_rms_norm_mt(
    const float*, const float*, float*, int, int, float) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_fused_add_rms_norm_f32(
    float*, const float*, const float*, float*, int, int, float) {
    submit_noop(); return 0;
}


LAIATH_API int laiath_conv1d_depthwise(
    const float*, const float*, float*, int, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_conv1d_depthwise_with_state(
    const float*, const float*, float*, int, int, int, float*, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_matvec_f32(
    const float*, const float*, float*, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_matvec_f32_m(
    const float*, const float*, float*, int, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_matvec_f32_m2(
    const float*, const float*, const float*, float*, float*, int, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_top_k_softmax(
    const float*, int*, float*, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_top_k_gating(
    const float*, const float*, int*, float*, int, int, int, int, float) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_scaled_add(float*, const float*, float, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_zero(float*, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_dot_sigmoid(
    const float*, const float*, float*, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_scaled_add_ptr(
    float*, const float*, const float*, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_conv1d_decode_silu(
    const float*, const float*, const float*,
    float*, float*, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_conv1d_decode_silu_batch_n(
    float* const*, float* const*, const float*, const float*,
    float*, const int*, const int*, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_qkv_split_expand(
    const float*, float*, float*, float*,
    int, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_qkv_split_expand_m(
    const float*, float*, float*, float*,
    int, int, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_gdn_gate(
    const float*, const float*, const float*, float*, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_interleaved_split(
    const float*, float*, float*, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_kv_write_pos(
    float*, const float*, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_moe_fused(
    const void*, const void*, const void*,
    const void*, const void*, const void*,
    const float*,
    const float*, float*,
    const int*, const float*,
    int,
    int, int, int,
    long long, long long, long long,
    float*, float*, float*, float*,
    float*, float*, float*, float*,
    float*, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_dequant_matvec_q6_k_batched(
    const void*, const int*, long long,
    const float*, float*, int, int, int) {
    submit_noop(); return 0;
}


// ===========================================================================
// Attention Kernels (from attention.cpp / esimd_attention.cpp)
// ===========================================================================

LAIATH_API int laiath_gqa_attention_prefill_dpas(
    const float*, const float*, const float*, float*,
    int, int, int, int, int, float, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_gqa_attention(
    const float*, const float*, const float*, float*,
    int, int, int, int, int, float, int) {
    submit_noop(); return 0;
}

// ===========================================================================
// Gated DeltaNet Kernels (from gated_delta_net.cpp / esimd_gated_delta_net.cpp)
// ===========================================================================

LAIATH_API int laiath_gated_delta_net(
    const float*, const float*, const float*,
    const float*, const float*,
    float*, float*,
    int, int, int, int, int, float) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_gated_delta_net(
    const float*, const float*, const float*,
    const float*, const float*,
    float*, float*,
    int, int, int, int, int, float) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_gated_delta_net_verify_f32(
    const float*, const float*, const float*,
    const float*, const float*,
    float*, float*, float*,
    int, int, int, int, int, float) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_gated_delta_net_verify_f32_batch_n(
    const float*, const float*, const float*,
    const float*, const float*,
    float* const*, float* const*, float*,
    const int*, const int*,
    int, int, int, int, int, float) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_gated_delta_net_verify_f32_batch_n_skipfinal(
    const float*, const float*, const float*,
    const float*, const float*,
    float* const*, float* const*, float*,
    const int*, const int*,
    int, int, int, int, int, float) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_gated_delta_net_verify_f32_batch_n_replay(
    const float*, const float*, const float*,
    const float*, const float*,
    float* const*, const float* const*, const int*, float* const*, float*,
    const int*, const int*,
    int, int, int, int, int, float) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_gdn_replay_row_floats(int n_heads) {
    if (n_heads <= 0) return -1;
    const int raw = 3 * n_heads * 128 + 2 * n_heads;
    return (raw + 15) & ~15;
}

// ===========================================================================
// ESIMD MoE Batched Kernels (from esimd_moe_batched.cpp)
// ===========================================================================


LAIATH_API int laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused(
    const void*, const void*, const void*, const void*,
    const void*, const void*, const void*, const void*,
    const int*, const float*, float*,
    int, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered(
    const void* const*, const void* const*, const void* const*, const void* const*,
    const void* const*, const void* const*, const void* const*, const void* const*,
    const float*, float*,
    int, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch_scattered(
    const void* const*, const void* const*, const void* const*, const void* const*,
    const float*, float*, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_scattered(
    const void* const*, const void* const*, const void* const*, const void* const*,
    const float*, float*, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch_scattered(
    const void* const*, const void* const*,
    const float*, float*, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_scattered(
    const void* const*, const void* const*, const void* const*,
    const void* const*, const void* const*,
    const float*, float*, int, int, int) { submit_noop(); return 0; }

LAIATH_API int laiath_moe_scattered_weighted_accum_bf16(
    const float*, const float*, uint16_t*, int, int) { submit_noop(); return 0; }

LAIATH_API int laiath_esimd_dequant_matvec_q6_k_batched_perbatch(
    const void*, const int*, long long,
    const float*, float*, int, int, int) {
    submit_noop(); return 0;
}


LAIATH_API int laiath_esimd_dequant_matvec_q4_k_batched_perbatch(
    const void*, const int*, long long,
    const float*, float*, int, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_moe_gate_up_swiglu_kq_aos_m(
    const void*, const void*, const int*, long long, long long, int,
    const float*, float*, int, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_esimd_dequant_matvec_kq_aos_batched_perbatch(
    const void*, const int*, long long, int,
    const float*, float*, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_dequant_matvec_q3_k(
    const void*, const float*, float*, int, int) { submit_noop(); return 0; }


// --- BF16-output sister kernels (task #83) ---
LAIATH_API int laiath_esimd_rms_norm_bf16_out(
    const float*, const float*, unsigned short*, int, int, float) {
    submit_noop(); return 0;
}
LAIATH_API int laiath_esimd_swiglu_bf16_out(
    const float*, const float*, unsigned short*, int) {
    submit_noop(); return 0;
}
LAIATH_API int laiath_causal_scale_softmax_bf16_out(
    const float*, unsigned short*, int, int, int, int, float) {
    submit_noop(); return 0;
}
LAIATH_API int laiath_scale_softmax_bf16_out(
    const float*, unsigned short*, int, int, int, float) {
    submit_noop(); return 0;
}

// ===========================================================================
// Grammar Masking (from apply_token_bitmask.cpp)
// ===========================================================================

LAIATH_API int laiath_apply_token_bitmask(
    float*, const unsigned int*, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_esimd_apply_token_bitmask(
    float*, const unsigned int*, int, int) {
    submit_noop(); return 0;
}

// ===========================================================================
// TurboQuant Decompression
// ===========================================================================

LAIATH_API int laiath_turboquant_decompress_keys(
    const uint8_t*, const uint16_t*, uint16_t*, const float*,
    int, int, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_turboquant_decompress_values(
    const uint8_t*, const uint16_t*, uint16_t*, const float*,
    int, int, int, int) {
    submit_noop(); return 0;
}

// ===========================================================================
// TurboQuant Compression
// ===========================================================================

LAIATH_API int laiath_turboquant_compress_keys(
    const float*, uint8_t*, uint16_t*,
    int, int, int, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_turboquant_compress_values(
    const float*, uint8_t*, uint16_t*,
    int, int, int, int, int) {
    submit_noop(); return 0;
}

// ===========================================================================
// TurboQuant Paged Compression/Decompression
// ===========================================================================

LAIATH_API int laiath_turboquant_compress_keys_paged(
    const float*, uint8_t*, uint16_t*, const int32_t*,
    int, int, int, int, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_turboquant_compress_values_paged(
    const float*, uint8_t*, uint16_t*, const int32_t*,
    int, int, int, int, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_turboquant_decompress_keys_paged(
    const uint8_t*, const uint16_t*, const int32_t*, uint16_t*, const float*,
    int, int, int, int, int, int) {
    submit_noop(); return 0;
}

LAIATH_API int laiath_turboquant_decompress_values_paged(
    const uint8_t*, const uint16_t*, const int32_t*, uint16_t*, const float*,
    int, int, int, int, int, int) {
    submit_noop(); return 0;
}

// ===========================================================================
// oneDNN lifecycle (from onednn_ops.cpp)
// ===========================================================================
//
// Mock builds never compile onednn_ops.cpp (issue #1189), so laiath_gpu_reset
// (gpu_runtime.cpp) has no real definition to link against. Mock kernels never
// touch oneDNN state, so there is nothing to tear down here.
LAIATH_API void laiath_onednn_shutdown(void) {}

// qwen38 IQ (plan.md s7 K3): dequant_matvec_iq.cpp / prefill_gemm_quant.cpp.
LAIATH_API int laiath_dequant_matvec_iq4_xs(const void*, const float*, float*, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_dequant_matvec_iq4_nl(const void*, const float*, float*, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_dequant_matvec_iq3_s(const void*, const float*, float*, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_dequant_matvec_iq3_xxs(const void*, const float*, float*, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_dequant_iq_to_bf16(int, const void*, void*, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_dequant_iq_rows_f32(int, const void*, const int32_t*, float*, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_onednn_prefill_dense_iq_f32in(int, const void*, const float*, void*, int, int, int, int) { submit_noop(); return 0; }
// qwen4moe KD1: moe_iq4xs_rows.cpp / esimd_attention_qwen4moe_sparse_fa.cpp.
LAIATH_API int laiath_moe_iq4xs_gate_up_swiglu_rows_f32(const void*, const void*, long long, const float*, const int32_t*, float*, int, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_moe_iq4xs_gate_up_rows_bf16io(const void*, const void*, long long, const uint16_t*, const int32_t*, uint16_t*, uint16_t*, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_sparse_fa_m(const float*, const uint16_t*, const uint16_t*, const int32_t*, int, int, int, int, const int32_t*, int, int, int, int, int, int, float, float*, float*, float*) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_hc_bcde_decode(const float*, const uint16_t*, const uint16_t*, float*, float*, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_gdn_inproj_decode(const float*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, float*, float*, float*, float*, int, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_sparse_fa_gqa8_decode(const float*, const uint16_t*, const uint16_t*, const int32_t*, int, int, int, int, const int32_t*, int, int, int, int, float, float*, float*, float*, uint32_t*) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_moe_iq4xs_decode(const float*, const float*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const float*, float*, float*, int32_t*, float*, float*, float*, float*, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_moe_q4k_decode(const float*, const uint16_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const float*, float*, float*, int32_t*, float*, float*, float*, float*, float*, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_moe_q4k_rows_launch_mask(int) { return 7; }
LAIATH_API int laiath_q4m_idx_attn_rows_launch_mask(int) { return 15; }
LAIATH_API int laiath_qwen4moe_moe_q4k_decode_rows(const float*, const uint16_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const float*, float*, float*, int32_t*, float*, float*, float*, float*, float*, int, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_moe_iq4xs_decode_rows(const float*, const float*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const float*, float*, float*, int32_t*, float*, float*, float*, float*, int, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_gdn_core_decode(const float*, const float*, const float*, const float*, const float*, float*, const float*, const float*, const float*, const float*, const uint16_t*, const int8_t*, float*, float*, float*, float*, int, int, int, int, int, float*) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_gdn_inproj_rows(const float*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, float*, float*, float*, float*, int, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_gdn_core_rows(const float*, const float*, const float*, const float*, const float* const*, float* const*, const float* const*, float* const*, const float*, const float*, const float*, const float*, const uint16_t*, const int8_t*, float*, float*, float*, int, int, int, int, int) { submit_noop(); return 0; }
// qwen4exp GDN decode core over m rows (esimd_qwen4exp_gdn_core_rows.cpp); esimd_sigmoid launch-shape entry.
LAIATH_API int laiath_qwen4exp_gdn_core_rows(const float*, const uint16_t*, const uint16_t*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, float*, float*, float*, float* const*, float* const*, int, int, int, int, int, float, float) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4exp_gdn_core_rows_probe(const float*, const uint16_t*, const uint16_t*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, float*, float*, float*, float* const*, float* const*, int, int, int, int, int, float, float, float*) { submit_noop(); return 0; }
LAIATH_API int laiath_esimd_sigmoid_mode(const float*, float*, int, int) { submit_noop(); return 0; }
// qwen4exp perf round: hc steps B-E fused (esimd_hc_mix.cpp); RT2 router matvec and m-row top-k (element_wise.cpp).
LAIATH_API int laiath_esimd_hc_bcde_fused(const float*, const uint16_t*, const uint16_t*, float*, float*, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_matvec_f32_batched_rt2(const float*, const float*, float*, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_top_k_softmax_rows(const float*, int, int32_t*, float*, int, int, int) { submit_noop(); return 0; }
// qwen4moe MTP verify GDN core, one recurrence launch over m rows (esimd_qwen4moe_gdn_core1_rows.cpp).
// qwen4moe MTP verify FA glue over m rows (esimd_qwen4moe_fa_verify_glue.cpp).
LAIATH_API int laiath_qwen4moe_fa_verify_glue(int, const float*, float*, float*, float*, const float*, const float*, const float*, const int*, const int*, uint16_t*, uint16_t*, const int32_t*, int, int, int, int, int, int, int, int, float, float) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_gdn_core1_rows(const float*, const float*, const float*, const float*, const float* const*, float* const*, const float* const*, float* const*, const float*, const float*, const float*, const float*, const uint16_t*, const int8_t*, float*, float*, float*, int, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_gdn_core1_rows_lazy(const float*, const float*, const float*, const float*, const float* const*, float* const*, float*, float*, const float*, float*, int, int, int, const float*, const float*, const float*, const float*, const uint16_t*, const int8_t*, float*, float*, float*, int, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_gdn_core1_rows_lazy_sess(const float*, const float*, const float*, const float*, const float* const*, float* const*, float* const*, float* const*, const float* const*, float* const*, const int*, const int*, const int*, const int*, int, const float*, const float*, const float*, const float*, const uint16_t*, const int8_t*, float*, float*, float*, int, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_gdn_core1_rows_lazy_sess_dgpu(const float*, const float*, const float*, const float*, const float* const*, float* const*, float* const*, float* const*, const float* const*, float* const*, const int*, const int*, const int*, const int*, int, const float*, const float*, const float*, const float*, const uint16_t*, const int8_t*, float*, float*, float*, int, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_gdn_core1_chunk_dgpu(int) { return 0; }
LAIATH_API int laiath_qwen4moe_hc_mix_decode(int, float*, const float*, const float*, const float*, const uint16_t*, const uint16_t*, const uint16_t*, float*, float*, float*, int, int, int, float) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_fa_decode_glue(const float*, float*, float*, float*, const float*, const float*, const float*, const int*, const int*, uint16_t*, uint16_t*, const int32_t*, int, int, int, int, const float*, uint16_t*, int, int, int, int, float, float) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_moe_q5k_decode(const float*, const uint16_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, const int8_t*, const uint16_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const float*, float*, float*, int32_t*, float*, float*, float*, float*, float*, float*, uint32_t*, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_moe_q5k_decode_rows(const float*, const uint16_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, const int8_t*, const uint16_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const float*, float*, float*, int32_t*, float*, float*, float*, float*, float*, float*, uint32_t*, int, int, int, int, int) { submit_noop(); return 0; }
// qwen4moe MoE expert offload (task 12-10-qwen4-moe-offload-16g KD1): route / experts pairs of the *_rows.cpp files.
LAIATH_API int laiath_qwen4moe_moe_iq4xs_route(const float*, const float*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const float*, float*, int32_t*, float*, float*, float*, int, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_moe_iq4xs_experts(const float*, const uint8_t* const*, const uint16_t*, const int8_t*, float*, const int32_t*, const float*, float*, const float*, const float*, int, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_moe_q4k_route(const float*, const uint16_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const float*, float*, int32_t*, float*, float*, float*, float*, int, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_moe_q4k_experts(const uint8_t* const*, const uint16_t*, const int8_t*, float*, const int32_t*, const float*, float*, const float*, const float*, const float*, int, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_moe_q5k_route(const float*, const uint16_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const float*, float*, int32_t*, float*, float*, float*, float*, float*, uint32_t*, int, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_moe_q5k_experts(const uint8_t* const*, const uint16_t*, const int8_t*, float*, const int32_t*, const float*, float*, const float*, const float*, const float*, const float*, int, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_idx_attn_decode(const float*, const uint16_t*, const uint16_t*, const float*, const float*, uint16_t*, const int32_t*, int, int, int, const float*, const uint16_t*, const uint16_t*, int, int, int, int, int, int, int, int, float, float, float, float*, float*, uint32_t*) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_idx_attn_mrow(int, const float*, const uint16_t*, const uint16_t*, const float*, const float*, uint16_t*, const int32_t*, int, int, int, const float*, const uint16_t*, const uint16_t*, int, int, int, int, int, int, int, int, float, float, float, float*, float*, int, uint32_t*) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_moe_iq4_prefill(const float*, const float*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint8_t*, float*, void*, long long, int, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_moe_kq_prefill(const float*, const uint16_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint8_t*, float*, void*, long long, int, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_hc_q8_widen_bf16(const uint16_t*, const int8_t*, uint16_t*, int, int) { submit_noop(); return 0; }
// qwen4moe MTP verify LM head rows (esimd_qwen4moe_lm_head_rows.cpp).
LAIATH_API int laiath_qwen4moe_lm_head_rows_q8_0(const uint16_t*, const int8_t*, const float*, float*, int32_t*, int, int, int) { submit_noop(); return 0; }
// qwen4moe MTP draft LM head over a vocab subset (esimd_qwen4moe_draft_head_subset.cpp).
LAIATH_API int laiath_qwen4moe_draft_head_subset_q8_0(const uint16_t*, const int8_t*, const float*, int32_t*, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_hc_mix_mrow_q8(int, int, float*, const float*, const float*, const float*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, float*, float*, float*, int, int, int, float) { submit_noop(); return 0; }
// qwen4moe MTP verify m-row Q8_0 matvec (esimd_qwen4moe_q8_mrow.cpp).
LAIATH_API int laiath_qwen4moe_q8_0_mrow(const uint16_t*, const int8_t*, float*, int, const uint16_t*, const int8_t*, float*, int, const uint16_t*, const int8_t*, float*, int, const float*, int, int) { submit_noop(); return 0; }
// qwen4moe MTP block row kernels (qwen4moe_mtp_rows.cpp).
LAIATH_API int laiath_qwen4moe_q5k_mrow(const void*, const void*, const void*, const void*, const void*, float*, int, const void*, const void*, const void*, const void*, const void*, float*, int, const void*, const void*, const void*, const void*, const void*, float*, int, const float*, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_mtp_cat_rows(const float*, const float*, const float*, float*, int, int, int, float) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_rows_bcast_f32(float*, const float*, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_router_gate_rows(const float*, float*, int, const float*, float*, int, const float*, int, int) { submit_noop(); return 0; }
// qwen4moe MTP block all-Q5_K MoE (qwen4moe_mtp_moe.cpp).
LAIATH_API int laiath_qwen4moe_mtp_moe_q5k(const void* const*, const void* const*, const float*, const float*, const float*, float*, int, float*, int*, float*, float*, float*, float*, float*, float*, uint32_t*, int, int, int, int) { submit_noop(); return 0; }
// qwen4moe MTP draft LM head 4-bit coarse + Q8_0 rescore (esimd_qwen4moe_draft_head_q4r.cpp, round 6 dhq4).
LAIATH_API int laiath_qwen4moe_draft_head_q4r_q8_0(const uint16_t*, const int8_t*, const float*, int32_t*, int, int, float) { submit_noop(); return 0; }
// qwen4moe MTP verify state commit (esimd_qwen4moe_verify_commit.cpp, fagdn track).
LAIATH_API int laiath_qwen4moe_multi_copy_f32(const float* const*, float* const*, const int*, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_multi_copy_tab_f32(const float* const*, float* const*, const int*, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_idx_attn_mrow2(int, const float*, const uint16_t*, const uint16_t*, const float*, const float*, uint16_t*, const int32_t*, int, int, int, const float*, const uint16_t*, const uint16_t*, int, int, int, int, int, int, int, int, float, float, float, float*, float*, int, uint32_t*, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_moe_q5k_prefill(const float*, const uint16_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, const int8_t*, const uint16_t*, float*, void*, long long, int, int, int, int, int) { submit_noop(); return 0; }
// KD-18 part A: Q6_K / Q8_0 dense prefill entries with the trailing grain.
LAIATH_API int laiath_onednn_prefill_dense_q6_k_f32in(const void*, const void*, const void*, const void*, const float*, void*, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_onednn_prefill_dense_q8_0_f32in(const void*, const void*, const float*, void*, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_onednn_prefill_dense_q6_k(const void*, const void*, const void*, const void*, const void*, void*, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_onednn_prefill_dense_q8_0(const void*, const void*, const void*, void*, int, int, int, int) { submit_noop(); return 0; }

// qwen38 Q2_0 (plan.md s7 K1): esimd_q2_0.cpp.
LAIATH_API int laiath_esimd_dequant_matvec_q2_0(const void*, const float*, float*, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_esimd_dequant_matvec_q2_0_m(const void*, const float*, float*, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_esimd_dequant_matvec_q2_0_scattered_m(const void* const*, const float*, float*, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_esimd_ggemm_q2_0_bf16io_chunked(const int*, int, const void* const*, const void*, int64_t, const uint16_t*, uint16_t*, int, int) { submit_noop(); return 0; }

// qwen38 BF16-weight matvec / GEMM (plan.md s7 K4): esimd_bf16w_matvec.cpp.
LAIATH_API int laiath_bf16w_matvec_f32io_m(const void*, const float*, float*, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_bf16w_gemm_f32io(const void*, const float*, float*, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_bf16w_gemm_dpas_f32io(const void*, const float*, float*, int, int, int) { submit_noop(); return 0; }

// qwen4exp PLE mix (plan.md s7 K7): ple_mix.cpp.
LAIATH_API int laiath_ple_mix_f32(float*, const float*, float*, const float*, const float*, const float*, const uint16_t*, float*, float*, int, int, int, int, int, float) { submit_noop(); return 0; }
LAIATH_API int laiath_ple_mix_rows_snap_f32(float*, const float*, float*, const float*, const float*, const float*, const uint16_t*, float*, float*, int, int, int, int, int, float, float* const*, int) { submit_noop(); return 0; }
LAIATH_API int laiath_ple_mix_rows_snap_sess_f32(float*, const float*, float*, const float*, const float*, const float*, const uint16_t*, const float* const*, float* const*, float*, int, int, int, int, int, float) { submit_noop(); return 0; }

// qwen4exp indexer + sparse FA (plan.md s7 K6): esimd_attention_qwen4exp_indexer.cpp.
LAIATH_API int laiath_qwen4exp_idx_kwrite_pool_m(uint16_t*, const int32_t*, int, int, int, int, int, const float*, const float*, int, float, float) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4exp_idx_pool_m(uint16_t*, const int32_t*, int, int, int, int, int, const float*, int, float, float) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4exp_idx_q_prep_m(float*, const float*, int, int, int, float, float) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4exp_idx_score_m(const float*, const uint16_t*, const int32_t*, int, int, int, int, int, float*, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4exp_idx_select_m(const float*, int, int, int, int, int32_t*, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4exp_idx_score2_m(const float*, const uint16_t*, const int32_t*, int, int, int, int, int, float*, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4exp_idx_score3_m(const float*, const uint16_t*, const int32_t*, int, int, int, int, int, float*, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4exp_idx_score4_m(const float*, const uint16_t*, const int32_t*, int, int, int, int, int, float*, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4exp_idx_select2_m(const float*, int, int, int, int, int32_t*, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4exp_sparse_fa_m(const float*, const uint16_t*, const uint16_t*, const int32_t*, int, int, int, int, const int32_t*, int, int, int, int, int, int, float, float*, float*, float*) { submit_noop(); return 0; }

// qwen4exp hc mix (plan.md s7 K5): esimd_hc_mix.cpp.
LAIATH_API int laiath_esimd_hc_combine_norm(int, float*, const float*, const float*, const float*, const uint16_t*, float*, uint16_t*, float*, int, int, int, float) { submit_noop(); return 0; }
LAIATH_API int laiath_esimd_hc_lowrank_act(float*, uint16_t*, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_esimd_hc_pre(const float*, const float*, float*, uint16_t*, int, int, int) { submit_noop(); return 0; }

// mocks of the origin/main row kernels (sycl/dgpu_*.cpp).
LAIATH_API int laiath_qwen4moe_moe_q4k_rows_launch_mask_dgpu(int) { return 7; }
LAIATH_API int laiath_qwen4moe_moe_q4k_decode_rows_dgpu(const float*, const uint16_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const float*, float*, float*, int32_t*, float*, float*, float*, float*, float*, int, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_moe_iq4xs_decode_rows_dgpu(const float*, const float*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const float*, float*, float*, int32_t*, float*, float*, float*, float*, int, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_moe_q5k_decode_rows_dgpu(const float*, const uint16_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, const int8_t*, const uint16_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const float*, float*, float*, int32_t*, float*, float*, float*, float*, float*, float*, uint32_t*, int, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_gdn_inproj_rows_dgpu(const float*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, float*, float*, float*, float*, int, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_fa_verify_glue_dgpu(int, const float*, float*, float*, float*, const float*, const float*, const float*, const int*, const int*, uint16_t*, uint16_t*, const int32_t*, int, int, int, int, int, int, int, int, float, float) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_lm_head_rows_q8_0_dgpu(const uint16_t*, const int8_t*, const float*, float*, int32_t*, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_lm_head_rows_q8_0_dpas_dgpu(const uint16_t*, const int8_t*, const float*, float*, int32_t*, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_q8_0_dpas_rows_bf16in_dgpu(const void*, const void*, const uint16_t*, float*, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_q8_0_dpas_rows_bf16io_f32_dgpu(const void*, const void*, const uint16_t*, uint16_t*, float*, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_q8_0_dpas_rows_bf16in_kv_dgpu(const void*, const void*, const void*, const void*, const uint16_t*, float*, float*, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_hc_mix_mrow_q8_dgpu(int, int, float*, const float*, const float*, const float*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, float*, float*, float*, int, int, int, float) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_q5k_mrow_dgpu(const void*, const void*, const void*, const void*, const void*, float*, int, const void*, const void*, const void*, const void*, const void*, float*, int, const void*, const void*, const void*, const void*, const void*, float*, int, const float*, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_mtp_moe_q5k_dgpu(const void* const*, const void* const*, const float*, const float*, const float*, float*, int, float*, int*, float*, float*, float*, float*, float*, float*, uint32_t*, int, int, int, int) { submit_noop(); return 0; }
LAIATH_API int laiath_qwen4moe_draft_head_subset_q8_0_dgpu(const uint16_t*, const int8_t*, const float*, int32_t*, int, int, int, int) { submit_noop(); return 0; }

} // extern "C"
