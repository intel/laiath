// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe prefill FA-layer glue (fa_indexer_prefill, LAIATH_Q4M_FA_GLUE != 0). New symbols only; every
// result is bit-identical to the chain it replaces:
//   laiath_qwen4moe_f32_to_bf16_rne   : RNE f32 -> bf16 (as pgq_stage_input_f32_to_bf16 / bf16w_stage_rne), so
//                                       ONE staged copy of the normed hidden feeds the q+gate / k / v Q8_0 GEMMs
//                                       (bf16-in pgq entry) and the indexer bf16-weight GEMMs instead of one
//                                       staging per GEMM (and per 256-row grain tile on the indexer);
//   laiath_qwen4moe_fa_q_rmsrope_qg   : laiath_rms_norm_rope_neox_per_head_mrope on the q half of the interleaved
//                                       q+gate projection ([t][head][q 256 | gate 256]), writing contiguous q:
//                                       replaces laiath_interleaved_split + the q rms/rope launch (same math,
//                                       copied from element_wise.cpp; only the input row stride differs);
//   laiath_qwen4moe_fa_gate_bf16      : RNE_bf16(o * sigmoid(gate)) with gate read in place from the q+gate
//                                       buffer: replaces laiath_esimd_sigmoid + laiath_esimd_mul + the o-proj
//                                       f32 -> bf16 staging (same ops, same order);
//   laiath_qwen4moe_bf16w_gemm_bf16in : the grain-G tile schedule of laiath_bf16w_gemm_f32io (grain > 0, m >= G)
//                                       on an already RNE-staged bf16 input (no per-tile staging).
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include "ffi.h"

extern sycl::queue& get_queue();
extern "C" int laiath_onednn_matmul_bf16_batched_bt_det(const void* a_bf16, const void* b_bf16, float* c, int batch,
                                                        int M, int K, int N);

namespace q4m_fa_glue {
using namespace sycl::ext::intel::esimd;
constexpr int HD = 256, NR = 64, HR = NR / 2;
constexpr int ROPE_PH_WG = 16;  // as element_wise.cpp rope_ph_nd_range (launch-shape invariant)
inline sycl::nd_range<1> rope_ph_nd_range(int total) {
  const size_t g = (size_t)((total + ROPE_PH_WG - 1) / ROPE_PH_WG) * ROPE_PH_WG;
  return sycl::nd_range<1>(sycl::range<1>(g), sycl::range<1>(ROPE_PH_WG));
}
}  // namespace q4m_fa_glue

#define Q4M_GLUE_CATCH(name)                                                        \
  catch (const sycl::exception& e) {                                                \
    std::fprintf(stderr, "[LAIATH] " name ": %s\n", e.what());                       \
    return -1;                                                                      \
  }                                                                                 \
  catch (const std::exception& e) {                                                 \
    std::fprintf(stderr, "[LAIATH] " name ": %s\n", e.what());                       \
    return -2;                                                                      \
  }                                                                                 \
  catch (...) {                                                                     \
    std::fprintf(stderr, "[LAIATH] " name ": unknown foreign exception\n");          \
    return -3;                                                                      \
  }

// dst[i] = RNE_bf16(x[i]), n % 16 == 0 (same bit formula as bf16w_stage_rne; equals sycl bfloat16(float) for
// finite x).
extern "C" LAIATH_API int laiath_qwen4moe_f32_to_bf16_rne(const float* x, uint16_t* dst, long long n) {
  if (!x || !dst || n <= 0 || (n % 16) != 0) return -4;
  try {
    get_queue().parallel_for(sycl::range<1>((size_t)(n / 16)), [=](sycl::id<1> i) SYCL_ESIMD_KERNEL {
      using namespace sycl::ext::intel::esimd;
      const size_t o = (size_t)i[0] * 16;
      simd<float, 16> v = block_load<float, 16>(x + o);
      simd<uint32_t, 16> u = v.template bit_cast_view<uint32_t>();
      simd<uint32_t, 16> lsb = (u >> 16) & 1;
      u = (u + 0x7FFFu + lsb) >> 16;
      block_store<uint16_t, 16>(dst + o, convert<uint16_t>(u));
    });
    return 0;
  }
  Q4M_GLUE_CATCH("qwen4moe_f32_to_bf16_rne")
}

// laiath_rms_norm_rope_neox_per_head_mrope with the input head rows at qg + (t * n_heads + head) * 2 * 256 (the q
// half of [q | gate] per head); dst contiguous [t][head][256]. head_dim 256, n_rot 64 only.
template <bool B16>
static int q4m_fa_q_rmsrope_qg_impl(const float* qg, const float* weight, const int* positions,
                                                          const int* mrope_section, void* dst_v, int n_tokens,
                                                          int n_heads, int head_dim, int n_rot, float theta_base,
                                                          float eps) {
  using namespace q4m_fa_glue;
  if (head_dim != HD || n_rot != NR || n_tokens < 1 || n_heads < 1 || !qg || !weight || !positions ||
      !mrope_section || !dst_v)
    return -4;
  try {
    auto& q = get_queue();
    const int total = n_tokens * n_heads;
    const float inv_hd = 1.0f / (float)HD;
    float* dst = (float*)dst_v;
    uint16_t* dstb = (uint16_t*)dst_v;
    q.submit([&](sycl::handler& h) {
      h.parallel_for(rope_ph_nd_range(total), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        using namespace sycl::ext::intel::esimd;
        const int g = (int)it.get_global_id(0);
        if (g >= total) return;
        const int t = g / n_heads;
        const int head = g % n_heads;
        const float* x_row = qg + (size_t)(t * n_heads + head) * (2 * HD);
        simd<float, HD> v;
#pragma unroll
        for (int c = 0; c < HD / 64; c++) v.template select<64, 1>(c * 64) = block_load<float, 64>(x_row + c * 64);
        float ss = detail::sum<float, float, HD>(v * v);
        float scale = 1.0f / sycl::sqrt(ss * inv_hd + eps);
        simd<float, HD> w;
#pragma unroll
        for (int c = 0; c < HD / 64; c++) w.template select<64, 1>(c * 64) = block_load<float, 64>(weight + c * 64);
        v = v * scale * w;
        const int sec0 = mrope_section[0];
        const int sec1 = mrope_section[1];
        const int sec2 = mrope_section[2];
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
        float pT = (float)positions[0 * n_tokens + t];
        float pH = (float)positions[1 * n_tokens + t];
        float pW = (float)positions[2 * n_tokens + t];
        simd<float, HR> pos_vec(pT);
        pos_vec.merge(simd<float, HR>(pH), axis_vec == 1);
        pos_vec.merge(simd<float, HR>(pW), axis_vec == 2);
        float log_theta = sycl::log(theta_base);
        simd<float, HR> i_idx(0.0f, 1.0f);
        simd<float, HR> log_freq = (-2.0f / (float)NR) * i_idx * log_theta;
        simd<float, HR> freq = pos_vec * exp(log_freq);
        simd<float, HR> cos_v = cos(freq);
        simd<float, HR> sin_v = sin(freq);
        simd<float, HR> lo = v.template select<HR, 1>(0);
        simd<float, HR> hi = v.template select<HR, 1>(HR);
        v.template select<HR, 1>(0) = lo * cos_v - hi * sin_v;
        v.template select<HR, 1>(HR) = lo * sin_v + hi * cos_v;
        if constexpr (B16) {  // RNE bf16 (= the FA kernel's f32 -> bf16 rounding of q for finite values)
          uint16_t* dst_row = dstb + (size_t)(t * n_heads + head) * HD;
          simd<uint32_t, HD> u = v.template bit_cast_view<uint32_t>();
          simd<uint32_t, HD> lsb = (u >> 16) & 1;
          u = (u + 0x7FFFu + lsb) >> 16;
          simd<uint16_t, HD> o = convert<uint16_t>(u);
#pragma unroll
          for (int c = 0; c < HD / 64; c++) block_store<uint16_t, 64>(dst_row + c * 64, o.template select<64, 1>(c * 64));
        } else {
          float* dst_row = dst + (size_t)(t * n_heads + head) * HD;
#pragma unroll
          for (int c = 0; c < HD / 64; c++) block_store<float, 64>(dst_row + c * 64, v.template select<64, 1>(c * 64));
        }
      });
    });
    return 0;
  }
  Q4M_GLUE_CATCH("qwen4moe_fa_q_rmsrope_qg")
}

extern "C" LAIATH_API int laiath_qwen4moe_fa_q_rmsrope_qg(const float* qg, const float* weight, const int* positions,
                                                          const int* mrope_section, float* dst, int n_tokens,
                                                          int n_heads, int head_dim, int n_rot, float theta_base,
                                                          float eps) {
  return q4m_fa_q_rmsrope_qg_impl<false>(qg, weight, positions, mrope_section, dst, n_tokens, n_heads, head_dim, n_rot,
                                         theta_base, eps);
}

// As laiath_qwen4moe_fa_q_rmsrope_qg, q written as RNE bf16 (the FA v2 gated kernel's q input).
extern "C" LAIATH_API int laiath_qwen4moe_fa_q_rmsrope_qg_bf16(const float* qg, const float* weight,
                                                               const int* positions, const int* mrope_section,
                                                               uint16_t* dst, int n_tokens, int n_heads, int head_dim,
                                                               int n_rot, float theta_base, float eps) {
  return q4m_fa_q_rmsrope_qg_impl<true>(qg, weight, positions, mrope_section, dst, n_tokens, n_heads, head_dim, n_rot,
                                        theta_base, eps);
}

// out_bf16[r][d] = RNE_bf16(o[r][d] * (1 / (1 + exp(-gate[r][d])))) for rows r = t * n_heads + head, d < 256, gate
// at qg + r * 512 + 256 (the gate half). The f32 product is the one laiath_esimd_sigmoid + laiath_esimd_mul make.
extern "C" LAIATH_API int laiath_qwen4moe_fa_gate_bf16(const float* o, const float* qg, uint16_t* out_bf16, int rows) {
  using namespace q4m_fa_glue;
  if (!o || !qg || !out_bf16 || rows < 1) return -4;
  try {
    get_queue().parallel_for(sycl::range<1>((size_t)rows * 4), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
      using namespace sycl::ext::intel::esimd;
      const size_t r = (size_t)id[0] >> 2, c = ((size_t)id[0] & 3) * 64;
      simd<float, 64> g = block_load<float, 64>(qg + r * (2 * HD) + HD + c);
      simd<float, 64> v = block_load<float, 64>(o + r * HD + c);
      simd<float, 64> s = 1.0f / (1.0f + exp(-g));
      simd<float, 64> y = s * v;
      simd<uint32_t, 64> u = y.template bit_cast_view<uint32_t>();
      simd<uint32_t, 64> lsb = (u >> 16) & 1;
      u = (u + 0x7FFFu + lsb) >> 16;
      block_store<uint16_t, 64>(out_bf16 + r * HD + c, convert<uint16_t>(u));
    });
    return 0;
  }
  Q4M_GLUE_CATCH("qwen4moe_fa_gate_bf16")
}

// The m >= G branch of bf16w_gemm_grain_locked (esimd_bf16w_matvec.cpp) on a staged bf16 input: tiles at rows
// 0, G, 2G, ..., the last at m - G (overlap, same bits). Requires m >= G > 0; else -4 (callers keep the f32 path).
extern "C" LAIATH_API int laiath_qwen4moe_bf16w_gemm_bf16in(const void* weight, const uint16_t* input_bf16,
                                                            float* output, int m, int nrows, int ncols, int G) {
  if (!weight || !input_bf16 || !output || G <= 0 || m < G || nrows < 1 || ncols < 1) return -4;
  static const int g_override = [] { const char* e = laiath_diag_getenv("LAIATH_BF16W_GRAIN"); return e ? std::atoi(e) : 0; }();
  if (g_override > 0) return -4;  // the A/B grain override is only implemented on the f32 path
  try {
    const int tiles = (m + G - 1) / G;
    for (int t = 0; t < tiles; ++t) {
      const size_t r0 = (t == tiles - 1) ? (size_t)(m - G) : (size_t)t * G;
      const int rc = laiath_onednn_matmul_bf16_batched_bt_det(input_bf16 + r0 * ncols, weight, output + r0 * nrows, 1,
                                                              G, ncols, nrows);
      if (rc != 0) return rc;
    }
    return 0;
  }
  Q4M_GLUE_CATCH("qwen4moe_bf16w_gemm_bf16in")
}
