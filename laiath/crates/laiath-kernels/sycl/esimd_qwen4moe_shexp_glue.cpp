// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe prefill shared-expert glue (moe_shexp_q8, LAIATH_Q4M_SHEXP_GLUE != 0). New symbols only.
//   laiath_qwen4moe_swiglu_bf16      : RNE_bf16(silu(gate) * up), the laiath_esimd_swiglu math (EPT 64 chunks, same
//                                      tail) followed by the RNE staging the down GEMM did: bit-identical bf16 input
//                                      of the down GEMM, without the f32 act round trip and the staging launch;
//   laiath_qwen4moe_rowdot_sigmoid   : out[t] = 1 / (1 + exp(-dot(x[t, :], w))) for the shared-expert gate
//                                      (replaces laiath_matvec_f32_batched with nrows 1 + laiath_esimd_sigmoid).
//                                      One sub-group per row, 16 rows per work-group, fixed summation order
//                                      (lane-strided float4 partials, then a fixed xor butterfly): deterministic,
//                                      not bit-identical to the old dot (different order).
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <exception>
#include "ffi.h"

extern sycl::queue& get_queue();

#define Q4M_SHG_CATCH(name)                                                          \
  catch (const sycl::exception& e) {                                                 \
    std::fprintf(stderr, "[LAIATH] " name ": %s\n", e.what());                        \
    return -1;                                                                       \
  } catch (const std::exception& e) {                                                \
    std::fprintf(stderr, "[LAIATH] " name ": %s\n", e.what());                        \
    return -2;                                                                       \
  } catch (...) {                                                                    \
    std::fprintf(stderr, "[LAIATH] " name ": unknown foreign exception\n");           \
    return -3;                                                                       \
  }

namespace {
inline uint16_t q4m_shg_rne_scalar(float f) {
  const uint32_t u = sycl::bit_cast<uint32_t>(f);
  return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
}  // namespace

extern "C" LAIATH_API int laiath_qwen4moe_swiglu_bf16(const float* gate, const float* up, uint16_t* dst, int n) {
  if (!gate || !up || !dst || n <= 0) return -4;
  try {
    constexpr int EPT = 64;  // as esimd_elementwise.cpp laiath_esimd_swiglu
    const int nthreads = (n + EPT - 1) / EPT;
    get_queue().parallel_for(sycl::range<1>(nthreads), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
      using namespace sycl::ext::intel::esimd;
      const int base = (int)idx[0] * EPT;
      if (base + EPT <= n) {
        simd<float, EPT> g = block_load<float, EPT>(gate + base);
        simd<float, EPT> u = block_load<float, EPT>(up + base);
        simd<float, EPT> silu_g = g / (1.0f + exp(-g));
        simd<float, EPT> a = silu_g * u;
        simd<uint32_t, EPT> b = a.template bit_cast_view<uint32_t>();
        b = (b + 0x7FFFu + ((b >> 16) & 1)) >> 16;
        block_store<uint16_t, EPT>(dst + base, convert<uint16_t>(b));
      } else {
        for (int i = base; i < n; i++) {
          const float gi = gate[i];
          dst[i] = q4m_shg_rne_scalar((gi / (1.0f + sycl::exp(-gi))) * up[i]);
        }
      }
    });
    return 0;
  }
  Q4M_SHG_CATCH("qwen4moe_swiglu_bf16")
}

namespace {
// WA: w is 16-byte aligned (float4 loads); else 4 scalar loads per chunk (same values, same order).
template <bool WA>
void q4m_rowdot_sigmoid_launch(const float* x, const float* w, float* out, int m, int k) {
  constexpr int SG = 16, RPW = 16;
  const size_t groups = ((size_t)m + RPW - 1) / RPW;
  get_queue().parallel_for(
      sycl::nd_range<1>(sycl::range<1>(groups * RPW * SG), sycl::range<1>(RPW * SG)),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group();
        const size_t row = it.get_group(0) * RPW + sg.get_group_linear_id();
        const int lane = (int)sg.get_local_linear_id();
        const bool live = row < (size_t)m;
        float s = 0.f;
        if (live) {
          const sycl::float4* xr = reinterpret_cast<const sycl::float4*>(x + row * (size_t)k);
          sycl::float4 acc{0.f, 0.f, 0.f, 0.f};
          for (int j = lane; j < k / 4; j += SG) {
            sycl::float4 wv;
            if constexpr (WA) {
              wv = reinterpret_cast<const sycl::float4*>(w)[j];
            } else {
              wv = sycl::float4{w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]};
            }
            acc += xr[j] * wv;
          }
          s = (acc.x() + acc.y()) + (acc.z() + acc.w());
        }
        for (int off = SG / 2; off > 0; off >>= 1) s += sycl::permute_group_by_xor(sg, s, off);
        if (live && lane == 0) out[row] = 1.0f / (1.0f + sycl::exp(-s));
      });
}
}  // namespace

extern "C" LAIATH_API int laiath_qwen4moe_rowdot_sigmoid(const float* x, const float* w, float* out, int m, int k) {
  // x rows are read as float4: x 16-byte aligned and k % 64 == 0 (else -4); w may be any 4-byte aligned view.
  if (!x || !w || !out || m <= 0 || k <= 0 || (k % 64) != 0 || ((uintptr_t)x & 15) != 0) return -4;
  try {
    if (((uintptr_t)w & 15) == 0) q4m_rowdot_sigmoid_launch<true>(x, w, out, m, k);
    else q4m_rowdot_sigmoid_launch<false>(x, w, out, m, k);
    return 0;
  }
  Q4M_SHG_CATCH("qwen4moe_rowdot_sigmoid")
}


// laiath_qwen4moe_hc_lowrank_act_sk: lo = silu((p_0 + p_1 + ... + p_{kg-1}) / hc) over n = ntok * low_rank, the
// kg split-K partials of the HC down GEMM (stride n) summed in index order, + RNE bf16 copy: the
// laiath_esimd_hc_lowrank_act math on the summed value (writes lo; reads only the partials).
extern "C" LAIATH_API int laiath_qwen4moe_hc_lowrank_act_sk(const float* part, float* lo, uint16_t* lo_bf16, int n,
                                                           int kg, int hc) {
  if (!part || !lo || !lo_bf16 || n <= 0 || kg < 1 || kg > 8 || hc <= 0) return -4;
  try {
    constexpr int EPT = 32;
    const float inv_hc = 1.0f / (float)hc;
    const int nthreads = (n + EPT - 1) / EPT;
    get_queue().parallel_for(sycl::range<1>(nthreads), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
      using namespace sycl::ext::intel::esimd;
      const int base = (int)idx[0] * EPT;
      if (base + EPT <= n) {
        simd<float, EPT> s = block_load<float, EPT>(part + base);
        for (int g = 1; g < kg; ++g) s += block_load<float, EPT>(part + (size_t)g * n + base);
        simd<float, EPT> x = s * inv_hc;
        simd<float, EPT> y = x / (1.0f + exp(-x));
        block_store<float, EPT>(lo + base, y);
        simd<uint32_t, EPT> b = y.template bit_cast_view<uint32_t>();
        b = (b + 0x7FFFu + ((b >> 16) & 1)) >> 16;
        block_store<uint16_t, EPT>(lo_bf16 + base, convert<uint16_t>(b));
      } else {
        for (int i = base; i < n; i++) {
          float s = part[i];
          for (int g = 1; g < kg; ++g) s += part[(size_t)g * n + i];
          const float x = s * inv_hc;
          const float y = x / (1.0f + sycl::exp(-x));
          lo[i] = y;
          lo_bf16[i] = q4m_shg_rne_scalar(y);
        }
      }
    });
    return 0;
  }
  Q4M_SHG_CATCH("qwen4moe_hc_lowrank_act_sk")
}
