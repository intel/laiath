// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../xpu/gemv/xe_2/fp8_gemv.hpp"
#include <sycl/ext/intel/math/imf_fp_conversions.hpp>

namespace vllm::qwen38::hc_up_dpas {
using half = sycl::half;
namespace gemv = vllm::fp8_gemv;
constexpr int H = 2560, R = 320, W = 10240, SG = 16;
struct Parameters {
  const half *input, *weight, *normed;
  half* output;
  int m, stride;
};

template <int Hidden = H>
[[clang::always_inline]] inline cute::intel::int8
read_weight(Parameters p, int feature, int branch, int kb) {
  cute::intel::int8 b{};
#ifdef __SYCL_DEVICE_ONLY__
  const cute::intel::coord_t bc = {kb / 2, branch * Hidden + feature};
  cute::detail::XeSubgroup2DBlockLoadTranspose<4, 8, 16, 1>{}(
      p.weight, R * 2, 4 * Hidden, R * 2, bc, &b);
#endif
  return b;
}

template <int MP, int KS, int Prefix = 0, int Hidden = H>
[[clang::always_inline]] inline void project(
    sycl::nd_item<1> item,
    Parameters p,
    int feature,
    int logical_subgroup,
    float* partial,
    const cute::intel::int8* prefetched = nullptr) {
  static_assert(Prefix >= 0 && Prefix <= R / (KS * 16));
#ifdef __SYCL_DEVICE_ONLY__
  using D = gemv::Dpas<MP, half>;
  const auto sg = item.get_sub_group();
  const int lane = sg.get_local_linear_id();
  const int branch = logical_subgroup / KS, split = logical_subgroup % KS;
  typename D::C acc;
  #pragma unroll
  for (int row = 0; row < MP; ++row)
    gemv::vset<MP>(acc, row, 0.0f);
  // Keep both the DPAS accumulation order and the 2D input layout unchanged.
  // A fused caller may move only these independent B loads before readiness.
  #pragma unroll
  for (int tile = 0; tile < Prefix; ++tile) {
    typename D::A a;
    const cute::intel::coord_t ac = {split * 16 + tile * KS * 16, 0};
    cute::detail::XeSubgroup2DBlockLoad<2, 16, MP, 1>{}(
        p.input, R * 2, p.m, p.stride * 2, ac, &a);
    D::mma(acc, a, prefetched[tile]);
  }
  for (int kb = split * 16 + Prefix * KS * 16; kb < R; kb += KS * 16) {
    typename D::A a;
    const cute::intel::coord_t ac = {kb, 0};
    cute::detail::XeSubgroup2DBlockLoad<2, 16, MP, 1>{}(
        p.input, R * 2, p.m, p.stride * 2, ac, &a);
    const auto b = read_weight<Hidden>(p, feature, branch, kb);
    D::mma(acc, a, b);
  }
  #pragma unroll
  for (int row = 0; row < MP; ++row)
    partial[((branch * KS + split) * MP + row) * SG + lane] =
        gemv::vget<MP>(acc, row);
#endif
}

template <int MP, int KS>
[[clang::always_inline]] inline void
mix(sycl::nd_item<1> item,
    Parameters p,
    int feature,
    int logical_subgroup,
    const float* partial) {
  const int lane = item.get_sub_group().get_local_linear_id();
  for (int row = logical_subgroup; row < p.m; row += 4 * KS) {
    float mixed = 0;
#pragma unroll
    for (int stream = 0; stream < 4; ++stream) {
      float sum = 0;
#pragma unroll
      for (int s = 0; s < KS; ++s)
        sum += partial[((stream * KS + s) * MP + row) * SG + lane];
      volatile uint16_t boundary =
          sycl::bit_cast<uint16_t>(sycl::ext::intel::math::float2half_rn(sum));
      const float gate = float(sycl::bit_cast<half>(uint16_t(boundary)));
      mixed += float(p.normed[row * W + stream * H + feature + lane]) *
               (1.0f / (1.0f + sycl::exp(-gate)));
    }
    p.output[row * H + feature + lane] = half(mixed * .25f);
  }
}
}  // namespace vllm::qwen38::hc_up_dpas
