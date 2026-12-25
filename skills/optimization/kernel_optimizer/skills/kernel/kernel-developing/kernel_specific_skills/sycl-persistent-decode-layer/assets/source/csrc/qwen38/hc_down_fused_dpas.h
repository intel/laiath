// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../xpu/gemv/xe_2/fp8_gemv.hpp"
#include <sycl/ext/intel/math/imf_fp_conversions.hpp>

namespace vllm::qwen38::hc_down_dpas {
using half = sycl::half;
namespace gemv = vllm::fp8_gemv;
constexpr int W = 10240, R = 320, N = 336, SG = 16;
struct Parameters {
  const half *input, *weight;
  half* output;
  int m;
};

template <int MP, int KS, int Width = W>
[[clang::always_inline]] inline void project(
    sycl::nd_item<1> item,
    Parameters p,
    int feature,
    int split,
    float* partial) {
#ifdef __SYCL_DEVICE_ONLY__
  const int lane = item.get_sub_group().get_local_linear_id();
  using D = gemv::Dpas<MP, half>;
  typename D::C acc;
  #pragma unroll
  for (int row = 0; row < MP; ++row)
    gemv::vset<MP>(acc, row, 0.0f);
  for (int kb = split * 16; kb < Width; kb += KS * 16) {
    cute::intel::int8 b{};
    const cute::intel::coord_t bc = {kb / 2, feature};
    cute::detail::XeSubgroup2DBlockLoadTranspose<4, 8, 16, 1>{}(
        p.weight, Width * 2, N, Width * 2, bc, &b);
    typename D::A a;
    const cute::intel::coord_t ac = {kb, 0};
    cute::detail::XeSubgroup2DBlockLoad<2, 16, MP, 1>{}(
        p.input, Width * 2, p.m, Width * 2, ac, &a);
    D::mma(acc, a, b);
  }
  #pragma unroll
  for (int row = 0; row < MP; ++row)
    partial[(split * MP + row) * SG + lane] = gemv::vget<MP>(acc, row);
#endif
}

template <int MP, int KS>
[[clang::always_inline]] inline void finish(
    sycl::nd_item<1> item,
    Parameters p,
    int feature,
    int split,
    const float* partial) {
  const int lane = item.get_sub_group().get_local_linear_id();
  for (int row = split; row < p.m; row += KS) {
    float sum = 0;
#pragma unroll
    for (int s = 0; s < KS; ++s)
      sum += partial[(s * MP + row) * SG + lane];
    volatile uint16_t bits =
        sycl::bit_cast<uint16_t>(sycl::ext::intel::math::float2half_rn(sum));
    half value = sycl::bit_cast<half>(uint16_t(bits));
    if (feature + lane < R) {
      volatile uint16_t scaled_bits = sycl::bit_cast<uint16_t>(
          sycl::ext::intel::math::float2half_rn(float(value) * .25f));
      const float z = float(sycl::bit_cast<half>(uint16_t(scaled_bits)));
      value = half(z * (1.0f / (1.0f + sycl::exp(-z))));
    }
    p.output[row * N + feature + lane] = value;
  }
}
}  // namespace vllm::qwen38::hc_down_dpas
