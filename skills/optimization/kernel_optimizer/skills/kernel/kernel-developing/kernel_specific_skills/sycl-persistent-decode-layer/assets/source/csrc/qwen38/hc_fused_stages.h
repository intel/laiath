// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "qwen38/hc_fused_cooperative.h"
#include "qwen38/hc_norm_m1_manual.h"
#include "qwen38/hc_down_fused_dpas.h"
#include "qwen38/hc_up_fused_dpas.h"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/group_local_memory.hpp>
namespace vllm::qwen38::fused_hc {
using half = sycl::half;
namespace sx = sycl::ext::oneapi::experimental;
constexpr int H = 2560, W = 10240, R = 320, D = 336, SG = 16;
constexpr auto LoadProperties = sx::properties{
    sx::data_placement_striped,
    sx::contiguous_memory,
    sx::full_group,
    sx::alignment<4>};
template <int N>
[[clang::always_inline]] inline sycl::vec<half, N>
load(sycl::sub_group sg, const half* p) {
  sycl::vec<uint32_t, N / 2> packed;
  auto ptr =
      sycl::address_space_cast<
          sycl::access::address_space::global_space,
          sycl::access::decorated::yes>(reinterpret_cast<const uint32_t*>(p))
          .get_decorated();
  sx::group_load(sg, ptr, packed, LoadProperties);
  return sycl::bit_cast<sycl::vec<half, N>>(packed);
}
[[clang::always_inline]] inline float sigmoid(float x) {
  return 1.0f / (1.0f + sycl::exp(-x));
}
using Count = sycl::atomic_ref<
    uint32_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::device,
    sycl::access::address_space::global_space>;
struct Parameters {
  const half *hidden, *block, *injection, *norm_weight, *down_weight,
      *up_weight;
  half *combined, *normed, *down, *mixed;
  uint32_t *sync, *status;
  int64_t injection_stride;
  float eps;
  int m;
};
struct Scratch {
  float partial[128];
};

// Match the native WG512 norm tree. The other half of the cohort participates
// in all workgroup barriers but does not change the reduction.
[[clang::always_inline]] inline void
norm(sycl::nd_item<1> item, Parameters p, Scratch* scratch) {
  const int tid = item.get_local_linear_id(), bid = item.get_group_linear_id();
  const int row = p.m == 1 ? 0 : bid / 4;
  const int branch = p.m == 1 ? bid / 5 : bid % 4;
  const int tile = p.m == 1 ? bid % 5 : -1;
  const bool active = tid < 512 && (p.m == 1 ? bid < 20 : bid < p.m * 4);
  float feedback[5] = {};
  if (active) {
    const int offset = row * W + branch * H;
    const float scale =
        2.0f *
        sigmoid(float(p.injection[row * p.injection_stride + branch]) * .25f);
    float sum_sq = 0;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const int col = tid + i * 512;
      const auto value = vllm::qwen38::hc::manual_norm::round_feedback(
          float(p.hidden[offset + col]) +
          float(p.block[row * H + col]) * scale);
      feedback[i] = value.value;
      sum_sq += value.value * value.value;
      if (tile < 0 || i == tile)
        p.combined[offset + col] = sycl::bit_cast<half>(value.bits);
    }
    const float sg_sum = sycl::reduce_over_group(
        item.get_sub_group(), sum_sq, sycl::plus<float>());
    if (tid % SG == 0) scratch->partial[tid / SG] = sg_sum;
  }
  item.barrier(sycl::access::fence_space::local_space);
  if (active) {
    const int lane = tid % SG, offset = row * W + branch * H;
    const float pair = scratch->partial[lane] + scratch->partial[lane + SG];
    const float total = sycl::reduce_over_group(
        item.get_sub_group(), pair, sycl::plus<float>());
    const float inv = sycl::rsqrt(total / float(H) + p.eps);
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const int col = tid + i * 512;
      if (tile < 0 || i == tile)
        p.normed[offset + col] = half(
            feedback[i] * inv *
            (1.0f + float(p.norm_weight[branch * H + col])));
    }
  }
}

constexpr int Groups = 64, Local = 512, Coordinator = 63;
constexpr int DownGroups = 21, UpGroups = 40, UpFirst = DownGroups;
constexpr int NormReady = Groups * 16, NormGate = (Groups + 32) * 16;
constexpr int DownReady = NormGate + 16;
constexpr int DownGate = DownReady + DownGroups * 16;

[[clang::always_inline]] inline void
wait_ready(Parameters p, int index, uint32_t epoch, uint32_t diagnostic) {
  unsigned polls = 0;
  while (int32_t(Count(p.sync[index]).load() - epoch) < 0) {
    if (++polls == (1U << 24)) {
      uint32_t empty = 0;
      Count(*p.status).compare_exchange_strong(empty, diagnostic);
    }
    if ((polls & 31U) == 0)
      sycl::atomic_fence(
          sycl::memory_order::acquire, sycl::memory_scope::device);
  }
  sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
}

template <int MP>
class HCRolesDpasKernel;
template <int MP>
struct RolesBody {
  Parameters p;
  constexpr auto get(sx::properties_tag) const {
    return sx::properties{
        sx::sub_group_size<16>, sycl::ext::intel::experimental::grf_size<128>};
  }
  void operator()(sycl::nd_item<1> item) const {
    const int tid = item.get_local_linear_id(),
              bid = item.get_group_linear_id();
    const int sub = tid / SG;
    const uint32_t epoch = p.sync[bid * 16] + 1;
    auto scratch = sycl::ext::oneapi::group_local_memory_for_overwrite<Scratch>(
        item.get_group());
    if (bid < p.m * 4) {
      norm(item, p, scratch.get());
      item.barrier(sycl::access::fence_space::global_and_local);
      if (tid == 0)
        Count(p.sync[NormReady + bid * 16])
            .store(epoch, sycl::memory_order::release);
    }

    namespace up = vllm::qwen38::hc_up_dpas;
    constexpr int UpKS = 2, Prefetch = 10;
    constexpr int TeamGroups = 4 * UpKS, PartialPerTeam = TeamGroups * MP * SG;
    const bool consumer = bid >= UpFirst && bid < UpFirst + UpGroups;
    const int team = sub / TeamGroups, logical_sub = sub % TeamGroups;
    const int feature = (team * UpGroups + bid - UpFirst) * SG;
    const up::Parameters up_args{
        p.down, p.up_weight, p.normed, p.mixed, p.m, D};
    cute::intel::int8 first_weights[Prefetch ? Prefetch : 1]{};
    if (consumer) {
#pragma unroll
      for (int tile = 0; tile < Prefetch; ++tile)
        first_weights[tile] = up::read_weight(
            up_args,
            feature,
            logical_sub / UpKS,
            logical_sub % UpKS * 16 + tile * UpKS * 16);
#ifdef __SYCL_DEVICE_ONLY__
      asm volatile("" ::: "memory");
#endif
    }
    // UP B loads do not depend on norm or DOWN. Other cohorts can run DOWN
    // while these consumers move their weights into registers.
    if (bid == Coordinator) {
      if (tid < p.m * 4) wait_ready(p, NormReady + tid * 16, epoch, 1000 + tid);
      item.barrier(sycl::access::fence_space::global_and_local);
      if (tid == 0)
        Count(p.sync[NormGate]).store(epoch, sycl::memory_order::release);
    } else if (tid == 0) {
      wait_ready(p, NormGate, epoch, 2000 + bid);
    }
    item.barrier(sycl::access::fence_space::global_and_local);
    if (bid < DownGroups) {
      namespace down = vllm::qwen38::hc_down_dpas;
      constexpr int DownKS = 20;
      auto* partial = *sycl::ext::oneapi::group_local_memory_for_overwrite<
          float[DownKS * MP * SG]>(item.get_group());
      const down::Parameters args{p.normed, p.down_weight, p.down, p.m};
      if (sub < DownKS)
        down::project<MP, DownKS>(item, args, bid * SG, sub, partial);
      item.barrier(sycl::access::fence_space::local_space);
      if (sub < DownKS)
        down::finish<MP, DownKS>(item, args, bid * SG, sub, partial);
      item.barrier(sycl::access::fence_space::global_and_local);
      if (tid == 0)
        Count(p.sync[DownReady + bid * 16])
            .store(epoch, sycl::memory_order::release);
    } else if (bid == Coordinator) {
      // UP needs only rank320; the independent merged injection rows do not
      // delay UP. Kernel completion still joins that last DOWN producer.
      if (tid < R / SG) wait_ready(p, DownReady + tid * 16, epoch, 3000 + tid);
      item.barrier(sycl::access::fence_space::global_and_local);
      if (tid == 0)
        Count(p.sync[DownGate]).store(epoch, sycl::memory_order::release);
    } else if (consumer) {
      if (tid == 0) wait_ready(p, DownGate, epoch, 4000 + bid);
      item.barrier(sycl::access::fence_space::global_and_local);
      auto* partial = *sycl::ext::oneapi::group_local_memory_for_overwrite<
          float[4 * PartialPerTeam]>(item.get_group());
      up::project<MP, UpKS, Prefetch>(
          item,
          up_args,
          feature,
          logical_sub,
          partial + team * PartialPerTeam,
          first_weights);
      item.barrier(sycl::access::fence_space::local_space);
      up::mix<MP, UpKS>(
          item, up_args, feature, logical_sub, partial + team * PartialPerTeam);
    }
    item.barrier(sycl::access::fence_space::local_space);
    if (tid == 0) p.sync[bid * 16] = epoch;
  }
};
template <int MP>
using RolesLauncher =
    vllm::qwen38::CooperativeGraph<HCRolesDpasKernel<MP>, RolesBody<MP>, Local>;
}  // namespace vllm::qwen38::fused_hc
