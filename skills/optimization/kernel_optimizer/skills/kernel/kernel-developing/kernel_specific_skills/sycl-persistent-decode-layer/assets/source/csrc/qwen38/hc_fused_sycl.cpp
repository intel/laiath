// SPDX-License-Identifier: Apache-2.0
#include <sycl/sycl.hpp>
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/xpu/XPUCachingAllocator.h>
#include <c10/xpu/XPUStream.h>
#include <vector>
#include "qwen38/hc_fused_stages.h"

namespace vllm::qwen38::fused_hc {
namespace {
bool dense(
    const at::Tensor& t,
    const at::Tensor& x,
    at::IntArrayRef shape,
    at::ScalarType dtype = at::kHalf,
    bool contiguous = true) {
  return t.defined() && t.device() == x.device() && t.scalar_type() == dtype &&
         t.layout() == at::kStrided && t.sizes() == shape &&
         (!contiguous || t.is_contiguous()) && !t.is_neg() && !t.is_conj() &&
         !t.requires_grad() && !t.key_set().has(c10::DispatchKey::Python) &&
         uintptr_t(t.const_data_ptr()) % 4 == 0;
}
std::pair<uintptr_t, uintptr_t> span(const at::Tensor& t) {
  int64_t elements = 1;
  for (int d = 0; d < t.dim(); ++d)
    elements += (t.size(d) - 1) * t.stride(d);
  const auto begin = uintptr_t(t.const_data_ptr());
  return {begin, begin + elements * t.element_size()};
}
bool disjoint(
    const std::vector<at::Tensor>& writes,
    const std::vector<at::Tensor>& reads) {
  const auto overlaps = [](const auto& a, const auto& b) {
    const auto [ab, ae] = span(a);
    const auto [bb, be] = span(b);
    return ab < be && bb < ae;
  };
  for (size_t i = 0; i < writes.size(); ++i) {
    for (const auto& r : reads)
      if (overlaps(writes[i], r)) return false;
    for (size_t j = i + 1; j < writes.size(); ++j)
      if (overlaps(writes[i], writes[j])) return false;
  }
  return true;
}
}  // namespace

bool try_run(
    at::Tensor hidden,
    at::Tensor block,
    at::Tensor injection,
    at::Tensor nw,
    at::Tensor dw,
    at::Tensor uw,
    at::Tensor combined,
    at::Tensor normed,
    at::Tensor down,
    at::Tensor mixed,
    at::Tensor control,
    at::Tensor status,
    double eps) {
  if (!hidden.defined() || !hidden.is_xpu() || hidden.dim() != 2 ||
      hidden.size(0) < 2 || hidden.size(0) > 8 || eps != 1e-6)
    return false;
  const int m = hidden.size(0);
  constexpr int Width = 10240, Hidden = 2560;
  if (!dense(hidden, hidden, {m, Width}) ||
      !dense(block, hidden, {m, Hidden}) ||
      !dense(injection, hidden, {m, 4}, at::kHalf, false) ||
      injection.stride(1) != 1 || injection.stride(0) < 4 ||
      !dense(nw, hidden, {Width}) || !dense(dw, hidden, {D, Width}) ||
      !dense(uw, hidden, {Width, R}) || uintptr_t(dw.const_data_ptr()) % 64 ||
      uintptr_t(uw.const_data_ptr()) % 64 ||
      !dense(combined, hidden, {m, Width}) ||
      !dense(normed, hidden, {m, Width}) || !dense(down, hidden, {m, D}) ||
      !dense(mixed, hidden, {m, Hidden}) ||
      uintptr_t(normed.const_data_ptr()) % 64 ||
      uintptr_t(down.const_data_ptr()) % 64 ||
      !dense(control, hidden, {DownGate + 16}, at::kInt) ||
      !dense(status, hidden, {1}, at::kInt) ||
      !disjoint(
          {combined, normed, down, mixed, control, status},
          {hidden, block, injection, nw, dw, uw}))
    return false;
  auto stream = c10::xpu::getCurrentXPUStream(hidden.get_device());
  auto& q = stream.queue();
  if (!q.is_in_order() || !q.get_device().has(sycl::aspect::fp16) ||
      q.get_device().get_info<sycl::info::device::name>().find("B70") ==
          std::string::npos)
    return false;
  Parameters p{
      reinterpret_cast<const half*>(hidden.const_data_ptr()),
      reinterpret_cast<const half*>(block.const_data_ptr()),
      reinterpret_cast<const half*>(injection.const_data_ptr()),
      reinterpret_cast<const half*>(nw.const_data_ptr()),
      reinterpret_cast<const half*>(dw.const_data_ptr()),
      reinterpret_cast<const half*>(uw.const_data_ptr()),
      reinterpret_cast<half*>(combined.mutable_data_ptr()),
      reinterpret_cast<half*>(normed.mutable_data_ptr()),
      reinterpret_cast<half*>(down.mutable_data_ptr()),
      reinterpret_cast<half*>(mixed.mutable_data_ptr()),
      reinterpret_cast<uint32_t*>(control.mutable_data_ptr()),
      reinterpret_cast<uint32_t*>(status.mutable_data_ptr()),
      injection.stride(0),
      float(eps),
      m};
  const auto submit = [&]<int MP>() {
    const int capacity = RolesLauncher<MP>::capacity(q);
    if (capacity < Groups) return false;
    for (const auto& t :
         {hidden,
          block,
          injection,
          nw,
          dw,
          uw,
          combined,
          normed,
          down,
          mixed,
          control,
          status})
      c10::xpu::XPUCachingAllocator::recordStream(
          t.storage().data_ptr(), stream);
    const bool submitted =
        RolesLauncher<MP>::launch(q, RolesBody<MP>{p}, Groups);
    TORCH_CHECK(submitted, "prepared HC cooperative kernel became unavailable");
    return true;
  };
  if (m == 2) return submit.template operator()<2>();
  if (m <= 4) return submit.template operator()<4>();
  return submit.template operator()<8>();
}
bool prepare(const at::Tensor& hidden) {
  if (!hidden.defined() || !hidden.is_xpu()) return false;
  const auto stream = c10::xpu::getCurrentXPUStream(hidden.get_device());
  auto& q = stream.queue();
  if (stream.is_capturing() || !q.is_in_order() ||
      q.get_device().get_info<sycl::info::device::name>().find("B70") ==
          std::string::npos)
    return false;
  const auto ready = [&]<int MP>() {
    return RolesLauncher<MP>::capacity(q) >= Groups;
  };
  return ready.template operator()<2>() && ready.template operator()<4>() &&
         ready.template operator()<8>();
}
}  // namespace vllm::qwen38::fused_hc

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.attr("abi_version") = 1;
  m.attr("control_words") = vllm::qwen38::fused_hc::DownGate + 16;
  m.def("try_run", &vllm::qwen38::fused_hc::try_run);
  m.def("prepare", &vllm::qwen38::fused_hc::prepare);
}
