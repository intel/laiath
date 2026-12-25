// SPDX-License-Identifier: Apache-2.0
// Plain SYCL: small-batch align-mode index computation / gather; keeps the device-side out-of-bounds failure.
#include <torch/extension.h>
#include <ATen/ops/_assert_async.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <c10/xpu/XPUCachingAllocator.h>
#include <ATen/MemoryOverlap.h>
#include <sycl/sycl.hpp>
#include <optional>
#include <climits>

namespace {
class MambaAlign;
std::optional<at::Tensor> try_mamba_align(
    const at::Tensor& table,
    const at::Tensor& lengths,
    int64_t block_size,
    int64_t extra) {
  if (!table.defined() || !lengths.defined() || !table.is_xpu() ||
      table.device() != lengths.device() || table.is_nested() ||
      lengths.is_nested() || table.layout() != at::kStrided ||
      lengths.layout() != at::kStrided || table.scalar_type() != at::kInt ||
      lengths.scalar_type() != at::kInt || table.dim() != 2 ||
      lengths.dim() != 1 || lengths.numel() < 1 || lengths.numel() > 8 ||
      table.size(0) < lengths.numel() || table.size(1) < 1 ||
      table.stride(1) != 1 || table.stride(0) < table.size(1) ||
      !lengths.is_contiguous() || table.is_neg() || table.is_conj() ||
      lengths.is_neg() || lengths.is_conj() || table.requires_grad() ||
      lengths.requires_grad() || block_size < 1 || block_size > INT_MAX ||
      extra < 0 || extra > 7)
    return std::nullopt;
  const c10::DeviceGuard guard(table.device());
  const auto stream = c10::xpu::getCurrentXPUStream(table.device().index());
  auto& q = stream.queue();
  if (!q.is_in_order()) return std::nullopt;
  const int rows = lengths.numel(), cols = 1 + extra;
  const int64_t width = table.size(1), stride = table.stride(0);
  auto out = at::empty({rows, cols}, table.options());
  auto valid = at::empty({}, table.options().dtype(at::kBool));
  const auto* input = table.const_data_ptr<int32_t>();
  const auto* seq = lengths.const_data_ptr<int32_t>();
  auto* output = out.mutable_data_ptr<int32_t>();
  auto* status = valid.mutable_data_ptr<bool>();
  for (const auto& tensor : {table, lengths, out, valid})
    c10::xpu::XPUCachingAllocator::recordStream(
        tensor.storage().data_ptr(), stream);
  q.parallel_for<MambaAlign>(
      sycl::nd_range<1>(128, 128),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        int t = it.get_local_linear_id();
        bool ok = true;
        if (t < rows * cols) {
          int row = t / cols, col = t % cols;
          int64_t length = seq[row];
          int64_t start = sycl::max((length - 1) / block_size, int64_t(0));
          // INT32_MIN overflows in the original int32 subtraction; reject it
          // too.
          ok = length != INT_MIN && start + col < width;
          output[t] = ok ? input[row * stride + start + col] : -1;
        }
        bool all_ok = sycl::all_of_group(it.get_group(), ok);
        if (t == 0) *status = all_ok;
      });
  // No fallback after submission. The assert stays ordered before consumers.
  at::_assert_async(valid, "mamba align index is out of bounds");
  return out;
}
}  // namespace
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.attr("mamba_metadata_sycl_abi_version") = 1;
  m.def("try_mamba_align", &try_mamba_align);
}
