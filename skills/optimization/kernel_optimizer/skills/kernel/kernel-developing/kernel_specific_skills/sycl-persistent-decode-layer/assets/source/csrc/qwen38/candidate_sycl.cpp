// SPDX-License-Identifier: Apache-2.0
// Reference-compatible greedy candidate transport. No state/rollback writes.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/device_architecture.hpp>
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <c10/xpu/XPUCachingAllocator.h>
#include <torch/library.h>
#include <cstdint>
namespace qwen38_candidates_native {
constexpr int Blocks = 32, Threads = 256;
bool supported(const at::Tensor& ref) {
  if (!ref.is_xpu()) return false;
  c10::DeviceGuard guard(ref.device());
  auto& q = c10::xpu::getCurrentXPUStream(ref.device().index()).queue();
  namespace sx = sycl::ext::oneapi::experimental;
  return q.is_in_order() &&
         q.get_device().get_info<sx::info::device::architecture>() ==
             sx::architecture::intel_gpu_bmg_g31;
}
class Local;
class Verify;
inline void
check(const at::Tensor& t, const at::Tensor& ref, at::ScalarType dtype) {
  TORCH_CHECK(
      t.device() == ref.device() && t.is_contiguous() &&
      t.scalar_type() == dtype);
}
inline void retain(const at::Tensor& t, c10::xpu::XPUStream s) {
  c10::xpu::XPUCachingAllocator::recordStream(t.storage().data_ptr(), s);
}
at::Tensor local(
    const at::Tensor& logits,
    const at::Tensor& positions,
    const at::Tensor& logits_indices,
    const at::Tensor& expanded_idx,
    const at::Tensor& min_lens,
    const at::Tensor& stop_counts,
    const at::Tensor& stop_ids,
    int64_t vocab_start,
    int64_t padding) {
  TORCH_CHECK(
      supported(logits) && logits.is_xpu() && logits.dim() == 2 &&
      logits.size(0) >= 1 && logits.size(0) <= 8 && logits.size(1) > 0 &&
      logits.size(1) <= 65535 && logits.is_contiguous() &&
      logits.scalar_type() == at::kHalf);
  const int m = logits.size(0), n = logits.size(1),
            stops_stride = stop_ids.size(1);
  TORCH_CHECK(
      padding >= 0 && padding <= n && vocab_start >= 0 &&
      vocab_start + n < (1 << 24));
  check(positions, logits, at::kLong);
  check(logits_indices, logits, at::kLong);
  check(expanded_idx, logits, at::kInt);
  check(min_lens, logits, at::kInt);
  check(stop_counts, logits, at::kInt);
  check(stop_ids, logits, at::kInt);
  TORCH_CHECK(
      logits_indices.numel() == m && expanded_idx.numel() == m &&
      stop_ids.dim() == 2 && stops_stride <= 128);
  TORCH_CHECK(
      min_lens.dim() == 1 && stop_counts.numel() == min_lens.numel() &&
      stop_ids.size(0) == min_lens.numel());
  c10::DeviceGuard guard(logits.device());
  auto stream = c10::xpu::getCurrentXPUStream(logits.device().index());
  auto out = at::empty({m, 64}, logits.options().dtype(at::kInt));
  for (const auto& t :
       {logits,
        positions,
        logits_indices,
        expanded_idx,
        min_lens,
        stop_counts,
        stop_ids,
        out})
    retain(t, stream);
  const auto* x = (const sycl::half*)logits.const_data_ptr();
  auto* packet = (uint32_t*)out.data_ptr();
  const auto* pos = positions.const_data_ptr<int64_t>();
  const auto* indices = logits_indices.const_data_ptr<int64_t>();
  const auto* reqs = expanded_idx.const_data_ptr<int>();
  const auto* mins = min_lens.const_data_ptr<int>();
  const auto* counts = stop_counts.const_data_ptr<int>();
  const auto* stops = stop_ids.const_data_ptr<int>();
  stream.queue().submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> partial(sycl::range<1>(Threads / 32), h);
    sycl::local_accessor<int, 1> local_stops(sycl::range<1>(128), h);
    h.parallel_for<Local>(
        sycl::nd_range<1>(m * Blocks * Threads, Threads),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
          const int tid = it.get_local_linear_id(), lane = tid % 32,
                    sg = tid / 32;
          const int row = it.get_group_linear_id() / Blocks,
                    block = it.get_group_linear_id() % Blocks;
          const int req = reqs[row];
          const bool mask_stops = pos[indices[row]] + 1 < mins[req];
          const int count = mask_stops ? counts[req] : 0;
          if (tid < count)
            local_stops[tid] =
                stops[req * stops_stride + tid] - int(vocab_start);
          it.barrier(sycl::access::fence_space::local_space);
          uint32_t best = 0;
          const int begin = (n * block) / Blocks,
                    end = (n * (block + 1)) / Blocks;
          for (int i = begin + tid; i < end; i += Threads) {
            bool masked = i >= n - padding;
            for (int j = 0; j < count; ++j)
              masked |= i == local_stops[j];
            uint16_t bits =
                masked ? 0xfc00u : sycl::bit_cast<uint16_t>(x[row * n + i]);
            if ((bits & 0x7fffu) == 0) bits = 0;
            const uint16_t order =
                (bits & 0x7fffu) > 0x7c00u
                    ? 0xffffu
                    : (bits & 0x8000u ? uint16_t(~bits)
                                      : uint16_t(bits ^ 0x8000u));
            best = sycl::max(
                best, (uint32_t(order) << 16) | (65535u - uint32_t(i)));
          }
          best = sycl::reduce_over_group(
              it.get_sub_group(), best, sycl::maximum<>());
          if (lane == 0) partial[sg] = best;
          it.barrier(sycl::access::fence_space::local_space);
          if (sg == 0) {
            best = lane < Threads / 32 ? partial[lane] : 0u;
            best = sycl::reduce_over_group(
                it.get_sub_group(), best, sycl::maximum<>());
            if (lane == 0) {
              packet[row * 64 + block] = best;
              packet[row * 64 + block + 32] = 0;
            }
          }
        });
  });
  return out;
}
std::tuple<at::Tensor, at::Tensor> verify(
    const at::Tensor& packets,
    int64_t tp,
    int64_t shard,
    const at::Tensor& input_ids,
    const at::Tensor& positions,
    const at::Tensor& logits_indices,
    const at::Tensor& expanded_idx,
    const at::Tensor& expanded_pos,
    const at::Tensor& prefill,
    const at::Tensor& cu,
    int64_t num_spec) {
  TORCH_CHECK(
      supported(packets) && packets.is_xpu() && packets.dim() == 2 &&
      packets.size(1) == 64 && (tp == 1 || tp == 2 || tp == 4 || tp == 8) &&
      packets.size(0) % tp == 0 && packets.is_contiguous() &&
      packets.scalar_type() == at::kInt);
  const int m = packets.size(0) / tp, num_req = cu.numel() - 1,
            width = num_spec + 1;
  TORCH_CHECK(
      m >= 1 && m <= 8 && num_req >= 1 && num_req <= 8 && num_spec >= 0 &&
      num_spec <= 7 && shard > 0 && shard <= 65535);
  check(input_ids, packets, at::kInt);
  check(positions, packets, at::kLong);
  check(logits_indices, packets, at::kLong);
  check(expanded_idx, packets, at::kInt);
  check(expanded_pos, packets, at::kInt);
  check(prefill, packets, at::kInt);
  check(cu, packets, at::kInt);
  TORCH_CHECK(
      logits_indices.numel() == m && expanded_idx.numel() == m &&
      expanded_pos.numel() == m);
  c10::DeviceGuard guard(packets.device());
  auto stream = c10::xpu::getCurrentXPUStream(packets.device().index());
  auto output = at::empty({num_req, width}, packets.options().dtype(at::kLong));
  auto number = at::empty({num_req}, packets.options().dtype(at::kInt));
  for (const auto& t :
       {packets,
        input_ids,
        positions,
        logits_indices,
        expanded_idx,
        expanded_pos,
        prefill,
        cu,
        output,
        number})
    retain(t, stream);
  const auto* p = (const uint32_t*)packets.const_data_ptr();
  const auto* ids = input_ids.const_data_ptr<int>();
  const auto* pos = positions.const_data_ptr<int64_t>();
  const auto* idx = logits_indices.const_data_ptr<int64_t>();
  const auto* req = expanded_idx.const_data_ptr<int>();
  const auto* lpos = expanded_pos.const_data_ptr<int>();
  const auto* pf = prefill.const_data_ptr<int>();
  const auto* cuts = cu.const_data_ptr<int>();
  auto* out = output.data_ptr<int64_t>();
  auto* count = number.data_ptr<int>();
  stream.queue().submit([&](sycl::handler& h) {
    sycl::local_accessor<int, 1> winners(sycl::range<1>(8), h);
    h.parallel_for<Verify>(
        sycl::nd_range<1>(num_req * 256, 256),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
          const int request = it.get_group_linear_id(),
                    tid = it.get_local_linear_id(), sg = tid / 32,
                    lane = tid % 32;
          const int start = cuts[request], end = cuts[request + 1],
                    row = start + sg;
          uint64_t best = 0;
          if (row < end) {
            for (int rank = 0; rank < tp; ++rank) {
              const uint32_t packed = p[(rank * m + row) * 64 + lane],
                             order = packed >> 16;
              if (order) {
                const uint32_t token =
                    rank * int(shard) + 65535u - (packed & 65535u);
                best = sycl::max(
                    best, (uint64_t(order) << 32) | (0xffffffffu - token));
              }
            }
            best = sycl::reduce_over_group(
                it.get_sub_group(), best, sycl::maximum<>());
            if (lane == 0) winners[sg] = int(0xffffffffu - uint32_t(best));
          }
          if (tid < width) out[request * width + tid] = -1;
          it.barrier(sycl::access::fence_space::local_space);
          if (tid == 0) {
            int accepted = 0;
            for (int j = 0; j < end - start && j < width; ++j) {
              out[request * width + j] = winners[j];
              accepted = j + 1;
              if (start + j + 1 >= end) break;
              const int next = start + j + 1, token_index = int(idx[next]);
              const bool placeholder =
                  lpos[next] > 0 &&
                  pos[token_index] - lpos[next] < pf[req[next]];
              if (placeholder || ids[token_index] != winners[j]) break;
            }
            count[request] = accepted;
          }
        });
  });
  return {output, number};
}
template <typename Token>
class Top1;
at::Tensor
top1(const at::Tensor& packets, int64_t tp, int64_t shard, bool int32) {
  TORCH_CHECK(
      supported(packets) && packets.is_xpu() && packets.dim() == 2 &&
      packets.size(1) == 64 && (tp == 1 || tp == 2 || tp == 4 || tp == 8) &&
      packets.size(0) % tp == 0 && packets.is_contiguous() &&
      packets.scalar_type() == at::kInt);
  const int m = packets.size(0) / tp;
  TORCH_CHECK(m >= 1 && m <= 8 && shard > 0 && shard <= 65535);
  c10::DeviceGuard guard(packets.device());
  auto stream = c10::xpu::getCurrentXPUStream(packets.device().index());
  auto out =
      at::empty({m}, packets.options().dtype(int32 ? at::kInt : at::kLong));
  retain(packets, stream);
  retain(out, stream);
  const auto* p = (const uint32_t*)packets.const_data_ptr();
  const auto launch = [&]<typename Token>() {
    auto* dst = out.data_ptr<Token>();
    stream.queue().parallel_for<Top1<Token>>(
        sycl::nd_range<1>(m * 32, 32),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
          const int row = it.get_group_linear_id(),
                    lane = it.get_local_linear_id();
          uint64_t best = 0;
          for (int rank = 0; rank < tp; ++rank) {
            const uint32_t packed = p[(rank * m + row) * 64 + lane],
                           order = packed >> 16;
            if (order) {
              const uint32_t token =
                  rank * int(shard) + 65535u - (packed & 65535u);
              best = sycl::max(
                  best, (uint64_t(order) << 32) | (0xffffffffu - token));
            }
          }
          best = sycl::reduce_over_group(
              it.get_sub_group(), best, sycl::maximum<>());
          if (lane == 0) dst[row] = Token(0xffffffffu - uint32_t(best));
        });
  };
  if (int32)
    launch.template operator()<int32_t>();
  else
    launch.template operator()<int64_t>();
  return out;
}

}  // namespace qwen38_candidates_native
TORCH_LIBRARY(qwen38_candidates, m) {
  m.def(
      "top1(Tensor packets, int tp, int shard, bool int32=False) -> Tensor",
      &qwen38_candidates_native::top1);
  m.def("abi_version() -> int", []() { return int64_t(2); });
  m.def(
      "supported(Tensor reference) -> bool",
      &qwen38_candidates_native::supported);
  m.def(
      "local(Tensor logits, Tensor positions, Tensor logits_indices, Tensor "
      "expanded_idx, Tensor min_lens, Tensor stop_counts, Tensor stop_ids, int "
      "vocab_start, int padding) -> Tensor",
      &qwen38_candidates_native::local);
  m.def(
      "verify(Tensor packets, int tp, int shard, Tensor input_ids, Tensor "
      "positions, Tensor logits_indices, Tensor expanded_idx, Tensor "
      "expanded_pos, Tensor prefill, Tensor cu, int num_spec) -> (Tensor, "
      "Tensor)",
      &qwen38_candidates_native::verify);
}
