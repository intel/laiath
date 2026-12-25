// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/group_load_store.hpp>

namespace vllm::qwen38::block_io {
namespace sx = sycl::ext::oneapi::experimental;
inline constexpr auto properties = sx::properties{
    sx::data_placement_striped,
    sx::contiguous_memory,
    sx::full_group,
    sx::alignment<4>};

template <typename T, int N, typename Group>
inline sycl::vec<T, N> load(Group group, const T* pointer) {
  sycl::vec<T, N> value;
  sx::group_load(
      group,
      sycl::address_space_cast<
          sycl::access::address_space::global_space,
          sycl::access::decorated::yes>(pointer)
          .get_decorated(),
      value,
      properties);
  return value;
}
template <typename T, int N, typename Group>
inline void store(Group group, const sycl::vec<T, N>& value, T* pointer) {
  sx::group_store(
      group,
      value,
      sycl::address_space_cast<
          sycl::access::address_space::global_space,
          sycl::access::decorated::yes>(pointer)
          .get_decorated(),
      properties);
}
}  // namespace vllm::qwen38::block_io
