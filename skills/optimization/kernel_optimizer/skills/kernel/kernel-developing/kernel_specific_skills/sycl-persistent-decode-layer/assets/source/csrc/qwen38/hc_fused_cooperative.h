// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>
#include <sycl/ext/oneapi/experimental/root_group.hpp>
#include <level_zero/ze_api.h>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <variant>
#include <array>

namespace vllm::qwen38 {
inline void ze_check(ze_result_t code, const char* operation) {
  if (code != ZE_RESULT_SUCCESS)
    throw std::runtime_error(
        std::string(operation) + ": " + std::to_string(uint32_t(code)));
}

// SYCL adapter for Torch's native Level Zero graph capture.
// Kernel bindings use compiler metadata and a private native kernel clone.
template <typename Name, typename Body, int Local>
class CooperativeGraph {
  struct State {
    sycl::kernel_bundle<sycl::bundle_state::executable> bundle;
    sycl::kernel kernel;
    ze_kernel_handle_t native = nullptr;
    int capacity = 0;
    std::mutex mutex;
    explicit State(sycl::queue& q)
        : bundle(
              sycl::get_kernel_bundle<sycl::bundle_state::executable>(
                  q.get_context(),
                  {q.get_device()},
                  {sycl::get_kernel_id<Name>()})),
          kernel(bundle.get_kernel(sycl::get_kernel_id<Name>())) {
      const auto original =
          sycl::get_native<sycl::backend::ext_oneapi_level_zero>(kernel);
      size_t size = 0;
      ze_check(zeKernelGetName(original, &size, nullptr), "kernel name size");
      std::string name(size, '\0');
      ze_check(zeKernelGetName(original, &size, name.data()), "kernel name");
      ze_kernel_desc_t descriptor{};
      descriptor.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
      descriptor.pKernelName = name.c_str();
      ze_kernel_handle_t created = nullptr;
      for (auto module :
           sycl::get_native<sycl::backend::ext_oneapi_level_zero>(bundle))
        if (zeKernelCreate(module, &descriptor, &created) == ZE_RESULT_SUCCESS)
          break;
      if (!created) throw std::runtime_error("native kernel clone unavailable");
      // Constructor failures also release the partially created native object.
      try {
        ze_kernel_properties_t properties{};
        properties.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        ze_check(
            zeKernelGetProperties(created, &properties), "kernel properties");
        using Info = sycl::detail::KernelInfo<Name>;
        if (properties.numKernelArgs != Info::getNumParams())
          throw std::runtime_error(
              "native/compiler argument count mismatch: " +
              std::to_string(properties.numKernelArgs) + "/" +
              std::to_string(Info::getNumParams()));
        for (unsigned i = 0; i < Info::getNumParams(); ++i) {
          const auto parameter = Info::getParamDesc(i);
          const int bytes =
              parameter.kind == sycl::detail::kernel_param_kind_t::kind_pointer
                  ? int(sizeof(void*))
                  : parameter.info;
          if ((parameter.kind !=
                   sycl::detail::kernel_param_kind_t::kind_pointer &&
               parameter.kind !=
                   sycl::detail::kernel_param_kind_t::kind_std_layout) ||
              bytes <= 0 || parameter.offset < 0 ||
              parameter.offset + bytes > sizeof(Body))
            throw std::runtime_error("unsupported native argument metadata");
        }
        ze_check(
            zeKernelSetGroupSize(created, Local, 1, 1), "native group size");
        ze_check(
            zeKernelSetIndirectAccess(
                created,
                ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE |
                    ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST |
                    ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED),
            "native indirect access");
        uint32_t count = 0;
        ze_check(
            zeKernelSuggestMaxCooperativeGroupCount(created, &count),
            "cooperative capacity");
        capacity = int(count);
        native = created;
      } catch (...) {
        zeKernelDestroy(created);
        throw;
      }
    }
    ~State() {
      if (native) zeKernelDestroy(native);
    }
  };
  static std::shared_ptr<State> prepare(sycl::queue& q) {
    static std::mutex mutex;
    static std::map<std::pair<uintptr_t, uintptr_t>, std::shared_ptr<State>>
        states;
    const auto key = std::make_pair(
        reinterpret_cast<uintptr_t>(
            sycl::get_native<sycl::backend::ext_oneapi_level_zero>(
                q.get_context())),
        reinterpret_cast<uintptr_t>(
            sycl::get_native<sycl::backend::ext_oneapi_level_zero>(
                q.get_device())));
    std::scoped_lock lock(mutex);
    if (const auto found = states.find(key); found != states.end())
      return found->second;
    if (q.ext_oneapi_get_state() ==
        sycl::ext::oneapi::experimental::queue_state::recording)
      return {};
    auto state = std::make_shared<State>(q);
    states.emplace(key, state);
    return state;
  }

 public:
  static std::array<int64_t, 4> diagnostics(sycl::queue& q) {
    auto state = prepare(q);
    if (!state) return {};
    ze_kernel_properties_t properties{};
    properties.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    ze_check(
        zeKernelGetProperties(state->native, &properties),
        "kernel diagnostics");
    return {
        state->capacity,
        properties.localMemSize,
        properties.privateMemSize,
        properties.spillMemSize};
  }
  static int capacity(sycl::queue& q) {
    auto state = prepare(q);
    return state ? state->capacity : 0;
  }
  static bool launch(sycl::queue& q, Body body, int groups) {
    if (!q.is_in_order() || groups < 1) return false;
    auto state = prepare(q);
    if (!state || groups > state->capacity) return false;
    namespace sx = sycl::ext::oneapi::experimental;
    if (q.ext_oneapi_get_state() != sx::queue_state::recording) {
      sx::nd_launch<Name>(
          q,
          sx::launch_config{
              sycl::nd_range<1>(groups * Local, Local),
              sx::properties{sx::use_root_sync}},
          body);
      return true;
    }
    const auto queue =
        sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q);
    const auto* list = std::get_if<ze_command_list_handle_t>(&queue);
    if (!list) return false;
    std::scoped_lock lock(state->mutex);
    using Info = sycl::detail::KernelInfo<Name>;
    for (unsigned i = 0; i < Info::getNumParams(); ++i) {
      const auto parameter = Info::getParamDesc(i);
      const int bytes =
          parameter.kind == sycl::detail::kernel_param_kind_t::kind_pointer
              ? int(sizeof(void*))
              : parameter.info;
      ze_check(
          zeKernelSetArgumentValue(
              state->native,
              i,
              bytes,
              reinterpret_cast<const char*>(&body) + parameter.offset),
          "native argument");
    }
    const ze_group_count_t count{uint32_t(groups), 1, 1};
    ze_check(
        zeCommandListAppendLaunchCooperativeKernel(
            *list, state->native, &count, nullptr, 0, nullptr),
        "native graph cooperative launch");
    return true;
  }
};
}  // namespace vllm::qwen38
