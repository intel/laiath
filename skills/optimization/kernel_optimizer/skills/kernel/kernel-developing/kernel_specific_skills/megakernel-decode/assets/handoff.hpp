// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Cross-WG hand-off primitives of a resident (persistent) decode megakernel on Xe2, as used by the
// vLLM XPU mono decode kernels (vllm-project/vllm-xpu-kernels#685, csrc/xpu/mono_decode/xe_2/
// mono_layers.hpp, Apache-2.0). Requirements: every WG of the grid is resident at once (grid =
// number of Xe cores, one WG each), otherwise a wait can deadlock.
//
// Pattern per stage:  ...stage k work...;  signal(it, cnt + k*16);
//                     <issue register preloads for stage k+1 HERE: after signal, before wait>
//                     wait_for(it, cnt + k*16, NWG * call);  ...stage k+1 reads stage k's output...
// `call` = per-launch epoch read from device memory at kernel start (uc_load32), bumped once per
// launch by the kernel itself, so the launch has no per-step host argument (graph capture works).
// Counters are monotonic and never reset; compare targets as a signed difference (wrap-safe).
// Put each stage's counter on its own 64 B line (stride 16 x uint32).
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/cache_control_properties.hpp>

namespace handoff {
namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

using cnt_ref = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>;

// L1-uncached plain load. Use it for values every work-item reads (epoch, tags): an atomic load
// lowers to an atomic RMW (atomic_or) and ~1024 threads doing it serialize (a fake multi-us
// "dispatch ramp"); polling many words with atomic loads costs the same way.
// Keep `p` a global-address-space pointer: in another kernel family the annotated_ptr read hint was
// dropped after the pointer went through the generic address space (stale L1, stuck counter); an
// explicit LSC UC load builtin worked there. Check the final ISA for `.uc` on every wait site.
inline uint32_t uc_load32(const uint32_t* p) {
  syclex::annotated_ptr<const uint32_t,
                        decltype(syclex::properties{intelex::read_hint<
                            intelex::cache_control<intelex::cache_mode::uncached, syclex::cache_level::L1>>})>
      a(p);
  return *a;
}

// Every work-item fences (lid0-only fencing lost data), then one arrival per WG with a release RMW.
// NOTE: the release fence also waits for this thread's outstanding LOADS -> preloads for the next
// stage go after signal(), never before it.
inline void signal(sycl::nd_item<1> it, uint32_t* c) {
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  sycl::group_barrier(it.get_group());
  if (it.get_local_linear_id() == 0) cnt_ref(*c).fetch_add(1u, sycl::memory_order::release);
}

// One poller per WG, then a barrier. No device-scope acquire fence afterwards: it lowers to an L1
// invalidate on every thread and delays the hand-off. Safe only because a WG never touches the
// hand-off lines before the matching wait in the same launch and L1 starts clean every launch.
inline void wait_for(sycl::nd_item<1> it, uint32_t* c, uint32_t target) {
  if (it.get_local_linear_id() == 0)
    while ((int32_t)(cnt_ref(*c).load(sycl::memory_order::relaxed) - target) < 0) {
    }
  sycl::group_barrier(it.get_group());
}

// In-WG barrier with SLM-only memory semantics: group_barrier also fences global memory, which
// waits for outstanding global loads (kills register preloads in flight).
inline void wg_bar(sycl::group<1> g) {
#if defined(__SYCL_DEVICE_ONLY__)
  __spirv_ControlBarrier(__spv::Scope::Workgroup, __spv::Scope::Workgroup,
                         __spv::MemorySemanticsMask::AcquireRelease | __spv::MemorySemanticsMask::WorkgroupMemory);
#else
  sycl::group_barrier(g);
#endif
}
}  // namespace handoff
