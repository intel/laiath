// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe MTP verify state commit (task 12-05-qwen4-35b-a3b-s2-perf, round 4, fagdn track; new symbol, Qwen4Moe
// only): laiath_qwen4moe_multi_copy_f32 copies up to MC_MAX (src_i -> dst_i, n_i f32) arrays in ONE launch. It
// replaces the per-array laiath_gpu_memcpy_d2d_async calls of Qwen4MoeRowSnaps::restore for the 30 GDN conv states
// and the PLE conv state (31 copies -> 1 launch). A plain copy: dst bytes equal src bytes.
//
// Work split: work-item (i, c) copies elements [c * CHUNK, min((c + 1) * CHUNK, n_i)) of array i (CHUNK = 256 f32:
// four 64-float block loads / stores when the chunk is full, a scalar loop for the tail chunk). Work-items whose
// chunk starts at or past n_i return. No work-item reads what another writes (the entry refuses overlapping
// arrays), so there is no cross-item dependency and no barrier.
// Ordered on the in-order queue like the kernels around it.
//
// Return codes: 0; -4 bad arguments (cnt outside 1..=MC_MAX, a null or not 16 B aligned pointer, n_i <= 0, any dst
// range overlapping any other src or dst range) without launching; -1 / -2 / -3 SYCL / std / foreign exception.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <exception>
#include "ffi.h"

extern sycl::queue& get_queue();

namespace {
namespace q4m_vc {
constexpr int MC_MAX = 40;
constexpr int CHUNK = 256;

struct Table {
  const float* src[MC_MAX];
  float* dst[MC_MAX];
  int n[MC_MAX];
};

inline bool al16(const void* p) { return p && (((uintptr_t)p) & 15u) == 0; }
inline bool overlap(uintptr_t a0, uintptr_t a1, uintptr_t b0, uintptr_t b1) { return a0 < b1 && b0 < a1; }
}  // namespace q4m_vc
}  // namespace

extern "C" LAIATH_API
int laiath_qwen4moe_multi_copy_f32(const float* const* src, float* const* dst, const int* n, int cnt)
{
  using namespace q4m_vc;
  if (!src || !dst || !n || cnt < 1 || cnt > MC_MAX) return -4;
  Table tb{};
  int max_chunks = 0;
  for (int i = 0; i < cnt; ++i) {
    if (!al16(src[i]) || !al16(dst[i]) || n[i] <= 0) return -4;
    tb.src[i] = src[i];
    tb.dst[i] = dst[i];
    tb.n[i] = n[i];
    const int ch = (n[i] + CHUNK - 1) / CHUNK;
    if (ch > max_chunks) max_chunks = ch;
  }
  // Every dst range must be disjoint from every other array's src and dst range and from its own src range.
  for (int i = 0; i < cnt; ++i) {
    const uintptr_t d0 = (uintptr_t)dst[i], d1 = d0 + (uintptr_t)n[i] * 4u;
    for (int j = 0; j < cnt; ++j) {
      const uintptr_t s0 = (uintptr_t)src[j], s1 = s0 + (uintptr_t)n[j] * 4u;
      if (overlap(d0, d1, s0, s1)) return -4;
      if (j != i) {
        const uintptr_t e0 = (uintptr_t)dst[j], e1 = e0 + (uintptr_t)n[j] * 4u;
        if (overlap(d0, d1, e0, e1)) return -4;
      }
    }
  }
  try {
    auto& q = get_queue();
    q.submit([&](sycl::handler& h) {
      h.parallel_for(sycl::range<2>((size_t)cnt, (size_t)max_chunks), [=](sycl::item<2> it) SYCL_ESIMD_KERNEL {
        using namespace sycl::ext::intel::esimd;
        const int i = (int)it.get_id(0);
        const int c = (int)it.get_id(1);
        const int len = tb.n[i];
        const int b = c * CHUNK;
        if (b >= len) return;
        const float* s = tb.src[i] + b;
        float* d = tb.dst[i] + b;
        if (b + CHUNK <= len) {
#pragma unroll
          for (int k = 0; k < CHUNK / 64; ++k) block_store<float, 64>(d + 64 * k, block_load<float, 64>(s + 64 * k));
        } else {
          for (int e = 0; e < len - b; ++e) d[e] = s[e];
        }
      });
    });
    return 0;
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe multi_copy_f32 SYCL error: %s\n", e.what());
    return -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe multi_copy_f32 error: %s\n", e.what());
    return -2;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH] qwen4moe multi_copy_f32 unknown error\n");
    return -3;
  }
}

// KB6 (task 12-10-qwen4-mtp-batch-ptl, plan.md C-FFI multi_copy_tab, L2-Q2): laiath_qwen4moe_multi_copy_f32 with
// the src / dst / n tables in device-visible memory (pinned host or shared USM: the host reads them for the checks,
// the kernel reads them per work-item) instead of a by-value kernel argument, cap MC_TAB_MAX = 1024 arrays in ONE
// launch (one session's restore is 31 copies; M = 16 sessions -> 496). Same work split and copy body as
// laiath_qwen4moe_multi_copy_f32, so dst bytes equal src bytes exactly as there.
// Existing entry considered: laiath_qwen4moe_multi_copy_f32 (kept untouched); rejected because its table is a
// kernel argument capped by the kernel argument size (MC_MAX 40 entries), so M sessions would need ceil(31M/40)
// launches.
// Overlap check O(cnt log cnt): all 2*cnt ranges sorted by start; a dst range may not start below the end of any
// earlier range, a src range may not start below the end of any earlier dst range (src ranges may overlap each
// other: they are only read). Return codes as laiath_qwen4moe_multi_copy_f32 (-4: cnt outside 1..=MC_TAB_MAX, a
// null table, a null or not 16 B aligned pointer, n_i <= 0, an overlap; nothing launched).
// The tables must stay unchanged until the launch has run (the kernel reads them at execution time).
#include <algorithm>
#include <vector>

namespace {
namespace q4m_vc {
constexpr int MC_TAB_MAX = 1024;
struct Span { uintptr_t a, b; int dst; };
}  // namespace q4m_vc
}  // namespace

extern "C" LAIATH_API
int laiath_qwen4moe_multi_copy_tab_f32(const float* const* src, float* const* dst, const int* n, int cnt)
{
  using namespace q4m_vc;
  if (!src || !dst || !n || cnt < 1 || cnt > MC_TAB_MAX) return -4;
  int max_chunks = 0;
  static thread_local std::vector<Span> sp;   // reused: no allocation per call after the first
  sp.clear();
  sp.reserve(2 * (size_t)MC_TAB_MAX);
  for (int i = 0; i < cnt; ++i) {
    if (!al16(src[i]) || !al16(dst[i]) || n[i] <= 0) return -4;
    const int ch = (n[i] + CHUNK - 1) / CHUNK;
    if (ch > max_chunks) max_chunks = ch;
    const uintptr_t bytes = (uintptr_t)n[i] * 4u;
    sp.push_back(Span{(uintptr_t)src[i], (uintptr_t)src[i] + bytes, 0});
    sp.push_back(Span{(uintptr_t)dst[i], (uintptr_t)dst[i] + bytes, 1});
  }
  std::sort(sp.begin(), sp.end(), [](const Span& x, const Span& y) { return x.a < y.a; });
  uintptr_t end_all = 0, end_dst = 0;
  for (const Span& s : sp) {
    if (s.dst ? s.a < end_all : s.a < end_dst) return -4;
    end_all = std::max(end_all, s.b);
    if (s.dst) end_dst = std::max(end_dst, s.b);
  }
  try {
    auto& q = get_queue();
    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
      h.parallel_for(sycl::range<2>((size_t)cnt, (size_t)max_chunks), [=](sycl::item<2> it) SYCL_ESIMD_KERNEL {
        using namespace sycl::ext::intel::esimd;
        const int i = (int)it.get_id(0);
        const int c = (int)it.get_id(1);
        const int len = n[i];
        const int b = c * CHUNK;
        if (b >= len) return;
        const float* s = src[i] + b;
        float* d = dst[i] + b;
        if (b + CHUNK <= len) {
#pragma unroll
          for (int k = 0; k < CHUNK / 64; ++k) block_store<float, 64>(d + 64 * k, block_load<float, 64>(s + 64 * k));
        } else {
          for (int e = 0; e < len - b; ++e) d[e] = s[e];
        }
      });
    });
    return 0;
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe multi_copy_tab_f32 SYCL error: %s\n", e.what());
    return -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe multi_copy_tab_f32 error: %s\n", e.what());
    return -2;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH] qwen4moe multi_copy_tab_f32 unknown error\n");
    return -3;
  }
}
