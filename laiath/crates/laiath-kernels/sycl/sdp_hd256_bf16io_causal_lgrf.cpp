// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// BF16-IO HD=256 GQA Flash Attention (prefill), hybrid bf16/fp16 internal, doubleGRF variant.
//
// This file is compiled with -doubleGRF (see build.rs) into the satellite
// DLL `laiath_kernels_lgrf.dll`. The main DLL's FFI wrapper in
// `esimd_attention.cpp` forwards here via `laiath_esimd_sdp_hd256_bf16io_causal_lgrf`.
//
// Strategy: Q/K stay bf16 (no conversion), V converted bf16→fp16 before SxV DPAS.
//   QK uses bf16 DPAS (same throughput), SxV uses fp16 DPAS + fp16 accumulator.
//   Compensation is native fp16 multiply (no bf16 ALU overhead).
//   Expected speedup: ~4% (measured at HD=128, conservative 3% at HD=256).
//   Accuracy: rel_rms ~2e-3 vs bf16 (threshold ≤ 5e-3).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>

#if defined(_WIN32)
  #define LAIATH_LGRF_API __declspec(dllexport)
#else
  #define LAIATH_LGRF_API __attribute__((visibility("default")))
#endif

using bf16 = sycl::ext::oneapi::bfloat16;
using fp16 = sycl::half;

// LGRF DLL uses its own `get_queue()` so the shared SLM/GRF config is set
// by the device driver; no need to cross-queue with the main DLL. We just
// reuse the main DLL's queue pointer to avoid double-init cost.
extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);

static sycl::queue& get_queue() {
    // Always re-fetch the shared queue pointer fresh on every call — it must
    // NOT be cached across calls, since laiath_gpu_shutdown()/laiath_gpu_init()
    // can delete and replace the underlying queue within the same process
    // (2nd GPU-init would otherwise leave a dangling cached pointer here).
    void* ptr = laiath_get_active_queue_ptr();
    if (ptr) {
        return *reinterpret_cast<sycl::queue*>(ptr);
    }
    // Fallback: lazily create our own queue only if the shared one is
    // unavailable. This own queue is fine to keep static/cached.
    static sycl::queue* q = nullptr;
    if (!q) {
        try {
            auto dev = sycl::device{sycl::gpu_selector_v};
            q = new sycl::queue{dev, {sycl::property::queue::in_order{}}};
        } catch (const sycl::exception& e) {
            std::fprintf(stderr, "[LAIATH-LGRF-SDP-BF16IO] queue init failed: %s\n", e.what());
            static sycl::queue fallback;
            return fallback;
        }
    }
    return *q;
}

// The kernel header relies on `using namespace sycl::ext::intel::esimd` and
// related aliases; set those up here before including.
#define __ESIMD_NS sycl::ext::intel::esimd
#define __ESIMD_ENS sycl::ext::intel::experimental::esimd
#ifndef ESIMD_INLINE
#define ESIMD_INLINE inline __attribute__((always_inline))
#endif
#ifndef FP32_MIN
#define FP32_MIN -3.402823466e+38f
#endif

using namespace sycl::ext::intel::esimd;
using namespace sycl::ext::intel::esimd::xmx;
using namespace sycl::ext::intel::experimental::esimd;

#include "sdp_hd256_bf16io_causal.h"

extern "C" LAIATH_LGRF_API
int laiath_esimd_sdp_hd256_bf16io_causal_lgrf(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const float* norm_alpha, uint16_t* o,
    int q_len, int kv_len, int n_q_heads, int n_kv_heads,
    int is_causal)
{
    try {
        auto& queue = get_queue();
        int groupH = n_q_heads;
        int groupV = (q_len + 127) / 128;
        sycl::nd_range<2> nd_range({(size_t)(32 * groupH), (size_t)groupV}, {32, 1});
        if (is_causal) {
            queue.submit([&](sycl::handler& cgh) {
                cgh.parallel_for(nd_range, [=](sycl::nd_item<2> ndi) SYCL_ESIMD_KERNEL {
                    sdpHd256Bf16IoCausal<true>(
                        (uint8_t*)q, (uint8_t*)k, (uint8_t*)v,
                        (uint8_t*)norm_alpha, (uint8_t*)o,
                        q_len, kv_len, n_q_heads, n_kv_heads, ndi);
                });
            });
        } else {
            queue.submit([&](sycl::handler& cgh) {
                cgh.parallel_for(nd_range, [=](sycl::nd_item<2> ndi) SYCL_ESIMD_KERNEL {
                    sdpHd256Bf16IoCausal<false>(
                        (uint8_t*)q, (uint8_t*)k, (uint8_t*)v,
                        (uint8_t*)norm_alpha, (uint8_t*)o,
                        q_len, kv_len, n_q_heads, n_kv_heads, ndi);
                });
            });
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] esimd_sdp_hd256_bf16io_causal_lgrf error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] esimd_sdp_hd256_bf16io_causal_lgrf error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] esimd_sdp_hd256_bf16io_causal_lgrf unknown foreign exception\n");
        return -3;
    }
}

// P2.2-g A3: paged-KV HD=256 causal SDP, bf16io hybrid variant.
extern "C" LAIATH_LGRF_API
int laiath_esimd_sdp_hd256_bf16io_causal_paged_lgrf(
    const uint16_t* q,
    uint16_t* o,
    const float* norm_alpha,
    int q_len, int kv_len, int n_q_heads, int n_kv_heads,
    int is_causal,
    const uint16_t* kv_pool_k,
    const uint16_t* kv_pool_v,
    const int32_t*  block_table,
    int             page_size,
    int             n_blocks_per_session,
    int             fa_layer_rank,
    // True PHYSICAL pool block count (2026-07 OOB-read fix). Distinct from
    // `n_blocks_per_session` (the per-session LOGICAL block-table bound,
    // still used unchanged for TRANSLATE_KV_ROW's `_pi` clamp). Defaults to
    // `n_blocks_per_session` so any not-yet-updated caller keeps the exact
    // prior (buggy-but-unchanged) behavior instead of silently breaking.
    int             total_pool_blocks = 0)
{
    if (kv_pool_k == nullptr || kv_pool_v == nullptr) return -1;
    if (block_table == nullptr) return -1;
    if (page_size < 16 || (page_size % 16) != 0) return -1;
    if (n_blocks_per_session <= 0) return -1;
    (void)fa_layer_rank;

    const uint32_t effective_pool_blocks =
        (total_pool_blocks > 0) ? (uint32_t)total_pool_blocks
                                 : (uint32_t)n_blocks_per_session;
    const uint32_t total_pool_rows =
        effective_pool_blocks * (uint32_t)page_size;

    try {
        auto& queue = get_queue();
        int groupH = n_q_heads;
        int groupV = (q_len + 127) / 128;
        sycl::nd_range<2> nd_range({(size_t)(32 * groupH), (size_t)groupV}, {32, 1});
        if (is_causal) {
            queue.submit([&](sycl::handler& cgh) {
                cgh.parallel_for(nd_range, [=](sycl::nd_item<2> ndi) SYCL_ESIMD_KERNEL {
                    sdpHd256Bf16IoCausal<true, /*IS_PAGED=*/true>(
                        (uint8_t*)q, (uint8_t*)kv_pool_k, (uint8_t*)kv_pool_v,
                        (uint8_t*)norm_alpha, (uint8_t*)o,
                        q_len, kv_len, n_q_heads, n_kv_heads, ndi,
                        block_table, (uint32_t)page_size, total_pool_rows);
                });
            });
        } else {
            queue.submit([&](sycl::handler& cgh) {
                cgh.parallel_for(nd_range, [=](sycl::nd_item<2> ndi) SYCL_ESIMD_KERNEL {
                    sdpHd256Bf16IoCausal<false, /*IS_PAGED=*/true>(
                        (uint8_t*)q, (uint8_t*)kv_pool_k, (uint8_t*)kv_pool_v,
                        (uint8_t*)norm_alpha, (uint8_t*)o,
                        q_len, kv_len, n_q_heads, n_kv_heads, ndi,
                        block_table, (uint32_t)page_size, total_pool_rows);
                });
            });
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] esimd_sdp_hd256_bf16io_causal_paged_lgrf error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] esimd_sdp_hd256_bf16io_causal_paged_lgrf error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] esimd_sdp_hd256_bf16io_causal_paged_lgrf unknown foreign exception\n");
        return -3;
    }
}
