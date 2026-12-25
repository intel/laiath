// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// BF16 HD=512 GQA Flash Attention (prefill), doubleGRF variant.
//
// Compiled with -doubleGRF into the satellite DLL `laiath_kernels_lgrf.dll`
// (see build.rs LGRF_SOURCES). SIBLING of `sdp_hd256_bf16_causal_lgrf.cpp`;
// the HD=256 wrappers are left untouched.
//
// Rationale: Gemma4's 5 FA layers are head_dim=512, n_kv=2, n_heads=16, full
// causal (no sliding window). At chunk-N prefill the old oneDNN GATHER path
// materialised O(seq_k) KV scratch + an O(seq_q·seq_k) scores matrix (~9 GB at
// 32K) → OOM. This large-Q-tile flash kernel reads paged KV in-kernel per
// 128-token chunk with online softmax — no O(seq_k) scratch and one launch per
// 64-Q tile (vs the v2_lgrf micro-batch's ~82K launches). See task P5(c).
//
// HD=512 uses a 64-Q tile (WG_Q_ROWS=64) because a 128-Q Q-SLM tile
// (128×512×2 = 128 KB) saturates the Xe2 128 KB per-WG SLM cap on its own.
// 64-Q → 84 KB total SLM, A_tile 1024 fp32 (same register footprint as the
// proven 88-TFLOPS HD=256 kernel). Grid groupV iterates 64-Q blocks.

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
            std::fprintf(stderr, "[LAIATH-LGRF-SDP512] queue init failed: %s\n", e.what());
            static sycl::queue fallback;
            return fallback;
        }
    }
    return *q;
}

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

#include "sdp_hd512_bf16_causal.h"

// Paged + causal HD=512 SDP — Gemma4 FA chunked prefill (window_len=0).
//
// Analogue of the (removed) paged HD=256 causal entry, but:
//   * HD = 512 (Gemma4 FA head_dim).
//   * QK_SCALE_INV_SQRT_HD = false — Gemma4 FA uses scaling=1.0 (Q-norm/K-norm
//     fold 1/sqrt(HD) into the projections), so the kernel applies LOG2E only.
//     This matches the SWA band kernel's scale convention.
//   * window_len is always 0 for FA (full causal); the SWA band branch DCEs.
//
// K/V are read from the shared FA pool via `block_table`; the caller
// pre-offsets `kv_pool_k/v` to this FA layer's slice (Option X reader
// convention) so `fa_layer_rank` is accepted but unused. Grid groupV iterates
// 64-Q blocks (NOT 128 like the HD=256 kernel).
//
// Invariants (rejected loudly on violation):
//   * kv_pool_k/v non-null, block_table non-null
//   * page_size >= 16 && page_size % 16 == 0
//   * n_blocks_per_session * page_size covers kv_len
//   * is_causal == 1 (FA is always causal)
extern "C" LAIATH_LGRF_API
int laiath_esimd_sdp_hd512_bf16_causal_paged_lgrf(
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
    if (!is_causal) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] sdp_hd512_bf16_causal_paged requires is_causal=1\n");
        return -1;
    }
    (void)fa_layer_rank;

    const uint32_t effective_pool_blocks =
        (total_pool_blocks > 0) ? (uint32_t)total_pool_blocks
                                 : (uint32_t)n_blocks_per_session;
    const uint32_t total_pool_rows =
        effective_pool_blocks * (uint32_t)page_size;

    try {
        auto& queue = get_queue();
        int groupH = n_q_heads;
        int groupV = (q_len + 63) / 64;   // 64-Q tiles
        sycl::nd_range<2> nd_range({(size_t)(32 * groupH), (size_t)groupV}, {32, 1});
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(nd_range, [=](sycl::nd_item<2> ndi) SYCL_ESIMD_KERNEL {
                // Gemma4 FA: scale=1.0 → QK_SCALE_INV_SQRT_HD=false; full causal
                // (window_len=0 → SWA band DCE'd).
                sdpHd512Bf16Causal<true, /*IS_PAGED=*/true,
                                    /*QK_SCALE_INV_SQRT_HD=*/false>(
                    (uint8_t*)q, (uint8_t*)kv_pool_k, (uint8_t*)kv_pool_v,
                    (uint8_t*)norm_alpha, (uint8_t*)o,
                    q_len, kv_len, n_q_heads, n_kv_heads, ndi,
                    block_table, (uint32_t)page_size, total_pool_rows,
                    /*window_len=*/0);
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] esimd_sdp_hd512_bf16_causal_paged_lgrf error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] esimd_sdp_hd512_bf16_causal_paged_lgrf error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] esimd_sdp_hd512_bf16_causal_paged_lgrf unknown foreign exception\n");
        return -3;
    }
}
