// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// BF16 HD=256 GQA Flash Attention (prefill), doubleGRF variant.
//
// This file is compiled with -doubleGRF (see build.rs) into the satellite
// DLL `laiath_kernels_lgrf.dll`. The main DLL's FFI wrapper in
// `esimd_attention.cpp` forwards here via `laiath_esimd_sdp_hd256_bf16_causal_lgrf`.
//
// Rationale: the 88 TFLOPS HD=256 S^T kernel the skill ships assumes
// 256-GRF register mode — the ST_tile/A_tile arrays (512+1024 fp32) don't
// fit in the 128-GRF default, which causes massive spill/fill at seq>0.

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
            std::fprintf(stderr, "[LAIATH-LGRF-SDP] queue init failed: %s\n", e.what());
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

#include "sdp_hd256_bf16_causal.h"

extern "C" LAIATH_LGRF_API
int laiath_esimd_sdp_hd256_bf16_causal_lgrf(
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
                    sdpHd256Bf16Causal<true>(
                        (uint8_t*)q, (uint8_t*)k, (uint8_t*)v,
                        (uint8_t*)norm_alpha, (uint8_t*)o,
                        q_len, kv_len, n_q_heads, n_kv_heads, ndi);
                });
            });
        } else {
            queue.submit([&](sycl::handler& cgh) {
                cgh.parallel_for(nd_range, [=](sycl::nd_item<2> ndi) SYCL_ESIMD_KERNEL {
                    sdpHd256Bf16Causal<false>(
                        (uint8_t*)q, (uint8_t*)k, (uint8_t*)v,
                        (uint8_t*)norm_alpha, (uint8_t*)o,
                        q_len, kv_len, n_q_heads, n_kv_heads, ndi);
                });
            });
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] esimd_sdp_hd256_bf16_causal_lgrf error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] esimd_sdp_hd256_bf16_causal_lgrf error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] esimd_sdp_hd256_bf16_causal_lgrf unknown foreign exception\n");
        return -3;
    }
}

// SWA prefill band-mask SDP. Variant of _causal_lgrf that adds the SWA
// lower-edge mask on top of the existing causal upper-edge. Mask is
// `i - window_len < j ≤ i` (lower-tri band of width window_len).
//
// Used by Gemma 4 SWA layers during prefill (sliding_window = 1024 in
// 26B-A4B). For q_len ≤ window_len behavior is identical to the
// causal-only kernel: the lower-bound check fires only when
// `q_pos > window_len - 1`, and at q_len ≤ window_len every q_pos is
// at most `window_len - 1` (assuming we're prefilling from q_start_pos=0).
//
// Stage C.5 (LLD §5.2). Always IS_CAUSAL=true, IS_PAGED=false (prefill
// runs in-buffer at the FA stage; paged write of the K/V happens
// AFTER attention, in the layer driver).
extern "C" LAIATH_LGRF_API
int laiath_esimd_sdp_hd256_bf16_band_swa(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const float* norm_alpha, uint16_t* o,
    int q_len, int kv_len, int n_q_heads, int n_kv_heads,
    int is_causal,
    int window_len)
{
    if (!is_causal) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] esimd_sdp_hd256_bf16_band_swa requires is_causal=1\n");
        return -1;
    }
    if (window_len <= 0) {
        // Caller should use _causal_lgrf for window_len=0 (avoids the
        // SWA branch DCE risk). Reject loudly so we surface bad routing.
        std::fprintf(stderr,
            "[LAIATH-LGRF] esimd_sdp_hd256_bf16_band_swa: window_len must be > 0 (got %d)\n",
            window_len);
        return -1;
    }
    try {
        auto& queue = get_queue();
        int groupH = n_q_heads;
        int groupV = (q_len + 127) / 128;
        sycl::nd_range<2> nd_range({(size_t)(32 * groupH), (size_t)groupV}, {32, 1});
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(nd_range, [=](sycl::nd_item<2> ndi) SYCL_ESIMD_KERNEL {
                // Gemma 4 SWA prefill: scale=1.0 (Q-norm/K-norm fold the
                // 1/sqrt(HD) into the projections), so request the
                // QK_SCALE_INV_SQRT_HD=false specialization. Without this,
                // scores are divided by 16 → softmax degenerates → token
                // loops at seq_len > 256.
                sdpHd256Bf16Causal<true, /*IS_PAGED=*/false,
                                    /*QK_SCALE_INV_SQRT_HD=*/false>(
                    (uint8_t*)q, (uint8_t*)k, (uint8_t*)v,
                    (uint8_t*)norm_alpha, (uint8_t*)o,
                    q_len, kv_len, n_q_heads, n_kv_heads, ndi,
                    /*block_table=*/nullptr,
                    /*page_size=*/0,
                    /*total_pool_rows=*/0,
                    /*window_len=*/window_len);
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] esimd_sdp_hd256_bf16_band_swa error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] esimd_sdp_hd256_bf16_band_swa error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] esimd_sdp_hd256_bf16_band_swa unknown foreign exception\n");
        return -3;
    }
}

