// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ViT tiled/flash NONCAUSAL attention (Qwen3.5/3.6-VL vision support,
// Phase 4), doubleGRF variant.
//
// This file is compiled with -doubleGRF (see build.rs) into the satellite
// DLL `laiath_kernels_lgrf.dll`. Mirrors sdp_hd256_bf16io_causal_lgrf.cpp's
// FFI-wrapper style: forwards to the ESIMD kernel in
// vit_flash_attn_noncausal.h.
//
// Plain MHA (n_q_heads == n_kv_heads, no GQA), head_dim=72 (padded to 80
// in-register only — host buffers stay real 72-wide), noncausal (every Q
// tile sweeps ALL KV chunks, no skip). Q/K/V are BF16 (u16 bit patterns,
// head-major); output is F32.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include <exception>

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
            std::fprintf(stderr, "[LAIATH-LGRF-VIT-FLASH-ATTN] queue init failed: %s\n", e.what());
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

#include "vit_flash_attn_noncausal.h"

extern "C" LAIATH_LGRF_API
int laiath_vit_flash_attn_noncausal(
    const uint16_t* q_bf16,
    const uint16_t* k_bf16,
    const uint16_t* v_bf16,
    float*          dst,
    int             p,             // K/V sequence length (full P)
    int             q_row_count,   // K2: # of Q rows this call owns; Q/O buffers
                                   // are q_row_count-tall, K/V stay P-tall. For
                                   // an untiled full-P call, pass q_row_count==p.
    int             n_heads,
    int             head_dim,
    float           scale)
{
    if (head_dim != 72) return -1;
    if (q_row_count <= 0 || p <= 0) return -1;

    try {
        auto& queue = get_queue();
        // K2: grid Y ranges over Q-tile blocks of THIS call's q_row_count rows,
        // NOT the full p. The kernel's K/V sweep is still keyed on p internally.
        int groupV = (q_row_count + 127) / 128;
        sycl::nd_range<2> nd_range({(size_t)(32 * n_heads), (size_t)groupV}, {32, 1});
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(nd_range, [=](sycl::nd_item<2> ndi) SYCL_ESIMD_KERNEL {
                vitFlashAttnNoncausal(
                    (uint8_t*)q_bf16, (uint8_t*)k_bf16, (uint8_t*)v_bf16,
                    (uint8_t*)dst,
                    (uint32_t)p, (uint32_t)q_row_count, (uint32_t)n_heads,
                    scale, ndi);
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] vit_flash_attn_noncausal error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] vit_flash_attn_noncausal std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr,
            "[LAIATH-LGRF] vit_flash_attn_noncausal unknown foreign exception\n");
        return -3;
    }
}
