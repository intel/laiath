// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// LAIATH GQA Non-causal Cross-Attention SYCL kernel (BF16 I/O, F32 accum).
//
// Used by the DFlash draft model (Qwen3-8B-DFlash-b16). Every query position
// attends to the full [ctx_len + q_len] key sequence with NO causal mask.
//
// LAYOUT — head-major, GQA PRE-EXPANDED by caller.
// The caller (Phase 4) must expand K/V from `[n_kv_heads, seq, head_dim]` to
// `[n_q_heads, seq, head_dim]` via `laiath_repeat_kv_bf16` BEFORE invoking
// this kernel. `n_kv_heads` is accepted for signature clarity and so the
// kernel can validate `n_q_heads % n_kv_heads == 0`; internally both K and
// V are iterated with `n_q_heads` rows (= 1 head per query head).
//
//   Q:   [n_q_heads, seq_q, head_dim]   BF16 (u16 bit pattern)
//   K:   [n_q_heads, seq_k, head_dim]   BF16   (seq_k = ctx_len + seq_q)
//   V:   [n_q_heads, seq_k, head_dim]   BF16
//   dst: [n_q_heads, seq_q, head_dim]   F32
//
// PIPELINE
//   1. scores_f32 = Q @ K^T                   oneDNN batched BF16×BF16 -> F32
//                                             shape [n_heads, seq_q, seq_k]
//   2. softmax_bf16 = f32_to_bf16(softmax(scale·scores_f32))   // fused, no mask
//                                             custom SYCL kernel, one WG/row
//                                             (laiath_scale_softmax_bf16_out)
//   3. dst = softmax_bf16 @ V                 oneDNN batched BF16×BF16 -> F32
//                                             shape [n_heads, seq_q, head_dim]
//
// Task #83: phase 2+3 (softmax + f32→bf16) fused into one launch via
// `laiath_scale_softmax_bf16_out`. The pre-fusion code path kept a
// `softmax_f32` scratch in between — that buffer is gone.
//
// Scratch: file-static and persistent across calls, grown on demand
// (ADR-010 §2.3). The former per-call malloc/free pair forced a
// `queue.wait()` per layer per round purely to make the free safe; with a
// persistent buffer that wait only fires on a capacity GROWTH.

#include <sycl/sycl.hpp>
#include <cstdio>
#include <cmath>
#include "ffi.h"

extern sycl::queue& get_queue();

// Tracked device-only USM allocator (gpu_runtime.cpp). Not in ffi.h, so
// forward-declared here alongside this file's other same-DLL externs. Using
// it instead of a raw `sycl::malloc_device` is what puts this scratch on the
// USM residency ledger (ADR-009 R19's secondary finding).
extern "C" LAIATH_API void* laiath_gpu_malloc_device_only(long long bytes);

// Forward declarations for symbols implemented in element_wise.cpp /
// onednn_ops.cpp (same DLL, extern "C" — no name mangling concerns).
// Deterministic variants (onednn_ops.cpp). Used by the DFlash2 draft's
// attention below: both products have M = q_len (<= 8), so the deterministic
// kernel costs effectively nothing, while the default primitive is free to use
// an atomic split-K reduction whose accumulation order is GPU-scheduling
// dependent. The P·V product in particular has K = kv_len, which grows every
// decode round, so oneDNN re-selects a primitive per round and some rounds
// land on a non-deterministic kernel.
extern "C" int laiath_onednn_matmul_bf16_batched_det(
    const void* a_bf16, const void* b_bf16, float* c,
    int batch, int M, int K, int N);

extern "C" int laiath_onednn_matmul_bf16_batched_bt_det(
    const void* a_bf16, const void* b_bf16, float* c,
    int batch, int M, int K, int N);

extern "C" int laiath_scale_softmax_bf16_out(
    const float* scores, unsigned short* dst,
    int n_heads, int q_len, int kv_len, float scale);

// element_wise.cpp: row qi of each head masks cols > start_pos + qi to -inf
// before the softmax (exp(-inf) = 0, so a masked col writes an exact BF16 0).
extern "C" int laiath_causal_scale_softmax_bf16_out(
    const float* scores, unsigned short* dst,
    int n_heads, int q_len, int kv_len, int start_pos, float scale);

// ---------------------------------------------------------------------------
// Persistent scratch (ADR-010 §2.3).
//
// Plain file-static, deliberately NOT thread_local: the only caller
// (`drafts/dflash.rs::dflash_forward`) runs on the single driver thread that
// DFlash2/DSpark already enforce via `--max-concurrent 1` (ADR-009 §4.2/§4.7).
// A thread_local would silently allocate a per-thread copy and hide a real
// concurrency violation instead of exposing it.
// ---------------------------------------------------------------------------
namespace {
float*          g_an_scores    = nullptr;
unsigned short* g_an_softmax   = nullptr;
size_t          g_an_cap_elems = 0;
// Context the buffers were allocated on. `laiath_gpu_reset()` destroys the
// sycl::context after a device fault, which dangles them; a plain queue
// rebuild (`laiath_gpu_recycle_queue()` / shutdown+init) keeps the
// platform-default context alive and the pointers valid. Keying on CONTEXT,
// not queue, is the same distinction prefill_gemm_quant.cpp:115-127 draws —
// keying on the queue would leak the (still-valid) scratch on every rebuild.
sycl::context*  g_an_ctx       = nullptr;

// Returns 0 on success, -3 on allocation failure.
int an_ensure_scratch(sycl::queue& queue, size_t need_elems) {
    const sycl::context cur_ctx = queue.get_context();
    if (g_an_ctx && *g_an_ctx != cur_ctx) {
        // Old context is gone; freeing against it would fault. Drop.
        g_an_scores = nullptr;
        g_an_softmax = nullptr;
        g_an_cap_elems = 0;
        delete g_an_ctx;
        g_an_ctx = nullptr;
    }
    if (g_an_scores && g_an_softmax && need_elems <= g_an_cap_elems) return 0;

    if (g_an_scores || g_an_softmax) {
        // The ONLY remaining sync point in this kernel, and it fires on a
        // capacity growth only: earlier layers' submissions may still be
        // reading the buffers we are about to free.
        queue.wait();
        laiath_gpu_free(g_an_scores);
        laiath_gpu_free(g_an_softmax);
        g_an_scores = nullptr;
        g_an_softmax = nullptr;
        g_an_cap_elems = 0;
    }

    // 25% headroom. `seq_k` grows by a few tokens per decode round, so sizing
    // exactly would re-trigger growth every round and defeat the point.
    const size_t cap = need_elems + need_elems / 4;
    g_an_scores = static_cast<float*>(
        laiath_gpu_malloc_device_only(static_cast<long long>(cap * sizeof(float))));
    g_an_softmax = static_cast<unsigned short*>(
        laiath_gpu_malloc_device_only(
            static_cast<long long>(cap * sizeof(unsigned short))));
    if (!g_an_scores || !g_an_softmax) {
        laiath_gpu_free(g_an_scores);
        laiath_gpu_free(g_an_softmax);
        g_an_scores = nullptr;
        g_an_softmax = nullptr;
        return -3;
    }
    g_an_cap_elems = cap;
    if (!g_an_ctx) g_an_ctx = new sycl::context(cur_ctx);
    return 0;
}
}  // namespace

// ---------------------------------------------------------------------------
// Causal-tail extension (DSpine draft, task 11-09-dspine-qwen38-27b-s2 KA).
//
// Reuse-before-new: the DSpine draft's block-causal attention is this same
// 3-launch pipeline with the softmax swapped for the already-shipped causal
// one. No new device kernel.
//
//   causal_tail == 0       : non-causal (every query row sees all seq_k rows).
//                            Launch sequence identical to the pre-extension
//                            `laiath_gqa_attention_noncausal` (DFlash2/DSpark).
//   causal_tail == seq_q   : block-causal. The last seq_q K/V rows are the
//                            query block itself; query row i sees every
//                            context row [0, seq_k - seq_q) plus block rows
//                            0..i, i.e. cols <= (seq_k - seq_q) + i.
//   anything else          : rejected (-2). Only the two shapes above have a
//                            caller; a partial tail has no defined meaning.
//
// Masked cols get an exact 0 probability, so they contribute 0 * V to P.V
// (V rows are finite draft activations).
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_gqa_attention_noncausal_ct(
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    float* dst,
    int seq_q, int seq_k, int n_q_heads, int n_kv_heads, int head_dim,
    float scale, int causal_tail)
{
    try {
        auto& queue = get_queue();

        // GQA contract. Caller must have pre-expanded K/V to n_q_heads rows.
        if (n_q_heads <= 0 || n_kv_heads <= 0 || (n_q_heads % n_kv_heads) != 0) {
            std::fprintf(stderr,
                "[LAIATH] gqa_attention_noncausal: bad head counts "
                "(n_q=%d, n_kv=%d)\n", n_q_heads, n_kv_heads);
            return -2;
        }
        if (seq_q <= 0 || seq_k <= 0 || head_dim <= 0) {
            std::fprintf(stderr,
                "[LAIATH] gqa_attention_noncausal: bad shape "
                "(seq_q=%d, seq_k=%d, head_dim=%d)\n", seq_q, seq_k, head_dim);
            return -2;
        }
        if (causal_tail != 0 && (causal_tail != seq_q || seq_q > seq_k)) {
            std::fprintf(stderr,
                "[LAIATH] gqa_attention_noncausal: bad causal_tail "
                "(causal_tail=%d, seq_q=%d, seq_k=%d; must be 0 or seq_q <= seq_k)\n",
                causal_tail, seq_q, seq_k);
            return -2;
        }

        const size_t scores_elems =
            static_cast<size_t>(n_q_heads) * seq_q * seq_k;

        // Scratch buffers. After #83's fusion, `softmax_f32` is gone —
        // `scale_softmax_bf16_out` writes BF16 directly from scores_f32.
        if (an_ensure_scratch(queue, scores_elems) != 0) {
            std::fprintf(stderr,
                "[LAIATH] gqa_attention_noncausal: scratch alloc failed "
                "(need %zu + %zu bytes)\n",
                scores_elems * 4, scores_elems * 2);
            return -3;
        }
        float* scores_f32 = g_an_scores;
        unsigned short* softmax_bf16 = g_an_softmax;

        // Phase 1: scores = Q @ K^T  -> [n_heads, q_len, kv_len]
        int rc = laiath_onednn_matmul_bf16_batched_bt_det(
            q_bf16, k_bf16, scores_f32,
            /*batch=*/n_q_heads,
            /*M=*/seq_q,
            /*K=*/head_dim,
            /*N=*/seq_k);
        if (rc == 0) {
            if (causal_tail == 0) {
                // Phase 2+3 fused: scale + non-causal softmax → BF16 in one kernel.
                rc = laiath_scale_softmax_bf16_out(scores_f32, softmax_bf16,
                                                    n_q_heads, seq_q, seq_k, scale);
            } else {
                // Block-causal: row i keeps cols <= (seq_k - seq_q) + i.
                rc = laiath_causal_scale_softmax_bf16_out(
                    scores_f32, softmax_bf16, n_q_heads, seq_q, seq_k,
                    /*start_pos=*/seq_k - seq_q, scale);
            }
        }
        if (rc == 0) {
            // Phase 4: dst = softmax @ V  -> [n_heads, q_len, head_dim]
            rc = laiath_onednn_matmul_bf16_batched_det(
                softmax_bf16, v_bf16, dst,
                /*batch=*/n_q_heads,
                /*M=*/seq_q,
                /*K=*/seq_k,
                /*N=*/head_dim);
        }

        // No wait, no free. The scratch is persistent, so nothing here is
        // racing a deallocation. Ordering — both within a call (oneDNN's
        // stream is made from this same in-order queue, onednn_ops.cpp:40)
        // and across calls, where the 5 draft layers now share one scratch —
        // comes from the in-order queue itself, and `dst` is consumed by the
        // next device kernel (`drafts/dflash.rs:1022`), never by the host.
        return rc;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] gqa_attention_noncausal error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] gqa_attention_noncausal error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] gqa_attention_noncausal unknown foreign exception\n");
        return -3;
    }
}

// Pre-extension entry, unchanged signature: the causal_tail == 0 sentinel.
// DFlash2/DSpark callers (`drafts/dflash.rs`) keep calling this symbol.
extern "C" LAIATH_API
int laiath_gqa_attention_noncausal(
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    float* dst,
    int seq_q, int seq_k, int n_q_heads, int n_kv_heads, int head_dim,
    float scale)
{
    return laiath_gqa_attention_noncausal_ct(
        q_bf16, k_bf16, v_bf16, dst, seq_q, seq_k,
        n_q_heads, n_kv_heads, head_dim, scale, /*causal_tail=*/0);
}
