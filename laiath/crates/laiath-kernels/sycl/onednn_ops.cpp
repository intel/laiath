// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// oneDNN-backed operation wrappers for LAIATH.
//
// Uses SYCL interop to share the existing LAIATH queue and USM pointers
// with oneDNN primitives — zero-copy integration.
//
// Optimizations:
//   1. No stream.wait() — in-order queue guarantees ordering with custom kernels
//   2. Primitive caching — JIT compile once per dimension, reuse across calls
//   3. Memory object reuse — set_data_handle() instead of re-creating

#include <sycl/sycl.hpp>
#include "oneapi/dnnl/dnnl.hpp"
#include "oneapi/dnnl/dnnl_sycl.hpp"
#include "onednn_dims.h"
#include <cstdio>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <tuple>
#include "ffi.h"
#include "exec_ctx.h"

// Access the global SYCL queue from gpu_runtime.cpp
extern sycl::queue& get_queue();

using namespace dnnl;

// ---------------------------------------------------------------------------
// Global oneDNN state (lazy-initialized from LAIATH's existing SYCL queue)
// ---------------------------------------------------------------------------

// Multi-card (KD2b, S4): one instance per process for the single-card path (no context bound: exactly the old
// statics); a thread with a bound LaiathExecCtx gets that context's own engine / stream on its card's queue
// (laiath_exec_ext, released with the context). `built_q` is the queue `str` was built from (ensure_onednn_init).
struct DnnlEngState {
    engine* eng = nullptr;
    stream* str = nullptr;
    sycl::queue* built_q = nullptr;
    void mc_release(LaiathExecCtx*) {
        delete str; str = nullptr;
        delete eng; eng = nullptr;
        delete built_q; built_q = nullptr;
    }
};
static DnnlEngState g_dnnl_eng_single;
static inline DnnlEngState& dnnl_eng_st() {
    LaiathExecCtx* c = laiath_exec_tls_ctx;
    return c ? laiath_exec_ext<DnnlEngState>(c, &g_dnnl_eng_single) : g_dnnl_eng_single;
}

static int ensure_onednn_init() {
    // QUEUE-IDENTITY SELF-HEAL (mirrors prefill_gemm_quant.cpp's
    // pgq_ensure_onednn(), lines 116-168).
    //
    // `dnnl_eng_st().str` wraps the sycl::queue that was active at FIRST oneDNN
    // call. `laiath_gpu_recycle_queue()` deletes and rebuilds g_queue WITHOUT
    // tearing oneDNN down (gpu_runtime.cpp:716-755) — and because
    // sycl_interop::make_stream copies a REFCOUNTED queue handle, the old queue
    // survives that delete. oneDNN would then keep submitting to the OLD queue
    // while every ESIMD/SYCL kernel submits to the NEW one: two independent
    // in-order queues with NO synchronization between them. No crash, just
    // silent cross-queue races where a matmul can read an input before the
    // kernel that produced it has completed.
    //
    // gpu_runtime.cpp:218-222 documents exactly this hazard for the
    // laiath_gpu_reset() path (which correctly calls laiath_onednn_shutdown()
    // first); the recycle path was missing the equivalent. Rather than rely on
    // every future queue-lifecycle change remembering to tear us down, detect
    // it here and rebuild.
    //
    // The CONTEXT is preserved across a recycle, so dnnl_eng_st().eng (built from
    // dev+ctx) and the primitive cache stay valid — only the stream needs
    // rebuilding. A context change is the reset path, which tears everything
    // down via laiath_onednn_shutdown().
    if (dnnl_eng_st().eng && dnnl_eng_st().built_q) {
        auto& cur = get_queue();
        if (*dnnl_eng_st().built_q != cur) {
            std::fprintf(stderr,
                "[LAIATH] oneDNN: active SYCL queue CHANGED since init — "
                "rebuilding dnnl stream on the new queue. (Was submitting to a "
                "different queue than the compute kernels: cross-queue race.)\n");
            std::fflush(stderr);
            try {
                delete dnnl_eng_st().str;
                dnnl_eng_st().str = new stream(sycl_interop::make_stream(*dnnl_eng_st().eng, cur));
                delete dnnl_eng_st().built_q;
                dnnl_eng_st().built_q = new sycl::queue(cur);
            } catch (const dnnl::error& e) {
                std::fprintf(stderr, "[LAIATH] oneDNN stream rebuild failed: %s\n", e.what());
                return -1;
            }
        }
    }
    if (dnnl_eng_st().eng) return 0;
    try {
        auto& q = get_queue();
        auto dev = q.get_device();
        auto ctx = q.get_context();
        dnnl_eng_st().eng = new engine(sycl_interop::make_engine(dev, ctx));
        dnnl_eng_st().str = new stream(sycl_interop::make_stream(*dnnl_eng_st().eng, q));
        dnnl_eng_st().built_q = new sycl::queue(q);
        std::fprintf(stderr, "[LAIATH] oneDNN initialized (sharing SYCL queue)\n");
        return 0;
    } catch (const dnnl::error& e) {
        std::fprintf(stderr, "[LAIATH] oneDNN init failed: %s (status=%d)\n",
                     e.what(), (int)e.status);
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] oneDNN init failed: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] oneDNN init unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Primitive cache — keyed by (op_type, dim0, dim1, dim2, dim3)
// ---------------------------------------------------------------------------

struct DimKey {
    int op;  // operation type enum
    int d0, d1, d2, d3;
    bool operator==(const DimKey& o) const {
        return op == o.op && d0 == o.d0 && d1 == o.d1 && d2 == o.d2 && d3 == o.d3;
    }
};

struct DimKeyHash {
    // Plain integer mixing on the field values (same scheme as PgqKeyHash in
    // prefill_gemm_quant.cpp) instead of std::hash<int>, whose MSVC
    // implementation hashes the object representation byte by byte.
    size_t operator()(const DimKey& k) const {
        size_t h = (size_t)(uint32_t)k.op * (size_t)0x9e3779b97f4a7c15ULL;
        h ^= (size_t)(uint32_t)k.d0 + 0x9e3779b9ULL + (h << 6) + (h >> 2);
        h ^= (size_t)(uint32_t)k.d1 + 0x9e3779b9ULL + (h << 6) + (h >> 2);
        h ^= (size_t)(uint32_t)k.d2 + 0x9e3779b9ULL + (h << 6) + (h >> 2);
        h ^= (size_t)(uint32_t)k.d3 + 0x9e3779b9ULL + (h << 6) + (h >> 2);
        return h;
    }
};

enum OpType {
    OP_SOFTMAX = 0,
    OP_MATMUL,
    OP_BATCHED_MATMUL,
    OP_SIGMOID,
    OP_ADD,
    OP_MUL,
    OP_RMS_NORM,
    OP_MATMUL_BF16,               // BF16 A/B, F32 C
    OP_MATMUL_BF16_BATCHED,       // [batch, M, K] BF16 × [batch, K, N] BF16 → [batch, M, N] F32
    OP_MATMUL_BF16_BATCHED_DET,   // as OP_MATMUL_BF16_BATCHED, set_deterministic(true)
    OP_MATMUL_BF16_BATCHED_BT,    // [batch, M, K] BF16 × [batch, N, K]^T BF16 → [batch, M, N] F32
    OP_MATMUL_BF16_BATCHED_BT_DET, // as above, but created with set_deterministic(true)
    OP_MATMUL_BF16_BT,            // [M, K] BF16 × [N, K] (logical [K,N] via format_tag::ba) BF16 → [M, N] F32
    OP_MATMUL_BF16_BT_BF16OUT,     // [M, K] BF16 × [N, K] (logical [K,N] via format_tag::ba) BF16 → [M, N] BF16
};

struct CachedPrimitive {
    dnnl::primitive prim;
    // Pre-built memory objects with placeholders — just swap data handles
    memory src_mem, dst_mem;
    // Extra memories for ops that need them (weights, scale, etc.)
    memory extra_mem0, extra_mem1;
};

// Primitive cache, per context like DnnlEngState (a primitive is tied to its engine's device). Created after the
// engine state on every path (each op calls ensure_onednn_init first), so a context releases it first.
struct DnnlCacheState {
    std::unordered_map<DimKey, CachedPrimitive, DimKeyHash> cache;
    void mc_release(LaiathExecCtx*) { cache.clear(); }
};
static DnnlCacheState g_dnnl_cache_single;
static inline std::unordered_map<DimKey, CachedPrimitive, DimKeyHash>& dnnl_cache() {
    LaiathExecCtx* c = laiath_exec_tls_ctx;
    return (c ? laiath_exec_ext<DnnlCacheState>(c, &g_dnnl_cache_single) : g_dnnl_cache_single).cache;
}

// ---------------------------------------------------------------------------
// Helper: wrap USM pointer into a pre-existing memory object (fast path)
// or create a new one (cold path)
// ---------------------------------------------------------------------------

static memory make_usm_mem(const memory::desc& md, void* ptr) {
    return laiath_dnnl::usm_memory(md, *dnnl_eng_st().eng, ptr);
}

// ---------------------------------------------------------------------------
// MatMul: C[M,N] = A[M,K] x B[K,N]
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_onednn_matmul(const float* a, const float* b, float* c,
                         int M, int K, int N) {
    if (ensure_onednn_init() != 0) return -1;
    // Secondary fix (device-fault recovery, 2026-07): track whether THIS call
    // inserted a fresh cache entry on the cold path. The cold path builds the
    // primitive + memory objects and emplaces them into dnnl_cache() BEFORE the
    // .execute() that can throw on a device OOM. If we leave the entry after a
    // throw, a LATER same-dimension request would find it on the cache-HIT path
    // and set_data_handle()/execute() a primitive bound to the now-dead queue —
    // a dangling-handle use-after-free. On a cold-insert throw we erase the
    // entry so the retry rebuilds it cleanly against the (post-reset) queue.
    DimKey key{OP_MATMUL, M, K, N, 0};
    bool cold_inserted = false;
    try {
        auto it = dnnl_cache().find(key);
        if (it == dnnl_cache().end()) {
            auto a_md = laiath_dnnl::md({M, K}, memory::data_type::f32, memory::format_tag::ab);
            auto b_md = laiath_dnnl::md({K, N}, memory::data_type::f32, memory::format_tag::ab);
            auto c_md = laiath_dnnl::md({M, N}, memory::data_type::f32, memory::format_tag::ab);
            auto pd = matmul::primitive_desc(*dnnl_eng_st().eng, a_md, b_md, c_md);
            CachedPrimitive cp;
            cp.prim = matmul(pd);
            cp.src_mem = make_usm_mem(a_md, const_cast<float*>(a));
            cp.extra_mem0 = make_usm_mem(b_md, const_cast<float*>(b));
            cp.dst_mem = make_usm_mem(c_md, c);
            it = dnnl_cache().emplace(key, std::move(cp)).first;
            cold_inserted = true;
        } else {
            it->second.src_mem.set_data_handle(const_cast<float*>(a));
            it->second.extra_mem0.set_data_handle(const_cast<float*>(b));
            it->second.dst_mem.set_data_handle(c);
        }
        laiath_dnnl::execute(it->second.prim, *dnnl_eng_st().str,
            {{DNNL_ARG_SRC, it->second.src_mem},
             {DNNL_ARG_WEIGHTS, it->second.extra_mem0},
             {DNNL_ARG_DST, it->second.dst_mem}});
        return 0;
    } catch (const dnnl::error& e) {
        if (cold_inserted) dnnl_cache().erase(key);
        std::fprintf(stderr, "[oneDNN] matmul failed: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        if (cold_inserted) dnnl_cache().erase(key);
        std::fprintf(stderr, "[oneDNN] matmul std error: %s\n", e.what());
        return -2;
    } catch (...) {
        if (cold_inserted) dnnl_cache().erase(key);
        std::fprintf(stderr, "[oneDNN] matmul unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// BF16 Batched MatMul: C[B,M,N] = A[B,M,K] x B[B,K,N]
// A, B BF16 (u16 bit pattern); C F32. Used for per-head attention Q@K^T and
// attn@V — batch dim indexes heads. With `transposed_b = true` the caller
// passes B as [batch, N, K] and expects B^T × A.
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_onednn_matmul_bf16_batched(
    const void* a_bf16, const void* b_bf16, float* c,
    int batch, int M, int K, int N)
{
    if (ensure_onednn_init() != 0) return -1;
    try {
        DimKey key{OP_MATMUL_BF16_BATCHED, batch, M, K, N};
        auto it = dnnl_cache().find(key);
        if (it == dnnl_cache().end()) {
            auto a_md = laiath_dnnl::md({batch, M, K}, memory::data_type::bf16, memory::format_tag::abc);
            auto b_md = laiath_dnnl::md({batch, K, N}, memory::data_type::bf16, memory::format_tag::abc);
            auto c_md = laiath_dnnl::md({batch, M, N}, memory::data_type::f32,  memory::format_tag::abc);
            auto pd = matmul::primitive_desc(*dnnl_eng_st().eng, a_md, b_md, c_md);
            CachedPrimitive cp;
            cp.prim = matmul(pd);
            cp.src_mem = make_usm_mem(a_md, const_cast<void*>(a_bf16));
            cp.extra_mem0 = make_usm_mem(b_md, const_cast<void*>(b_bf16));
            cp.dst_mem = make_usm_mem(c_md, c);
            it = dnnl_cache().emplace(key, std::move(cp)).first;
        } else {
            it->second.src_mem.set_data_handle(const_cast<void*>(a_bf16));
            it->second.extra_mem0.set_data_handle(const_cast<void*>(b_bf16));
            it->second.dst_mem.set_data_handle(c);
        }
        laiath_dnnl::execute(it->second.prim, *dnnl_eng_st().str,
            {{DNNL_ARG_SRC, it->second.src_mem},
             {DNNL_ARG_WEIGHTS, it->second.extra_mem0},
             {DNNL_ARG_DST, it->second.dst_mem}});
        return 0;
    } catch (const dnnl::error& e) {
        std::fprintf(stderr, "[oneDNN] matmul_bf16_batched failed: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[oneDNN] matmul_bf16_batched std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[oneDNN] matmul_bf16_batched unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Deterministic sibling of laiath_onednn_matmul_bf16_batched.
//
// Same shapes/layouts/math; the primitive is created with
// `set_deterministic(true)`. See laiath_onednn_matmul_bf16_batched_bt_det
// below for the full rationale — oneDNN's GPU GEMM guards its split-K atomic
// float reductions behind `#if !DETERMINISTIC && ATOMICS_SUPPORTED`, and
// `ONEDNN_DETERMINISTIC` is NOT an environment variable, so this must be set
// in code.
//
// Added for the DFlash2 R2R investigation: the draft's solo-path attention
// (`attention_noncausal.cpp`) calls this for the P·V product with
// `M = q_len` (8) and `K = kv_len`, which GROWS EVERY ROUND. Small M with a
// large, per-round-varying K is exactly the split-K regime, and a changing
// shape means oneDNN re-selects a primitive each round — so some rounds land
// on a non-deterministic kernel and others do not. That call site was missed
// by the earlier fix pass because it is C++ -> C++ inside this DLL, invisible
// to a Rust-side call-site grep.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_onednn_matmul_bf16_batched_det(
    const void* a_bf16, const void* b_bf16, float* c,
    int batch, int M, int K, int N)
{
    if (ensure_onednn_init() != 0) return -1;
    try {
        DimKey key{OP_MATMUL_BF16_BATCHED_DET, batch, M, K, N};
        auto it = dnnl_cache().find(key);
        if (it == dnnl_cache().end()) {
            auto a_md = laiath_dnnl::md({batch, M, K}, memory::data_type::bf16, memory::format_tag::abc);
            auto b_md = laiath_dnnl::md({batch, K, N}, memory::data_type::bf16, memory::format_tag::abc);
            auto c_md = laiath_dnnl::md({batch, M, N}, memory::data_type::f32,  memory::format_tag::abc);

            primitive_attr attr;
            attr.set_deterministic(true);
            matmul::primitive_desc pd;
            try {
                pd = matmul::primitive_desc(*dnnl_eng_st().eng, a_md, b_md, c_md, attr);
            } catch (const dnnl::error& e) {
                // Loudly, once: silently degrading would restore exactly the
                // nondeterminism this entry point exists to remove.
                static bool warned = false;
                if (!warned) {
                    warned = true;
                    std::fprintf(stderr,
                        "[oneDNN] no deterministic matmul available for "
                        "batch=%d M=%d K=%d N=%d (%s) — falling back to the "
                        "non-deterministic kernel.\n", batch, M, K, N, e.what());
                }
                pd = matmul::primitive_desc(*dnnl_eng_st().eng, a_md, b_md, c_md);
            }
            CachedPrimitive cp;
            cp.prim = matmul(pd);
            cp.src_mem = make_usm_mem(a_md, const_cast<void*>(a_bf16));
            cp.extra_mem0 = make_usm_mem(b_md, const_cast<void*>(b_bf16));
            cp.dst_mem = make_usm_mem(c_md, c);
            it = dnnl_cache().emplace(key, std::move(cp)).first;
        } else {
            it->second.src_mem.set_data_handle(const_cast<void*>(a_bf16));
            it->second.extra_mem0.set_data_handle(const_cast<void*>(b_bf16));
            it->second.dst_mem.set_data_handle(c);
        }
        laiath_dnnl::execute(it->second.prim, *dnnl_eng_st().str,
            {{DNNL_ARG_SRC, it->second.src_mem},
             {DNNL_ARG_WEIGHTS, it->second.extra_mem0},
             {DNNL_ARG_DST, it->second.dst_mem}});
        return 0;
    } catch (const dnnl::error& e) {
        std::fprintf(stderr, "[oneDNN] matmul_bf16_batched_det failed: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[oneDNN] matmul_bf16_batched_det std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[oneDNN] matmul_bf16_batched_det unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// BF16 Batched MatMul with B transposed-in-memory: A @ B^T.
//
//   A stored as [batch, M, K] (standard).
//   B stored as [batch, N, K] (NOT transposed in memory — each batch's B
//       is [N, K] row-major, which is K^T semantically).
//   oneDNN is told "B is [batch, K, N]" via custom strides, which means
//       stride(K-dim) = 1 (matches B's innermost), stride(N-dim) = K.
//   C = [batch, M, N] F32.
//
// Use case: Q @ K^T in multi-head attention. Q is [n_heads, q_len, head_dim];
// K is stored per-head as [kv_len, head_dim] (seq-major inside a head),
// and we want scores[h] = Q[h] @ K[h]^T = [q_len, kv_len].
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_onednn_matmul_bf16_batched_bt(
    const void* a_bf16, const void* b_bf16, float* c,
    int batch, int M, int K, int N)
{
    if (ensure_onednn_init() != 0) return -1;
    try {
        DimKey key{OP_MATMUL_BF16_BATCHED_BT, batch, M, K, N};
        auto it = dnnl_cache().find(key);
        if (it == dnnl_cache().end()) {
            auto a_md = laiath_dnnl::md({batch, M, K}, memory::data_type::bf16, memory::format_tag::abc);
            // B stored as [batch, N, K] but described as [batch, K, N]:
            //   batch stride = N*K,  K stride = 1 (innermost in memory),  N stride = K.
            memory::dims b_dims    = {batch, K, N};
            memory::dims b_strides = {(memory::dim)(N) * (memory::dim)(K),
                                      (memory::dim)1,
                                      (memory::dim)(K)};
            auto b_md = laiath_dnnl::md(b_dims, memory::data_type::bf16, b_strides);
            auto c_md = laiath_dnnl::md({batch, M, N}, memory::data_type::f32, memory::format_tag::abc);
            auto pd = matmul::primitive_desc(*dnnl_eng_st().eng, a_md, b_md, c_md);
            CachedPrimitive cp;
            cp.prim = matmul(pd);
            cp.src_mem = make_usm_mem(a_md, const_cast<void*>(a_bf16));
            cp.extra_mem0 = make_usm_mem(b_md, const_cast<void*>(b_bf16));
            cp.dst_mem = make_usm_mem(c_md, c);
            it = dnnl_cache().emplace(key, std::move(cp)).first;
        } else {
            it->second.src_mem.set_data_handle(const_cast<void*>(a_bf16));
            it->second.extra_mem0.set_data_handle(const_cast<void*>(b_bf16));
            it->second.dst_mem.set_data_handle(c);
        }
        laiath_dnnl::execute(it->second.prim, *dnnl_eng_st().str,
            {{DNNL_ARG_SRC, it->second.src_mem},
             {DNNL_ARG_WEIGHTS, it->second.extra_mem0},
             {DNNL_ARG_DST, it->second.dst_mem}});
        return 0;
    } catch (const dnnl::error& e) {
        std::fprintf(stderr, "[oneDNN] matmul_bf16_batched_bt failed: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[oneDNN] matmul_bf16_batched_bt std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[oneDNN] matmul_bf16_batched_bt unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Deterministic variant of laiath_onednn_matmul_bf16_batched_bt.
//
// Identical shapes, layouts and math to the function above; the only
// difference is that the primitive is created with a `primitive_attr` whose
// `set_deterministic(true)` is set. oneDNN's GPU GEMM kernels guard their
// split-K atomic float reductions behind `#if !DETERMINISTIC &&
// ATOMICS_SUPPORTED`, and the GPU gemm kernel catalog skips entries it reports
// as "Non deterministic kernel" once the attribute is set. Setting it
// therefore pins a fixed accumulation order and makes the result bit-exact
// run to run.
//
// IMPORTANT: `ONEDNN_DETERMINISTIC` is NOT a oneDNN environment variable.
// Determinism is attribute-only (`dnnl_primitive_attr_set_deterministic`);
// oneDNN silently ignores the env var, so trying to force this behaviour from
// the environment has no effect whatsoever. It must be set here, in code.
//
// Why a separate entry point instead of flipping the attribute on the shared
// function: `laiath_onednn_matmul_bf16_batched_bt` is also on the dense-model
// and Gemma4 attention paths (`model/dense.rs` x8, `attention_gemma4*.rs`),
// where M is large and the atomic split-K is a genuine throughput win. Only
// the DFlash2 selector projection needs bit-reproducibility, and there M is
// `drafts` (<= 8), so the deterministic kernel costs effectively nothing.
//
// Root cause this addresses: with the default primitive, the DFlash2 selector
// hidden projection produced a different bit pattern on EVERY dispatch (20/20
// unique hashes over bit-identical inputs), which feeds the candidate selector
// and randomizes the speculative accept length. Emitted tokens were never
// affected — the target model's argmax owns those, and the completion text is
// bit-identical across runs either way — so the symptom is purely run-to-run
// accept-length / decode-speed jitter.
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_onednn_matmul_bf16_batched_bt_det(
    const void* a_bf16, const void* b_bf16, float* c,
    int batch, int M, int K, int N)
{
    if (ensure_onednn_init() != 0) return -1;
    try {
        DimKey key{OP_MATMUL_BF16_BATCHED_BT_DET, batch, M, K, N};
        auto it = dnnl_cache().find(key);
        if (it == dnnl_cache().end()) {
            auto a_md = laiath_dnnl::md({batch, M, K}, memory::data_type::bf16, memory::format_tag::abc);
            // B stored as [batch, N, K] but described as [batch, K, N] —
            // identical to the non-deterministic sibling above.
            memory::dims b_dims    = {batch, K, N};
            memory::dims b_strides = {(memory::dim)(N) * (memory::dim)(K),
                                      (memory::dim)1,
                                      (memory::dim)(K)};
            auto b_md = laiath_dnnl::md(b_dims, memory::data_type::bf16, b_strides);
            auto c_md = laiath_dnnl::md({batch, M, N}, memory::data_type::f32, memory::format_tag::abc);

            primitive_attr attr;
            attr.set_deterministic(true);
            matmul::primitive_desc pd;
            try {
                pd = matmul::primitive_desc(*dnnl_eng_st().eng, a_md, b_md, c_md, attr);
            } catch (const dnnl::error& e) {
                // oneDNN reports "matching kernel not found in catalog" when
                // every implementation for this shape is marked non-
                // deterministic. Fall back so inference keeps running, but say
                // so loudly and exactly once: degrading silently would restore
                // precisely the nondeterminism this entry point exists to
                // remove, and the caller would have no way to know.
                static bool warned = false;
                if (!warned) {
                    warned = true;
                    std::fprintf(stderr,
                        "[oneDNN] no deterministic matmul available for "
                        "batch=%d M=%d K=%d N=%d (%s) — falling back to the "
                        "non-deterministic kernel; DFlash2 accept length will "
                        "remain unstable run to run.\n",
                        batch, M, K, N, e.what());
                }
                pd = matmul::primitive_desc(*dnnl_eng_st().eng, a_md, b_md, c_md);
            }
            CachedPrimitive cp;
            cp.prim = matmul(pd);
            cp.src_mem = make_usm_mem(a_md, const_cast<void*>(a_bf16));
            cp.extra_mem0 = make_usm_mem(b_md, const_cast<void*>(b_bf16));
            cp.dst_mem = make_usm_mem(c_md, c);
            it = dnnl_cache().emplace(key, std::move(cp)).first;
        } else {
            it->second.src_mem.set_data_handle(const_cast<void*>(a_bf16));
            it->second.extra_mem0.set_data_handle(const_cast<void*>(b_bf16));
            it->second.dst_mem.set_data_handle(c);
        }
        laiath_dnnl::execute(it->second.prim, *dnnl_eng_st().str,
            {{DNNL_ARG_SRC, it->second.src_mem},
             {DNNL_ARG_WEIGHTS, it->second.extra_mem0},
             {DNNL_ARG_DST, it->second.dst_mem}});
        return 0;
    } catch (const dnnl::error& e) {
        std::fprintf(stderr, "[oneDNN] matmul_bf16_batched_bt_det failed: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[oneDNN] matmul_bf16_batched_bt_det std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[oneDNN] matmul_bf16_batched_bt_det unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// BF16 MatMul with B in LAIATH-native [N,K] row-major (logically [K,N] via
// format_tag::ba). Used by router + GDN α/β prefill GEMM where the weight is
// stored row-major as [out_features, in_features] (matching the per-row
// custom matvec layout `weight + r*ncols`).
//
//   A: [M, K] bf16 row-major  (activations)
//   B: [N, K] bf16 row-major in memory; oneDNN sees logical [K, N] with
//      strides {1, K} = format_tag::ba (column-major) → A @ B^T semantically.
//   C: [M, N] f32 row-major   (oneDNN bf16 matmul accumulates in f32)
//
// On Xe2 (BMG) this dispatches to the native XMX BF16 path.
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_onednn_matmul_bf16_bt(const uint16_t* a_bf16, const uint16_t* b_bf16, float* c_f32,
                                 int M, int K, int N) {
    if (ensure_onednn_init() != 0) return -1;
    try {
        DimKey key{OP_MATMUL_BF16_BT, M, K, N, 0};
        auto it = dnnl_cache().find(key);
        if (it == dnnl_cache().end()) {
            auto a_md = laiath_dnnl::md({M, K}, memory::data_type::bf16, memory::format_tag::ab);
            // Logical [K, N], physical [N, K] row-major in memory:
            //   stride(K-dim) = 1 (innermost),  stride(N-dim) = K.
            auto b_md = laiath_dnnl::md({K, N}, memory::data_type::bf16, memory::format_tag::ba);
            auto c_md = laiath_dnnl::md({M, N}, memory::data_type::f32, memory::format_tag::ab);
            auto pd = matmul::primitive_desc(*dnnl_eng_st().eng, a_md, b_md, c_md);
            std::fprintf(stderr, "[oneDNN] matmul_bf16_bt impl=%s (M=%d K=%d N=%d)\n",
                         pd.impl_info_str(), M, K, N);
            CachedPrimitive cp;
            cp.prim = matmul(pd);
            cp.src_mem    = make_usm_mem(a_md, const_cast<uint16_t*>(a_bf16));
            cp.extra_mem0 = make_usm_mem(b_md, const_cast<uint16_t*>(b_bf16));
            cp.dst_mem    = make_usm_mem(c_md, c_f32);
            it = dnnl_cache().emplace(key, std::move(cp)).first;
        } else {
            it->second.src_mem.set_data_handle(const_cast<uint16_t*>(a_bf16));
            it->second.extra_mem0.set_data_handle(const_cast<uint16_t*>(b_bf16));
            it->second.dst_mem.set_data_handle(c_f32);
        }
        laiath_dnnl::execute(it->second.prim, *dnnl_eng_st().str,
            {{DNNL_ARG_SRC, it->second.src_mem},
             {DNNL_ARG_WEIGHTS, it->second.extra_mem0},
             {DNNL_ARG_DST, it->second.dst_mem}});
        return 0;
    } catch (const dnnl::error& e) {
        std::fprintf(stderr, "[oneDNN] matmul_bf16_bt failed: %s (M=%d K=%d N=%d)\n",
                     e.what(), M, K, N);
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[oneDNN] matmul_bf16_bt std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[oneDNN] matmul_bf16_bt unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// f32-input variant of laiath_onednn_matmul_bf16_bt: stages input f32 to bf16
// in a private device scratch, then dispatches the bf16 GEMM. Caller need not
// pre-stage activations to bf16 — matches the existing
// `laiath_onednn_prefill_dense_q*_f32in` convention.
//
//   A:  [M, K] f32 row-major (input activations) — staged to bf16 internally.
//   B:  [N, K] bf16 row-major (logical [K, N] via format_tag::ba).
//   C:  [M, N] f32 row-major.
//
// The internal scratch is a single static device buffer growing on demand
// (16 MB default). Bf16 truncation is bit-identical to `bf16(f32)` cast and
// thus lossless when the input is already bf16-round-tripped (which holds
// when LAIATH_BF16_ACT=1 is set on the model).
// ---------------------------------------------------------------------------
static uint16_t* g_bf16_bt_in_scratch = nullptr;
static size_t    g_bf16_bt_in_scratch_bytes = 0;
static std::mutex g_bf16_bt_in_mtx;

static uint16_t* ensure_bf16_bt_input_scratch(sycl::queue& q, size_t need_bytes) {
    constexpr size_t kDefault = 16 * 1024 * 1024; // 16 MB
    if (laiath_exec_tls_ctx)  // multi-card (KD2b, S9): this card's own grow-only scratch
        return static_cast<uint16_t*>(laiath_ctx_scratch("onednn.bf16_bt_in", std::max(kDefault, need_bytes)));
    std::lock_guard<std::mutex> g(g_bf16_bt_in_mtx);
    if (need_bytes > g_bf16_bt_in_scratch_bytes) {
        if (g_bf16_bt_in_scratch) sycl::free(g_bf16_bt_in_scratch, q);
        size_t alloc = std::max(kDefault, need_bytes);
        g_bf16_bt_in_scratch = sycl::malloc_device<uint16_t>(alloc / 2, q);
        g_bf16_bt_in_scratch_bytes = alloc;
        if (!g_bf16_bt_in_scratch) {
            std::fprintf(stderr, "[oneDNN] bf16_bt input scratch alloc failed (%zu)\n", alloc);
            return nullptr;
        }
    }
    return g_bf16_bt_in_scratch;
}

extern "C" LAIATH_API
int laiath_onednn_matmul_bf16_bt_f32in(const float* a_f32, const uint16_t* b_bf16, float* c_f32,
                                        int M, int K, int N) {
    if (ensure_onednn_init() != 0) return -1;
    // Erase-on-throw for the cold cache insert (see laiath_onednn_matmul).
    bool cold_inserted = false;
    try {
        auto& q = get_queue();
        const size_t n_in = (size_t)M * (size_t)K;
        uint16_t* in_bf16 = ensure_bf16_bt_input_scratch(q, n_in * sizeof(uint16_t));
        if (!in_bf16) return -3;
        // f32 → bf16 truncate-to-zero (acceptable: input is bf16-round-tripped
        // for LAIATH_BF16_ACT=1, so this is bit-lossless). Matches the
        // pgq_stage_input_f32_to_bf16 pattern.
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(n_in), [=](sycl::id<1> id) {
                size_t i = (size_t)id[0];
                uint32_t bits = sycl::bit_cast<uint32_t>(a_f32[i]);
                in_bf16[i] = (uint16_t)(bits >> 16);
            });
        });
        // Now dispatch the bf16 matmul through the cached primitive.
        DimKey key{OP_MATMUL_BF16_BT, M, K, N, 0};
        auto it = dnnl_cache().find(key);
        if (it == dnnl_cache().end()) {
            auto a_md = laiath_dnnl::md({M, K}, memory::data_type::bf16, memory::format_tag::ab);
            auto b_md = laiath_dnnl::md({K, N}, memory::data_type::bf16, memory::format_tag::ba);
            auto c_md = laiath_dnnl::md({M, N}, memory::data_type::f32, memory::format_tag::ab);
            auto pd = matmul::primitive_desc(*dnnl_eng_st().eng, a_md, b_md, c_md);
            std::fprintf(stderr, "[oneDNN] matmul_bf16_bt impl=%s (M=%d K=%d N=%d)\n",
                         pd.impl_info_str(), M, K, N);
            CachedPrimitive cp;
            cp.prim = matmul(pd);
            cp.src_mem    = make_usm_mem(a_md, in_bf16);
            cp.extra_mem0 = make_usm_mem(b_md, const_cast<uint16_t*>(b_bf16));
            cp.dst_mem    = make_usm_mem(c_md, c_f32);
            it = dnnl_cache().emplace(key, std::move(cp)).first;
            cold_inserted = true;
        } else {
            it->second.src_mem.set_data_handle(in_bf16);
            it->second.extra_mem0.set_data_handle(const_cast<uint16_t*>(b_bf16));
            it->second.dst_mem.set_data_handle(c_f32);
        }
        laiath_dnnl::execute(it->second.prim, *dnnl_eng_st().str,
            {{DNNL_ARG_SRC, it->second.src_mem},
             {DNNL_ARG_WEIGHTS, it->second.extra_mem0},
             {DNNL_ARG_DST, it->second.dst_mem}});
        return 0;
    } catch (const dnnl::error& e) {
        if (cold_inserted) dnnl_cache().erase(DimKey{OP_MATMUL_BF16_BT, M, K, N, 0});
        std::fprintf(stderr, "[oneDNN] matmul_bf16_bt_f32in failed: %s (M=%d K=%d N=%d)\n",
                     e.what(), M, K, N);
        return -1;
    } catch (const std::exception& e) {
        if (cold_inserted) dnnl_cache().erase(DimKey{OP_MATMUL_BF16_BT, M, K, N, 0});
        std::fprintf(stderr, "[oneDNN] matmul_bf16_bt_f32in std error: %s\n", e.what());
        return -2;
    } catch (...) {
        if (cold_inserted) dnnl_cache().erase(DimKey{OP_MATMUL_BF16_BT, M, K, N, 0});
        std::fprintf(stderr, "[oneDNN] matmul_bf16_bt_f32in unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// laiath_onednn_matmul_bf16_bt_f32in_bf16out — bf16-OUTPUT sibling of
// laiath_onednn_matmul_bf16_bt_f32in (design doc §A1). Same A/B staging
// (f32 A staged to bf16 via the shared `ensure_bf16_bt_input_scratch`
// scratch buffer, B already bf16, logical [K,N] via format_tag::ba) but C
// is bf16 instead of f32. Uses a DISTINCT cache key
// (OP_MATMUL_BF16_BT_BF16OUT, not OP_MATMUL_BF16_BT) since the primitive
// descriptor's C memory::desc dtype differs — reusing the f32-out key would
// alias a cached primitive built for the wrong C dtype (OOB/type-confusion
// risk), per design doc §A2's explicit distinct-cache-key requirement.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_onednn_matmul_bf16_bt_f32in_bf16out(const float* a_f32, const uint16_t* b_bf16, uint16_t* c_bf16,
                                                int M, int K, int N) {
    if (ensure_onednn_init() != 0) return -1;
    // Erase-on-throw for the cold cache insert (see laiath_onednn_matmul).
    bool cold_inserted = false;
    try {
        auto& q = get_queue();
        const size_t n_in = (size_t)M * (size_t)K;
        uint16_t* in_bf16 = ensure_bf16_bt_input_scratch(q, n_in * sizeof(uint16_t));
        if (!in_bf16) return -3;
        // f32 → bf16 truncate-to-zero (acceptable: input is bf16-round-tripped
        // for LAIATH_BF16_ACT=1, so this is bit-lossless). Matches the
        // pgq_stage_input_f32_to_bf16 pattern.
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(n_in), [=](sycl::id<1> id) {
                size_t i = (size_t)id[0];
                uint32_t bits = sycl::bit_cast<uint32_t>(a_f32[i]);
                in_bf16[i] = (uint16_t)(bits >> 16);
            });
        });
        // Now dispatch the bf16 matmul through the cached primitive.
        DimKey key{OP_MATMUL_BF16_BT_BF16OUT, M, K, N, 0};
        auto it = dnnl_cache().find(key);
        if (it == dnnl_cache().end()) {
            auto a_md = laiath_dnnl::md({M, K}, memory::data_type::bf16, memory::format_tag::ab);
            auto b_md = laiath_dnnl::md({K, N}, memory::data_type::bf16, memory::format_tag::ba);
            auto c_md = laiath_dnnl::md({M, N}, memory::data_type::bf16, memory::format_tag::ab);
            auto pd = matmul::primitive_desc(*dnnl_eng_st().eng, a_md, b_md, c_md);
            std::fprintf(stderr, "[oneDNN] matmul_bf16_bt_f32in_bf16out impl=%s (M=%d K=%d N=%d)\n",
                         pd.impl_info_str(), M, K, N);
            CachedPrimitive cp;
            cp.prim = matmul(pd);
            cp.src_mem    = make_usm_mem(a_md, in_bf16);
            cp.extra_mem0 = make_usm_mem(b_md, const_cast<uint16_t*>(b_bf16));
            cp.dst_mem    = make_usm_mem(c_md, c_bf16);
            it = dnnl_cache().emplace(key, std::move(cp)).first;
            cold_inserted = true;
        } else {
            it->second.src_mem.set_data_handle(in_bf16);
            it->second.extra_mem0.set_data_handle(const_cast<uint16_t*>(b_bf16));
            it->second.dst_mem.set_data_handle(c_bf16);
        }
        laiath_dnnl::execute(it->second.prim, *dnnl_eng_st().str,
            {{DNNL_ARG_SRC, it->second.src_mem},
             {DNNL_ARG_WEIGHTS, it->second.extra_mem0},
             {DNNL_ARG_DST, it->second.dst_mem}});
        return 0;
    } catch (const dnnl::error& e) {
        if (cold_inserted) dnnl_cache().erase(DimKey{OP_MATMUL_BF16_BT_BF16OUT, M, K, N, 0});
        std::fprintf(stderr, "[oneDNN] matmul_bf16_bt_f32in_bf16out failed: %s (M=%d K=%d N=%d)\n",
                     e.what(), M, K, N);
        return -1;
    } catch (const std::exception& e) {
        if (cold_inserted) dnnl_cache().erase(DimKey{OP_MATMUL_BF16_BT_BF16OUT, M, K, N, 0});
        std::fprintf(stderr, "[oneDNN] matmul_bf16_bt_f32in_bf16out std error: %s\n", e.what());
        return -2;
    } catch (...) {
        if (cold_inserted) dnnl_cache().erase(DimKey{OP_MATMUL_BF16_BT_BF16OUT, M, K, N, 0});
        std::fprintf(stderr, "[oneDNN] matmul_bf16_bt_f32in_bf16out unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Shutdown — clean up all cached primitives and oneDNN state
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
void laiath_onednn_shutdown(void) {
    // Single-card lifecycle only (laiath_gpu_reset / _shutdown abort under a bound context); a multi-card
    // context's oneDNN state is released with the context (laiath_exec_ext).
    LAIATH_EXEC_CTX_GUARD("laiath_onednn_shutdown");
    g_dnnl_cache_single.cache.clear();
    delete g_dnnl_eng_single.str; g_dnnl_eng_single.str = nullptr;
    delete g_dnnl_eng_single.eng; g_dnnl_eng_single.eng = nullptr;
    // Drop the recorded build-queue too, or the next ensure_onednn_init()
    // would compare against a queue belonging to a destroyed context.
    delete g_dnnl_eng_single.built_q; g_dnnl_eng_single.built_q = nullptr;
    // Drop the bf16 input-staging scratch. It is USM allocated against the
    // shared LAIATH queue; on the laiath_gpu_reset() path that queue+context is
    // being destroyed, so this pointer would otherwise dangle and be reused by
    // the next ensure_bf16_bt_input_scratch() call (which only grows when
    // need_bytes exceeds the recorded size — it does NOT revalidate the
    // pointer). We drop the pointer (set bytes=0 so the next call reallocates)
    // rather than sycl::free it, because freeing device USM after a device
    // fault may itself fault, and the context teardown reclaims it anyway.
    {
        std::lock_guard<std::mutex> g(g_bf16_bt_in_mtx);
        g_bf16_bt_in_scratch = nullptr;
        g_bf16_bt_in_scratch_bytes = 0;
    }
}
