// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Generic per-thread execution context of laiath-kernels (task 12-11-multicard-2xb70-enable, plan 18.4 K4, KDLL-1b2).
//
// A model-agnostic context a worker thread binds (laiath_exec_ctx_bind) so the gpu_runtime.cpp accessors use its
// queue / device / sycl::context / per-context staging instead of the single-card globals. It is created from a
// caller's sycl::queue (plus optional context / device) through the C API in gpu_runtime.cpp
// (`// BEGIN laiath_exec_ctx C API`), which takes `void*` for the SYCL objects. Nothing in this header is used by
// the single-card path: with no context bound, every single-card global is untouched.
//
// No Level Zero peer handle, event pool or push code is reachable from this header: the multi-card peer state
// (comm list, events, held barriers) lives in the laiath-multicard-kernels crate and holds a LaiathExecCtx* (exec).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// One per worker thread, created and used on that thread only (never migrates threads).
struct LaiathExecCtx {
    // ---- Own SYCL objects (handle copies taken at laiath_exec_ctx_create, released at laiath_exec_ctx_release) ----
    // Opaque device id for diagnostics: the Level Zero GPU index of `dev` (laiath_gpu_device_count order), -1 when
    // the device is not a Level Zero GPU.
    int dev_id = -1;
    sycl::context* ctx = nullptr;            // allocation context (the queue's context)
    sycl::device dev;
    sycl::queue* q_compute = nullptr;         // in-order compute queue (handle copy of the caller's queue)
    // ---- KD2 fields (gpu_runtime.cpp; touched only on this context's own thread) ----
    // Async-copy anchors of this context (RT-46): note_pending_copy appends, get_queue() / the KD1 queue users
    // flush them into one anchor kernel on q_compute, a full queue drain discards them.
    std::vector<sycl::event> pending_copy_events;
    // USM pointers allocated by laiath_gpu_malloc_device / _device_only / _malloc_host under this context, with the
    // bytes each one counts into alloc_bytes (device USM: its size; host USM: 0, as the single-card tracker never
    // counted host USM); laiath_gpu_free aborts on a pointer not in the map (RT-37 owner check).
    std::unordered_map<void*, size_t> allocs;
    // K7: live device USM bytes of this context (bound allocations never enter the process g_usm_tracker).
    int64_t alloc_bytes = 0;
    // Compute-engine readback route of laiath_gpu_memcpy_d2h / _d2d (S6): -1 undecided (decided on first use from
    // LAIATH_READBACK_COPY_ENGINE: "0" = eu, anything else = memcpy), 0 memcpy, 1 eu; host-USM staging.
    int rb_route = -1;
    uint8_t* rb_staging = nullptr;
    // Pinned H2D bounce arena of laiath_gpu_memcpy_h2d (S6, laiath_gpu_h2d_staged_reserve).
    uint8_t* h2d_pinned = nullptr;
    size_t h2d_pinned_bytes = 0;
    // Device counter of laiath_fwd_marker (RT-55).
    int* fwd_marker_counter = nullptr;
    // ---- KD2b fields (kernel TUs; touched only on this context's own thread) ----
    // Per-context copy of a kernel TU's process state (oneDNN engine / stream / primitive cache, pgq arenas and
    // caches, hc_mix residency env): one entry per TU state, keyed by the address of that TU's single-card
    // instance (laiath_exec_ext), destroyed in reverse creation order by laiath_internal_exec_ctx_release while
    // q_compute is still alive and drained.
    struct Ext {
        const void* tag;
        void* p;
        void (*destroy)(LaiathExecCtx*, void*);
    };
    std::vector<Ext> ext;
    // Named device scratch of laiath_ctx_scratch (S9): grow-only, on this card, freed at release.
    struct Scratch {
        void* p = nullptr;
        size_t bytes = 0;
    };
    std::unordered_map<std::string, Scratch> scratch;
};

// The bound context's copy of a kernel TU's process state T (KD2b, S9 / RT-6). `tag` is the address of the TU's
// single-card instance (unique per TU state). T is default-constructed on first use on this context and destroyed
// with `void mc_release(LaiathExecCtx*)` then delete at context release (reverse creation order: a cache created
// after its engine is released before it). Called only on the context's own thread, so no lock.
template <class T>
inline T& laiath_exec_ext(LaiathExecCtx* c, const void* tag) {
    for (auto& e : c->ext)
        if (e.tag == tag) return *static_cast<T*>(e.p);
    T* p = new T();
    c->ext.push_back({tag, p, [](LaiathExecCtx* cc, void* q) {
                          T* t = static_cast<T*>(q);
                          try { t->mc_release(cc); } catch (...) {}
                          delete t;
                      }});
    return *p;
}

// Per-context box of a kernel TU's lazily built (arrival counter, residency verdict) env E with members `cnt`
// (device USM or null), `ctx`, `dev` (heap copies) - the qwen4moe hc_mix fused-path envs (KD2b, S9).
template <class E>
struct McEnvBox {
    E e;
    void mc_release(LaiathExecCtx* c) {
        if (e.cnt) sycl::free(e.cnt, *c->ctx);
        delete e.ctx;
        delete e.dev;
        e = E{};
    }
};

// gpu_runtime.cpp: the bound context's named device scratch of at least `bytes` (S9: replaces a kernel TU's
// static device buffer under a bound context). Grow-only; a grow drains q_compute, frees the old buffer and
// allocates `bytes` with sycl::malloc_device on the context's device (contents are not preserved). `*fresh` (when
// non-null) is set true when the returned buffer was just allocated (callers that need zeroed state memset it), else
// false. Aborts when no context is bound; returns null on allocation failure.
void* laiath_ctx_scratch(const char* key, size_t bytes, bool* fresh = nullptr);

// The calling thread's bound context (laiath_exec_ctx_bind / laiath_exec_ctx_bound). Defined in gpu_runtime.cpp
// (compiled in every build, mock included) so get_queue() reads it without a TLS wrapper call; null on every
// single-card thread, where every runtime entry point keeps today's globals.
extern thread_local LaiathExecCtx* laiath_exec_tls_ctx;

// gpu_runtime.cpp: flush this context's pending async copies into one anchor on q_compute (KD1 queue users call it
// before submitting, as get_queue() does), and free the per-context resources (laiath_exec_ctx_release, after the
// queue drain, before q_compute is deleted).
void laiath_internal_exec_flush_pending(LaiathExecCtx* c);
void laiath_internal_exec_ctx_release(LaiathExecCtx* c);

// Abort-if-bound guard of a runtime entry point or device-scratch site not converted for multi-card (S9, KD2):
// a buffer or queue of another card used under this context would be a cross-card (peer) read, so the call fails
// loudly instead.
[[noreturn]] void laiath_exec_guard_abort(const char* site);
#define LAIATH_EXEC_CTX_GUARD(site)                                  \
    do {                                                       \
        if (laiath_exec_tls_ctx) laiath_exec_guard_abort(site);    \
    } while (0)
