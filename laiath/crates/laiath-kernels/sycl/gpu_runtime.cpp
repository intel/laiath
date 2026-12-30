// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// LAIATH GPU Runtime — device init, memory management, queue lifecycle.
//
// Single global sycl::queue managed by init/shutdown.
// All kernel functions use this global queue.

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include "ffi.h"
#include "exec_ctx.h"

// ---------------------------------------------------------------------------
// Diagnostics gate (see ffi.h). -1 = never set (reads as off), 0 = off, 1 = on.
// ---------------------------------------------------------------------------
//
// Reuse note: extending `laiath_gpu_init(int device_index)` with a second
// parameter was considered and rejected: its signature is pinned by
// `tests/device_selection_guard_test.rs` and declared in every FFI user, and a
// sentinel in `device_index` would overload a device selector with an
// unrelated meaning. A separate setter called before init is used instead.
static std::atomic<int> g_diag{-1};

extern "C" LAIATH_API
void laiath_set_diagnostics(int on) {
    int cur = g_diag.load(std::memory_order_acquire);
    for (;;) {
        const int next = (cur == -1) ? (on ? 1 : 0) : ((cur == 1 && on) ? 1 : 0);
        if (g_diag.compare_exchange_weak(cur, next, std::memory_order_acq_rel,
                                         std::memory_order_acquire)) {
            return;
        }
    }
}

// (see ffi.h) exact qwen4moe verify kernels requested / knob reads already latched.
static std::atomic<int> g_q4m_exact{0};
static std::atomic<int> g_q4m_latched{0};

extern "C" LAIATH_API
int laiath_q4m_set_exact_verify(void) {
    g_q4m_exact.store(1, std::memory_order_seq_cst);
    return g_q4m_latched.load(std::memory_order_seq_cst);
}

extern "C" LAIATH_API
int laiath_q4m_exact_verify_latch(void) {
    g_q4m_latched.fetch_add(1, std::memory_order_seq_cst);
    return g_q4m_exact.load(std::memory_order_seq_cst);
}

extern "C" const char* laiath_diag_getenv(const char* name) {
    if (g_diag.load(std::memory_order_acquire) != 1) return nullptr;
    return std::getenv(name);
}

// ---------------------------------------------------------------------------
// Global state
// ---------------------------------------------------------------------------

// Queue profiling property of the product queues (g_queue, g_queue_moe, recycled queues).
// WP-R4-A1 (measured X1/X3 on B65): enable_profiling costs 15.65 us per submit vs 1.575 us without
// (P02 decode 73.15 -> 117.04 tok/s, DECODE_GOLDEN identical). No product path reads profiling info,
// so the default is OFF. LAIATH_QUEUE_PROFILING=1 restores the property (read when the queues are
// created, so it works in-process before init). The only readers of profiling info are test/bench
// entries (laiath_test_last_kernel_device_ns, laiath_moe_prefetch_test_times); they refuse loudly
// when the property is off. The inter-kernel-gap diagnostic uses its own profiled queue.
// Tests that read device time call laiath_test_set_queue_profiling(1) before init (a Rust
// std::env::set_var does not reach this DLL's getenv on Windows).
// Atomics: written by init/recycle and the setters, read by test-only readers on other threads.
static std::atomic<int> g_queue_profiling_override{-1};  // -1 = follow engine/env, 0/1 = forced by the test setter
// Engine-set state (laiath_gpu_set_queue_profiling, called before init): -1 = never set, 0 = off, 1 = on.
static std::atomic<int> g_queue_profiling_wanted{-1};
static bool laiath_queue_profiling_wanted() {
    if (const int o = g_queue_profiling_override.load(); o >= 0) return o != 0;
    if (const int w = g_queue_profiling_wanted.load(); w >= 0) return w != 0;
    // Never set by the engine (kernel tests / benches): LAIATH_QUEUE_PROFILING=0 turns it off, else ON so
    // event timestamps stay available (upstream default).
    const char* v = std::getenv("LAIATH_QUEUE_PROFILING");
    return !(v && v[0] == '0' && v[1] == '\0');
}
static std::atomic<bool> g_queues_profiled{false};  // property state of the live product queues

static sycl::property_list laiath_product_queue_props() {
    const bool profiled = laiath_queue_profiling_wanted();
    g_queues_profiled.store(profiled);
    if (profiled)
        return {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}};
    return {sycl::property::queue::in_order{}};
}

// Used by the TEST-ONLY device-time readers in other TUs.
extern "C" bool laiath_queue_profiling_active(void) { return g_queues_profiled.load(); }

static sycl::queue* g_queue = nullptr;
static sycl::queue* g_queue_moe = nullptr;  // Second queue for MoE overlap
static sycl::queue* g_active_queue = nullptr; // Currently active queue

// TEST ONLY: force the product-queue profiling property for queues created from now on (call
// before laiath_gpu_init). Returns 0 when the live queues (or the future ones) match `on`, -1 when
// queues already exist with the other setting (device-time readers would then fail).
extern "C" LAIATH_API
int laiath_test_set_queue_profiling(int on) {
    g_queue_profiling_override.store(on ? 1 : 0);
    if (g_queue && g_queues_profiled.load() != (on != 0)) return -1;
    return 0;
}
static int g_active_device_index = -1;  // L0 index g_queue is bound to; -1 = default SYCL gpu selector. Tracks the ACTUAL binding so a mismatched re-init can be rejected instead of silently ignored (PR #1458 / #1455 review).

// ---------------------------------------------------------------------------
// Multi-card per-thread device context (task 12-11-multicard-2xb70-enable KD2, plan section 3 S1-S9, C-CTX).
//
// A worker thread of the multi-card runtime binds its card's LaiathExecCtx (exec_ctx.h, created by
// laiath_exec_ctx_create, C API at the end of this file) to this thread-local slot and never calls laiath_gpu_init. Every routed entry point below reads the
// slot first: bound -> the context's queue / device / sycl::context / per-context staging; null -> exactly
// today's globals (the single-card path; its only added cost is this one thread-local load). Entry points that
// own the global queue lifecycle (init / reset / shutdown / recycle), the profiling diagnostics, and the
// expert-streaming copy-queue family (offload only: scope A5, plan S7) are not routed: they abort when a context
// is bound (LAIATH_EXEC_CTX_GUARD) rather than silently use another card's queue.
// ---------------------------------------------------------------------------
thread_local LaiathExecCtx* laiath_exec_tls_ctx = nullptr;

static inline LaiathExecCtx* cur_ctx() { return laiath_exec_tls_ctx; }
// The bound context's compute queue, else g_queue.
static inline sycl::queue* cur_queue() {
    LaiathExecCtx* c = laiath_exec_tls_ctx;
    return c ? c->q_compute : g_queue;
}
// The bound context's compute queue, else g_active_queue (one queue per context serves both roles).
static inline sycl::queue* cur_active_queue() {
    LaiathExecCtx* c = laiath_exec_tls_ctx;
    return c ? c->q_compute : g_active_queue;
}

[[noreturn]] void laiath_exec_guard_abort(const char* site) {
    const LaiathExecCtx* c = laiath_exec_tls_ctx;
    std::fprintf(stderr,
                 "[LAIATH] FATAL: %s reached with a multi-card LaiathExecCtx bound (l0=%d): this entry point / "
                 "scratch site is not converted for multi-card (KD2 guard; a buffer or queue of another card would "
                 "be a cross-card access)\n",
                 site, c ? c->dev_id : -1);
    std::fflush(stderr);
    std::abort();
}

// Async-exception handler for all SYCL queues. Device-side (async) errors
// from a submitted DPC++ kernel are not thrown at submit() time — they are
// collected and re-thrown at the next queue synchronization point (wait()/
// barrier), or delivered to this handler. Without a handler, an async error
// surfaces only at whatever FFI happens to sync next (and some FFIs, e.g. the
// cached oneDNN matmuls, intentionally skip wait()), so the actual error
// detail was previously lost. This handler logs each async exception's detail
// so an async device fault is at least visible in the process log rather than
// silently deferred. (It does not by itself prevent the eventual synchronous
// re-throw at the next wait()/sync — the widened catch-all clauses on every
// FFI boundary are what turn that into a clean non-zero return code instead of
// a foreign-exception abort across the extern "C" boundary.)
// Every async exception also latches g_async_fault; laiath_gpu_sync and
// laiath_gpu_sync_all read and clear it with one exchange(false) after a
// successful wait and return -1, so a fault delivered to the handler (which
// wait_and_throw does not re-throw) is reported once by the next sync.
static std::atomic<bool> g_async_fault{false};
static void laiath_async_exception_handler(sycl::exception_list exceptions) {
    for (const std::exception_ptr& e : exceptions) {
        try {
            std::rethrow_exception(e);
        } catch (const sycl::exception& ex) {
            g_async_fault.store(true, std::memory_order_release);
            std::fprintf(stderr,
                "[LAIATH] async SYCL exception: %s (code=%d)\n",
                ex.what(), ex.code().value());
        } catch (const std::exception& ex) {
            g_async_fault.store(true, std::memory_order_release);
            std::fprintf(stderr,
                "[LAIATH] async std exception: %s\n", ex.what());
        } catch (...) {
            g_async_fault.store(true, std::memory_order_release);
            std::fprintf(stderr,
                "[LAIATH] async unknown foreign exception\n");
        }
    }
}

// The one constructor path for the two main compute queues (init and
// laiath_gpu_recycle_queue): always with laiath_async_exception_handler, so
// g_async_fault keeps firing after a queue rebuild.
static sycl::queue* laiath_new_main_queue(const sycl::device& dev) {
    return new sycl::queue{dev, laiath_async_exception_handler, laiath_product_queue_props()};
}
static sycl::queue* laiath_new_main_queue(const sycl::context& ctx, const sycl::device& dev) {
    return new sycl::queue{ctx, dev, laiath_async_exception_handler, laiath_product_queue_props()};
}

// Expert streaming infrastructure
enum class PlatformType { iGPU_UMA, dGPU_Discrete, Unknown };
static PlatformType g_platform = PlatformType::Unknown;
static sycl::queue* g_copy_queue = nullptr;  // Dedicated copy queue for async H2D prefetch
static std::vector<sycl::event> g_copy_events;  // Pending copy events for event-based sync
// Tier copies (dGPU SMoE tiers: copy_swap / h2d_copy_queue_tiers). Kept apart
// from g_copy_events so a decode barrier waits only for tier copies, never for a
// concurrent prefill bulk H2D. Guarded by g_copy_events_mutex. Cleared ONLY by
// laiath_gpu_copy_queue_wait_tiers (host wait), so a barrier or a legacy drain
// can never make the host wait miss an in-flight tier copy.
static std::vector<sycl::event> g_copy_events_tiers;
static std::mutex g_copy_events_mutex;

// Compute-engine readback (10-18 dgpu-prefetch WP-R, plan §15.2, DA-19). A small
// laiath_gpu_memcpy_d2h runs as one copy kernel on g_queue into this host-USM
// staging buffer instead of a memcpy command: the UR L0 v2 adapter offloads a
// main-queue memcpy to the (single, on B70) copy engine with a wait on the
// queue's last kernel, which blocks every other copy-engine user (prefetch,
// tier copies) for the rest of the token. Same bytes, same in-order position,
// same blocking semantic. Staging lives with g_queue (init .. shutdown; the
// recycle path keeps the context, so it stays valid). g_rb_mtx covers
// submit .. host memcpy of the staging (callers serialize; they already did on
// the in-order queue). g_rb_eu also gates the small device-to-device route of
// laiath_gpu_memcpy_d2d.
// On an iGPU the eu route only pays off while the prefetch worker uses the copy
// engine; without it the route is pure per-token overhead (LNL -4.6% decode). So the
// iGPU default route is memcpy (the pre-WP-R path) and moe_prefetch.cpp pf_init
// switches eu on (laiath_internal_readback_route_prefetch); it stays on until
// shutdown (a latched worker may still hold the copy engine). On a dGPU the memcpy
// route itself costs ~0.7 ms per readback (copy engine + cross-engine wait on the last
// kernel), so the dGPU default is eu (source=dgpu). Measured 12-16 on B70 (Qwen4-35B-A3B,
// PROF=0, 3 vs 3 interleaved, memcpy -> eu ms/round code/prose): DFlash2 w5 17.23 -> 15.75 /
// 17.21 -> 15.85, w3 14.75 -> 13.26 / 15.01 -> 13.38, adaptive 16.37 -> 14.80 / 14.34 -> 12.96,
// MTP k=2 14.72 -> 12.91 / 14.67 -> 12.81; AR 8.84 -> 8.86 / 8.81 -> 8.84 ms/token (noise);
// accept_len unchanged, 0 errors. LAIATH_READBACK_COPY_ENGINE (read once per init): =1 forces memcpy,
// =0 forces eu, on either platform. Switching needs no drain: both
// routes are one blocking, in-order g_queue operation, so a readback is complete
// under either route; staging is freed only at shutdown, after the queue drain.
static constexpr size_t READBACK_EU_MAX_BYTES = 65536;
static uint8_t* g_rb_staging = nullptr;
static std::atomic<bool> g_rb_eu{false};
static std::atomic<bool> g_rb_forced{false};  // env decided the route: prefetch never changes it
static std::mutex g_rb_mtx;

// Under g_rb_mtx: staging allocated (once per init) and the eu route on; false = alloc failed.
static bool readback_route_enable_locked() {
    if (!g_rb_staging) {
        try {
            g_rb_staging = static_cast<uint8_t*>(sycl::malloc_host(READBACK_EU_MAX_BYTES, *g_queue));
        } catch (...) {
            g_rb_staging = nullptr;
        }
    }
    if (!g_rb_staging) return false;
    g_rb_eu.store(true, std::memory_order_release);
    return true;
}

// After g_queue creation (laiath_gpu_init). Echo strings are the DA-19 contract.
static void readback_route_init() {
    const char* env = std::getenv("LAIATH_READBACK_COPY_ENGINE");
    std::lock_guard<std::mutex> g(g_rb_mtx);
    g_rb_eu.store(false, std::memory_order_release);
    if (env && std::strcmp(env, "1") == 0) {
        g_rb_forced.store(true, std::memory_order_release);
        std::fprintf(stderr, "[LAIATH] readback route=memcpy source=env\n");
        return;
    }
    if (env && std::strcmp(env, "0") == 0) {
        g_rb_forced.store(true, std::memory_order_release);
        if (readback_route_enable_locked()) {
            std::fprintf(stderr, "[LAIATH] readback route=eu source=env max_bytes=%zu\n", READBACK_EU_MAX_BYTES);
        } else {
            std::fprintf(stderr, "[LAIATH] readback route=memcpy source=alloc\n");
        }
        return;
    }
    g_rb_forced.store(false, std::memory_order_release);
    if (g_platform == PlatformType::dGPU_Discrete) {
        if (readback_route_enable_locked()) {
            std::fprintf(stderr, "[LAIATH] readback route=eu source=dgpu max_bytes=%zu\n", READBACK_EU_MAX_BYTES);
        } else {
            std::fprintf(stderr, "[LAIATH] readback route=memcpy source=alloc\n");
        }
        return;
    }
    std::fprintf(stderr, "[LAIATH] readback route=memcpy source=default\n");
}

// moe_prefetch.cpp pf_init (engine thread), after the prefetch queues + hooks exist: the
// eu route on for the rest of this init (no-op when the env forced a route or eu is on).
void laiath_internal_readback_route_prefetch() {
    LAIATH_EXEC_CTX_GUARD("laiath_internal_readback_route_prefetch");
    if (!g_queue || g_rb_forced.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> g(g_rb_mtx);
    if (g_rb_eu.load(std::memory_order_acquire)) return;
    if (readback_route_enable_locked()) {
        std::fprintf(stderr, "[LAIATH] readback route=eu source=prefetch max_bytes=%zu\n", READBACK_EU_MAX_BYTES);
    } else {
        std::fprintf(stderr, "[LAIATH] readback route=memcpy source=alloc\n");
    }
}

// Before g_queue is deleted, after it was drained (laiath_gpu_shutdown).
static void readback_route_teardown() {
    std::lock_guard<std::mutex> g(g_rb_mtx);
    if (g_rb_staging) {
        try { sycl::free(g_rb_staging, *g_queue); } catch (...) {}
    }
    g_rb_staging = nullptr;
    g_rb_eu.store(false, std::memory_order_release);
    g_rb_forced.store(false, std::memory_order_release);
}

// USM kind of `p` in g_queue's context; unknown (pageable / foreign) on any error.
static sycl::usm::alloc rb_ptr_kind(const void* p) {
    try {
        return sycl::get_pointer_type(p, cur_queue()->get_context());
    } catch (...) {
        return sycl::usm::alloc::unknown;
    }
}

class laiath_readback_copy_kernel;
class laiath_d2d_copy_kernel;

// One work-group on `q` copies n (<= READBACK_EU_MAX_BYTES) bytes src -> dst; both
// device-accessible USM. 4-byte words when both pointers are 4-byte aligned, then the
// tail bytes; every access is < n (no read or write past either range).
template <typename Name>
static sycl::event rb_copy_kernel(sycl::queue& q, void* dst, const void* src, size_t n) {
    constexpr size_t WG = 256;
    const bool w4 = ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 3u) == 0;
    uint8_t* d = static_cast<uint8_t*>(dst);
    const uint8_t* s = static_cast<const uint8_t*>(src);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for<Name>(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) {
            const size_t lid = it.get_local_id(0);
            size_t head = 0;
            if (w4) {
                const size_t nw = n >> 2;
                uint32_t* dw = reinterpret_cast<uint32_t*>(d);
                const uint32_t* sw = reinterpret_cast<const uint32_t*>(s);
                for (size_t i = lid; i < nw; i += WG) dw[i] = sw[i];
                head = nw << 2;
            }
            for (size_t i = head + lid; i < n; i += WG) d[i] = s[i];
        });
    });
}

// Runtime-owned kernel completion events (moe_tier_ops.cpp gather), keyed by a
// handle >= 1 handed to Rust; released by laiath_gpu_event_wait_release.
// Heap-allocated and never destroyed so no sycl::event outlives the SYCL
// runtime in static destruction; cleared in laiath_gpu_shutdown after the drain.
static std::mutex g_kernel_events_mutex;
static std::unordered_map<uint64_t, sycl::event>* g_kernel_events =
    new std::unordered_map<uint64_t, sycl::event>();
static uint64_t g_next_kernel_event = 1;

uint64_t laiath_internal_event_register(const sycl::event& e) {
    std::lock_guard<std::mutex> lock(g_kernel_events_mutex);
    const uint64_t h = g_next_kernel_event++;
    g_kernel_events->emplace(h, e);
    return h;
}

// Side compute queue (10-18 dgpu-prefetch, plan §3.3): a second in-order queue on
// the main queue's device/context, used only by moe_prefetch.cpp (select, and the
// test-only EU copy). v2: created by laiath_internal_pf_queues_create on the engine
// thread, submitted to by the prefetch worker thread only (I5). The main queue never
// depends on it. Drained (via the prefetch drain hook) before the main queues are
// recycled, torn down with the runtime after the worker was joined (DA-3 sites 5-6).
static sycl::queue* g_side_queue = nullptr;

sycl::queue& get_side_queue() {
    LAIATH_EXEC_CTX_GUARD("get_side_queue");
    if (!g_side_queue) {
        if (!g_queue) throw std::runtime_error("get_side_queue: GPU not initialized");
        g_side_queue = new sycl::queue{g_queue->get_context(), g_queue->get_device(),
                                       laiath_async_exception_handler,
                                       {sycl::property::queue::in_order{}}};
    }
    return *g_side_queue;
}

// Prefetch copy-engine queue (plan §3.3, §13.3 RT-58): an in-order SYCL queue wrapping a
// Level Zero immediate command list on a copy-only engine ordinal (no compute flag), so
// every memcpy on it runs on a blitter (BCS) engine and never occupies the compute
// engine (B70 overlap diagnosis, plan §12.1). Index: 1 when the ordinal has more than one
// engine (distinct from the engine the UR adapter gives g_copy_queue, index 0), else 0
// (shared). Level Zero is resolved at run time (the Windows oneAPI install ships no
// ze_api.h / ze_loader.lib), with the few ABI types declared here (ze_api.h v1.x).
static sycl::queue* g_pf_copy_queue = nullptr;
static int g_pf_tier_engine = -1;  // 0 same engine as g_copy_queue, 1 distinct, -1 none
// WP-PF8: engine facts of g_pf_copy_queue (set with it) and the last failure class of
// laiath_internal_pf_queues_create (1 = no copy-only queue group, 2 = any other failure).
static int      g_pf_ordinal = -1;
static uint32_t g_pf_index = 0;
static uint32_t g_pf_engines = 0;
static int      g_pf_fail = 0;

namespace pfze {
// ze_api.h: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES = 0x6, _COMMAND_QUEUE_DESC = 0xe,
// group flags COMPUTE = 1, COPY = 2; queue flag IN_ORDER = 2 (the UR L0 v2 adapter rejects a
// non-in-order immediate list in make_queue: UR_RESULT_ERROR_INVALID_ARGUMENT, probed on B70);
// mode ASYNCHRONOUS = 2; priority NORMAL = 0.
struct GroupProps {
    uint32_t stype;
    void*    pNext;
    uint32_t flags;
    size_t   maxMemoryFillPatternSize;
    uint32_t numQueues;
};
struct QueueDesc {
    uint32_t    stype;
    const void* pNext;
    uint32_t    ordinal;
    uint32_t    index;
    uint32_t    flags;
    uint32_t    mode;
    uint32_t    priority;
};
using GetGroupsFn = int (*)(ze_device_handle_t, uint32_t*, GroupProps*);
using CreateImmFn = int (*)(ze_context_handle_t, ze_device_handle_t, const QueueDesc*, ze_command_list_handle_t*);

static void* sym(const char* name) {
#ifdef _WIN32
    // Resolved once and held for the process lifetime (the returned function
    // pointers must stay valid), mirroring the dlopen branch below; a per-call
    // LoadLibraryA would bump the module refcount on every lookup.
    static HMODULE h = [] {
        HMODULE m = GetModuleHandleA("ze_loader.dll");
        return m ? m : LoadLibraryA("ze_loader.dll");
    }();
    return h ? reinterpret_cast<void*>(GetProcAddress(h, name)) : nullptr;
#else
    static void* h = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_GLOBAL);
    return h ? dlsym(h, name) : nullptr;
#endif
}
}  // namespace pfze

// Creates the side queue and the copy-engine queue (engine thread, GPU initialized).
// 0 = both exist (tier_engine set); -1 = no Level Zero backend / no copy-only ordinal /
// creation failed (prefetch stays off: `reason=no_copy_engine`, no EU fallback).
int laiath_internal_pf_queues_create(sycl::queue** side, sycl::queue** copy, int* tier_engine) {
    LAIATH_EXEC_CTX_GUARD("laiath_internal_pf_queues_create");
    if (!g_queue) return -1;
    try {
        if (!g_pf_copy_queue) {
            if (g_queue->get_backend() != sycl::backend::ext_oneapi_level_zero) {
                std::fprintf(stderr, "[LAIATH] moe_prefetch copy engine: not a Level Zero device\n");
                return -1;
            }
            auto get_groups = reinterpret_cast<pfze::GetGroupsFn>(pfze::sym("zeDeviceGetCommandQueueGroupProperties"));
            auto create_imm = reinterpret_cast<pfze::CreateImmFn>(pfze::sym("zeCommandListCreateImmediate"));
            if (!get_groups || !create_imm) {
                std::fprintf(stderr, "[LAIATH] moe_prefetch copy engine: Level Zero loader symbols missing\n");
                return -1;
            }
            auto zdev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(g_queue->get_device());
            auto zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(g_queue->get_context());
            uint32_t ng = 0;
            if (get_groups(zdev, &ng, nullptr) != 0 || ng == 0 || ng > 64) return -1;
            std::vector<pfze::GroupProps> gp(ng);
            for (auto& g : gp) { g = {}; g.stype = 0x6; }
            if (get_groups(zdev, &ng, gp.data()) != 0) return -1;
            int ord = -1;
            for (uint32_t i = 0; i < ng && ord < 0; ++i) {
                if ((gp[i].flags & 2u) && !(gp[i].flags & 1u) && gp[i].numQueues >= 1) ord = int(i);
            }
            if (ord < 0) {
                std::fprintf(stderr, "[LAIATH] moe_prefetch copy engine: no copy-only queue group (%u groups)\n", ng);
                g_pf_fail = 1;
                return -1;
            }
            const uint32_t nq = gp[ord].numQueues;
            const uint32_t index = nq > 1 ? 1u : 0u;
            pfze::QueueDesc qd{};
            qd.stype = 0xe;
            qd.ordinal = uint32_t(ord);
            qd.index = index;
            qd.flags = 2u;  // IN_ORDER
            qd.mode = 2u;   // ASYNCHRONOUS
            qd.priority = 0u;
            ze_command_list_handle_t cl = nullptr;
            const int zr = create_imm(zctx, zdev, &qd, &cl);
            if (zr != 0 || !cl) {
                std::fprintf(stderr, "[LAIATH] moe_prefetch copy engine: zeCommandListCreateImmediate 0x%x\n", zr);
                return -1;
            }
            sycl::backend_input_t<sycl::backend::ext_oneapi_level_zero, sycl::queue> in{
                cl, g_queue->get_device(), sycl::ext::oneapi::level_zero::ownership::transfer,
                {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}};
            g_pf_copy_queue = new sycl::queue(
                sycl::make_queue<sycl::backend::ext_oneapi_level_zero>(in, g_queue->get_context(),
                                                                      laiath_async_exception_handler));
            g_pf_tier_engine = index != 0 ? 1 : 0;
            g_pf_ordinal = ord;
            g_pf_index = index;
            g_pf_engines = nq;
            std::fprintf(stderr, "[LAIATH] moe_prefetch copy engine: ordinal=%d index=%u engines=%u tier_engine=%s\n",
                         ord, index, nq, g_pf_tier_engine ? "distinct" : "same");
        }
        sycl::queue& s = get_side_queue();
        if (side) *side = &s;
        if (copy) *copy = g_pf_copy_queue;
        if (tier_engine) *tier_engine = g_pf_tier_engine;
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_prefetch copy engine: %s\n", e.what());
        return -1;
    } catch (...) {
        return -1;
    }
}

// Prefetch hooks, registered by moe_prefetch.cpp when it creates its queues (no link-time
// dependency: the mock-kernels build has no moe_prefetch.cpp). drain: plan §3.3 I7
// (0 drained, 1 timed out / latched); shutdown: drain, stop + join the worker; returns
// false when the worker had to be detached (still inside a driver call), in which case
// the side and copy-engine queues are leaked, never deleted under it (I8/I9, §13.3).
using PfDrainHook = int (*)();
using PfShutdownHook = bool (*)();
static std::atomic<PfDrainHook> g_pf_drain_hook{nullptr};
static std::atomic<PfShutdownHook> g_pf_shutdown_hook{nullptr};

void laiath_internal_set_prefetch_hooks(PfDrainHook drain, PfShutdownHook shutdown) {
    g_pf_drain_hook.store(drain, std::memory_order_release);
    g_pf_shutdown_hook.store(shutdown, std::memory_order_release);
}

// DA-3 site 6: prefetch shutdown (worker joined), then wait + delete the copy-engine and
// side queues (or leak them when the worker could not be joined).
static void side_queue_teardown() {
    bool clean = true;
    if (PfShutdownHook h = g_pf_shutdown_hook.load(std::memory_order_acquire)) clean = h();
    if (!clean) {
        std::fprintf(stderr, "[LAIATH] moe_prefetch worker not joined: copy-engine and side queues leaked\n");
        g_pf_copy_queue = nullptr;
        g_side_queue = nullptr;
        g_pf_tier_engine = -1;
        return;
    }
    if (g_pf_copy_queue) {
        try { g_pf_copy_queue->wait(); } catch (...) {}
        delete g_pf_copy_queue;
        g_pf_copy_queue = nullptr;
        g_pf_tier_engine = -1;
    }
    if (!g_side_queue) return;
    try { g_side_queue->wait(); } catch (...) {}
    delete g_side_queue;
    g_side_queue = nullptr;
}

// ---------------------------------------------------------------------------
// Pinned H2D bounce arena (fragmentation-immune small uploads)
//
// On this iGPU/UMA runtime, queue.memcpy() from an UN-PINNED host pointer (a
// plain Rust Vec) makes the SYCL/Level-Zero runtime allocate an INTERNAL
// staging buffer per transfer. Under the FADONOR-fragmented device heap that
// internal alloc fails (UR_RESULT_ERROR_OUT_OF_RESOURCES), e.g. the 16 KB
// positions upload (4096 i32). Copying small per-chunk uploads through a
// pre-reserved PINNED (malloc_host) bounce buffer removes the runtime-internal
// staging alloc entirely (pinned src needs none), making every small upload
// immune to device-heap fragmentation. Large one-time transfers (weights load)
// keep the direct path — they predate any shrink and would exceed the arena.
static uint8_t* g_h2d_pinned = nullptr;
static size_t   g_h2d_pinned_bytes = 0;
static std::mutex g_h2d_pinned_mtx;

// Tiny persistent device counter for the forward-boundary marker kernels
// (used far below by laiath_fwd_marker). Defined HERE (rather than next to the
// marker functors) so laiath_gpu_reset() above can null it on the device-fault
// recovery path — it is a USM pointer bound to g_queue and would otherwise
// dangle after a queue rebuild and be reused by laiath_fwd_marker()'s
// `if (!g_fwd_marker_counter)` lazy-alloc guard.
static int* g_fwd_marker_counter = nullptr;
// Default threshold: transfers ≤ this go through the bounce arena. 4 MB covers
// positions (16 KB) + block-tables and any small per-chunk metadata upload.
static constexpr size_t kH2dBounceThreshold = 4 * 1024 * 1024;

// Defined further down with the async-copy machinery. Submits one empty kernel
// depending on every async copy enqueued since the last anchor; a single relaxed
// atomic load when nothing is pending.
static void flush_pending_copy_anchor(sycl::queue& q);
static void discard_pending_copies();

// THE chokepoint: every kernel TU outside this file reaches the queue through
// here, so anchoring the pending async copies here guarantees no kernel can run
// before the copies it might read are explicitly depended upon. See the
// "Async copies" block below for why the dependency must be explicit.
sycl::queue& get_queue() {
    // Multi-card worker thread (KD2): the bound context's queue; only its own pending copies are anchored (RT-46).
    if (LaiathExecCtx* c = laiath_exec_tls_ctx) {
        laiath_internal_exec_flush_pending(c);
        return *c->q_compute;
    }
    // Fail-fast invariant assertion, NOT error-recovery. Per the #1455 debug
    // diagnosis (Verdict A, HIGH confidence), g_active_queue == nullptr is
    // proven-unreachable at compute-kernel dispatch: dispatch requires a
    // successful GpuDevice::init_device, all dispatch is serialized on the
    // single driver thread, and the only runtime null window (mid laiath_gpu_reset,
    // between shutdown and re-init) runs on that same thread between kernels.
    // A null here therefore means a broken invariant (GPU not initialized, mid-
    // reset, or dispatched off the driver thread) — a bug, not a recoverable
    // state. Abort loudly rather than bare-deref (UB) or let satellite TUs
    // silently fabricate a wrong-device queue via the default SYCL gpu selector.
    if (!g_active_queue) {
        std::fprintf(stderr,
                     "[LAIATH] FATAL: get_queue() called with null active queue "
                     "(GPU not initialized, mid-reset, or dispatched off the "
                     "driver thread) — invariant violation, not a recoverable "
                     "state (see issue #1455)\n");
        std::abort();
    }
    flush_pending_copy_anchor(*g_active_queue);
    return *g_active_queue;
}

// ---------------------------------------------------------------------------
// K-084 (deleted, no replacement -- see issue #1177) §7 fallback counter — C++-owned per-kind atomics (issue #224).
//
// The counter lives in C++ for two reasons:
//   1. Build order: icpx links the SYCL DLL standalone *before* the Rust
//      rlib exists, so a C++ → Rust direct call cannot resolve at link.
//   2. Layering: the fallback events happen inside C++ kernels; putting
//      the counters next to the events keeps the normal call direction
//      (Rust→C++) for the snapshot reader.
//
// Counters are zero-initialised at DLL load (static atomic guarantee), so
// no explicit `init()` step is required. Rust polls via
// `laiath_kernel_fallback_snapshot()` on each /v1/metrics scrape.
// ---------------------------------------------------------------------------

static std::atomic<uint64_t> g_fb_unsupported{0};
static std::atomic<uint64_t> g_fb_alignment{0};
static std::atomic<uint64_t> g_fb_shape{0};
static std::atomic<uint64_t> g_fb_total{0};

extern "C" LAIATH_API
void laiath_kernel_fallback_event(uint32_t kind, uint32_t /*ncols*/) {
    // ncols is reserved for future per-shape histograms; ignored today.
    g_fb_total.fetch_add(1, std::memory_order_relaxed);
    switch (kind) {
        case 0: g_fb_unsupported.fetch_add(1, std::memory_order_relaxed); break;
        case 1: g_fb_alignment.fetch_add(1, std::memory_order_relaxed); break;
        case 2: g_fb_shape.fetch_add(1, std::memory_order_relaxed); break;
        default: break;  // unknown kinds bump total but no per-kind bucket
    }
}

extern "C" LAIATH_API
void laiath_kernel_fallback_snapshot(uint64_t out[4]) {
    out[0] = g_fb_unsupported.load(std::memory_order_relaxed);
    out[1] = g_fb_alignment.load(std::memory_order_relaxed);
    out[2] = g_fb_shape.load(std::memory_order_relaxed);
    out[3] = g_fb_total.load(std::memory_order_relaxed);
}

// Kernel submit counter (RT-2, ffi.h LAIATH_COUNT_SUBMIT): zero at DLL load.
std::atomic<uint64_t> g_laiath_kernel_submit_count{0};

extern "C" LAIATH_API
uint64_t laiath_kernel_submit_count(void) {
    return g_laiath_kernel_submit_count.load(std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// GPU Runtime FFI
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_gpu_init(int device_index) {
    LAIATH_EXEC_CTX_GUARD("laiath_gpu_init");  // S2: a multi-card worker never builds the global runtime
    // -5 = mismatched re-init (already initialized on a different index).
    if (g_queue) {
        // Already initialized. A re-init on the SAME index is idempotent; a
        // re-init on a DIFFERENT index cannot be honored (we do not tear down
        // a live device here) and must NOT be silently accepted — that would
        // leave compute on g_active_device_index while the caller believes it
        // moved to device_index. Fail loud (see PR #1458 / #1455 review).
        if (device_index != g_active_device_index) {
            std::fprintf(stderr,
                "[LAIATH] GPU init: already initialized on device index %d; "
                "refusing re-init on different index %d (call shutdown/reset first)\n",
                g_active_device_index, device_index);
            return -5;
        }
        return 0;
    }
    try {
        // Resolve the target device. device_index < 0 keeps the byte-for-byte
        // original default path (gpu_selector_v). device_index >= 0 indexes into
        // the Level-Zero-backend GPU list — filtered in C++ so the index is
        // ESIMD-safe (ESIMD is L0-only) and consistent with the enumeration FFIs.
        sycl::device dev;
        if (device_index < 0) {
            dev = sycl::device{sycl::gpu_selector_v};
        } else {
            auto all = sycl::device::get_devices(sycl::info::device_type::gpu);
            std::vector<sycl::device> filtered;
            for (const auto& d : all) {
                if (d.get_backend() == sycl::backend::ext_oneapi_level_zero)
                    filtered.push_back(d);
            }
            if (device_index >= (int)filtered.size()) {
                std::fprintf(stderr,
                    "[LAIATH] GPU init: device index %d out of range (%zu L0 GPU(s) available):\n",
                    device_index, filtered.size());
                for (size_t i = 0; i < filtered.size(); ++i) {
                    std::fprintf(stderr, "  %zu: %s\n", i,
                        filtered[i].get_info<sycl::info::device::name>().c_str());
                }
                return -4;
            }
            dev = filtered[device_index];
            std::fprintf(stderr, "[LAIATH] Selected GPU index %d of %zu (L0)\n",
                         device_index, filtered.size());
        }
        // Main queue: in_order. Out-of-order tested (barrier overhead ≈ parallelism benefit).
        // Every queue gets laiath_async_exception_handler so async device-side
        // errors are logged with their detail instead of being silently
        // deferred to whichever FFI happens to sync next.
        g_queue = laiath_new_main_queue(dev);
        // MoE queue: in_order, for shared expert overlap with selected experts
        g_queue_moe = laiath_new_main_queue(dev);
        g_active_queue = g_queue;
        g_active_device_index = device_index;
        // Dedicated out-of-order copy queue for async H2D prefetch (expert streaming).
        // Out-of-order allows multiple concurrent H2D transfers.
        // Synchronized with compute queue via SYCL events, not full queue waits.
        g_copy_queue = new sycl::queue{dev, laiath_async_exception_handler};
        // Detect platform type via SYCL standard device query.
        bool is_integrated = dev.get_info<sycl::info::device::host_unified_memory>();
        g_platform = is_integrated ? PlatformType::iGPU_UMA : PlatformType::dGPU_Discrete;
        std::fprintf(stderr, "[LAIATH] GPU initialized: %s\n",
                     dev.get_info<sycl::info::device::name>().c_str());
        std::fprintf(stderr, "[LAIATH] Global memory: %llu MB\n",
                     (unsigned long long)(dev.get_info<sycl::info::device::global_mem_size>() / (1024*1024)));
        std::fprintf(stderr, "[LAIATH] Platform type: %s\n",
                     is_integrated ? "iGPU (UMA / shared memory)"
                                   : "dGPU (discrete / dedicated VRAM)");
        readback_route_init();
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] GPU init failed: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] GPU init failed: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] GPU init unknown foreign exception\n");
        return -3;
    }
}

// prefill_gemm_quant.cpp (stub in mock_kernels.cpp): frees its scale-transpose cache.
void laiath_pgq_free_scale_cache(sycl::queue& q);

extern "C" LAIATH_API
void laiath_gpu_shutdown(void) {
    LAIATH_EXEC_CTX_GUARD("laiath_gpu_shutdown");
    // Prefetch first (DA-3 site 6): drain + join the worker, then the copy-engine and side
    // queues; their work may read memory the caller frees after shutdown. The main queue
    // is waited before (best effort; it never depends on prefetch work, I1) so queued
    // prefetch jobs see their main-queue markers complete well inside the drain bound.
    if (g_pf_shutdown_hook.load(std::memory_order_acquire) && g_queue) {
        try { g_queue->wait(); } catch (...) {}
    }
    side_queue_teardown();
    if (g_copy_queue) {
        g_copy_queue->wait();
        delete g_copy_queue;
        g_copy_queue = nullptr;
        {
            std::lock_guard<std::mutex> lock(g_copy_events_mutex);
            g_copy_events.clear();
            g_copy_events_tiers.clear();
        }
    }
    if (g_queue) {
        g_queue->wait();
        // The wait subsumes every pending async-copy dependency; drop the events
        // rather than let them dangle past the queue they were recorded on.
        discard_pending_copies();
        laiath_pgq_free_scale_cache(*g_queue);  // drained above; free before delete
        readback_route_teardown();              // drained above; staging is idle
        {
            std::lock_guard<std::mutex> lock(g_kernel_events_mutex);
            g_kernel_events->clear();  // retired by the wait above
        }
        if (g_queue_moe) { g_queue_moe->wait(); delete g_queue_moe; g_queue_moe = nullptr; }
        delete g_queue;
        g_queue = nullptr;
        g_active_queue = nullptr;
        g_active_device_index = -1;
        g_platform = PlatformType::Unknown;
        std::fprintf(stderr, "[LAIATH] GPU shutdown\n");
    }
}

// ---------------------------------------------------------------------------
// Device-fault recovery (queue re-creation).
//
// A kernel/oneDNN submission that hits a device-level GPU OOM
// (UR_RESULT_ERROR_OUT_OF_RESOURCES / Level-Zero error 40) is now caught
// cleanly as a C++ exception at the widened FFI catch boundaries (rc<0). BUT
// the in-order compute queue itself is left in an unrecoverable state after
// that native device fault: it is built once at init and only torn down at
// shutdown, so the NEXT request's first submission to the still-poisoned
// `g_queue` faults with a genuine native access violation (SEH hardware
// exception — no C++ catch can intercept it).
//
// `laiath_gpu_reset(device_index)` gives the runtime a recovery path: it fully
// tears down and rebuilds ALL SYCL queues + dependent state, so the next request
// submits to a fresh queue. It must be invoked by the host AFTER a caught
// device-fault FFI return (rc<0 on a GPU submission) and BEFORE any further GPU
// work is submitted for a subsequent request. `device_index` is the device to
// rebuild on (same semantics as laiath_gpu_init's device_index: -1 = default
// gpu_selector_v, >=0 = L0 GPU list index); the caller (the Rust GpuDevice
// handle) owns the chosen index and passes it back here so the rebuild stays on
// the originally-selected device.
//
// Order matters:
//   1. laiath_onednn_shutdown() FIRST — its cached oneDNN engine/stream/
//      primitive cache (`g_cache`) wrap the OLD queue+context. Its
//      `ensure_onednn_init()` only guards on `g_dnnl_engine != nullptr`, so it
//      MUST be torn down here or it would keep using the stale (freed) queue.
//      (prefill_gemm_quant.cpp is NOT torn down explicitly — it self-heals on
//      its next call via its existing queue-identity check in
//      `pgq_ensure_onednn()`, which sees `*g_pgq_built_q != q` after the
//      rebuild and rebuilds its stream. See that file's lines 116-168.)
//   2. Drop the per-file USM scratch pointers bound to the old queue
//      (h2d pinned bounce arena, fwd-marker counter) so they are not reused
//      dangling. onednn_ops.cpp's `g_bf16_bt_in_scratch` is dropped by
//      laiath_onednn_shutdown() (extended below).
//   3. laiath_gpu_shutdown() + laiath_gpu_init() — the actual queue rebuild.
//      This reuses the existing, tested shutdown/init lifecycle exactly.
//
// Returns 0 on a clean rebuild, negative if re-init failed (device truly gone).
// ---------------------------------------------------------------------------

// Implemented in onednn_ops.cpp; not in ffi.h, so forward-declare here.
extern "C" LAIATH_API void laiath_onednn_shutdown(void);

extern "C" LAIATH_API
int laiath_gpu_reset(int device_index) {
    LAIATH_EXEC_CTX_GUARD("laiath_gpu_reset");
    std::fprintf(stderr, "[LAIATH] GPU reset: rebuilding queues after device fault\n");
    // 1. Drop oneDNN cached state (engine/stream/primitive cache + bf16 input
    //    scratch) — bound to the queue/context we are about to destroy.
    laiath_onednn_shutdown();
    // 2. Drop USM scratch owned directly by this file. These were allocated on
    //    g_queue; laiath_gpu_shutdown() does NOT free them, and after the
    //    rebuild their old pointers are dangling. The h2d pinned arena is freed
    //    against the still-live old queue here (before teardown) to avoid a
    //    leak; the fwd-marker counter is simply dropped (leak is one int, and
    //    freeing device USM after a device fault may itself fault).
    {
        std::lock_guard<std::mutex> g(g_h2d_pinned_mtx);
        if (g_h2d_pinned && g_queue) {
            // Best-effort free; ignore failure (device may be faulted).
            try { sycl::free(g_h2d_pinned, *g_queue); } catch (...) {}
        }
        g_h2d_pinned = nullptr;
        g_h2d_pinned_bytes = 0;
    }
    g_fwd_marker_counter = nullptr;
    // 3. Tear down and rebuild every queue via the existing lifecycle.
    laiath_gpu_shutdown();
    int rc = laiath_gpu_init(device_index);
    if (rc != 0) {
        std::fprintf(stderr, "[LAIATH] GPU reset FAILED: re-init rc=%d\n", rc);
        return rc;
    }
    std::fprintf(stderr, "[LAIATH] GPU reset complete\n");
    return 0;
}

extern "C" LAIATH_API
int laiath_gpu_sync(void) {
    sycl::queue* q = cur_active_queue();  // bound context: its queue, never -1 for a missing global queue
    if (!q) return -1;
    try {
        q->wait_and_throw();
        discard_pending_copies();   // the drain already ordered them
        if (g_async_fault.exchange(false, std::memory_order_acq_rel)) return -1;
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] gpu_sync error: %s (code=%d)\n",
            e.what(), e.code().value());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] gpu_sync std error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] gpu_sync unknown foreign exception\n");
        return -1;
    }
}

extern "C" LAIATH_API
int laiath_gpu_device_name(char* buf, int buf_len) {
    sycl::queue* q = cur_queue();
    if (!q || !buf || buf_len <= 0) return -1;
    auto name = q->get_device().get_info<sycl::info::device::name>();
    int len = static_cast<int>(name.size());
    if (len >= buf_len) len = buf_len - 1;
    std::memcpy(buf, name.c_str(), len);
    buf[len] = '\0';
    return 0;
}

extern "C" LAIATH_API
long long laiath_gpu_global_mem_size(void) {
    sycl::queue* q = cur_queue();
    if (!q) return -1;
    return static_cast<long long>(
        q->get_device().get_info<sycl::info::device::global_mem_size>());
}

extern "C" LAIATH_API
int laiath_gpu_sub_group_sizes(int* sizes, int max_count) {
    sycl::queue* q = cur_queue();
    if (!q || !sizes || max_count <= 0) return 0;
    auto sg_sizes = q->get_device().get_info<sycl::info::device::sub_group_sizes>();
    int count = static_cast<int>(sg_sizes.size());
    if (count > max_count) count = max_count;
    for (int i = 0; i < count; ++i) {
        sizes[i] = static_cast<int>(sg_sizes[i]);
    }
    return count;
}

// Init-free device enumeration (for a --list-devices CLI). These MUST NOT touch
// g_queue — they are usable before laiath_gpu_init. Same L0-backend filter as
// init so the index space matches what laiath_gpu_init(device_index) selects.
extern "C" LAIATH_API
int laiath_gpu_device_count(void) {
    try {
        auto all = sycl::device::get_devices(sycl::info::device_type::gpu);
        int count = 0;
        for (const auto& d : all) {
            if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) ++count;
        }
        return count;
    } catch (...) {
        return 0;
    }
}

extern "C" LAIATH_API
int laiath_gpu_enumerate_device(int index, char* name_buf, int buf_len,
                                long long* out_mem_bytes, int* out_is_integrated) {
    if (index < 0 || !name_buf || buf_len <= 0) return -1;
    try {
        auto all = sycl::device::get_devices(sycl::info::device_type::gpu);
        std::vector<sycl::device> filtered;
        for (const auto& d : all) {
            if (d.get_backend() == sycl::backend::ext_oneapi_level_zero)
                filtered.push_back(d);
        }
        if (index >= (int)filtered.size()) return -1;
        const sycl::device& dev = filtered[index];
        auto name = dev.get_info<sycl::info::device::name>();
        int len = static_cast<int>(name.size());
        if (len >= buf_len) len = buf_len - 1;
        std::memcpy(name_buf, name.c_str(), len);
        name_buf[len] = '\0';
        if (out_mem_bytes) {
            *out_mem_bytes = static_cast<long long>(
                dev.get_info<sycl::info::device::global_mem_size>());
        }
        if (out_is_integrated) {
            *out_is_integrated =
                dev.get_info<sycl::info::device::host_unified_memory>() ? 1 : 0;
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

// D-1 residency instrumentation (env-gated LAIATH_USM_TRACE=1). Tracks the sum
// of live device-backed USM (shared + device-only) that vram_tracker's pool
// accounting does not capture, to test the "untracked residency overflow near
// the device cap" hypothesis behind the 192-expert fallback OOM.
namespace {
struct UsmTracker {
    std::mutex m;
    std::unordered_map<void*, std::pair<size_t, bool>> live;  // ptr -> (bytes, is_device_only)
    int64_t shared_bytes = 0, devonly_bytes = 0;
    int64_t peak_total = 0;
    // Evaluated on first use (first allocation, after the diagnostics gate is
    // set before laiath_gpu_init), not at DLL load.
    static bool enabled() {
        static const bool e = []{ const char* s = laiath_diag_getenv("LAIATH_USM_TRACE"); return s && s[0] == '1'; }();
        return e;
    }
    void on_alloc(void* p, size_t bytes, bool devonly, const char* tag) {
        if (!p) return;
        std::lock_guard<std::mutex> lk(m);
        live[p] = {bytes, devonly};
        (devonly ? devonly_bytes : shared_bytes) += static_cast<int64_t>(bytes);
        int64_t total = shared_bytes + devonly_bytes;
        if (total > peak_total) peak_total = total;
        if (enabled()) {
            std::fprintf(stderr,
                "[USM_TRACE] %s +%.1fMB | live: shared=%.1fMB devonly=%.1fMB total=%.1fMB peak=%.1fMB | count=%zu\n",
                tag, bytes / 1048576.0, shared_bytes / 1048576.0, devonly_bytes / 1048576.0,
                total / 1048576.0, peak_total / 1048576.0, live.size());
            std::fflush(stderr);
        }
    }
    void on_free(void* p) {
        if (!p) return;
        std::lock_guard<std::mutex> lk(m);
        auto it = live.find(p);
        if (it == live.end()) return;
        (it->second.second ? devonly_bytes : shared_bytes) -= static_cast<int64_t>(it->second.first);
        live.erase(it);
    }
};
UsmTracker g_usm_tracker;

// FIX3: process set of the USM pointers handed out by a bound multi-card context (laiath_gpu_malloc_device /
// _device_only / _host). Inserted on a bound alloc, erased on the bound free. laiath_internal_exec_ctx_release frees
// a context's remaining pointers but leaves them in the set, so a later laiath_gpu_free of such a pointer on an
// unbound thread (after laiath_gpu_init built g_queue) is recognised and skipped instead of being freed a second
// time with the single-card context. An unbound alloc that returns an address still in the set (VA reuse) erases
// it, so a single-card pointer is never mistaken for a released multi-card one. g_mc_ptrs_ever stays false until
// the first bound alloc: with no context ever bound the unbound entry points do one relaxed load and nothing else.
std::mutex g_mc_ptrs_mu;
std::unordered_set<void*> g_mc_ptrs;
std::atomic<bool> g_mc_ptrs_ever{false};

void mc_ptr_add(void* p) {
    if (!p) return;
    std::lock_guard<std::mutex> lk(g_mc_ptrs_mu);
    g_mc_ptrs.insert(p);
    g_mc_ptrs_ever.store(true, std::memory_order_relaxed);
}
void mc_ptr_erase(void* p) {
    std::lock_guard<std::mutex> lk(g_mc_ptrs_mu);
    g_mc_ptrs.erase(p);
}
// Unbound alloc: an address the single-card runtime now owns is no longer a (released) multi-card pointer.
void* mc_ptr_unbound_alloc(void* p) {
    if (p && g_mc_ptrs_ever.load(std::memory_order_relaxed)) mc_ptr_erase(p);
    return p;
}
// Unbound free: true (and the entry is dropped) when p is a multi-card pointer, which the caller must not free.
bool mc_ptr_unbound_free_hit(void* p) {
    if (!g_mc_ptrs_ever.load(std::memory_order_relaxed)) return false;
    std::lock_guard<std::mutex> lk(g_mc_ptrs_mu);
    return g_mc_ptrs.erase(p) != 0;
}
}  // namespace

// Live USM bytes of g_usm_tracker (shared + device-only; counted with or without LAIATH_USM_TRACE, which only gates
// the per-allocation print). Test read of the single-card accounting (KDLL-1b2 U1 / U1b, K7).
extern "C" LAIATH_API
int64_t laiath_gpu_usm_trace_total(void) {
    std::lock_guard<std::mutex> lk(g_usm_tracker.m);
    return g_usm_tracker.shared_bytes + g_usm_tracker.devonly_bytes;
}

extern "C" LAIATH_API
void* laiath_gpu_malloc_device(long long bytes) {
    if (LaiathExecCtx* c = cur_ctx()) {
        // RT-56 revised: device USM on the bound card in the shared multi-device
        // context, same call as the bound branch of laiath_gpu_malloc_device_only. malloc_shared in the
        // two-device shared L0 context, used concurrently from two cards, deadlocks inside libze_intel_gpu
        // (debug-graph-5 exp-5: shared rc=124, device PASS). No bound-context allocation is host-dereferenceable;
        // host access goes through laiath_gpu_memcpy_h2d / _d2h.
        if (bytes <= 0) return nullptr;
        try {
            void* ptr = sycl::malloc_device(static_cast<size_t>(bytes), c->dev, *c->ctx);
            // K7: counted per context (alloc_bytes), never in the process g_usm_tracker.
            if (ptr) {
                c->allocs[ptr] = static_cast<size_t>(bytes);
                c->alloc_bytes += bytes;
                mc_ptr_add(ptr);
            }
            return ptr;
        } catch (...) {
            return nullptr;
        }
    }
    if (!g_queue || bytes <= 0) return nullptr;
    try {
        // Default allocator: malloc_shared on UMA iGPUs so callers that touch the
        // buffer from both host and device get automatic page migration.
        // Used for per-step scratch, KV cache, and small control buffers.
        void* ptr = mc_ptr_unbound_alloc(sycl::malloc_shared(static_cast<size_t>(bytes), *g_queue));
        g_usm_tracker.on_alloc(ptr, static_cast<size_t>(bytes), false, "shared");
        return ptr;
    } catch (...) {
        return nullptr;
    }
}

// Device-only USM allocation. GPU-only access; not CPU-mapped; not subject to
// WDDM's shared-buffer CPU-side page migration. Used for static read-only
// weights that are written once via laiath_gpu_memcpy_h2d and then only read
// by kernels — this keeps them out of the pageable working set and avoids
// page-fault storms on memory-constrained hosts (e.g. 32 GB system / ~27.7 GB
// GFX budget on PTL iGPU). Callers MUST use laiath_gpu_memcpy_h2d / _d2h to
// touch this memory from the host — direct CPU dereference is undefined.
extern "C" LAIATH_API
void* laiath_gpu_malloc_device_only(long long bytes) {
    if (LaiathExecCtx* c = cur_ctx()) {  // RT-37 / RT-56: device USM on the bound card
        if (bytes <= 0) return nullptr;
        try {
            void* ptr = sycl::malloc_device(static_cast<size_t>(bytes), c->dev, *c->ctx);
            // K7: counted per context (alloc_bytes), never in the process g_usm_tracker.
            if (ptr) {
                c->allocs[ptr] = static_cast<size_t>(bytes);
                c->alloc_bytes += bytes;
                mc_ptr_add(ptr);
            }
            return ptr;
        } catch (...) {
            return nullptr;
        }
    }
    if (!g_queue || bytes <= 0) return nullptr;
    try {
        void* ptr = mc_ptr_unbound_alloc(sycl::malloc_device(static_cast<size_t>(bytes), *g_queue));
        g_usm_tracker.on_alloc(ptr, static_cast<size_t>(bytes), true, "devonly");
        return ptr;
    } catch (...) {
        return nullptr;
    }
}

extern "C" LAIATH_API
void laiath_gpu_free(void* ptr) {
    if (LaiathExecCtx* c = cur_ctx()) {
        if (!ptr) return;
        // RT-37: a context frees only what it allocated; another card's pointer is a hard error.
        auto it = c->allocs.find(ptr);
        if (it == c->allocs.end()) {
            std::fprintf(stderr, "[LAIATH] FATAL: laiath_gpu_free(%p) on the multi-card context of l0 %d: pointer not "
                                 "allocated by this context (foreign or double free, RT-37)\n", ptr, c->dev_id);
            std::fflush(stderr);
            std::abort();
        }
        c->alloc_bytes -= static_cast<int64_t>(it->second);  // K7: the per-context count, not g_usm_tracker
        c->allocs.erase(it);
        mc_ptr_erase(ptr);
        sycl::free(ptr, *c->ctx);
        return;
    }
    if (g_queue && ptr) {
        // FIX3: a multi-card pointer (its context already released it) is not freed again with g_queue's context.
        if (mc_ptr_unbound_free_hit(ptr)) {
            std::fprintf(stderr, "[LAIATH] laiath_gpu_free(%p) on an unbound thread: multi-card allocation already "
                                 "freed by its context release; skipped (FIX3)\n", ptr);
            return;
        }
        g_usm_tracker.on_free(ptr);
        // No exception may leave this extern "C" entry: DeviceBuffer::drop calls it, and a sycl::free
        // that throws after a device loss used to unwind into a Rust drop running during a panic's
        // cleanup, which aborts the process ("panic in a destructor during cleanup") and hides the
        // first failure. Log and continue: the pointer is unusable either way.
        try {
            sycl::free(ptr, *g_queue);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[LAIATH] gpu_free(%p) failed: %s\n", ptr, e.what());
        } catch (...) {
            std::fprintf(stderr, "[LAIATH] gpu_free(%p) failed: unknown exception\n", ptr);
        }
    }
}

// Prefetch: hint to migrate shared memory pages to device (async, non-blocking)
extern "C" LAIATH_API
int laiath_gpu_prefetch(const void* ptr, long long bytes) {
    sycl::queue* q = cur_active_queue();
    if (!q || !ptr || bytes <= 0) return -1;
    try {
        q->prefetch(ptr, static_cast<size_t>(bytes));
        return 0;
    } catch (...) {
        return -1;
    }
}



// Sync both queues (wait for all work to complete)
extern "C" LAIATH_API
int laiath_gpu_sync_all(void) {
    if (LaiathExecCtx* c = cur_ctx()) {  // one compute queue per context
        c->q_compute->wait();
        discard_pending_copies();
        return 0;
    }
    if (!g_queue) return -1;
    try {
        g_queue->wait_and_throw();
        if (g_queue_moe) g_queue_moe->wait_and_throw();
        discard_pending_copies();   // the drain already ordered them
        if (g_async_fault.exchange(false, std::memory_order_acq_rel)) return -1;
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] gpu_sync_all error: %s (code=%d)\n",
            e.what(), e.code().value());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] gpu_sync_all std error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] gpu_sync_all unknown foreign exception\n");
        return -1;
    }
}

// Tear down and recreate the two in_order compute queues to reclaim
// per-launch, queue-scoped driver-internal resources (the L0 immediate
// command list's state heaps) that accumulate across the ~768-launch
// 192-expert per-token fallback burst and are NOT freed by a plain
// queue.wait(). The sycl::context — and therefore every existing USM pointer
// (malloc_shared/malloc_device are bound to the queue's context) — is
// preserved: each replacement queue is rebuilt on its predecessor's exact
// context, so weights/KV/scratch pointers stay valid. Cross-queue markers
// (moe_depends_on_main / main_depends_on_moe) hold no cached queue handle —
// they read g_queue/g_queue_moe live each call and their marker events are
// drained by the wait() below — so updating the globals is the only re-wire
// needed. g_copy_queue is left untouched (separate H2D path, retains events).
// Queue-profiling switch. set: wanted state for queues created after this call (init, recycle).
// get: read from the created queues: bit0 = main, bit1 = MoE; -1 before init.
extern "C" LAIATH_API
void laiath_gpu_set_queue_profiling(int on) { g_queue_profiling_wanted.store(on ? 1 : 0); }

// t359 diagnostic (Rust trace.rs, LAIATH_VERIFY_EVENT_PROF=1): the device event of the last command on the active
// queue after a traced wrapper (no host sync); laiath_prof_dump waits the collected events once and appends
// `host_ts name submit_ns start_ns end_ns` lines + `END`. No-op unless the product queues are profiled.
struct ProfMark { std::string name; uint64_t host_ts; sycl::event ev; };
static std::mutex g_prof_mu;
static std::vector<ProfMark> g_prof;
static std::atomic<int> g_prof_on{0};
extern "C" LAIATH_API int laiath_prof_on(void) { return g_prof_on.load(std::memory_order_relaxed); }
extern "C" LAIATH_API void laiath_prof_mark(const char* name, int len, uint64_t host_ts) {
    if (!g_queues_profiled.load()) return;
    g_prof_on.store(1, std::memory_order_relaxed);
    try {
        std::optional<sycl::event> ev = get_queue().ext_oneapi_get_last_event();
        if (!ev) return;
        std::lock_guard<std::mutex> lk(g_prof_mu);
        g_prof.push_back({std::string(name, (size_t)len), host_ts, *ev});
    } catch (...) {}
}
extern "C" LAIATH_API int laiath_prof_dump(const char* path) {
    std::vector<ProfMark> v;
    { std::lock_guard<std::mutex> lk(g_prof_mu); v.swap(g_prof); }
    if (v.empty()) return 0;
    try {
        FILE* f = std::fopen(path, "a");
        if (!f) return -1;
        for (auto& m : v) {
            m.ev.wait();
            const uint64_t sb = m.ev.get_profiling_info<sycl::info::event_profiling::command_submit>();
            const uint64_t st = m.ev.get_profiling_info<sycl::info::event_profiling::command_start>();
            const uint64_t en = m.ev.get_profiling_info<sycl::info::event_profiling::command_end>();
            std::fprintf(f, "%llu %s %llu %llu %llu\n", (unsigned long long)m.host_ts, m.name.c_str(),
                         (unsigned long long)sb, (unsigned long long)st, (unsigned long long)en);
        }
        std::fprintf(f, "END\n");
        std::fclose(f);
    } catch (...) { return -1; }
    return 0;
}

extern "C" LAIATH_API
int laiath_gpu_queue_profiling(void) {
    if (LaiathExecCtx* c = cur_ctx())  // the context's one queue is both main and MoE queue
        return c->q_compute->has_property<sycl::property::queue::enable_profiling>() ? 3 : 0;
    if (!g_queue || !g_queue_moe) return -1;
    return (g_queue->has_property<sycl::property::queue::enable_profiling>() ? 1 : 0) |
           (g_queue_moe->has_property<sycl::property::queue::enable_profiling>() ? 2 : 0);
}

extern "C" LAIATH_API
int laiath_gpu_recycle_queue(void) {
    LAIATH_EXEC_CTX_GUARD("laiath_gpu_recycle_queue");  // the context owns its queue lifecycle
    if (!g_queue || !g_queue_moe) return -1;
    try {
        bool moe_active = (g_active_queue == g_queue_moe);

        // Prefetch (DA-3 site 5): queued worker jobs hold marker events of the main queue
        // about to be deleted, so the prefetch drain (worker FIFO + side + copy-engine
        // queues) runs before the delete; the main queue is waited first so those markers
        // complete inside the drain bound. Prefetch queues are kept (same context). A drain
        // timeout (latched, worker possibly still holding a marker) refuses the recycle.
        if (PfDrainHook h = g_pf_drain_hook.load(std::memory_order_acquire)) {
            g_queue->wait();
            g_queue_moe->wait();
            if (h() != 0) {
                std::fprintf(stderr, "[LAIATH] gpu_recycle_queue: prefetch drain timed out, queues kept\n");
                return -1;
            }
        }

        // Drain the async H2D copy queue FIRST and clear its retained events.
        // Under LAIATH_STREAM_WEIGHTS the compute kernels depend_on() these
        // copy events; tearing down the compute queues while a stream transfer
        // is still in flight orphans that cross-queue dependency and the L0
        // driver reports UR_RESULT_ERROR_DEVICE_LOST. Draining here makes the
        // recycle safe under streaming (diagnostic-grade: serializes prefetch
        // for the duration of the recycle).
        if (g_copy_queue) {
            g_copy_queue->wait();
            std::lock_guard<std::mutex> lock(g_copy_events_mutex);
            g_copy_events.clear();
            g_copy_events_tiers.clear();
        }

        g_queue->wait();
        g_queue_moe->wait();
        // Both queues are drained; the pending copy events are satisfied and
        // must not survive into the replacement queues.
        discard_pending_copies();

        sycl::context ctx_main = g_queue->get_context();
        sycl::context ctx_moe  = g_queue_moe->get_context();
        sycl::device  dev      = g_queue->get_device();

        delete g_queue;
        delete g_queue_moe;

        g_queue = laiath_new_main_queue(ctx_main, dev);
        g_queue_moe = laiath_new_main_queue(ctx_moe, dev);

        g_active_queue = moe_active ? g_queue_moe : g_queue;
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] gpu_recycle_queue error: %s\n", e.what());
        return -1;
    }
}

// ---------------------------------------------------------------------------
// Expert Streaming: platform detection, host memory, async copies
// ---------------------------------------------------------------------------

extern "C" LAIATH_API
int laiath_gpu_is_integrated(void) {
    if (LaiathExecCtx* c = cur_ctx())
        return c->dev.get_info<sycl::info::device::host_unified_memory>() ? 1 : 0;
    if (!g_queue) return -1;
    return (g_platform == PlatformType::iGPU_UMA) ? 1 : 0;
}


extern "C" LAIATH_API
void* laiath_gpu_malloc_host(long long bytes) {
    if (LaiathExecCtx* c = cur_ctx()) {  // host USM in the context's sycl::context; freed by laiath_gpu_free on it
        if (bytes <= 0) return nullptr;
        try {
            void* ptr = sycl::malloc_host(static_cast<size_t>(bytes), *c->ctx);
            if (ptr) { c->allocs[ptr] = 0; mc_ptr_add(ptr); }  // host USM: owned, counts 0 device bytes
            return ptr;
        } catch (...) {
            return nullptr;
        }
    }
    if (!g_queue || bytes <= 0) return nullptr;
    try {
        return mc_ptr_unbound_alloc(sycl::malloc_host(static_cast<size_t>(bytes), *g_queue));
    } catch (...) {
        return nullptr;
    }
}

// ---------------------------------------------------------------------------
// Async copies (no host drain) — explicit event dependency, all platforms.
//
// THE DEFECT
// ----------
// Both *_async entry points used to enqueue `queue.memcpy(dst, src, n)` and
// DISCARD the returned event, relying purely on the queue's `in_order` property
// to make "the next kernel on the same queue" observe the copy. SYCL 2020 does
// promise that ordering, so the code was spec-conforming — but the promise does
// NOT hold on the **Level-Zero V2 UR adapter**. A USM memcpy is lowered to a
// *copy* command that need not share an engine / command list with the compute
// kernels; with the returned event dropped on the floor the program expresses no
// dependency the adapter is obliged to carry across that boundary, and the
// copy's writes are not guaranteed visible to the next kernel.
//
// Proven on B70 (tf-debug dflash2 accept-collapse). The DFlash2 draft
// initialises `round.hidden_f32` with a d2d copy and the very next kernel
// (`laiath_esimd_rms_norm_bf16_out`, layer-0 input norm) reads it:
//   * raw async copy -> three byte-identical requests (fixed prompt, seed 0,
//     temperature 0) produced THREE DIFFERENT layer-0 norm outputs from a
//     bit-identical input hash; accept_len collapsed to ~2.3-2.9.
//   * `queue.wait()` BEFORE the copy -> still occasionally wrong (it only buys
//     the copy wall-clock time; it does not order it).
//   * the SYNCHRONOUS `laiath_gpu_memcpy_d2d` (which .wait()s the copy) ->
//     bit-identical across all three requests, every round, every downstream
//     hash; accept_len 5.909.
// i.e. the hazard is the copy's completion/visibility, not queue depth, not the
// norm kernel, not alignment (all independently ruled out).
//
// IT IS AN ADAPTER REGRESSION, NOT AN OS DIFFERENCE
// -------------------------------------------------
// `SYCL_UR_TRACE=1` on both boxes shows Linux/B70 AND Windows load the **v2**
// Level-Zero adapter, and the v1 adapter is provably correct with no workaround
// at all. The full 7-knob `UR_L0_*` sweep (COPY_ENGINE, COPY_ENGINE_FOR_D2D,
// COPY_ENGINE_FOR_IN_ORDER_QUEUE, REUSE_DISCARDED_EVENTS, DEVICE_SCOPE_EVENTS,
// DRIVER_INORDER_LISTS, SERIALIZE) is **void under v2** — none of them fix it;
// only switching to v1 or fixing the dependency in-source does. So this is NOT
// gated by OS or by dGPU-vs-iGPU: an earlier `#if !defined(_WIN32)` gate keyed
// on the wrong variable and only *looked* safe on Windows because the box used
// to check it has an iGPU that never triggers the race. The fix is now
// unconditional.
//
// THE FIX — EXPLICIT DEPENDENCY, LAZILY ANCHORED
// ----------------------------------------------
// Keep the copy a real DMA `memcpy` (no EU cost, no `get_pointer_type()` query,
// no MoE-gather exposure) and make the dependency EXPLICIT rather than implicit:
// hold the event `memcpy` returns, and before the next kernel runs, submit one
// empty kernel that `depends_on()` the held events. Everything after that is
// ordered by kernel->kernel in-order — the mechanism the whole engine already
// trusts and which was never in question. Passing the event to `depends_on` also
// forces it to be a real, USED event rather than a discarded one, which matters
// if the adapter drops scope/flush flags on events nobody holds.
// Verified on B70: bit-identical to the copy-kernel workaround across all 1144
// hash entries, at -0.36% throughput.
//
// The anchor is LAZY (one per batch), not per-copy. A per-copy anchor doubles
// the command count and is measurably the worst option where copies come in
// bursts — the MoE expert-gather issues ~104 d2d copies per layer, where
// per-copy anchoring measured 0.51 ms/layer vs 0.39 ms raw. Batching costs one
// anchor for the whole burst instead of 104. `get_queue()` is the chokepoint
// every kernel TU goes through to reach the queue, so the flush hangs there: by
// construction no kernel outside this file can run without first draining the
// pending-copy list into an anchor. (The handful of direct `*g_queue` users
// inside this file are diagnostics/profiling that `.wait()` anyway.)
//
// `LAIATH_ASYNC_COPY_ORDERED` is a DEBUG/A-B/ROLLBACK switch. The production
// default is EVENTCHAIN_LAZY_EXT below when the build has the
// SYCL_EXT_ONEAPI_IN_ORDER_QUEUE_EVENTS macro, else the lazy anchor (3):
//   0 = RAW              the pre-fix `memcpy`, event discarded. Re-arms the
//                        defect from a shipping binary to reproduce it.
//   1 = KERNEL           copy lowered to a `parallel_for`. Also correct (proven
//                        on B70) but costs EUs and a pointer-type query; kept
//                        as a measured fallback.
//   2 = EVENTCHAIN_EAGER per-copy anchor — the exact form validated on B70.
//                        Kept so the lazy default can be A/B'd against it.
// ---------------------------------------------------------------------------

//   3 = EVENTCHAIN_LAZY  the empty-kernel lazy anchor (production default up to
//                        task 12-11 F3); the ROLLBACK switch for the default below.
//
// PRODUCTION DEFAULT (task 12-11-qwen38-flash-iq2-mtp, perf item F3): the same
// explicit dependency WITHOUT the empty kernel (EventChainLazyExt). The anchor
// kernel was ~242 submits per qwen4exp MTP verify (each a host submit plus a
// device dispatch). Instead:
//   (a) every lazily anchored copy is enqueued with an explicit dependency on
//       the previous one of the batch (`q.memcpy(dst, src, n, tail)`), so the
//       LAST copy event (the "tail") completes only after every copy of the
//       batch completed (explicit edges, not the in-order property);
//   (b) get_queue() hands the tail to `queue::ext_oneapi_set_external_event`
//       (sycl_ext_oneapi_in_order_queue_events): the SYCL runtime adds it to
//       the wait list of the NEXT command submitted to that queue (any command
//       pops it: kernel, memcpy, memset, barrier; `queue::wait` waits it).
//       That next command is the one the anchor kernel used to precede, so it
//       carries the same explicit dependency the anchor carried, and every
//       later kernel is ordered after it by the in-order queue exactly as it
//       was ordered after the anchor.
// Ordering assumptions (also the preconditions for SYCL graph recording, where
// neither the anchor nor the external event is legal and the recorded edges of
// the in-order recording queue replace both):
//   O1. Every lazily anchored copy is enqueued by the two wrappers below on
//       `*g_active_queue` (in-order), and nothing but get_queue() arms it.
//   O2. Every kernel TU reaches the queue through get_queue() before it
//       submits (the chokepoint; 651 call sites), so a pending batch is armed
//       before the first command that can read a copy destination.
//   O3. The command that pops the external event is the first command after
//       get_queue(). In the qwen4exp MTP unitrace (t1, 51878 anchors) the
//       command after an anchor was a kernel in 51877 cases and a weight
//       upload (M2D) once. A wrapper copy that pops it is itself chained (a)
//       and re-arms at the next get_queue(); a raw `q.memcpy/memset` a kernel
//       TU issues between get_queue() and its kernel pops it too: that command
//       then waits for the batch, and the kernel behind it relies on the
//       in-order order of that raw command (the same exposure the raw command's
//       own writes already have; the anchor had ordered that kernel after the
//       batch through the anchor kernel). KNOWN HAZARD (review of 67c00b086,
//       MED-1): this "raw command -> kernel" in-order edge is the edge the v2
//       L0 adapter did not honour for copies (root cause above), so a kernel
//       behind a raw-first command is ordered after the batch only through it.
//       RULE for kernel TUs: after get_queue(), submit your kernel before any
//       raw q.memcpy/memset/fill. Raw-first sites known today (none of them
//       follows a pending copy batch on the qwen4exp verify or AR path):
//         esimd_moe_batched.cpp laiath_moe_scattered_weighted_accum_bf16 (memset),
//         element_wise.cpp MoE accum entry (memset accum),
//         esimd_bf16w_matvec.cpp pad memset before oneDNN,
//         element_wise.cpp laiath_zero (memset, then the next FFI kernel),
//         and any command another thread submits to g_active_queue.
//       Full list: `grep -nE "\.(memcpy|memset|fill)\(" sycl/*.cpp`.
//       ROLLBACK: LAIATH_ASYNC_COPY_ORDERED=3 (anchor kernel, no such window).
//   O4. Copies and the armed command may be on different queues (MoE queue
//       swap); event dependencies are cross-queue, so nothing changes.
//   O5. A full drain (queue::wait, gpu_sync, recycle) subsumes the batch:
//       discard_pending_copies() drops the tail (the drain also pops / waits
//       any armed external event).
//   O6. The tail is kept after it is armed (not reset at flush) until a drain,
//       so the first copy of the next batch chains behind it and a re-armed
//       tail T2 implies every earlier tail T1, even when T1 was armed on a queue
//       that ran no command before the active queue switched (review LOW-1).
// Without the extension macro the build keeps EVENTCHAIN_LAZY.

enum class CopyStrategy { Raw, Kernel, EventChainEager, EventChainLazy, EventChainLazyExt };

#if defined(SYCL_EXT_ONEAPI_IN_ORDER_QUEUE_EVENTS)
static constexpr CopyStrategy kCopyStrategyDefault = CopyStrategy::EventChainLazyExt;
#else
static constexpr CopyStrategy kCopyStrategyDefault = CopyStrategy::EventChainLazy;
#endif

static const CopyStrategy g_copy_strategy = [] {
    const char* v = std::getenv("LAIATH_ASYNC_COPY_ORDERED");
    if (!v || !*v) return kCopyStrategyDefault;   // production default
    switch (v[0]) {
        case '0': return CopyStrategy::Raw;
        case '1': return CopyStrategy::Kernel;
        case '2': return CopyStrategy::EventChainEager;
        case '3': return CopyStrategy::EventChainLazy;
        default:  return kCopyStrategyDefault;
    }
}();

// Copy events awaiting an anchor. `g_pending_copy_any` keeps the get_queue()
// fast path to a single relaxed atomic load — no mutex when nothing is pending,
// which is the overwhelmingly common case for a kernel launch.
static std::mutex g_pending_copy_mtx;
static std::vector<sycl::event> g_pending_copy_events;
static std::atomic<bool> g_pending_copy_any{false};

// Bursts are bounded in practice (the MoE expert-gather's ~104 copies/layer is
// the largest), so the backing store is reserved once and thereafter reused —
// `clear()` keeps capacity, so a steady-state burst does zero allocation.
static constexpr size_t kPendingCopyReserve = 160;

// Per-context form (RT-46): the list lives in the bound LaiathExecCtx and is touched only by its own thread, so
// it needs no lock and a get_queue() on another card's thread never drains it.
static void flush_pending_copy_anchor_ctx(LaiathExecCtx* c) {
    if (c->pending_copy_events.empty()) return;
    std::vector<sycl::event> batch;
    batch.swap(c->pending_copy_events);
    try {
        c->q_compute->submit([&batch](sycl::handler& h) {
            h.depends_on(batch);
            h.single_task([=]() {});
        });
    } catch (...) {
        for (auto& e : batch) { try { e.wait(); } catch (...) {} }
    }
    batch.clear();
    c->pending_copy_events.swap(batch);
}

void laiath_internal_exec_flush_pending(LaiathExecCtx* c) {
    if (c) flush_pending_copy_anchor_ctx(c);
}

static void note_pending_copy(sycl::event e) {
    if (LaiathExecCtx* c = laiath_exec_tls_ctx) {
        if (c->pending_copy_events.capacity() == 0) c->pending_copy_events.reserve(kPendingCopyReserve);
        c->pending_copy_events.push_back(std::move(e));
        return;
    }
    std::lock_guard<std::mutex> lk(g_pending_copy_mtx);
    if (g_pending_copy_events.capacity() == 0) {
        g_pending_copy_events.reserve(kPendingCopyReserve);
    }
    g_pending_copy_events.push_back(std::move(e));
    g_pending_copy_any.store(true, std::memory_order_release);
}

// Submit ONE empty kernel depending on every copy enqueued since the last
// anchor. Called from get_queue(), i.e. before any kernel that could read a
// copy's destination. (After a full drain the list is discarded instead — see
// discard_pending_copies() — because the wait already subsumes it.)
// EventChainLazyExt state (guarded by g_pending_copy_mtx): the last copy of the
// open batch; every copy of the batch is chained behind its predecessor.
static std::optional<sycl::event> g_copy_tail;
// True while g_copy_tail holds an event (O6: it outlives the flush until a drain),
// so discard_pending_copies() can drop it after g_pending_copy_any went false.
static std::atomic<bool> g_copy_tail_held{false};

// EventChainLazyExt: enqueue one copy chained behind the batch tail.
static void enqueue_chained_copy(sycl::queue& q, void* dst, const void* src, size_t n) {
    // Bound exec context (multi-card): the tail above is process-global and would chain one card's copy behind
    // another card's event and bypass the context's own anchor list; use the context's lazy anchor
    // (EventChainLazy form, flushed by flush_pending_copy_anchor_ctx). Single-card path unchanged.
    if (laiath_exec_tls_ctx) {
        note_pending_copy(q.memcpy(dst, src, n));
        return;
    }
    std::lock_guard<std::mutex> lk(g_pending_copy_mtx);
    sycl::event e = g_copy_tail ? q.memcpy(dst, src, n, *g_copy_tail) : q.memcpy(dst, src, n);
    g_copy_tail = std::move(e);
    g_copy_tail_held.store(true, std::memory_order_release);
    g_pending_copy_any.store(true, std::memory_order_release);
}

static void flush_pending_copy_anchor(sycl::queue& q) {
    if (!g_pending_copy_any.load(std::memory_order_acquire)) return;
    // Submit under the lock: the anchor must observe exactly the set of copies
    // that were pending, and a concurrent copy enqueued mid-flush must land in
    // the NEXT batch rather than race with the swap. The critical section is a
    // single submit, and the queue is serialized anyway.
    std::lock_guard<std::mutex> lk(g_pending_copy_mtx);
#if defined(SYCL_EXT_ONEAPI_IN_ORDER_QUEUE_EVENTS)
    if (g_copy_strategy == CopyStrategy::EventChainLazyExt) {
        // No command: the next command submitted to q waits for the tail
        // (ordering assumptions O1-O5 above).
        if (g_copy_tail) {
            try {
                q.ext_oneapi_set_external_event(*g_copy_tail);
            } catch (...) {
                try { g_copy_tail->wait(); } catch (...) {}   // slower, still correct
            }
            // O6: keep the tail until a drain; the next batch chains behind it.
        }
        g_pending_copy_any.store(false, std::memory_order_release);
        return;
    }
#endif
    if (g_pending_copy_events.empty()) {
        g_pending_copy_any.store(false, std::memory_order_release);
        return;
    }
    // Move the batch into a local under the lock so the command-group lambda
    // reads only function-local state (no shared global is touched outside
    // the guard). swap() is a pointer exchange: no allocation, and the
    // capacity is handed back below, still under the same lock.
    std::vector<sycl::event> batch;
    batch.swap(g_pending_copy_events);
    try {
        q.submit([&batch](sycl::handler& h) {
            h.depends_on(batch);
            h.single_task([=]() {});
        });
    } catch (...) {
        // An anchor we could not submit must not be silently dropped: fall back
        // to waiting on the copies directly — slower, still correct.
        for (auto& e : batch) { try { e.wait(); } catch (...) {} }
    }
    batch.clear();                        // keeps capacity
    g_pending_copy_events.swap(batch);    // global was empty (lock held)
    g_pending_copy_any.store(false, std::memory_order_release);
}

// Drop pending copy events after the queue has been fully drained (wait() has
// already established everything the anchor would have).
static void discard_pending_copies() {
    if (LaiathExecCtx* c = laiath_exec_tls_ctx) {
        c->pending_copy_events.clear();
        return;
    }
    if (!g_pending_copy_any.load(std::memory_order_acquire) &&
        !g_copy_tail_held.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(g_pending_copy_mtx);
    g_pending_copy_events.clear();   // keeps capacity
    g_copy_tail.reset();
    g_copy_tail_held.store(false, std::memory_order_release);
    g_pending_copy_any.store(false, std::memory_order_release);
}

// EVENTCHAIN_EAGER: memcpy + its own immediate anchor.
static void enqueue_memcpy_with_anchor(sycl::queue& q, void* dst, const void* src, size_t bytes) {
    sycl::event e = q.memcpy(dst, src, bytes);
    q.submit([&](sycl::handler& h) {
        h.depends_on(e);
        h.single_task([=]() {});
    });
}

static void report_copy_exception(const char* what, const char* site,
                                  const void* dst, const void* src, size_t n);

// One work-item per T. T is picked by alignment so the copy moves 16 B/lane
// whenever both pointers and the length allow, falling back to 4 B and then to
// 1 B. Same contract as memcpy: [dst,dst+n) and [src,src+n) must not overlap.
template <typename T>
static void enqueue_copy_kernel(sycl::queue& q, void* dst, const void* src, size_t bytes) {
    const size_t n = bytes / sizeof(T);
    T* d = static_cast<T*>(dst);
    const T* s = static_cast<const T*>(src);
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { d[i] = s[i]; });
}

// Enqueue an ordered device->device copy. Both pointers must be device-side USM
// (device or shared) — a kernel cannot dereference unregistered host memory.
static void enqueue_ordered_d2d(sycl::queue& q, void* dst, const void* src, size_t bytes) {
    const uintptr_t mix = reinterpret_cast<uintptr_t>(dst)
                        | reinterpret_cast<uintptr_t>(src)
                        | static_cast<uintptr_t>(bytes);
    if ((mix & 15u) == 0)     enqueue_copy_kernel<sycl::vec<uint32_t, 4>>(q, dst, src, bytes);
    else if ((mix & 3u) == 0) enqueue_copy_kernel<uint32_t>(q, dst, src, bytes);
    else                      enqueue_copy_kernel<uint8_t>(q, dst, src, bytes);
}

static bool is_device_side_usm(const void* p, const sycl::context& ctx) {
    const auto t = sycl::get_pointer_type(p, ctx);
    return t == sycl::usm::alloc::device || t == sycl::usm::alloc::shared;
}

extern "C" LAIATH_API
int laiath_gpu_memcpy_h2d_async(void* dst, const void* src, long long bytes) {
    sycl::queue* qa = cur_active_queue();
    if (!qa) return -1;
    if (bytes <= 0) return 0;
    const size_t n = static_cast<size_t>(bytes);
    try {
        // NOTE: `*g_active_queue`, deliberately NOT get_queue(). get_queue()
        // flushes the pending-copy anchor, which is exactly what must NOT happen
        // between two copies of the same burst — that would degrade the lazy
        // anchor back into the per-copy form this design exists to avoid.
        auto& q = *qa;
        switch (g_copy_strategy) {
        case CopyStrategy::Raw:
            q.memcpy(dst, src, n);
            return 0;
        case CopyStrategy::EventChainEager:
            enqueue_memcpy_with_anchor(q, dst, src, n);
            return 0;
        case CopyStrategy::EventChainLazy:
            note_pending_copy(q.memcpy(dst, src, n));
            return 0;
        case CopyStrategy::EventChainLazyExt:
            enqueue_chained_copy(q, dst, src, n);
            return 0;
        case CopyStrategy::Kernel:
            break;
        }

        // KERNEL. Several callers use this entry point for what is really a
        // DEVICE->DEVICE copy (gdn_state_pool's per-layer state/conv fork, for
        // one) — exactly the shape of the proven defect — so route those through
        // the ordered copy kernel. A genuine HOST source cannot go through a
        // kernel at all (non-USM host memory is not dereferenceable on device),
        // and an EU-driven read of host memory would be a bandwidth regression,
        // so it falls back to the explicit-dependency form.
        const sycl::context ctx = q.get_context();
        if (is_device_side_usm(dst, ctx) && is_device_side_usm(src, ctx)) {
            enqueue_ordered_d2d(q, dst, src, n);
        } else {
            enqueue_memcpy_with_anchor(q, dst, src, n);
        }
        return 0;
    } catch (const std::exception& e) {
        report_copy_exception(e.what(), "h2d_async", dst, src, n);
        return -1;
    } catch (...) {
        report_copy_exception(nullptr, "h2d_async", dst, src, n);
        return -1;
    }
}

// Async device->device copy on the in-order main queue (no host drain). Used by
// the MoE expert-gather (#5), the DFlash2 draft, session_cache and the qwen
// phase_state. PRECONDITION (implied by the name, and true at all call sites):
// both pointers are device-side USM in the active queue's context.
extern "C" LAIATH_API
int laiath_gpu_memcpy_d2d_async(void* dst, const void* src, long long bytes) {
    sycl::queue* qa = cur_active_queue();
    if (!qa) return -1;
    if (bytes <= 0) return 0;
    const size_t n = static_cast<size_t>(bytes);
    try {
        // `*g_active_queue`, not get_queue() — see the note in the h2d twin: a
        // flush here would re-introduce the per-copy anchor inside a burst.
        auto& q = *qa;
        switch (g_copy_strategy) {
        case CopyStrategy::Raw:
            q.memcpy(dst, src, n);
            return 0;
        case CopyStrategy::EventChainEager:
            enqueue_memcpy_with_anchor(q, dst, src, n);
            return 0;
        case CopyStrategy::EventChainLazy:
            // The whole MoE expert-gather burst (~104 copies/layer) accumulates
            // here and is anchored ONCE, at the next get_queue().
            note_pending_copy(q.memcpy(dst, src, n));
            return 0;
        case CopyStrategy::EventChainLazyExt:
            enqueue_chained_copy(q, dst, src, n);
            return 0;
        case CopyStrategy::Kernel:
            // No get_pointer_type() guard on this path on purpose: the gather
            // issues ~104 copies per layer and two driver allocation-property
            // queries per copy would eat back a slice of what it saves.
            enqueue_ordered_d2d(q, dst, src, n);
            return 0;
        }
        return 0;
    } catch (const std::exception& e) {
        report_copy_exception(e.what(), "d2d_async", dst, src, n);
        return -1;
    } catch (...) {
        report_copy_exception(nullptr, "d2d_async", dst, src, n);
        return -1;
    }
}

// DIAGNOSTIC PROBE (tf-debug-20260718, env LAIATH_STREAM_PINNED_PROBE): route a
// large un-pinned expert-streaming H2D through a pinned host staging buffer to
// test whether the OUT_OF_RESOURCES crash is caused by per-transfer internal
// device staging allocations fragmenting the heap (see the precedent comment at
// the top of this file). host->pinned is a plain memcpy; pinned->device needs no
// runtime staging alloc. THROWAWAY, not production: it serializes the transfer
// (.wait()) and reuses one grow-only pinned buffer under a mutex — a confounder
// noted in the debug report. Returns true if it handled the copy.
// Probe flag evaluated on first use (after the diagnostics gate is set), not at DLL load.
static bool stream_pin_probe_enabled() {
    static const bool e = (laiath_diag_getenv("LAIATH_STREAM_PINNED_PROBE") != nullptr);
    return e;
}
static uint8_t* g_stream_pin = nullptr;
static size_t   g_stream_pin_bytes = 0;
static std::mutex g_stream_pin_mtx;

static bool probe_pinned_h2d(sycl::queue* q, void* dst, const void* src, size_t n) {
    // Diagnostic of the single-card streaming path; its grow-only buffer belongs to g_queue's context.
    if (!q || laiath_exec_tls_ctx || !stream_pin_probe_enabled()) return false;
    std::lock_guard<std::mutex> lock(g_stream_pin_mtx);
    if (n > g_stream_pin_bytes) {
        if (g_stream_pin) { sycl::free(g_stream_pin, *q); g_stream_pin = nullptr; g_stream_pin_bytes = 0; }
        try { g_stream_pin = static_cast<uint8_t*>(sycl::malloc_host(n, *q)); }
        catch (...) { g_stream_pin = nullptr; }
        if (!g_stream_pin) return false;  // fall back to the direct path
        g_stream_pin_bytes = n;
    }
    try {
        std::memcpy(g_stream_pin, src, n);
        q->memcpy(dst, g_stream_pin, n).wait();
        return true;
    } catch (...) {
        return false;
    }
}

extern "C" LAIATH_API
int laiath_gpu_memcpy_h2d_copy_queue(void* dst, const void* src, long long bytes) {
    LAIATH_EXEC_CTX_GUARD("laiath_gpu_memcpy_h2d_copy_queue");  // expert-streaming copy queue: offload only (scope A5, S7)
    if (!g_copy_queue) return -1;
    try {
        if (probe_pinned_h2d(g_copy_queue, dst, src, static_cast<size_t>(bytes))) return 0;
        // Submit on the out-of-order copy queue. Track event for later synchronization.
        auto evt = g_copy_queue->memcpy(dst, src, static_cast<size_t>(bytes));
        {
            std::lock_guard<std::mutex> lock(g_copy_events_mutex);
            g_copy_events.push_back(evt);
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

// WP-PF8 (plan §18.31.5 lever 1): prefill staged expert H2D on the copy-only (BCS) engine.
// Existing entries considered: (1) moving g_copy_queue itself to the BCS ordinal: rejected,
// it also carries decode tier copies and copy_swap, so decode behaviour would change;
// (2) a flag argument on laiath_gpu_memcpy_h2d_copy_queue: rejected, it has 6 non-test
// callers plus the LAIATH_STREAM_PINNED_PROBE shortcut, a new entry changes none of them.
// The queue is g_pf_copy_queue (laiath_internal_pf_queues_create), so the prefill and the
// table prefetch share it when both are on; it is torn down by side_queue_teardown.
//
// Init: 0 ok, -1 no copy-only queue group, -2 init failed (no L0 backend, symbols, list
// creation). A failure is latched (no retry, no repeated stderr). Outs filled on 0, else
// ordinal=-1 index=0 engines=0.
static std::mutex g_pf8_mtx;
static int g_pf8_fail_rc = 0;

extern "C" LAIATH_API
int laiath_gpu_prefill_bcs_init(int* ordinal, unsigned* index, unsigned* engines) {
    LAIATH_EXEC_CTX_GUARD("laiath_gpu_prefill_bcs_init");  // expert-streaming copy queue: offload only (scope A5, S7)
    std::lock_guard<std::mutex> lock(g_pf8_mtx);
    if (ordinal) *ordinal = -1;
    if (index) *index = 0;
    if (engines) *engines = 0;
    if (g_pf8_fail_rc != 0) return g_pf8_fail_rc;
    if (!g_queue) return -2;  // not latched: the GPU is simply not up yet
    sycl::queue* side = nullptr;
    sycl::queue* copy = nullptr;
    int tier = -1;
    g_pf_fail = 0;
    if (laiath_internal_pf_queues_create(&side, &copy, &tier) != 0 || !copy) {
        g_pf8_fail_rc = g_pf_fail == 1 ? -1 : -2;
        return g_pf8_fail_rc;
    }
    if (ordinal) *ordinal = g_pf_ordinal;
    if (index) *index = g_pf_index;
    if (engines) *engines = g_pf_engines;
    return 0;
}

// Async H2D on the BCS queue; the event goes to g_copy_events (the legacy list), so
// laiath_gpu_depend_on_copies orders the compute that reads dst after it, unchanged.
// after_compute != 0: the copy device-waits on a g_queue barrier submitted here, i.e. on
// every compute command enqueued on the in-order g_queue so far (the WAR guard of a
// staging set: GEMM g, which reads it, is among them). No host wait. A queue torn down by
// side_queue_teardown (GPU shutdown/re-init) is re-created here once through
// laiath_gpu_prefill_bcs_init (a latched init failure stays latched). -3 = no BCS queue
// and it could not be re-created; the caller must not fall back mid-layer.
extern "C" LAIATH_API
int laiath_gpu_memcpy_h2d_bcs(void* dst, const void* src, long long bytes, int after_compute) {
    LAIATH_EXEC_CTX_GUARD("laiath_gpu_memcpy_h2d_bcs");  // expert-streaming copy queue: offload only (scope A5, S7)
    if (!g_queue) return -1;
    if (!g_pf_copy_queue) {
        if (laiath_gpu_prefill_bcs_init(nullptr, nullptr, nullptr) != 0) return -3;
        if (!g_pf_copy_queue) return -3;
    }
    try {
        sycl::event bar;
        if (after_compute != 0) {
#ifdef SYCL_EXT_ONEAPI_ENQUEUE_BARRIER
            bar = g_queue->ext_oneapi_submit_barrier();
#else
            bar = g_queue->single_task([]() {});
#endif
        }
        const size_t n = static_cast<size_t>(bytes);
        auto evt = g_pf_copy_queue->submit([&](sycl::handler& h) {
            if (after_compute != 0) h.depends_on(bar);
            h.memcpy(dst, src, n);
        });
        {
            std::lock_guard<std::mutex> lock(g_copy_events_mutex);
            g_copy_events.push_back(evt);
        }
        return 0;
    } catch (...) {
        return -1;
    }
}


/// Make the compute queue's next submission depend on all pending copy queue events.
/// Non-blocking: CPU returns immediately. GPU compute waits for copies before next kernel.
/// Waits for BOTH lists (legacy + tier copies). The legacy list is drained; the
/// tier list is only read (it is drained solely by laiath_gpu_copy_queue_wait_tiers,
/// whose host wait must still see every tier copy).
extern "C" LAIATH_API
int laiath_gpu_depend_on_copies(void) {
    LAIATH_EXEC_CTX_GUARD("laiath_gpu_depend_on_copies");  // expert-streaming copy queue: offload only (scope A5, S7)
    if (!g_queue) return -1;
    std::vector<sycl::event> events;
    {
        std::lock_guard<std::mutex> lock(g_copy_events_mutex);
        events.swap(g_copy_events);
        events.insert(events.end(), g_copy_events_tiers.begin(), g_copy_events_tiers.end());
    }
    if (events.empty()) return 0;
    try {
        // Submit a barrier on the compute queue that depends on all copy events.
        g_queue->submit([&](sycl::handler& h) {
            h.depends_on(events);
        });
        return 0;
    } catch (...) {
        return -1;
    }
}

// ---------------------------------------------------------------------------
// dGPU SMoE tier copies (tagged list g_copy_events_tiers) + copy-queue waits.
// g_copy_queue is OUT-OF-ORDER: ordering between two copies exists only via an
// explicit depends_on. Host-runtime only; no device kernel.
// ---------------------------------------------------------------------------

/// Demote + refill one VRAM slot: D2H dev->host_out, then H2D host_in->dev
/// (the H2D depends_on the D2H). Both on g_copy_queue, both events tagged.
/// Async; ordered only against itself (not against other pending copies).
/// host_in == nullptr: D2H-only demotion (dev->host_out, one tagged event, no
/// wait); the caller must not read host_out nor overwrite dev before
/// laiath_gpu_copy_queue_wait_tiers retires it.
/// Rejected for the D2H-only path: a new laiath_gpu_memcpy_d2h_copy_queue_tiers
/// FFI entry (one more FFI to keep in sync for the same submit), and a tag
/// parameter on laiath_gpu_memcpy_d2h_copy_queue (changes its existing callers).
extern "C" LAIATH_API
int laiath_gpu_copy_swap(void* dev, void* host_out, const void* host_in, long long bytes) {
    LAIATH_EXEC_CTX_GUARD("laiath_gpu_copy_swap");  // expert-streaming copy queue: offload only (scope A5, S7)
    if (!g_copy_queue || !dev || !host_out || bytes < 0) return -1;
    const size_t n = static_cast<size_t>(bytes);
    if (!host_in) {
        try {
            sycl::event e1 = g_copy_queue->memcpy(host_out, dev, n);
            std::lock_guard<std::mutex> lock(g_copy_events_mutex);
            g_copy_events_tiers.push_back(e1);
            return 0;
        } catch (...) {
            return -1;
        }
    }
    try {
        sycl::event e1 = g_copy_queue->memcpy(host_out, dev, n);
        sycl::event e2;
        try {
            e2 = g_copy_queue->submit([&](sycl::handler& h) {
                h.depends_on(e1);
                h.memcpy(dev, host_in, n);
            });
        } catch (...) {
            std::lock_guard<std::mutex> lock(g_copy_events_mutex);
            g_copy_events_tiers.push_back(e1);  // the D2H is in flight; keep it waitable
            return -1;
        }
        std::lock_guard<std::mutex> lock(g_copy_events_mutex);
        g_copy_events_tiers.push_back(e1);
        g_copy_events_tiers.push_back(e2);
        return 0;
    } catch (...) {
        return -1;
    }
}

/// Async H2D on the copy queue, event tagged as a tier copy.
extern "C" LAIATH_API
int laiath_gpu_memcpy_h2d_copy_queue_tiers(void* dst, const void* src, long long bytes) {
    LAIATH_EXEC_CTX_GUARD("laiath_gpu_memcpy_h2d_copy_queue_tiers");  // expert-streaming copy queue: offload only (scope A5, S7)
    if (!g_copy_queue) return -1;
    try {
        if (probe_pinned_h2d(g_copy_queue, dst, src, static_cast<size_t>(bytes))) return 0;
        auto evt = g_copy_queue->memcpy(dst, src, static_cast<size_t>(bytes));
        {
            std::lock_guard<std::mutex> lock(g_copy_events_mutex);
            g_copy_events_tiers.push_back(evt);
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

/// Async D2H on the copy queue (does not queue behind compute). Event goes to
/// the legacy list (prefill path).
extern "C" LAIATH_API
int laiath_gpu_memcpy_d2h_copy_queue(void* host, const void* dev, long long bytes) {
    LAIATH_EXEC_CTX_GUARD("laiath_gpu_memcpy_d2h_copy_queue");  // expert-streaming copy queue: offload only (scope A5, S7)
    if (!g_copy_queue) return -1;
    try {
        auto evt = g_copy_queue->memcpy(host, dev, static_cast<size_t>(bytes));
        {
            std::lock_guard<std::mutex> lock(g_copy_events_mutex);
            g_copy_events.push_back(evt);
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

/// Non-blocking compute-queue barrier on the tier list only. The list is NOT
/// drained (laiath_gpu_copy_queue_wait_tiers still has to see these events).
extern "C" LAIATH_API
int laiath_gpu_depend_on_copies_tiers(void) {
    LAIATH_EXEC_CTX_GUARD("laiath_gpu_depend_on_copies_tiers");  // expert-streaming copy queue: offload only (scope A5, S7)
    if (!g_queue) return -1;
    std::vector<sycl::event> events;
    {
        std::lock_guard<std::mutex> lock(g_copy_events_mutex);
        events = g_copy_events_tiers;
    }
    if (events.empty()) return 0;
    try {
        g_queue->submit([&](sycl::handler& h) {
            h.depends_on(events);
        });
        return 0;
    } catch (...) {
        return -1;
    }
}

/// Host-blocking wait on every tier copy submitted so far, then drop them.
extern "C" LAIATH_API
int laiath_gpu_copy_queue_wait_tiers(void) {
    LAIATH_EXEC_CTX_GUARD("laiath_gpu_copy_queue_wait_tiers");  // expert-streaming copy queue: offload only (scope A5, S7)
    if (!g_copy_queue) return -1;
    std::vector<sycl::event> events;
    {
        std::lock_guard<std::mutex> lock(g_copy_events_mutex);
        events.swap(g_copy_events_tiers);
    }
    try {
        sycl::event::wait(events);
        return 0;
    } catch (...) {
        // Not retired: put them back so a later wait/barrier still sees them.
        std::lock_guard<std::mutex> lock(g_copy_events_mutex);
        g_copy_events_tiers.insert(g_copy_events_tiers.end(), events.begin(), events.end());
        return -1;
    }
}

/// Host-blocking wait on the whole copy queue (every copy, both lists, including
/// ones a barrier already took out of the legacy list). Completed events are
/// pruned from both lists afterwards; still-pending ones (submitted concurrently
/// after the wait) are kept.
extern "C" LAIATH_API
int laiath_gpu_copy_queue_wait(void) {
    LAIATH_EXEC_CTX_GUARD("laiath_gpu_copy_queue_wait");  // expert-streaming copy queue: offload only (scope A5, S7)
    if (!g_copy_queue) return -1;
    try {
        g_copy_queue->wait();
        auto done = [](const sycl::event& e) {
            return e.get_info<sycl::info::event::command_execution_status>()
                   == sycl::info::event_command_status::complete;
        };
        std::lock_guard<std::mutex> lock(g_copy_events_mutex);
        g_copy_events.erase(std::remove_if(g_copy_events.begin(), g_copy_events.end(), done),
                            g_copy_events.end());
        g_copy_events_tiers.erase(std::remove_if(g_copy_events_tiers.begin(),
                                                 g_copy_events_tiers.end(), done),
                                  g_copy_events_tiers.end());
        return 0;
    } catch (...) {
        return -1;
    }
}

/// Host wait on a kernel event handle (laiath_moe_prefill_gather_soa), then
/// release it. 0 -> no-op; unknown or already-released handle -> -1. The handle
/// is released even when the wait reports an error.
extern "C" LAIATH_API
int laiath_gpu_event_wait_release(uint64_t ev) {
    if (ev == 0) return 0;
    sycl::event e;
    {
        std::lock_guard<std::mutex> lock(g_kernel_events_mutex);
        auto it = g_kernel_events->find(ev);
        if (it == g_kernel_events->end()) return -1;
        e = it->second;
        g_kernel_events->erase(it);
    }
    try {
        e.wait();
        return 0;
    } catch (const sycl::exception& ex) {
        std::fprintf(stderr, "[LAIATH] event_wait_release error: %s\n", ex.what());
        return -1;
    } catch (...) {
        return -1;
    }
}

/// Test introspection: live kernel event handles.
extern "C" LAIATH_API
long long laiath_gpu_kernel_events_live(void) {
    std::lock_guard<std::mutex> lock(g_kernel_events_mutex);
    return static_cast<long long>(g_kernel_events->size());
}

/// Test introspection: pending event count of the legacy (which=0) or tier
/// (which=1) list. -1 for any other `which`.
extern "C" LAIATH_API
long long laiath_gpu_copy_events_pending(int which) {
    std::lock_guard<std::mutex> lock(g_copy_events_mutex);
    if (which == 0) return static_cast<long long>(g_copy_events.size());
    if (which == 1) return static_cast<long long>(g_copy_events_tiers.size());
    return -1;
}

/// Device free memory in bytes (sycl ext_intel_free_memory), -1 if unsupported
/// or not initialized. On Level Zero this needs ZES_ENABLE_SYSMAN=1.
extern "C" LAIATH_API
long long laiath_gpu_device_free_bytes(void) {
    sycl::queue* q = cur_queue();
    if (!q) return -1;
    try {
        sycl::device dev = q->get_device();
        if (!dev.has(sycl::aspect::ext_intel_free_memory)) return -1;
        return static_cast<long long>(
            dev.get_info<sycl::ext::intel::info::device::free_memory>());
    } catch (...) {
        return -1;
    }
}

// ---------------------------------------------------------------------------
// Standard H2D / D2H (synchronous)
// ---------------------------------------------------------------------------

// Pre-reserve the pinned H2D bounce arena ONCE at engine init (before the
// FADONOR donor-shrink fragments the device heap). bytes should cover the
// largest small per-chunk upload (positions + block-tables at chunk=4096; a
// 1–2 MB reserve is ample, default threshold is 4 MB). Returns 0 ok, -1 on
// alloc failure (callers may proceed; memcpy_h2d falls back to the direct path
// if the arena is unset or too small).
extern "C" LAIATH_API
int laiath_gpu_h2d_staged_reserve(long long bytes) {
    if (LaiathExecCtx* c = cur_ctx()) {  // per-context pinned bounce arena (S6)
        if (bytes <= 0) return -1;
        const size_t need = static_cast<size_t>(bytes);
        if (need <= c->h2d_pinned_bytes) return 0;
        if (c->h2d_pinned) { sycl::free(c->h2d_pinned, *c->ctx); c->h2d_pinned = nullptr; c->h2d_pinned_bytes = 0; }
        try {
            c->h2d_pinned = static_cast<uint8_t*>(sycl::malloc_host(need, *c->ctx));
        } catch (...) {
            c->h2d_pinned = nullptr;
        }
        if (!c->h2d_pinned) return -1;
        c->h2d_pinned_bytes = need;
        return 0;
    }
    if (!g_queue || bytes <= 0) return -1;
    std::lock_guard<std::mutex> g(g_h2d_pinned_mtx);
    size_t need = static_cast<size_t>(bytes);
    if (need <= g_h2d_pinned_bytes) return 0;  // already big enough
    if (g_h2d_pinned) { sycl::free(g_h2d_pinned, *g_queue); g_h2d_pinned = nullptr; g_h2d_pinned_bytes = 0; }
    try {
        g_h2d_pinned = static_cast<uint8_t*>(sycl::malloc_host(need, *g_queue));
    } catch (...) {
        g_h2d_pinned = nullptr;
    }
    if (!g_h2d_pinned) {
        std::fprintf(stderr, "[LAIATH] h2d pinned bounce reserve failed (%zu)\n", need);
        return -1;
    }
    g_h2d_pinned_bytes = need;
    std::fprintf(stderr, "[LAIATH] h2d pinned bounce reserved: %zu KB\n", need >> 10);
    return 0;
}

// Diagnostic: report the SYCL/UR exception text for a failed synchronous copy.
// `catch (...)` used to discard it entirely, so a copy failure surfaced to Rust
// only as `memcpy failed (h2d=?, bytes=N)` with no cause — and because these
// `.wait()` calls are the first sync points after a batch of async kernel
// submissions, the exception they carry is usually the ONLY record of an
// earlier asynchronous device fault. First 8 occurrences only.
static void report_copy_exception(const char* what, const char* site,
                                  const void* dst, const void* src, size_t n) {
    static std::atomic<int> fired{0};
    if (fired.fetch_add(1) >= 8) return;
    std::fprintf(stderr,
        "[LAIATH][copy-fail] site=%s bytes=%zu dst=%p src=%p what=%s\n",
        site, n, dst, src, what ? what : "<non-std exception>");
    std::fflush(stderr);
}

// ---- Bound-context forms of the synchronous d2h / d2d (KD2, S6, RT-55) ----
// Same routes as the single-card bodies below, on the context's queue and its own staging: the eu route (one copy
// kernel, event wait) is on when LAIATH_READBACK_COPY_ENGINE=0 at the context's first readback (there is no
// prefetch worker in multi-card, so no "prefetch" source); else memcpy. rb_ptr_kind reads the bound context.
static bool ctx_rb_eu(LaiathExecCtx* c) {
    if (c->rb_route < 0) {
        const char* env = std::getenv("LAIATH_READBACK_COPY_ENGINE");
        c->rb_route = 0;
        if (env && std::strcmp(env, "0") == 0) {
            try {
                c->rb_staging = static_cast<uint8_t*>(sycl::malloc_host(READBACK_EU_MAX_BYTES, *c->ctx));
            } catch (...) {
                c->rb_staging = nullptr;
            }
            if (c->rb_staging) c->rb_route = 1;
        }
        std::fprintf(stderr, "[LAIATH] mc ctx l0=%d readback route=%s\n", c->dev_id, c->rb_route ? "eu" : "memcpy");
    }
    return c->rb_route == 1;
}

static int ctx_memcpy_d2h(LaiathExecCtx* c, void* dst, const void* src, long long bytes) {
    const size_t n = bytes > 0 ? static_cast<size_t>(bytes) : 0;
    sycl::queue& q = *c->q_compute;
    if (n > 0 && n <= READBACK_EU_MAX_BYTES && ctx_rb_eu(c)) {
        const sycl::usm::alloc sk = rb_ptr_kind(src);
        const sycl::usm::alloc dk = rb_ptr_kind(dst);
        if (sk != sycl::usm::alloc::unknown && dk != sycl::usm::alloc::device) {
            try {
                rb_copy_kernel<laiath_readback_copy_kernel>(q, c->rb_staging, src, n).wait();
                std::memcpy(dst, c->rb_staging, n);
                return 0;
            } catch (const std::exception& e) {
                report_copy_exception(e.what(), "d2h_eu", dst, src, n);
                return -1;
            } catch (...) {
                report_copy_exception(nullptr, "d2h_eu", dst, src, n);
                return -1;
            }
        }
    }
    try {
        q.memcpy(dst, src, n).wait();
        return 0;
    } catch (const std::exception& e) {
        report_copy_exception(e.what(), "d2h", dst, src, n);
        return -1;
    } catch (...) {
        report_copy_exception(nullptr, "d2h", dst, src, n);
        return -1;
    }
}

static int ctx_memcpy_d2d(LaiathExecCtx* c, void* dst, const void* src, long long bytes) {
    const size_t n = bytes > 0 ? static_cast<size_t>(bytes) : 0;
    sycl::queue& q = *c->q_compute;
    if (n > 0 && n <= READBACK_EU_MAX_BYTES && ctx_rb_eu(c)) {
        const sycl::usm::alloc sk = rb_ptr_kind(src);
        const sycl::usm::alloc dk = rb_ptr_kind(dst);
        const bool s_ok = sk == sycl::usm::alloc::device || sk == sycl::usm::alloc::shared;
        const bool d_ok = dk == sycl::usm::alloc::device || dk == sycl::usm::alloc::shared;
        if (s_ok && d_ok) {
            try {
                rb_copy_kernel<laiath_d2d_copy_kernel>(q, dst, src, n).wait();
                return 0;
            } catch (const std::exception& e) {
                report_copy_exception(e.what(), "d2d_eu", dst, src, n);
                return -1;
            } catch (...) {
                report_copy_exception(nullptr, "d2d_eu", dst, src, n);
                return -1;
            }
        }
    }
    try {
        q.memcpy(dst, src, n).wait();
        return 0;
    } catch (const std::exception& e) {
        report_copy_exception(e.what(), "d2d", dst, src, n);
        return -1;
    } catch (...) {
        report_copy_exception(nullptr, "d2d", dst, src, n);
        return -1;
    }
}

extern "C" LAIATH_API
int laiath_gpu_memcpy_h2d(void* dst, const void* src, long long bytes) {
    if (LaiathExecCtx* c = cur_ctx()) {  // bound context: its queue and its own bounce arena (S6)
        const size_t n = static_cast<size_t>(bytes);
        const bool bounce = n <= kH2dBounceThreshold && c->h2d_pinned && n <= c->h2d_pinned_bytes;
        try {
            if (bounce) {
                std::memcpy(c->h2d_pinned, src, n);
                c->q_compute->memcpy(dst, c->h2d_pinned, n).wait();
            } else {
                c->q_compute->memcpy(dst, src, n).wait();
            }
            return 0;
        } catch (const std::exception& e) {
            report_copy_exception(e.what(), bounce ? "h2d_bounce" : "h2d_direct", dst, src, n);
            return -1;
        } catch (...) {
            report_copy_exception(nullptr, bounce ? "h2d_bounce" : "h2d_direct", dst, src, n);
            return -1;
        }
    }
    if (!g_queue) return -1;
    size_t n = static_cast<size_t>(bytes);
    // Small transfers: route through the pinned bounce arena so the SYCL runtime
    // never has to allocate an internal staging buffer on the (possibly
    // fragmented) device heap. host→pinned is a plain host-host memcpy (no
    // device alloc); pinned→device needs no runtime staging.
    if (n <= kH2dBounceThreshold) {
        std::lock_guard<std::mutex> g(g_h2d_pinned_mtx);
        if (g_h2d_pinned && n <= g_h2d_pinned_bytes) {
            try {
                std::memcpy(g_h2d_pinned, src, n);
                g_queue->memcpy(dst, g_h2d_pinned, n).wait();
                return 0;
            } catch (const std::exception& e) {
                report_copy_exception(e.what(), "h2d_bounce", dst, src, n);
                return -1;
            } catch (...) {
                report_copy_exception(nullptr, "h2d_bounce", dst, src, n);
                return -1;
            }
        }
    }
    // Large transfers (weights) or arena unset: direct path.
    if (probe_pinned_h2d(g_queue, dst, src, n)) return 0;
    try {
        g_queue->memcpy(dst, src, n).wait();
        return 0;
    } catch (const std::exception& e) {
        report_copy_exception(e.what(), "h2d_direct", dst, src, n);
        return -1;
    } catch (...) {
        report_copy_exception(nullptr, "h2d_direct", dst, src, n);
        return -1;
    }
}

extern "C" LAIATH_API
int laiath_gpu_memcpy_d2h(void* dst, const void* src, long long bytes) {
    if (LaiathExecCtx* c = cur_ctx()) return ctx_memcpy_d2h(c, dst, src, bytes);
    if (!g_queue) return -1;
    const size_t n = bytes > 0 ? static_cast<size_t>(bytes) : 0;
    // Route eu (DA-19): small readback of a device-accessible src into a host-readable dst.
    // The host waits on the copy kernel's event only (never a queue / device wait).
    if (g_rb_eu && n > 0 && n <= READBACK_EU_MAX_BYTES) {
        const sycl::usm::alloc sk = rb_ptr_kind(src);
        const sycl::usm::alloc dk = rb_ptr_kind(dst);
        if (sk != sycl::usm::alloc::unknown && dk != sycl::usm::alloc::device) {
            std::lock_guard<std::mutex> g(g_rb_mtx);
            if (g_rb_staging) {
                try {
                    rb_copy_kernel<laiath_readback_copy_kernel>(*g_queue, g_rb_staging, src, n).wait();
                    std::memcpy(dst, g_rb_staging, n);
                    return 0;
                } catch (const std::exception& e) {
                    report_copy_exception(e.what(), "d2h_eu", dst, src, n);
                    return -1;
                } catch (...) {
                    report_copy_exception(nullptr, "d2h_eu", dst, src, n);
                    return -1;
                }
            }
        }
    }
    try {
        g_queue->memcpy(dst, src, static_cast<size_t>(bytes)).wait();
        return 0;
    } catch (const std::exception& e) {
        report_copy_exception(e.what(), "d2h", dst, src, static_cast<size_t>(bytes));
        return -1;
    } catch (...) {
        report_copy_exception(nullptr, "d2h", dst, src, static_cast<size_t>(bytes));
        return -1;
    }
}

// Device-to-device copy. Use this when BOTH src and dst are GPU
// pointers (e.g. paged-KV COW copying tail tokens between BlockPool
// slots in the same SharedKvBacking). Misusing memcpy_h2d for d2d
// pairs triggers UR_RESULT_ERROR_DEVICE_LOST on integrated GPUs.
extern "C" LAIATH_API
int laiath_gpu_memcpy_d2d(void* dst, const void* src, long long bytes) {
    if (LaiathExecCtx* c = cur_ctx()) return ctx_memcpy_d2d(c, dst, src, bytes);
    if (!g_queue) return -1;
    const size_t n = bytes > 0 ? static_cast<size_t>(bytes) : 0;
    // WP-R +midtoken (DA-19): a small copy between device / shared USM runs as one copy kernel
    // on g_queue (event wait, no staging), so a mid-token blocking D2D (MTP verify want_hidden
    // stash) never puts a waiting command on the copy engine.
    if (g_rb_eu && n > 0 && n <= READBACK_EU_MAX_BYTES) {
        const sycl::usm::alloc sk = rb_ptr_kind(src);
        const sycl::usm::alloc dk = rb_ptr_kind(dst);
        const bool s_ok = sk == sycl::usm::alloc::device || sk == sycl::usm::alloc::shared;
        const bool d_ok = dk == sycl::usm::alloc::device || dk == sycl::usm::alloc::shared;
        if (s_ok && d_ok) {
            try {
                rb_copy_kernel<laiath_d2d_copy_kernel>(*g_queue, dst, src, n).wait();
                return 0;
            } catch (const std::exception& e) {
                report_copy_exception(e.what(), "d2d_eu", dst, src, n);
                return -1;
            } catch (...) {
                report_copy_exception(nullptr, "d2d_eu", dst, src, n);
                return -1;
            }
        }
    }
    try {
        g_queue->memcpy(dst, src, static_cast<size_t>(bytes)).wait();
        return 0;
    } catch (const std::exception& e) {
        report_copy_exception(e.what(), "d2d", dst, src, static_cast<size_t>(bytes));
        return -1;
    } catch (...) {
        report_copy_exception(nullptr, "d2d", dst, src, static_cast<size_t>(bytes));
        return -1;
    }
}


// ---------------------------------------------------------------------------
// Forward-boundary marker kernels (perf-visibility #606, gap G2 device half).
//
// The HOST kernel trace already carries a per-event `fwd` ForwardType tag, but
// the DEVICE unitrace timeline has NO forward boundaries — every kernel looks
// like one undifferentiated stream, so per-forward-type device-time attribution
// is impossible. Fix: emit a ~1µs no-op marker kernel on the SAME in-order
// queue the forward's real kernels use, at each forward boundary. Its uniquely
// named (stable demangled) kernel type shows up in the unitrace device timeline
// as a near-zero-width label the triage greps to segment device kernels per
// forward type, pairing device markers with host `fwd` tags BY ORDER (both the
// host and device traces observe the same sequence of forward boundaries).
//
// Naming: SYCL kernel names are fixed at compile time (derived from the kernel
// functor TYPE), so we cannot encode the runtime (batch,m) key in the name.
// Instead we provide a SMALL FIXED SET of distinctly-named functor types, one
// per forward TYPE. Each yields a stable demangled name like
// `LaiathFwdMarker_decode` in the unitrace device timeline. The runtime
// (batch,m) detail stays on the host `fwd` tag and is recovered by order.
//
// Cost: a 1-work-item `single_task` that increments one int in a tiny lazily-
// allocated device counter. Fire-and-forget (NO wait()) so it never blocks the
// host or shows up as a sync. The dispatch is gated in the Rust safe wrapper
// (mirrors trace::enabled() / LAIATH_FWD_MARKERS), so it is ZERO cost in
// production. Excluded from any roofline — it is pure trace scaffolding.
// ---------------------------------------------------------------------------

// Named kernel functor types — the type name is what unitrace demangles and the
// triage greps. One per forward TYPE. The body is identical (a single counter
// bump); only the type identity matters for the device-timeline label.
template <int Kind>
struct LaiathFwdMarkerTag;
template <> struct LaiathFwdMarkerTag<0> { static constexpr const char* name = "prefill_with_cache"; };
template <> struct LaiathFwdMarkerTag<1> { static constexpr const char* name = "chunk_prefill"; };
template <> struct LaiathFwdMarkerTag<2> { static constexpr const char* name = "mtp_prefill"; };
template <> struct LaiathFwdMarkerTag<3> { static constexpr const char* name = "mtp_verify"; };
template <> struct LaiathFwdMarkerTag<4> { static constexpr const char* name = "decode"; };
template <> struct LaiathFwdMarkerTag<5> { static constexpr const char* name = "mtp_draft"; };

// Distinct named functors → distinct demangled kernel names in unitrace.
struct LaiathFwdMarker_prefill_with_cache { int* c; void operator()() const { c[0] += 1; } };
struct LaiathFwdMarker_chunk_prefill      { int* c; void operator()() const { c[0] += 1; } };
struct LaiathFwdMarker_mtp_prefill        { int* c; void operator()() const { c[0] += 1; } };
struct LaiathFwdMarker_mtp_verify         { int* c; void operator()() const { c[0] += 1; } };
struct LaiathFwdMarker_decode             { int* c; void operator()() const { c[0] += 1; } };
struct LaiathFwdMarker_mtp_draft          { int* c; void operator()() const { c[0] += 1; } };

// (Definition of g_fwd_marker_counter moved up near the pinned-arena statics so
// laiath_gpu_reset() can null it. Lazily allocated on first marker dispatch;
// one int is enough — the marker writes are unordered/benign, the value is
// never read for correctness, only the kernel's PRESENCE in the device trace
// matters.)

// Emit one no-op forward-boundary marker on the active in-order queue.
// `kind` selects the forward TYPE → its distinctly named functor:
//   0 = prefill_with_cache, 1 = chunk_prefill, 2 = mtp_prefill,
//   3 = mtp_verify, 4 = decode.
// Fire-and-forget: returns immediately after submit, NO wait(). Returns 0 on a
// successful submit, negative if the queue is uninitialized or `kind` is out of
// range. Safe to call only while tracing/markers are enabled (the Rust wrapper
// enforces that); the C side does no env check so the dispatch stays minimal.
extern "C" LAIATH_API
int laiath_fwd_marker(int kind) {
    LaiathExecCtx* ctx = cur_ctx();  // RT-55: bound context -> its queue and its own counter
    sycl::queue* qp = ctx ? ctx->q_compute : g_active_queue;
    if (!qp) return -1;
    if (kind < 0 || kind > 5) return -2;
    try {
        auto& q = *qp;
        int*& counter = ctx ? ctx->fwd_marker_counter : g_fwd_marker_counter;
        if (!counter) {
            counter = sycl::malloc_device<int>(1, q);
            if (!counter) return -3;
            q.memset(counter, 0, sizeof(int));
        }
        int* c = counter;
        switch (kind) {
            case 0: q.submit([&](sycl::handler& h){ h.single_task(LaiathFwdMarker_prefill_with_cache{c}); }); break;
            case 1: q.submit([&](sycl::handler& h){ h.single_task(LaiathFwdMarker_chunk_prefill{c});      }); break;
            case 2: q.submit([&](sycl::handler& h){ h.single_task(LaiathFwdMarker_mtp_prefill{c});        }); break;
            case 3: q.submit([&](sycl::handler& h){ h.single_task(LaiathFwdMarker_mtp_verify{c});         }); break;
            case 4: q.submit([&](sycl::handler& h){ h.single_task(LaiathFwdMarker_decode{c});             }); break;
            case 5: q.submit([&](sycl::handler& h){ h.single_task(LaiathFwdMarker_mtp_draft{c});          }); break;
        }
        return 0;
    } catch (...) {
        return -4;
    }
}

// ---------------------------------------------------------------------------
// Test-only: host-signalled Level Zero event bench (10-20 WP-Kb, plan §3.6, D15).
// Measures whether a kernel on the main in-order queue can wait on an event the
// HOST signals (zeEventHostSignal) instead of the host joining before submit.
//   host join : submit a tiny kernel, spin until its host-USM write is visible.
//   dev wait  : submit the same kernel behind depends_on(<L0 event via make_event>)
//               ahead of time, then zeEventHostSignal and spin until visible.
// Both latencies end at the same host observation, so they compare like for like.
// No engine wiring; Rust declares this entry inside tests/moe_null_skip_test.rs.
// ---------------------------------------------------------------------------
namespace hsze {
// ze_api.h v1.x: ZE_STRUCTURE_TYPE_EVENT_POOL_DESC = 0x10, _EVENT_DESC = 0x11;
// ZE_EVENT_POOL_FLAG_HOST_VISIBLE = 1; ZE_EVENT_SCOPE_FLAG_HOST = 4.
struct EventPoolDesc {
    uint32_t    stype;
    const void* pNext;
    uint32_t    flags;
    uint32_t    count;
};
struct EventDesc {
    uint32_t    stype;
    const void* pNext;
    uint32_t    index;
    uint32_t    signal;
    uint32_t    wait;
};
using PoolCreateFn  = int (*)(ze_context_handle_t, const EventPoolDesc*, uint32_t, ze_device_handle_t*, void**);
using PoolDestroyFn = int (*)(void*);
using EvCreateFn    = int (*)(void*, const EventDesc*, ze_event_handle_t*);
using EvFn          = int (*)(ze_event_handle_t);
}  // namespace hsze

struct LaiathHostSigResult {
    int32_t trips;            // device-wait round trips completed
    int32_t hang;             // 1 = a signalled wait was not observed within 2 s
    int32_t early;            // waiting kernel ran BEFORE the host signal (wait not honoured)
    int32_t interop_ok;       // 1 = L0 event pool/events + sycl::make_event were built
    double  dev_wait_us;      // mean host signal -> kernel write observed
    double  host_join_us;     // mean submit -> kernel write observed
    double  dev_wait_p50_us;
    double  host_join_p50_us;
    char    reason[64];       // why interop_ok == 0 / hang / early ("ok" otherwise)
};

namespace {
struct LaiathHostSigStore {
    uint32_t* f; uint32_t v;
    void operator()() const {
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                         sycl::access::address_space::global_space>(*f).store(v);
    }
};
inline uint32_t hs_load(const uint32_t* f) { return __atomic_load_n(f, __ATOMIC_ACQUIRE); }
// Spin until *f == v; false after 2 s.
inline bool hs_spin(const uint32_t* f, uint32_t v) {
    auto t0 = std::chrono::steady_clock::now();
    for (uint64_t n = 1;; ++n) {
        if (hs_load(f) == v) return true;
        if ((n & 1023) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(2)) return false;
    }
}
inline double hs_mean(const std::vector<double>& v) {
    double s = 0; for (double x : v) s += x; return v.empty() ? 0.0 : s / double(v.size());
}
inline double hs_p50(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}
}  // namespace

extern "C" LAIATH_API
int laiath_test_hostsig_bench(int trips, LaiathHostSigResult* out) {
    LAIATH_EXEC_CTX_GUARD("laiath_test_hostsig_bench");
    if (!out || trips <= 0) return -1;
    *out = LaiathHostSigResult{};
    auto set_reason = [&](const char* r) { std::snprintf(out->reason, sizeof(out->reason), "%s", r); };
    set_reason("ok");
    if (!g_active_queue) { set_reason("no_queue"); return -2; }
    auto& q = get_queue();
    if (q.get_backend() != sycl::backend::ext_oneapi_level_zero) { set_reason("not_level_zero"); return 0; }
    using clk = std::chrono::steady_clock;
    auto us = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::micro>(b - a).count();
    };
    auto pool_create  = reinterpret_cast<hsze::PoolCreateFn>(pfze::sym("zeEventPoolCreate"));
    auto pool_destroy = reinterpret_cast<hsze::PoolDestroyFn>(pfze::sym("zeEventPoolDestroy"));
    auto ev_create    = reinterpret_cast<hsze::EvCreateFn>(pfze::sym("zeEventCreate"));
    auto ev_destroy   = reinterpret_cast<hsze::EvFn>(pfze::sym("zeEventDestroy"));
    auto ev_signal    = reinterpret_cast<hsze::EvFn>(pfze::sym("zeEventHostSignal"));
    auto ev_reset     = reinterpret_cast<hsze::EvFn>(pfze::sym("zeEventHostReset"));
    if (!pool_create || !pool_destroy || !ev_create || !ev_destroy || !ev_signal || !ev_reset) {
        set_reason("ze_loader_symbols_missing"); return 0;
    }
    constexpr uint32_t NE = 16;  // ring of events; one is reset NE trips after its use
    uint32_t* flag = nullptr;
    void* pool = nullptr;
    ze_event_handle_t ev[NE] = {};
    int rc = 0;
    try {
        auto zdev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
        auto zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
        hsze::EventPoolDesc pd{0x10, nullptr, 1u, NE};
        int zr = pool_create(zctx, &pd, 1, &zdev, &pool);
        if (zr != 0 || !pool) { std::snprintf(out->reason, sizeof(out->reason), "zeEventPoolCreate_0x%x", zr); return 0; }
        for (uint32_t i = 0; i < NE; ++i) {
            hsze::EventDesc ed{0x11, nullptr, i, 4u, 4u};
            zr = ev_create(pool, &ed, &ev[i]);
            if (zr != 0 || !ev[i]) {
                std::snprintf(out->reason, sizeof(out->reason), "zeEventCreate_0x%x", zr);
                for (uint32_t j = 0; j < i; ++j) ev_destroy(ev[j]);
                pool_destroy(pool);
                return 0;
            }
        }
        flag = sycl::malloc_host<uint32_t>(1, q);
        if (!flag) { set_reason("malloc_host_failed"); rc = -3; throw 0; }
        __atomic_store_n(flag, 0u, __ATOMIC_RELEASE);
        uint32_t tag = 0;
        const int warm = 200;
        std::vector<double> join, dev;
        join.reserve(trips); dev.reserve(trips);
        // host join
        for (int i = 0; i < warm + trips; ++i) {
            const uint32_t v = ++tag;
            auto t0 = clk::now();
            q.submit([&](sycl::handler& h) { h.single_task(LaiathHostSigStore{flag, v}); });
            if (!hs_spin(flag, v)) { out->hang = 1; set_reason("host_join_timeout"); break; }
            if (i >= warm) join.push_back(us(t0, clk::now()));
        }
        q.wait();
        out->interop_ok = 1;
        // device wait on a host-signalled event
        for (int i = 0; i < warm + trips && !out->hang; ++i) {
            const uint32_t v = ++tag;
            ze_event_handle_t e = ev[uint32_t(i) % NE];
            ev_reset(e);  // its previous waiter (if any) completed NE trips ago
            sycl::event se = sycl::make_event<sycl::backend::ext_oneapi_level_zero>(
                {e, sycl::ext::oneapi::level_zero::ownership::keep}, q.get_context());
            q.submit([&](sycl::handler& h) { h.depends_on(se); h.single_task(LaiathHostSigStore{flag, v}); });
            if ((i & 15) == 0) {  // give an un-honoured wait time to show itself
                auto td = clk::now();
                while (us(td, clk::now()) < 100.0) {}
            }
            if (hs_load(flag) == v) { out->early++; }
            auto t0 = clk::now();
            ev_signal(e);
            if (!hs_spin(flag, v)) { out->hang = 1; set_reason("dev_wait_timeout"); break; }
            if (i >= warm) { dev.push_back(us(t0, clk::now())); out->trips++; }
        }
        if (!out->hang) q.wait();
        if (out->early && !out->hang) set_reason("wait_not_honoured");
        out->host_join_us = hs_mean(join);
        out->dev_wait_us = hs_mean(dev);
        out->host_join_p50_us = hs_p50(join);
        out->dev_wait_p50_us = hs_p50(dev);
    } catch (const sycl::exception& e) {
        std::snprintf(out->reason, sizeof(out->reason), "sycl:%s", e.what());
        out->interop_ok = 0;
    } catch (...) {
        if (rc == 0) set_reason("exception");
    }
    if (flag && !out->hang) sycl::free(flag, q);
    if (!out->hang) {
        for (uint32_t i = 0; i < NE; ++i) if (ev[i]) ev_destroy(ev[i]);
        if (pool) pool_destroy(pool);
    }
    return rc;
}

// KD2b (S9): named per-context device scratch, see exec_ctx.h. Owner thread only (no lock).
void* laiath_ctx_scratch(const char* key, size_t bytes, bool* fresh) {
    LaiathExecCtx* c = laiath_exec_tls_ctx;
    if (!c) {
        std::fprintf(stderr, "[LAIATH] FATAL: laiath_ctx_scratch(%s) called with no multi-card context bound\n", key);
        std::fflush(stderr);
        std::abort();
    }
    if (fresh) *fresh = false;
    LaiathExecCtx::Scratch& s = c->scratch[key];
    if (bytes <= s.bytes && s.p) return s.p;
    if (s.p) {
        c->q_compute->wait();  // a kernel already submitted may still read the old buffer
        sycl::free(s.p, *c->ctx);
        s.p = nullptr;
        s.bytes = 0;
    }
    s.p = sycl::malloc_device(bytes ? bytes : 1, c->dev, *c->ctx);
    if (!s.p) {
        std::fprintf(stderr, "[LAIATH] laiath_ctx_scratch(%s, %zu) allocation failed on l0=%d\n", key, bytes, c->dev_id);
        return nullptr;
    }
    s.bytes = bytes;
    if (fresh) *fresh = true;
    return s.p;
}

// laiath_exec_ctx_release, after the context's queue drain and before its queue is deleted: frees the
// per-context resources and any USM still owned by the context. The freed pointers stay in the process set
// g_mc_ptrs (FIX3), so a later laiath_gpu_free of such a pointer on an unbound thread is skipped, also once
// laiath_gpu_init has built g_queue (without the set that free would run again with the single-card context).
void laiath_internal_exec_ctx_release(LaiathExecCtx* c) {
    if (!c || !c->ctx) return;
    const sycl::context& sc = *c->ctx;
    c->pending_copy_events.clear();
    // KD2b: kernel-TU per-context state first (reverse creation order), then the named scratch.
    while (!c->ext.empty()) {
        LaiathExecCtx::Ext e = c->ext.back();
        c->ext.pop_back();
        e.destroy(c, e.p);
    }
    auto drop = [&](void* p) {
        if (p) {
            try { sycl::free(p, sc); } catch (...) {}
        }
    };
    for (auto& kv : c->scratch) drop(kv.second.p);
    c->scratch.clear();
    drop(c->rb_staging);
    c->rb_staging = nullptr;
    c->rb_route = -1;
    drop(c->h2d_pinned);
    c->h2d_pinned = nullptr;
    c->h2d_pinned_bytes = 0;
    drop(c->fwd_marker_counter);
    c->fwd_marker_counter = nullptr;
    for (auto& kv : c->allocs) drop(kv.first);  // K7: bound pointers were never in g_usm_tracker
    c->allocs.clear();
    c->alloc_bytes = 0;
}

// BEGIN laiath_exec_ctx C API
// Generic execution context (plan 18.4 K4, KDLL-1b2). SYCL objects cross the C boundary as `void*` (one SYCL
// runtime per process; precedent laiath_get_active_queue_ptr). A context is created from a caller's in-order
// sycl::queue (context / device default to the queue's own, and must equal them when given); it holds handle copies
// of the three, so the caller keeps ownership of its objects. Single-card behaviour is unchanged: nothing here runs
// unless a caller creates and binds a context.

// Level Zero GPU index of d in the laiath_gpu_device_count order, -1 when not found (diagnostic id only).
static int exec_ctx_dev_id(const sycl::device& d) {
    int i = 0;
    for (const auto& g : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        if (g.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        if (g == d) return i;
        ++i;
    }
    return -1;
}

extern "C" LAIATH_API
void* laiath_exec_ctx_create(void* queue, void* context, void* device) {
    if (!queue) return nullptr;
    try {
        const sycl::queue& q = *static_cast<sycl::queue*>(queue);
        const sycl::context qc = q.get_context();
        const sycl::device qd = q.get_device();
        if ((context && *static_cast<sycl::context*>(context) != qc) || (device && *static_cast<sycl::device*>(device) != qd)) {
            std::fprintf(stderr, "[LAIATH] laiath_exec_ctx_create: context / device differ from the queue's own\n");
            return nullptr;
        }
        if (!q.is_in_order()) {
            std::fprintf(stderr, "[LAIATH] laiath_exec_ctx_create: the compute queue must be in-order\n");
            return nullptr;
        }
        auto* c = new LaiathExecCtx();
        c->ctx = new sycl::context(qc);
        c->dev = qd;
        c->q_compute = new sycl::queue(q);
        c->dev_id = exec_ctx_dev_id(qd);
        return c;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] laiath_exec_ctx_create: %s\n", e.what());
        return nullptr;
    }
}

// Binds ctx to the calling thread (null unbinds); every routed gpu_runtime.cpp entry point then uses it.
extern "C" LAIATH_API
int laiath_exec_ctx_bind(void* ctx) {
    laiath_exec_tls_ctx = static_cast<LaiathExecCtx*>(ctx);
    return 0;
}

extern "C" LAIATH_API
void* laiath_exec_ctx_bound(void) {
    return laiath_exec_tls_ctx;
}

// The context's compute queue (sycl::queue*), null for a null ctx.
extern "C" LAIATH_API
void* laiath_exec_ctx_queue(void* ctx) {
    auto* c = static_cast<LaiathExecCtx*>(ctx);
    return c ? static_cast<void*>(c->q_compute) : nullptr;
}

// Anchor the context's pending async copies on its queue (RT-46); a queue user outside get_queue() calls it before
// submitting. 0 ok, -1 null ctx.
extern "C" LAIATH_API
int laiath_exec_ctx_flush_pending(void* ctx) {
    auto* c = static_cast<LaiathExecCtx*>(ctx);
    if (!c) return -1;
    laiath_internal_exec_flush_pending(c);
    return 0;
}

// Count of the context's unflushed async-copy events (RT-46 diagnostics), -1 for a null ctx.
extern "C" LAIATH_API
int laiath_exec_ctx_pending_copies(void* ctx) {
    auto* c = static_cast<LaiathExecCtx*>(ctx);
    return c ? static_cast<int>(c->pending_copy_events.size()) : -1;
}

// laiath_ctx_scratch for C callers: the bound context's named device scratch; *fresh (when non-null) = 1 when the
// buffer was just allocated, else 0. Aborts when no context is bound.
extern "C" LAIATH_API
void* laiath_exec_ctx_scratch(const char* key, size_t bytes, int* fresh) {
    bool f = false;
    void* p = laiath_ctx_scratch(key, bytes, &f);
    if (fresh) *fresh = f ? 1 : 0;
    return p;
}

// K7: live device USM bytes allocated through the gpu_runtime entry points under ctx (never in g_usm_tracker);
// -1 for a null ctx.
extern "C" LAIATH_API
int64_t laiath_exec_ctx_alloc_bytes(void* ctx) {
    auto* c = static_cast<LaiathExecCtx*>(ctx);
    return c ? c->alloc_bytes : -1;
}

// Unbinds ctx from the calling thread when bound there, drains its queue, frees every per-context resource and
// USM pointer it still owns (laiath_internal_exec_ctx_release) and its handle copies. The caller's own queue /
// context / device objects stay valid.
extern "C" LAIATH_API
void laiath_exec_ctx_release(void* ctx) {
    auto* c = static_cast<LaiathExecCtx*>(ctx);
    if (!c) return;
    if (laiath_exec_tls_ctx == c) laiath_exec_tls_ctx = nullptr;
    try { c->q_compute->wait(); } catch (...) {}
    laiath_internal_exec_ctx_release(c);
    delete c->q_compute;
    delete c->ctx;
    delete c;
}
// END laiath_exec_ctx C API

// ---------------------------------------------------------------------------
// q4m_dec G3 segment stamps (`LAIATH_G_TS=1`, diagnostic only). The SYCL profiling tag was tried first and slowed
// the round ~2x (16 -> 27-30 ms), so it is gone. Instead `laiath_g_ts_tag(slot)` launches a 1-work-group kernel
// that writes the GPU cycle counter (sycl_ext_oneapi_clock, sub_group scope; device scope is unsupported on Xe2,
// see hw-profile-and-asm-analysis/resident-kernel-timing-methods.md sec 3) to ring[slot]. A stamp is an ordinary
// in-order kernel (~1 us device, one launch on the host), so it lands in the stream like any other kernel.
// `laiath_g_ts_collect(dst, n)` syncs and copies ring[0..n) to the host.
// ---------------------------------------------------------------------------
#include <sycl/ext/oneapi/experimental/clock.hpp>
static uint64_t* g_ts_ring = nullptr;
static constexpr int kTsRing = 1 << 16;
extern "C" LAIATH_API int laiath_g_ts_tag(int slot) {
    try {
        sycl::queue& q = get_queue();
        if (!g_ts_ring) {
            g_ts_ring = sycl::malloc_device<uint64_t>(kTsRing, q);
            if (!g_ts_ring) return -1;
            q.memset(g_ts_ring, 0, kTsRing * sizeof(uint64_t)).wait();
        }
        if (slot < 0 || slot >= kTsRing) return -3;
        uint64_t* r = g_ts_ring;
        q.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) {
            uint64_t c = sycl::ext::oneapi::experimental::clock<sycl::ext::oneapi::experimental::clock_scope::sub_group>();
            if (it.get_local_id(0) == 0) r[slot] = c;
        });
        return 0;
    } catch (...) { return -2; }
}
extern "C" LAIATH_API int laiath_g_ts_collect(uint64_t* dst, int n) {
    try {
        if (!g_ts_ring || n <= 0 || n > kTsRing) return -1;
        sycl::queue& q = get_queue();
        q.memcpy(dst, g_ts_ring, (size_t)n * sizeof(uint64_t)).wait();
        return n;
    } catch (...) { return -2; }
}
