// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Prefill-GEMM quant dispatch (M > 64 path).
//
// Exposes five FFIs, one per quant format: Q4_0, Q4_K, Q5_K, Q6_K, Q8_0.
// Each FFI performs:
//   1. dequant / nibble-shuffle from SOA → shared 16 MB device scratch (bf16
//      or s8 or u4, depending on format).
//   2. oneDNN matmul:
//        Q4_0: bf16 × u4 (K-grouped fp16 scale + shared u8 zp=8)
//        Q4_K / Q5_K / Q6_K: dequant → bf16, then bf16 × bf16
//        Q8_0: zero-copy s8 + K-grouped fp16 scale → bf16 × s8
//   3. Returns 0 on success.
//
// Shared 16 MB device scratch: sized to hold one full 2048×2048 bf16 weight
// (8 MB) plus slack. Reused across every call — no per-tensor persistence.
//
// Contract: caller is responsible for M > 64. Caller passes SOA views that
// live for the life of the call. Framework-side dispatch branches in
// forward_util.rs's `quant_matvec_batched_soa_kq`.
//
// oneDNN primitive cache: keyed on (format, M, K, N). Prefill M is bounded
// by session length so cache stays small.
//
// Verified correctness + perf in tests_ult/prefill_gemm/ult_dense_prefill.cpp.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#include "onednn_dims.h"
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <unordered_map>
#include "ffi.h"
#include "exec_ctx.h"

namespace esimd_ns = sycl::ext::intel::esimd;
using fp16 = sycl::half;
using bf16 = sycl::ext::oneapi::bfloat16;

extern sycl::queue& get_queue();

static constexpr int QK4_0 = 32;
static constexpr int QK8_0 = 32;
static constexpr int QK_K  = 256;

// ─── Shared scratch ───────────────────────────────────────────────────────────
// Multi-card (KD2b, S5 / S9): every piece of process state of this file lives in four small structs, one instance
// each for the single-card path (no context bound: exactly the old statics) and one copy per bound LaiathExecCtx
// (laiath_exec_ext, created on that card's thread at first use, released with the context while its queue is alive).
// The C-DET switch g_pgq_det_force stays process-wide (both cards build the same primitives).
struct PgqScratchState {
    uint8_t* scratch = nullptr;
    size_t scratch_bytes = 0;
    std::mutex mtx;
    uint8_t* dnnl_scratch = nullptr;
    size_t dnnl_scratch_bytes = 0;
    void mc_release(LaiathExecCtx* c) {
        if (scratch) sycl::free(scratch, *c->ctx);
        if (dnnl_scratch) sycl::free(dnnl_scratch, *c->ctx);
        scratch = dnnl_scratch = nullptr;
        scratch_bytes = dnnl_scratch_bytes = 0;
    }
};
static PgqScratchState g_pgq_scratch_single;
static inline PgqScratchState& pgq_scr() {
    LaiathExecCtx* c = laiath_exec_tls_ctx;
    return c ? laiath_exec_ext<PgqScratchState>(c, &g_pgq_scratch_single) : g_pgq_scratch_single;
}
static constexpr size_t kPgqDefaultBytes = 16 * 1024 * 1024;  // 16 MB
// Arena generation: bumped on EVERY pgq_scratch_locked() call (each arena user
// takes its pointer through it before writing) and on context teardown. A caller
// that staged into the arena and reads the generation right after can later prove
// that nobody else touched the arena since (laiath_pgq_staging_generation; the
// LGRF PTQ1_0 GEMM uses it to reuse its bf16 X stage, flag bit0 of _ex).
static std::atomic<uint64_t> g_pgq_gen{1};

// Grow-only staging arena. The grow path frees the old block and mallocs a
// bigger one — fine at startup, but FATAL mid-prefill once the USM heap is
// fragmented by the shrunk bf16 donors: the free-then-bigger-malloc can fail to
// find a contiguous block (UR_RESULT_ERROR_OUT_OF_RESOURCES) even with ~900 MB
// free. laiath_pgq_scratch_reserve() pre-grows this ONCE at engine init to the
// max chunk-4096 need so no realloc ever happens during prefill.
//
// Must be called with g_pgq_mtx held.
static uint8_t* pgq_scratch_locked(sycl::queue& q, size_t need) {
    g_pgq_gen.fetch_add(1, std::memory_order_acq_rel);
    if (need > pgq_scr().scratch_bytes) {
        if (pgq_scr().scratch) sycl::free(pgq_scr().scratch, q);
        size_t alloc = std::max(kPgqDefaultBytes, need);
        pgq_scr().scratch = sycl::malloc_device<uint8_t>(alloc, q);
        pgq_scr().scratch_bytes = alloc;
        if (!pgq_scr().scratch) { std::fprintf(stderr, "[LAIATH] pgq scratch alloc failed (%zu)\n", alloc); return nullptr; }
    }
    return pgq_scr().scratch;
}

static uint8_t* pgq_scratch(sycl::queue& q, size_t need) {
    std::lock_guard<std::mutex> g(pgq_scr().mtx);
    return pgq_scratch_locked(q, need);
}

// ─── oneDNN user scratchpad arena (FIX 2) ─────────────────────────────────────
// Separate from g_pgq_scratch (the dequant-staging arena) because a single FFI
// call uses BOTH simultaneously: staging holds the dequant'd input/scales while
// oneDNN runs the matmul. This arena is also grow-only + pre-reserved so oneDNN
// (scratchpad_mode::user) reuses our contiguous block instead of malloc'ing
// internal scratch on the fragmented heap.
// (Held in PgqScratchState::dnnl_scratch / dnnl_scratch_bytes above.)

// Must be called with g_pgq_mtx held.
static uint8_t* pgq_dnnl_scratch_locked(sycl::queue& q, size_t need) {
    if (need == 0) return pgq_scr().dnnl_scratch; // primitive needs no scratchpad
    if (need > pgq_scr().dnnl_scratch_bytes) {
        if (pgq_scr().dnnl_scratch) sycl::free(pgq_scr().dnnl_scratch, q);
        pgq_scr().dnnl_scratch = sycl::malloc_device<uint8_t>(need, q);
        pgq_scr().dnnl_scratch_bytes = need;
        if (!pgq_scr().dnnl_scratch) { std::fprintf(stderr, "[LAIATH] pgq dnnl-scratch alloc failed (%zu)\n", need); return nullptr; }
    }
    return pgq_scr().dnnl_scratch;
}

// Forward decl: builds a DNNL_ARG_SCRATCHPAD memory from the reserved arena for
// a dense-prefill entry (returns true + fills `out` if the entry needs one).
// Defined after PgqEntry; declared here so the FFI bodies can call it.
struct PgqEntry;
static bool pgq_add_scratchpad(struct PgqEntry* e, sycl::queue& q,
                               laiath_dnnl::ExecArgs& args);

// Forward decl: drops the lazy scale-transpose cache (defined further below,
// after transpose_scale_nk_to_kn); declared here so
// pgq_teardown_stale_context can call it.
static void pgq_scale_cache_clear();

// ─── oneDNN engine/stream singletons (reuses LAIATH-wide queue) ──────────────
// (engine / stream / built queue / built context / zp / their mutex: PgqEngState below.)
// Identity of the queue AND context the cached oneDNN state was built against.
// laiath_gpu_shutdown() deletes the active sycl::queue and laiath_gpu_init()
// builds a brand-new one within the same process. On this UMA iGPU the two
// queues SHARE the platform-default sycl::context (so get_context() is stable
// across the re-init), but each is a distinct sycl::queue with its own native
// handle. The oneDNN stream wraps a specific QUEUE, so it is the piece that
// goes stale on re-init — we therefore key the rebuild on queue identity, not
// context identity. (An earlier context-only check missed the rebuild exactly
// because the context does NOT change here.) g_pgq_built_ctx is still tracked
// so that, in the less-common case where the context DOES change, we also drop
// the engine / primitive cache / USM arenas that are tied to it.
// zp: shared weight zero-point (=8) for the u4/Q4_0 matmul paths. Allocated on the
// CURRENT context alongside the engine so it never dangles into an old one.
struct PgqEngState {
    dnnl::engine*  eng = nullptr;
    dnnl::stream*  str = nullptr;
    sycl::queue*   built_q = nullptr;
    sycl::context* built_ctx = nullptr;
    uint8_t*       zp = nullptr;
    std::mutex     mtx;
    void mc_release(LaiathExecCtx* c) {
        delete str; str = nullptr;
        delete eng; eng = nullptr;
        delete built_q; built_q = nullptr;
        delete built_ctx; built_ctx = nullptr;
        if (zp) sycl::free(zp, *c->ctx);
        zp = nullptr;
    }
};
static PgqEngState g_pgq_eng_single;
static inline PgqEngState& pgq_eng() {
    LaiathExecCtx* c = laiath_exec_tls_ctx;
    return c ? laiath_exec_ext<PgqEngState>(c, &g_pgq_eng_single) : g_pgq_eng_single;
}

// Forward decl: drops all state tied to the OLD (post-re-init) GPU context.
// Defined below, once g_pgq_cache / g_pgq_cache_mtx are in scope.
static void pgq_teardown_stale_context();

// LAIATH_PGQ_GRAIN (A/B, prefill): replace a caller grain > 0 by a larger tile.
static int pgq_grain_override(int grain) {
    static const int g = [] { const char* e = laiath_diag_getenv("LAIATH_PGQ_GRAIN"); return e ? std::atoi(e) : 0; }();
    return (grain > 0 && g > 0) ? g : grain;
}

static int pgq_ensure_onednn() {
    std::lock_guard<std::mutex> g(pgq_eng().mtx);
    sycl::queue& q = get_queue();
    // Fast path: engine + stream already built against the CURRENT queue.
    // sycl::queue::operator== compares the underlying native queue, so a
    // recreated queue (post GPU re-init) compares unequal to our stored copy
    // even though it lives on the same shared context — which is exactly the
    // signal we need to rebuild the stale stream.
    if (pgq_eng().eng && pgq_eng().built_q && *pgq_eng().built_q == q) return 0;
    try {
        sycl::context cur_ctx = q.get_context();
        // Only tear down the context-tied state (engine, primitive cache, USM
        // arenas, zp) if the context actually changed. On the common re-init
        // path the context is stable, so we keep the engine/cache/arenas and
        // only rebuild the stream below — the minimal correct fix, and it
        // avoids leaking the (still-valid) 16 MB scratch on every re-init.
        const bool ctx_changed =
            (pgq_eng().eng == nullptr) || (pgq_eng().built_ctx == nullptr) ||
            (*pgq_eng().built_ctx != cur_ctx);
        if (ctx_changed && pgq_eng().eng) pgq_teardown_stale_context();
        if (!pgq_eng().eng) {
            pgq_eng().eng = new dnnl::engine(dnnl::sycl_interop::make_engine(q.get_device(), cur_ctx));
            pgq_eng().built_ctx = new sycl::context(cur_ctx);
            pgq_eng().zp = sycl::malloc_shared<uint8_t>(1, q);
            if (pgq_eng().zp) pgq_eng().zp[0] = 8;
        }
        // ALWAYS (re)build the stream against the current queue so matmuls run
        // on the same queue gpu.sync() waits on.
        delete pgq_eng().str;
        pgq_eng().str = new dnnl::stream(dnnl::sycl_interop::make_stream(*pgq_eng().eng, q));
        delete pgq_eng().built_q;
        pgq_eng().built_q = new sycl::queue(q);
    } catch (const dnnl::error& e) {
        std::fprintf(stderr, "[LAIATH] pgq oneDNN init failed: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] pgq oneDNN init std error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] pgq oneDNN init unknown foreign exception\n");
        return -1;
    }
    return 0;
}

// ─── Primitive cache ──────────────────────────────────────────────────────────
// Dense FMT (f32 output): used by the full-batch dense M>64 FFIs.
// MoE FMT (bf16 output):  used by the per-expert MoE FFIs — matches the
// surrounding bf16 scatter-add pipeline.
enum PgqFmt {
    PGQ_BF16_BF16 = 0,
    PGQ_BF16_U4_SZ = 1,
    PGQ_BF16_S8_SCALE = 2,
    // bf16-output variants for MoE (nt>64 per-expert).
    PGQ_MOE_BF16_BF16 = 3,
    PGQ_MOE_BF16_U4_SZ = 4,
    PGQ_MOE_BF16_S8_SCALE = 5,
    // Dense bf16-OUTPUT variants for the GDN prefill projection donor-bf16
    // path. Structurally identical to the dense f32-out formats (same dense
    // src/wei mds, no MoE batching) — ONLY the dst dtype is bf16. Kept as
    // separate enums (not reusing the PGQ_MOE_* formats) so the dense GDN
    // bf16out calls never collide on the shared {fmt,M,K,N,GS} primitive
    // cache key with the MoE per-expert path (whose (nt,K,N) triples could
    // coincide), which produced 30–430% divergence at M>64.
    PGQ_BF16_BF16_OUT = 6,
    PGQ_BF16_S8_SCALE_OUT = 7,
    // PTQ1_0 prefill (K2): same descriptors as PGQ_BF16_S8_SCALE but the
    // deterministic attribute is ALWAYS set and a refusal is never retried
    // without it (build fails -> nullptr -> caller returns -3).
    PGQ_BF16_S8_SCALE_DET = 8,
};
struct PgqKey {
    int fmt, M, K, N, GS;
    bool det_req;  // fixed-grain call: deterministic kernel forced (see pgq_get_or_build)
    bool operator==(const PgqKey& o) const {
        return fmt==o.fmt && M==o.M && K==o.K && N==o.N && GS==o.GS && det_req==o.det_req;
    }
};
struct PgqKeyHash {
    size_t operator()(const PgqKey& k) const {
        size_t h = (size_t)k.fmt * 0x9e3779b97f4a7c15ULL;
        h ^= (size_t)k.M + 0x9e3779b9ULL + (h<<6) + (h>>2);
        h ^= (size_t)k.K + 0x9e3779b9ULL + (h<<6) + (h>>2);
        h ^= (size_t)k.N + 0x9e3779b9ULL + (h<<6) + (h>>2);
        h ^= (size_t)k.GS + 0x9e3779b9ULL + (h<<6) + (h>>2);
        h ^= (size_t)k.det_req;
        return h;
    }
};
struct PgqEntry {
    std::unique_ptr<dnnl::matmul::primitive_desc> pd;
    std::unique_ptr<dnnl::matmul> prim;
    dnnl::memory::desc src_md, wei_md, dst_md, sc_md, zp_md, scratchpad_md;
    bool has_scale = false, has_zp = false;
    size_t scratchpad_bytes = 0;       // FIX 2: oneDNN user-scratchpad size
    // Round 4 (kernel/gemma4-prefill-scale-cache): cached sycl-interop memory
    // wrappers so the DENSE prefill path skips per-call make_memory. Built once
    // on the first execute for this entry; every later call only swaps the bound
    // USM pointer via set_data_handle (host-side pointer store, no GPU-side
    // re-registration for USM) — same pattern as onednn_ops.cpp. NOT used by the
    // MoE per-expert FFIs (they may run concurrently across experts; a shared
    // cached memory object would race on set_data_handle).
    dnnl::memory src_mem, wei_mem, dst_mem, sc_mem, zp_mem, sp_mem;
    bool mems_built = false, sp_built = false;
};
// RT-6: the primitive cache is keyed by shape only, so it is per context (a primitive is tied to its card's
// engine). Created after PgqEngState on every path (pgq_ensure_onednn precedes pgq_get_or_build), so a context
// releases it before the engine.
struct PgqCacheState {
    std::unordered_map<PgqKey, std::unique_ptr<PgqEntry>, PgqKeyHash> cache;
    std::mutex mtx;
    void mc_release(LaiathExecCtx*) { cache.clear(); }
};
static PgqCacheState g_pgq_cache_single;
static inline PgqCacheState& pgq_cache() {
    LaiathExecCtx* c = laiath_exec_tls_ctx;
    return c ? laiath_exec_ext<PgqCacheState>(c, &g_pgq_cache_single) : g_pgq_cache_single;
}

// Drop all state tied to the OLD GPU context after a shutdown+re-init (see
// pgq_ensure_onednn). Must be called with g_pgq_eng_mtx held.
//
// We do NOT sycl::free the scratch arenas or the zp here: their queue was
// already destroyed by laiath_gpu_shutdown(), so there is no valid queue on the
// old context to free them through. Instead we release the last references we
// hold to the old context (the cached primitives, the engine, and our context
// copy); once those are gone the SYCL runtime tears the old context down and
// reclaims its USM. We only null our now-dangling handles so the next
// pgq_ensure_onednn re-allocates everything on the new context.
static void pgq_teardown_stale_context() {
    // Primitives/primitive-descs reference the engine — destroy them first.
    { std::lock_guard<std::mutex> gc(pgq_cache().mtx); pgq_cache().cache.clear(); }
    delete pgq_eng().str;       pgq_eng().str = nullptr;   // stream refs the engine
    delete pgq_eng().eng;       pgq_eng().eng = nullptr;
    delete pgq_eng().built_ctx; pgq_eng().built_ctx = nullptr;
    {
        std::lock_guard<std::mutex> gm(pgq_scr().mtx);
        pgq_scr().scratch = nullptr;      pgq_scr().scratch_bytes = 0;
        g_pgq_gen.fetch_add(1, std::memory_order_acq_rel);
        pgq_scr().dnnl_scratch = nullptr; pgq_scr().dnnl_scratch_bytes = 0;
    }
    pgq_eng().zp = nullptr;  // re-allocated on the new context in pgq_ensure_onednn
    // Cached scale-transpose buffers live on the OLD context too (same reason
    // as g_pgq_scratch above) — just drop our handles, don't free through a
    // dead queue.
    pgq_scale_cache_clear();
}

// C-DET (task 12-11-multicard-2xb70-enable KD2): process-wide override of the
// deterministic dense-prefill switch, read by pgq_get_or_build before its env static. The multi-card runtime sets
// it once at start-up, before any prefill GEMM is built (like the env switch it is not in the primitive cache key,
// so a primitive built before the set keeps its attrs); the single-card path never calls the setter, so 0 leaves
// the env-only behaviour unchanged.
static std::atomic<int> g_pgq_det_force{0};

// Issue 301: the dense prefill primitives are deterministic BY DEFAULT (unset or empty env). Without it the
// large-K / small-N dense GEMMs (oneDNN split-K kernels sum with float atomics) differ bit-wise from run to run,
// so a qwen4moe prefill of > 64 rows was not run-to-run repeatable (logits apart by up to ~2.9 at n=4471).
// Measured cost on B70 (Qwen4-35B-A3B, n=608/2065/4471): none within noise. LAIATH_PREFILL_ONEDNN_DETERMINISTIC
// = "0" / "off" opts out (the old default kernels). The Rust reader (utils.rs prefill_onednn_deterministic, the
// f32-input fallback switch) keeps its explicit opt-in: unset is off there.
static bool pgq_env_det() {
    static const bool want = [] {
        const char* v = std::getenv("LAIATH_PREFILL_ONEDNN_DETERMINISTIC");
        return !(v && (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0));
    }();
    return want;
}

// The value the deterministic-path check uses (forced, else the env switch).
static bool pgq_want_det() {
    return g_pgq_det_force.load(std::memory_order_acquire) != 0 || pgq_env_det();
}

extern "C" LAIATH_API void laiath_set_prefill_onednn_deterministic(int on) {
    g_pgq_det_force.store(on ? 1 : 0, std::memory_order_release);
}

extern "C" LAIATH_API int laiath_get_prefill_onednn_deterministic(void) {
    return pgq_want_det() ? 1 : 0;
}

static PgqEntry* pgq_get_or_build(PgqFmt fmt, int M, int K, int N, int GS, bool det_req = false) {
    std::lock_guard<std::mutex> g(pgq_cache().mtx);
    PgqKey k{(int)fmt, M, K, N, GS, det_req};
    auto it = pgq_cache().cache.find(k);
    if (it != pgq_cache().cache.end()) return it->second.get();
    using namespace dnnl;
    auto bf16_dt = memory::data_type::bf16;
    auto s8_dt   = memory::data_type::s8;
    auto u4_dt   = memory::data_type::u4;
    auto f32_dt  = memory::data_type::f32;
    auto f16_dt  = memory::data_type::f16;
    auto u8_dt   = memory::data_type::u8;
    // The K-grouped scale formats divide K by GS below; laiath_pgq_prewarm passes
    // fmt/GS straight from the caller, so reject a non-positive group size here.
    const bool grouped_scale = (fmt == PGQ_BF16_U4_SZ || fmt == PGQ_MOE_BF16_U4_SZ ||
                                fmt == PGQ_BF16_S8_SCALE || fmt == PGQ_MOE_BF16_S8_SCALE ||
                                fmt == PGQ_BF16_S8_SCALE_OUT || fmt == PGQ_BF16_S8_SCALE_DET);
    if (grouped_scale && GS <= 0) {
        std::fprintf(stderr, "[LAIATH] pgq: invalid group size GS=%d for fmt=%d\n", GS, (int)fmt);
        return nullptr;
    }
    auto e = std::make_unique<PgqEntry>();
    e->src_md = laiath_dnnl::md({M, K}, bf16_dt, memory::format_tag::ab);
    // MoE variants keep output in bf16 so the downstream scatter-add
    // (bf16 → f32) kernel consumes the same layout the LGRF path produces.
    const bool out_bf16 = (fmt == PGQ_MOE_BF16_BF16 ||
                           fmt == PGQ_MOE_BF16_U4_SZ ||
                           fmt == PGQ_MOE_BF16_S8_SCALE ||
                           fmt == PGQ_BF16_BF16_OUT ||
                           fmt == PGQ_BF16_S8_SCALE_OUT);
    e->dst_md = laiath_dnnl::md({M, N}, out_bf16 ? bf16_dt : f32_dt, memory::format_tag::ab);
    primitive_attr attr;
    // fpmath_mode::strict forbids oneDNN from picking a lower-precision
    // implementation than the source dtype. For bf16×bf16 this keeps the
    // primitive on the highest-precision compute path available on BMG.
    // Fixes Q5_K MTP accept drift (97%→71%) seen with the default `any`
    // mode. apply_to_int=true so scaled paths (Q4_0 u4, Q8_0 s8) also
    // observe the strict setting for their dequant math.
    attr.set_fpmath_mode(fpmath_mode::strict, true);
    // FIX 2: user scratchpad mode. By default oneDNN uses LIBRARY mode, which
    // mallocs internal per-primitive scratch on the (fragmented) USM heap at
    // execute time — a second source of the OOM. user mode makes oneDNN draw
    // its scratch from a buffer WE provide (DNNL_ARG_SCRATCHPAD), which we serve
    // from a pre-reserved contiguous arena. Applied to the DENSE prefill formats
    // only (the OOMing path); MoE formats keep the default to avoid disturbing
    // the per-expert concurrency on a different pipeline.
    const bool dense_prefill = (fmt == PGQ_BF16_BF16 || fmt == PGQ_BF16_U4_SZ ||
                                fmt == PGQ_BF16_S8_SCALE || fmt == PGQ_BF16_BF16_OUT ||
                                fmt == PGQ_BF16_S8_SCALE_OUT ||
                                fmt == PGQ_BF16_S8_SCALE_DET);
    if (dense_prefill) attr.set_scratchpad_mode(scratchpad_mode::user);
    // Run-to-run determinism, on by default (issue 301; opt-out LAIATH_PREFILL_ONEDNN_DETERMINISTIC=0,
    // see pgq_env_det). Without it the large-K / small-N dense GEMMs (e.g. a 3584->1024 down
    // projection) differ bit-wise from run to run for M <= ~768. The switch is process-wide and read
    // once, so it is not in the primitive cache key (det_req below is). A refusal falls back to the
    // default attrs below (except fmt 8, see below). C-DET: laiath_set_prefill_onednn_deterministic
    // forces it (multi-card only).
    const bool want_det = pgq_want_det();
    // Fixed-grain calls (grain > 0, KD-16/KD-18: qwen4exp only) always ask for the
    // deterministic kernel: their row-invariance contract needs run-to-run stable
    // bits (oneDNN split-K kernels sum with float atomics in a launch-dependent
    // order). `det_req` is part of the cache key; grain == 0 follows want_det (default on).
    // fmt 8 (PTQ1_0) always asks for the deterministic kernel too.
    const bool det = dense_prefill && (want_det || det_req || fmt == PGQ_BF16_S8_SCALE_DET);
    if (det) attr.set_deterministic(true);
    if (fmt == PGQ_BF16_BF16 || fmt == PGQ_MOE_BF16_BF16 || fmt == PGQ_BF16_BF16_OUT) {
        e->wei_md = laiath_dnnl::md({K, N}, bf16_dt, memory::format_tag::ba);
    } else if (fmt == PGQ_BF16_U4_SZ || fmt == PGQ_MOE_BF16_U4_SZ) {
        e->wei_md = laiath_dnnl::md({K, N}, u4_dt, memory::format_tag::ba);
        e->sc_md = laiath_dnnl::md({K / GS, N}, f16_dt, memory::format_tag::ab);
        laiath_dnnl::set_scales(attr, DNNL_ARG_WEIGHTS, (1<<1)|(1<<0), {GS, 1}, f16_dt);
        e->has_scale = true;
        e->zp_md = laiath_dnnl::md({1}, u8_dt, memory::format_tag::a);
        laiath_dnnl::set_zero_points(attr, DNNL_ARG_WEIGHTS, 0, {}, u8_dt);
        e->has_zp = true;
    } else if (fmt == PGQ_BF16_S8_SCALE || fmt == PGQ_MOE_BF16_S8_SCALE
               || fmt == PGQ_BF16_S8_SCALE_OUT || fmt == PGQ_BF16_S8_SCALE_DET) {
        e->wei_md = laiath_dnnl::md({K, N}, s8_dt, memory::format_tag::ba);
        e->sc_md = laiath_dnnl::md({K / GS, N}, f16_dt, memory::format_tag::ab);
        laiath_dnnl::set_scales(attr, DNNL_ARG_WEIGHTS, (1<<1)|(1<<0), {GS, 1}, f16_dt);
        e->has_scale = true;
    }
    try {
        try {
            e->pd = std::make_unique<matmul::primitive_desc>(
                *pgq_eng().eng, e->src_md, e->wei_md, e->dst_md, attr);
        } catch (const dnnl::error& err) {
            // fmt 8 (PTQ1_0) must never fall back to the non-deterministic primitive.
            if (fmt == PGQ_BF16_S8_SCALE_DET || !det) throw;
            std::fprintf(stderr, "[LAIATH] pgq: no deterministic matmul for fmt=%d M=%d K=%d N=%d (%s); "
                         "using the default kernel\n", (int)fmt, M, K, N, err.what());
            e->pd = std::make_unique<matmul::primitive_desc>(
                *pgq_eng().eng, e->src_md, e->wei_md, e->dst_md, (attr.set_deterministic(false), attr));
        }
        e->prim = std::make_unique<matmul>(*e->pd);
        if (dense_prefill) {
            e->scratchpad_md = laiath_dnnl::scratchpad_desc(*e->pd);
            e->scratchpad_bytes = e->scratchpad_md.get_size();
        }
    } catch (const dnnl::error& err) {
        std::fprintf(stderr, "[LAIATH] pgq prim build failed: %s (fmt=%d M=%d K=%d N=%d GS=%d)\n",
                     err.what(), (int)fmt, M, K, N, GS);
        return nullptr;
    }
    auto* raw = e.get();
    pgq_cache().cache.emplace(k, std::move(e));
    return raw;
}

// M-bucketing prewarm (kernel/gemma4-prefill-scale-cache): forces
// construction (not execution) of the oneDNN primitive-desc/primitive cache
// entry for (fmt, M, K, N, GS), so a later real dense-GEMM dispatch at the
// same bucketed M is a cache hit instead of paying the primitive-descriptor
// rebuild cost. No weight/activation data is touched — only the memory
// descriptors (dtypes + dims) matter for primitive construction. Best-effort:
// returns nonzero on failure, never crashes; caller should log and continue.
extern "C" LAIATH_API
int laiath_pgq_prewarm(int fmt, int M, int K, int N, int GS) {
    if (pgq_ensure_onednn() != 0) return -10;
    try {
        auto* e = pgq_get_or_build(static_cast<PgqFmt>(fmt), M, K, N, GS);
        return e ? 0 : -2;
    } catch (const dnnl::error& err) {
        std::fprintf(stderr, "[LAIATH] pgq prewarm failed: %s (fmt=%d M=%d K=%d N=%d GS=%d)\n",
                     err.what(), fmt, M, K, N, GS);
        return -1;
    } catch (const std::exception& err) {
        std::fprintf(stderr, "[LAIATH] pgq prewarm failed: %s (fmt=%d M=%d K=%d N=%d GS=%d)\n",
                     err.what(), fmt, M, K, N, GS);
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] pgq prewarm unknown foreign exception\n");
        return -2;
    }
}

// FIX 2: serve the oneDNN user scratchpad from the pre-reserved arena and add
// the DNNL_ARG_SCRATCHPAD memory to the execute args. No-op for entries that
// were not built with user-mode (scratchpad_bytes==0). Grows the arena under
// g_pgq_mtx if (somehow) a primitive needs more than reserved — this still
// removes the per-execute internal malloc oneDNN would otherwise do.
static bool pgq_add_scratchpad(PgqEntry* e, sycl::queue& q,
                               laiath_dnnl::ExecArgs& args) {
    if (e->scratchpad_bytes == 0) return true; // library/no-scratch primitive
    uint8_t* sp;
    {
        std::lock_guard<std::mutex> g(pgq_scr().mtx);
        sp = pgq_dnnl_scratch_locked(q, e->scratchpad_bytes);
    }
    if (!sp) return false;
    args.add(DNNL_ARG_SCRATCHPAD,
             laiath_dnnl::usm_memory(e->scratchpad_md, *pgq_eng().eng, sp));
    return true;
}

// Round 4 (kernel/gemma4-prefill-scale-cache): bind the per-call USM pointers to
// the entry's CACHED dnnl::memory wrappers and execute — the dense-prefill
// dispatch fast path. On the FIRST call for a given PgqEntry the wrappers are
// constructed (make_memory ×4-6). Every later call only swaps the bound USM
// pointer with set_data_handle, a host-side pointer store with no GPU-side
// re-registration for USM memory, removing the 4-6 per-call make_memory
// constructions the dense path previously paid on every dispatch.
//
// This mirrors the long-standing onednn_ops.cpp cache pattern (cached memory +
// set_data_handle, no stream.wait). Correctness rests on ONE invariant the dense
// path ALREADY relies on: dense prefill GEMMs sharing a PgqEntry are issued
// serially on the single in-order queue. They MUST be, independently of this
// change, because the dequant'd/shuffled weight lives in the shared
// g_pgq_scratch buffer (bf16* d_wei = (bf16*)scratch) — two interleaved dense
// calls would clobber each other's weights regardless. oneDNN reads the USM
// pointer out of the memory object and bakes it into the enqueued SYCL command
// at execute() time, so a subsequent set_data_handle cannot perturb an
// already-submitted call. sc_ptr / zp_ptr are ignored for entries whose format
// has no scale / zero-point operand.
//
// NOT called by the MoE per-expert FFIs — those keep per-call make_memory
// because a PgqEntry (nt,K,N,GS) can be reused by concurrent experts and a
// shared cached memory object would race on set_data_handle.
static int pgq_bind_and_execute(PgqEntry* e, sycl::queue& q,
                                void* src_ptr, void* wei_ptr, void* dst_ptr,
                                void* sc_ptr, void* zp_ptr) {
    using namespace dnnl;
    // Every operand the entry's primitive reads must be bound to a real buffer:
    // g_pgq_zp is nullptr when its malloc_shared failed in pgq_ensure_onednn,
    // and a null scale/zero-point handle would make oneDNN read through null.
    if (!e || !e->prim || !src_ptr || !wei_ptr || !dst_ptr ||
        (e->has_scale && !sc_ptr) || (e->has_zp && !zp_ptr)) {
        return -3;
    }
    static const bool prof = laiath_diag_getenv("LAIATH_PROFILE_PGQ_BUILD") != nullptr;
    std::chrono::steady_clock::time_point t0, t1, t2;
    if (prof) t0 = std::chrono::steady_clock::now();

    if (!e->mems_built) {
        e->src_mem = laiath_dnnl::usm_memory(e->src_md, *pgq_eng().eng, src_ptr);
        e->wei_mem = laiath_dnnl::usm_memory(e->wei_md, *pgq_eng().eng, wei_ptr);
        e->dst_mem = laiath_dnnl::usm_memory(e->dst_md, *pgq_eng().eng, dst_ptr);
        if (e->has_scale) e->sc_mem = laiath_dnnl::usm_memory(e->sc_md, *pgq_eng().eng, sc_ptr);
        if (e->has_zp)    e->zp_mem = laiath_dnnl::usm_memory(e->zp_md, *pgq_eng().eng, zp_ptr);
        e->mems_built = true;
    } else {
        e->src_mem.set_data_handle(src_ptr);
        e->wei_mem.set_data_handle(wei_ptr);
        e->dst_mem.set_data_handle(dst_ptr);
        if (e->has_scale) e->sc_mem.set_data_handle(sc_ptr);
        if (e->has_zp)    e->zp_mem.set_data_handle(zp_ptr);
    }

    laiath_dnnl::ExecArgs args{
        {DNNL_ARG_SRC, e->src_mem}, {DNNL_ARG_WEIGHTS, e->wei_mem}, {DNNL_ARG_DST, e->dst_mem}};
    if (e->has_scale) args.add(DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, e->sc_mem);
    if (e->has_zp)    args.add(DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS, e->zp_mem);

    // User-scratchpad (FIX 2): cache its memory wrapper too. scratchpad_bytes==0
    // ⇒ library/no-scratch primitive, nothing to add.
    if (e->scratchpad_bytes != 0) {
        uint8_t* sp;
        { std::lock_guard<std::mutex> g(pgq_scr().mtx); sp = pgq_dnnl_scratch_locked(q, e->scratchpad_bytes); }
        if (!sp) return -3;
        if (!e->sp_built) {
            e->sp_mem = laiath_dnnl::usm_memory(e->scratchpad_md, *pgq_eng().eng, sp);
            e->sp_built = true;
        } else {
            e->sp_mem.set_data_handle(sp);
        }
        args.add(DNNL_ARG_SCRATCHPAD, e->sp_mem);
    }

    if (prof) t1 = std::chrono::steady_clock::now();
    args.execute(*e->prim, *pgq_eng().str);
    if (prof) {
        t2 = std::chrono::steady_clock::now();
        static std::atomic<uint64_t> bind_ns{0}, exec_ns{0}, calls{0};
        bind_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
        exec_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count();
        uint64_t n = calls.fetch_add(1) + 1;
        if (n % 100 == 0) {
            std::fprintf(stderr,
                "[PGQ_PROF] dense calls=%llu bind_cum=%.3fms exec_cum=%.3fms "
                "(bind/call=%.2fus exec/call=%.2fus)\n",
                (unsigned long long)n, bind_ns.load()/1e6, exec_ns.load()/1e6,
                bind_ns.load()/1e3/(double)n, exec_ns.load()/1e3/(double)n);
        }
    }
    return 0;
}

// ─── DEQUANT / SHUFFLE KERNELS ────────────────────────────────────────────────

// Shared scratch fp16 transpose of [N, K/GS] -> [K/GS, N] for oneDNN K-grouped
// scale attr. Used by Q4_0 (GS=32) and Q8_0 (GS=32).
static sycl::event transpose_scale_nk_to_kn(
    sycl::queue& q,
    const fp16* sc_nk, fp16* sc_kn, int N, int Kgroups)
{
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<2>(N, Kgroups), [=](sycl::id<2> id) {
            size_t n = id[0], g = id[1];
            sc_kn[g * N + n] = sc_nk[n * Kgroups + g];
        });
    });
}

// ─── Lazy scale-transpose cache ───────────────────────────────────────────────
// transpose_scale_nk_to_kn's output depends only on the source scales tensor
// (a static per-tensor weight), so its [N,bpr]->[bpr,N] transpose is identical
// across every prefill call for a given weight. Cache the transposed device
// buffer keyed on (scales ptr, N, bpr) instead of re-transposing on every call.
struct ScaleKey {
    const void* scales_ptr; int N, bpr;
    bool operator==(const ScaleKey& o) const {
        return scales_ptr==o.scales_ptr && N==o.N && bpr==o.bpr;
    }
};
struct ScaleKeyHash {
    size_t operator()(const ScaleKey& k) const {
        size_t h = (size_t)k.scales_ptr * 0x9e3779b97f4a7c15ULL;
        h ^= (size_t)k.N   + 0x9e3779b9ULL + (h<<6) + (h>>2);
        h ^= (size_t)k.bpr + 0x9e3779b9ULL + (h<<6) + (h>>2);
        return h;
    }
};
// (Scale cache, retired-buffer pool, mutex and live count: PgqScaleState below.)
// Buffers retired by laiath_pgq_clear_scale_cache, keyed by element count
// (bpr*N), recycled by the next miss of the same size instead of a fresh
// malloc_device. Recycling needs no host wait: every reader of a cached buffer
// (the oneDNN matmuls on g_pgq_str) and the transpose that overwrites a
// recycled one are on the same in-order get_queue(), so the overwrite is
// ordered after every earlier read. Bounded by the per-clear-interval working
// set (one layer's dense projections, ~2 MiB on Qwen3.6-35B).
// live: scale buffers (cached + pooled) owned by this state; test observable.
// RT-6: keyed by device pointer, per context (each card's transposed scales live on that card).
struct PgqScaleState {
    std::unordered_map<ScaleKey, fp16*, ScaleKeyHash> cache;
    std::unordered_multimap<size_t, fp16*> pool;
    std::mutex mtx;
    int64_t live = 0;
    void mc_release(LaiathExecCtx* c) {
        for (auto& kv : cache) sycl::free(kv.second, *c->ctx);
        for (auto& kv : pool) sycl::free(kv.second, *c->ctx);
        cache.clear();
        pool.clear();
        live = 0;
    }
};
static PgqScaleState g_pgq_scale_single;
static inline PgqScaleState& pgq_scale() {
    LaiathExecCtx* c = laiath_exec_tls_ctx;
    return c ? laiath_exec_ext<PgqScaleState>(c, &g_pgq_scale_single) : g_pgq_scale_single;
}

// Drops all cached scale-transpose pointers. Called from
// pgq_teardown_stale_context on GPU context re-init — the old queue/context is
// already gone, so (as with g_pgq_scratch) we only null our handles rather
// than sycl::free through a dead queue.
static void pgq_scale_cache_clear() {
    std::lock_guard<std::mutex> g(pgq_scale().mtx);
    pgq_scale().cache.clear();
    pgq_scale().pool.clear();
    pgq_scale().live = 0;
}

// Public FFI entry point for Rust to clear scale cache between layers.
// Fix: under SSD MoE offload, PrefillPool reuses GPU memory addresses
// across layers; the scale cache keyed by (ptr,N,bpr) returns stale
// transposed scales from a previous layer when the same address is reused
// for a different tensor.
// The dropped buffers are moved to g_pgq_scale_pool for reuse (dropping them
// outright leaked ~84 MiB of device USM per prefill chunk on the SSD path).
extern "C" LAIATH_API
void laiath_pgq_clear_scale_cache(void) {
    std::lock_guard<std::mutex> g(pgq_scale().mtx);
    for (auto& kv : pgq_scale().cache)
        pgq_scale().pool.emplace((size_t)kv.first.bpr * kv.first.N, kv.second);
    pgq_scale().cache.clear();
}

// Frees every cached and pooled scale buffer through the still-live queue.
// Called by laiath_gpu_shutdown after its queue drain, before the queue is
// deleted. Best-effort (the reset path may run after a device fault).
void laiath_pgq_free_scale_cache(sycl::queue& q) {
    // Single-card shutdown only (laiath_gpu_shutdown aborts under a bound context): the process instance.
    PgqScaleState& S = g_pgq_scale_single;
    std::lock_guard<std::mutex> g(S.mtx);
    for (auto& kv : S.cache) { try { sycl::free(kv.second, q); } catch (...) {} }
    for (auto& kv : S.pool)  { try { sycl::free(kv.second, q); } catch (...) {} }
    S.cache.clear();
    S.pool.clear();
    S.live = 0;
}

// Test hook: number of scale buffers currently allocated by this file.
extern "C" LAIATH_API
int64_t laiath_pgq_scale_cache_live_buffers(void) {
    std::lock_guard<std::mutex> g(pgq_scale().mtx);
    return pgq_scale().live;
}

// Returns a cached [bpr,N] transposed-scale device pointer for `scales_fp16`,
// building it on first use. The one-time q.wait() is correctness-critical: it
// ensures the transpose has completed before the buffer is handed out for
// reuse by every subsequent call (no per-call wait after that).
static fp16* pgq_get_or_build_scale_kn(sycl::queue& q, const fp16* scales_fp16, int N, int bpr) {
    std::lock_guard<std::mutex> g(pgq_scale().mtx);
    ScaleKey k{(const void*)scales_fp16, N, bpr};
    auto it = pgq_scale().cache.find(k);
    if (it != pgq_scale().cache.end()) return it->second;
    fp16* sc_kn = nullptr;
    auto pit = pgq_scale().pool.find((size_t)bpr * N);
    if (pit != pgq_scale().pool.end()) {
        sc_kn = pit->second;
        pgq_scale().pool.erase(pit);
    } else {
        sc_kn = sycl::malloc_device<fp16>((size_t)bpr * N, q);
        if (sc_kn) ++pgq_scale().live;
    }
    if (!sc_kn) {
        std::fprintf(stderr, "[LAIATH] pgq scale-cache alloc failed (bpr=%d N=%d)\n", bpr, N);
        return nullptr;
    }
    transpose_scale_nk_to_kn(q, scales_fp16, sc_kn, N, bpr);
    q.wait();
    pgq_scale().cache.emplace(k, sc_kn);
    return sc_kn;
}

// Q4_0 nibble-shuffle: SOA (byte k.lo = e[k], byte k.hi = e[k+16]) → oneDNN u4
// interleaved (byte j = e[2j] | (e[2j+1] << 4)).  Per 32-elem block.
// IdxT: uint32_t avoids the 64-bit scalar div/mod loop (see dequant_q4k_to_bf16_impl).
template <typename IdxT>
static sycl::event shuffle_q40_impl(
    sycl::queue& q, const uint8_t* src, uint8_t* dst, int N, int K)
{
    const int BPG = 16;
    const int gpr = K / QK4_0;
    const size_t N_th = (size_t)N * gpr;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(N_th), [=](sycl::id<1> id) {
            const IdxT tid = (IdxT)id[0];
            const IdxT nn = tid / (IdxT)gpr;
            size_t n = (size_t)nn;
            int g = (int)(tid - nn * (IdxT)gpr);
            const uint8_t* s = src + n * (size_t)(K / 2) + (size_t)g * BPG;
            uint8_t*       d = dst + n * (size_t)(K / 2) + (size_t)g * BPG;
            for (int j = 0; j < 8; ++j) {
                uint8_t a = (uint8_t)(s[2*j]     & 0x0F);
                uint8_t b = (uint8_t)(s[2*j + 1] & 0x0F);
                d[j] = (uint8_t)(a | (b << 4));
            }
            for (int j = 0; j < 8; ++j) {
                uint8_t a = (uint8_t)(s[2*j]     >> 4);
                uint8_t b = (uint8_t)(s[2*j + 1] >> 4);
                d[8 + j] = (uint8_t)(a | (b << 4));
            }
        });
    });
}

static sycl::event shuffle_q40(
    sycl::queue& q, const uint8_t* src, uint8_t* dst, int N, int K)
{
    const size_t N_th = (size_t)N * (size_t)(K / QK4_0);
    if (N_th <= 0xFFFFFFFFull) return shuffle_q40_impl<uint32_t>(q, src, dst, N, K);
    return shuffle_q40_impl<size_t>(q, src, dst, N, K);
}

// Q4_K ESIMD dequant → bf16. VL=256, one work-item per super-block.
// IdxT is the type of the block index: uint32_t keeps the tid / bpr division
// in 32-bit (a 64-bit unsigned div/mod by a runtime divisor is a ~64-iteration
// scalar loop on Xe2, ~4x slower for this kernel); size_t is the fallback for
// N * bpr >= 2^32.
template <typename IdxT>
static sycl::event dequant_q4k_to_bf16_impl(
    sycl::queue& q,
    const fp16* d_base, const fp16* dmin_base,
    const uint8_t* sc_base, const uint8_t* qs_base,
    bf16* out, int N, int K)
{
    const int bpr = K / QK_K;
    // No whole block (K < block size) or no rows: nothing to dequant. Also keeps the
    // per-item `tid / bpr` below away from a zero divisor and a wrapped range.
    if (bpr <= 0 || N <= 0) return sycl::event{};
    const size_t total_blocks = (size_t)N * bpr;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(total_blocks),
            [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            using namespace esimd_ns;
            const IdxT tid = (IdxT)id[0];
            const IdxT nn = tid / (IdxT)bpr;
            int n = (int)nn;
            int b = (int)(tid - nn * (IdxT)bpr);
            const fp16* d_ptr = d_base + (size_t)n * bpr + b;
            const fp16* dm_ptr = dmin_base + (size_t)n * bpr + b;
            const uint8_t* sc_p = sc_base + ((size_t)n * bpr + b) * 12;
            const uint8_t* qs_p = qs_base + ((size_t)n * bpr + b) * 128;
            bf16* o_p = out + (size_t)n * K + (size_t)b * QK_K;
            const float d = (float)(*d_ptr);
            const float dmin = (float)(*dm_ptr);
            float sc_sub[8], mn_sub[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < 4) {
                    sc_sub[j] = (float)(sc_p[j] & 0x3F);
                    mn_sub[j] = (float)(sc_p[j+4] & 0x3F);
                } else {
                    sc_sub[j] = (float)((sc_p[j+4] & 0x0F) | ((sc_p[j-4] >> 6) << 4));
                    mn_sub[j] = (float)((sc_p[j+4] >> 4)   | ((sc_p[j  ] >> 6) << 4));
                }
            }
            simd<uint8_t, 128> qs_v = block_load<uint8_t, 128>(qs_p);
            simd<bf16, 256> w;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                auto chunk = qs_v.select<32, 1>(c * 32);
                simd<uint8_t, 32> lo = chunk & (uint8_t)0x0F;
                simd<uint8_t, 32> hi = chunk >> 4;
                const int is_lo = 2*c, is_hi = 2*c+1;
                const float dsl = d * sc_sub[is_lo];
                const float dml = dmin * mn_sub[is_lo];
                const float dsh = d * sc_sub[is_hi];
                const float dmh = dmin * mn_sub[is_hi];
                simd<float, 32> lo_f = lo;
                simd<float, 32> hi_f = hi;
                w.select<32, 1>(is_lo * 32) = lo_f * dsl - dml;
                w.select<32, 1>(is_hi * 32) = hi_f * dsh - dmh;
            }
            block_store<bf16, 256>(o_p, w);
        });
    });
}

static sycl::event dequant_q4k_to_bf16(
    sycl::queue& q,
    const fp16* d_base, const fp16* dmin_base,
    const uint8_t* sc_base, const uint8_t* qs_base,
    bf16* out, int N, int K)
{
    const size_t total_blocks = (size_t)N * (size_t)(K / QK_K);
    if (total_blocks <= 0xFFFFFFFFull)
        return dequant_q4k_to_bf16_impl<uint32_t>(q, d_base, dmin_base, sc_base, qs_base, out, N, K);
    return dequant_q4k_to_bf16_impl<size_t>(q, d_base, dmin_base, sc_base, qs_base, out, N, K);
}

// ─── PTQ1_0 (ggml type 143) unpack: AoS 28-B blocks -> s8 trits + f16 scales ──
// Layout (ggml PTQ1_0 spec): qs[24] (5 trits/byte), qh[2] (4 trits/byte), f16 d.
// Decode order per the format spec: stage c=16 over qs[0..15] (n outer 0..4,
// m inner) -> out[0..79]; stage c=8 over qs[16..23] -> out[80..119];
// qh n outer 0..3, h inner 0..1 -> out[120..127]. q=(uint8)(byte*pow3[n]),
// xi=(q*3)>>8, value=xi-1.
static constexpr int QK_PTQ1_0 = 128;
struct block_ptq1_0 { uint8_t qs[24]; uint8_t qh[2]; uint16_t d; };
static_assert(QK_PTQ1_0 == 128 && sizeof(block_ptq1_0) == 28, "PTQ1_0 block must be 128 elts / 28 B");
static_assert(QK_PTQ1_0 % 16 == 0, "PTQ1_0 block size must be a multiple of 16");

// Trit stage n of C plane bytes (already widened to u16): q=(uint8)(byte*p),
// p = 3^n; xi=(q*3)>>8 in {0,1,2}; returns xi-1 as s8. Never u8 arithmetic.
template <int C>
static inline esimd_ns::simd<int8_t, C> pgq_ptq1_0_dec(esimd_ns::simd<uint16_t, C> bytes, uint16_t p) {
    using namespace esimd_ns;
    simd<uint16_t, C> qv = (bytes * p) & (uint16_t)0xFF;
    simd<uint16_t, C> xi = (qv * (uint16_t)3) >> (uint16_t)8;
    simd<int16_t, C> s = xi;
    s -= (int16_t)1;
    simd<int8_t, C> r = s;
    return r;
}

// One work item = one (row n, 128-block b). Reads exactly 28 B (no 32-B load:
// the last block of the tensor would read 4 B past the allocation).
static sycl::event pgq_unpack_ptq1_0(
    sycl::queue& q,
    const uint8_t* packed, int8_t* wq, fp16* sc, int N, int K)
{
    const int bpr = K / QK_PTQ1_0;
    const size_t total = (size_t)N * bpr;
    const size_t global = ((total + 63) / 64) * 64;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(64)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            using namespace esimd_ns;
            const size_t tid = it.get_global_id(0);
            if (tid >= total) return;
            const int n = (int)(tid / bpr);
            const int b = (int)(tid % bpr);
            const uint8_t* bp = packed + tid * 28;   // tid == n*bpr + b
            // Blocks start at 28*tid: only 4-B alignment holds (the default
            // block_load assumption is 16 B), so pass alignment<4> explicitly.
            simd<uint32_t, 4> w0 = block_load<uint32_t, 4>((const uint32_t*)bp, properties{alignment<4>});
            simd<uint32_t, 2> w1 = block_load<uint32_t, 2>((const uint32_t*)(bp + 16), properties{alignment<4>});
            simd<uint32_t, 1> w2 = block_load<uint32_t, 1>((const uint32_t*)(bp + 24), properties{alignment<4>});
            simd<uint8_t, 16> qs0 = w0.bit_cast_view<uint8_t>();
            simd<uint8_t, 8>  qs1 = w1.bit_cast_view<uint8_t>();
            simd<uint8_t, 4>  tl  = w2.bit_cast_view<uint8_t>();   // qh[0], qh[1], d_lo, d_hi
            simd<uint16_t, 16> qs0_16 = qs0;
            simd<uint16_t, 8>  qs1_16 = qs1;
            simd<uint16_t, 2>  qh_16  = tl.select<2, 1>(0);
            const uint16_t d_bits = (uint16_t)((uint16_t)tl[2] | ((uint16_t)tl[3] << 8));
            const fp16 d = sycl::bit_cast<fp16>(d_bits);

            // pow3[j] = 3^j (1, 3, 9, 27, 81), unrolled compile-time constants.
            simd<int8_t, 128> out;
            #pragma unroll
            for (int j = 0, p = 1; j < 5; ++j, p *= 3)
                out.select<16, 1>(j * 16) = pgq_ptq1_0_dec<16>(qs0_16, (uint16_t)p);
            #pragma unroll
            for (int j = 0, p = 1; j < 5; ++j, p *= 3)
                out.select<8, 1>(80 + j * 8) = pgq_ptq1_0_dec<8>(qs1_16, (uint16_t)p);
            #pragma unroll
            for (int j = 0, p = 1; j < 4; ++j, p *= 3)
                out.select<2, 1>(120 + j * 2) = pgq_ptq1_0_dec<2>(qh_16, (uint16_t)p);

            simd<uint32_t, 32> ov = out.bit_cast_view<uint32_t>();
            block_store<uint32_t, 32>((uint32_t*)(wq + (size_t)n * K + (size_t)b * QK_PTQ1_0), ov);
            sc[(size_t)b * N + n] = d;
        });
    });
}

// Q5_K ESIMD dequant → bf16.
// IdxT: uint32_t avoids the 64-bit scalar div/mod loop (see dequant_q4k_to_bf16_impl).
template <typename IdxT>
static sycl::event dequant_q5k_to_bf16_impl(
    sycl::queue& q,
    const fp16* d_base, const fp16* dmin_base,
    const uint8_t* sc_base, const uint8_t* qh_base, const uint8_t* qs_base,
    bf16* out, int N, int K)
{
    const int bpr = K / QK_K;
    // No whole block (K < block size) or no rows: nothing to dequant. Also keeps the
    // per-item `tid / bpr` below away from a zero divisor and a wrapped range.
    if (bpr <= 0 || N <= 0) return sycl::event{};
    const size_t total_blocks = (size_t)N * bpr;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(total_blocks),
            [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            using namespace esimd_ns;
            const IdxT tid = (IdxT)id[0];
            const IdxT nn = tid / (IdxT)bpr;
            int n = (int)nn;
            int b = (int)(tid - nn * (IdxT)bpr);
            const fp16* d_p  = d_base + (size_t)n * bpr + b;
            const fp16* dm_p = dmin_base + (size_t)n * bpr + b;
            const uint8_t* sc_p = sc_base + ((size_t)n * bpr + b) * 12;
            const uint8_t* qh_p = qh_base + ((size_t)n * bpr + b) * 32;
            const uint8_t* qs_p = qs_base + ((size_t)n * bpr + b) * 128;
            bf16* o_p = out + (size_t)n * K + (size_t)b * QK_K;
            const float d = (float)(*d_p);
            const float dmin = (float)(*dm_p);
            float sc_sub[8], mn_sub[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < 4) {
                    sc_sub[j] = (float)(sc_p[j] & 0x3F);
                    mn_sub[j] = (float)(sc_p[j+4] & 0x3F);
                } else {
                    sc_sub[j] = (float)((sc_p[j+4] & 0x0F) | ((sc_p[j-4] >> 6) << 4));
                    mn_sub[j] = (float)((sc_p[j+4] >> 4)   | ((sc_p[j  ] >> 6) << 4));
                }
            }
            simd<uint8_t, 128> qs_v = block_load<uint8_t, 128>(qs_p);
            simd<uint8_t, 32>  qh_v = block_load<uint8_t, 32> (qh_p);
            simd<bf16, 256> w;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                auto qs_chunk = qs_v.select<32, 1>(c * 32);
                simd<uint8_t, 32> lo_nib = qs_chunk & (uint8_t)0x0F;
                simd<uint8_t, 32> hi_nib = qs_chunk >> 4;
                simd<uint8_t, 32> qh_lo = (qh_v >> (2*c    )) & (uint8_t)0x01;
                simd<uint8_t, 32> qh_hi = (qh_v >> (2*c + 1)) & (uint8_t)0x01;
                simd<uint8_t, 32> w_lo_u = lo_nib | simd<uint8_t, 32>(qh_lo << 4);
                simd<uint8_t, 32> w_hi_u = hi_nib | simd<uint8_t, 32>(qh_hi << 4);
                int is_lo = 2*c, is_hi = 2*c + 1;
                const float dsl = d * sc_sub[is_lo];
                const float dml = dmin * mn_sub[is_lo];
                const float dsh = d * sc_sub[is_hi];
                const float dmh = dmin * mn_sub[is_hi];
                simd<float, 32> w_lo_f = w_lo_u;
                simd<float, 32> w_hi_f = w_hi_u;
                w.select<32, 1>(is_lo * 32) = w_lo_f * dsl - dml;
                w.select<32, 1>(is_hi * 32) = w_hi_f * dsh - dmh;
            }
            block_store<bf16, 256>(o_p, w);
        });
    });
}

static sycl::event dequant_q5k_to_bf16(
    sycl::queue& q,
    const fp16* d_base, const fp16* dmin_base,
    const uint8_t* sc_base, const uint8_t* qh_base, const uint8_t* qs_base,
    bf16* out, int N, int K)
{
    const size_t total_blocks = (size_t)N * (size_t)(K / QK_K);
    if (total_blocks <= 0xFFFFFFFFull)
        return dequant_q5k_to_bf16_impl<uint32_t>(q, d_base, dmin_base, sc_base, qh_base, qs_base, out, N, K);
    return dequant_q5k_to_bf16_impl<size_t>(q, d_base, dmin_base, sc_base, qh_base, qs_base, out, N, K);
}

// Q5_1 ESIMD dequant → bf16. Block size = 32 elements (QK5_1).
//
// Per-block layout (in SOA):
//   d  [fp16] super-block scale
//   m  [fp16] super-block min
//   qh [4 bytes] high-bits — bit i = high bit of element i
//   qs [16 bytes] low nibbles — qs[j].lo = elem j, qs[j].hi = elem j+16
//
// Dequant: w[i] = (q5[i] * d) + m,  q5[i] = lo_or_hi_nibble | (qh_bit_i << 4).
//
// One work-item per 32-element block. SOA inputs from `Q5_1SoaExperts`.
// IdxT: uint32_t avoids the 64-bit scalar div/mod loop (see dequant_q4k_to_bf16_impl).
template <typename IdxT>
static sycl::event dequant_q5_1_to_bf16_impl(
    sycl::queue& q,
    const fp16* d_base, const fp16* m_base,
    const uint8_t* qh_base, const uint8_t* qs_base,
    bf16* out, int N, int K)
{
    constexpr int QK5_1 = 32;
    const int bpr = K / QK5_1;
    // No whole block (K < block size) or no rows: nothing to dequant. Also keeps the
    // per-item `tid / bpr` below away from a zero divisor and a wrapped range.
    if (bpr <= 0 || N <= 0) return sycl::event{};
    const size_t total_blocks = (size_t)N * bpr;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(total_blocks),
            [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            using namespace esimd_ns;
            const IdxT tid = (IdxT)id[0];
            const IdxT nn = tid / (IdxT)bpr;
            int n = (int)nn;
            int b = (int)(tid - nn * (IdxT)bpr);
            const fp16* d_p  = d_base + (size_t)n * bpr + b;
            const fp16* m_p  = m_base + (size_t)n * bpr + b;
            const uint8_t* qh_p = qh_base + ((size_t)n * bpr + b) * 4;
            const uint8_t* qs_p = qs_base + ((size_t)n * bpr + b) * 16;
            bf16* o_p = out + (size_t)n * K + (size_t)b * QK5_1;

            const float d = (float)(*d_p);
            const float m = (float)(*m_p);

            // Read all 4 qh bytes as a u32. Then per-lane shift+mask gives the
            // high-bit bitmap for each element.
            uint32_t qh_u32 = (uint32_t)qh_p[0]
                            | ((uint32_t)qh_p[1] << 8)
                            | ((uint32_t)qh_p[2] << 16)
                            | ((uint32_t)qh_p[3] << 24);

            simd<uint8_t, 16> qs_v = block_load<uint8_t, 16>(qs_p);
            simd<int32_t, 16> lo_n = simd<int32_t, 16>(qs_v & (uint8_t)0x0F);
            simd<int32_t, 16> hi_n = simd<int32_t, 16>((qs_v >> 4) & (uint8_t)0x0F);

            simd<int32_t, 16> bit_idx_lo(0, 1);             // 0..15
            simd<int32_t, 16> bit_idx_hi = bit_idx_lo + 16; // 16..31
            simd<int32_t, 16> qh_lo_bit =
                (simd<int32_t, 16>((int32_t)qh_u32) >> bit_idx_lo) & 0x01;
            simd<int32_t, 16> qh_hi_bit =
                (simd<int32_t, 16>((int32_t)qh_u32) >> bit_idx_hi) & 0x01;
            simd<int32_t, 16> q5_lo = lo_n | (qh_lo_bit << 4);
            simd<int32_t, 16> q5_hi = hi_n | (qh_hi_bit << 4);

            simd<bf16, 32> w;
            simd<float, 16> w_lo_f = convert<float>(q5_lo);
            simd<float, 16> w_hi_f = convert<float>(q5_hi);
            w.select<16, 1>(0)  = w_lo_f * d + m;
            w.select<16, 1>(16) = w_hi_f * d + m;
            block_store<bf16, 32>(o_p, w);
        });
    });
}

static sycl::event dequant_q5_1_to_bf16(
    sycl::queue& q,
    const fp16* d_base, const fp16* m_base,
    const uint8_t* qh_base, const uint8_t* qs_base,
    bf16* out, int N, int K)
{
    const size_t total_blocks = (size_t)N * (size_t)(K / 32);
    if (total_blocks <= 0xFFFFFFFFull)
        return dequant_q5_1_to_bf16_impl<uint32_t>(q, d_base, m_base, qh_base, qs_base, out, N, K);
    return dequant_q5_1_to_bf16_impl<size_t>(q, d_base, m_base, qh_base, qs_base, out, N, K);
}

// Q6_K ESIMD dequant → bf16. bf16×bf16 fallback.
//
// Empirical investigation 2026-05-07 via tests_ult/prefill_gemm ULT with
// ONEDNN_VERBOSE=all against the oneDNN 3.5 spec for matmul:
// (https://uxlfoundation.github.io/oneDNN/dev_guide_matmul.html)
//
// For standard 2D matmul with bf16×s8 + K-grouped fp16 weight scale, the
// spec-documented path is `mask=(1<<1)|(1<<0) = 3, groups={GS,1}` (K-dim
// grouped + per-N). We exhaustively probed 9 scale-layout variants at
// both GS=16 and GS=32:
//
//   GS=32: V1 (mask=3,[K/GS,N]) builds + executes correctly (same recipe
//          as our Q8_0 dense path). All 9 variants build OK at GS=32.
//
//   GS=16: mask=3 REJECTED at primitive_desc build ("unsupported scales
//          configuration", src/common/matmul.cpp:154). NEITHER scale
//          layout [K/GS,N] NOR [N,K/GS] helps — transpose isn't the issue.
//          Only invalid masks (that happen to be accepted but produce
//          wrong results) build: mask=6 in ULT gives L2-rel=1.4 FAIL
//          and runs 100× slower than the bf16 fallback.
//
// Conclusion: the BMG JIT gemm catalog
// (src/gpu/intel/jit/gemm/gen_convolution...) has kernels for specific
// K-block sizes and GS=32 is covered; GS=16 is not. This is a kernel
// catalog gap in oneDNN 3.5 for Intel Arc BMG, not a user-configurable
// issue.
//
// Rejected workarounds:
//   a) Fold adjacent Q6_K sub-block scales (GS=16) into weights:
//      overflows s8 (Q6_K q ∈ [-32,31] × int8 sc gives int16).
//   b) Average two adjacent scales → GS=32: mathematically wrong,
//      measured L2-rel=1.0 in ULT.
//   c) Dequant to fp16 + oneDNN fp16×bf16: same bandwidth as bf16×bf16.
//
// Current dequant-to-bf16 path is the correct recipe for oneDNN 3.5 on
// BMG. Re-evaluate when a future oneDNN rev adds a GS<32 bf16×s8 kernel.
// Q8_0 SOA (scales fp16 [N, K/32], values s8 [N, K]) -> bf16 [N, K], w = RNE_bf16((float)v * (float)d).
// Measured vs an f64 exact-weight reference (64x2048x512, bf16 x): this + bf16 GEMM rel_l2 1.6e-3, the oneDNN
// bf16 x s8 g32 WOQ GEMM it replaces 3.3e-3, and the bf16 GEMM runs ~3.3x faster on BMG (169 vs 50 TFLOP/s).
static sycl::event dequant_q8_0_to_bf16(sycl::queue& q, const fp16* d_base, const int8_t* v_base,
                                        bf16* out, int N, int K)
{
    const int bpr = K / QK8_0;                 // 32-wide blocks per row
    const size_t items = (size_t)N * bpr / 8;  // 8 blocks (256 values) per item; K % 256 == 0 checked by the caller
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(items), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            using namespace esimd_ns;
            const size_t blk0 = (size_t)id[0] * 8;           // first block (row-major over [N, bpr])
            simd<fp16, 8> dv = block_load<fp16, 8>(d_base + blk0);
            simd<int8_t, 256> vv = block_load<int8_t, 256>(v_base + blk0 * QK8_0);
            simd<float, 256> f = vv;
            simd<float, 8> df = dv;
            #pragma unroll
            for (int b = 0; b < 8; ++b) { const float sc = df[b]; simd<float, 32> t = f.select<32, 1>(b * 32); f.select<32, 1>(b * 32) = t * sc; }
            simd<bf16, 256> o = f;
            block_store<bf16, 256>(out + blk0 * QK8_0, o);
        });
    });
}

// LAIATH_PGQ_Q8_WOQ=1: keep the oneDNN bf16 x s8 WOQ GEMM for Q8_0 (A/B); default: dequant to bf16 + bf16 GEMM.
static bool pgq_q8_woq() {
    static const bool w = [] { const char* e = laiath_diag_getenv("LAIATH_PGQ_Q8_WOQ"); return e && e[0] == 0x31; }();
    return w;
}

// IdxT: uint32_t avoids the 64-bit scalar div/mod loop (see dequant_q4k_to_bf16_impl).
template <typename IdxT>
static sycl::event dequant_q6k_to_bf16_impl(
    sycl::queue& q,
    const uint8_t* ql_base, const uint8_t* qh_base,
    const int8_t* sc_base, const fp16* d_base,
    bf16* out, int N, int K)
{
    const int bpr = K / QK_K;
    // No whole block (K < block size) or no rows: nothing to dequant. Also keeps the
    // per-item `tid / bpr` below away from a zero divisor and a wrapped range.
    if (bpr <= 0 || N <= 0) return sycl::event{};
    const size_t total_blocks = (size_t)N * bpr;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(total_blocks),
            [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            using namespace esimd_ns;
            const IdxT tid = (IdxT)id[0];
            const IdxT nn = tid / (IdxT)bpr;
            int n = (int)nn;
            int b = (int)(tid - nn * (IdxT)bpr);
            const uint8_t* ql_p = ql_base + ((size_t)n * bpr + b) * 128;
            const uint8_t* qh_p = qh_base + ((size_t)n * bpr + b) * 64;
            const int8_t*  sc_p = sc_base + ((size_t)n * bpr + b) * 16;
            const fp16*    d_p  = d_base  + (size_t)n * bpr + b;
            bf16* o_p = out + (size_t)n * K + (size_t)b * QK_K;
            const float d = (float)(*d_p);
            simd<uint8_t, 128> ql_v = block_load<uint8_t, 128>(ql_p);
            simd<uint8_t, 64>  qh_v = block_load<uint8_t, 64> (qh_p);
            simd<bf16, 256> out_v;
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                auto ql_i = ql_v.select<64, 1>(iter * 64);
                auto qh_i = qh_v.select<32, 1>(iter * 32);
                const int8_t* sc_i = sc_p + iter * 8;
                float f_sc[8];
                #pragma unroll
                for (int s = 0; s < 8; ++s) f_sc[s] = d * (float)sc_i[s];
                auto ql_lo_l   = ql_i.select<32, 1>(0) & (uint8_t)0x0F;
                auto ql_hi_l   = ql_i.select<32, 1>(0) >> 4;
                auto ql_lo_l32 = ql_i.select<32, 1>(32) & (uint8_t)0x0F;
                auto ql_hi_l32 = ql_i.select<32, 1>(32) >> 4;
                auto qh_b0 = (qh_i >> 0) & (uint8_t)0x03;
                auto qh_b2 = (qh_i >> 2) & (uint8_t)0x03;
                auto qh_b4 = (qh_i >> 4) & (uint8_t)0x03;
                auto qh_b6 = (qh_i >> 6) & (uint8_t)0x03;
                simd<int16_t, 32> q1 = simd<int16_t,32>(ql_lo_l   | simd<uint8_t,32>(qh_b0 << 4));
                simd<int16_t, 32> q2 = simd<int16_t,32>(ql_lo_l32 | simd<uint8_t,32>(qh_b2 << 4));
                simd<int16_t, 32> q3 = simd<int16_t,32>(ql_hi_l   | simd<uint8_t,32>(qh_b4 << 4));
                simd<int16_t, 32> q4 = simd<int16_t,32>(ql_hi_l32 | simd<uint8_t,32>(qh_b6 << 4));
                q1 -= (int16_t)32; q2 -= (int16_t)32;
                q3 -= (int16_t)32; q4 -= (int16_t)32;
                simd<float, 32> q1f = q1;
                simd<float, 32> q2f = q2;
                simd<float, 32> q3f = q3;
                simd<float, 32> q4f = q4;
                int y_off = iter * 128;
                out_v.select<16, 1>(y_off +   0) = q1f.select<16,1>(0)  * f_sc[0];
                out_v.select<16, 1>(y_off +  16) = q1f.select<16,1>(16) * f_sc[1];
                out_v.select<16, 1>(y_off +  32) = q2f.select<16,1>(0)  * f_sc[2];
                out_v.select<16, 1>(y_off +  48) = q2f.select<16,1>(16) * f_sc[3];
                out_v.select<16, 1>(y_off +  64) = q3f.select<16,1>(0)  * f_sc[4];
                out_v.select<16, 1>(y_off +  80) = q3f.select<16,1>(16) * f_sc[5];
                out_v.select<16, 1>(y_off +  96) = q4f.select<16,1>(0)  * f_sc[6];
                out_v.select<16, 1>(y_off + 112) = q4f.select<16,1>(16) * f_sc[7];
            }
            block_store<bf16, 256>(o_p, out_v);
        });
    });
}

static sycl::event dequant_q6k_to_bf16(
    sycl::queue& q,
    const uint8_t* ql_base, const uint8_t* qh_base,
    const int8_t* sc_base, const fp16* d_base,
    bf16* out, int N, int K)
{
    const size_t total_blocks = (size_t)N * (size_t)(K / QK_K);
    if (total_blocks <= 0xFFFFFFFFull)
        return dequant_q6k_to_bf16_impl<uint32_t>(q, ql_base, qh_base, sc_base, d_base, out, N, K);
    return dequant_q6k_to_bf16_impl<size_t>(q, ql_base, qh_base, sc_base, d_base, out, N, K);
}

// Single-tensor extern "C" entry to the Q6_K→bf16 dequant above. Exists so
// callers that only need a standalone Q6_K weight dequant (e.g. DFlash2's
// Q6_K draft tensors, ADR-009 §5.3) can reach the same proven kernel the
// in-file Q6_K matmul paths already use, instead of a host-side dequant.
extern "C" LAIATH_API
int laiath_dequant_q6k_to_bf16(
    const uint8_t* ql, const uint8_t* qh,
    const int8_t* scales_i8, const fp16* d,
    bf16* out, int N, int K)
{
    if (!ql || !qh || !scales_i8 || !d || !out) return -1;
    if (N <= 0 || K <= 0 || (K % QK_K) != 0) return -1;
    try {
        auto& q = get_queue();
        dequant_q6k_to_bf16(q, ql, qh, scales_i8, d, out, N, K);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] dequant_q6k error: %s\n", e.what());
        return -2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] dequant_q6k error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] dequant_q6k unknown foreign exception\n");
        return -3;
    }
}

// ─── Public FFIs ──────────────────────────────────────────────────────────────

#define PGQ_CHECK_INIT() do { if (pgq_ensure_onednn() != 0) return -10; } while (0)

// Q4_0 prefill dense: bf16 × u4 + K-grouped fp16 scale + shared zp=8.
extern "C" LAIATH_API
int laiath_onednn_prefill_dense_q4_0(
    const void* scales_fp16,     // [N, K/32] fp16 SOA (GGML Q4_0 per-block d)
    const void* qs,              // [N, K/2]  u8 SOA (GGML Q4_0 nibble layout)
    const void* input_bf16,      // [M, K] bf16
    void* output_f32,            // [M, N] f32
    int M, int N, int K)
{
    try {
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        const int bpr = K / QK4_0;
        size_t shuf_bytes = (size_t)N * (K / 2);
        size_t sc_kn_bytes = (size_t)bpr * N * sizeof(fp16);
        uint8_t* scratch = pgq_scratch(q, shuf_bytes + sc_kn_bytes + 64);
        if (!scratch) return -3;
        uint8_t* d_wei = scratch;
        shuffle_q40(q, (const uint8_t*)qs, d_wei, N, K);
        fp16* sc_kn = pgq_get_or_build_scale_kn(q, (const fp16*)scales_fp16, N, bpr);
        if (!sc_kn) return -3;
        auto* e = pgq_get_or_build(PGQ_BF16_U4_SZ, M, K, N, QK4_0);
        if (!e) return -2;
        return pgq_bind_and_execute(e, q, (void*)input_bf16, d_wei, output_f32, sc_kn, pgq_eng().zp);
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq q4_0] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq q4_0] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq q4_0] unknown foreign exception\n"); return -2; }
}

// Per-format f32→bf16 input convert into the tail of the shared scratch, so
// callers that still have f32 activations (pre-bf16-roundtrip path) can
// dispatch without changing their signature. Used by the f32-in FFI wrappers
// below. Returns the bf16 pointer inside the scratch (offset = bytes_w_needed).
static bf16* pgq_stage_input_f32_to_bf16(
    sycl::queue& q, const float* input_f32, uint8_t* scratch,
    size_t weight_bytes, int M, int K)
{
    bf16* in_bf16 = (bf16*)(scratch + weight_bytes);
    const size_t n = (size_t)M * K;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
            size_t i = (size_t)id[0];
            in_bf16[i] = (bf16)input_f32[i];
        });
    });
    return in_bf16;
}

// ─── Fixed-grain tiling (KD-16 C-GRAIN, KD-18 C-GRAIN-ALL; DA-35, DA-37) ─────
// Shared by every entry that takes a trailing `grain`. With grain = G > 0 an
// entry runs ONE cached (G, K, N) primitive over ceil(M/G) row tiles:
//   M >= G: tiles start at rows 0, G, 2G, ... and the last tile starts at
//           M - G, overlapping the previous one (its rows are rewritten with
//           the same bits); every tile reads and writes rows inside [0, M).
//   M <  G: one tile; input rows [M, G) are +0.0 bf16 in a G-row staging
//           region, the GEMM writes a G-row f32 scratch tile and only the M
//           valid rows are copied to `out`.
// A row's output then depends only on its own input row, never on M, the
// call's start row or its position in a tile (row-position invariance of the
// (G, K, N) primitive, proven per shape by U15 / U17).
//
// Staging layout inside g_pgq_scratch, each region 64-byte aligned:
//   [0, wbytes)             weight staging (0 when the weight is zero-copy)
//   [in_off, +in_rows*K*2)  bf16 input; in_rows = max(M, G) when the entry
//                           stages its input (f32 in) or pads (M < G), else 0
//   [out_off, +G*N*4)       f32 tile, only when M < G
struct PgqGrainLayout { size_t in_off, out_off, total; };
static PgqGrainLayout pgq_grain_layout(size_t wbytes, bool stage_in, int M, int N, int K, int G) {
    const size_t align = 64;
    const bool pad = M < G;
    PgqGrainLayout L;
    L.in_off  = (wbytes + align - 1) / align * align;
    const size_t in_rows = (stage_in || pad) ? (size_t)(pad ? G : M) : 0;
    L.out_off = (L.in_off + in_rows * K * sizeof(bf16) + align - 1) / align * align;
    L.total   = L.out_off + (pad ? (size_t)G * N * sizeof(float) : 0) + align;
    return L;
}

// Runs the tiles of a grain-G call on entry `e` (built at (G, K, N)).
// d_in: the M valid bf16 input rows; when M < G it must be the G-row staging
// region (rows [M, G) are zeroed here). d_tile: G*N f32 scratch (M < G only).
// sc: K-grouped scale operand for S8 formats, nullptr otherwise.
static int pgq_grain_execute(PgqEntry* e, sycl::queue& q, bf16* d_in, void* wei, void* sc,
                             float* out, float* d_tile, int M, int N, int K, int G) {
    if (M < G) {
        // Pad fill and tile copy are SYCL kernels, not q.memset / q.memcpy:
        // under the UR Level-Zero V2 adapter a q.memcpy enqueued after the
        // oneDNN interop matmul on this same in-order queue can run before the
        // matmul has finished writing d_tile (kd16_grain_bit_invariance on LNL
        // Linux: partial tiles copied out; an explicit event dependency on
        // sycl_interop::execute's event did not close it, a kernel copy did).
        // Kernel -> oneDNN -> kernel is the ordering every other caller of
        // pgq_bind_and_execute already relies on.
        bf16* pad = d_in + (size_t)M * K;
        q.parallel_for(sycl::range<1>((size_t)(G - M) * K), [=](sycl::id<1> i) { pad[i] = bf16(0.0f); });
        int rc = pgq_bind_and_execute(e, q, d_in, wei, d_tile, sc, nullptr);
        if (rc != 0) return rc;
        q.parallel_for(sycl::range<1>((size_t)M * N), [=](sycl::id<1> i) { out[i] = d_tile[i]; });
        return 0;
    }
    const int tiles = (M + G - 1) / G;
    for (int t = 0; t < tiles; ++t) {
        const size_t r0 = (t == tiles - 1) ? (size_t)(M - G) : (size_t)t * G;
        int rc = pgq_bind_and_execute(e, q, d_in + r0 * K, wei, out + r0 * N, sc, nullptr);
        if (rc != 0) return rc;
    }
    return 0;
}

// Q4_0 f32-in variant: f32 input → bf16 staging → bf16 × u4 + K-grouped scale.
// Same u4+fp16-scale+zp path as laiath_onednn_prefill_dense_q4_0; only the
// input tensor is staged. Used by the dispatch arm when the DPAS GEMM is
// intentionally bypassed (e.g. A/B measurement or alignment fallback).
extern "C" LAIATH_API
int laiath_onednn_prefill_dense_q4_0_f32in(
    const void* scales_fp16,
    const void* qs,
    const float* input_f32, void* output_f32,
    int M, int N, int K)
{
    try {
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        const int bpr = K / QK4_0;
        size_t shuf_bytes = (size_t)N * (K / 2);
        size_t sc_kn_bytes = (size_t)bpr * N * sizeof(fp16);
        size_t ibytes      = (size_t)M * K * sizeof(bf16);
        uint8_t* scratch = pgq_scratch(q, shuf_bytes + sc_kn_bytes + ibytes + 64);
        if (!scratch) return -3;
        uint8_t* d_wei = scratch;
        bf16*    d_in  = (bf16*)(scratch + shuf_bytes + sc_kn_bytes);
        const size_t n_el = (size_t)M * K;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(n_el), [=](sycl::id<1> id) {
                size_t i = (size_t)id[0];
                d_in[i] = (bf16)input_f32[i];
            });
        });
        shuffle_q40(q, (const uint8_t*)qs, d_wei, N, K);
        fp16* sc_kn = pgq_get_or_build_scale_kn(q, (const fp16*)scales_fp16, N, bpr);
        if (!sc_kn) return -3;
        auto* e = pgq_get_or_build(PGQ_BF16_U4_SZ, M, K, N, QK4_0);
        if (!e) return -2;
        return pgq_bind_and_execute(e, q, d_in, d_wei, output_f32, sc_kn, pgq_eng().zp);
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq q4_0_f32in] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq q4_0_f32in] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq q4_0_f32in] unknown foreign exception\n"); return -2; }
}

// Q4_K prefill dense, f32-input variant: f32 input → bf16 scratch → bf16×bf16.
// Matches the existing `quant_matvec_batched_soa_kq` signature (f32 input).
extern "C" LAIATH_API
int laiath_onednn_prefill_dense_q4_k_f32in(
    const void* d, const void* dmin,
    const void* scales, const void* qs,
    const float* input_f32, void* output_f32,
    int M, int N, int K)
{
    try {
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        size_t wbytes = (size_t)N * K * sizeof(bf16);
        size_t ibytes = (size_t)M * K * sizeof(bf16);
        uint8_t* scratch = pgq_scratch(q, wbytes + ibytes + 64);
        if (!scratch) return -3;
        bf16* d_wei = (bf16*)scratch;
        bf16* d_in  = pgq_stage_input_f32_to_bf16(q, input_f32, scratch, wbytes, M, K);
        dequant_q4k_to_bf16(q, (const fp16*)d, (const fp16*)dmin,
                            (const uint8_t*)scales, (const uint8_t*)qs,
                            d_wei, N, K);
        auto* e = pgq_get_or_build(PGQ_BF16_BF16, M, K, N, 0);
        if (!e) return -2;
        return pgq_bind_and_execute(e, q, d_in, d_wei, output_f32, nullptr, nullptr);
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq q4_k_f32in] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq q4_k_f32in] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq q4_k_f32in] unknown foreign exception\n"); return -2; }
}

// Q5_K f32-in variant.
extern "C" LAIATH_API
int laiath_onednn_prefill_dense_q5_k_f32in(
    const void* d, const void* dmin,
    const void* scales, const void* qh, const void* qs,
    const float* input_f32, void* output_f32,
    int M, int N, int K)
{
    try {
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        size_t wbytes = (size_t)N * K * sizeof(bf16);
        size_t ibytes = (size_t)M * K * sizeof(bf16);
        uint8_t* scratch = pgq_scratch(q, wbytes + ibytes + 64);
        if (!scratch) return -3;
        bf16* d_wei = (bf16*)scratch;
        bf16* d_in  = pgq_stage_input_f32_to_bf16(q, input_f32, scratch, wbytes, M, K);
        dequant_q5k_to_bf16(q, (const fp16*)d, (const fp16*)dmin,
                            (const uint8_t*)scales, (const uint8_t*)qh, (const uint8_t*)qs,
                            d_wei, N, K);
        auto* e = pgq_get_or_build(PGQ_BF16_BF16, M, K, N, 0);
        if (!e) return -2;
        return pgq_bind_and_execute(e, q, d_in, d_wei, output_f32, nullptr, nullptr);
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq q5_k_f32in] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq q5_k_f32in] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq q5_k_f32in] unknown foreign exception\n"); return -2; }
}

// KD-18 (C-GRAIN-ALL, plan.md s18.22, DA-37): the Q6_K / Q8_0 dense entries
// below (q6_k_f32in, q8_0_f32in, q6_k, q8_0) take a trailing `grain`, the same
// parameter KD-16 gave laiath_onednn_prefill_dense_iq_f32in. It is a parameter
// and not a new entry so each format keeps one dequant / staging path:
//   grain == 0: the pre-KD-18 body, byte for byte (primitive keyed by M).
//   grain == G > 0: weight dequantised once per call (Q8_0: zero-copy s8 +
//               cached scale transpose), ONE cached (G, K, N) primitive over
//               ceil(M/G) tiles via pgq_grain_execute (row-invariant in M).
//   grain < 0, or grain > 0 with M, N or K <= 0: -4.
// Q6_K f32-in variant (bf16-scratch fallback).
extern "C" LAIATH_API
int laiath_onednn_prefill_dense_q6_k_f32in(
    const void* ql, const void* qh,
    const void* scales_i8, const void* d,
    const float* input_f32, void* output_f32,
    int M, int N, int K, int grain)
{
    try {
        if (grain < 0 || (grain > 0 && (M <= 0 || N <= 0 || K <= 0))) return -4;
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        if (grain > 0) {
            const int G = pgq_grain_override(grain);
            const size_t wbytes = (size_t)N * K * sizeof(bf16);
            const PgqGrainLayout L = pgq_grain_layout(wbytes, true, M, N, K, G);
            uint8_t* scratch = pgq_scratch(q, L.total);
            if (!scratch) return -3;
            bf16* d_wei = (bf16*)scratch;
            bf16* d_in  = pgq_stage_input_f32_to_bf16(q, input_f32, scratch, L.in_off, M, K);
            dequant_q6k_to_bf16(q, (const uint8_t*)ql, (const uint8_t*)qh,
                                (const int8_t*)scales_i8, (const fp16*)d,
                                d_wei, N, K);
            auto* e = pgq_get_or_build(PGQ_BF16_BF16, G, K, N, 0, true);
            if (!e) return -2;
            return pgq_grain_execute(e, q, d_in, d_wei, nullptr, (float*)output_f32,
                                     (float*)(scratch + L.out_off), M, N, K, G);
        }
        size_t wbytes = (size_t)N * K * sizeof(bf16);
        size_t ibytes = (size_t)M * K * sizeof(bf16);
        uint8_t* scratch = pgq_scratch(q, wbytes + ibytes + 64);
        if (!scratch) return -3;
        bf16* d_wei = (bf16*)scratch;
        bf16* d_in  = pgq_stage_input_f32_to_bf16(q, input_f32, scratch, wbytes, M, K);
        dequant_q6k_to_bf16(q, (const uint8_t*)ql, (const uint8_t*)qh,
                            (const int8_t*)scales_i8, (const fp16*)d,
                            d_wei, N, K);
        auto* e = pgq_get_or_build(PGQ_BF16_BF16, M, K, N, 0);
        if (!e) return -2;
        return pgq_bind_and_execute(e, q, d_in, d_wei, output_f32, nullptr, nullptr);
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq q6_k_f32in] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq q6_k_f32in] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq q6_k_f32in] unknown foreign exception\n"); return -2; }
}

// Q8_0 f32-in variant. Stages input, transposes scales, calls bf16×s8 matmul.
extern "C" LAIATH_API
int laiath_onednn_prefill_dense_q8_0_f32in(
    const void* scales_fp16, const void* values_i8,
    const float* input_f32, void* output_f32,
    int M, int N, int K, int grain)
{
    try {
        if (grain < 0 || (grain > 0 && (M <= 0 || N <= 0 || K <= 0))) return -4;
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        if (grain > 0) {
            const int G = pgq_grain_override(grain);
            if (!pgq_q8_woq() && K % 256 == 0) {
                const size_t wbytes = (size_t)N * K * sizeof(bf16);
                const PgqGrainLayout L = pgq_grain_layout(wbytes, true, M, N, K, G);
                uint8_t* scratch = pgq_scratch(q, L.total);
                if (!scratch) return -3;
                bf16* d_wei = (bf16*)scratch;
                bf16* d_in  = pgq_stage_input_f32_to_bf16(q, input_f32, scratch, L.in_off, M, K);
                dequant_q8_0_to_bf16(q, (const fp16*)scales_fp16, (const int8_t*)values_i8, d_wei, N, K);
                auto* e = pgq_get_or_build(PGQ_BF16_BF16, G, K, N, 0, true);
                if (!e) return -2;
                return pgq_grain_execute(e, q, d_in, d_wei, nullptr, (float*)output_f32,
                                         (float*)(scratch + L.out_off), M, N, K, G);
            }
            const PgqGrainLayout L = pgq_grain_layout(0, true, M, N, K, G);
            uint8_t* scratch = pgq_scratch(q, L.total);
            if (!scratch) return -3;
            bf16* d_in  = pgq_stage_input_f32_to_bf16(q, input_f32, scratch, L.in_off, M, K);
            fp16* sc_kn = pgq_get_or_build_scale_kn(q, (const fp16*)scales_fp16, N, K / QK8_0);
            if (!sc_kn) return -3;
            auto* e = pgq_get_or_build(PGQ_BF16_S8_SCALE, G, K, N, QK8_0, true);
            if (!e) return -2;
            return pgq_grain_execute(e, q, d_in, (void*)values_i8, sc_kn, (float*)output_f32,
                                     (float*)(scratch + L.out_off), M, N, K, G);
        }
        if (!pgq_q8_woq() && K % 256 == 0) {
            const size_t wbytes = ((size_t)N * K * sizeof(bf16) + 63) / 64 * 64;
            uint8_t* scratch = pgq_scratch(q, wbytes + (size_t)M * K * sizeof(bf16) + 64);
            if (!scratch) return -3;
            bf16* d_wei = (bf16*)scratch;
            bf16* d_in  = pgq_stage_input_f32_to_bf16(q, input_f32, scratch, wbytes, M, K);
            dequant_q8_0_to_bf16(q, (const fp16*)scales_fp16, (const int8_t*)values_i8, d_wei, N, K);
            auto* e = pgq_get_or_build(PGQ_BF16_BF16, M, K, N, 0);
            if (!e) return -2;
            return pgq_bind_and_execute(e, q, d_in, d_wei, output_f32, nullptr, nullptr);
        }
        const int bpr = K / QK8_0;
        size_t sc_kn_bytes = (size_t)bpr * N * sizeof(fp16);
        size_t ibytes      = (size_t)M * K * sizeof(bf16);
        uint8_t* scratch = pgq_scratch(q, sc_kn_bytes + ibytes + 64);
        if (!scratch) return -3;
        bf16* d_in  = pgq_stage_input_f32_to_bf16(q, input_f32, scratch, sc_kn_bytes, M, K);
        fp16* sc_kn = pgq_get_or_build_scale_kn(q, (const fp16*)scales_fp16, N, bpr);
        if (!sc_kn) return -3;
        auto* e = pgq_get_or_build(PGQ_BF16_S8_SCALE, M, K, N, QK8_0);
        if (!e) return -2;
        return pgq_bind_and_execute(e, q, d_in, (void*)values_i8, output_f32, sc_kn, nullptr);
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq q8_0_f32in] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq q8_0_f32in] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq q8_0_f32in] unknown foreign exception\n"); return -2; }
}

// PTQ1_0 (ggml 143) prefill GEMM, f32-in / f32-out (K2). Two steps on the shared
// in-order queue, no host sync: ESIMD unpack (28-B AoS -> s8 trits [N,K] + f16
// scales [K/128,N]) -> f32->bf16 input stage -> oneDNN bf16 x s8 + f16 group
// scale (GS=128), deterministic attribute mandatory (fmt 8, never relaxed).
// Return: 0 ok; -1 bad shape (output untouched); -2 scratch failed/misaligned;
// -3 oneDNN primitive build failed (incl. deterministic refused); -4 SYCL/oneDNN
// exception at execute; -10 oneDNN init failed. Non-zero => caller falls back.
// The public symbol laiath_esimd_gemm_ptq1_0 lives in the doubleGRF satellite
// (sycl/prefill_gemm_ptq1_0_lgrf.cpp): it runs a fused decode+DPAS kernel on
// long-K shapes and calls this function for every other shape.
extern "C" LAIATH_API
int laiath_esimd_gemm_ptq1_0_onednn(
    const uint8_t* packed, const float* input_f32, float* output_f32,
    int M, int N, int K)
{
    if (M <= 0 || N <= 0 || K <= 0 || (K % QK_PTQ1_0) != 0) return -1;
    try {
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        auto align256 = [](size_t x) { return (x + 255) & ~(size_t)255; };
        const int bpr = K / QK_PTQ1_0;
        const size_t wq_bytes = (size_t)N * K;
        const size_t sc_off   = align256(wq_bytes);
        const size_t sc_bytes = (size_t)bpr * N * sizeof(fp16);
        const size_t a_off    = align256(sc_off + sc_bytes);
        const size_t ibytes   = (size_t)M * K * sizeof(bf16);
        uint8_t* scratch = pgq_scratch(q, a_off + ibytes + 64);
        if (!scratch) return -2;
        if (((uintptr_t)scratch % 128) != 0) return -2;   // wq block_store needs 16-B alignment; 128 is conservative
        int8_t* d_wq = (int8_t*)scratch;
        fp16*   d_sc = (fp16*)(scratch + sc_off);
        pgq_unpack_ptq1_0(q, packed, d_wq, d_sc, N, K);
        bf16* d_in = pgq_stage_input_f32_to_bf16(q, input_f32, scratch, a_off, M, K);
        auto* e = pgq_get_or_build(PGQ_BF16_S8_SCALE_DET, M, K, N, QK_PTQ1_0);
        if (!e) return -3;
        int rc = pgq_bind_and_execute(e, q, d_in, d_wq, output_f32, d_sc, nullptr);
        return rc == 0 ? 0 : -4;
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq ptq1_0] %s\n", e.what()); return -4;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq ptq1_0] %s\n", e.what()); return -4; } catch (...) { std::fprintf(stderr, "[LAIATH pgq ptq1_0] unknown foreign exception\n"); return -4; }
}

// Shared pgq staging arena for LGRF-DLL kernels (same grow-only buffer the
// oneDNN paths use, pre-reserved by laiath_pgq_scratch_reserve). Valid until
// the next pgq call on the shared in-order queue. nullptr on init failure.
extern "C" LAIATH_API
uint8_t* laiath_pgq_staging_scratch(size_t need)
{
    try {
        if (pgq_ensure_onednn() != 0) return nullptr;
        return pgq_scratch(get_queue(), need);
    } catch (...) { return nullptr; }
}

// Current pgq staging arena generation (read-only; see g_pgq_gen). Equal values
// across two reads mean no pgq_scratch call / teardown happened in between.
extern "C" LAIATH_API
uint64_t laiath_pgq_staging_generation(void)
{
    return g_pgq_gen.load(std::memory_order_acquire);
}

// Q4_K prefill dense: dequant → bf16, bf16 × bf16.
extern "C" LAIATH_API
int laiath_onednn_prefill_dense_q4_k(
    const void* d, const void* dmin,
    const void* scales, const void* qs,
    const void* input_bf16, void* output_f32,
    int M, int N, int K)
{
    try {
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        size_t wbytes = (size_t)N * K * sizeof(bf16);
        uint8_t* scratch = pgq_scratch(q, wbytes);
        if (!scratch) return -3;
        bf16* d_wei = (bf16*)scratch;
        dequant_q4k_to_bf16(q, (const fp16*)d, (const fp16*)dmin,
                            (const uint8_t*)scales, (const uint8_t*)qs,
                            d_wei, N, K);
        auto* e = pgq_get_or_build(PGQ_BF16_BF16, M, K, N, 0);
        if (!e) return -2;
        return pgq_bind_and_execute(e, q, (void*)input_bf16, d_wei, output_f32, nullptr, nullptr);
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq q4_k] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq q4_k] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq q4_k] unknown foreign exception\n"); return -2; }
}

// Q4_K prefill dense, BF16 OUTPUT. Identical math to the f32-out variant
// (oneDNN accumulates the bf16×bf16 matmul in f32 internally); the ONLY
// difference is dst_md=bf16 so the f32 accumulator is truncated to bf16
// (round-to-nearest-even) ONCE at the final store — bit-equivalent to the
// f32-out path followed by a single sync_to_bf16. Used by the prefill GDN
// projection donor-bf16 path so qkv/gate are written at bf16 width.
extern "C" LAIATH_API
int laiath_onednn_prefill_dense_q4_k_bf16out(
    const void* d, const void* dmin,
    const void* scales, const void* qs,
    const void* input_bf16, void* output_bf16,
    int M, int N, int K)
{
    try {
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        size_t wbytes = (size_t)N * K * sizeof(bf16);
        uint8_t* scratch = pgq_scratch(q, wbytes);
        if (!scratch) return -3;
        bf16* d_wei = (bf16*)scratch;
        dequant_q4k_to_bf16(q, (const fp16*)d, (const fp16*)dmin,
                            (const uint8_t*)scales, (const uint8_t*)qs,
                            d_wei, N, K);
        auto* e = pgq_get_or_build(PGQ_BF16_BF16_OUT, M, K, N, 0);
        if (!e) return -2;
        return pgq_bind_and_execute(e, q, (void*)input_bf16, d_wei, output_bf16, nullptr, nullptr);
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq q4_k_bf16out] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq q4_k_bf16out] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq q4_k_bf16out] unknown foreign exception\n"); return -2; }
}

// Q5_K prefill dense.
extern "C" LAIATH_API
int laiath_onednn_prefill_dense_q5_k(
    const void* d, const void* dmin,
    const void* scales, const void* qh, const void* qs,
    const void* input_bf16, void* output_f32,
    int M, int N, int K)
{
    try {
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        size_t wbytes = (size_t)N * K * sizeof(bf16);
        uint8_t* scratch = pgq_scratch(q, wbytes);
        if (!scratch) return -3;
        bf16* d_wei = (bf16*)scratch;
        dequant_q5k_to_bf16(q, (const fp16*)d, (const fp16*)dmin,
                            (const uint8_t*)scales, (const uint8_t*)qh, (const uint8_t*)qs,
                            d_wei, N, K);
        auto* e = pgq_get_or_build(PGQ_BF16_BF16, M, K, N, 0);
        if (!e) return -2;
        return pgq_bind_and_execute(e, q, (void*)input_bf16, d_wei, output_f32, nullptr, nullptr);
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq q5_k] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq q5_k] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq q5_k] unknown foreign exception\n"); return -2; }
}

// Q6_K prefill dense (bf16 fallback — oneDNN 3.5 s8+GS=16 unsupported on Xe2).
extern "C" LAIATH_API
int laiath_onednn_prefill_dense_q6_k(
    const void* ql, const void* qh,
    const void* scales_i8, const void* d,
    const void* input_bf16, void* output_f32,
    int M, int N, int K, int grain)
{
    try {
        if (grain < 0 || (grain > 0 && (M <= 0 || N <= 0 || K <= 0))) return -4;
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        if (grain > 0) {
            // KD-18: see the note above laiath_onednn_prefill_dense_q6_k_f32in.
            // bf16 in: M >= G tiles read the caller's input in place; M < G
            // copies the M rows into the G-row staging region first.
            const int G = pgq_grain_override(grain);
            const size_t wbytes = (size_t)N * K * sizeof(bf16);
            const PgqGrainLayout L = pgq_grain_layout(wbytes, false, M, N, K, G);
            uint8_t* scratch = pgq_scratch(q, L.total);
            if (!scratch) return -3;
            bf16* d_wei = (bf16*)scratch;
            dequant_q6k_to_bf16(q, (const uint8_t*)ql, (const uint8_t*)qh,
                                (const int8_t*)scales_i8, (const fp16*)d,
                                d_wei, N, K);
            bf16* d_in = (bf16*)input_bf16;
            if (M < G) {
                d_in = (bf16*)(scratch + L.in_off);
                q.memcpy(d_in, input_bf16, (size_t)M * K * sizeof(bf16));
            }
            auto* e = pgq_get_or_build(PGQ_BF16_BF16, G, K, N, 0, true);
            if (!e) return -2;
            return pgq_grain_execute(e, q, d_in, d_wei, nullptr, (float*)output_f32,
                                     (float*)(scratch + L.out_off), M, N, K, G);
        }
        size_t wbytes = (size_t)N * K * sizeof(bf16);
        uint8_t* scratch = pgq_scratch(q, wbytes);
        if (!scratch) return -3;
        bf16* d_wei = (bf16*)scratch;
        dequant_q6k_to_bf16(q, (const uint8_t*)ql, (const uint8_t*)qh,
                            (const int8_t*)scales_i8, (const fp16*)d,
                            d_wei, N, K);
        auto* e = pgq_get_or_build(PGQ_BF16_BF16, M, K, N, 0);
        if (!e) return -2;
        return pgq_bind_and_execute(e, q, (void*)input_bf16, d_wei, output_f32, nullptr, nullptr);
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq q6_k] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq q6_k] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq q6_k] unknown foreign exception\n"); return -2; }
}

// Q6_K prefill dense, BF16 OUTPUT. See q4_k_bf16out note (f32 accum, single
// bf16 truncate at store).
extern "C" LAIATH_API
int laiath_onednn_prefill_dense_q6_k_bf16out(
    const void* ql, const void* qh,
    const void* scales_i8, const void* d,
    const void* input_bf16, void* output_bf16,
    int M, int N, int K)
{
    try {
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        size_t wbytes = (size_t)N * K * sizeof(bf16);
        uint8_t* scratch = pgq_scratch(q, wbytes);
        if (!scratch) return -3;
        bf16* d_wei = (bf16*)scratch;
        dequant_q6k_to_bf16(q, (const uint8_t*)ql, (const uint8_t*)qh,
                            (const int8_t*)scales_i8, (const fp16*)d,
                            d_wei, N, K);
        auto* e = pgq_get_or_build(PGQ_BF16_BF16_OUT, M, K, N, 0);
        if (!e) return -2;
        return pgq_bind_and_execute(e, q, (void*)input_bf16, d_wei, output_bf16, nullptr, nullptr);
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq q6_k_bf16out] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq q6_k_bf16out] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq q6_k_bf16out] unknown foreign exception\n"); return -2; }
}

// Q8_0 prefill dense: zero-copy s8 + K-grouped fp16 scale.
extern "C" LAIATH_API
int laiath_onednn_prefill_dense_q8_0(
    const void* scales_fp16,    // [N, K/32] fp16 SOA
    const void* values_i8,      // [N, K] s8 SOA
    const void* input_bf16,
    void* output_f32,
    int M, int N, int K, int grain)
{
    try {
        if (grain < 0 || (grain > 0 && (M <= 0 || N <= 0 || K <= 0))) return -4;
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        if (grain > 0) {
            // KD-18: see the note above laiath_onednn_prefill_dense_q6_k_f32in.
            const int G = pgq_grain_override(grain);
            if (!pgq_q8_woq() && K % 256 == 0) {
                const size_t wbytes = (size_t)N * K * sizeof(bf16);
                const PgqGrainLayout L = pgq_grain_layout(wbytes, false, M, N, K, G);
                uint8_t* scratch = pgq_scratch(q, L.total);
                if (!scratch) return -3;
                bf16* d_wei = (bf16*)scratch;
                dequant_q8_0_to_bf16(q, (const fp16*)scales_fp16, (const int8_t*)values_i8, d_wei, N, K);
                bf16* d_in = (bf16*)input_bf16;
                if (M < G) {
                    d_in = (bf16*)(scratch + L.in_off);
                    q.memcpy(d_in, input_bf16, (size_t)M * K * sizeof(bf16));
                }
                auto* e = pgq_get_or_build(PGQ_BF16_BF16, G, K, N, 0, true);
                if (!e) return -2;
                return pgq_grain_execute(e, q, d_in, d_wei, nullptr, (float*)output_f32,
                                         (float*)(scratch + L.out_off), M, N, K, G);
            }
            const PgqGrainLayout L = pgq_grain_layout(0, false, M, N, K, G);
            uint8_t* scratch = pgq_scratch(q, L.total);
            if (!scratch) return -3;
            fp16* sc_kn = pgq_get_or_build_scale_kn(q, (const fp16*)scales_fp16, N, K / QK8_0);
            if (!sc_kn) return -3;
            bf16* d_in = (bf16*)input_bf16;
            if (M < G) {
                d_in = (bf16*)(scratch + L.in_off);
                q.memcpy(d_in, input_bf16, (size_t)M * K * sizeof(bf16));
            }
            auto* e = pgq_get_or_build(PGQ_BF16_S8_SCALE, G, K, N, QK8_0, true);
            if (!e) return -2;
            return pgq_grain_execute(e, q, d_in, (void*)values_i8, sc_kn, (float*)output_f32,
                                     (float*)(scratch + L.out_off), M, N, K, G);
        }
        if (!pgq_q8_woq() && K % 256 == 0) {
            uint8_t* scratch = pgq_scratch(q, (size_t)N * K * sizeof(bf16) + 64);
            if (!scratch) return -3;
            bf16* d_wei = (bf16*)scratch;
            dequant_q8_0_to_bf16(q, (const fp16*)scales_fp16, (const int8_t*)values_i8, d_wei, N, K);
            auto* e = pgq_get_or_build(PGQ_BF16_BF16, M, K, N, 0);
            if (!e) return -2;
            return pgq_bind_and_execute(e, q, (void*)input_bf16, d_wei, output_f32, nullptr, nullptr);
        }
        const int bpr = K / QK8_0;
        size_t sc_kn_bytes = (size_t)bpr * N * sizeof(fp16);
        uint8_t* scratch = pgq_scratch(q, sc_kn_bytes + 64);
        if (!scratch) return -3;
        fp16* sc_kn = pgq_get_or_build_scale_kn(q, (const fp16*)scales_fp16, N, bpr);
        if (!sc_kn) return -3;
        auto* e = pgq_get_or_build(PGQ_BF16_S8_SCALE, M, K, N, QK8_0);
        if (!e) return -2;
        return pgq_bind_and_execute(e, q, (void*)input_bf16, (void*)values_i8, output_f32, sc_kn, nullptr);
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq q8_0] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq q8_0] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq q8_0] unknown foreign exception\n"); return -2; }
}

// Q5_K prefill dense, BF16 OUTPUT.
extern "C" LAIATH_API
int laiath_onednn_prefill_dense_q5_k_bf16out(
    const void* d, const void* dmin,
    const void* scales, const void* qh, const void* qs,
    const void* input_bf16, void* output_bf16,
    int M, int N, int K)
{
    try {
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        size_t wbytes = (size_t)N * K * sizeof(bf16);
        uint8_t* scratch = pgq_scratch(q, wbytes);
        if (!scratch) return -3;
        bf16* d_wei = (bf16*)scratch;
        dequant_q5k_to_bf16(q, (const fp16*)d, (const fp16*)dmin,
                            (const uint8_t*)scales, (const uint8_t*)qh, (const uint8_t*)qs,
                            d_wei, N, K);
        auto* e = pgq_get_or_build(PGQ_BF16_BF16_OUT, M, K, N, 0);
        if (!e) return -2;
        return pgq_bind_and_execute(e, q, (void*)input_bf16, d_wei, output_bf16, nullptr, nullptr);
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq q5_k_bf16out] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq q5_k_bf16out] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq q5_k_bf16out] unknown foreign exception\n"); return -2; }
}

// Q8_0 prefill dense, BF16 OUTPUT.
extern "C" LAIATH_API
int laiath_onednn_prefill_dense_q8_0_bf16out(
    const void* scales_fp16, const void* values_i8,
    const void* input_bf16, void* output_bf16,
    int M, int N, int K)
{
    try {
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        const int bpr = K / QK8_0;
        size_t sc_kn_bytes = (size_t)bpr * N * sizeof(fp16);
        uint8_t* scratch = pgq_scratch(q, sc_kn_bytes + 64);
        if (!scratch) return -3;
        fp16* sc_kn = pgq_get_or_build_scale_kn(q, (const fp16*)scales_fp16, N, bpr);
        if (!sc_kn) return -3;
        auto* e = pgq_get_or_build(PGQ_BF16_S8_SCALE_OUT, M, K, N, QK8_0);
        if (!e) return -2;
        return pgq_bind_and_execute(e, q, (void*)input_bf16, (void*)values_i8, output_bf16, sc_kn, nullptr);
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq q8_0_bf16out] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq q8_0_bf16out] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq q8_0_bf16out] unknown foreign exception\n"); return -2; }
}

// ═════════════════════════════════════════════════════════════════════════════
// MoE per-expert Option A oneDNN arm (nt > 64 per-expert path).
//
// Callers: `moe_forward_prefill_group_gemm` for experts with nt > 64.
// Input:   [nt, K] bf16, a slice of `moe_g_in_bf16` at offset `t0 * K`.
// Output:  [nt, N] bf16, a slice of `moe_g_{gate,up,down}_bf16` at offset `t0 * N`.
//
// Constraint (per user): ONE shared scratch buffer — re-dequant / nibble-shuffle
// / int8-pack on every call. No persistent preprocessed weight cache. Primitive
// cache is keyed on (fmt, nt, K, N, GS) — same nt value hits the cache across
// experts and across layers.
// ═════════════════════════════════════════════════════════════════════════════

// Q4_0 per-expert MoE: bf16 × u4 + K-grouped fp16 scale + shared zp=8 → bf16 out.
extern "C" LAIATH_API
int laiath_onednn_moe_expert_q4_0_bf16io(
    const void* scales_fp16,    // [N, K/32] fp16 for THIS expert
    const void* qs,             // [N, K/2]  u8 for THIS expert
    const void* input_bf16,     // [nt, K] bf16
    void* output_bf16,          // [nt, N] bf16
    int nt, int N, int K)
{
    try {
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        const int bpr = K / QK4_0;
        size_t shuf_bytes  = (size_t)N * (K / 2);
        size_t sc_kn_bytes = (size_t)bpr * N * sizeof(fp16);
        uint8_t* scratch = pgq_scratch(q, shuf_bytes + sc_kn_bytes + 64);
        if (!scratch) return -3;
        uint8_t* d_wei = scratch;
        fp16*    sc_kn = (fp16*)(scratch + shuf_bytes);
        shuffle_q40(q, (const uint8_t*)qs, d_wei, N, K);
        transpose_scale_nk_to_kn(q, (const fp16*)scales_fp16, sc_kn, N, bpr);
        auto* e = pgq_get_or_build(PGQ_MOE_BF16_U4_SZ, nt, K, N, QK4_0);
        if (!e) return -2;
        if (!pgq_eng().zp) return -3;  // zero-point buffer alloc failed in pgq_ensure_onednn
        using namespace dnnl;
        auto src = laiath_dnnl::usm_memory(e->src_md, *pgq_eng().eng, (void*)input_bf16);
        auto wei = laiath_dnnl::usm_memory(e->wei_md, *pgq_eng().eng, d_wei);
        auto dst = laiath_dnnl::usm_memory(e->dst_md, *pgq_eng().eng, output_bf16);
        auto sc  = laiath_dnnl::usm_memory(e->sc_md, *pgq_eng().eng, sc_kn);
        auto zp  = laiath_dnnl::usm_memory(e->zp_md, *pgq_eng().eng, pgq_eng().zp);
        laiath_dnnl::ExecArgs args{
            {DNNL_ARG_SRC, src}, {DNNL_ARG_WEIGHTS, wei}, {DNNL_ARG_DST, dst},
            {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, sc},
            {DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS, zp},
        };
        if (!pgq_add_scratchpad(e, q, args)) return -3;  // FIX 2: user scratchpad (no-op unless user-mode)
        args.execute(*e->prim, *pgq_eng().str);
        return 0;
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq moe_q4_0] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq moe_q4_0] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq moe_q4_0] unknown foreign exception\n"); return -2; }
}

// Q4_K per-expert MoE: dequant-to-bf16 + bf16×bf16 → bf16 out.
extern "C" LAIATH_API
int laiath_onednn_moe_expert_q4_k_bf16io(
    const void* d, const void* dmin,
    const void* scales, const void* qs,
    const void* input_bf16, void* output_bf16,
    int nt, int N, int K)
{
    try {
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        size_t wbytes = (size_t)N * K * sizeof(bf16);
        uint8_t* scratch = pgq_scratch(q, wbytes + 64);
        if (!scratch) return -3;
        bf16* d_wei = (bf16*)scratch;
        dequant_q4k_to_bf16(q, (const fp16*)d, (const fp16*)dmin,
                            (const uint8_t*)scales, (const uint8_t*)qs,
                            d_wei, N, K);
        auto* e = pgq_get_or_build(PGQ_MOE_BF16_BF16, nt, K, N, 0);
        if (!e) return -2;
        using namespace dnnl;
        auto src = laiath_dnnl::usm_memory(e->src_md, *pgq_eng().eng, (void*)input_bf16);
        auto wei = laiath_dnnl::usm_memory(e->wei_md, *pgq_eng().eng, d_wei);
        auto dst = laiath_dnnl::usm_memory(e->dst_md, *pgq_eng().eng, output_bf16);
        laiath_dnnl::ExecArgs args{
            {DNNL_ARG_SRC, src}, {DNNL_ARG_WEIGHTS, wei}, {DNNL_ARG_DST, dst}};
        if (!pgq_add_scratchpad(e, q, args)) return -3;  // FIX 2: user scratchpad (no-op unless user-mode)
        args.execute(*e->prim, *pgq_eng().str);
        return 0;
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq moe_q4_k] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq moe_q4_k] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq moe_q4_k] unknown foreign exception\n"); return -2; }
}

// R97n: MoE per-expert oneDNN matmul with PRE-DEQUANTED bf16 weight.
//
// Companion to laiath_dequant_q4k_to_bf16_grouped: caller dequants ALL
// active oneDNN-bound experts to a contiguous bf16 scratch in ONE
// kernel launch, then calls this for each expert's matmul. Skips the
// inline dequant (which was launched once per expert per layer per
// chunk = 169k+ launches at 16K chunk-512 prefill — see R97k notes).
//
// Caller is responsible for:
//   - allocating bf16 weight scratch big enough for `n_active` experts
//   - calling laiath_dequant_q[4|5]k_to_bf16_grouped to fill it
//   - passing the per-expert bf16 weight pointer (= scratch_base +
//     expert_offset) here for each matmul
//
// Same primitive cache key as the inline-dequant variant — no rebuild
// cost.
extern "C" LAIATH_API
int laiath_onednn_moe_expert_bf16_predequanted(
    const void* weight_bf16,
    const void* input_bf16,
    void*       output_bf16,
    int nt, int N, int K)
{
    try {
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        auto* e = pgq_get_or_build(PGQ_MOE_BF16_BF16, nt, K, N, 0);
        if (!e) return -2;
        using namespace dnnl;
        auto src = laiath_dnnl::usm_memory(e->src_md, *pgq_eng().eng, (void*)input_bf16);
        auto wei = laiath_dnnl::usm_memory(e->wei_md, *pgq_eng().eng, (void*)weight_bf16);
        auto dst = laiath_dnnl::usm_memory(e->dst_md, *pgq_eng().eng, output_bf16);
        laiath_dnnl::ExecArgs args{
            {DNNL_ARG_SRC, src}, {DNNL_ARG_WEIGHTS, wei}, {DNNL_ARG_DST, dst}};
        if (!pgq_add_scratchpad(e, q, args)) return -3;  // FIX 2: user scratchpad (no-op unless user-mode)
        args.execute(*e->prim, *pgq_eng().str);
        return 0;
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq moe_predequanted] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq moe_predequanted] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq moe_predequanted] unknown foreign exception\n"); return -2; }
}

// Q5_K per-expert MoE: dequant-to-bf16 + bf16×bf16 → bf16 out.
extern "C" LAIATH_API
int laiath_onednn_moe_expert_q5_k_bf16io(
    const void* d, const void* dmin,
    const void* scales, const void* qh, const void* qs,
    const void* input_bf16, void* output_bf16,
    int nt, int N, int K)
{
    try {
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        size_t wbytes = (size_t)N * K * sizeof(bf16);
        uint8_t* scratch = pgq_scratch(q, wbytes + 64);
        if (!scratch) return -3;
        bf16* d_wei = (bf16*)scratch;
        dequant_q5k_to_bf16(q, (const fp16*)d, (const fp16*)dmin,
                            (const uint8_t*)scales, (const uint8_t*)qh, (const uint8_t*)qs,
                            d_wei, N, K);
        auto* e = pgq_get_or_build(PGQ_MOE_BF16_BF16, nt, K, N, 0);
        if (!e) return -2;
        using namespace dnnl;
        auto src = laiath_dnnl::usm_memory(e->src_md, *pgq_eng().eng, (void*)input_bf16);
        auto wei = laiath_dnnl::usm_memory(e->wei_md, *pgq_eng().eng, d_wei);
        auto dst = laiath_dnnl::usm_memory(e->dst_md, *pgq_eng().eng, output_bf16);
        laiath_dnnl::ExecArgs args{
            {DNNL_ARG_SRC, src}, {DNNL_ARG_WEIGHTS, wei}, {DNNL_ARG_DST, dst}};
        if (!pgq_add_scratchpad(e, q, args)) return -3;  // FIX 2: user scratchpad (no-op unless user-mode)
        args.execute(*e->prim, *pgq_eng().str);
        return 0;
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq moe_q5_k] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq moe_q5_k] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq moe_q5_k] unknown foreign exception\n"); return -2; }
}

// Q5_1 per-expert MoE: dequant-to-bf16 + bf16×bf16 → bf16 out.
// Mirror of `laiath_onednn_moe_expert_q5_k_bf16io` for Gemma 4's down
// projection (layers 0..28). Q5_1 has no native oneDNN s8/u4+K-grouped
// path, so dequant-then-bf16-matmul is the lift.
extern "C" LAIATH_API
int laiath_onednn_moe_expert_q5_1_bf16io(
    const void* d, const void* m,
    const void* qh, const void* qs,
    const void* input_bf16, void* output_bf16,
    int nt, int N, int K)
{
    try {
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        size_t wbytes = (size_t)N * K * sizeof(bf16);
        uint8_t* scratch = pgq_scratch(q, wbytes + 64);
        if (!scratch) return -3;
        bf16* d_wei = (bf16*)scratch;
        dequant_q5_1_to_bf16(q, (const fp16*)d, (const fp16*)m,
                             (const uint8_t*)qh, (const uint8_t*)qs,
                             d_wei, N, K);
        auto* e = pgq_get_or_build(PGQ_MOE_BF16_BF16, nt, K, N, 0);
        if (!e) return -2;
        using namespace dnnl;
        auto src = laiath_dnnl::usm_memory(e->src_md, *pgq_eng().eng, (void*)input_bf16);
        auto wei = laiath_dnnl::usm_memory(e->wei_md, *pgq_eng().eng, d_wei);
        auto dst = laiath_dnnl::usm_memory(e->dst_md, *pgq_eng().eng, output_bf16);
        laiath_dnnl::ExecArgs args{
            {DNNL_ARG_SRC, src}, {DNNL_ARG_WEIGHTS, wei}, {DNNL_ARG_DST, dst}};
        if (!pgq_add_scratchpad(e, q, args)) return -3;  // FIX 2: user scratchpad (no-op unless user-mode)
        args.execute(*e->prim, *pgq_eng().str);
        return 0;
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq moe_q5_1] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq moe_q5_1] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq moe_q5_1] unknown foreign exception\n"); return -2; }
}

// Q6_K per-expert MoE: dequant-to-bf16 + bf16×bf16 → bf16 out. bf16 fallback,
// same reason as dense q6_k (oneDNN 3.5 bf16×s8 + GS=16 unsupported on Xe2).
extern "C" LAIATH_API
int laiath_onednn_moe_expert_q6_k_bf16io(
    const void* ql, const void* qh,
    const void* scales_i8, const void* d,
    const void* input_bf16, void* output_bf16,
    int nt, int N, int K)
{
    try {
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        size_t wbytes = (size_t)N * K * sizeof(bf16);
        uint8_t* scratch = pgq_scratch(q, wbytes + 64);
        if (!scratch) return -3;
        bf16* d_wei = (bf16*)scratch;
        dequant_q6k_to_bf16(q, (const uint8_t*)ql, (const uint8_t*)qh,
                            (const int8_t*)scales_i8, (const fp16*)d,
                            d_wei, N, K);
        auto* e = pgq_get_or_build(PGQ_MOE_BF16_BF16, nt, K, N, 0);
        if (!e) return -2;
        using namespace dnnl;
        auto src = laiath_dnnl::usm_memory(e->src_md, *pgq_eng().eng, (void*)input_bf16);
        auto wei = laiath_dnnl::usm_memory(e->wei_md, *pgq_eng().eng, d_wei);
        auto dst = laiath_dnnl::usm_memory(e->dst_md, *pgq_eng().eng, output_bf16);
        laiath_dnnl::ExecArgs args{
            {DNNL_ARG_SRC, src}, {DNNL_ARG_WEIGHTS, wei}, {DNNL_ARG_DST, dst}};
        if (!pgq_add_scratchpad(e, q, args)) return -3;  // FIX 2: user scratchpad (no-op unless user-mode)
        args.execute(*e->prim, *pgq_eng().str);
        return 0;
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq moe_q6_k] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq moe_q6_k] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq moe_q6_k] unknown foreign exception\n"); return -2; }
}

// Q8_0 per-expert MoE: bf16 × s8 + K-grouped fp16 scale → bf16 out. Native to
// oneDNN — only scale transpose [N, K/32] → [K/32, N] needed per call.
extern "C" LAIATH_API
int laiath_onednn_moe_expert_q8_0_bf16io(
    const void* scales_fp16,    // [N, K/32] fp16 for THIS expert
    const void* values_i8,      // [N, K] s8 for THIS expert
    const void* input_bf16, void* output_bf16,
    int nt, int N, int K)
{
    try {
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        const int bpr = K / QK8_0;
        size_t sc_kn_bytes = (size_t)bpr * N * sizeof(fp16);
        uint8_t* scratch = pgq_scratch(q, sc_kn_bytes + 64);
        if (!scratch) return -3;
        fp16* sc_kn = (fp16*)scratch;
        transpose_scale_nk_to_kn(q, (const fp16*)scales_fp16, sc_kn, N, bpr);
        auto* e = pgq_get_or_build(PGQ_MOE_BF16_S8_SCALE, nt, K, N, QK8_0);
        if (!e) return -2;
        using namespace dnnl;
        auto src = laiath_dnnl::usm_memory(e->src_md, *pgq_eng().eng, (void*)input_bf16);
        auto wei = laiath_dnnl::usm_memory(e->wei_md, *pgq_eng().eng, (void*)values_i8);
        auto dst = laiath_dnnl::usm_memory(e->dst_md, *pgq_eng().eng, output_bf16);
        auto sc  = laiath_dnnl::usm_memory(e->sc_md, *pgq_eng().eng, sc_kn);
        laiath_dnnl::ExecArgs args{
            {DNNL_ARG_SRC, src}, {DNNL_ARG_WEIGHTS, wei}, {DNNL_ARG_DST, dst},
            {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, sc}};
        if (!pgq_add_scratchpad(e, q, args)) return -3;  // FIX 2: user scratchpad (no-op unless user-mode)
        args.execute(*e->prim, *pgq_eng().str);
        return 0;
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq moe_q8_0] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq moe_q8_0] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq moe_q8_0] unknown foreign exception\n"); return -2; }
}

// R97k: grouped Q4_K dequant for MoE.
//
// Replaces N separate dequant_q4k_to_bf16 launches (one per expert) with
// ONE launch processing all experts in the routed `onednn_experts` list.
//
// Inputs (all USM device pointers):
//   d_arr/dmin_arr/sc_arr/qs_arr  — per-expert weight base pointers
//   out_arr                       — per-expert output bf16 base pointers
//                                   (caller pre-computes contiguous layout)
//   n_experts                     — number of entries in the arrays
//   N, K                          — shape (assumed identical per expert,
//                                   true for Qwen3.6: gate=up={N=512,K=2048},
//                                   down={N=2048,K=512})
//
// Layout: each expert gets [N, K] bf16 written to *out_arr[e].
extern "C" LAIATH_API
int laiath_dequant_q4k_to_bf16_grouped(
    const fp16** d_arr,
    const fp16** dmin_arr,
    const uint8_t** sc_arr,
    const uint8_t** qs_arr,
    bf16** out_arr,
    int n_experts, int N, int K)
{
    if (n_experts <= 0 || N <= 0 || K <= 0 || (K % QK_K) != 0) return -1;
    try {
        auto& q = get_queue();
        const int bpr = K / QK_K;
        const size_t per_expert = (size_t)N * bpr;
        const size_t total = (size_t)n_experts * per_expert;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(total),
                [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                using namespace esimd_ns;
                size_t tid = (size_t)id[0];
                int e = (int)(tid / per_expert);
                size_t inner = tid - (size_t)e * per_expert;
                int n = (int)(inner / bpr);
                int b = (int)(inner % bpr);
                const fp16* d_p   = d_arr[e]    + (size_t)n * bpr + b;
                const fp16* dm_p  = dmin_arr[e] + (size_t)n * bpr + b;
                const uint8_t* sc_p = sc_arr[e] + ((size_t)n * bpr + b) * 12;
                const uint8_t* qs_p = qs_arr[e] + ((size_t)n * bpr + b) * 128;
                bf16* o_p = out_arr[e] + (size_t)n * K + (size_t)b * QK_K;
                const float d = (float)(*d_p);
                const float dmin = (float)(*dm_p);
                float sc_sub[8], mn_sub[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j < 4) {
                        sc_sub[j] = (float)(sc_p[j] & 0x3F);
                        mn_sub[j] = (float)(sc_p[j+4] & 0x3F);
                    } else {
                        sc_sub[j] = (float)((sc_p[j+4] & 0x0F) | ((sc_p[j-4] >> 6) << 4));
                        mn_sub[j] = (float)((sc_p[j+4] >> 4)   | ((sc_p[j  ] >> 6) << 4));
                    }
                }
                simd<uint8_t, 128> qs_v = block_load<uint8_t, 128>(qs_p);
                simd<bf16, 256> w;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    auto chunk = qs_v.select<32, 1>(c * 32);
                    simd<uint8_t, 32> lo = chunk & (uint8_t)0x0F;
                    simd<uint8_t, 32> hi = chunk >> 4;
                    const int is_lo = 2*c, is_hi = 2*c+1;
                    const float dsl = d * sc_sub[is_lo];
                    const float dml = dmin * mn_sub[is_lo];
                    const float dsh = d * sc_sub[is_hi];
                    const float dmh = dmin * mn_sub[is_hi];
                    simd<float, 32> lo_f = lo;
                    simd<float, 32> hi_f = hi;
                    w.select<32, 1>(is_lo * 32) = lo_f * dsl - dml;
                    w.select<32, 1>(is_hi * 32) = hi_f * dsh - dmh;
                }
                block_store<bf16, 256>(o_p, w);
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] dequant_q4k_grouped error: %s\n", e.what());
        return -2;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] dequant_q4k_grouped error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] dequant_q4k_grouped unknown foreign exception\n");
        return -3;
    }
}

// R97k: grouped Q5_K dequant for MoE. Same structure as Q4_K but with qh nibble.
extern "C" LAIATH_API
int laiath_dequant_q5k_to_bf16_grouped(
    const fp16** d_arr,
    const fp16** dmin_arr,
    const uint8_t** sc_arr,
    const uint8_t** qh_arr,
    const uint8_t** qs_arr,
    bf16** out_arr,
    int n_experts, int N, int K)
{
    if (n_experts <= 0 || N <= 0 || K <= 0 || (K % QK_K) != 0) return -1;
    try {
        auto& q = get_queue();
        const int bpr = K / QK_K;
        const size_t per_expert = (size_t)N * bpr;
        const size_t total = (size_t)n_experts * per_expert;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(total),
                [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                using namespace esimd_ns;
                size_t tid = (size_t)id[0];
                int e = (int)(tid / per_expert);
                size_t inner = tid - (size_t)e * per_expert;
                int n = (int)(inner / bpr);
                int b = (int)(inner % bpr);
                const fp16* d_p   = d_arr[e]    + (size_t)n * bpr + b;
                const fp16* dm_p  = dmin_arr[e] + (size_t)n * bpr + b;
                const uint8_t* sc_p = sc_arr[e] + ((size_t)n * bpr + b) * 12;
                const uint8_t* qh_p = qh_arr[e] + ((size_t)n * bpr + b) * 32;
                const uint8_t* qs_p = qs_arr[e] + ((size_t)n * bpr + b) * 128;
                bf16* o_p = out_arr[e] + (size_t)n * K + (size_t)b * QK_K;
                const float d = (float)(*d_p);
                const float dmin = (float)(*dm_p);
                float sc_sub[8], mn_sub[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j < 4) {
                        sc_sub[j] = (float)(sc_p[j] & 0x3F);
                        mn_sub[j] = (float)(sc_p[j+4] & 0x3F);
                    } else {
                        sc_sub[j] = (float)((sc_p[j+4] & 0x0F) | ((sc_p[j-4] >> 6) << 4));
                        mn_sub[j] = (float)((sc_p[j+4] >> 4)   | ((sc_p[j  ] >> 6) << 4));
                    }
                }
                simd<uint8_t, 128> qs_v = block_load<uint8_t, 128>(qs_p);
                simd<uint8_t, 32>  qh_v = block_load<uint8_t, 32> (qh_p);
                simd<bf16, 256> w;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    auto qs_chunk = qs_v.select<32, 1>(c * 32);
                    simd<uint8_t, 32> lo_nib = qs_chunk & (uint8_t)0x0F;
                    simd<uint8_t, 32> hi_nib = qs_chunk >> 4;
                    simd<uint8_t, 32> qh_lo = (qh_v >> (2*c    )) & (uint8_t)0x01;
                    simd<uint8_t, 32> qh_hi = (qh_v >> (2*c + 1)) & (uint8_t)0x01;
                    simd<uint8_t, 32> w_lo_u = lo_nib | simd<uint8_t, 32>(qh_lo << 4);
                    simd<uint8_t, 32> w_hi_u = hi_nib | simd<uint8_t, 32>(qh_hi << 4);
                    int is_lo = 2*c, is_hi = 2*c + 1;
                    const float dsl = d * sc_sub[is_lo];
                    const float dml = dmin * mn_sub[is_lo];
                    const float dsh = d * sc_sub[is_hi];
                    const float dmh = dmin * mn_sub[is_hi];
                    simd<float, 32> w_lo_f = w_lo_u;
                    simd<float, 32> w_hi_f = w_hi_u;
                    w.select<32, 1>(is_lo * 32) = w_lo_f * dsl - dml;
                    w.select<32, 1>(is_hi * 32) = w_hi_f * dsh - dmh;
                }
                block_store<bf16, 256>(o_p, w);
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] dequant_q5k_grouped error: %s\n", e.what());
        return -2;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] dequant_q5k_grouped error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] dequant_q5k_grouped unknown foreign exception\n");
        return -3;
    }
}

// ─── FIX 1: pre-reserve the PGQ arenas at engine init ─────────────────────────
// Call ONCE at startup (BEFORE any bf16-donor shrink fragments the USM heap)
// with the max chunk-4096 staging need. This grows g_pgq_scratch to its final
// size up front so pgq_scratch() never does a free-then-bigger-malloc mid-
// prefill (the realloc that fails under fragmentation -> OUT_OF_RESOURCES).
//
// max_staging_bytes : largest pgq_scratch() need across all dense GEMMs at
//                     M=4096 — dominated by M*K*sizeof(bf16) for the widest K,
//                     plus the K-grouped scale transpose (bpr*N*2). The engine
//                     computes this from its projection dims; pass a generous
//                     upper bound (over-reserving a few MB is harmless, it is
//                     freed at process exit).
// max_dnnl_scratch_bytes : optional hint for the oneDNN user-scratchpad arena
//                     (FIX 2). 0 = let it grow lazily on first dense GEMM
//                     (still pre-shrink if init runs before the donor shrink).
//                     oneDNN matmul scratchpad for these shapes is small
//                     (typically << staging), so a few MB hint suffices.
// Returns 0 on success, -1 if either malloc failed.
extern "C" LAIATH_API
int laiath_pgq_scratch_reserve(size_t max_staging_bytes, size_t max_dnnl_scratch_bytes) {
    try {
        auto& q = get_queue();
        std::lock_guard<std::mutex> g(pgq_scr().mtx);
        if (max_staging_bytes > 0) {
            if (!pgq_scratch_locked(q, max_staging_bytes)) return -1;
        }
        if (max_dnnl_scratch_bytes > 0) {
            if (!pgq_dnnl_scratch_locked(q, max_dnnl_scratch_bytes)) return -1;
        }
        std::fprintf(stderr,
            "[LAIATH] pgq scratch reserved: staging=%zu MB, dnnl-scratch=%zu MB\n",
            pgq_scr().scratch_bytes >> 20, pgq_scr().dnnl_scratch_bytes >> 20);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] pgq_scratch_reserve error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] pgq_scratch_reserve error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] pgq_scratch_reserve unknown foreign exception\n");
        return -3;
    }
}

// ─── IQ4_XS / IQ4_NL / IQ3_S dense prefill (plan.md s7 row K3) ───────────────
// existing-entry-considered: same pgq path as the K-quant *_f32in entries
// above (f32 input staged to bf16, weights dequantised to bf16 in the shared
// pgq scratch, cached PGQ_BF16_BF16 oneDNN matmul); only the block decoder
// differs, and it lives in dequant_matvec_iq.cpp (laiath_iq_dequant_launch).
// One entry for the three formats, selected by the ggml dtype id.
// Returns -4 when the bf16 weight staging would exceed kPgqIqMaxWeightBytes
// (e.g. a 248320-row lm_head) or the shape/dtype is not an IQ layout: the
// caller then keeps the per-token GEMV loop.
int laiath_iq_dequant_launch(sycl::queue& q, int dtype, const void* packed, const int32_t* ids,
                             void* out, bool out_bf16, int nrows_out, int nrows_src, int ncols);

static constexpr size_t kPgqIqMaxWeightBytes = (size_t)256 << 20;

// KD-16 (C-GRAIN, plan.md s18.19): the existing entry was extended by the
// `grain` parameter instead of adding a second FFI, so there is one dequant /
// staging path to keep in sync.
//   grain == 0: legacy, one primitive keyed by M (the result of a row depends
//               on M, because oneDNN picks its kernel per shape).
//   grain == G > 0: ONE cached primitive of shape (G, K, N) for every call.
//     The weight is dequantised to bf16 once per call and shared by all tiles.
//     M >= G: tiles start at rows 0, G, 2G, ... and the last tile starts at
//             M - G, so it overlaps the previous one; the overlapped rows are
//             written again with the same bits (row-position invariance, the
//             U-K1 property). Every tile reads and writes rows inside [0, M):
//             no padding and no write past M.
//     M <  G: one tile, input zero-padded to G rows in the staging scratch;
//             the GEMM writes a G-row f32 scratch tile and only the M valid
//             rows are copied to output_f32.
//   A row's output then depends only on its own input row, never on M, the
//   call's start row or the row's position in a tile.
// rc -4 semantics are unchanged (staging cap, non-IQ shape); grain < 0 is -4.
extern "C" LAIATH_API
int laiath_onednn_prefill_dense_iq_f32in(
    int dtype, const void* packed,
    const float* input_f32, void* output_f32,
    int M, int N, int K, int grain)
{
    try {
        if (M <= 0 || N <= 0 || K <= 0 || grain < 0) return -4;
        size_t wbytes = (size_t)N * K * sizeof(bf16);
        if (wbytes > kPgqIqMaxWeightBytes) return -4;
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        if (grain == 0) {
            size_t ibytes = (size_t)M * K * sizeof(bf16);
            uint8_t* scratch = pgq_scratch(q, wbytes + ibytes + 64);
            if (!scratch) return -3;
            bf16* d_wei = (bf16*)scratch;
            int rc = laiath_iq_dequant_launch(q, dtype, packed, nullptr, d_wei, true, N, N, K);
            if (rc != 0) return rc;
            bf16* d_in  = pgq_stage_input_f32_to_bf16(q, input_f32, scratch, wbytes, M, K);
            auto* e = pgq_get_or_build(PGQ_BF16_BF16, M, K, N, 0);
            if (!e) return -2;
            return pgq_bind_and_execute(e, q, d_in, d_wei, output_f32, nullptr, nullptr);
        }
        const int G = pgq_grain_override(grain);
        const PgqGrainLayout L = pgq_grain_layout(wbytes, true, M, N, K, G);
        uint8_t* scratch = pgq_scratch(q, L.total);
        if (!scratch) return -3;
        bf16* d_wei = (bf16*)scratch;
        int rc = laiath_iq_dequant_launch(q, dtype, packed, nullptr, d_wei, true, N, N, K);
        if (rc != 0) return rc;
        bf16* d_in = pgq_stage_input_f32_to_bf16(q, input_f32, scratch, L.in_off, M, K);
        auto* e = pgq_get_or_build(PGQ_BF16_BF16, G, K, N, 0, true);
        if (!e) return -2;
        // Tiling shared with the KD-18 entries (pgq_grain_execute; the M < G
        // tail's padded rows stay in the scratch tile and are never copied out).
        return pgq_grain_execute(e, q, d_in, d_wei, nullptr, (float*)output_f32,
                                 (float*)(scratch + L.out_off), M, N, K, G);
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq iq_f32in] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq iq_f32in] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq iq_f32in] unknown foreign exception\n"); return -2; }
}

// qwen4moe prefill shared-expert down with the sigmoid gate fused (glue agent; LAIATH_Q4M_SHEXP_GLUE != 0):
//   dst[m, n] = dst[m, n] + row_scale[m] * sum_k in_bf16[m, k] * W(n, k)
// W = Q8_0 SOA dequantised to bf16 (the laiath_onednn_prefill_dense_q8_0 non-WOQ arm, K % 256 == 0), oneDNN
// post-ops binary_mul (src1 {M, 1} f32, per-row broadcast) then sum (scale 1): replaces the f32 down output +
// laiath_scaled_add_ptr_m. Deterministic kernel requested (no atomic split-K with the sum post-op).
// -4 bad args, -5 WOQ arm / K % 256 != 0 (caller keeps the old chain).
struct PgqRsEntry {
    std::unique_ptr<dnnl::matmul::primitive_desc> pd;
    std::unique_ptr<dnnl::matmul> prim;
    dnnl::memory::desc src_md, wei_md, dst_md, s1_md, sp_md;
    size_t sp_bytes = 0;
};
// Per context (RT-6), as PgqCacheState: created after PgqEngState, released before it.
struct PgqRsCacheState {
    std::unordered_map<PgqKey, std::unique_ptr<PgqRsEntry>, PgqKeyHash> cache;
    std::mutex mtx;
    dnnl::engine* built_eng = nullptr;
    void mc_release(LaiathExecCtx*) { cache.clear(); }
};
static PgqRsCacheState g_pgq_rs_single;
static inline PgqRsCacheState& pgq_rs() {
    LaiathExecCtx* c = laiath_exec_tls_ctx;
    return c ? laiath_exec_ext<PgqRsCacheState>(c, &g_pgq_rs_single) : g_pgq_rs_single;
}

// q4m-dec-H4 (LAIATH_H_MOE_DEFER): sum = false -> the same primitive without the sum post-op (dst = row_scale * GEMM,
// key 101): with dst = C beforehand, the sum(1.0) form gives fl(C + S) bit for bit (checked at m 4096/3860/2204), so the
// MoE combine can add S itself later (hc_combine_norm_moe_impl).
static int pgq_q8_0_rowscale(const void* scales_fp16, const void* values_i8, const void* input_bf16,
                             float* dst_f32, const float* row_scale, int M, int N, int K, bool sum);

extern "C" LAIATH_API
int laiath_onednn_prefill_dense_q8_0_rowscale_acc(
    const void* scales_fp16, const void* values_i8, const void* input_bf16,
    float* dst_f32, const float* row_scale, int M, int N, int K)
{
    return pgq_q8_0_rowscale(scales_fp16, values_i8, input_bf16, dst_f32, row_scale, M, N, K, true);
}

extern "C" LAIATH_API
int laiath_onednn_prefill_dense_q8_0_rowscale_set(
    const void* scales_fp16, const void* values_i8, const void* input_bf16,
    float* dst_f32, const float* row_scale, int M, int N, int K)
{
    return pgq_q8_0_rowscale(scales_fp16, values_i8, input_bf16, dst_f32, row_scale, M, N, K, false);
}

static int pgq_q8_0_rowscale(const void* scales_fp16, const void* values_i8, const void* input_bf16,
                             float* dst_f32, const float* row_scale, int M, int N, int K, bool sum)
{
    try {
        if (!scales_fp16 || !values_i8 || !input_bf16 || !dst_f32 || !row_scale || M <= 0 || N <= 0 || K <= 0)
            return -4;
        if (pgq_q8_woq() || K % 256 != 0) return -5;
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        using namespace dnnl;
        PgqRsEntry* e = nullptr;
        {
            auto& cs = pgq_rs();
            std::lock_guard<std::mutex> g(cs.mtx);
            // A stale context drops g_pgq_cache; this cache is keyed on the engine pointer's lifetime the same way.
            if (cs.built_eng != pgq_eng().eng) { cs.cache.clear(); cs.built_eng = pgq_eng().eng; }
            PgqKey k{sum ? 100 : 101, M, K, N, 0, true};
            auto it = cs.cache.find(k);
            if (it != cs.cache.end()) {
                e = it->second.get();
            } else {
                auto ne = std::make_unique<PgqRsEntry>();
                ne->src_md = memory::desc({M, K}, memory::data_type::bf16, memory::format_tag::ab);
                ne->wei_md = memory::desc({K, N}, memory::data_type::bf16, memory::format_tag::ba);
                ne->dst_md = memory::desc({M, N}, memory::data_type::f32, memory::format_tag::ab);
                ne->s1_md  = memory::desc({M, 1}, memory::data_type::f32, memory::format_tag::ab);
                primitive_attr attr;
                attr.set_fpmath_mode(fpmath_mode::strict, true);
                attr.set_scratchpad_mode(scratchpad_mode::user);
                attr.set_deterministic(true);
                post_ops po;
                po.append_binary(algorithm::binary_mul, ne->s1_md);
                if (sum) po.append_sum(1.0f);
                attr.set_post_ops(po);
                ne->pd = std::make_unique<matmul::primitive_desc>(*pgq_eng().eng, ne->src_md, ne->wei_md, ne->dst_md, attr);
                ne->prim = std::make_unique<matmul>(*ne->pd);
                ne->sp_md = ne->pd->scratchpad_desc();
                ne->sp_bytes = ne->sp_md.get_size();
                e = ne.get();
                cs.cache.emplace(k, std::move(ne));
            }
        }
        const size_t wbytes = ((size_t)N * K * sizeof(bf16) + 63) / 64 * 64;
        uint8_t* scratch = pgq_scratch(q, wbytes + 64);
        if (!scratch) return -3;
        bf16* d_wei = (bf16*)scratch;
        dequant_q8_0_to_bf16(q, (const fp16*)scales_fp16, (const int8_t*)values_i8, d_wei, N, K);
        auto mk = [&](const memory::desc& md, const void* p) {
            return sycl_interop::make_memory(md, *pgq_eng().eng, sycl_interop::memory_kind::usm, const_cast<void*>(p));
        };
        std::unordered_map<int, memory> args{
            {DNNL_ARG_SRC, mk(e->src_md, input_bf16)}, {DNNL_ARG_WEIGHTS, mk(e->wei_md, d_wei)},
            {DNNL_ARG_DST, mk(e->dst_md, dst_f32)},
            {DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1, mk(e->s1_md, row_scale)}};
        if (e->sp_bytes) {
            uint8_t* sp;
            { std::lock_guard<std::mutex> g(pgq_scr().mtx); sp = pgq_dnnl_scratch_locked(q, e->sp_bytes); }
            if (!sp) return -3;
            args.emplace(DNNL_ARG_SCRATCHPAD, mk(e->sp_md, sp));
        }
        e->prim->execute(*pgq_eng().str, args);
        return 0;
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq q8_0_rowscale_acc] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq q8_0_rowscale_acc] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq q8_0_rowscale_acc] unknown foreign exception\n"); return -2; }
}

// qwen4moe prefill pair GEMM (gemm agent; LAIATH_Q4M_PAIR_GEMM != 0): two Q8_0 SOA projections of the SAME bf16
// input with the same N x K (shared-expert gate / up) as ONE oneDNN batched matmul (src broadcast over the batch,
// weights dequantised side by side, dst batch stride = out1 - out0). Same attrs as the single non-grain arm of
// laiath_onednn_prefill_dense_q8_0 (strict fpmath, user scratchpad, deterministic unless
// LAIATH_PREFILL_ONEDNN_DETERMINISTIC=0, same pgq_want_det switch incl. the C-DET force). Standalone check (m 2548, K 2048, N 512): bit-identical to the two
// single GEMMs, 84 -> 66 us. -4 bad args, -5 not applicable (WOQ arm, K % 256, out1 - out0 < M * N, or not a
// multiple of the element size): the caller keeps the two single calls.
struct PgqPairEntry {
    std::unique_ptr<dnnl::matmul::primitive_desc> pd;
    std::unique_ptr<dnnl::matmul> prim;
    dnnl::memory::desc src_md, wei_md, dst_md, sp_md;
    size_t sp_bytes = 0;
};
// Per context (RT-6), as PgqCacheState: created after PgqEngState, released before it.
struct PgqPairCacheState {
    std::unordered_map<PgqKey, std::unique_ptr<PgqPairEntry>, PgqKeyHash> cache;
    std::mutex mtx;
    dnnl::engine* built_eng = nullptr;
    void mc_release(LaiathExecCtx*) { cache.clear(); }
};
static PgqPairCacheState g_pgq_pair_single;
static inline PgqPairCacheState& pgq_pair() {
    LaiathExecCtx* c = laiath_exec_tls_ctx;
    return c ? laiath_exec_ext<PgqPairCacheState>(c, &g_pgq_pair_single) : g_pgq_pair_single;
}

extern "C" LAIATH_API
int laiath_onednn_prefill_dense_q8_0_pair(
    const void* scales0_fp16, const void* values0_i8, const void* scales1_fp16, const void* values1_i8,
    const void* input_bf16, float* out0_f32, float* out1_f32, int M, int N, int K)
{
    try {
        if (!scales0_fp16 || !values0_i8 || !scales1_fp16 || !values1_i8 || !input_bf16 || !out0_f32 || !out1_f32
            || M <= 0 || N <= 0 || K <= 0)
            return -4;
        if (pgq_q8_woq() || K % 256 != 0) return -5;
        const long long ds = (long long)(out1_f32 - out0_f32);
        if (ds < (long long)M * N || ds > (long long)1 << 40) return -5;
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        using namespace dnnl;
        const bool want_det = pgq_want_det();
        PgqPairEntry* e = nullptr;
        {
            auto& cs = pgq_pair();
            std::lock_guard<std::mutex> g(cs.mtx);
            if (cs.built_eng != pgq_eng().eng) { cs.cache.clear(); cs.built_eng = pgq_eng().eng; }
            // GS slot carries the dst batch stride (rows of N): the pair buffers are one allocation in practice.
            if (ds % N != 0) return -5;
            PgqKey k{102, M, K, N, (int)(ds / N), want_det};
            auto it = cs.cache.find(k);
            if (it != cs.cache.end()) {
                e = it->second.get();
            } else {
                auto ne = std::make_unique<PgqPairEntry>();
                ne->src_md = memory::desc({1, M, K}, memory::data_type::bf16, memory::format_tag::abc);
                ne->wei_md = memory::desc({2, K, N}, memory::data_type::bf16, memory::dims{(memory::dim)N * K, 1, K});
                ne->dst_md = memory::desc({2, M, N}, memory::data_type::f32, memory::dims{(memory::dim)ds, N, 1});
                primitive_attr attr;
                attr.set_fpmath_mode(fpmath_mode::strict, true);
                attr.set_scratchpad_mode(scratchpad_mode::user);
                if (want_det) attr.set_deterministic(true);
                ne->pd = std::make_unique<matmul::primitive_desc>(*pgq_eng().eng, ne->src_md, ne->wei_md, ne->dst_md, attr);
                ne->prim = std::make_unique<matmul>(*ne->pd);
                ne->sp_md = ne->pd->scratchpad_desc();
                ne->sp_bytes = ne->sp_md.get_size();
                e = ne.get();
                cs.cache.emplace(k, std::move(ne));
            }
        }
        const size_t wel = (size_t)N * K;
        uint8_t* scratch = pgq_scratch(q, 2 * wel * sizeof(bf16) + 64);
        if (!scratch) return -3;
        bf16* d_wei = (bf16*)scratch;
        dequant_q8_0_to_bf16(q, (const fp16*)scales0_fp16, (const int8_t*)values0_i8, d_wei, N, K);
        dequant_q8_0_to_bf16(q, (const fp16*)scales1_fp16, (const int8_t*)values1_i8, d_wei + wel, N, K);
        auto mk = [&](const memory::desc& md, const void* p) {
            return sycl_interop::make_memory(md, *pgq_eng().eng, sycl_interop::memory_kind::usm, const_cast<void*>(p));
        };
        std::unordered_map<int, memory> args{
            {DNNL_ARG_SRC, mk(e->src_md, input_bf16)}, {DNNL_ARG_WEIGHTS, mk(e->wei_md, d_wei)},
            {DNNL_ARG_DST, mk(e->dst_md, out0_f32)}};
        if (e->sp_bytes) {
            uint8_t* sp;
            { std::lock_guard<std::mutex> g(pgq_scr().mtx); sp = pgq_dnnl_scratch_locked(q, e->sp_bytes); }
            if (!sp) return -3;
            args.emplace(DNNL_ARG_SCRATCHPAD, mk(e->sp_md, sp));
        }
        e->prim->execute(*pgq_eng().str, args);
        return 0;
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq q8_0_pair] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq q8_0_pair] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq q8_0_pair] unknown foreign exception\n"); return -2; }
}

// qwen4moe prefill HC down (glue agent; LAIATH_Q4M_HC_DOWN_SK): out = A . W^T as a KG-way split-K batched
// deterministic matmul. A bf16 [M, K] row-major, W bf16 [N, K] row-major, partials f32 [KG, M, N] (batch g =
// columns [g*K/KG, (g+1)*K/KG) of A and W via strided views; no copies). The caller sums the KG partials in
// fixed order (laiath_qwen4moe_hc_lowrank_act_sk). At M=2548 K=8192 N=256 on B70: 83 us vs 178 us (KG 1).
// -4 bad args (K % (KG * 32) != 0, KG < 2 or > 8).
struct PgqSkEntry {
    std::unique_ptr<dnnl::matmul::primitive_desc> pd;
    std::unique_ptr<dnnl::matmul> prim;
    dnnl::memory::desc src_md, wei_md, dst_md, sp_md;
    size_t sp_bytes = 0;
};
// Per context (RT-6), as PgqCacheState: created after PgqEngState, released before it.
struct PgqSkCacheState {
    std::unordered_map<PgqKey, std::unique_ptr<PgqSkEntry>, PgqKeyHash> cache;
    std::mutex mtx;
    dnnl::engine* built_eng = nullptr;
    void mc_release(LaiathExecCtx*) { cache.clear(); }
};
static PgqSkCacheState g_pgq_sk_single;
static inline PgqSkCacheState& pgq_sk() {
    LaiathExecCtx* c = laiath_exec_tls_ctx;
    return c ? laiath_exec_ext<PgqSkCacheState>(c, &g_pgq_sk_single) : g_pgq_sk_single;
}

extern "C" LAIATH_API
int laiath_onednn_matmul_bf16_bt_splitk_det(
    const void* a_bf16, const void* w_bf16, float* partials, int M, int K, int N, int KG)
{
    try {
        if (!a_bf16 || !w_bf16 || !partials || M <= 0 || N <= 0 || KG < 2 || KG > 8 || K <= 0 || K % (KG * 32) != 0)
            return -4;
        PGQ_CHECK_INIT();
        auto& q = get_queue();
        using namespace dnnl;
        PgqSkEntry* e = nullptr;
        {
            auto& cs = pgq_sk();
            std::lock_guard<std::mutex> g(cs.mtx);
            if (cs.built_eng != pgq_eng().eng) { cs.cache.clear(); cs.built_eng = pgq_eng().eng; }
            PgqKey k{101, M, K, N, KG, true};
            auto it = cs.cache.find(k);
            if (it != cs.cache.end()) {
                e = it->second.get();
            } else {
                auto ne = std::make_unique<PgqSkEntry>();
                const memory::dim Kc = K / KG;
                ne->src_md = memory::desc({KG, M, Kc}, memory::data_type::bf16, memory::dims{Kc, K, 1});
                ne->wei_md = memory::desc({KG, Kc, N}, memory::data_type::bf16, memory::dims{Kc, 1, K});
                ne->dst_md = memory::desc({KG, M, N}, memory::data_type::f32, memory::format_tag::abc);
                primitive_attr attr;
                attr.set_fpmath_mode(fpmath_mode::strict, true);
                attr.set_scratchpad_mode(scratchpad_mode::user);
                attr.set_deterministic(true);
                ne->pd = std::make_unique<matmul::primitive_desc>(*pgq_eng().eng, ne->src_md, ne->wei_md, ne->dst_md, attr);
                ne->prim = std::make_unique<matmul>(*ne->pd);
                ne->sp_md = ne->pd->scratchpad_desc();
                ne->sp_bytes = ne->sp_md.get_size();
                e = ne.get();
                cs.cache.emplace(k, std::move(ne));
            }
        }
        auto mk = [&](const memory::desc& md, const void* p) {
            return sycl_interop::make_memory(md, *pgq_eng().eng, sycl_interop::memory_kind::usm, const_cast<void*>(p));
        };
        std::unordered_map<int, memory> args{
            {DNNL_ARG_SRC, mk(e->src_md, a_bf16)}, {DNNL_ARG_WEIGHTS, mk(e->wei_md, w_bf16)},
            {DNNL_ARG_DST, mk(e->dst_md, partials)}};
        if (e->sp_bytes) {
            uint8_t* sp;
            { std::lock_guard<std::mutex> g(pgq_scr().mtx); sp = pgq_dnnl_scratch_locked(q, e->sp_bytes); }
            if (!sp) return -3;
            args.emplace(DNNL_ARG_SCRATCHPAD, mk(e->sp_md, sp));
        }
        e->prim->execute(*pgq_eng().str, args);
        return 0;
    } catch (const dnnl::error& e) { std::fprintf(stderr, "[LAIATH pgq bf16_bt_splitk_det] %s\n", e.what()); return -1;
    } catch (const std::exception& e) { std::fprintf(stderr, "[LAIATH pgq bf16_bt_splitk_det] %s\n", e.what()); return -2; } catch (...) { std::fprintf(stderr, "[LAIATH pgq bf16_bt_splitk_det] unknown foreign exception\n"); return -2; }
}
