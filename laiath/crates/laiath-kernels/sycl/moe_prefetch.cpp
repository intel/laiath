// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// dGPU SMoE next-layer expert prefetch (10-18 dgpu-prefetch; plan §3.3 v2, §3.4, §13.1-§13.3).
//
//   laiath_moe_prefetch_stage  — engine thread: records a marker on the main queue and queues a
//                                job for the prefetch worker; never blocks (rc 0 queued, 1 skipped,
//                                < 0 rejected / latched).
//   worker thread              — one per runtime, started by the first stage call, per job in FIFO
//                                order: shed the job when its successor's marker already completed
//                                (I13: its patch already ran; nothing written, counted `shed`);
//                                else host-observe the job's marker AND the previous job of the
//                                same ring parity complete (I2, I4); select on the HOST from
//                                copy-engine reads of the predictions / tags / used / table
//                                entries (a side-queue select kernel is starved by a busy main
//                                queue on B70, design doc §2); write the host-USM plan mirror;
//                                on the copy-engine queue (copy-only ordinal, BCS, in order) the
//                                PENDING tags + used = 0, then per chosen slot the slot copy and
//                                one 8-byte write of its READY tag (I3). issued / wasted: a
//                                fire-and-forget atomic kernel on the side queue.
//   laiath_moe_prefetch_patch  — main queue, in order after the resolve: re-points a host read
//                                to its staged copy when the slot's tag is READY.
//   laiath_moe_prefetch_drain  — every job queued before the call processed (or shed, or
//                                discarded by the latch) and the side + copy-engine queues idle;
//                                bounded by PF_DRAIN_BOUND_MS (then latch, rc 1). Any thread.
//   laiath_moe_prefetch_hash_slots — main queue: word hash of n device-accessible byte ranges
//                                (verify-dev slot vs source hashes, plan §13.1; no dependency on
//                                the worker / copy engine, I1 / I12).
//
// Overlay protocol (plan §3.4, DA-2). tags[2P] u64 = gen << 32 | key << 1 | ready (0 invalid),
// used[2P] u32, pf[4] u32 = issued, useful, late, wasted, plan = HOST USM [4P] u64 mirror:
// plan[j] = copy source of slot j (0 = no copy this stage), plan[2P + j] = slot j's READY tag.
// Ring slot j holds slot_bytes at slots + j * slot_bytes; parity set `parity` = slots
// [parity*P, parity*P + P).
//   select (worker host): union of pred_idx keys, keys whose table pointer is 0 or inside
//     [vram_lo, vram_hi) dropped, keys whose summed pred_wgt w < min_wgt (strict; plan §12.4,
//     IEEE semantics: a NaN w or a NaN min_wgt drops nothing) dropped, rank by summed pred_wgt
//     desc (f32 bits, NaN lowest, -0 == +0) then key asc, take <= P. Chosen rank r -> slot
//     parity*P + r: an overwritten READY slot with used == 0 counts wasted; tag := (gen, key, PENDING), used := 0, plan[j] := table pointer,
//     plan[2P + j] := (gen, key, READY). Remaining slots of the parity: plan[j] := 0 (tag kept).
//     issued += n.
//   copy + publish (copy-engine queue, in order): slot j := slot_bytes from plan[j]; then
//     tags[j] := plan[2P + j] (8-byte copy-engine write; key and ready bit share the low 32-bit
//     half, so a torn read decodes PENDING or READY of the same key, I4).
//   patch (main queue): entry i with topk_idx >= 0 and a plane-0 pointer that is non-zero and
//     outside [vram_lo, vram_hi): a tag of the parity equal to (gen, key_base + idx, READY)
//     (acquire load, memory_scope::system: the READY write comes from the copy engine, §13.1)
//     -> all n_planes pointers := slot + plane_offs[p], used 0 -> 1 (CAS) counts useful once
//     per slot; (gen, key, PENDING) -> late++ and the pointer is kept.
// Invariants (plan §3.3 I1-I11): the main queue never depends on the worker, side or copy-engine
// queues (I1); the engine thread submits only to the main queue, the worker only to the side and
// copy-engine queues, and every Level Zero append of the process runs under one submission lock
// (I5, `subl` below); the FIFO mutex is held only for O(1) push / pop / counter updates,
// never across a driver call or event wait (I11); a worker error latches (I8); no GPU call from
// a static destructor, a joinable worker at exit is signalled and detached (I9).
//
// Test-only surface (never called by production code; DA-2 / DA-17): laiath_moe_prefetch_test_*
// (fault flags: drop marker / drop drain / HOLD_WORKER / HOLD_MID / HOLD_MAIN / EU copy / slow
// EU copy; the main-queue reader; worker counters; RECORD: copy / stamp device timestamps;
// PRE_FIX_SUBMIT: bypass the submission lock, V12 row=stress_neg child only).

#include <sycl/sycl.hpp>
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
#include <unistd.h>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>
#include "ffi.h"

extern sycl::queue& get_queue();
// gpu_runtime.cpp: side compute queue + copy-engine queue (engine thread; 0 ok, -1 none).
int laiath_internal_pf_queues_create(sycl::queue** side, sycl::queue** copy, int* tier_engine);
// gpu_runtime.cpp: drain hook (recycle, DA-3 site 5) and shutdown hook (teardown, site 6).
void laiath_internal_set_prefetch_hooks(int (*drain)(), bool (*shutdown)());
// gpu_runtime.cpp: the compute-engine readback route on while prefetch is initialized (WP-R).
void laiath_internal_readback_route_prefetch();

namespace {

constexpr uint32_t kPfMaxP      = 8;
constexpr uint32_t kPfMaxPred   = 64;
constexpr int      kPfMaxPlanes = 13;
constexpr uint32_t kPfMaxKey    = 0x7FFFFFFFu;

// FIFO depth (jobs, fences excluded): production stages <= 39 layers per forward and the host
// runs at most ~one forward ahead of the device (per-token sampled-token sync), so 64 covers
// one forward plus lag; a job further behind would stage a layer the device already passed
// (wasted, I10). Overflow = rc 1 skip.
constexpr uint32_t kPfFifoDepth    = 64;
constexpr int      kPfDrainBoundMs = 1000;  // PF_DRAIN_BOUND_MS (plan §13.3 I11)

constexpr int      kCopyWg    = 256;
constexpr int      kCopyVecs  = 4;
constexpr uint64_t kCopyChunk = uint64_t(kCopyWg) * 16 * kCopyVecs;  // 16 KiB per work-group

// Test flags (ffi.h). Bits 8..31: slow EU copy spin in units of kSpinUnit (implies EU copy).
constexpr uint32_t kFlagDropMarker = LAIATH_PF_TEST_DROP_MARKER;
constexpr uint32_t kFlagDropDrain  = LAIATH_PF_TEST_DROP_DRAIN;
constexpr uint32_t kFlagHoldWorker = LAIATH_PF_TEST_HOLD_WORKER;
constexpr uint32_t kFlagHoldMid    = LAIATH_PF_TEST_HOLD_MID;
constexpr uint32_t kFlagHoldMain   = LAIATH_PF_TEST_HOLD_MAIN;
constexpr uint32_t kFlagEuCopy     = LAIATH_PF_TEST_EU_COPY;
constexpr uint32_t kFlagRecord     = LAIATH_PF_TEST_RECORD;
constexpr uint32_t kFlagPreFixSubmit = LAIATH_PF_TEST_PRE_FIX_SUBMIT;
constexpr uint32_t kSpinUnit       = 256u;
std::atomic<uint32_t> g_test_flags{0};
std::atomic<bool>     g_gate_closed{false};

// ---------------------------------------------------------------------------------------------
// Process-wide Level Zero submission lock (WP-I5, plan §16.3, DA-23).
//
// The 10-19 deadlock (kernel-debug-handoff-2.json; symbolized with the matching NEO 26.31 dbgsym,
// research/WP-I5-logs/): an immediate-list append flush takes its CSR's ownership lock and then
// `DriverHandle::sharedMakeResidentAllocationsLock` (L0::CommandList::migrateSharedAllocations,
// every append, performMigration = true). The worker's copy-engine append therefore holds the
// regular BCS CSR lock (A) and waits on that lock (B); the engine thread's main-queue kernel append
// holds the CCS CSR lock + B and, migrating a CPU-domain shared-USM allocation
// (CpuPageFaultManager::transferToGpu -> Device::stopDirectSubmissionForCopyEngine, one-BCS
// devices), waits on A. A raw Level Zero worker path runs the same flush (A then B), so it is no
// fix. The lock below makes every Level Zero command-list append / queue execute of the process
// mutually exclusive (loader tracing layer prologue / epilogue: one choke point for all SYCL / UR
// submissions of every thread), so no second thread can hold A while the engine thread is inside
// its B..A section. Lock order: UR locks -> g_submit_mu -> driver locks, the same on every thread
// (the callbacks call nothing else); host waits / event queries are not wrapped. Installed by
// pf_init on the engine thread, before the worker exists; removed once no worker of any
// generation is left (the last worker on its way out, or pf_shutdown when none was started), so
// the loader no longer routes calls through the tracing layer when the SYCL runtime frees its
// pools at DLL detach (the layer's state is gone by then). A detached worker keeps the lock
// installed until it exits (it may still submit).
// kFlagPreFixSubmit (test only, V12 row=stress_neg child) bypasses it.
namespace subl {
std::recursive_mutex g_submit_mu;
std::atomic<bool>     g_installed{false};
std::atomic<uint64_t> g_locked_calls{0};

void* ze_sym(const char* name) {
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

// Every tracing callback type is void(params*, ze_result_t, void* tracer_user, void** instance_user);
// the per-instance slot carries "this call locked" from the prologue to its epilogue.
void prologue(void*, int, void*, void** inst) {
    if (!(g_test_flags.load(std::memory_order_relaxed) & kFlagPreFixSubmit)) {
        g_submit_mu.lock();
        g_locked_calls.fetch_add(1, std::memory_order_relaxed);
        *inst = reinterpret_cast<void*>(uintptr_t(1));
    } else {
        *inst = nullptr;
    }
}
void epilogue(void*, int, void*, void** inst) {
    if (*inst) {
        *inst = nullptr;
        g_submit_mu.unlock();
    }
}

// zel_tracing_api.h / zel_tracing_register_cb.h / ze_loader.h (loader v1.x ABI).
struct TracerDesc {
    uint32_t    stype;  // ZEL_STRUCTURE_TYPE_TRACER_DESC = 0x1
    const void* pNext;
    void*       pUserData;
};
using Cb         = void (*)(void*, int, void*, void**);
using EnableFn   = int (*)();
using CreateFn   = int (*)(const TracerDesc*, void**);
using SetEnFn    = int (*)(void*, uint8_t);
using RegisterFn = int (*)(void*, int /* 0 prologue, 1 epilogue */, Cb);
using DestroyFn  = int (*)(void*);
using DisableFn  = int (*)();

// Leaked: a worker detached at static destruction (PfExitGuard) may still reach worker_gone().
std::mutex& install_mu() {
    static std::mutex* m = new std::mutex();
    return *m;
}
void* g_tracer   = nullptr;  // under install_mu()
bool  g_layer_on = false;    // under install_mu(): this install's zelEnableTracingLayer succeeded
int   g_workers  = 0;        // under install_mu(): prefetch workers started and not yet past their exit
                             // (every generation, detached ones included: the record is process-wide)

// Every API that appends to / flushes a command list (immediate lists flush inside the append).
// The first four are required (UR v2: kernels via AppendLaunchKernelWithArguments, USM copies via
// AppendMemoryCopy, barriers / events); the rest are wrapped when the loader has them.
constexpr const char* kRequired[] = {
    "zelTracerCommandListAppendLaunchKernelWithArgumentsRegisterCallback",
    "zelTracerCommandListAppendLaunchKernelRegisterCallback",
    "zelTracerCommandListAppendMemoryCopyRegisterCallback",
    "zelTracerCommandQueueExecuteCommandListsRegisterCallback",
};
constexpr const char* kOptional[] = {
    "zelTracerCommandListAppendLaunchKernelWithParametersRegisterCallback",
    "zelTracerCommandListAppendLaunchCooperativeKernelRegisterCallback",
    "zelTracerCommandListAppendLaunchKernelIndirectRegisterCallback",
    "zelTracerCommandListAppendLaunchMultipleKernelsIndirectRegisterCallback",
    "zelTracerCommandListAppendBarrierRegisterCallback",
    "zelTracerCommandListAppendMemoryRangesBarrierRegisterCallback",
    "zelTracerCommandListAppendMemoryFillRegisterCallback",
    "zelTracerCommandListAppendMemoryCopyRegionRegisterCallback",
    "zelTracerCommandListAppendMemoryCopyFromContextRegisterCallback",
    "zelTracerCommandListAppendMemoryPrefetchRegisterCallback",
    "zelTracerCommandListAppendMemAdviseRegisterCallback",
    "zelTracerCommandListAppendSignalEventRegisterCallback",
    "zelTracerCommandListAppendWaitOnEventsRegisterCallback",
    "zelTracerCommandListAppendEventResetRegisterCallback",
    "zelTracerCommandListAppendQueryKernelTimestampsRegisterCallback",
    "zelTracerCommandListAppendWriteGlobalTimestampRegisterCallback",
    "zelTracerCommandListAppendImageCopyRegisterCallback",
    "zelTracerCommandListAppendImageCopyRegionRegisterCallback",
    "zelTracerCommandListAppendImageCopyToMemoryRegisterCallback",
    "zelTracerCommandListAppendImageCopyFromMemoryRegisterCallback",
    "zelTracerCommandListAppendImageCopyToMemoryExtRegisterCallback",
    "zelTracerCommandListAppendImageCopyFromMemoryExtRegisterCallback",
    "zelTracerCommandListAppendSignalExternalSemaphoreExtRegisterCallback",
    "zelTracerCommandListAppendWaitExternalSemaphoreExtRegisterCallback",
    "zelTracerCommandListImmediateAppendCommandListsExpRegisterCallback",
};

// Under install_mu(): disable + destroy the tracer and drop this install's tracing-layer enable.
// g_submit_mu is NOT held (review H5 F1): the loader snapshots the tracer array per call and
// zelTracerDestroy waits until no in-flight call references it, so a thread blocked in our
// prologue (waiting for g_submit_mu) would never finish its call and the destroy would never
// return. Prologue / epilogue stay paired for a call already in flight (same snapshot).
void teardown_locked() {
    if (g_tracer) {
        if (auto set_en = reinterpret_cast<SetEnFn>(ze_sym("zelTracerSetEnabled"))) set_en(g_tracer, 0);
        if (auto destroy = reinterpret_cast<DestroyFn>(ze_sym("zelTracerDestroy"))) {
            const int zr = destroy(g_tracer);
            if (zr != 0) std::fprintf(stderr, "[LAIATH] moe_prefetch submit lock: zelTracerDestroy 0x%x\n", zr);
        }
        g_tracer = nullptr;
    }
    if (g_layer_on) {
        if (auto disable = reinterpret_cast<DisableFn>(ze_sym("zelDisableTracingLayer"))) {
            const int zr = disable();
            if (zr != 0) std::fprintf(stderr, "[LAIATH] moe_prefetch submit lock: zelDisableTracingLayer 0x%x\n", zr);
        }
        g_layer_on = false;
    }
    if (g_installed.exchange(false, std::memory_order_acq_rel))
        std::fprintf(stderr, "[LAIATH] moe_prefetch submit lock: off\n");
}

// Under install_mu(): remove the lock only when no prefetch worker of any generation can still
// submit (review H5 F3: a detached worker keeps it until it exits).
void uninstall_locked() {
    if (g_workers == 0) teardown_locked();
}

// Under install_mu(). 0 installed (now or before), -1 unavailable (prefetch stays off).
// Every failure after zelTracerCreate rolls back (review H5 F2).
int install_locked() {
    if (g_installed.load(std::memory_order_acquire)) return 0;
    auto enable = reinterpret_cast<EnableFn>(ze_sym("zelEnableTracingLayer"));
    auto create = reinterpret_cast<CreateFn>(ze_sym("zelTracerCreate"));
    auto set_en = reinterpret_cast<SetEnFn>(ze_sym("zelTracerSetEnabled"));
    if (!enable || !create || !set_en) {
        std::fprintf(stderr, "[LAIATH] moe_prefetch submit lock: Level Zero loader tracing API missing\n");
        return -1;
    }
    static int user_data = 0;  // the loader requires a non-null pUserData
    TracerDesc d{0x1u, nullptr, &user_data};
    void* tracer = nullptr;
    int zr = create(&d, &tracer);
    if (zr != 0 || !tracer) {
        std::fprintf(stderr, "[LAIATH] moe_prefetch submit lock: zelTracerCreate 0x%x\n", zr);
        return -1;
    }
    g_tracer = tracer;  // every failure below: teardown_locked() destroys it
    int n = 0;
    auto reg = [&](const char* name, bool required) -> bool {
        auto r = reinterpret_cast<RegisterFn>(ze_sym(name));
        if (!r) return !required;
        if (r(tracer, 0, &prologue) != 0 || r(tracer, 1, &epilogue) != 0) return false;
        ++n;
        return true;
    };
    for (const char* s : kRequired) {
        if (!reg(s, true)) {
            std::fprintf(stderr, "[LAIATH] moe_prefetch submit lock: %s unavailable\n", s);
            teardown_locked();  // never enabled: no callback ran
            return -1;
        }
    }
    for (const char* s : kOptional) {
        if (!reg(s, false)) {
            std::fprintf(stderr, "[LAIATH] moe_prefetch submit lock: %s failed\n", s);
            teardown_locked();
            return -1;
        }
    }
    zr = enable();
    if (zr != 0) {
        std::fprintf(stderr, "[LAIATH] moe_prefetch submit lock: zelEnableTracingLayer 0x%x\n", zr);
        teardown_locked();
        return -1;
    }
    g_layer_on = true;
    zr = set_en(tracer, 1);
    if (zr != 0) {
        std::fprintf(stderr, "[LAIATH] moe_prefetch submit lock: zelTracerSetEnabled 0x%x\n", zr);
        teardown_locked();  // drops the layer enable too
        return -1;
    }
    g_installed.store(true, std::memory_order_release);
    std::fprintf(stderr, "[LAIATH] moe_prefetch submit lock: on apis=%d\n", n);
    return 0;
}

// Engine thread (pf_init).
int install() {
    std::lock_guard<std::mutex> lk(install_mu());
    return install_locked();
}

// Engine thread (pf_shutdown): remove the lock when no worker can submit, so no Level Zero call
// made at process exit (SYCL context release in its DllMain -> UMF zeMemFree) goes through the
// tracing layer after the layer's own state was torn down. A later pf_init installs again.
void uninstall() {
    std::lock_guard<std::mutex> lk(install_mu());
    uninstall_locked();
}

// Engine thread, right before a worker thread is created. Counts the worker only with the lock
// installed, in the same install_mu() section (review H5 F4: pf_init may have found the lock held
// by an older detached worker that has since exited and removed it). 0 counted; -1 the lock
// could not be installed: the caller must not start the worker.
int worker_started() {
    std::lock_guard<std::mutex> lk(install_mu());
    if (install_locked() != 0) return -1;
    ++g_workers;
    return 0;
}

// The worker's last step (or the engine thread when the thread could not be created). The last
// worker removes the lock, so a worker that pf_shutdown detached and that exits later still
// clears it before process exit (review H5 R1). `may_uninstall` is false at process exit (I9:
// no loader call from static destruction) and when the thread was never created. Residual: a
// worker that never exits before process exit (hung in a driver call) leaves the layer on.
void worker_gone(bool may_uninstall) {
    std::lock_guard<std::mutex> lk(install_mu());
    --g_workers;
    if (may_uninstall) uninstall_locked();
}
}  // namespace subl

// Test-only event recorder (V12 row=engine; RECORD flag): the copy-engine slot copies (device
// timestamps), the last copy-engine publish (copies in flight), the main-queue stamp kernels.
// Its own mutex (never the FIFO mutex); held only for a handle copy / push, never across a
// driver call. Heap-allocated and never destroyed (I9).
struct PfRec {
    std::mutex               mu;
    std::vector<sycl::event> copies;
    std::vector<sycl::event> stamps;
    sycl::event              last;
    bool                     has_last = false;
    std::vector<uint64_t>    phases;  // per processed job: pop, marker+I4 done, reads done, table done, submitted (host ns)
};
inline uint64_t host_ns() {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch()).count());
}
PfRec* g_rec = new PfRec();

constexpr uint32_t kLatchError        = 1u;
constexpr uint32_t kLatchDrainTimeout = 2u;

using U32Ref = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                sycl::access::address_space::global_space>;
using U64Ref = sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                sycl::access::address_space::global_space>;
using U64SysRef = sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                                   sycl::access::address_space::global_space>;

inline uint64_t pf_tag(uint32_t gen, uint32_t key, uint32_t ready) {
    return (uint64_t(gen) << 32) | (uint64_t(key) << 1) | uint64_t(ready & 1u);
}
inline bool in_slab(uint64_t v, uint64_t lo, uint64_t hi) { return v != 0 && v >= lo && v < hi; }
// Ranking key on f32 bits: larger = higher rank; -0 == +0; NaN lowest (as moe_tier_ops.cpp).
inline uint32_t rank_key(float x) {
    uint32_t b = sycl::bit_cast<uint32_t>(x);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    if (b == 0x80000000u) b = 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
inline bool is_nan_bits(float x) { return (sycl::bit_cast<uint32_t>(x) & 0x7FFFFFFFu) > 0x7F800000u; }
// IEEE `w < m` evaluated on the bits (the host code may be built with a fast fp model that
// assumes no NaN): false when either is NaN; -0 == +0. rank_key is order-preserving on non-NaN.
inline bool below_min(float w, float m) {
    if (is_nan_bits(w) || is_nan_bits(m)) return false;
    return rank_key(w) < rank_key(m);
}

// Test-only delay: a dependent LCG chain the compiler cannot fold. The result feeds a
// branch that is taken with probability n / 2^64.
constexpr uint64_t kSpinMagic = 0x9E3779B97F4A7C15ull;
inline uint64_t spin_chain(uint64_t x, uint32_t n) {
    for (uint32_t k = 0; k < n; ++k) x = x * 6364136223846793005ull + 1442695040888963407ull;
    return x;
}

inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

struct SelectArgs {
    const uint64_t* table;
    const int32_t*  idx;
    const float*    wgt;
    uint64_t*       tags;
    uint32_t*       used;
    uint64_t*       plan;  // host USM mirror [4P]
    uint32_t*       pf;
    uint64_t        lo, hi;
    uint32_t        n_pred, key_base, gen, p, j0;
    float           min_wgt;  // plan §12.4 (0.0 = v1 for non-negative weights)
};

// Test-only EU copy (V12 row=neg, slow-copy test rows): sources by value from the mirror.
struct CopyArgs {
    uint64_t        src[kPfMaxP];
    uint8_t*        slots;
    uint64_t        slot_bytes;
    uint32_t        chunks;  // per slot
    uint32_t        j0;
    uint32_t        spin;    // slow copy (iterations)
};

struct PatchArgs {
    uint64_t        off[kPfMaxPlanes];
    uint64_t*       ptrs;
    const int32_t*  idx;
    const uint64_t* tags;
    uint32_t*       used;
    uint32_t*       pf;
    uint64_t        lo, hi, slots, slot_bytes;
    uint32_t        n_total, n_planes, key_base, gen, p, j0;
};

// Host gate (test-only): blocks the in-order MAIN queue (HOLD_MAIN) until the test opens it.
void submit_gate(sycl::queue& q) {
    q.submit([&](sycl::handler& h) {
        h.host_task([]() {
            const auto t0 = std::chrono::steady_clock::now();
            while (g_gate_closed.load(std::memory_order_acquire)) {
                if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(60)) {
                    std::fprintf(stderr, "[LAIATH] moe_prefetch test gate: 60 s timeout, opening\n");
                    break;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
        });
    });
}

// ---------------------------------------------------------------------------------------------
// Worker state. Heap-allocated and never destroyed (the exit guard below detaches a live worker
// instead of letting a static destructor destroy a mutex / thread it still uses, I9). A worker
// that could not be joined keeps its own state object (leaked); the runtime gets a fresh one.

struct Job {
    bool        fence = false;
    uint64_t    fence_id = 0;
    bool        has_marker = false;
    sycl::event marker;
    SelectArgs  sa{};
    uint8_t*    slots = nullptr;
    uint64_t    slot_bytes = 0;
    uint32_t    chunks = 0;
    uint32_t    spin = 0;
    bool        eu = false;
};

// Per-parity host scratch of the host select (host USM: the copy engine reads and writes it).
// A job touches only its parity's scratch, after the previous job of that parity completed (I4).
constexpr uint32_t kPfTableSpan = 1024;  // key range read in one copy; wider -> per-key reads
struct ParScratch {
    int32_t  idx[kPfMaxPred];
    float    wgt[kPfMaxPred];
    uint64_t tags[kPfMaxP];
    uint32_t used[kPfMaxP];
    uint64_t pend[kPfMaxP];
    uint32_t zero[kPfMaxP];
    uint64_t table[kPfTableSpan];
};

struct PfState {
    std::mutex              mu;
    std::condition_variable cv_work;   // worker: item available / stop
    std::condition_variable cv_done;   // drain / shutdown: fence done / worker exited
    std::deque<Job>         fifo;      // guarded by mu
    uint32_t                jobs_in_fifo = 0;  // non-fence items, guarded by mu
    uint64_t                fence_next = 0;    // guarded by mu
    uint64_t                fence_done = 0;    // guarded by mu
    bool                    fence_bad = false; // a fence's queue wait failed (guarded by mu)
    bool                    exited = false;    // guarded by mu

    std::atomic<bool>     stop{false};
    std::atomic<bool>     process_exit{false};
    std::atomic<uint32_t> latch{0};
    std::atomic<bool>     latch_printed{false};
    std::atomic<bool>     timeout_printed{false};
    std::atomic<bool>     skip_printed{false};

    // Worker phase (plan §17.2 / §17.3 KD1): written by the worker only (relaxed), read by the
    // drain / shutdown timeout branch for its MOMENT row. Diagnostic only: phase and t_enter are
    // two relaxed stores, so a reader may pair a phase with its neighbour's entry time.
    std::atomic<uint32_t> w_phase{0};    // PfPhase
    std::atomic<uint32_t> w_seq{0};      // items (jobs + fences) popped
    std::atomic<uint64_t> w_t_enter{0};  // host_ns() at the phase entry

    // Engine thread only.
    bool         ready = false;     // queues created, hooks registered
    std::thread* th = nullptr;
    sycl::queue* side = nullptr;
    sycl::queue* copy = nullptr;
    ParScratch*  scratch = nullptr;  // [2], host USM
    int          tier = -1;
    const void*  plan_ok = nullptr;  // last plan pointer verified host-accessible

    // Counters (worker / engine thread; read by the test stats FFI).
    std::atomic<uint64_t> n_queued{0}, n_skipped{0}, n_done{0}, n_discarded{0}, n_copies{0}, n_bytes{0},
        n_publish{0}, n_shed{0};
};

PfState* g_pf = new PfState();

// Worker phases (MOMENT row `phase=`). start: thread created, before its loop; idle: waiting for an
// item; hold: test HOLD_WORKER gate; fence_wait: a drain fence's side / copy queue wait; job: a
// popped job (shed query / discard); job_wait: host-observing the job's marker and the previous
// job of its parity (I2, I4); select: copy-engine reads + host select; hold_mid: test HOLD_MID
// gate; copy: submitting copies / publishes; exit_wait: the final queue wait; exited.
enum PfPhase : uint32_t {
    kPhStart, kPhIdle, kPhHold, kPhFenceWait, kPhJob, kPhJobWait, kPhSelect, kPhHoldMid, kPhCopy,
    kPhExitWait, kPhExited, kPhCount
};
const char* const kPhName[kPhCount] = {"start", "idle", "hold", "fence_wait", "job", "job_wait",
                                       "select", "hold_mid", "copy", "exit_wait", "exited"};

inline void set_phase(PfState* st, PfPhase p) {
    st->w_t_enter.store(host_ns(), std::memory_order_relaxed);
    st->w_phase.store(p, std::memory_order_relaxed);
}

// State read for a MOMENT block; taken with st->mu held (the FIFO fields are guarded by it).
struct PfSnap {
    uint32_t phase, seq, jobs, latch;
    uint64_t in_phase_ms, fifo, fence_next, fence_done;
};
PfSnap snap_locked(const PfState* st) {
    PfSnap s{};
    s.phase = st->w_phase.load(std::memory_order_relaxed);
    s.seq = st->w_seq.load(std::memory_order_relaxed);
    const uint64_t t = st->w_t_enter.load(std::memory_order_relaxed), now = host_ns();
    s.in_phase_ms = now > t ? (now - t) / 1000000u : 0;
    s.fifo = st->fifo.size();
    s.jobs = st->jobs_in_fifo;
    s.fence_next = st->fence_next;
    s.fence_done = st->fence_done;
    s.latch = st->latch.load(std::memory_order_relaxed);
    return s;
}

// C-MOMENT2 (plan §17.2): the DEADLINE-MISS line, then the MOMENT block (leader row + the worker
// row), in ONE fprintf so other threads' stderr lines cannot interleave. Byte-equal with the Rust
// emitter (laiath-engine-base/src/moment.rs format_miss_line + format_block + format_pool_rows):
// `pid=` on every line, worker row `w=<i> phase=<p> seq=<s> in_phase_ms=<t>`. Called with no lock
// held (a blocked stderr pipe must never stall the worker's FIFO pops, I11).
void emit_moment(const char* site, int waited_ms, const char* why, uint64_t fence_id, const PfSnap& s) {
#ifdef _WIN32
    const unsigned long pid = GetCurrentProcessId();
#else
    const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
    const char* ph = s.phase < kPhCount ? kPhName[s.phase] : "unknown";
    std::fprintf(stderr,
                 "[laiath] DEADLINE-MISS site=%s pid=%lu timeout_ms=%d waited_ms=%d wait=%s\n"
                 "[laiath] MOMENT site=%s pid=%lu status=ok rows=2\n"
                 "[laiath] MOMENT-ROW site=%s pid=%lu timeout_ms=%d fence_id=%llu fifo=%llu jobs_in_fifo=%u "
                 "fence_next=%llu fence_done=%llu latch=%u\n"
                 "[laiath] MOMENT-ROW site=%s pid=%lu w=0 phase=%s seq=%u in_phase_ms=%llu\n"
                 "[laiath] MOMENT-END site=%s pid=%lu\n",
                 site, pid, kPfDrainBoundMs, waited_ms, why,
                 site, pid,
                 site, pid, kPfDrainBoundMs, (unsigned long long)fence_id, (unsigned long long)s.fifo, s.jobs,
                 (unsigned long long)s.fence_next, (unsigned long long)s.fence_done, s.latch,
                 site, pid, ph, s.seq, (unsigned long long)s.in_phase_ms,
                 site, pid);
    std::fflush(stderr);
}

int elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return int(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
}

void latch_error(PfState* st, const char* what) {
    st->latch.fetch_or(kLatchError, std::memory_order_acq_rel);
    if (!st->latch_printed.exchange(true)) {
        std::fprintf(stderr, "[LAIATH] moe_prefetch worker error: %s (prefetch latched off, remaining jobs discarded)\n",
                     what);
    }
}

// Blocks while `bit` is set in the test flags (test-only HOLD gates); false when stopping.
bool hold_while(PfState* st, uint32_t bit) {
    while ((g_test_flags.load(std::memory_order_acquire) & bit) && !st->stop.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return !st->stop.load(std::memory_order_acquire);
}

// How the worker waits (design doc §4): it polls the event status (a status query, never a
// submission), yielding for the first kWaitSpinUs then sleeping kWaitSleepUs per poll; it never
// blocks inside the driver, so a stop request always ends the wait. false = stopping.
constexpr int kWaitSpinUs  = 200;
constexpr int kWaitSleepUs = 20;
bool wait_done(PfState* st, const sycl::event& e) {
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        if (e.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete) {
            return true;
        }
        if (st->stop.load(std::memory_order_acquire)) return false;
        if (std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(kWaitSpinUs)) {
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(kWaitSleepUs));
        }
    }
}

// One stage job (worker thread). `last[par]` = the last command of the previous job of ring parity
// `par` (I4: select(n) of parity par runs after the previous publish into the same slots
// completed; a select reads / rewrites only its parity's tags, used, mirror words and scratch).
// I2: select runs after the job's marker completed. Both are host-observed (wait_done) before
// the select's first read is submitted.
//
// select (host, plan §3.4 rule, design doc §2): the copy engine reads pred_idx / pred_wgt and the
// parity's tags / used, then the table entries of the predicted keys (device memory written by
// main-queue commands before the marker; the table only changes after a prefetch drain, DA-3
// site 2), into the parity's host scratch; the worker ranks on the host; the copy engine writes
// the chosen slots' PENDING tags and used = 0. issued / wasted go to pf[0] / pf[3] with a
// fire-and-forget atomic kernel on the side queue (nothing waits on it but a drain).
void process_job(PfState* st, Job& job, sycl::queue& side, sycl::queue& bcs, sycl::event* last, bool* have) {
    const SelectArgs sa = job.sa;
    const uint32_t two_p = 2 * sa.p;
    const uint32_t par = sa.j0 != 0 ? 1u : 0u;
    ParScratch& sc = st->scratch[par];
    auto discard = [&] { st->n_discarded.fetch_add(1, std::memory_order_relaxed); };
    const bool rec = (g_test_flags.load(std::memory_order_relaxed) & kFlagRecord) != 0;  // test only
    uint64_t ph[5] = {rec ? host_ns() : 0, 0, 0, 0, 0};
    set_phase(st, kPhJobWait);
    if ((job.has_marker && !wait_done(st, job.marker)) || (have[par] && !wait_done(st, last[par]))) {
        discard();  // stopping: nothing submitted
        return;
    }
    set_phase(st, kPhSelect);
    // (1a) read the predictions and the parity's overlay words.
    bcs.memcpy(sc.idx, sa.idx, sa.n_pred * sizeof(int32_t));
    bcs.memcpy(sc.wgt, sa.wgt, sa.n_pred * sizeof(float));
    bcs.memcpy(sc.tags, sa.tags + sa.j0, sa.p * sizeof(uint64_t));
    sycl::event rd = bcs.memcpy(sc.used, sa.used + sa.j0, sa.p * sizeof(uint32_t));
    if (rec) ph[1] = host_ns();
    if (!wait_done(st, rd)) {
        discard();
        return;
    }
    if (rec) ph[2] = host_ns();
    // (1b) union of the predicted keys, weights summed in prediction order (token-major).
    uint32_t key[kPfMaxPred];
    float    w[kPfMaxPred];
    uint32_t m = 0;
    for (uint32_t k = 0; k < sa.n_pred; ++k) {
        const int32_t e = sc.idx[k];
        if (e < 0 || uint64_t(sa.key_base) + uint64_t(e) > kPfMaxKey) continue;
        const float wt = sc.wgt[k];
        uint32_t f = m;
        for (uint32_t q = 0; q < m; ++q) {
            if (key[q] == uint32_t(e)) f = q;
        }
        if (f < m) {
            w[f] += wt;
        } else {
            key[m] = uint32_t(e);
            w[m] = wt;
            ++m;
        }
    }
    // (1c) table entries of the keys: one range read when compact, else one 8-byte read per key.
    uint64_t src[kPfMaxPred];
    if (m > 0) {
        uint32_t lo_k = key[0], hi_k = key[0];
        for (uint32_t q = 1; q < m; ++q) {
            lo_k = key[q] < lo_k ? key[q] : lo_k;
            hi_k = key[q] > hi_k ? key[q] : hi_k;
        }
        const bool range = uint64_t(hi_k) - lo_k < kPfTableSpan;
        sycl::event te;
        if (range) {
            te = bcs.memcpy(sc.table, sa.table + lo_k, (uint64_t(hi_k) - lo_k + 1) * sizeof(uint64_t));
        } else {
            for (uint32_t q = 0; q < m; ++q) te = bcs.memcpy(sc.table + q, sa.table + key[q], sizeof(uint64_t));
        }
        if (!wait_done(st, te)) {
            discard();
            return;
        }
        if (rec) ph[3] = host_ns();
        for (uint32_t q = 0; q < m; ++q) src[q] = range ? sc.table[key[q] - lo_k] : sc.table[q];
    }
    // (1d) candidates: table pointer non-zero and outside the VRAM slab (a host read) and summed
    // weight not below min_wgt (strict, plan §12.4); rank by summed weight desc (f32 bits, NaN
    // lowest, -0 == +0) then key asc; take <= p.
    uint64_t ok = 0;
    for (uint32_t q = 0; q < m; ++q) {
        if (src[q] != 0 && !in_slab(src[q], sa.lo, sa.hi) && !below_min(w[q], sa.min_wgt)) ok |= (1ull << q);
    }
    uint32_t sel_q[kPfMaxP];
    uint32_t n = 0;
    for (; n < sa.p; ++n) {
        int best = -1;
        uint32_t best_rk = 0;
        for (uint32_t q = 0; q < m; ++q) {
            if (!((ok >> q) & 1ull)) continue;
            const uint32_t rk = rank_key(w[q]);
            if (best < 0 || rk > best_rk || (rk == best_rk && key[q] < key[best])) {
                best = int(q);
                best_rk = rk;
            }
        }
        if (best < 0) break;
        ok &= ~(1ull << best);
        sel_q[n] = uint32_t(best);
    }
    // (1e) mirror words (host), PENDING tags + used = 0 (copy engine), issued / wasted (side).
    volatile uint64_t* mirror = sa.plan;
    CopyArgs ca{};
    uint64_t ready[kPfMaxP] = {};
    uint32_t wasted = 0;
    for (uint32_t r = 0; r < sa.p; ++r) {
        const uint32_t j = sa.j0 + r;
        if (r < n) {
            if ((sc.tags[r] & 1ull) && sc.used[r] == 0u) ++wasted;
            const uint32_t kk = sa.key_base + key[sel_q[r]];
            sc.pend[r] = pf_tag(sa.gen, kk, 0u);
            sc.zero[r] = 0u;
            ca.src[r] = src[sel_q[r]];
            ready[r] = pf_tag(sa.gen, kk, 1u);
            mirror[j] = ca.src[r];
            mirror[two_p + j] = ready[r];
        } else {
            mirror[j] = 0;
        }
    }
    if (n == 0) return;  // nothing chosen: tags, used and counters untouched
    bcs.memcpy(sa.tags + sa.j0, sc.pend, n * sizeof(uint64_t));
    last[par] = bcs.memcpy(sa.used + sa.j0, sc.zero, n * sizeof(uint32_t));
    have[par] = true;
    {
        uint32_t* pf = sa.pf;
        const uint32_t issued = n, wst = wasted;
        side.submit([&](sycl::handler& h) {
            h.single_task([=]() {
                U32Ref(pf[0]).fetch_add(issued);
                if (wst) U32Ref(pf[3]).fetch_add(wst);
            });
        });
    }
    set_phase(st, kPhHoldMid);
    if (!hold_while(st, kFlagHoldMid) || st->latch.load(std::memory_order_acquire) != 0) {
        // Discarded after select: its PENDING tags are never published, so never used.
        discard();
        return;
    }
    set_phase(st, kPhCopy);
    if (job.eu) {
        // Test-only EU copy + publish kernel on the side queue, after the PENDING writes (the
        // next select of this parity host-observes the publish, I4).
        ca.slots = job.slots;
        ca.slot_bytes = job.slot_bytes;
        ca.chunks = job.chunks;
        ca.j0 = sa.j0;
        ca.spin = job.spin;
        const size_t copy_global = static_cast<size_t>(job.chunks) * sa.p * kCopyWg;
        // No compute-engine command is submitted with an unfinished dependency (a cross-engine
        // wait on the single B70 CCS stalled the main queue, design doc §2): host-observe the
        // PENDING writes first.
        if (!wait_done(st, last[par])) {
            discard();
            return;
        }
        side.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(copy_global, kCopyWg), [=](sycl::nd_item<1> it) {
                const uint32_t g = static_cast<uint32_t>(it.get_group(0));
                const uint32_t r = g / ca.chunks;
                const uint32_t c = g - r * ca.chunks;
                const uint32_t j = ca.j0 + r;
                const uint64_t srcp = ca.src[r];
                if (srcp == 0) return;
                const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));
                if (ca.spin && spin_chain(uint64_t(lid) + 1, ca.spin) == kSpinMagic) return;
                const uint64_t local = uint64_t(c) * kCopyChunk;
                const uint64_t rem = ca.slot_bytes - local;
                const uint64_t nb = rem < kCopyChunk ? rem : kCopyChunk;
                const uint8_t* src = reinterpret_cast<const uint8_t*>(srcp) + local;
                uint8_t* dst = ca.slots + uint64_t(j) * ca.slot_bytes + local;
                if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst) | nb) & 15) == 0) {
                    const sycl::uint4* sv = reinterpret_cast<const sycl::uint4*>(src);
                    sycl::uint4* dv = reinterpret_cast<sycl::uint4*>(dst);
                    const uint32_t nv = static_cast<uint32_t>(nb >> 4);
                    sycl::uint4 v[kCopyVecs]{};  // test-only EU copy; lanes with i >= nv stay unused
#pragma unroll
                    for (int k = 0; k < kCopyVecs; ++k) {
                        const uint32_t i = uint32_t(k) * kCopyWg + lid;
                        if (i < nv) v[k] = sv[i];
                    }
#pragma unroll
                    for (int k = 0; k < kCopyVecs; ++k) {
                        const uint32_t i = uint32_t(k) * kCopyWg + lid;
                        if (i < nv) dv[i] = v[k];
                    }
                } else {
                    for (uint64_t b = lid; b < nb; b += kCopyWg) dst[b] = src[b];
                }
            });
        });
        uint64_t* tags = sa.tags;
        const uint32_t p = sa.p, j0 = sa.j0;
        struct Rdy { uint64_t v[kPfMaxP]; uint64_t src[kPfMaxP]; } rv{};
        for (uint32_t r = 0; r < p; ++r) { rv.v[r] = ready[r]; rv.src[r] = ca.src[r]; }
        last[par] = side.submit([&](sycl::handler& h) {
            h.single_task([=]() {
                for (uint32_t r = 0; r < p; ++r) {
                    if (rv.src[r] == 0) continue;
                    U64Ref(tags[j0 + r]).store(rv.v[r], sycl::memory_order::release);
                }
            });
        });
    } else {
        // (2) copy-engine queue, in order after the PENDING writes: per chosen slot (rank order)
        // the slot bytes, then its READY tag (8 bytes from the mirror word; the next select of
        // this parity rewrites that word only after this publish completed, I4). Interleaved per
        // slot so the highest-ranked slot is READY first.
        for (uint32_t r = 0; r < n; ++r) {
            const uint32_t j = sa.j0 + r;
            sycl::event ce = bcs.memcpy(job.slots + uint64_t(j) * job.slot_bytes,
                                        reinterpret_cast<const void*>(ca.src[r]), job.slot_bytes);
            last[par] = bcs.memcpy(sa.tags + j, sa.plan + two_p + j, sizeof(uint64_t));
            st->n_copies.fetch_add(1, std::memory_order_relaxed);
            st->n_bytes.fetch_add(job.slot_bytes, std::memory_order_relaxed);
            st->n_publish.fetch_add(1, std::memory_order_relaxed);
            if (rec) {
                std::lock_guard<std::mutex> lk(g_rec->mu);
                g_rec->copies.push_back(ce);
                g_rec->last = last[par];
                g_rec->has_last = true;
            }
        }
        if (rec) {
            ph[4] = host_ns();
            std::lock_guard<std::mutex> lk(g_rec->mu);
            g_rec->phases.insert(g_rec->phases.end(), ph, ph + 5);
        }
    }
}

void worker_main(PfState* st) {
    sycl::queue& side = *st->side;
    sycl::queue& bcs = *st->copy;
    sycl::event last[2];
    bool have[2] = {false, false};
    for (;;) {
        set_phase(st, kPhIdle);
        {
            std::unique_lock<std::mutex> lk(st->mu);
            st->cv_work.wait(lk, [&] { return st->stop.load(std::memory_order_acquire) || !st->fifo.empty(); });
            if (st->fifo.empty()) break;  // stopping, nothing left
        }
        // HOLD_WORKER (test): block before the next item (job or fence) until cleared.
        if (g_test_flags.load(std::memory_order_acquire) & kFlagHoldWorker) set_phase(st, kPhHold);
        hold_while(st, kFlagHoldWorker);
        // I13 (plan §14.2): the successor job's marker is copied (a handle copy, no driver call)
        // under the lock and its status is queried outside it (I11).
        bool next_has = false;
        sycl::event next_marker;
        Job job = [&] {
            std::lock_guard<std::mutex> lk(st->mu);
            Job j = std::move(st->fifo.front());  // move-construct: no event released under the lock
            st->fifo.pop_front();
            st->w_seq.fetch_add(1, std::memory_order_relaxed);
            set_phase(st, j.fence ? kPhFenceWait : kPhJob);
            if (!j.fence) {
                --st->jobs_in_fifo;
                if (!st->fifo.empty() && !st->fifo.front().fence && st->fifo.front().has_marker) {
                    next_marker = st->fifo.front().marker;
                    next_has = true;
                }
            }
            return j;
        }();
        if (job.fence) {
            // Every earlier item is done (FIFO order); wait for the queues to be idle.
            bool bad = false;
            if (!st->process_exit.load(std::memory_order_acquire)) {
                try {
                    side.wait();
                    bcs.wait();
                } catch (const std::exception& e) {
                    latch_error(st, e.what());
                    bad = true;
                } catch (...) {
                    latch_error(st, "fence wait: unknown exception");
                    bad = true;
                }
            }
            {
                std::lock_guard<std::mutex> lk(st->mu);
                st->fence_done = job.fence_id;
                st->fence_bad = st->fence_bad || bad;
            }
            st->cv_done.notify_all();
            continue;
        }
        if (st->stop.load(std::memory_order_acquire) || st->latch.load(std::memory_order_acquire) != 0) {
            st->n_discarded.fetch_add(1, std::memory_order_relaxed);
        } else {
            try {
                // I13 shed: job n+1's marker completed, so the main queue already ran job n's
                // patch (it precedes job n+1's marker); job n writes nothing (no PENDING, mirror,
                // copy or publish) and `last` / `have` keep the last processed job of each parity
                // (I4). One status query, no submission.
                if (next_has && next_marker.get_info<sycl::info::event::command_execution_status>() ==
                                    sycl::info::event_command_status::complete) {
                    st->n_shed.fetch_add(1, std::memory_order_relaxed);
                } else {
                    process_job(st, job, side, bcs, last, have);
                }
            } catch (const sycl::exception& e) {
                latch_error(st, e.what());
            } catch (const std::exception& e) {
                latch_error(st, e.what());
            } catch (...) {
                latch_error(st, "unknown exception");
            }
        }
        st->n_done.fetch_add(1, std::memory_order_relaxed);
        // `job` (its marker event) and `next_marker` are released here, outside the FIFO lock.
    }
    set_phase(st, kPhExitWait);
    if (!st->process_exit.load(std::memory_order_acquire)) {
        try {
            side.wait();
            bcs.wait();
        } catch (...) {
        }
    }
    const bool at_exit = st->process_exit.load(std::memory_order_acquire);
    {
        std::lock_guard<std::mutex> lk(st->mu);
        set_phase(st, kPhExited);
        st->exited = true;
    }
    st->cv_done.notify_all();
    // st->mu is not held here (lock order install_mu -> nothing). `st` stays valid: pf_shutdown
    // leaks every state. A joining pf_shutdown waits in join() until this returns.
    subl::worker_gone(!at_exit);
}

// Bounded drain (I7 + I11). 0 drained; 1 timed out (latched) or a fence's queue wait failed.
int pf_drain() {
    if (g_test_flags.load(std::memory_order_relaxed) & kFlagDropDrain) return 0;  // test-only fault
    PfState* st = g_pf;
    Job f;  // built outside the lock
    f.fence = true;
    std::unique_lock<std::mutex> lk(st->mu);
    if (!st->th) return 0;  // worker never started: nothing was submitted
    if (st->latch.load(std::memory_order_acquire) & kLatchDrainTimeout) return 1;
    if (st->exited) return st->fence_bad ? 1 : 0;
    const uint64_t id = ++st->fence_next;
    f.fence_id = id;
    st->fifo.push_back(std::move(f));
    st->cv_work.notify_one();
    const auto t0 = std::chrono::steady_clock::now();
    const bool done = st->cv_done.wait_for(lk, std::chrono::milliseconds(kPfDrainBoundMs),
                                           [&] { return st->fence_done >= id; });
    if (done) return st->fence_bad ? 1 : 0;
    st->latch.fetch_or(kLatchDrainTimeout, std::memory_order_acq_rel);
    const PfSnap snap = snap_locked(st);  // under st->mu, before the unlock (plan §17.3)
    lk.unlock();
    emit_moment("moe_prefetch.drain", elapsed_ms(t0), "fence", id, snap);
    if (!st->timeout_printed.exchange(true)) {
        std::fprintf(stderr,
                     "[LAIATH] moe_prefetch drain timeout bound_ms=%d: table prefetch off reason=drain_timeout "
                     "(latched; ring/plan/tag memory must not be freed)\n",
                     kPfDrainBoundMs);
    }
    return 1;
}

// Teardown (DA-3 site 6): drain, stop, join. false = the worker did not exit within the bound
// (detached; its state, queues and every buffer it may touch are leaked).
bool pf_shutdown() {
    PfState* st = g_pf;
    auto free_scratch = [](PfState* s) {
        if (s->scratch && s->side) {
            try { sycl::free(s->scratch, s->side->get_context()); } catch (...) {}
        }
        s->scratch = nullptr;
    };
    if (!st->th) {
        subl::uninstall();  // no worker: nothing needs the lock
        free_scratch(st);
        st->ready = false;
        st->side = st->copy = nullptr;
        st->tier = -1;
        st->plan_ok = nullptr;
        st->latch.store(0);
        return true;
    }
    pf_drain();
    {
        std::lock_guard<std::mutex> lk(st->mu);
        st->stop.store(true, std::memory_order_release);
    }
    st->cv_work.notify_all();
    bool exited;
    PfSnap snap{};
    const auto t0 = std::chrono::steady_clock::now();
    {
        std::unique_lock<std::mutex> lk(st->mu);
        exited = st->cv_done.wait_for(lk, std::chrono::milliseconds(kPfDrainBoundMs), [&] { return st->exited; });
        if (!exited) snap = snap_locked(st);  // under st->mu (plan §17.3)
    }
    if (exited) {
        st->th->join();
        subl::uninstall();  // the worker is gone: no submission needs the lock any more
        free_scratch(st);  // the worker exited after waiting its queues idle
        // Quiesced; kept (small leak per runtime instance) so a drain racing the teardown on
        // another thread never touches freed memory.
        g_pf = new PfState();
        return true;
    }
    emit_moment("moe_prefetch.shutdown", elapsed_ms(t0), "worker_exit", snap.fence_next, snap);
    std::fprintf(stderr, "[LAIATH] moe_prefetch worker did not stop within %d ms: detached\n", kPfDrainBoundMs);
    st->th->detach();
    const uint32_t old = st->latch.load();
    g_pf = new PfState();  // the detached worker keeps `st`
    g_pf->latch.store(old | kLatchDrainTimeout);  // prefetch stays off for this process
    g_pf->latch_printed.store(true);
    g_pf->timeout_printed.store(true);
    return false;
}

// Engine thread: create the queues and register the hooks (idempotent).
int pf_init() {
    PfState* st = g_pf;
    if (st->ready) return 0;
    sycl::queue* side = nullptr;
    sycl::queue* copy = nullptr;
    int tier = -1;
    if (laiath_internal_pf_queues_create(&side, &copy, &tier) != 0 || !side || !copy) return -1;
    // I5 (WP-I5): the worker submits only once every Level Zero append is serialized.
    if (subl::install() != 0) return -1;
    if (!st->scratch) {
        st->scratch = sycl::malloc_host<ParScratch>(2, side->get_context());
        if (!st->scratch) {
            std::fprintf(stderr, "[LAIATH] moe_prefetch: host scratch alloc failed\n");
            return -1;
        }
    }
    st->side = side;
    st->copy = copy;
    st->tier = tier;
    laiath_internal_set_prefetch_hooks(&pf_drain, &pf_shutdown);
    laiath_internal_readback_route_prefetch();  // before any job can occupy the copy engine
    st->ready = true;
    return 0;
}

// I9: no GPU call from a static destructor; a still-joinable worker is signalled and detached.
struct PfExitGuard {
    ~PfExitGuard() {
        PfState* st = g_pf;
        if (st && st->th && st->th->joinable()) {
            st->process_exit.store(true, std::memory_order_release);
            st->stop.store(true, std::memory_order_release);
            st->cv_work.notify_all();
            st->th->detach();
        }
    }
} g_pf_exit_guard;

}  // namespace

extern "C" LAIATH_API
int laiath_moe_prefetch_init(void) {
    try {
        return pf_init() == 0 ? 0 : -1;
    } catch (...) {
        return -1;
    }
}

extern "C" LAIATH_API
int laiath_moe_prefetch_tier_engine(void) {
    PfState* st = g_pf;
    return st->ready ? st->tier : -1;
}

extern "C" LAIATH_API
int laiath_moe_prefetch_stage(const LaiathPrefetchStage* s) {
    if (!s) return -1;
    if (!s->table_layer || !s->pred_idx || !s->pred_wgt || !s->tags || !s->used || !s->plan ||
        !s->slots || !s->pf) {
        return -1;
    }
    if (s->p < 1 || s->p > kPfMaxP || s->parity > 1 || s->slot_bytes == 0 || s->vram_lo > s->vram_hi ||
        s->gen == 0 || s->key_base > kPfMaxKey) {
        return -1;
    }
    if (s->n_tok > kPfMaxPred || s->n_used > kPfMaxPred) return -1;
    const uint64_t n_pred = s->n_tok * s->n_used;  // both <= 64: no overflow
    if (n_pred > kPfMaxPred) return -1;
    // Ring extent 2P * slot_bytes must be addressable; EU-copy global ids must fit in int.
    uint64_t ring = 0;
    if (__builtin_mul_overflow(s->slot_bytes, 2 * s->p, &ring)) return -1;
    const uint64_t chunks = (s->slot_bytes + kCopyChunk - 1) / kCopyChunk;
    if (chunks * s->p > 0x7FFFFFFFull / kCopyWg) return -1;

    PfState* st = g_pf;
    try {
        sycl::queue& q = get_queue();
        // The plan mirror must be host-accessible USM (the worker reads it on the host).
        if (st->plan_ok != s->plan) {
            const auto kind = sycl::get_pointer_type(s->plan, q.get_context());
            if (kind != sycl::usm::alloc::host && kind != sycl::usm::alloc::shared) return -1;
            st->plan_ok = s->plan;
        }
        if (n_pred == 0) return 0;  // nothing predicted: nothing queued
        if (pf_init() != 0) return -1;
        if (st->latch.load(std::memory_order_acquire) != 0) return -2;
        bool full;
        {
            std::lock_guard<std::mutex> lk(st->mu);
            full = st->jobs_in_fifo >= kPfFifoDepth;  // only the worker pops: cannot refill before our push
        }
        if (full) {
            st->n_skipped.fetch_add(1, std::memory_order_relaxed);
            if (!st->skip_printed.exchange(true)) {
                std::fprintf(stderr, "[LAIATH] moe_prefetch stage skipped: fifo full depth=%u rc=1 "
                                     "(nothing queued, tags untouched; further skips only counted)\n",
                             kPfFifoDepth);
            }
            return 1;
        }
        const uint32_t flags = g_test_flags.load(std::memory_order_relaxed);
        Job job;
        job.sa = SelectArgs{s->table_layer, s->pred_idx, s->pred_wgt, s->tags, s->used, s->plan, s->pf,
                            s->vram_lo, s->vram_hi, static_cast<uint32_t>(n_pred), s->key_base, s->gen,
                            static_cast<uint32_t>(s->p), static_cast<uint32_t>(s->parity * s->p), s->min_wgt};
        job.slots = s->slots;
        job.slot_bytes = s->slot_bytes;
        job.chunks = static_cast<uint32_t>(chunks);
        const uint64_t spin = uint64_t(flags >> 8) * kSpinUnit;
        job.spin = static_cast<uint32_t>(spin > 0xFFFFFFFFull ? 0xFFFFFFFFull : spin);
        job.eu = (flags & kFlagEuCopy) != 0 || job.spin != 0;
        job.has_marker = (flags & kFlagDropMarker) == 0;
        if (job.has_marker) {
            // Completes after every main-queue command submitted so far (in-order queue).
#ifdef SYCL_EXT_ONEAPI_ENQUEUE_BARRIER
            job.marker = q.ext_oneapi_submit_barrier();
#else
            job.marker = q.single_task([]() {});
#endif
        }
        if (!st->th) {
            st->stop.store(false, std::memory_order_release);
            // The lock is installed now and stays installed until this worker is gone.
            if (subl::worker_started() != 0) return -1;
            try {
                st->th = new std::thread(worker_main, st);
            } catch (...) {
                subl::worker_gone(false);  // the state stays ready: keep the lock for a retry
                throw;
            }
        }
        {
            std::lock_guard<std::mutex> lk(st->mu);
            st->fifo.push_back(std::move(job));
            ++st->jobs_in_fifo;
        }
        st->n_queued.fetch_add(1, std::memory_order_relaxed);
        st->cv_work.notify_one();
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_prefetch_stage error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_prefetch_stage error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_prefetch_stage unknown exception\n");
        return -1;
    }
}

extern "C" LAIATH_API
int laiath_moe_prefetch_patch(const LaiathPrefetchPatch* s) {
    if (!s) return -1;
    if (!s->ptrs || !s->topk_idx || !s->plane_offs || !s->tags || !s->used || !s->slots || !s->pf) return -1;
    if (s->n_total > s->cap_total || s->n_total > 0x7FFFFFFFull || s->n_planes < 1 ||
        s->n_planes > uint64_t(kPfMaxPlanes) || s->p < 1 || s->p > kPfMaxP || s->parity > 1 ||
        s->slot_bytes == 0 || s->vram_lo > s->vram_hi || s->gen == 0 || s->key_base > kPfMaxKey) {
        return -1;
    }
    if (s->n_total == 0) return 0;
    PatchArgs a{};
    for (uint64_t p = 0; p < s->n_planes; ++p) a.off[p] = s->plane_offs[p];
    a.ptrs = s->ptrs;
    a.idx = s->topk_idx;
    a.tags = s->tags;
    a.used = s->used;
    a.pf = s->pf;
    a.lo = s->vram_lo;
    a.hi = s->vram_hi;
    a.slots = reinterpret_cast<uint64_t>(s->slots);
    a.slot_bytes = s->slot_bytes;
    a.n_total = static_cast<uint32_t>(s->n_total);
    a.n_planes = static_cast<uint32_t>(s->n_planes);
    a.key_base = s->key_base;
    a.gen = s->gen;
    a.p = static_cast<uint32_t>(s->p);
    a.j0 = static_cast<uint32_t>(s->parity * s->p);
    try {
        sycl::queue& q = get_queue();
        constexpr int WG = 64;
        const size_t global = (static_cast<size_t>(a.n_total) + WG - 1) / WG * WG;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
                const uint32_t i = static_cast<uint32_t>(it.get_global_id(0));
                if (i >= a.n_total) return;
                const int32_t e = a.idx[i];
                if (e < 0 || uint64_t(a.key_base) + uint64_t(e) > kPfMaxKey) return;
                const uint64_t ptr0 = a.ptrs[i];
                if (ptr0 == 0 || (ptr0 >= a.lo && ptr0 < a.hi)) return;  // unfilled, or VRAM / substituted
                const uint64_t want = pf_tag(a.gen, a.key_base + uint32_t(e), 0u);
                int hit = -1;
                bool pending = false;
                for (uint32_t r = 0; r < a.p; ++r) {
                    // System scope: the READY value is written by the copy engine (plan §13.1).
                    const uint64_t t =
                        U64SysRef(const_cast<uint64_t&>(a.tags[a.j0 + r])).load(sycl::memory_order::acquire);
                    if (t == (want | 1ull)) {
                        hit = int(r);
                        break;
                    }
                    if (t == want) pending = true;
                }
                if (hit >= 0) {
                    const uint32_t j = a.j0 + uint32_t(hit);
                    const uint64_t base = a.slots + uint64_t(j) * a.slot_bytes;
                    for (uint32_t p = 0; p < a.n_planes; ++p) {
                        a.ptrs[size_t(p) * a.n_total + i] = base + a.off[p];
                    }
                    uint32_t expect = 0u;
                    if (U32Ref(a.used[j]).compare_exchange_strong(expect, 1u)) U32Ref(a.pf[1]).fetch_add(1u);
                } else if (pending) {
                    U32Ref(a.pf[2]).fetch_add(1u);
                }
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_prefetch_patch error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_prefetch_patch unknown exception\n");
        return -1;
    }
}

extern "C" LAIATH_API
int laiath_moe_prefetch_drain(void) {
    try {
        return pf_drain();
    } catch (...) {
        return 1;
    }
}

extern "C" LAIATH_API
int laiath_moe_prefetch_test_set_flags(uint32_t flags) {
    g_test_flags.store(flags, std::memory_order_release);
    g_gate_closed.store((flags & kFlagHoldMain) != 0, std::memory_order_release);
    return 0;
}

extern "C" LAIATH_API
int laiath_moe_prefetch_test_submit_path(void) {
    // 1 only when the lock is installed, not bypassed, and has intercepted appends (proof that the
    // tracing layer sees the process's submissions).
    return subl::g_installed.load(std::memory_order_acquire) &&
                   !(g_test_flags.load(std::memory_order_relaxed) & kFlagPreFixSubmit) &&
                   subl::g_locked_calls.load(std::memory_order_relaxed) > 0
               ? 1
               : 0;
}

extern "C" LAIATH_API
int laiath_moe_prefetch_test_stats(uint64_t* out, int n) {
    if (!out || n < 0) return -1;
    PfState* st = g_pf;
    uint64_t v[11];
    v[0] = st->n_queued.load();
    v[1] = st->n_skipped.load();
    v[2] = st->n_done.load();
    v[3] = st->n_discarded.load();
    v[4] = st->n_copies.load();
    v[5] = st->n_bytes.load();
    v[6] = st->n_publish.load();
    v[7] = st->latch.load();
    {
        std::lock_guard<std::mutex> lk(st->mu);
        v[8] = st->jobs_in_fifo;
    }
    v[9] = st->th != nullptr;
    v[10] = st->n_shed.load();
    const int k = n < 11 ? n : 11;
    for (int i = 0; i < k; ++i) out[i] = v[i];
    return k;
}

// TEST ONLY (V12 row=engine): an empty kernel on the MAIN queue whose device timestamps mark the
// main stream's window; recorded for laiath_moe_prefetch_test_times(1, ...).
extern "C" LAIATH_API
int laiath_moe_prefetch_test_stamp(void) {
    try {
        sycl::event e = get_queue().single_task([]() {});
        std::lock_guard<std::mutex> lk(g_rec->mu);
        g_rec->stamps.push_back(e);
        return 0;
    } catch (...) {
        return -1;
    }
}

// TEST ONLY: 1 when the last copy-engine publish recorded under the RECORD flag has not
// completed (prefetch copies in flight), 0 otherwise. One status query, no submission.
extern "C" LAIATH_API
int laiath_moe_prefetch_test_copy_busy(void) {
    sycl::event e;
    {
        std::lock_guard<std::mutex> lk(g_rec->mu);
        if (!g_rec->has_last) return 0;
        e = g_rec->last;
    }
    try {
        return e.get_info<sycl::info::event::command_execution_status>() ==
                       sycl::info::event_command_status::complete
                   ? 0
                   : 1;
    } catch (...) {
        return -1;
    }
}

// TEST ONLY: takes (and clears) the recorded events of `kind` (0 = copy-engine slot copies under
// the RECORD flag, 1 = main-queue stamps) and writes min(count, max_pairs) device (start, end)
// ns pairs. The caller syncs / drains first (each event must be complete). Returns the pairs
// written, -1 on error.
extern "C" bool laiath_queue_profiling_active(void);
extern "C" LAIATH_API
int laiath_moe_prefetch_test_times(int kind, uint64_t* out, int max_pairs) {
    if (!out || max_pairs < 0 || (kind != 0 && kind != 1)) return -1;
    // kind 1 stamps run on the main queue, which has no enable_profiling by default (WP-R4-A1).
    if (kind == 1 && !laiath_queue_profiling_active()) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr, "[LAIATH] laiath_moe_prefetch_test_times(1): main queue has no "
                                 "enable_profiling (default off); call laiath_test_set_queue_profiling(1) "
                                 "before init or set LAIATH_QUEUE_PROFILING=1\n");
        }
        return -1;
    }
    std::vector<sycl::event> ev;
    {
        std::lock_guard<std::mutex> lk(g_rec->mu);
        ev.swap(kind == 0 ? g_rec->copies : g_rec->stamps);
        if (kind == 0) g_rec->has_last = false;
    }
    try {
        int k = 0;
        for (auto& e : ev) {
            if (k >= max_pairs) break;
            out[2 * k] = e.get_profiling_info<sycl::info::event_profiling::command_start>();
            out[2 * k + 1] = e.get_profiling_info<sycl::info::event_profiling::command_end>();
            ++k;
        }
        return k;
    } catch (...) {
        return -1;
    }
}

// TEST ONLY: takes (and clears) the per-job worker phase timestamps recorded under RECORD (host
// steady-clock ns: pop, marker + I4 wait done, reads done, table done, submitted), 5 per
// processed job; writes min(count, max_jobs) jobs, returns the count.
extern "C" LAIATH_API
int laiath_moe_prefetch_test_phases(uint64_t* out, int max_jobs) {
    if (!out || max_jobs < 0) return -1;
    std::vector<uint64_t> v;
    {
        std::lock_guard<std::mutex> lk(g_rec->mu);
        v.swap(g_rec->phases);
    }
    const size_t n = std::min(v.size() / 5, size_t(max_jobs));
    for (size_t i = 0; i < 5 * n; ++i) out[i] = v[i];
    return int(n);
}

extern "C" LAIATH_API
int laiath_moe_prefetch_test_hash(const uint64_t* ptrs, int n_total, const uint64_t* plane_len, int n_planes,
                                  uint32_t spin, uint64_t* out) {
    if (!ptrs || !plane_len || !out || n_total < 0 || n_planes < 1 || n_planes > kPfMaxPlanes) return -1;
    struct HashArgs {
        uint64_t len[kPfMaxPlanes];
        const uint64_t* ptrs;
        uint64_t* out;
        uint32_t n_total, spin;
    } a{};
    for (int p = 0; p < n_planes; ++p) {
        if (plane_len[p] % 8 != 0) return -1;
        a.len[p] = plane_len[p];
    }
    if (n_total == 0) return 0;
    if (uint64_t(n_total) * uint64_t(n_planes) > 0x7FFFFFFFull / 256) return -1;
    a.ptrs = ptrs;
    a.out = out;
    a.n_total = static_cast<uint32_t>(n_total);
    a.spin = spin;
    try {
        sycl::queue& q = get_queue();
        if (g_test_flags.load(std::memory_order_relaxed) & kFlagHoldMain) submit_gate(q);
        constexpr int WG = 256;
        const size_t global = size_t(n_total) * size_t(n_planes) * WG;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
                const uint32_t g = static_cast<uint32_t>(it.get_group(0));  // = p * n_total + i
                const uint32_t p = g / a.n_total;
                const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));
                uint64_t h = 0;
                // A slow reader must read late: the loads' first index depends on the spin result
                // (0 unless the 2^-64 magic hit), so the compiler cannot schedule them above the
                // spin (an independent `if (spin == magic) h = 1` did not order them).
                const uint64_t k0 = a.spin ? (spin_chain(uint64_t(lid) + 1, a.spin) == kSpinMagic ? WG : 0) : 0;
                const uint64_t ptr = a.ptrs[g];
                if (ptr != 0 && (ptr & 7) == 0) {
                    const uint64_t* w = reinterpret_cast<const uint64_t*>(ptr);
                    const uint64_t nw = a.len[p] >> 3;
                    for (uint64_t k = lid + k0; k < nw; k += WG) h += mix64(w[k] ^ (k * kSpinMagic + 0x632BE59BD9B4E019ull));
                }
                const uint64_t sum = sycl::reduce_over_group(it.get_group(), h, sycl::plus<uint64_t>());
                if (lid == 0) a.out[g] = (ptr != 0 && (ptr & 7) == 0) ? sum : 0;
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_prefetch_test_hash error: %s\n", e.what());
        return -1;
    } catch (...) {
        return -1;
    }
}

// Verify-dev hash (plan §13.1; WP-H3b verify mode and the V10 coherence test): out[i] = sum over
// the 8-byte words k of [ptrs[i], + bytes) of mix64(w_k ^ (k * C1 + C2)) mod 2^64 (the same word
// hash as laiath_moe_prefetch_test_hash; 0 for a null / unaligned pointer). Main queue, in order:
// memset(out) then one work-group per kHashChunk bytes of each range, its partial sum added with a
// device-scope atomic (integer addition commutes: the result is deterministic). No dependency on
// any other queue (I1 / I12). ptrs / out: device-accessible (out device USM; the atomics).
extern "C" LAIATH_API
int laiath_moe_prefetch_hash_slots(const uint64_t* ptrs, int n, uint64_t bytes, uint64_t* out) {
    if (!ptrs || !out || n < 0 || bytes == 0 || bytes % 8 != 0) return -1;
    if (n == 0) return 0;
    constexpr int      WG = 256;
    constexpr int      kWordsPerWi = 16;
    constexpr uint64_t kHashChunk = uint64_t(WG) * kWordsPerWi * 8;  // 32 KiB per work-group
    const uint64_t chunks = (bytes + kHashChunk - 1) / kHashChunk;
    if (chunks > 0x7FFFFFFFull / WG || uint64_t(n) * chunks > 0x7FFFFFFFull / WG) return -1;
    const uint32_t nchunks = static_cast<uint32_t>(chunks);
    const uint64_t nw = bytes >> 3;
    try {
        sycl::queue& q = get_queue();
        q.memset(out, 0, size_t(n) * sizeof(uint64_t));
        const size_t global = size_t(n) * size_t(nchunks) * WG;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
                const uint32_t g = static_cast<uint32_t>(it.get_group(0));  // = i * nchunks + c
                const uint32_t i = g / nchunks;
                const uint32_t c = g - i * nchunks;
                const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));
                const uint64_t ptr = ptrs[i];
                uint64_t h = 0;
                if (ptr != 0 && (ptr & 7) == 0) {
                    const uint64_t* w = reinterpret_cast<const uint64_t*>(ptr);
                    const uint64_t k0 = uint64_t(c) * (kHashChunk >> 3);
                    const uint64_t k1 = k0 + (kHashChunk >> 3) < nw ? k0 + (kHashChunk >> 3) : nw;
                    for (uint64_t k = k0 + lid; k < k1; k += WG) {
                        h += mix64(w[k] ^ (k * kSpinMagic + 0x632BE59BD9B4E019ull));
                    }
                }
                const uint64_t sum = sycl::reduce_over_group(it.get_group(), h, sycl::plus<uint64_t>());
                if (lid == 0 && sum != 0) U64Ref(out[i]).fetch_add(sum);
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_prefetch_hash_slots error: %s\n", e.what());
        return -1;
    } catch (...) {
        return -1;
    }
}
