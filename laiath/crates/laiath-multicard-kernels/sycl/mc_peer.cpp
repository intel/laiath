// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Multi-card (2xB70 TP+EP) Level Zero peer-push primitive (KD1; plan.md section 2, contracts C-CTX / C-PEER).
//
// One process, one thread per card. Cross-card data moves ONLY by a push: a copy executed on the SOURCE card's
// immediate "comm" list whose destination is a receive (rx) buffer allocated on the peer (DA-5, prd.md:18). No
// function here reads peer memory with a peer-executed copy or kernel; every reduce reads the card's own memory.
//
// Sync: E[rank][coll_id] events live in one host-visible multi-device pool (RT-14/RT-19). A push signals
// E[rank][k] from a barrier appended after its copy on a comm list created WITHOUT the in-order flag (on the box
// both the copy's own signal event and an in-order list's barrier signal were seen early, see laiath_mc_push and
// laiath_mc_ctx_create), once the copy has completed (finished reading the source partial, bytes readable at the peer). Before the in-place reduce of
// collective k, rank r depends on BOTH E[peer][k] (its rx landed) and E[r][k] (its own outgoing copy finished
// reading P_r) (plan 2.3c, RT-1). Mode 1 (M2, the S1 default; V03 2026-12-12 printed m1=no) host-waits both
// with a 30 s bound; mode 0 (M1, optional, only where V03 printed m1=yes) makes the next compute submission
// depend on them device-side.
//
// Level Zero entry points are resolved from the loader at run time (same pattern as gpu_runtime.cpp `pfze`),
// with the few descriptor structs mirrored from ze_api.h v1.x (ABI-stable), so the build needs no L0 headers.
//
// Not used by the single-card path: nothing here touches g_queue or any gpu_runtime.cpp global. Each card is an McCard
// (mc_device_ctx.h) whose generic execution state is a LaiathExecCtx reached only through the laiath_exec_ctx C API of
// gpu_runtime.cpp (create / bind / bound / flush_pending / pending_copies / release; KDLL-1b2): no LaiathExecCtx field
// is read here.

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
#include <cstdint>
#include <cstdio>
#include <exception>
#include <type_traits>
#include <vector>

#include "mc_api.h"
#include "mc_device_ctx.h"

namespace mcze {
// ze_api.h (v1.x) values used here.
constexpr int kSuccess = 0;
constexpr int kNotReady = 1;
constexpr uint32_t kStypeGroupProps = 0x6;
constexpr uint32_t kStypeQueueDesc = 0xe;
constexpr uint32_t kStypeEventPoolDesc = 0x10;
constexpr uint32_t kStypeEventDesc = 0x11;
constexpr uint32_t kStypeMemAllocProps = 0x17;
constexpr uint32_t kGroupCompute = 1u, kGroupCopy = 2u;
constexpr uint32_t kQueueAsync = 2u;
constexpr uint32_t kPoolHostVisible = 1u;
constexpr uint32_t kScopeHost = 4u;

struct GroupProps { uint32_t stype; void* pNext; uint32_t flags; size_t maxMemoryFillPatternSize; uint32_t numQueues; };
struct QueueDesc { uint32_t stype; const void* pNext; uint32_t ordinal; uint32_t index; uint32_t flags; uint32_t mode; uint32_t priority; };
struct EventPoolDesc { uint32_t stype; const void* pNext; uint32_t flags; uint32_t count; };
struct EventDesc { uint32_t stype; const void* pNext; uint32_t index; uint32_t signal; uint32_t wait; };
struct MemAllocProps { uint32_t stype; void* pNext; uint32_t type; uint64_t id; uint64_t pageSize; };

struct Api {
    int (*get_groups)(ze_device_handle_t, uint32_t*, GroupProps*) = nullptr;
    int (*create_imm)(ze_context_handle_t, ze_device_handle_t, const QueueDesc*, ze_command_list_handle_t*) = nullptr;
    int (*list_destroy)(ze_command_list_handle_t) = nullptr;
    int (*append_copy)(ze_command_list_handle_t, void*, const void*, size_t, ze_event_handle_t, uint32_t, ze_event_handle_t*) = nullptr;
    int (*append_barrier)(ze_command_list_handle_t, ze_event_handle_t, uint32_t, ze_event_handle_t*) = nullptr;
    int (*list_host_sync)(ze_command_list_handle_t, uint64_t) = nullptr;
    int (*pool_create)(ze_context_handle_t, const EventPoolDesc*, uint32_t, ze_device_handle_t*, ze_event_pool_handle_t*) = nullptr;
    int (*pool_destroy)(ze_event_pool_handle_t) = nullptr;
    int (*pool_get_flags)(ze_event_pool_handle_t, uint32_t*) = nullptr;
    int (*event_create)(ze_event_pool_handle_t, const EventDesc*, ze_event_handle_t*) = nullptr;
    int (*event_destroy)(ze_event_handle_t) = nullptr;
    int (*event_host_sync)(ze_event_handle_t, uint64_t) = nullptr;
    int (*event_host_signal)(ze_event_handle_t) = nullptr;
    int (*event_host_reset)(ze_event_handle_t) = nullptr;
    int (*event_query)(ze_event_handle_t) = nullptr;
    int (*mem_props)(ze_context_handle_t, const void*, MemAllocProps*, ze_device_handle_t*) = nullptr;
    int (*can_access_peer)(ze_device_handle_t, ze_device_handle_t, uint8_t*) = nullptr;
    bool ok = false;
};

static void* sym(const char* name) {
#ifdef _WIN32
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

template <class F> static bool load(F& f, const char* name) {
    f = reinterpret_cast<F>(sym(name));
    return f != nullptr;
}

static const Api& api() {
    static const Api a = [] {
        Api x;
        bool ok = true;
        ok &= load(x.get_groups, "zeDeviceGetCommandQueueGroupProperties");
        ok &= load(x.create_imm, "zeCommandListCreateImmediate");
        ok &= load(x.list_destroy, "zeCommandListDestroy");
        ok &= load(x.append_copy, "zeCommandListAppendMemoryCopy");
        ok &= load(x.append_barrier, "zeCommandListAppendBarrier");
        ok &= load(x.list_host_sync, "zeCommandListHostSynchronize");
        ok &= load(x.pool_create, "zeEventPoolCreate");
        ok &= load(x.pool_destroy, "zeEventPoolDestroy");
        ok &= load(x.pool_get_flags, "zeEventPoolGetFlags");
        ok &= load(x.event_create, "zeEventCreate");
        ok &= load(x.event_destroy, "zeEventDestroy");
        ok &= load(x.event_host_sync, "zeEventHostSynchronize");
        ok &= load(x.event_host_signal, "zeEventHostSignal");
        ok &= load(x.event_host_reset, "zeEventHostReset");
        ok &= load(x.event_query, "zeEventQueryStatus");
        ok &= load(x.mem_props, "zeMemGetAllocProperties");
        ok &= load(x.can_access_peer, "zeDeviceCanAccessPeer");
        x.ok = ok;
        if (!ok) std::fprintf(stderr, "[LAIATH] mc_peer: Level Zero loader symbols missing\n");
        return x;
    }();
    return a;
}
}  // namespace mcze

namespace {
constexpr auto ZB = sycl::backend::ext_oneapi_level_zero;
namespace zo = sycl::ext::oneapi::level_zero;

// Return codes (C-PEER): 0 ok, -1 bad argument / no shared context, -2 Level Zero loader symbols missing,
// -3 push-only violation (DA-5), -4 Level Zero / SYCL failure, -6 host wait timeout, -7 coll_id >= n_ev.
constexpr int kErrArg = -1, kErrApi = -2, kErrPushOnly = -3, kErrRuntime = -4, kErrTimeout = -6, kErrOverflow = -7;
constexpr uint64_t kHostWaitNs = 30ull * 1000000000ull;  // plan 2.3g / 2.4: no host wait is unbounded

// The process's multi-card shared context (one runtime per process); events_release / events_reset / ptr_device
// address it. FIX3: a second shared context is refused while one is live (it would silently re-point those entry
// points at the newer context).
std::atomic<McShared*> g_shared{nullptr};

std::vector<sycl::device> l0_gpus() {
    // Same filter and order as laiath_gpu_init / laiath_gpu_device_count, so l0 indices agree.
    std::vector<sycl::device> out;
    for (const auto& d : sycl::device::get_devices(sycl::info::device_type::gpu))
        if (d.get_backend() == ZB) out.push_back(d);
    return out;
}

template <class T> std::vector<ze_event_handle_t> native_events(const T& v) {
    std::vector<ze_event_handle_t> out;
    if constexpr (std::is_convertible_v<T, ze_event_handle_t>) out.push_back(static_cast<ze_event_handle_t>(v));
    else out.assign(v.begin(), v.end());
    out.erase(std::remove(out.begin(), out.end(), nullptr), out.end());
    return out;
}

// The card bound on this thread by laiath_mc_ctx_bind (its exec is the thread's bound execution context).
thread_local McCard* t_bound_card = nullptr;

ze_event_handle_t ev_at(const McShared* s, int rank, int k) { return s->ev[size_t(rank) * size_t(s->n_ev) + size_t(k)]; }

// 0 when (rank, k) addresses an event of an initialized 2-rank pool, else the C-PEER error code.
int coll_rc(const McShared* s, int rank, int k) {
    if (!s || s->ev.empty() || s->rank_dev.size() != 2 || (rank != 0 && rank != 1) || k < 0) return kErrArg;
    return k < s->n_ev ? 0 : kErrOverflow;
}

// Owner device of a USM pointer in the shared context; nullptr for host / unknown memory.
ze_device_handle_t owner_of(const McShared* s, const void* p) {
    const auto& a = mcze::api();
    mcze::MemAllocProps pr{};
    pr.stype = mcze::kStypeMemAllocProps;
    ze_device_handle_t d = nullptr;
    if (a.mem_props(s->zctx, p, &pr, &d) != mcze::kSuccess) return nullptr;
    if (pr.type != 2u && pr.type != 3u) return nullptr;  // ZE_MEMORY_TYPE_DEVICE / _SHARED only
    return d;
}

int host_wait(ze_event_handle_t e, uint64_t ns) {
    const int r = mcze::api().event_host_sync(e, ns);
    if (r == mcze::kSuccess) return 0;
    return r == mcze::kNotReady ? kErrTimeout : kErrRuntime;
}

void drop_held_upto(McCard* c, int k) {
    while (!c->held.empty() && c->held.front().first <= k) c->held.pop_front();
}

void destroy_events(McShared* s) {
    const auto& a = mcze::api();
    for (auto e : s->ev) if (e) a.event_destroy(e);
    s->ev.clear();
    if (s->pool) a.pool_destroy(s->pool);
    s->pool = nullptr;
    s->n_ev = 0;
}
}  // namespace

extern "C" {

// ------------------------------------------------------------------ C-CTX

// Shared multi-device context over the devices of l0_idx[0..n) (per rank). A repeated index is Loopback: both
// ranks on one card; the device list is de-duplicated before the context is created (RT-32).
LAIATH_MC_API void* laiath_mc_shared_ze_context(const int* l0_idx, int n) {
    if (!l0_idx || n < 1 || n > 2) return nullptr;
    try {
        if (!mcze::api().ok) return nullptr;
        const auto gpus = l0_gpus();
        auto* s = new McShared();
        for (int r = 0; r < n; ++r) {
            const int i = l0_idx[r];
            if (i < 0 || i >= int(gpus.size())) {
                std::fprintf(stderr, "[LAIATH] mc_peer: l0 index %d out of range (%zu L0 GPU(s))\n", i, gpus.size());
                delete s;
                return nullptr;
            }
            s->l0_idx.push_back(i);
            s->rank_dev.push_back(gpus[i]);
            s->rank_zdev.push_back(sycl::get_native<ZB>(gpus[i]));
            bool seen = false;
            for (const auto& u : s->uniq_dev) seen = seen || u == gpus[i];
            if (!seen) s->uniq_dev.push_back(gpus[i]);
        }
        s->loopback = s->uniq_dev.size() < s->rank_dev.size();
        McShared* none = nullptr;
        if (!g_shared.compare_exchange_strong(none, s)) {
            std::fprintf(stderr, "[LAIATH] mc_peer: a multi-card shared context is already live (%p); destroy it "
                                 "before creating another\n", static_cast<void*>(none));
            delete s;
            return nullptr;
        }
        try {
            s->ctx = new sycl::context(s->uniq_dev);
            s->zctx = sycl::get_native<ZB>(*s->ctx);
        } catch (...) {
            g_shared.store(nullptr);
            delete s->ctx;
            delete s;
            throw;
        }
        return s;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] mc_peer: shared context: %s\n", e.what());
        return nullptr;
    }
}

// Destroys the event pool and the shared context. Every McCard created on it must be destroyed first.
LAIATH_MC_API void laiath_mc_shared_destroy(void* shared) {
    auto* s = static_cast<McShared*>(shared);
    if (!s) return;
    McShared* expect = s;
    g_shared.compare_exchange_strong(expect, nullptr);
    destroy_events(s);
    delete s->ctx;
    delete s;
}

// Per-card context on l0_idx: in-order compute queue and the comm list (copy-only engine when the device has one,
// else compute; V03 2026-12-12 engine=copy, plan 2.2). *rc: 0 ok, else a C-PEER error code.
LAIATH_MC_API void* laiath_mc_ctx_create(int l0_idx, void* shared, int* rc) {
    auto set_rc = [&](int v) { if (rc) *rc = v; };
    auto* s = static_cast<McShared*>(shared);
    if (!s) { set_rc(kErrArg); return nullptr; }
    int which = -1;
    for (size_t r = 0; r < s->l0_idx.size(); ++r) if (s->l0_idx[r] == l0_idx) which = int(r);
    if (which < 0) { set_rc(kErrArg); return nullptr; }
    const auto& a = mcze::api();
    if (!a.ok) { set_rc(kErrApi); return nullptr; }
    auto* c = new McCard();
    try {
        c->l0_idx = l0_idx;
        c->shared = s;
        c->dev = s->rank_dev[which];
        c->zdev = s->rank_zdev[which];
        c->q_compute = new sycl::queue(*s->ctx, c->dev, sycl::property_list{sycl::property::queue::in_order{}});
        // Generic execution context on the card's queue (KDLL-1b2): queue / allocations / scratch / staging.
        c->exec = static_cast<LaiathExecCtx*>(laiath_exec_ctx_create(c->q_compute, s->ctx, &c->dev));
        if (!c->exec) throw std::runtime_error("laiath_exec_ctx_create");
        uint32_t ng = 0;
        if (a.get_groups(c->zdev, &ng, nullptr) != mcze::kSuccess || ng == 0 || ng > 64) throw std::runtime_error("queue groups");
        std::vector<mcze::GroupProps> gp(ng);
        for (auto& g : gp) { g = {}; g.stype = mcze::kStypeGroupProps; }
        if (a.get_groups(c->zdev, &ng, gp.data()) != mcze::kSuccess) throw std::runtime_error("queue groups");
        int cmp = -1, cpy = -1;
        for (uint32_t i = 0; i < ng; ++i) {
            if ((gp[i].flags & mcze::kGroupCompute) && cmp < 0) cmp = int(i);
            if ((gp[i].flags & mcze::kGroupCopy) && !(gp[i].flags & mcze::kGroupCompute) && cpy < 0) cpy = int(i);
        }
        if (cmp < 0 && cpy < 0) throw std::runtime_error("no compute or copy ordinal");
        c->comm_is_copy = cpy >= 0;
        c->comm_ordinal = uint32_t(c->comm_is_copy ? cpy : cmp);
        mcze::QueueDesc qd{};
        qd.stype = mcze::kStypeQueueDesc;
        qd.ordinal = c->comm_ordinal;
        qd.index = 0;
        // Not ZE_COMMAND_QUEUE_FLAG_IN_ORDER: on a box where the probe printed m1=no (2xB70, 2026-12-13) an event signalled from an
        // in-order list was seen signalled by the peer's host wait before the pushed bytes were readable by the
        // peer's next kernel (push_8k_m2_threaded failed at call 0-2 in every run; allreduce_2card_m2 and the WP1b
        // set read the previous collective's rx). With flags = 0 the same host-wait M2 passed 5/5 threaded runs and
        // allreduce_2card_m2. Order on this list comes from the barrier laiath_mc_push appends after each copy (a
        // barrier waits for every earlier command and holds every later one), so copies stay serialized.
        qd.flags = 0;
        qd.mode = mcze::kQueueAsync;
        const int zr = a.create_imm(s->zctx, c->zdev, &qd, &c->comm);
        if (zr != mcze::kSuccess || !c->comm) {
            std::fprintf(stderr, "[LAIATH] mc_peer: zeCommandListCreateImmediate 0x%x\n", zr);
            throw std::runtime_error("comm list");
        }
        std::fprintf(stderr, "[LAIATH] mc_peer: ctx l0=%d comm engine=%s ordinal=%u loopback=%d\n", l0_idx,
                     c->comm_is_copy ? "copy" : "compute", c->comm_ordinal, int(s->loopback));
        set_rc(0);
        return c;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] mc_peer: ctx create l0=%d: %s\n", l0_idx, e.what());
        if (c->comm) a.list_destroy(c->comm);
        laiath_exec_ctx_release(c->exec);
        delete c->q_compute;
        delete c;
        set_rc(kErrRuntime);
        return nullptr;
    }
}

// Binds ctx's execution context to the calling thread (null unbinds). KD2 routes the gpu_runtime accessors through it.
LAIATH_MC_API int laiath_mc_ctx_bind(void* ctx) {
    auto* c = static_cast<McCard*>(ctx);
    const int rc = laiath_exec_ctx_bind(c ? c->exec : nullptr);
    if (rc == 0) t_bound_card = c;
    return rc;
}

// The card whose execution context is the calling thread's bound one (the slot get_queue() and every routed
// gpu_runtime.cpp entry point read, laiath_exec_ctx_bound), else null.
LAIATH_MC_API void* laiath_mc_ctx_bound(void) {
    void* e = laiath_exec_ctx_bound();
    return (e && t_bound_card && t_bound_card->exec == e) ? t_bound_card : nullptr;
}

LAIATH_MC_API void laiath_mc_ctx_destroy(void* ctx) {
    auto* c = static_cast<McCard*>(ctx);
    if (!c) return;
    if (t_bound_card == c) t_bound_card = nullptr;  // laiath_exec_ctx_release unbinds c->exec on this thread
    const auto& a = mcze::api();
    try { c->q_compute->wait(); } catch (...) {}
    if (c->comm) {
        // FIX3: destroy the comm list only once it is drained; on a failed or timed-out sync leak it (a destroyed
        // list with a copy still in flight is a use-after-free in the driver).
        const int zr = a.list_host_sync(c->comm, kHostWaitNs);
        if (zr == mcze::kSuccess) {
            a.list_destroy(c->comm);
        } else {
            std::fprintf(stderr, "[LAIATH] mc_peer: ctx destroy l0=%d: comm list host sync 0x%x; list leaked, not "
                                 "destroyed\n", c->l0_idx, zr);
        }
        c->comm = nullptr;
    }
    c->held.clear();
    laiath_exec_ctx_release(c->exec);  // per-context staging / bounce / marker / pending list / owned USM (queue drained)
    delete c->q_compute;
    delete c;
}

// Count of the context's unflushed async-copy events (KD2 fills the list; RT-46 diagnostics observable).
LAIATH_MC_API int laiath_mc_pending_copies(void* ctx) {
    auto* c = static_cast<McCard*>(ctx);
    return c ? laiath_exec_ctx_pending_copies(c->exec) : kErrArg;
}

// ------------------------------------------------------------------ C-PEER

LAIATH_MC_API int laiath_mc_can_access_peer(int l0_a, int l0_b, int* out) {
    if (!out) return kErrArg;
    *out = 0;
    try {
        const auto& a = mcze::api();
        if (!a.can_access_peer) return kErrApi;
        const auto gpus = l0_gpus();
        if (l0_a < 0 || l0_b < 0 || l0_a >= int(gpus.size()) || l0_b >= int(gpus.size())) return kErrArg;
        uint8_t can = 0;
        if (a.can_access_peer(sycl::get_native<ZB>(gpus[l0_a]), sycl::get_native<ZB>(gpus[l0_b]), &can) != mcze::kSuccess)
            return kErrRuntime;
        *out = can ? 1 : 0;
        return 0;
    } catch (...) {
        return kErrRuntime;
    }
}

// Receive buffer (or any device buffer) on ctx's device, in the shared context.
LAIATH_MC_API void* laiath_mc_rx_alloc(void* ctx, size_t bytes) {
    auto* c = static_cast<McCard*>(ctx);
    if (!c || bytes == 0) return nullptr;
    try {
        return sycl::malloc_device(bytes, c->dev, *c->shared->ctx);
    } catch (...) {
        return nullptr;
    }
}

LAIATH_MC_API void laiath_mc_free(void* ctx, void* p) {
    auto* c = static_cast<McCard*>(ctx);
    if (!c || !p) return;
    sycl::free(p, *c->shared->ctx);
}

// Event pool: n_ev events per rank, host visible, on the de-duplicated device list (RT-2, RT-14, RT-32).
LAIATH_MC_API int laiath_mc_events_init(void* shared, int n_ev) {
    auto* s = static_cast<McShared*>(shared);
    if (!s || n_ev < 1) return kErrArg;
    const auto& a = mcze::api();
    if (!a.ok) return kErrApi;
    destroy_events(s);
    const int ranks = int(s->rank_dev.size());
    std::vector<ze_device_handle_t> devs;
    for (const auto& d : s->uniq_dev) devs.push_back(sycl::get_native<ZB>(d));
    mcze::EventPoolDesc pd{};
    pd.stype = mcze::kStypeEventPoolDesc;
    pd.flags = mcze::kPoolHostVisible;
    pd.count = uint32_t(n_ev) * uint32_t(ranks);
    if (a.pool_create(s->zctx, &pd, uint32_t(devs.size()), devs.data(), &s->pool) != mcze::kSuccess) {
        s->pool = nullptr;
        return kErrRuntime;
    }
    s->n_ev = n_ev;
    s->ev.assign(size_t(pd.count), nullptr);
    for (uint32_t i = 0; i < pd.count; ++i) {
        mcze::EventDesc ed{};
        ed.stype = mcze::kStypeEventDesc;
        ed.index = i;
        ed.signal = mcze::kScopeHost;
        ed.wait = mcze::kScopeHost;
        if (a.event_create(s->pool, &ed, &s->ev[i]) != mcze::kSuccess) {
            destroy_events(s);
            return kErrRuntime;
        }
    }
    return 0;
}

// Pool creation flags read back (diagnostics: the pool must be host visible, RT-14).
LAIATH_MC_API int laiath_mc_events_pool_flags(void* shared, uint32_t* flags) {
    auto* s = static_cast<McShared*>(shared);
    if (!s || !flags || !s->pool) return kErrArg;
    return mcze::api().pool_get_flags(s->pool, flags) == mcze::kSuccess ? 0 : kErrRuntime;
}

// Push `bytes` from src (on ctx's device, the source) into dst_peer (on the peer rank's device) with the source
// card's comm list. The copy waits on all compute work submitted so far on ctx's compute queue; a barrier after it
// on the same list (not an in-order list, see laiath_mc_ctx_create) signals E[rank][coll_id] once the copy has completed. DA-5: src must be device memory of ctx's device and of rank `rank`; dst must
// belong to the peer rank's device (equal to ctx's device only in a Loopback context).
LAIATH_MC_API int laiath_mc_push(void* src_ctx, void* dst_peer, const void* src, size_t bytes, int rank, int coll_id) {
    auto* c = static_cast<McCard*>(src_ctx);
    if (!c || !dst_peer || !src || bytes == 0) return kErrArg;
    McShared* s = c->shared;
    if (const int e = coll_rc(s, rank, coll_id)) return e;
    const auto& a = mcze::api();
    const int peer = 1 - rank;
    if (s->rank_zdev[rank] != c->zdev) {
        std::fprintf(stderr, "[LAIATH] mc_peer: push rank %d from a context on l0 %d (rank device l0 %d)\n", rank, c->l0_idx, s->l0_idx[rank]);
        return kErrPushOnly;
    }
    const ze_device_handle_t src_dev = owner_of(s, src), dst_dev = owner_of(s, dst_peer);
    if (src_dev != c->zdev || dst_dev != s->rank_zdev[peer] || (dst_dev == c->zdev && !s->loopback)) {
        std::fprintf(stderr, "[LAIATH] mc_peer: push-only violation: src %s source device, dst %s peer device (rank %d, coll %d)\n",
                     src_dev == c->zdev ? "on" : "NOT on", dst_dev == s->rank_zdev[peer] ? "on" : "NOT on", rank, coll_id);
        return kErrPushOnly;
    }
    try {
        // Pending async copies of this context first get their anchor (RT-46), so the barrier below orders them.
        laiath_exec_ctx_flush_pending(c->exec);
        // Dependency on the compute queue: a barrier's native event (the partial's producer and everything before).
        sycl::event b = c->q_compute->ext_oneapi_submit_barrier();
        std::vector<ze_event_handle_t> waits;
        try { waits = native_events(sycl::get_native<ZB>(b)); } catch (const std::exception&) { waits.clear(); }
        if (waits.empty()) c->q_compute->wait();  // no native event exposed: order by a host wait instead
        else c->held.emplace_back(coll_id, b);
        // E[rank][coll_id] is signalled by a barrier appended after the copy, never by the copy itself: on
        // a box where the probe printed m1=no (B70, 2026-12-13) an event passed as the copy's own signal event was observed signalled
        // by the host before the copied bytes were readable (KD1 U1 loopback_allreduce_1card: 3/3 runs failed with
        // stale RX after zeEventHostSynchronize returned; with the barrier signal 16/16 runs passed, same binary).
        int zr = a.append_copy(c->comm, dst_peer, src, bytes, nullptr, uint32_t(waits.size()),
                               waits.empty() ? nullptr : waits.data());
        if (zr != mcze::kSuccess) {
            std::fprintf(stderr, "[LAIATH] mc_peer: zeCommandListAppendMemoryCopy 0x%x (rank %d, coll %d)\n", zr, rank, coll_id);
            return kErrRuntime;
        }
        zr = a.append_barrier(c->comm, ev_at(s, rank, coll_id), 0, nullptr);
        if (zr != mcze::kSuccess) {
            std::fprintf(stderr, "[LAIATH] mc_peer: zeCommandListAppendBarrier 0x%x (rank %d, coll %d)\n", zr, rank, coll_id);
            return kErrRuntime;
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] mc_peer: push: %s\n", e.what());
        return kErrRuntime;
    }
}

// Before the in-place reduce of collective coll_id: the next compute submission on ctx depends on BOTH
// E[peer][coll_id] (rx landed) and E[rank][coll_id] (own outgoing copy finished reading the partial), plan 2.3c.
// mode 1 = M2 host waits (30 s bound -> -6); mode 0 = M1 device dependency (barrier on the compute queue).
LAIATH_MC_API int laiath_mc_wait_coll(void* ctx, int rank, int coll_id, int mode) {
    auto* c = static_cast<McCard*>(ctx);
    if (!c) return kErrArg;
    McShared* s = c->shared;
    if (const int e = coll_rc(s, rank, coll_id)) return e;
    if (s->rank_zdev[rank] != c->zdev) return kErrArg;
    const ze_event_handle_t e_peer = ev_at(s, 1 - rank, coll_id), e_own = ev_at(s, rank, coll_id);
    try {
        if (mode == 1) {
            const auto t0 = std::chrono::steady_clock::now();
            int r = host_wait(e_peer, kHostWaitNs);
            if (r != 0) return r;
            const uint64_t spent = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
            r = host_wait(e_own, spent < kHostWaitNs ? kHostWaitNs - spent : 0);
            if (r != 0) return r;
            drop_held_upto(c, coll_id);
            return 0;
        }
        if (mode == 0) {
            std::vector<sycl::event> deps{sycl::make_event<ZB>({e_peer, zo::ownership::keep}, *s->ctx),
                                          sycl::make_event<ZB>({e_own, zo::ownership::keep}, *s->ctx)};
            c->q_compute->ext_oneapi_submit_barrier(deps);
            return 0;
        }
        return kErrArg;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] mc_peer: wait_coll: %s\n", e.what());
        return kErrRuntime;
    }
}

// Call-end drain (plan 2.3f): host-wait the context's last push E[rank][last_coll_id] (skipped when < 0) and the
// compute queue. Only after both ranks drained may the control thread reset the call's events.
LAIATH_MC_API int laiath_mc_drain(void* ctx, int rank, int last_coll_id) {
    auto* c = static_cast<McCard*>(ctx);
    if (!c) return kErrArg;
    McShared* s = c->shared;
    if (last_coll_id >= 0) {
        if (const int e = coll_rc(s, rank, last_coll_id)) return e;
        const int r = host_wait(ev_at(s, rank, last_coll_id), kHostWaitNs);
        if (r != 0) return r;
    }
    try {
        c->q_compute->wait_and_throw();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] mc_peer: drain: %s\n", e.what());
        return kErrRuntime;
    }
    c->held.clear();
    return 0;
}

// Worker-error release (plan 2.3g): host-signal every not-yet-signalled E[*][k], k < n_coll, so no peer wait
// stays pending. Called by the control thread.
LAIATH_MC_API int laiath_mc_events_release(int n_coll) {
    McShared* s = g_shared;
    if (!s || n_coll < 0) return kErrArg;
    const auto& a = mcze::api();
    const int n = std::min(n_coll, s->n_ev);
    int rc = 0;
    for (int r = 0; r < int(s->rank_dev.size()); ++r)
        for (int k = 0; k < n; ++k) {
            ze_event_handle_t e = ev_at(s, r, k);
            if (a.event_query(e) == mcze::kNotReady && a.event_host_signal(e) != mcze::kSuccess) rc = kErrRuntime;
        }
    return rc;
}

// Resets E[*][k], k < n_coll. Only after both ranks' drains (no signal or dependent work in flight).
LAIATH_MC_API int laiath_mc_events_reset(int n_coll) {
    McShared* s = g_shared;
    if (!s || n_coll < 0) return kErrArg;
    const auto& a = mcze::api();
    const int n = std::min(n_coll, s->n_ev);
    int rc = 0;
    for (int r = 0; r < int(s->rank_dev.size()); ++r)
        for (int k = 0; k < n; ++k)
            if (a.event_host_reset(ev_at(s, r, k)) != mcze::kSuccess) rc = kErrRuntime;
    return rc;
}

// Reduce of a 2-rank all-reduce: out[i] = rank0_operand[i] + rank1_operand[i] on ctx's compute queue.
// Operand order is fixed by rank, never by caller (DA-1): rank 0 passes (P_0, RX_0), rank 1 passes (RX_1, P_1),
// so both ranks evaluate the same expression on the same values and hold bit-identical sums. out may alias
// either operand (in-place reduce). Reuse rationale: the element_wise.cpp adds launch on the single-card global
// queue (get_queue()), which KD1 must not route; this kernel runs on the bound card's own queue.
LAIATH_MC_API int laiath_mc_add_f32(void* ctx, float* out, const float* rank0_operand, const float* rank1_operand, size_t n) {
    auto* c = static_cast<McCard*>(ctx);
    if (!c || !out || !rank0_operand || !rank1_operand) return kErrArg;
    if (n == 0) return 0;
    try {
        laiath_exec_ctx_flush_pending(c->exec);  // an operand written by a pending async copy is ordered first (RT-46)
        c->q_compute->parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            out[i] = rank0_operand[i] + rank1_operand[i];
        });
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] mc_peer: add_f32: %s\n", e.what());
        return kErrRuntime;
    }
}

// Local copy on ctx (the logits rx -> buf.logits copy, plan 1 step 3). Device-to-device copies run as a copy
// kernel on the in-order compute queue (a bare queue.memcpy is not ordered against later kernels on this stack,
// see gpu_runtime.cpp's ordered async copy note); a copy with a host pointer on either side drains the queue
// and completes before returning.
LAIATH_MC_API int laiath_mc_copy_d2d(void* ctx, void* dst, const void* src, size_t bytes) {
    auto* c = static_cast<McCard*>(ctx);
    if (!c || !dst || !src) return kErrArg;
    if (bytes == 0) return 0;
    try {
        laiath_exec_ctx_flush_pending(c->exec);  // a source written by a pending async copy is ordered first (RT-46)
        sycl::queue& q = *c->q_compute;
        const auto& sc = *c->shared->ctx;
        const bool dev_dst = sycl::get_pointer_type(dst, sc) != sycl::usm::alloc::unknown &&
                             sycl::get_pointer_type(dst, sc) != sycl::usm::alloc::host;
        const bool dev_src = sycl::get_pointer_type(src, sc) != sycl::usm::alloc::unknown &&
                             sycl::get_pointer_type(src, sc) != sycl::usm::alloc::host;
        if (!(dev_dst && dev_src)) {
            q.wait_and_throw();
            q.memcpy(dst, src, bytes).wait_and_throw();
            return 0;
        }
        if (bytes % 4 == 0 && (reinterpret_cast<uintptr_t>(dst) % 4) == 0 && (reinterpret_cast<uintptr_t>(src) % 4) == 0) {
            auto* d = static_cast<uint32_t*>(dst);
            const auto* s = static_cast<const uint32_t*>(src);
            q.parallel_for(sycl::range<1>(bytes / 4), [=](sycl::id<1> i) { d[i] = s[i]; });
        } else {
            auto* d = static_cast<uint8_t*>(dst);
            const auto* s = static_cast<const uint8_t*>(src);
            q.parallel_for(sycl::range<1>(bytes), [=](sycl::id<1> i) { d[i] = s[i]; });
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] mc_peer: copy_d2d: %s\n", e.what());
        return kErrRuntime;
    }
}

// Owner device (l0 index) of a USM pointer, via zeMemGetAllocProperties in the shared context (RT-37).
LAIATH_MC_API int laiath_mc_ptr_device(const void* p, int* l0_idx) {
    if (!p || !l0_idx) return kErrArg;
    *l0_idx = -1;
    McShared* s = g_shared;
    if (!s) return kErrArg;
    try {
        const ze_device_handle_t d = owner_of(s, p);
        if (!d) return kErrArg;
        const auto gpus = l0_gpus();
        for (size_t i = 0; i < gpus.size(); ++i)
            if (sycl::get_native<ZB>(gpus[i]) == d) { *l0_idx = int(i); return 0; }
        return kErrArg;
    } catch (...) {
        return kErrRuntime;
    }
}

}  // extern "C"
