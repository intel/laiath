// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// cpu_expert_pool.cpp -- pinned spinning worker pool + window protocol for the host-CPU expert path
// (10-20 WP-C2; plan §3.2 §C1/§C4/§C6, §3.5).
//
// Per window (all workers, same order): wait desc[p]->seq == seq; leader plans (expert groups, scratch);
//   B0; quantise rows; B; gate/up row blocks; B; SwiGLU(+requantise); B; down row blocks; B; y row blocks
//   (owner reduces the token's slots in ascending j, applies the weight via cpuexp_accum, §C4); end barrier A;
//   leader resets counters + stats; barrier B (so the next window never sees stale counters); leader stores
//   res->done_seq (release). Row blocks and reductions are independent of the worker count, so 1 and 4 workers are
//   byte-identical.
#include "cpu_expert.h"

#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#ifdef _WIN32
  #ifndef NOMINMAX
  #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
  #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
#else
  #include <pthread.h>
  #include <sched.h>
#endif

namespace {

constexpr int QK = CPUEXP_QK;
constexpr int RC1 = 32;    // gate/up rows per unit
constexpr int RC2 = 128;   // down rows per unit
constexpr int RCY = 128;   // y rows per reduce unit
constexpr int PARK_AFTER_US = 5000;
using Clock = std::chrono::steady_clock;

struct Chunk { const uint64_t* planes; int M; int row0; };

// Per-worker published phase (D37 / R28); one cache line per worker, relaxed stores, read by
// laiath_cpu_expert_pool_phases. Diagnostic only: nothing in the pool reads it.
struct alignas(64) PhaseSlot {
    std::atomic<uint32_t> phase{(uint32_t)CPUEXP_PH_IDLE};
    std::atomic<uint32_t> seq{0};
    std::atomic<uint64_t> t_enter_ns{0};
};

inline uint64_t now_ns() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

struct Pool {
    int T = 0;
    std::vector<std::thread> th;
    std::vector<int32_t> cpus, bound;
    std::unique_ptr<PhaseSlot[]> ph;   // [T], sized at pool_start
    std::atomic<int> ready{0};
    std::atomic<bool> quit{false};

    // arm side
    std::atomic<CpuExpDescHdr*> desc[2];
    std::atomic<CpuExpResult*> res[2];
    std::atomic<bool> armed_any{false};
    std::atomic<uint32_t> first_seq{0};
    std::atomic<uint32_t> armed{0};
    alignas(64) std::atomic<uint32_t> epoch{0};
    std::atomic<int> parked{0};
    std::atomic<uint32_t> done_pub{0};
    std::atomic<bool> done_any{false};
    std::atomic<int> hold{0};

    // barrier + per-phase unit counters
    alignas(64) std::atomic<int> bar_cnt{0};
    alignas(64) std::atomic<uint32_t> bar_gen{0};
    alignas(64) std::atomic<int> ctr[8];

    // per-window plan (leader writes before B0)
    bool ok = true;
    int n_slots = 0, hidden = 0, ff = 0, seq_len = 0;
    uint32_t down_dtype = 0, numerics = 0;
    const CpuExpSlot* slots = nullptr;
    const float* x = nullptr;
    std::vector<Chunk> chunks;
    std::vector<int> row_slot;      // global row -> slot index
    std::vector<int> slot_row;      // slot index -> global row
    std::vector<int> order;         // slots sorted by j (stable)
    std::vector<CpuQ8K> qa, qh;
    std::vector<float> xa, g, u, h, zo;
    float* y = nullptr;
    int n_experts = 0;

    // stats (leader writes; atomics so stats() can read)
    std::atomic<uint64_t> windows{0}, experts{0}, ns_all{0}, windows_m1{0}, experts_m1{0}, ns_m1{0};
    std::atomic<uint64_t> parks{0}, wakes{0}, invalid{0};
};

Pool* g_pool = nullptr;

inline void cpu_relax() { _mm_pause(); }

inline void set_phase(Pool* p, int tid, uint32_t phase, uint32_t seq) {
    PhaseSlot& s = p->ph[tid];
    s.seq.store(seq, std::memory_order_relaxed);
    s.t_enter_ns.store(now_ns(), std::memory_order_relaxed);
    s.phase.store(phase, std::memory_order_relaxed);
}

void barrier(Pool* p) {
    const uint32_t g = p->bar_gen.load(std::memory_order_acquire);
    if (p->bar_cnt.fetch_add(1, std::memory_order_acq_rel) + 1 == p->T) {
        p->bar_cnt.store(0, std::memory_order_relaxed);
        p->bar_gen.fetch_add(1, std::memory_order_release);
    } else {
        while (p->bar_gen.load(std::memory_order_acquire) == g) cpu_relax();
    }
}

// Pin the calling thread to one logical CPU and read the affinity back. Returns the bound CPU or -1.
int pin_and_readback(int cpu) {
#ifdef _WIN32
    GROUP_AFFINITY ga{};
    ga.Group = (WORD)(cpu / 64);
    ga.Mask = (KAFFINITY)1 << (cpu % 64);
    SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
    GROUP_AFFINITY cur{};
    if (!GetThreadGroupAffinity(GetCurrentThread(), &cur)) return -1;
    unsigned long long m = (unsigned long long)cur.Mask;
    if (m == 0 || (m & (m - 1)) != 0) return -1;
    int b = 0;
    while (!((m >> b) & 1)) ++b;
    return (int)cur.Group * 64 + b;
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    cpu_set_t cur;
    CPU_ZERO(&cur);
    if (pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) != 0) return -1;
    int found = -1, cnt = 0;
    for (int c = 0; c < CPU_SETSIZE; ++c)
        if (CPU_ISSET(c, &cur)) { ++cnt; if (found < 0) found = c; }
    return cnt == 1 ? found : -1;
#endif
}

inline uint32_t load_seq(const CpuExpDescHdr* d) { return __atomic_load_n(&d->seq, __ATOMIC_ACQUIRE); }

// Leader: validate + plan one window. Fills p->ok and the shared scratch.
void plan_window(Pool* p, const CpuExpDescHdr* d) {
    p->ok = false;
    p->n_slots = (int)d->n_slots;
    p->hidden = (int)d->hidden; p->ff = (int)d->ff; p->seq_len = (int)d->seq_len;
    p->down_dtype = d->down_dtype; p->numerics = d->numerics;
    p->n_experts = 0;
    p->chunks.clear();
    if (p->n_slots == 0) { p->ok = true; return; }
    if (p->hidden <= 0 || p->ff <= 0 || p->hidden % QK || p->ff % QK || p->hidden % RCY || p->hidden % RC2 || p->ff % RC1) return;
    if (p->down_dtype != CPUEXP_DT_Q5K && p->down_dtype != CPUEXP_DT_Q6K) return;
    if (p->numerics != CPUEXP_NUM_INT8 && p->numerics != CPUEXP_NUM_F32) return;
    if (d->n_slots > d->cap_slots) return;
    p->slots = cpuexp_slots(d);
    p->x = cpuexp_x(d);
    const int n = p->n_slots;
    for (int i = 0; i < n; ++i) if ((int)p->slots[i].tok >= p->seq_len) return;

    p->row_slot.assign(n, 0);
    p->slot_row.assign(n, 0);
    std::vector<char> done(n, 0);
    int row = 0;
    for (int i0 = 0; i0 < n; ++i0) {
        if (done[i0]) continue;
        ++p->n_experts;
        std::vector<int> grp;
        for (int i = i0; i < n; ++i)
            if (!done[i] && p->slots[i].expert == p->slots[i0].expert) { grp.push_back(i); done[i] = 1; }
        for (size_t c0 = 0; c0 < grp.size(); c0 += CPUEXP_MAXM) {
            const int M = (int)std::min<size_t>(CPUEXP_MAXM, grp.size() - c0);
            p->chunks.push_back({p->slots[grp[c0]].planes, M, row});
            for (int k = 0; k < M; ++k) { p->row_slot[row + k] = grp[c0 + k]; p->slot_row[grp[c0 + k]] = row + k; }
            row += M;
        }
    }
    p->order.resize(n);
    for (int i = 0; i < n; ++i) p->order[i] = i;
    // Ties on j break on the slot index, so this total order gives exactly the stable_sort result
    // of the identity sequence without the buffered merge sort.
    std::sort(p->order.begin(), p->order.end(), [&](int a, int b) {
        return p->slots[a].j != p->slots[b].j ? p->slots[a].j < p->slots[b].j : a < b;
    });

    const size_t R = (size_t)n, nbh = p->hidden / QK, nbf = p->ff / QK;
    if (p->numerics == CPUEXP_NUM_INT8) { p->qa.resize(R * nbh); p->qh.resize(R * nbf); }
    else p->xa.resize(R * p->hidden);
    p->g.resize(R * p->ff); p->u.resize(R * p->ff); p->h.resize(R * p->ff);
    p->zo.resize(R * p->hidden);
    p->ok = true;
}

// Run `fn(unit)` for every unit claimed from counter `c` (dynamic scheduling).
template <class F> void for_units(Pool* p, int c, int total, F fn) {
    for (;;) {
        int u = p->ctr[c].fetch_add(1, std::memory_order_relaxed);
        if (u >= total) break;
        fn(u);
    }
}

void run_window(Pool* p, int tid, CpuExpResult* res, uint32_t seq) {
    const bool leader = tid == 0;
    const Clock::time_point t0 = leader ? Clock::now() : Clock::time_point{};
    // all workers have observed seq; the host does not touch the desc until done_seq is stored.
    set_phase(p, tid, CPUEXP_PH_B0, seq);
    if (leader) {
        // plan_window grows the shared scratch vectors; an allocation failure must not
        // escape the worker thread (std::terminate) or strand the others at barrier B0.
        // It marks the window invalid instead (p->ok = false -> counted in p->invalid).
        try {
            plan_window(p, p->desc[seq & 1].load(std::memory_order_relaxed));
        } catch (...) {
            p->ok = false;
        }
        p->y = reinterpret_cast<float*>(res + 1);
    }
    barrier(p);                                   // B0: plan visible
    const bool work = p->ok && p->n_slots > 0;
    if (work) {
        const int n = p->n_slots, hidden = p->hidden, ff = p->ff;
        const int nbh = hidden / QK, nbf = ff / QK;
        const bool i8 = p->numerics == CPUEXP_NUM_INT8;
        const int nch = (int)p->chunks.size();
        // P1: activation rows (gate/up input)
        set_phase(p, tid, CPUEXP_PH_P1, seq);
        for_units(p, 0, n, [&](int r) {
            const float* xr = p->x + (size_t)p->slots[p->row_slot[r]].tok * hidden;
            if (i8) cpuexp_quant_q8k(xr, &p->qa[(size_t)r * nbh], nbh);
            else memcpy(&p->xa[(size_t)r * hidden], xr, sizeof(float) * hidden);
        });
        barrier(p);
        // P2: gate/up row blocks per chunk
        set_phase(p, tid, CPUEXP_PH_P2, seq);
        const int ub1 = ff / RC1;
        for_units(p, 1, nch * ub1, [&](int u) {
            const Chunk& c = p->chunks[u / ub1];
            const int r0 = (u % ub1) * RC1;
            const void* act = i8 ? (const void*)&p->qa[(size_t)c.row0 * nbh] : (const void*)&p->xa[(size_t)c.row0 * hidden];
            cpuexp_gateup_rows(c.planes, p->numerics, hidden, ff, r0, r0 + RC1, act, c.M,
                               &p->g[(size_t)c.row0 * ff], &p->u[(size_t)c.row0 * ff]);
        });
        barrier(p);
        // P3: SwiGLU (+ requantise for the down input) per row
        set_phase(p, tid, CPUEXP_PH_P3, seq);
        for_units(p, 2, n, [&](int r) {
            cpuexp_swiglu(&p->g[(size_t)r * ff], &p->u[(size_t)r * ff], &p->h[(size_t)r * ff], ff);
            if (i8) cpuexp_quant_q8k(&p->h[(size_t)r * ff], &p->qh[(size_t)r * nbf], nbf);
        });
        barrier(p);
        // P4: down row blocks per chunk (unweighted output)
        set_phase(p, tid, CPUEXP_PH_P4, seq);
        const int ub2 = hidden / RC2;
        for_units(p, 3, nch * ub2, [&](int u) {
            const Chunk& c = p->chunks[u / ub2];
            const int r0 = (u % ub2) * RC2;
            const void* act = i8 ? (const void*)&p->qh[(size_t)c.row0 * nbf] : (const void*)&p->h[(size_t)c.row0 * ff];
            cpuexp_down_rows(c.planes, p->down_dtype, p->numerics, hidden, ff, r0, r0 + RC2, act, c.M,
                             &p->zo[(size_t)c.row0 * hidden], hidden);
        });
        barrier(p);
        // P5: y row blocks; the owner reduces every token's slots in ascending j (§C4)
        set_phase(p, tid, CPUEXP_PH_P5, seq);
        const int ub3 = hidden / RCY;
        for_units(p, 4, ub3, [&](int u) {
            const int r0 = u * RCY;
            for (int t = 0; t < p->seq_len; ++t) memset(p->y + (size_t)t * hidden + r0, 0, sizeof(float) * RCY);
            for (int i : p->order) {
                const CpuExpSlot& s = p->slots[i];
                cpuexp_accum(p->y + (size_t)s.tok * hidden + r0, &p->zo[(size_t)p->slot_row[i] * hidden + r0], s.weight, RCY);
            }
        });
    }
    set_phase(p, tid, CPUEXP_PH_A, seq);
    barrier(p);                                   // A: every worker finished reading plan/desc/planes
    if (work) {
        const uintptr_t y0 = reinterpret_cast<uintptr_t>(p->y) & ~uintptr_t(63);
        const uintptr_t y1 = reinterpret_cast<uintptr_t>(p->y + (size_t)p->seq_len * p->hidden);
        const size_t n_lines = (y1 - y0 + 63) / 64;
        for (size_t cl = (size_t)tid; cl < n_lines; cl += (size_t)p->T) {
            _mm_clflush(reinterpret_cast<const void*>(y0 + cl * 64));
        }
        _mm_sfence();
    }
    if (leader) {
        if (!p->ok) p->invalid.fetch_add(1, std::memory_order_relaxed);
        res->n_rows = work ? (uint32_t)p->seq_len : 0;
        if (work) {
            const uint64_t ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count();
            p->experts.fetch_add(p->n_experts, std::memory_order_relaxed);
            p->ns_all.fetch_add(ns, std::memory_order_relaxed);
            if (p->seq_len == 1) {
                p->windows_m1.fetch_add(1, std::memory_order_relaxed);
                p->experts_m1.fetch_add(p->n_experts, std::memory_order_relaxed);
                p->ns_m1.fetch_add(ns, std::memory_order_relaxed);
            }
        }
        p->windows.fetch_add(1, std::memory_order_relaxed);
        for (int i = 0; i < 8; ++i) p->ctr[i].store(0, std::memory_order_relaxed);
        p->done_pub.store(seq, std::memory_order_relaxed);
        p->done_any.store(true, std::memory_order_relaxed);
    }
    set_phase(p, tid, CPUEXP_PH_B, seq);
    barrier(p);                                   // B: counters reset before anyone starts the next window
    if (leader) __atomic_store_n(&res->done_seq, seq, __ATOMIC_RELEASE);
}

inline bool have_armed(const Pool* p, uint32_t next) {
    return p->armed_any.load(std::memory_order_acquire) && (int32_t)(p->armed.load(std::memory_order_acquire) - next) >= 0;
}

void worker_main(Pool* p, int tid) {
    p->bound[tid] = pin_and_readback(p->cpus[tid]);
    set_phase(p, tid, CPUEXP_PH_IDLE, 0);
    p->ready.fetch_add(1, std::memory_order_release);
    bool have_next = false;
    uint32_t next = 0, last_done = 0;
    Clock::time_point idle_since = Clock::now();
    while (!p->quit.load(std::memory_order_acquire)) {
        if (!have_next && p->armed_any.load(std::memory_order_acquire)) {
            next = p->first_seq.load(std::memory_order_relaxed);
            have_next = true;
        }
        if (have_next && have_armed(p, next)) {
            // wait for the export (GPU) / test to publish desc seq; no park here (nobody notifies a device write)
            CpuExpDescHdr* d = p->desc[next & 1].load(std::memory_order_relaxed);
            set_phase(p, tid, CPUEXP_PH_WAIT_DESC, next);
            const Clock::time_point w0 = Clock::now();
            bool slow = false;
            while (load_seq(d) != next) {
                if (p->quit.load(std::memory_order_acquire)) return;
                if (slow) std::this_thread::sleep_for(std::chrono::microseconds(50));
                else {
                    cpu_relax();
                    if (Clock::now() - w0 > std::chrono::milliseconds(50)) slow = true;
                }
            }
            if (p->hold.load(std::memory_order_acquire)) set_phase(p, tid, CPUEXP_PH_HOLD, next);
            while (p->hold.load(std::memory_order_acquire)) {
                if (p->quit.load(std::memory_order_acquire)) return;
                cpu_relax();
            }
            run_window(p, tid, p->res[next & 1].load(std::memory_order_relaxed), next);
            last_done = next;
            set_phase(p, tid, CPUEXP_PH_IDLE, last_done);
            ++next;
            idle_since = Clock::now();
            continue;
        }
        cpu_relax();
        if (Clock::now() - idle_since > std::chrono::microseconds(PARK_AFTER_US)) {
            const uint32_t e = p->epoch.load(std::memory_order_seq_cst);
            p->parked.fetch_add(1, std::memory_order_seq_cst);
            const bool again = p->quit.load(std::memory_order_seq_cst) ||
                               (!have_next ? p->armed_any.load(std::memory_order_seq_cst) : have_armed(p, next));
            if (!again) {
                p->parks.fetch_add(1, std::memory_order_relaxed);
                set_phase(p, tid, CPUEXP_PH_PARKED, last_done);
                p->epoch.wait(e);
                p->wakes.fetch_add(1, std::memory_order_relaxed);
                set_phase(p, tid, CPUEXP_PH_IDLE, last_done);
            }
            p->parked.fetch_sub(1, std::memory_order_seq_cst);
            idle_since = Clock::now();
        }
    }
}

}  // namespace

extern "C" {

int laiath_cpu_expert_pool_start(const int32_t* cpus, int32_t n, uint32_t numerics) {
    if (!cpus || n <= 0 || n > 64 || numerics > CPUEXP_NUM_F32) return -2;
    if (g_pool) return -1;
    Pool* p = new Pool();
    p->T = n;
    p->cpus.assign(cpus, cpus + n);
    p->bound.assign(n, -1);
    p->ph.reset(new PhaseSlot[n]);
    for (auto& c : p->ctr) c.store(0);
    for (int i = 0; i < 2; ++i) { p->desc[i].store(nullptr); p->res[i].store(nullptr); }
    try {
        for (int t = 0; t < n; ++t) p->th.emplace_back(worker_main, p, t);
    } catch (...) {
        p->quit.store(true);
        p->epoch.fetch_add(1);
        p->epoch.notify_all();
        for (auto& t : p->th) t.join();
        delete p;
        return -3;
    }
    while (p->ready.load(std::memory_order_acquire) < n) std::this_thread::yield();
    g_pool = p;
    return 0;
}

int laiath_cpu_expert_pool_arm(CpuExpDescHdr* const* desc2, CpuExpResult* const* res2, uint32_t seq) {
    Pool* p = g_pool;
    if (!p || !desc2 || !res2) return -1;
    for (int i = 0; i < 2; ++i) {
        p->desc[i].store(desc2[i], std::memory_order_relaxed);
        p->res[i].store(res2[i], std::memory_order_relaxed);
    }
    if (!p->armed_any.load(std::memory_order_relaxed)) {
        p->first_seq.store(seq, std::memory_order_relaxed);
        p->armed.store(seq, std::memory_order_relaxed);
        p->armed_any.store(true, std::memory_order_seq_cst);
    } else {
        p->armed.store(seq, std::memory_order_seq_cst);
    }
    p->epoch.fetch_add(1, std::memory_order_seq_cst);
    if (p->parked.load(std::memory_order_seq_cst) > 0) p->epoch.notify_all();
    return 0;
}

int laiath_cpu_expert_pool_stats(CpuExpPoolStats* out) {
    Pool* p = g_pool;
    if (!p || !out) return -1;
    out->windows = p->windows.load(); out->experts = p->experts.load(); out->ns_all = p->ns_all.load();
    out->windows_m1 = p->windows_m1.load(); out->experts_m1 = p->experts_m1.load(); out->ns_m1 = p->ns_m1.load();
    out->parks = p->parks.load(); out->wakes = p->wakes.load(); out->invalid = p->invalid.load();
    out->workers = (uint32_t)p->T;
    out->armed_seq = p->armed.load();
    out->done_seq = p->done_pub.load();
    return 0;
}

int laiath_cpu_expert_pool_bound(int32_t* out, int32_t cap) {
    Pool* p = g_pool;
    if (!p) return 0;
    for (int i = 0; i < p->T && i < cap; ++i) out[i] = p->bound[i];
    return p->T;
}

int laiath_cpu_expert_pool_phases(CpuExpWorkerPhase* out, int32_t cap) {
    Pool* p = g_pool;
    if (!p) return 0;
    const uint64_t now = now_ns();
    for (int i = 0; out && i < p->T && i < cap; ++i) {
        const PhaseSlot& s = p->ph[i];
        out[i].phase = s.phase.load(std::memory_order_relaxed);
        out[i].seq = s.seq.load(std::memory_order_relaxed);
        out[i].t_enter_ns = s.t_enter_ns.load(std::memory_order_relaxed);
        out[i].in_phase_ns = now > out[i].t_enter_ns ? now - out[i].t_enter_ns : 0;
    }
    return p->T;
}

int laiath_cpu_expert_pool_idle(void) {
    Pool* p = g_pool;
    if (!p || !p->armed_any.load()) return 1;
    return p->done_any.load() && p->done_pub.load() == p->armed.load() ? 1 : 0;
}

void laiath_cpu_expert_pool_hold(int32_t on) {
    if (g_pool) g_pool->hold.store(on, std::memory_order_release);
}

void laiath_cpu_expert_pool_stop(void) {
    Pool* p = g_pool;
    if (!p) return;
    p->quit.store(true, std::memory_order_seq_cst);
    p->epoch.fetch_add(1, std::memory_order_seq_cst);
    p->epoch.notify_all();
    for (auto& t : p->th) t.join();
    g_pool = nullptr;
    delete p;
}

double laiath_cpu_expert_bench_read(const void* p, uint64_t bytes, int32_t threads, int32_t passes, const int32_t* cpus) {
    if (!p || bytes < 64 || threads <= 0 || passes <= 0) return -1.0;
    const uint64_t slice = (bytes / threads) & ~uint64_t(63);
    double best = 0.0;
    std::atomic<uint64_t> sink{0};
    for (int ps = 0; ps < passes; ++ps) {
        std::atomic<int> go{0}, ready{0};
        std::vector<std::thread> ts;
        std::vector<Clock::time_point> t_end(threads);
        for (int t = 0; t < threads; ++t) {
            ts.emplace_back([&, t] {
                if (cpus) pin_and_readback(cpus[t]);
                const __m256i* a = reinterpret_cast<const __m256i*>(static_cast<const char*>(p) + (uint64_t)t * slice);
                const __m256i* e = a + slice / 32;
                ready.fetch_add(1);
                while (!go.load(std::memory_order_acquire)) cpu_relax();
                __m256i acc = _mm256_setzero_si256();
                for (; a < e; a += 4) {
                    acc = _mm256_xor_si256(acc, _mm256_loadu_si256(a));
                    acc = _mm256_xor_si256(acc, _mm256_loadu_si256(a + 1));
                    acc = _mm256_xor_si256(acc, _mm256_loadu_si256(a + 2));
                    acc = _mm256_xor_si256(acc, _mm256_loadu_si256(a + 3));
                }
                alignas(32) uint64_t o[4];
                _mm256_store_si256(reinterpret_cast<__m256i*>(o), acc);
                sink.fetch_xor(o[0] ^ o[1] ^ o[2] ^ o[3], std::memory_order_relaxed);
                t_end[t] = Clock::now();
            });
        }
        while (ready.load() < threads) std::this_thread::yield();
        const Clock::time_point t0 = Clock::now();
        go.store(1, std::memory_order_release);
        for (auto& t : ts) t.join();
        Clock::time_point last = t0;
        for (auto& te : t_end) last = std::max(last, te);
        const double sec = std::chrono::duration<double>(last - t0).count();
        if (sec > 0) best = std::max(best, (double)slice * threads / sec / 1e9);
    }
    return best;
}

}  // extern "C"
