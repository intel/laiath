// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// cpu_expert.h -- host-CPU routed-expert math over the dGPU host-tier SOA slots (10-20, plan §3.2 §C1/§C4/§C6).
// Single source of truth for the window layout; mirrored #[repr(C)] in src/cpu_expert.rs (layout test on both sides).
//
// One expert = gate Q4_K (ff x hidden), up Q4_K (ff x hidden), down Q5_K / Q6_K (hidden x ff), read IN PLACE through the
// 13 resolved plane pointers (order = expert_plane_offsets, laiath-engine-base/src/model/expert_table.rs):
//   [0..3] gate d, dmin, sc, qs   [4..7] up d, dmin, sc, qs
//   down dtype 13 (Q5_K): [8..12] d, dmin, sc, qh, qs     down dtype 14 (Q6_K): [8..11] ql, qh, sc, d
#pragma once

#include <cstdint>
#include <cstddef>

#ifdef _WIN32
  #ifdef BUILDING_DLL
    #define CPUEXP_API __declspec(dllexport)
  #else
    #define CPUEXP_API __declspec(dllimport)
  #endif
#else
  #define CPUEXP_API
#endif

constexpr int CPUEXP_QK = 256;       // K-quant super-block width
constexpr int CPUEXP_MAXM = 128;     // max rows of one expert handled in one kernel call
constexpr int CPUEXP_NPLANES = 13;
constexpr uint32_t CPUEXP_DT_Q5K = 13, CPUEXP_DT_Q6K = 14;
constexpr uint32_t CPUEXP_NUM_INT8 = 0, CPUEXP_NUM_F32 = 1;

// §C1 window descriptor. Layout in pinned host memory:
//   CpuExpDescHdr | CpuExpSlot slots[cap_slots] | f32 x[seq_cap * hidden]
struct CpuExpSlot {
    uint32_t tok, j, expert;
    float weight;
    uint64_t planes[CPUEXP_NPLANES];
};
struct CpuExpDescHdr {
    uint32_t seq;        // written LAST by the export kernel (release)
    uint32_t n_slots;
    uint32_t seq_len;
    uint32_t hidden;
    uint32_t ff;
    uint32_t down_dtype;
    uint32_t numerics;   // CPUEXP_NUM_*
    uint32_t cap_slots;
};
struct CpuExpResult {
    uint32_t done_seq;
    uint32_t n_rows;
    // f32 y[seq_cap * hidden] follows
};
static_assert(sizeof(CpuExpSlot) == 120, "CpuExpSlot layout");
static_assert(sizeof(CpuExpDescHdr) == 32, "CpuExpDescHdr layout");
static_assert(sizeof(CpuExpResult) == 8, "CpuExpResult layout");

inline CpuExpSlot* cpuexp_slots(CpuExpDescHdr* d) { return reinterpret_cast<CpuExpSlot*>(d + 1); }
inline const CpuExpSlot* cpuexp_slots(const CpuExpDescHdr* d) { return reinterpret_cast<const CpuExpSlot*>(d + 1); }
inline const float* cpuexp_x(const CpuExpDescHdr* d) {
    return reinterpret_cast<const float*>(cpuexp_slots(d) + d->cap_slots);
}

// Q8_K activation block.
struct alignas(32) CpuQ8K { int8_t qs[CPUEXP_QK]; int16_t bsums[16]; float d; float pad[7]; };

// ---- math building blocks (also used by the pool, WP-C2). All thread-safe, no shared state. ----

// Quantise nblk 256-blocks of x to Q8_K.
void cpuexp_quant_q8k(const float* x, CpuQ8K* y, int nblk);

// gate and up rows [r0,r1) of one expert for M tokens: g_out/u_out[t*ff + r] = W[r,:] . act_t (no weight).
// act: numerics int8 -> CpuQ8K [M][hidden/256]; f32 -> float [M][hidden].
void cpuexp_gateup_rows(const uint64_t* planes, uint32_t numerics, int hidden, int ff, int r0, int r1,
                        const void* act, int M, float* g_out, float* u_out);

// h = g*u/(1+exp(-g)), n multiple of 8.
void cpuexp_swiglu(const float* g, const float* u, float* h, int n);

// down rows [r0,r1) of one expert for M tokens: out[t*ldo + r] = W[r,:] . act_t (weight 1, overwrite).
// act: int8 -> CpuQ8K [M][ff/256]; f32 -> float [M][ff].
void cpuexp_down_rows(const uint64_t* planes, uint32_t down_dtype, uint32_t numerics, int hidden, int ff, int r0, int r1,
                      const void* act, int M, float* out, int ldo);

// §C4 combine step shared by all callers: y[r] = fma(weight, z[r], y[r]) (single rounding, explicit _mm256_fmadd_ps), n multiple of 8.
void cpuexp_accum(float* y, const float* z, float weight, int n);

// Flush every 64 B CPU cache line covering [p, (const char*)p + bytes) to system memory
// (_mm_clflush, plus _mm_sfence in cpuexp_flush_lines). Ensures CPU-written host-USM result
// buffers reach system memory/MSC before a non-snooping UMA iGPU kernel reads them.
void cpuexp_flush_lines_nosfence(const void* p, size_t bytes);
void cpuexp_flush_lines(const void* p, size_t bytes);

// Single-thread reference path for a whole window (tests, V10 CPU_VS_GPU): y[seq_len*hidden] overwritten.
// Experts are grouped by id (first appearance); per token the slots are summed in ascending j (§C4).
// Returns 0 ok, <0 invalid desc.
extern "C" CPUEXP_API int laiath_cpu_expert_eval(const CpuExpDescHdr* desc, float* y);

// Layout probe for the Rust-side layout test: out[0..7] = sizeof(Hdr), sizeof(Slot), offsetof(Slot,weight),
// offsetof(Slot,planes), sizeof(Result), sizeof(Q8K), CPUEXP_NPLANES, CPUEXP_MAXM.
extern "C" CPUEXP_API void laiath_cpu_expert_layout(uint64_t* out8);

// ---- §C6 spinning worker pool (cpu_expert_pool.cpp, WP-C2) ----
// Workers are std::threads pinned one per listed CPU, spinning on desc[seq&1]->seq == expected, parking on
// std::atomic::wait after 5 ms without an armed window. Worker 0 is the leader: it plans the window, and after the
// end barrier stores res->done_seq (release). Windows are processed in seq order (seq, seq+1, ...); the first arm
// after start defines the first seq. desc->numerics selects the math (the start() `numerics` arg is only validated).
struct CpuExpPoolStats {
    uint64_t windows;        // windows completed
    uint64_t experts;        // distinct experts computed (all windows with n_slots > 0)
    uint64_t ns_all;         // leader wall ns, seq observed -> end barrier (windows with n_slots > 0)
    uint64_t windows_m1;     // windows with seq_len == 1 (and n_slots > 0)
    uint64_t experts_m1;
    uint64_t ns_m1;
    uint64_t parks;          // worker park events
    uint64_t wakes;          // worker returns from park
    uint64_t invalid;        // windows rejected as invalid (done_seq stored, n_rows = 0)
    uint32_t workers;
    uint32_t armed_seq;
    uint32_t done_seq;
};
// Window-level phase a pool worker is in (D37 / R28). Same codes, same order as the Rust `CpuExpPhase`
// (`src/cpu_expert.rs`); append only.
enum CpuExpPhaseCode : uint32_t {
    CPUEXP_PH_WAIT_DESC = 0,   // waiting for desc[seq&1]->seq == seq
    CPUEXP_PH_HOLD = 1,        // test hook hold loop
    CPUEXP_PH_B0 = 2,          // window entry: plan (leader) + barrier B0
    CPUEXP_PH_P1 = 3,          // activation rows
    CPUEXP_PH_P2 = 4,          // gate/up
    CPUEXP_PH_P3 = 5,          // SwiGLU
    CPUEXP_PH_P4 = 6,          // down
    CPUEXP_PH_P5 = 7,          // y reduce
    CPUEXP_PH_A = 8,           // barrier A + leader bookkeeping
    CPUEXP_PH_B = 9,           // barrier B
    CPUEXP_PH_IDLE = 10,       // spinning, nothing armed for this worker
    CPUEXP_PH_PARKED = 11,     // blocked on epoch.wait
};
// One worker's last published phase. `seq` = window seq the worker is on (idle/parked: last completed window, 0
// before the first). `t_enter_ns` = steady-clock ns at phase entry; `in_phase_ns` = now - t_enter_ns, read on the
// same clock inside the FFI call (so the caller needs no access to the pool's clock).
struct CpuExpWorkerPhase {
    uint32_t phase;
    uint32_t seq;
    uint64_t t_enter_ns;
    uint64_t in_phase_ns;
};
static_assert(sizeof(CpuExpWorkerPhase) == 24, "CpuExpWorkerPhase layout is mirrored by Rust cpu_expert_phase.rs");
extern "C" {
// cpus[0..n): logical CPU ids (Windows: group*64 + bit). Returns 0 ok, -1 already running, -2 bad args, -3 thread error.
// Returns after every worker pinned itself and read its affinity back.
CPUEXP_API int laiath_cpu_expert_pool_start(const int32_t* cpus, int32_t n, uint32_t numerics);
// Publish window `seq` (two parity buffers; the export kernel / test writes desc[seq&1]->seq LAST).
CPUEXP_API int laiath_cpu_expert_pool_arm(CpuExpDescHdr* const* desc2, CpuExpResult* const* res2, uint32_t seq);
CPUEXP_API int laiath_cpu_expert_pool_stats(CpuExpPoolStats* out);
// Per-worker bound CPU read back after pinning (-1 = not exactly one CPU). Returns worker count; writes min(n,cap).
CPUEXP_API int laiath_cpu_expert_pool_bound(int32_t* out, int32_t cap);
// Per-worker phase snapshot (relaxed reads, no lock). Returns worker count (0 = pool not started); writes min(n,cap).
// Own entry because `laiath_cpu_expert_pool_stats` runs every window (a 64-entry array there adds a copy per window)
// and `pool_bound` is a startup readback with another meaning.
CPUEXP_API int laiath_cpu_expert_pool_phases(CpuExpWorkerPhase* out, int32_t cap);
// 1 when every armed window has stored done_seq (or none armed).
CPUEXP_API int laiath_cpu_expert_pool_idle(void);
// Test only: while set, workers wait at the start of a window (stuck-worker simulation).
CPUEXP_API void laiath_cpu_expert_pool_hold(int32_t on);
CPUEXP_API void laiath_cpu_expert_pool_stop(void);
// Streaming read bandwidth (GB/s, best of `passes`) of [p, p+bytes) by `threads` threads, each reading a disjoint
// slice with 32-byte loads; threads pin to cpus[i] when cpus != nullptr. For the PINNED_READ row (plan D3).
CPUEXP_API double laiath_cpu_expert_bench_read(const void* p, uint64_t bytes, int32_t threads, int32_t passes,
                                                const int32_t* cpus);
}
