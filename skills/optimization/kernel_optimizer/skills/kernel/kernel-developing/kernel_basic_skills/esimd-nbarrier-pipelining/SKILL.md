---
name: esimd-nbarrier-pipelining
description: >
  Named barrier (nbarrier) split-barrier pipelining patterns for Intel Xe2/Xe3 GPU.
  SYCL ESIMD kernels. Covers arrive/wait split barriers for latency hiding, the ESIMD nbarrier API,
  producer-consumer patterns, and proven pipelining recipes from high-performance SDP kernels.
  Use this skill whenever the user mentions named barriers, split barriers, nbarrier, barrier_arrive,
  barrier_wait, latency hiding with barriers, pipelining independent operations across a sync point,
  or overlapping memory loads with barrier synchronization on Intel GPU.
---

# ESIMD Named Barrier Pipelining

## Core Concept: Split Barrier

A traditional `barrier()` is blocking — all threads stall until everyone arrives. A **split barrier** separates this into two operations:

1. **`arrive`** (non-blocking): Thread signals "I finished my pre-barrier work (e.g., SLM writes)" and **continues executing immediately**.
2. **`wait`** (blocking): Thread checks if all participants have arrived. Stalls only if someone hasn't arrived yet.

The window between `arrive` and `wait` is where you insert **independent work** — memory loads, prefetches, ALU computation — that would otherwise be wasted stall cycles.

## ESIMD Named Barrier API

```cpp
// Initialize: declare how many named barriers this kernel uses (max 32 per Xe-Core)
__esimd_nbarrier_init(count);  // Call once at kernel start, before any barrier use

// Arrive (non-blocking): signal completion, continue executing
// id: barrier ID; thread_role: 0 = producer and consumer, 1 = producer only,
// 2 = consumer only (written to payload bits [15:14] as is by IGC);
// producer_count: threads that will arrive, consumer_count: threads that will wait
__esimd_nbarrier_arrive(id, thread_role, producer_count, consumer_count);

// Wait (blocking): stall until all producers have arrived
// mode: 0 = wait; thread_count is ignored in wait mode
__esimd_nbarrier(0 /*wait*/, id, 0);
```

The header comment of `named_barrier_signal` describes the role as a 2-bit
flag "producer 0x1, consumer 0x2". Do not read that as "3 = both": role 3
hung a B70 kernel (observed); 0 is "both". Put a fence before the arrive
(`named_barrier_signal` does it for you) so SLM writes are visible.

Typical usage with a single barrier for a 32-thread workgroup:
```cpp
__esimd_nbarrier_init(1);           // 1 named barrier
// ... later, in the loop ...
fence<fence_mask::local_barrier>();
__esimd_nbarrier_arrive(0, 0, 32, 32);  // id 0, role 0: all 32 threads produce and consume
// ... independent work ...
__esimd_nbarrier(0, 0, 0);              // wait on id 0
```

### Alternative: nbarrier class API
```cpp
#include <sycl/ext/intel/esimd.hpp>
using namespace sycl::ext::intel::esimd;

nbarrier nb;
nb.init(32);    // 32 participants
nb.arrive();    // non-blocking
// ... work ...
nb.wait();      // blocking
```

Both compile to the same `send.gtwy` vISA instructions. The raw `__esimd_nbarrier*` intrinsics give more control (separate producer/consumer counts).

## Hardware Details

- Named barriers use the **Message Gateway (GTWY)** hardware unit on each Xe-Core
- Up to **32 independent named barriers** per Xe-Core
- Each barrier tracks arrive counts in hardware — near-zero overhead
- `arrive` sends a single GTWY message (~1 cycle to issue)
- `wait` checks the GTWY counter — instant if all arrivals already recorded
- A workgroup can have up to 32 subgroups (threads) in doubleGRF mode — same rule on Xe2 and Xe3 (up to 64 without doubleGRF; per-platform limits from `skills/HW/<platform>/SKILL.md`)

## Proven Pattern: SDP Kernel Split Barrier B

From the HD=256 Flash Attention kernel (`rev256_onednn_v2.h`), this is the most impactful split barrier pattern (measured numbers for this kernel are in the Measured example at the bottom):

```
Timeline per outer iteration:

  QK DPAS → Softmax → S transpose → S SLM store → [arrive] → V loads (async)    → [wait] → VS DPAS
                                                              → K prefetch (next)
                                                              → sum update (ALU)
                                                              → compensation (ALU)

  |<------------- all threads must complete S stores -------->|<-- independent -->|<- need S from SLM ->|
```

### What goes between arrive and wait

The window should contain work that:
1. **Does not read SLM** that other threads are writing (that's the whole point of the barrier)
2. **Does not write SLM** that other threads will read after the barrier
3. Is **genuinely useful** — memory loads that will be needed soon, ALU that must happen anyway

Concrete example from the HD=256 SDP kernel:

```cpp
// All threads wrote their S tiles to SLM
// Signal: "my S writes are done"
__esimd_nbarrier_arrive(0, 0, 32, 32);

// === INDEPENDENT WORK WINDOW ===

// 1. Deferred sum update (ALU, no SLM dependency)
fp32_sum = fp32_sum * delta + local_sum;

// 2. V global memory loads (async sends, high latency)
//    These will be consumed by VS DPAS after the wait
payloadV.set_y(vRow0);
payloadV.set_x(kvGlobalX + sg_i * 32);
V_vnni0 = lsc_load_2d<fp16, 16, 16, 1, false, true, cached, cached>(payloadV);
payloadV.set_x(kvGlobalX + sg_i * 32 + 16);
V_vnni1 = lsc_load_2d<fp16, 16, 16, 1, false, true, cached, cached>(payloadV);

// 3. K prefetch for NEXT iteration (async, hides cross-iteration latency)
payloadKpf.set_y(next_kv_row);
lsc_prefetch_2d<fp16, 16, 16, 1, false, false, cached, cached>(payloadKpf);

// 4. Deferred compensation (ALU, operates on own registers only)
for (qg) for (db) for (q)
  A_tile[...] *= delta[q];

// === END INDEPENDENT WORK ===

// Now we need to read S from SLM — must ensure all threads' writes are visible
__esimd_nbarrier(0, 0, 32);

// Safe to read S tiles from SLM
S0 = slm_block_load<uint32_t, 64>(s_base);
// ... VS DPAS phase ...
```

### Why this pattern works well

- V loads to global memory are high-latency — perfectly hidden in the barrier window
- K prefetches warm L1/L3 cache for the next iteration — zero-cost when overlapped
- Compensation ALU (pure register work) overlaps with V load latency
- The `arrive` itself is a single short GTWY message — negligible overhead

## When barrier() Already Subsumes nbarrier

A regular `barrier()` (or `barrier(CLK_LOCAL_MEM_FENCE)`) synchronizes **all** SLM operations across the entire workgroup. If you already have a `barrier()` somewhere that guarantees your SLM writes are visible, an nbarrier for the same purpose is redundant.

Example from the SDP kernel: **barrier_A** (for softmax max reduction) uses `barrier()` because all threads must see each other's atomic max values. This barrier also implicitly syncs any prior SLM writes. So there's no need for a separate nbarrier before the max reduction.

Rule of thumb: Use nbarrier split barriers **only when you don't already have a full barrier nearby** that serves the same synchronization purpose.

## What Doesn't Work: Double-Arrive Deadlock

Never call `arrive` twice without an intervening `wait`:

```cpp
// WRONG — potential deadlock or undefined behavior
__esimd_nbarrier_arrive(0, 0, 32, 32);
// ... some work ...
__esimd_nbarrier_arrive(0, 0, 32, 32);  // BUG: second arrive before wait!
__esimd_nbarrier(0, 0, 32);
```

The hardware counter may overflow or wrap, causing threads to never see the expected count. Always pair each `arrive` with exactly one `wait`.

## What Doesn't Work: Double-Buffered S with nbarrier

Attempted in the HD=256 SDP kernel: use 2 S SLM buffers (S_A, S_B) so iteration N+1's S writes overlap with iteration N's S reads. Result: **no performance gain** (platform-specific figures in the Measured example at the bottom).

Why it failed:
1. **barrier_A already syncs S**: The softmax max reduction requires `barrier()` which also ensures all S writes are visible — the nbarrier for S is redundant
2. **Q SLM budget**: Two S buffers steal SLM from Q staging, forcing part of Q to be re-loaded from global memory every iteration (exact budget numbers in the Measured example)
3. **Register pressure**: Maintaining `delta_prev`, `local_sum_prev` for cross-iteration state consumed precious GRF
4. **Code complexity**: Prologue/epilogue for pipeline startup/drain added instruction cache pressure

Lesson: Double-buffering only helps when the barrier being eliminated is a **genuine bottleneck** and the buffer doesn't steal critical resources (SLM, registers) from the main compute.

## Multiple Named Barriers (Advanced)

For complex pipelining with independent sync points:

```cpp
__esimd_nbarrier_init(2);  // 2 independent barriers

// (__esimd_nbarrier_init(2) at kernel start)
// Barrier 0: protects S SLM writes
__esimd_nbarrier_arrive(0, 0, 32, 32);  // id 0, role 0
// ... V loads, compensation ...
__esimd_nbarrier(0, 0, 0);              // wait on id 0

// ... VS DPAS ...

// Barrier 1: protects max SLM writes (separate sync point)
__esimd_nbarrier_arrive(1, 0, 32, 32);  // id 1, role 0
// ... different independent work ...
__esimd_nbarrier(0, 1, 0);              // wait on id 1
```

Each barrier has its own hardware counter — they don't interfere with each other. Use a distinct barrier id for each and count them in `__esimd_nbarrier_init`.

### Producer-Consumer Pattern

For asymmetric sync where only a subset of threads produce data:

```cpp
// Only threads 0-7 produce data, all 32 consume (role per thread; this asymmetric
// form follows the IGC payload encoding and was not tested on hardware)
if (sg_id < 8) {
  slm_store(addr, data);
  fence<fence_mask::local_barrier>();
  __esimd_nbarrier_arrive(0, 0, 8, 32);  // role 0: producer and consumer
} else {
  __esimd_nbarrier_arrive(0, 2, 8, 32);  // role 2: consumer only
}
// All threads wait:
__esimd_nbarrier(0, 0, 0);
// Safe to read
```

## Checklist for Adding Split Barriers

1. Identify a `barrier()` that protects SLM writes needed by subsequent SLM reads
2. Verify there's no other `barrier()` nearby that already provides the same guarantee
3. Find independent work to insert between arrive and wait:
   - Global memory loads (high latency, async sends)
   - Prefetches for future iterations
   - ALU on private registers (no SLM dependency)
4. Replace `barrier()` with `arrive` ... work ... `wait`
5. Add `__esimd_nbarrier_init(N)` at kernel start
6. Verify: nothing between arrive and wait reads SLM that other threads are writing
7. Verify: nothing between arrive and wait writes SLM that other threads will read after wait
8. Benchmark: split barriers help most when the independent work window is 50+ cycles

---

## Measured Example (HD=256 SDP kernel — numbers are platform-specific)

The technique sections above came out of one kernel (the HD=256 Flash Attention kernel,
`rev256_onednn_v2.h`, on the development platform — a Xe2-class GPU). The measurements
below are evidence that the technique works, **not** cross-platform expectations:

- Kernel: 84 TFLOPS HD=256 Flash Attention.
- Split barrier B (arrive after S SLM store, wait before VS DPAS) was the single most
  impactful pipelining pattern in that kernel.
- Independent work window measured ~100+ cycles; V global loads measured ~200 cycles of
  latency; compensation ALU ~64 multiply ops; `arrive` issues in ~1 cycle.
- Double-buffered S (2 S buffers) measured **no gain: 83.8 vs 84.1 TFLOPS** — the SLM
  budget detail: 2 S buffers cost 64 KB, forcing Q SLM from 16 to 15 d_blks and a
  per-iteration reload of the 16th d_blk from global memory.

Per-platform expectations (roofline, SLM budgets, GRF limits) come from the resolved
`skills/HW/<platform>/SKILL.md` — re-measure before quoting any of the above on another
platform.

**Barrier-resource limits are per-architecture — do not guess.** The number
of barrier registers per XE core bounds how many work-groups can run
concurrently there (a barrier-heavy kernel can be concurrency-limited
before either SLM or GRF is). The oneAPI GPU Optimization Guide's
thread-mapping page states the mechanism generically; the per-SKU budget is
NOT in the guide's Xe2/Xe3 tables — check `skills/HW/<platform>/SKILL.md`
for measured concurrency notes before sizing a pipeline that relies on many
concurrent barrier-using work-groups. When the budget is unknown, prefer
fewer, larger work-groups over many small ones (dispatch rounds also shrink).

---

## External references
- ESIMD spec — named barriers (`nbarrier` / `nbarrier_arrive` /
  `nbarrier_wait`):
  `https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/supported/sycl_ext_intel_esimd/sycl_ext_intel_esimd.md`
- oneAPI GPU Optimization Guide 2025-2 — Thread Mapping and GPU Occupancy
  (barrier-register mechanism; per-SKU numbers differ — use `skills/HW/`):
  `https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/thread-mapping-and-gpu-occupancy.html`
- Local headers (oneAPI 2026.1):
  `C:/Program Files (x86)/Intel/oneAPI/compiler/2026.1/include/sycl/ext/intel/esimd/detail/intrin.hpp (Linux: /opt/intel/oneapi/compiler/<version>/include/sycl/ext/intel/esimd/detail/intrin.hpp)` (nbarrier intrinsics)

