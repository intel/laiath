---
name: k-parallel-atomic-fma
description: >
  oneDNN-derived pattern (tokens `kv` + `afb` + `xaf` in the XeHPC-family bf16
  GEMM kernel that measured 73% roofline on PTL): split the K dimension across
  workgroups with atomic accumulation into C (kParallelVariable), fuse beta
  and post-ops into the atomic chain, and use extended atomic-FMA for the
  DPAS accumulation. Load this skill when K is deep (>= 2048) and N-direction
  parallelism is already saturated, or when fuse-beta/post-op fusion matters.
---

# K-Parallel Atomic Accumulation + Fused Beta (oneDNN `kv` `afb` `xaf`)

## Meaning in oneDNN (source evidence)

- `kv` → `strategy.kParallelVariable = true; strategy.fuseBeta = true;
  strategy.fusePostOps = true; strategy.C.atomic = true`
  (`strategy_parser.cpp:397-403`): **the K dimension is split across WGs**. Each WG computes the partial sum over part of K,
  and the partial sums are **accumulated atomically** into C. Beta scaling and post-ops are fused into the atomic chain.
- `afb` → `strategy.fuseBeta = strategy.altFusedBeta = true` (:416): beta
  is fused through an alternative path (avoids a load-modify-store of C).
- `xaf` → `strategy.atomicFMA = strategy.extendedAtomicFMA = true` (:345):
  extended atomic FMA (the DPAS accumulation chain uses atomic instructions, to avoid serializing the dependency chain).

## How oneDNN uses it (PTL measured baseline)

**The selected bf16 kernel turns on `kv` + `afb` + `xaf`** (`... grf256 sys kv afb`).
The INT4 kernel turns on `xaf` but **has no kv** (`... wg 4x2 sys af st k128 grf256 ...`).
u4 with K=5120 needs no K split (there are already enough WGs); only bf16's large K needs it. **K split is a
shape-dependent trade-off switch, not a default.**

## Our current state

- k_slice splits K serially inside a WG. **Cross-WG K split + atomic C has never been tried.**
- node 23 has beta=0 (no-bias case) and no post-op, so the fuse part of kv does not apply.
  But **k-parallel + atomic C by itself** can reduce per-WG SLM usage (K slice halved).
- Parallelism in the N=17408 direction is already saturated (12 XE × 8 threads × multiple tiles per WG). The
  main value of a K split is SLM/register pressure, not parallelism.

## ESIMD implementation suggestions

1. Split K=5120 into 2 ways: each WG computes the partial sum for (m-tile, k-half) and writes C with `lsc_atomic`
   (atomic add f32/bf16). Watch the C accumulation precision (fp32 atomic).
2. Do it only if halving the SLM weight window after the K split improves occupancy. Estimate first
   (node 23's SLM usage vs the 160 KB limit).
3. ESIMD equivalent of `xaf`: issue the DPAS chain back-to-back without waiting (dependencies go through the hardware atomic pipe).
   Check in the asm whether the dpas instructions are back-to-back.

## Expected gain and risk

- Gain: low (parallelism is already saturated). But if SLM usage is the bottleneck (node 23 uses a 128 KB weight
  window), the K split can be traded for occupancy.
- Risk: bandwidth of atomic C (M×N output of 142 MB per iter as atomic writes vs plain writes).
  Numerical drift (fp32 atomic accumulation order changes → rel_rms must be re-verified). **Low priority.**
  Consider it after persistent/prefetch/walk.

## Validation method

ULT comparison: single WG over full K (current) vs 2-way K split with atomics, correctness threshold 0.01 unchanged.
Watch SLM usage (VTune/driver query) and occupancy changes. If the gain is ≤2% and the numerical
drift is clear, close this axis and record it.
