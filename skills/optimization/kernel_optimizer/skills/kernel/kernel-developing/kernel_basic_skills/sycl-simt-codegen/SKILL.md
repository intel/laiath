---
name: sycl-simt-codegen
description: >
  Kernel-independent rules for hand-written SYCL SIMT kernels (nd_range / sub_group code,
  NOT ESIMD, NOT sycl-tla) on Intel Xe2 (BMG B60/B70), mined from a multi-week M=1 decode
  campaign (persistent per-layer INT4 GEMV/MoE/attention kernels, TP4) with every claim
  measured. Use when a SYCL SIMT kernel is memory-bound but far from DRAM roofline, when a
  "load next batch while computing this one" pipeline does not overlap, when GRF mode /
  work-group size must be chosen, when private_size or spill appears, when cache hints /
  UC loads / atomics are needed, or before trusting any source-level reasoning about what
  IGC emitted. Covers: memory-level parallelism (bytes in flight before first wait),
  IGC scheduling traps (future-load hoisting, PHI materialization, dynamic-index private
  arrays, constexpr loop traps), final-ISA audit procedure (selected zebin, SBID reuse),
  GRF 128 vs 256 trade-offs, cache/atomic/scope pitfalls.
---

# SYCL SIMT codegen rules (Xe2 / BMG)

Internal platform notes: see `an internal-only file`.

> Part of the decode-megakernel family; start at [`megakernel-decode`](../../kernel_specific_skills/megakernel-decode/SKILL.md) (design, rules, TP2 and TP4 cases, family map). This skill: generic SIMT codegen rules from the second family.

The SIMT backend lets IGC choose register allocation and instruction order. Most of the
lessons below are about **verifying what IGC actually emitted** and about the few levers
that survive compilation. Evidence comes from a persistent decode-layer kernel family
(worked example: [`../../kernel_specific_skills/sycl-persistent-decode-layer/`](../../kernel_specific_skills/sycl-persistent-decode-layer/SKILL.md));
numbers are B70, 32 WGs, SIMD16, cold weights unless stated. Measurement method:
[`../hw-profile-and-asm-analysis/references/sycl-cold-measurement-traps.md`](../hw-profile-and-asm-analysis/references/sycl-cold-measurement-traps.md).

## Read in this order

1. This file — the top rules.
2. [`references/inflight-and-load-shape.md`](references/inflight-and-load-shape.md) — bytes in
   flight before the first wait, batch/width choices, what did NOT help (L2 prefetch, feeder SGs).
3. [`references/igc-scheduling-and-isa-audit.md`](references/igc-scheduling-and-isa-audit.md) —
   why IGC broke the pipeline in the old baselines, and how to audit the final ISA; not a ban on
   what SIMT can do. §4: kernels in one `.so` are co-compiled per device module (edits reschedule
   other kernels by 1–3%; fix = own shared library). §5: never-taken store / `fence_sw` as a
   finalizer scheduling barrier.
4. [`references/grf-threads-private.md`](references/grf-threads-private.md) — GRF mode,
   WG size, private_size vs spill.
5. [`references/cache-atomics-scope.md`](references/cache-atomics-scope.md) — UC loads,
   atomic_ref costs, cache hints on activations.
6. [`references/gemv-mapping-and-reduction.md`](references/gemv-mapping-and-reduction.md) — SG-per-row
   GEMV, reduce once, transaction-width sweet spot, M=1 vs DPAS, elementwise splitting.
7. [`references/sync-fences-polling.md`](references/sync-fences-polling.md) — hoisted polling loads,
   release/acquire fence costs, BMG P2P (no peer atomics, torn 64-bit writes), when L2 prefetch helps.
8. [`references/numerics-and-payoff.md`](references/numerics-and-payoff.md) — FMA contraction, reduction-
   tree ULPs, DEVICE_LOST causes; kernel-vs-E2E payoff checks before writing a kernel.

9. [`references/fp16-rounding-boundaries.md`](references/fp16-rounding-boundaries.md) — pinning FP16
   roundings against IGC folding, integer RNE, per-TP / eager-vs-graph boundaries, no mixed-order
   algorithms across M, reproducing XCCL's summation order.

10. [`references/decode-glue-kernels.md`](references/decode-glue-kernels.md) — fused qk-norm+RoPE with
    `select_from_group`, split-K reduce occupancy by head_dim tiles, `nd_launch` host savings, fusion
    regressions under graphs, cold/warm AOT-cache A/B trap.

Build, ISA dump, kernel properties, graph capture: `kernel_toolchain_skills/sycl-simt-build-and-integration`.

## Top rules (each backed by ≥2 measurements unless marked *observation*)

1. **A cold GEMV in SIMT is usually latency/MLP-bound, not instruction-bound.** Cutting
   format MOVs per 16 INT4 weights 59.25→11.25 made the hot (L2-resident) stage 8.32→6.41 µs
   but the cold stage only −0.99 µs (1024 thr) / +0.52 µs (512 thr). Raising the weight bytes
   issued before the first wait 256→512 B/SG made the same cold stage 11.58→9.26 µs
   (+25% BW) and −0.126 ms end-to-end.
2. **Count bytes in flight from the final ISA, up to the first wait *or the first SBID
   reuse*.** Source-level "512 B bank" compiled to 384 B/SG in one kernel; widening a load
   128→256 B *shrank* the real window 640→256 B/SG in another (IGC consumed the batch earlier).
3. **Bigger batches are not monotonic.** Whole-K2560 banks: 9.0→12.4 µs (UP), 16.2→46.0 µs
   (QKV). Wider DOWN banks: 8.89→10.15/14.96 µs. Sweep, do not extrapolate.
4. **Verify a pipeline against the final ISA; do not ban SIMT pipelining.** In 4 past attempts IGC
   placed the future bank's wait/MOV before the current MAD, and `asm volatile("" ::: "memory")` did
   not constrain ALU scheduling either. **Superseded (2026-11-16)**: the old "Do not try" was too
   strong. New layouts, fixed double-buffering and cross-phase windows must be re-verified; see the
   ISA reference above and the mono FP8 dataflow reference.
5. **Small odd-width loads inside the hot loop are expensive**: two extra `load.ugm.d16u32`
   scale loads per iteration cost ~10 µs on a 4.2 MB stage; replacing them by an aligned
   d32-pair read + half select brought 18.97→9.88 µs (bit-identical). Check scale/metadata
   load shapes in the ISA, not only the weight loads.
6. **Vector types can be split into scattered dword loads.** `uint32 Vec16` per lane became
   16×64 B scattered loads (fix: 2×Vec8 → 4×256 B); `uint4` became 4 SIMD16 d32 gathers.
   Verify message width in the ISA after every load-shape change. Second family: an `annotated_ptr`
   (L1-uncached) `float4` load became 4 × d32 a64 gathers in a 16k-instruction kernel;
   `__builtin_IB_lsc_load_global_uint4(p, 0, 2)` gave one 16 B load (merge 7 → 2.2 µs,
   [single-card megakernel case](../../kernel_specific_skills/megakernel-decode/references/case-minicpm5-2b-whole-step-b70.md)).
7. **No dynamic indexing of small arrays** (`peer[i]`, `bank[j]` with runtime index) — it
   creates a private (scratch) frame: private 2944→11648 B and +19.9 µs in two cases.
   Use scalars + select or fully-unrolled constant indices.
8. **Do not constexpr-ify a runtime loop bound casually**: `const int W=p.world` → `constexpr
   int W=4` changed an in-kernel all-reduce 11.21→31.38 µs (more unrolled tag checks/atomics,
   same GRF). Treat any CFG change as a full-kernel rescheduling event and measure it.
9. **private_size ≠ spill, and "no spill" ≠ good schedule.** Separate them in every report;
   a version with zero spill was still +26 µs; a 29.5 KB private_size was a pre-existing
   argument area.
10. **On this round's compiler stack, `atomic_ref::load` is lowered to an `atomic_or` RMW.** In one AR
    protocol, explicit LSC UC polling took 15.7 µs and atomic-load polling 32.5 µs. Choose the polling
    method by the actual full kernel's lowering, and keep the release/acquire contract. Do not treat
    this codegen as the language semantics of every version.
11. **`annotated_ptr`/cache-hint properties can be silently dropped** when the pointer passes
    through a generic address space; a standalone probe (global AS) emitted `.uc` while the
    full kernel did not and read stale L1 lines. Use the explicit LSC builtin and audit the
    *full* kernel's ISA, never the probe's.
12. **GEMV mapping: one sub-group per output row, lanes along K, one reduction after the K loop**
    (B60 W4A16: 99.7 GB/s row-per-work-item → 348 → 365 GB/s); widen transactions until spill appears,
    then back off (376–378 GB/s at ~512 elements/transaction, 150–300 GB/s past the cliff).
13. **A `release` fence drains the thread's in-flight loads** — issue next-phase loads after the
    signal; a polling load can be hoisted out of its loop — verify it in the ISA.
14. **Keep default cache policy on activations** — forcing `.uc.ca` doubled a stage
    (9–11 → 18–21 µs). *observation*

For the useful FP8 mono counter-examples, canonical K sharding and the writer→consumer handoff, see
[`../../kernel_specific_skills/sycl-persistent-decode-layer/references/fp8-dataflow-and-layout.md`](../../kernel_specific_skills/sycl-persistent-decode-layer/references/fp8-dataflow-and-layout.md).

## When this skill does not apply

- ESIMD kernels: `intel-esimd-base`, `esimd-codegen-hygiene`, `esimd-fp16-gemm/*` (explicit
  double-buffering *does* work there because you own the registers).
- sycl-tla kernels: `sycl-tla-build`, `sycl-tla-quantized-gemv`.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
