---
name: esimd-codegen-hygiene
description: >
  Compact low-level codegen-hygiene checklist for SYCL-ESIMD kernels on Xe2/Xe3
  -- branch/divergence avoidance via simd_mask+merge select semantics, hoisting
  rare branches, compile-time bounds for unroll, index/address strength
  reduction, alignment, register footprint/GRF mode, load-compute separation,
  barrier placement, plus the engine-pipelining principle (lean XMX; pipeline
  XVE+XMX+memory) and launch-shape/occupancy tuning (per-thread work, WG size,
  occupancy target, GRF mode, grouping). Every item is a
  violation-signature -> canonical-fix -> deep-dive-pointer triple.
  design_agent reads it before proposing any
  direction; impl_agent reads it before writing candidate source and runs the
  checklist against the source before building. This file is deliberately short
  -- canonical one-liners only; the deep-dive skills own the full explanations.
  Cross-cutting common capabilities extracted from kernel-specific skills are
  indexed at the bottom so neither agent has to discover them by accident.
---

# ESIMD Codegen Hygiene — the checklist both agents run

Internal platform notes: see `an internal-only file`.

How to use: before proposing (design_agent) or building (impl_agent) a
candidate, scan the candidate's hot loop against every section below. Each
violation is a cheap, concrete fix — low-level mistakes in these categories
are the most common reason an otherwise-correct design measures slow. The
canonical fix here is a one-liner; follow the pointer when you need the full
worked detail.

## 0. HW grounding — the numbers every occupancy/dispatch decision rests on

Before judging any candidate's launch shape or stall profile, know the
platform — the contract-declared one, resolved the same way `design_agent`/
`impl_agent` resolve it (full tables in `intel-gpu-hw-info`; the measured
canonical set for `Xe3-PTL 12XE` in `skills/HW/xe3-ptl-12xe-b390`, for
`Xe2-BMG B70` in `skills/HW/bmg-b70`). There is no "current box" — use the
resolved platform's numbers, never a hardcoded SKU. Quick reference for the
two supported platforms (the resolved skill is always authoritative):

| What | Xe3-PTL 12XE (`xe3-ptl-12xe-b390`) | Xe2-BMG B70 (`bmg-b70`) |
|---|---|---|
| Xe Cores | 12 (8 EUs each, 96 EUs total) | 32 (8 EUs each, 256 EUs total) |
| HW threads | 768 total (8/EU; 384 doubleGRF) | 2048 total (8/EU) |
| GRF | 8 KB/thread (16 KB doubleGRF) | 8 KB/thread (16 KB doubleGRF) |
| SLM | 192 KB/XeCore | 160 KB/XeCore (shared by resident WGs; see `skills/HW/bmg-b70`) |
| L3 | 16 MB | 24 MB IP spec (~26 MB measured) |
| DRAM BW | ~105 GB/s (measured) | ~581 GB/s (measured) |
| XVE / XMX | ~12.6 / ~50.4 TFLOPS @2100 MHz locked | ~38.7 / ~155 TFLOPS @2600 MHz locked (XVE = XMX/4 convention) |

## 0a. Engine-pipelining principle — lean XMX by default; pipeline XVE, XMX, and memory so they cover each other

**The DPAS/XMX gate is `m_eff >= 4` — and m_eff batches.** It is the
matmul component's M, not the naive per-item row count: for SDP,
`m_eff = seq_q x GQA group ratio` (the query heads sharing one KV head batch
into one larger-M matmul); for GEMV/GEMM, m_eff is the number of rows sharing
one weight/activation tile. Anything past the gate is a legitimate XMX
formulation.

**Principle: any op whose arithmetic contains a batchable matmul component
should TEND toward XMX/DPAS by default — not only once it is measured
ALU-bound.** XVE is 1/4 of XMX peak (the table above; this is why the XMX
engine exists). Two failure modes of leaving the MAC bulk on XVE:

- **XVE overload flips the kernel XVE-bound.** Once the scalar ALU + convert
  + tree-reduce time approaches the memory time, the kernel is compute-bound
  at a small fraction of peak bandwidth — and XVE-bound is the worst wall to
  hit, because it caps the whole kernel at 1/4 of the machine's MAC
  throughput for no memory benefit.
- **Even under a genuine memory-bound label, a heavy XVE share is the hidden
  long pole.** A "mem-bound" kernel whose XVE ALU time is a large fraction of
  the memory time is hard to optimize AND hard to overlap: memory access
  cannot cover the XVE time, so the measured time is really
  max(memory, XVE) with the XVE term barely hidden. The profile signature is
  `dram_bandwidth` well under peak WHILE `xve` ALU/stall share stays high —
  this is NOT "keep optimizing loads", it is "move compute to XMX".

**With DPAS, the compute bulk moves to XMX (4x faster), replacing part of
XVE's work; the remaining XVE work (dequant, shuffles, index/address math,
gather setup) then has slack to overlap with XMX and memory instead of
serializing behind them.** The optimum for ANY kernel — the shape to keep
designing toward — is all three engines pipelined and mutually covered:
XVE (dequant/address/shuffle/index) + XMX (MACs) + memory access, where
L1-hit / SLM-read / L3-hit all count as "memory" that can cover compute. A
profile where one engine's time is exposed (XVE ALU high, or XMX idle, or
DRAM saturating while ALU is also busy — i.e. compute and memory NOT covering
each other) still has its biggest lever on the table.

**Practical consequence:** before rejecting DPAS, check m_eff first (the
M-tile gate); a "mem-bound" node with high XVE-ALU or stall share is a signal
to move the MACs to XMX, not a signal to keep micro-optimizing loads — and
the measured profile of a scalar implementation is a property of that
implementation, not of a DPAS rewrite. Mechanics: `dpas-operand-patterns`
(register contract, VNNI, orientations). Per-op playbooks:
`sdp-xmx-dpas-patterns` (SDP regime rule + tiles), `gemv-gguf-quant`'s DPAS
multi-row section (quantized GEMV gates + dequant staging).

## 0b. Launch-shape / occupancy tuning — the shape of the machine

The launch shape (workgroup size, thread count, per-thread work amount, GRF mode, row/column grouping) is a tuning dimension **orthogonal to the algorithm**. When `verify.hw_profile` shows low occupancy, spill or a stall-bound kernel that is already overlapped, shape is the next lever (order: structure -> overlap -> shape -> sweep; low occupancy or spill makes shape jump the queue).

Read [`references/launch-shape-occupancy-tuning.md`](references/launch-shape-occupancy-tuning.md) for the full 0b launch-shape / occupancy tuning section.

## 1. Branches and divergence in hot loops

**Violation signatures:** `if`/`?:`/`switch` inside a per-token/per-element
loop whose condition is data-dependent; a branch some-but-not-all lanes take;
a scalar `if` around a `simd`-typed statement.

**Canonical fixes (pick by shape):**

- **Elementwise select → `simd_mask` + `merge`.** Compute the condition as a
  vector mask and merge two pre-computed `simd` values instead of branching:
  `v = merge(a, b, mask)` selects per-lane with no divergence. This is the
  standard ESIMD idiom for clamping, bounds checks, and masked updates — never
  write `if (x[i] > limit) y[i] = ...` as a scalar loop when both sides can be
  vectorized. See `intel-esimd-base`'s "pack_mask and fbl" section and its
  branchless clamp example (`Rule 2` area), and
  `sdp-bf16`/`intel-esimd-qk-gemm-gqa` for production usage.
- **Rare control flow → hoist it out.** A rare, expensive branch inside the
  hot loop (page rollover, block-table re-lookup, expert change) belongs in an
  outer coarse loop with an inner branch-free loop over the common case — the
  rare branch then fires `ceil(N/boundary)` times, not `N` times. See
  `cross-arch-hw-optimization-patterns` §3b.
- **Variable-length register select chains → reconsider.** A deep per-lane
  `merge`/select tree for a *table lookup* (e.g. N-deep centroid decode)
  lowers to N sequential predicated selects per lane on Xe2/Xe3 — there is no
  efficient variable-length register-select primitive. Publish the table to
  SLM once and use `slm_gather` instead: one parallel indexed load per lane.
  See `quantized-kv-fused-sdp` §1.2 for the measured tradeoff (this is WHY the
  SLM-as-LUT pattern exists).
- **Fixed-tile remainder → scalar tail-loop fallback.** An unrolled vector
  body plus a short scalar loop for the remainder is cheaper than a per-lane
  mask branch on every iteration — see `cross-arch-hw-optimization-patterns` §3b
  neighborhood and the dispatch-ladder discussion in §1a.
- **Trap: scalar `if` around a `simd` assignment can read stale flag bits.**
  Symptom: wrong results on some heads/rows only, which disappear when debug stores are added.
  Cause (IGC 2.22.2, B70, ESIMD): `if (mm == NEG_INF) e = 0.f;` with scalar `mm` and `simd<float,16> e`
  was lowered to `cmp (1|M0) (eq)f1.0 ...` + `(~f1.0) sel (16|M0) e ...`. The SIMD1 compare writes
  only flag bit 0; the SIMD16 `sel` reads bits 1..15, which still held an earlier SIMD16 compare
  (here a visibility mask, mostly 1), so lanes 1..15 got 0. Debug stores changed the flag allocation
  and hid the bug. Fix: compute a scalar first and feed vector math with it
  (`msub = mm == NEG_INF ? 0.f : mm; e = exp(s - msub);`), or build a real vector mask and `merge`.
  Check: [`assets/flagcheck.py`](assets/flagcheck.py) `<asm...>` lists flags written at width 1
  and used as a predicate at width > 1 (dump the ISA with `IGC_ShaderDumpEnable=1
  IGC_DumpToCustomDir=<dir>`); SIMT `goto` macro sequences can also be listed and are a different construct
  (a flag rewritten by a full-width `mov` before the use is a false positive).
- **Coarse early exit is fine.** `if (my_tile >= nt) return;` at the top of a
  work item (over-provisioned grid) is one uniform branch per item, not
  per-element divergence — `cross-arch-hw-optimization-patterns` §1b.

## 2. Compile-time bounds and unroll

**Violation signatures:** a runtime variable as a loop bound or array size
inside the kernel; a hot loop with no `#pragma unroll`; a "dispatch" that
recomputes a shape at runtime instead of template-instantiation.

**Canonical fixes:**
- Make every hot-loop bound and tile shape a `constexpr`/template parameter —
  runtime bounds block IGC's unrolling and constant propagation
  (`intel-esimd-base` Rule 3).
- `#pragma unroll` the hot loops whose trip count is a compile-time constant.
- Variable shapes → enumerate viable shape combos as template instantiations
  and dispatch via a macro-generated ladder (`cross-arch-hw-optimization-patterns`
  §1a); explain any deliberately-missing combo in terms of register pressure.

## 3. Index / address strength reduction

**Violation signatures:** decoding a flat 1D index into multi-dim coordinates
at runtime; re-deriving the same indirect lookup (block table, row mapping)
every inner iteration; re-computing a page/pointer that only changes at
boundary crossings.

**Canonical fixes:**
- Match the kernel's `range<D>` dimensionality to the data shape — never
  decode 1D→ND at runtime (`intel-esimd-base` Rule 1).
- Resolve per-iteration dependent lookups once per coarser scope (per page
  crossing, per row-group) and keep a minimal rolling window — a 2-register
  `(cur, next)` window advanced only at boundaries; a naive per-token
  dereference measurably stalls the load pipeline, and a full window cache
  array can itself GRF-spill (`cross-arch-hw-optimization-patterns` §2a).
- Hoist address arithmetic that is loop-invariant out of the hot loop.
- **Trap: 64-bit divide / modulo on a flat index.** Symptom: a simple elementwise kernel
  (dequant to bf16) runs about 4x slower than its bytes predict. Cause: `size_t tid / bpr` and
  `tid % bpr` compiled to a ~64-iteration scalar software-divide loop, about 1300 dynamic
  scalar instructions per thread against about 120 of real work (seen in the ISA). Fix:
  do the index math in 32 bits (`template <typename IdxT> kernel_impl` plus a wrapper that keeps
  the entry name and falls back to `size_t` only when the element count exceeds `0xFFFFFFFF`).
  Evidence (Arc Pro B65, oneAPI DPC++, 2026-12, output bit-identical, 4 formats): Q4_K 6144x2048
  dequant 249 -> 65 us, Q6_K 254 -> 75, Q5_K 254 -> 70, Q5_1 1815 -> 296 us. A layout redesign
  tried first (packed 2-thread blocks) was not the limiter: 63 vs 65.6 us once the index was
  32-bit. Method: count dynamic scalar instructions in the ISA before redesigning a layout
  (`hw-profile-and-asm-analysis`).

## 4–9. Alignment, GRF/Barriers, Memory Reuse, ASM Sanity & Capabilities Index

Read [`references/alignment-registers-barriers-and-capabilities.md`](references/alignment-registers-barriers-and-capabilities.md) for the remaining mandatory checklist items:

- **§ 4 / 4a. Alignment, cache-hint `N`, SLM offset sign**: `alignment<2>`/`alignment<1>`; valid `N` with predicates or cache hints; no negative runtime term in SLM offsets.
- **§ 5. Register footprint & GRF mode**: streaming sub-tiles, zero-spill build gate, doubleGRF first-lever policy, and memory/compute overlap.
- **§ 6 & § 6a. Load/compute separation, barriers & mandatory hang-prevention checklist**: uniform barrier/nbarrier pairs, forward-progress atomics, poll loops that the compiler deletes (use an atomic load), WG slot caps, and mandatory ULT timeouts.
- **§ 7. Memory-reuse discipline**: single-read streaming of dominant operands, L1/SLM/L3 hierarchy routing, and keeping small operands resident.
- **§ 8 & § 9. Assembly sanity & two-probe debugging rule**: DPAS contiguity, minimal syncs, `mov` shuffle elimination, and stopping after 2 failed probes on the same suspect.
- **Common capabilities index & asset style corpus**: cross-skill idiom lookup table and `assets/`/`templates/` style reference rules.

---

## External references

- Functions reference — alignment assumptions, N-value tables, cache-hint
  combination tables, `pred` restrictions:
  `https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/supported/sycl_ext_intel_esimd/sycl_ext_intel_esimd_functions.md`
- Local headers (oneAPI 2026.1) — the compile-time assertions:
  `<oneAPI>/compiler/<version>/include/sycl/ext/intel/esimd/memory.hpp` (Linux `<oneAPI>` = `/opt/intel/oneapi`)
  and `memory_properties.hpp` (cache-hint enums).

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
