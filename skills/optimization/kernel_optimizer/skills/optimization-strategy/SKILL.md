---
name: optimization-strategy
description: >
  Simplified roofline-bound classification (grouped from the full 15-row
  table in workflow/tools/roofline_calc.py) plus the optimization strategy
  each bound class calls for. design_agent-only: read when choosing a
  pattern direction (a bound class tells you which lever class the kernel
  can respond to). impl_agent never reads this file directly -- its
  implementation advice travels via
  DESIGN_RESULT.profiling_summary.bottleneck_summary, which design_agent
  writes per this skill's strategy column. NOTE: "hard" in every category
  name means hard-to-optimize (difficult), not strongly-bound.
---

# Bound-class optimization strategy

The full 15-row classification table lives in
`workflow/tools/roofline_calc.py` (as its comment) and
`skills/roofline/SKILL.md`; this skill groups those rows into strategy
classes and says what to DO about each one. The three ratios that define a
kernel's bound class:

- `r0 = compute_ms / memory_ms` (<= 1 when memory-bound)
- `r1 = compute_ms / memory_ms` (> 1 when compute-bound)
- `r2 = max(xmx_ms, xve_ms) / min(xmx_ms, xve_ms)` (XMX:XVE path imbalance)

**Vocabulary note — "hard" means difficult, not strong.** In
`hard_mem_bound`, `hard_compute_bound_a/b`, and
`extreme_hard_compute_bound`, "hard" is short for "hard to optimize": those
categories are the NEAR-BALANCED shapes with no single dominant bottleneck,
so every single-sided lever is small. It does NOT mean "strongly bound".
An `extreme_hard_compute_bound` kernel (everything 1:1:1) is the *hardest*
kernel class to improve; an `extreme_mem_bound_1000x` kernel is the
*easiest* to read but needs ~95%+ roofline before it counts as low ROI.

## The strategy table (simplified groups)

| Group | Category members | Ratio signature | The real bottleneck | Strategy (design: which lever class) | Implementation advice (impl) |
|---|---|---|---|---|---|
| **Pure bandwidth** | `extreme_mem_bound_1000x`, `extreme_mem_bound_100x` | r0 <= 1/100 | compute is <1% of memory time — the kernel IS the memory traffic | Only BW levers exist: block sizes, alignment, access pattern, reuse. ALU/XMX work is noise — don't chase it | Wide aligned block loads, prefetch/double-buffer, L1/SLM reuse, eliminate intermediate-buffer round-trips. Compute-side "optimization" is wasted effort |
| **Bandwidth-dominated** | `mem_bound` | r0 <= 1/10 | BW dominant, compute is real but small | BW levers first; fuse only the compute that is already required (dequant, scale) rather than adding more | Keep the BW path saturated; do the mandatory per-element work (dequant/shuffle/index) with minimum instructions |
| **BW/compute balanced** | `hard_mem_bound` | r0 <= 1/5 | Both legs matter — either one wasted is visible | Optimize BOTH: BW choreography AND instruction count. Single-sided wins will be small | Profile both paths; a load/compute imbalance shows up as idle or stall — pipeline them to overlap |
| **Near-perfect balance (hardest)** | `extreme_hard_compute_bound`, `ultra_hard_compute_bound`, `super_hard_compute_bound` | r1 <= 3, r2 <= 3 | 1:1:1 — no dominant bottleneck, every ordinary lever is small | Look for STRUCTURAL levers only: algorithmic work reduction (fewer FLOPs/bytes), dataflow changes, fusion across ops. Low ROI thresholds (30/20..40/30) mean a node reaches "low" quickly — don't expect a big multiplier | Sweep-style tuning and codegen hygiene (branchless, unroll, ILP) still help a few %; the big win must come from the design layer's structural change. Memory-compute overlap (prefetch/staging) is a tuning lever with teeth here too — see the overlap section |
| **Latency floor** | `latency_floor` (any table class whose roofline sits under 5 us x serialized syncs) | roofline_ms < floor_ms | launch, first wave and drain dominate; roofline % is meaningless | Single op: at or under 5 us it is done (low ROI); cut launches / host setup only. Several ops: cut serialized grid-wide syncs -- fuse dependent stages, overlap independent ones, or restructure the math so a stage no longer needs the whole grid (verify recounts syncs per node and lowers that node's floor) | Bandwidth / compute tuning on a kernel that is already at its floor |
| **Compute-dominated, balanced paths** | `hard_compute_bound_b`, `compute_bound_b` | r1 > 1, r2 < 10 | Both XMX and XVE are busy — the wall is total instruction throughput | Instruction-count levers: strength reduction, unroll, branchless select, SIMD width, ILP. Both paths must be fed — AND the loads must be prefetched/staged so instruction throughput is never starved by memory latency (see overlap section) | Minimize instructions per output element; watch ALU-XMX overlap so neither pipe idles while the other is full; prefetch/double-buffer the operand loads and reuse repeated data (weights, shared tiles) via L1/SLM so DRAM reads happen once per reuse |
| **Compute-dominated, imbalanced paths** | `hard_compute_bound_a`, `compute_bound_a`, `extreme_compute_bound_a/b/100x` | r1 > 1, r2 >= 5 | One compute path (XMX or XVE) is far ahead of the other — a CLEAR lever | Shift work from the saturated path to the idle one (DPAS-able work to XMX; dequant/shuffle/index to XVE) so both run — and keep the saturated path fed: a compute wall with serialized reads runs below its own ceiling (see overlap section) | Verify moving MACs against the real DPAS layout, repeat, dtype, and throughput; m_eff>=4 is only a gate of the current roofline model and does not refute a verified M1 specialization; also keep operands ready on time |
| **Compute-extreme** | `extreme_compute_bound_100x`, `extreme_compute_bound_a/b` | r1 > 100 | One path does ~everything; the other is negligible | The saturated path is the whole story — either make IT faster (algorithm change, better tiling) or move work the other way if any is movable | Whatever runs on the hot path must be maximally dense (no per-element overhead); anything left on the cold path should be genuinely parallel with it; keep the hot path fed with deep prefetch + SLM staging so the one busy pipe never idles on memory |

## Memory-compute overlap: the hidden constraint for compute/balanced kernels

**The closer XMX, XVE, and memory times get to each other, the more
essential it becomes to pipeline them.** When one engine dominates
(extreme mem-bound or compute-extreme), the others hide inside its time
almost for free — overlap matters but is second-order. At a 1:1:1 balance
nobody hides anybody: serialized execution costs ~3x the ideal
`max(load, compute)` time, so overlap is the single biggest lever the
balanced classes have. This is the generalization behind the table rows
above — the gradient is continuous: the more balanced the profile, the more
of the win lives in pipelining XVE + XMX + memory (incl. L1 hits / SLM
reads / L3 hits) so they overlap and hide each other.

The roofline's `compute_ms` assumes compute and memory access overlap
perfectly (an ideal pipeline). Real kernels serialize them: load -> wait ->
compute -> load -> wait, which makes the actual time `load_time +
compute_time` instead of `max(load_time, compute_time)`. For every
compute-bound / `hard_compute_bound_*` / balanced class this is the hidden
trap — a small memory share does NOT mean memory is unimportant. Each DRAM
read carries hundreds of cycles of latency, and repeated reads (no reuse)
inflate the memory time until the compute pipes run empty. The result is a
kernel whose roofline says "compute-bound" but which never reaches its
compute ceiling because the ALU/XMX is stalling on data.

**The goal is to pipeline all three engines — XVE, XMX, and memory (incl.
L1 hits / SLM reads / L3 hits) — so they overlap and hide each other.** The
levers, in priority order:

1. **Prefetch / software pipelining.** Issue the next tile's loads while the
   current tile computes (double- or quad-buffer the operand staging;
   prefetch depth matched to latency x bandwidth product). The
   `hw_profile` signal: high load-scoreboard / `sbid_pct` / `send_pct`
   stall alongside under-utilized ALU pipes means the compute is waiting on
   loads. Verify the preload window against the real ISA. More depth can squeeze registers,
   lower residency, or break existing overlap; do not always deepen it just because stall is
   high.
2. **L1/SLM reuse (staging).** Data read more than once — shared weights,
   tile-overlap regions, dequant weight blocks, broadcast scales — goes
   through SLM/L1: one DRAM read, many L1/SLM hits. Re-reading the same
   block from DRAM per consumer inflates the memory time and starves the
   compute; a low L1 hit rate in the profile is the signature.
3. **Load/compute separation.** Split the load loop from the compute loop
   (load into a register/SLM array first, then compute over it), instead of
   interleaving load->compute->load->compute serially.
4. **L3 retention.** Intermediate data that can stay in L3 between phases or
   kernels avoids a DRAM round-trip entirely.

The same principle is codified in
`esimd-codegen-hygiene/SKILL.md`'s engine-pipelining section ("lean XMX by
default") — a compute/balanced candidate that does not overlap its memory
traffic is leaving its own ceiling on the table.

2026-11-16 supplement: the table's classification depends on the input cost model. Decode,
address computation, partials, and sync that it does not count may dominate a real mono.
"Pure bandwidth" does not prove the ALU overhead in the final ISA is negligible. Whether a SIMT
preload survives is decided by the selected ISA and the normal layer; ESIMD's explicit-scheduling
guarantee does not carry over. For concrete counter-examples see [mono optimization workflow](../kernel/kernel-developing/kernel_specific_skills/sycl-persistent-decode-layer/references/mono-optimization-workflow.md).

## Backend selection (ESIMD vs sycl-tla)

Resolve `INPUT_CONTRACT.meta.platform.backend` (`sycl-esimd` / `sycl-tla` /
`sycl` / `auto`, or absent) into an actual backend BEFORE picking a pattern
direction:

1. **Windows always resolves to `sycl-esimd`, full stop** — sycl-tla is
   Linux-only in this repo (`sycl-tla-build/SKILL.md`). This is the
   default's natural outcome for `auto`/absent; an explicit `sycl-tla` on
   Windows is a `director_agent`-level refusal before you ever see the
   contract (see `user_discipline.md` Rule 10) — you should never actually
   observe a Windows+sycl-tla contract at the design stage.
2. **Megakernel run (kernel.mega / kernel.mono / fusion_scope `mega` or `one_kernel`): `auto`/absent → `sycl` (plain SYCL)** -- the megakernel-decode and in-kernel-p2p-allreduce skills and their reference kernels are plain SYCL (nd_range, sub_group, SLM); an explicit `sycl` means the same for any kernel. Otherwise:
3. **`auto`/absent (the default) → `sycl-esimd`.** ESIMD is this repo's
   default backend everywhere.
3. **An explicit `sycl-esimd` or `sycl-tla` in the contract wins strictly.**
   Follow it even if the other backend would plausibly be a better fit —
   the user's explicit choice is not a hint to weigh, it's a constraint.
4. **When resolved to `sycl-tla`**: read `sycl-tla-build/SKILL.md` for
   environment/build, then the matching op-family skill —
   `sycl-tla-dense-gemm` (undequantized fp16/bf16 GEMM, large M) or
   `sycl-tla-quantized-gemv` (small-M and/or quantized-weight GEMM/GEMV).
   These two are sycl-tla's **recommended** op families in this repo.
   **SDP/attention prefill** also has a sycl-tla skill,
   `sycl-tla-sdp-prefill` (production FlashAttention-v2 wrapper + patches in
   `assets/`, non-causal/causal, head_dim 128/256; paged/cached/varlen/GQA
   prefill are KV-addressing extensions). Start from it whenever an SDP
   prefill contract resolves to sycl-tla. On B70 it trails the ESIMD SDP
   kernels at head_dim 128. At head_dim 256 its fp32 `X_SPLIT` path is faster
   than both oneDNN and ESIMD rev256 in time (ESIMD accumulates PV in fp16).
   ESIMD stays the `auto` default for SDP. Everywhere else (SDP decode, MoE, sparse attention, topk, ...)
   sycl-tla has no skill yet and is **usable-if-explicitly-requested but
   not recommended**:
   if the user's contract still demands sycl-tla for one of those,
   *attempt* writing a new sycl-tla kernel from the library's own
   primitives (`docs/sycl-tla-vs-esimd-mapping.md` + the sycl-tla repo's own
   examples, per `sycl-tla-build`) before falling back to ESIMD — only
   fall back once that attempt is genuinely infeasible (e.g. the op has no
   plausible CUTLASS-composable structure), and say so explicitly in the
   design rationale.
5. **When resolved to `sycl-esimd`**: proceed exactly as before this
   section existed — nothing below this point changes for the ESIMD path.

Never require a weight-layout change; an existing alternative layout may be used: [`references/weight-layout-policy.md`](references/weight-layout-policy.md).

## Start from the op's existing skill and its main lever

Before designing a kernel, find the op's existing skill (for prefill / large M:
`kernel/kernel-developing/kernel_specific_skills/references/prefill-routing-by-op.md`),
and write down in the design rationale **the skill's main lever** (the one design choice its
numbers depend on: e.g. GQA group on M for token-sparse attention, tile pattern by `group_size`
for GQA prefill, exact scale folding for K-quant XMX). Keep it, or drop it with a measured reason.
Copying a neighbouring kernel's code without its skill's lever is the common failure.

Observation (O, 2026-12): the Qwen4-35B-A3B QSA prefill core was copied from `sdp-hd256`'s causal
kernel (one q head per WG) although `dsa-qsa-sparse-attention` (read by the same agent) says to
put the GQA group on M; it stayed at ~48% of peak with G = 8 (details:
`kernel_specific_skills/dsa-qsa-sparse-attention/references/prefill-short-context-paged-b70.md`).

## Estimate the ceiling before building

Moved to references/estimate-the-ceiling.md: the best-case saving estimate, the three worked cases and the decode-step checks.

## Reuse first: an existing in-tree kernel before a new one (LAIATH decode)

When the target is a LAIATH decode hotspot, the cheapest lever is usually a kernel the engine
already has. Before designing a new kernel, look in the framework tree for a kernel of the same
op and quant format with a nearby shape, and pick the first option that can reach the target:

1. **Route** to the existing kernel (a host guard or dispatch condition excluded this shape).
2. **Small update**: add a template parameter or shape case to the existing kernel, keeping its
   other instantiations bit-identical.
3. **New kernel** only when 1 and 2 cannot reach the target; say in the design rationale which
   existing kernels were checked and why they cannot.

Worked example (observation, 1 kernel, measured on two Xe2 boxes: a B65 dGPU and a PTL iGPU,
MiniCPM5-2B, 2026-12): the paged GQA prefill SDP built for GQA group 16 returned -1 on a group-8
model (host guard `n_q_heads == 16 x n_kv_heads`), so the model ran a slower per-q-head kernel
that reloads K/V 8x per KV head. Templating the group-16 kernel on G in {8, 16} (G=16 output
bit-identical on 7 shapes) gave 0.695x of the old kernel's time with f32 accumulation; details in
`kernel/kernel-developing/kernel_specific_skills/sdp-paged-decode-prefill-cascade/references/field-proven-prefill-notes.md`.
The same rule holds for prefill; it is stated for decode because decode kernels are many small
shape/format variants of a few in-tree families (GEMV per quant format, paged decode SDP).

## Single-card small dense model at decode: the whole step as one kernel

When a decode step has hundreds of small kernels and each one is already near its own roofline, the
gap is the kernel boundaries, not the kernels. One example: MiniCPM5-2B Q4_K_M on 1×B70 had ~470
kernels × ~4.2 µs ≈ 1.97 ms of non-byte time per token. The lever is a mono / megakernel: the whole
step (all layers + lm_head + argmax) in one resident launch. Gain there: +26% / +17% decode at 4k / 8k.
It ended at ~60% of the raw byte roofline. One kernel per layer was 0.55 ms / token slower than one per
step (observation, one model):
`kernel/kernel-developing/kernel_specific_skills/megakernel-decode/references/case-minicpm5-2b-whole-step-b70.md`.

## Who reads this, when

- **`design_agent`** (the only reader) — read when planning a pattern
  (alongside `roofline.json`'s `bound`/`category` and the tiered selection
  strategy in `design_agent.md`). The bound class says which lever family
  can possibly work; the tier says how much headroom is left. A `mem_bound`
  kernel with a `high` tier wants a BW lever; a `hard_mem_bound` kernel
  wants dual-sided work; an `extreme_hard_compute_bound` kernel wants a
  structural bet, not another tuning tweak.
- **`impl_agent` never reads this file directly.** The strategy column that
  matters to the implementer travels through
  `DESIGN_RESULT.profiling_summary.bottleneck_summary` — design_agent
  distills the bound class + the concrete implication for THIS
  implementation into that field, and impl's roofline access is limited to
  `bound`/`roofline_ms` anyway (see `impl_agent.md`).
- Full numeric thresholds: `roofline_calc.py` table comment; tier derivation
  (`low`/`mid`/`high` from `roofline_pct` vs `low_min_pct`/`mid_min_pct`):
  `skills/roofline/SKILL.md`.
