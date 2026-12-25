---
name: hw-profile-and-asm-analysis
description: >
  Mandatory reading for design_agent on every Design Loop attempt. Explains
  how to interpret the hardware-profile metrics and ISA/assembly summary that
  verify_agent attaches to each tree node (verify.hw_profile), and how to diff
  those fields across nodes (base vs. best-accepted vs. rejected siblings) to
  find a concrete optimization direction. Covers XVE occupancy/pipeline
  metrics (Active/Stalled/Idle, ALU0/ALU1/XMX active%, ALU-XMX overlap),
  instruction-count breakdowns, stall-reason attribution, GPU memory-hierarchy
  metrics (L3, SLM, LSC, DRAM bandwidth/hit-rate), and ISA-reading heuristics
  (DPAS density, register spill/fill, mov/send instruction counts). Access to
  roofline/ROI follows the current design_agent.md; use it only to choose a
  base, not to reduce optimization effort. For collection methods see
  intel-gpu-vtune-profiling (used by verify_agent).
---

# Hardware Profile & Assembly Analysis (for design_agent)

Internal platform notes: see `an internal-only file`.

`verify_agent` independently profiles every node it verifies (VTune GPU
hardware counters + a disassembled `.asm` of the compiled kernel) and stores
curated results in that node's `verify.hw_profile` field in
`MEMORY_DIR/nodes/<node_id>.json`. **You (`design_agent`) read and reason
about this data — `impl_agent` never sees it.** This skill tells you what
each field means and how to use a diff between nodes to find your next
optimization move. It does not tell you how the data was collected (that is
`verify_agent`'s job, via the `intel-gpu-vtune-profiling` skill, which you do
not need to read). **Superseded (2026-11-16)**: the old "roofline/ROI may never be read"
rule is inconsistent with the current role. Read them for the limited uses given in
`design_agent.md` and `skills/roofline/SKILL.md`.

**`hw_profile` is only present on nodes where correctness passed** (same gate
as `perf`/`roofline_pct`). A leaf/rejected node with `correctness.passed:
false` may still have `hw_profile` if `verify_agent` managed to compile+run
the ULT far enough to profile it — check `hw_profile` presence directly,
don't assume it tracks `accepted`.

---

## How to use this data: diff, don't read in isolation

A single node's `hw_profile` in isolation is rarely actionable — the useful
signal is almost always a **comparison**:

1. **base_node vs. your candidate history under it**: if every child of the
   current base is `xve.stalled_pct`-dominated by the same stall reason (e.g.
   `stalls.send_pct` consistently >50%), that's a structural signal the base
   node's own memory-access pattern is the bottleneck, not something a child
   attempt can fix incrementally — a strong vote for backtracking further
   (see `design_agent.md`'s backtrack-nudge section) rather than proposing
   another small tweak on this branch.
2. **best-accepted node vs. a rejected sibling that shared the same
   base**: if the rejected sibling has a much higher `asm.dpas_density` or
   `xve.xmx_active_pct` but was rejected for wrong correctness (not perf),
   don't discard the *architectural* idea — a corrected version of it may
   still be worth another attempt.
3. **Before vs. after a specific pattern**: if you're about to propose "fuse
   these two ops," check whether the base node's `hw_profile` shows the
   bottleneck that fusion is supposed to fix (e.g. proposing kernel-launch
   fusion when `instructions.send` is already low and `xve.idle_pct` is near
   zero is not addressing the actual bottleneck — look for what the numbers
   actually say is limiting the node, not just what the pattern's name
   implies it fixes).

Always name the specific field(s) that drove your choice in `rationale` —
"the base node's ISA showed 40% mov instructions with no spill, consistent
with register-transpose overhead; this attempt eliminates that transpose via
SLM scatter" is a real, checkable rationale; "should be faster" is not.

### Quick trend → action map (start here, then drill into the tables below)

One pass over the numbers, in this order, usually names the move:

| Trend you see | What it means | The move it points at |
|---|---|---|
| `idle_pct` high | May be too little work, phase imbalance, or a sampling window that includes non-execution gaps | First check the metric definition/window and per-phase live work; a persistent grid must respect the real residency limit, so do not just add WGs |
| `stalled_pct` high | EUs have work but can't issue | Read the dominant `stalls.*` row below and apply its fix |
| `active_pct` high AND `dram_bandwidth_gbs` near peak | Memory wall — the kernel is DRAM-bound | Reduce total bytes moved / re-reads (fusion, packed consume, reuse discipline in `esimd-codegen-hygiene` §7), not access-pattern tweaks |
| `active_pct` high AND `xmx_active_pct` high | DPAS/compute-bound — the systolic pipe is the limiter | Feed it better: DPAS contiguity, operand readiness (sbid/dist_or_acc rows), overlap ALU behind XMX |
| `occupancy_pct` low AND `idle_pct` low | Per-thread bound (stall- or compute-limited thread), not a launch problem | Fix the per-thread bottleneck first; occupancy will follow |
| `xmx_active_pct` low while `instructions.xmx` is high | Operand/dependency blocking or a mismatched counting window; needs an ISA check | Compare the real preload window, send/wait, and dependencies; more depth may be slower, so measure the net gain first |
| `l3_hit_rate_pct` high AND kernel still slow | A cache hit does not make load messages, latency, or repeated work free | Check LSC/message together with stalled; layout/reuse may still help, so do not rule out memory-access optimization from hit rate alone |
| `lsc_miss_ratio_pct` high AND `slm_bandwidth_gbs` low | Repeated global gathers that SLM should absorb | Stage the re-read data through SLM (or L1/WG reuse) instead |

Multi-phase kernels: the whole-kernel `hw_profile` row merges every phase
(phase0's Q-prep, phase1's KV walk, phase2's merge/output land in one GPU-
stack row) — a "high send_pct" there tells you a phase is blocked, not which
one. When the node carries **`verify.phase_profiles`** (one entry per phase,
each with its own `kernel` name, per-phase `perf.latency_ms`, curated
`hw_profile`, and `asm` — collected from ONE whole-kernel profile exe via
VTune's `-group-by=computing-task` rows (no per-phase exe variants exist),
see the golden ULT's multi-phase section in templates/kernel_ult_cpp/README.md), analyze per-phase FIRST:

1. Compare isolated `latency_ms` across phases — the phase dominating the
   total wall-clock is where this attempt's pattern should land.
2. Apply this section's trend→action map to each phase's own `hw_profile`
   (a phase can be DRAM-bound while another is barrier-bound; the merged row
   can't say that).
3. Diff per-phase profiles across nodes the same way you diff whole-kernel
   profiles — e.g. "phase1's isolated stalls.sbid_pct dropped from 45% to
   12% after the prefetch pattern, but phase2's barrier_pct is unchanged."
4. Each entry's `kernel` field names the exact SYCL kernel class that entry
   sampled — trust that over pattern-name inference when reasoning about
   which code the numbers describe.

Isolated phase latency is NOT the phase's in-pipeline contribution (phases
overlap and interleave when composed) — use it for ranking/attribution, not
as a pipeline-total model.

---

## XVE (Xe Vector Engine) occupancy & pipeline fields

`hw_profile.xve`:

| Field | Meaning | Read it as |
|-------|---------|-----------|
| `active_pct` | % of sampled cycles the EU was doing useful work | Low active% + high stalled% = the EU is blocked on something (see `stalls` below), not simply idle |
| `stalled_pct` | % of cycles the EU had work queued but couldn't issue it | The complement signal to `active_pct` — high stalled% is the single strongest "something is blocking issue" signal |
| `idle_pct` | % of cycles, within the tool-defined window, with no schedulable work; check that tool's sampling definition first | May be under-dispatch, or may include phase/queue gaps; cannot be inferred from static SG branch ratios, and do not add persistent WGs without checking residency |
| `occupancy_pct` | Actual resident threads / max threads the EU could hold | Low occupancy with high idle% confirms an under-dispatch problem; low occupancy with high active%/low idle% means the kernel is compute-bound per-thread and occupancy isn't the limiter |
| `alu0_active_pct`, `alu1_active_pct` | % cycles each scalar/vector ALU pipe was active | Low on both while `xmx_active_pct` is high is normal for a DPAS-dominated kernel — not a problem by itself |
| `xmx_active_pct` | % cycles the systolic XMX/DPAS array was active | The primary "is this kernel actually using DPAS efficiently" signal for any matmul-shaped op |
| `alu_xmx_overlap_pct` | % cycles ALU and XMX were BOTH active simultaneously | High overlap = the compiler/schedule is successfully hiding ALU work (e.g. softmax scaling) behind DPAS latency — a low overlap despite both pipes individually being used often means a scheduling/dependency problem worth restructuring around (e.g. deferred compensation, decoupling loads from compute — see `intel-gpu-kernel-opt` for these patterns) |

## Instruction-count fields

`hw_profile.instructions`: per-pipe instruction counts (`alu0`, `alu1`,
`xmx`, `send`, `control`) for the whole kernel run. Use ratios, not absolute
counts (absolute counts scale with iteration count/problem size):

- High `send` relative to `xmx`/`alu*` → memory-op-heavy; check whether
  loads/stores can be batched (2D block load instead of scatter/gather) or
  whether register spill is inflating this count (see ISA section below —
  spill shows up as extra unexplained `send` traffic).
- High `control` → excess branching/loop overhead; check whether
  `#pragma unroll` is missing on a hot inner loop.

## Stall-reason fields

`hw_profile.stalls`: percentages (already normalized by
`verify_agent`/`intel-gpu-vtune-profiling`'s formula, `count / sum(all
reasons except Active) * 100`) for `instruction_fetch_pct`, `barrier_pct`,
`sbid_pct`, `dist_or_acc_pct`, `send_pct`, `pipe_pct`, `control_pct`. Read the
single largest one as the dominant reason the EU is stalled when
`xve.stalled_pct` is high:

| Dominant stall reason | Typical cause | Pattern to consider |
|---|---|---|
| `sbid_pct` | Waiting on a prior async load/DPAS's scoreboard dependency | Increase load/compute distance (prefetch further ahead), pipeline more independent work between issue and use |
| `send_pct` | Waiting on outstanding memory-op completion | Reduce memory-op count (batch loads), or increase independent compute to overlap |
| `barrier_pct` | Waiting at a named/unnamed barrier for other threads in the workgroup | Reduce barrier count, use split arrive/wait, use named barriers for subset sync |
| `dist_or_acc_pct` | Waiting on data hazard from a preceding instruction's destination/accumulator | Reorder to increase distance between producer and consumer instructions |
| `instruction_fetch_pct` | Instruction cache miss | Usually a symptom of a very large kernel body (excess unrolling, code bloat) — rarely a design_agent-actionable lever, note it but don't over-index |

## GPU memory-hierarchy fields

`hw_profile.memory`: `l3_hit_rate_pct` (== `100 - L3 Miss Ratio`),
`l3_bandwidth_gbs`, `slm_bandwidth_gbs`, `lsc_miss_ratio_pct`,
`dram_bandwidth_gbs`.

- `dram_bandwidth_gbs` close to the platform's peak BW (see
  `intel-gpu-hw-info`) + memory-bound per roofline → you're already close to
  the wall on this dimension; further gains must come from *reducing total
  bytes moved* (e.g. drop an intermediate buffer, fuse a pass), not from
  access-pattern tuning.
- `dram_bandwidth_gbs` well below peak while `l3_hit_rate_pct` is high →
  data is being re-read from L3 rather than DRAM (good reuse), but if the
  kernel is still slow, the bottleneck is elsewhere (compute or stalls, not
  memory) — cross-check `xve`/`stalls` before proposing a memory-access
  change.
- `lsc_miss_ratio_pct` high alongside low `slm_bandwidth_gbs` → the kernel
  isn't using SLM effectively for data it re-reads; consider staging through
  SLM instead of repeated global-memory gather/scatter.

## `full_profile_path` — the complete VTune column set, for deep dives only

Moved to `references/full-profile-path-columns.md`: the extra VTune columns in `hw_profile_full.json` (peak occupancy, pipe-overlap split, L3/DRAM saturation breakdown). Read it only for a deep-dive question on a stall, bandwidth, occupancy or instruction mix that the curated fields above cannot answer; otherwise use the curated fields.

## ISA / assembly-reading heuristics

**Component ablation ladder** (one component off at a time, all off = DRAM floor, one on only;
are savings linear? trap: an ablation dead-codes other work): [`references/ablation-ladder.md`](references/ablation-ladder.md),
5 prefill kernels as worked examples. Complements the SWSB / `%tsc` ablations below.

Read [`references/isa-assembly-heuristics.md`](references/isa-assembly-heuristics.md) for interpreting `hw_profile.asm` (`dpas_count`, `mov_count`, `send_count`, `spill_fill_detected`, `notes` native-DPAS verdicts, `{Atomic}` chaining, sync serialization, SWSB/ablation diffing via [`references/isa-slack-tsc-ablation.md`](references/isa-slack-tsc-ablation.md), and multi-kernel wall-vs-device sanity checks).

- **Long resident kernels (~10K instructions, internal hand-offs, multi-device)**: code layout alone moves
  the time by a few %; measure the layout noise band, break stages down with unprofiled cumulative stops,
  stamp per WG, isolate the peer with a loopback mode, and find host-side stalls with XPU events,
  busy-wait injection and a signal-triggered native backtrace. Methods:
  [`references/resident-kernel-timing-methods.md`](references/resident-kernel-timing-methods.md)
  (worked example: `kernel_specific_skills/megakernel-decode/`).
- **Kernels that wait on memory (mailboxes, counters)**: verify every wait site in the final JIT
  ISA: an uncached load traced IR → vISA → send, the atomic width / address space, and GRF / spill
  bound to the code the zebin actually selected. Method:
  [`references/isa-gates-for-sync-kernels.md`](references/isa-gates-for-sync-kernels.md).
- **"Cold" numbers depend on how the cache was evicted** (dirty 128 MiB write vs read-only pass:
  ~2× on a 4 MB stage), NULL ablations are counterfactuals not floors, and standalone stage
  gains rarely survive in the full kernel (>25 counter-examples). Method, A/B/A protocol and the
  library-GEMM nondeterminism check: [`references/sycl-cold-measurement-traps.md`](references/sycl-cold-measurement-traps.md)
  (worked example: `kernel_specific_skills/sycl-persistent-decode-layer`).
- **Inside a serving step, per-kernel event timing inflates small kernels** (~+5.7 us per launch at
  ~476 launches per round; a MoE block looked 55% of roofline vs 72% standalone). Rank with it, size
  headroom from standalone benches. Host-bound check = step time minus summed device time (engine
  thread 100% CPU and DRM fdinfo cycles prove nothing), and bench flag/state hygiene (check outputs on
  every timed iteration): [`references/serving-step-measurement-traps.md`](references/serving-step-measurement-traps.md).
- **SIMT kernels: read bytes-in-flight off the selected final ISA** (first wait *or* first SBID
  reuse), never off the source — `kernel_basic_skills/sycl-simt-codegen/references/igc-scheduling-and-isa-audit.md`.
- For new mono counter-examples (clock boundaries, logical bytes vs real HBM/occupancy, control
  version regressions), see
  [measurement supplement](references/sycl-cold-measurement-traps.md#6-mono-supplement-2026-11-16).

These same heuristics previously lived only in the `gtpin-profiling`
(verify/build-tooling) skill and `intel-gpu-kernel-opt`'s "Common
Bottlenecks"/"ISA Disassembly" sections; they are restated here because this
is the skill you are required to read, not those.
---

## What this skill deliberately excludes

- **Collection commands** (VTune CLI knobs, `ocloc disasm` invocations,
  which characterization-mode pass produces which field) — that is
  `verify_agent`'s job; see `intel-gpu-vtune-profiling` if you are ever
  acting as `verify_agent`, never otherwise.
- **Policy for `roofline_pct` / `kernel_roofline_roi`**: the current `design_agent.md` and
  `roofline/SKILL.md` govern; this skill sets no separate access ban. They may be used to choose
  a base, not to reduce effort or skip verification.
- **Timing/methodology fields** (`warmup`, `iters`, timing method) — out of
  scope for you per the existing "Division of concerns" rule in
  `design_agent.md`/`verify_agent.md`.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.

## Method from the Q4_K MoE gate_up study

- [`references/stall-isa-method.md`](references/stall-isa-method.md) — ablation + unitrace/VTune stall sampling mapped to ISA + ISA gate (RA type, bank conflicts) + in-kernel timestamps; tools in `assets/stall-and-isa-tools/`.
