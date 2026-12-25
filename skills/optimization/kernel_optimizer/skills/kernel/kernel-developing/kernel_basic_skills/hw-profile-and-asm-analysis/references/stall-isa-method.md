# Finding where a compute kernel loses time: ablation + stall sampling + ISA (method)

Worked on a B70 ESIMD Q4_K MoE gate_up kernel (52% → 86% of roofline at m = 16384). The case is in
`kernel_specific_skills/moe-kernels/moe-prefill-gguf-grouped/references/q4k-gateup-86pct.md`; the tools are in
`../assets/stall-and-isa-tools/`.

## 1. Measure so that 2% is visible

- Interleave the variants ABBA in one process (rotate the order, reverse it on odd rounds), use ≥ 8 rounds ×
  200 calls, and take the median of the round medians. Include an A/A copy of the same kernel in a second
  namespace; it sets the noise floor (here ≤ 0.3% sd). Keep only gains > 2× noise.
- Sample act_freq during the window (drop 0 readings) and report % at the measured clock and cycles (µs × MHz).
  Under a power cap, a long run of one kernel lost ~21% clock, and variants that save ALU work raise the clock,
  which biases cycle comparisons in their disfavor. Compare µs and cycles.
- Check correctness bitwise against the base (sentinel-filled outputs) plus rel_l2 vs f64 for any numerics change.

## 2. Ablation ladder first

Remove one component at a time, timing only (decode, dequant, min term, staging + barrier, SLM loads, qs loads,
DPAS → xor, DPAS only). See `ablation-ladder.md`. Savings that add up to about the gap mean a latency-bound
critical path, not a throughput limit. Re-run the ladder on every new best: an item can go from −15% to 0
(hidden) and back.

## 3. HW counters and stall sampling (VTune or unitrace)

- VTune GPU hotspots need `kernel.perf_event_paranoid ≤ 1`, and stall sampling needs `kernel.yama.ptrace_scope = 0`.
  Without root, unitrace works with `dev.xe.observation_paranoid = 0` alone:
  `unitrace -q -g ComputeBasic --include-kernels <k>`, `-q -g VectorEngineStalls`, and
  `unitrace --stall-sampling --include-kernels <k>`.
- Read the counters first: XMX busy, XVE active and stall, occupancy, and **XMX + ALU co-activity** (here only
  4–6%, so the pipes did not overlap even though neither was saturated).
- Map the stall samples to ISA lines with `stall.py` against a dump of the same build. Group SBID stalls by the
  instruction that produced the awaited token (scale gathers, SLM loads, DPAS, qs loads, staging). That ranks
  the latency sources directly. Here the scale gathers were 39% of SBID samples, which led to the biggest win.
- Look for compiler-made serialization in the annotated listing. Example: each gather reused the previous
  gather's address register, so the 10 gathers waited on each other.

## 4. ISA gate on every build

Run `gate.py` on the dump: numGRF, spill, `call`, `sync.all* null` drains, dpas count, **RA type and bank
conflicts**. Lessons from this case:
- `x % 3` on a small index became an i8 urem builtin `call`, with full drains around it.
- A null-destination `lsc_prefetch_2d` holds an SBID.
- The same semantics written as an unrolled loop ran 11% slower.
- Part of a gain came from IGC picking `GRAPH_COLORING_*_BC_RA`, and one added scalar lost it.
Re-time after any hot-loop edit; the ISA gate does not show these effects.

## 5. In-kernel timestamps for phase questions

When the question is "where inside a block does the time go" or "are threads in phase", write a u64 clock per
(WG, tile, thread, event) into a buffer from a separate timestamp build, then analyze it with `ts.py` /
`phase.py`. Here this showed that threads on one EU re-align within 3–5 tiles whatever start offset is forced.
That falsified a thread-stagger design before more time went into it.

## 6. Stacking

Components interact: here XF, a start stagger and C7 each changed sign depending on the base. Re-measure every
component on the final stack in one session; do not add up gains from different bases.
