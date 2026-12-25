# Ablation ladder: find what a kernel is bound by without a profiler verdict

Evidence grade: **R** (the method was used on 5 different kernels of one prefill, B70, 2026-12,
and gave a usable answer each time). The numbers below are per-kernel observations.

## Method

Make a copy of the kernel with one compile-time switch per component (`-DABL_*`), and time each
variant on the real shape (same harness, same data, same clock check):

1. **Base.**
2. **One component off at a time**: DPAS → a cheap op on the same registers (e.g. xor into the
   accumulator), no dequant / decode, no SLM loads (constants instead), no barrier, no exp,
   no staging, no table gather, no epilogue.
3. **All compute off** = a pure streaming kernel over the same bytes: the practical DRAM floor
   for this access pattern.
4. **Only one component on** (e.g. DPAS only, epilogue only).

Read:
- **Do the savings add up linearly?** If yes, the costs are serialized on one critical path
  (issue / latency), not overlapped; a faster single component will pay roughly its share.
- **Gap from all-off to the roofline**: the access pattern's own loss.
- **DPAS-only time vs base**: how far the kernel is from XMX-bound.
- **Remove a component and nothing changes**: it is hidden (free); do not optimize it.
- **Issue the suspected component twice**: if the time grows by its full cost, it is
  throughput-bound on its pipe.

**Trap: an ablation can dead-code other work.** Removing a lookup also removes the index ALU
that fed it, or the compiler drops a loop whose result is unused. Check the ISA instruction count
of each variant before trusting the saving. (IQ4 v5 case: a "same bytes, half lanes" ablation
gave −290 µs, but it had also dead-coded half the index ALU; the real structure was +55 µs.)

## Worked examples (Qwen4-35B-A3B 4K prefill, m = 2548, B70)

| kernel | ablation result | verdict |
|---|---|---|
| MoE Q4_K gate_up (1105 µs) | no decode 1010, DPAS→xor 972, no SLM x 1076, no min term 1015, no staging + barrier 892, all off 558, DPAS only 660 | savings ≈ linear → neither XMX- nor decode-bound; per-thread critical path |
| MoE IQ4_XS gate_up (1617 µs) | table gather → ALU 1201, no index + no gather 1028, FMA removed 1625 (free), gathers issued twice 2506 (+836) | bound by the lookup issue mix (index ALU + SLM gather), not the d·(ls−32) FMA |
| QSA FA prefill core (660 µs) | no DPAS at all 456, no barriers −50, no Q load −40, no exp −8 | issue / latency-bound at 1 WG per core |
| mHC up_collapse (fused) | DPAS only 104 µs vs epilogue only 226 µs | the epilogue bounds it |
| MoE fused down + combine (1082 µs) | no `fence(gpu)` 944 (not usable: ordering), waits ~60 | fence latency exposed at 4 threads/EU |

Each result is conditional on its base kernel: say which base the ablation was taken on when
writing it into a skill.
