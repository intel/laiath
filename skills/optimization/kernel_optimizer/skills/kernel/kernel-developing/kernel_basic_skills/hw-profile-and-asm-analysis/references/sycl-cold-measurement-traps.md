# Measuring memory-bound SYCL kernels honestly: eviction, NULL ablation, clocks, A/B/A

Method lessons from a persistent decode-kernel campaign on 4× B70 (worked example:
`kernel_specific_skills/sycl-persistent-decode-layer/`). Each item: symptom → cause → rule.

## 1. How you evict the cache changes "cold" by ~2×

| same kernel | hot | after random 128 MiB `add_` (dirty) | after read-only 128 MiB pass |
|---|---:|---:|---:|
| routed UP v7 | 5.99 µs | 18.27 µs | 9.26 µs |
| routed UP original | 8.29 µs | 17.77 µs | 11.58 µs |
| read-only probe (QKV shape) | 1.96 µs | 20.64 µs | 10.43 µs |

Rule: report the eviction method with every cold number; never mix fixtures; for a read-only
eviction, consume every word (XOR-reduce and check) so the compiler cannot drop the loads. The
mechanism (write-back, compression, clocks) was not isolated — do not over-interpret, and let the
end-to-end measurement decide. In a real decode step the previous layer writes little, so read-only
eviction is closer to production.

## 2. NULL ablation is a counterfactual, not an ALU floor

- Replace each packed word with an independent `volatile`/opaque register value; a broadcast
  constant lets IGC CSE and simplify the unpack.
- Ablate operands separately (W, X, S = weights, activations, scales): "NULL-W" still reads X and S.
- NULL can get slower with a code change; never "improve" an overlap ratio by making NULL slower.

## 3. Timing

- In-kernel clock: min entry over WGs → max exit; calibrate ticks/µs against wall time (2799.92 vs
  fit 2799.44, 0.017%). Event timing of short kernels includes submission tail — for hot numbers run
  32 iterations inside a graph.
- Per-phase "max over WGs" cannot be summed across phases; use one WG's own start/end path.
  Clocks of different GPUs cannot be subtracted.
- Instrumentation perturbs: +0.8…+1.5% TPOT, 6–12% locally; one phase read +1.5 µs instrumented and
  −8 µs uninstrumented. Use instrumentation to locate, uninstrumented runs to decide.
- EU stall sampling was unavailable on this stack ("Invalid metric group").

## 4. What counts as a win

- **Standalone stage gains do not add up to layer gains** — >25 counter-examples (e.g. stage
  −2 µs / layer +1.17 µs; stage 14.3→12.8 µs / layer +6.7 µs). Gate on uninstrumented full-layer
  cold A/B, 3 alternating pairs.
- A single-card A/B needs the baseline re-measured **on the same card in the same session**: an
  unchanged control drifted ±1 µs; a rebuilt byte-identical kernel moved +1.04 µs on another GPU.
- End-to-end: same service, formal → candidate-off → candidate-on → formal, paired per round, take
  the paired median (difference of medians −0.29 µs vs paired median −0.026 µs in one case).
  Report the off-state codegen delta separately (−0.042 ms in one case).
- Historical and same-period numbers must not be mixed (cross-service drift ~0.075 ms; a 54 µs
  "gain" never reproduced on the installed build; a −0.138 ms result was retracted because a probe
  was enabled on one side only).
- External CPU load moved the outside-decoder time 0.99–3.4 ms; pin/renice only your own processes.
- Whole-layer working set (44 MB) > L2 (~24–26 MB): "hot − NULL" of a full layer is not an L2 cost.

## 5. Library nondeterminism

Before chasing run-to-run output differences in custom kernels, freeze inputs and run library
GEMMs repeatedly: a oneDNN GPU matmul gave 31 distinct outputs in 32 runs; the primitive attribute
`deterministic` (PyTorch `torch.use_deterministic_algorithms(True)`) gave 1.

## 6. Mono supplement (2026-11-16)

Sources: session 4/6 FP8 mono, FP16/BF16, and a real TP2 Graph. These complement the TP4 INT4
methods above. Do not merge different working sets, versions, or clocks into one measurement.

- Match the cache working set to how it is consumed: multi-layer independent weights, fixed
  inputs/KV/routes/address. Keep the read-only cold stream and the hot probe separate. A larger
  bank, explicit prefetch, and slab allocation each need a full-layer net gain.
- Clock calibration for each rank and each round of the real kernel keeps its error and the
  span/event. Do not treat the root WG's return as global completion of the last WG. When preload
  crosses a boundary, merge the intervals; do not add phase maxima of different WGs.
- Partial write-back and cohort re-reads are logical implementation work; without a counter they
  cannot be called HBM bytes. A few SGs entering a branch does not equal occupancy. Keep a
  missing/invalid metric as unknown; do not fill in zero.
- An event span may include a host gap. An independent decoder Graph and front-end TPOT cannot be
  strictly subtracted to get CPU time. Measure input H2D and driver settings separately with an
  environment A/B/A on the same library and the same framework.
- A control with identical full machine code and static resources still showed a measured
  regression. Keep the raw values; do not call it noise before it is located. Fix thresholds,
  drift, and normalization rules before measuring. Do not widen the mask or rerun until it passes
  after a result fails.
- A candidate that changes the summation tree and passes the general tolerance, but changes
  routes/tokens, cannot be chosen as an "equivalent optimization" based on local time.
  Performance evidence is split into independent probe, normal layer L1, and milestone model E2E;
  none replaces another.

For the executable decision order, see
[mono optimization workflow](../../../kernel_specific_skills/sycl-persistent-decode-layer/references/mono-optimization-workflow.md).
For environment A/B/A and evidence of what was actually loaded, see
[mono host copy](../../../kernel_toolchain_skills/sycl-simt-build-and-integration/references/mono-host-copy-and-provenance.md).
