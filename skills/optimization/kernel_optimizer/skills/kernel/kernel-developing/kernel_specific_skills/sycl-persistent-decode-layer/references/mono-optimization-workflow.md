# Mono optimization: find the gap first, then decide what to change

Applies to: one persistent SYCL kernel per layer, containing projections, attention, MoE and the
cross-card handoff.
Source: session 4 and session 6, 2026-11-13 to 16; TP1/TP2 experiments with FP8 weights, FP16/BF16
activations and the actual XPU Graph. The gain directions below apply only to the corresponding
baselines. Historical TP4 INT4 results are not used as evidence for this FP8 round. The original
models, paths and measurement data are not distributed with the skill.

## 1. First freeze the path you really need to optimize

Record M, TP, dtype, context, quantization layout, sampling options, Graph capture/replay, the
framework and native libraries actually loaded, and the process launch environment. Choose the
main goal by the user's current priority. Keep separate accounts for M1, M2–8 and MTP. Best for a
single row does not mean best for multiple rows, and there is no requirement to keep a separate
library for every dtype forever.

When comparing against the reference implementation, walk from the dispatcher to the actual
template, then look at the helpers. Use the table below and mark each item separately as
"has code / currently hit / math passes / full ISA passes / L1 beneficial / E2E beneficial". Do not
merge them into one "applied".

| Comparison item | Question to answer |
|---|---|
| B1 vs batched branch | Does B1 actually use GEMV or DPAS? A batched helper cannot stand in for B1 |
| norm/QKV | Are FP8 decode, K partial, WG work split and rounding the same? |
| attention/O | On which side of signal/wait are Q-first, the old-KV scan, GKV and the O prefetch? |
| router/shared/MoE | Are prefetch depth, TopK, where routing is applied and per-expert rounding consistent? |
| Handoff | What are the actual writer, release/acquire, payload/tag and the tail completion condition? |
| Framework | Do input H2D, sampler, metadata and driver config also go through the same path? |

The session 4 counter-example: "the structure has already been ported", yet the B1 dispatch, the
cross-phase prefetch timing and rounding differences remained. Session 6 then found a missed copy
config in the framework. So phase-by-phase code similarity does not prove performance equivalence.

## 2. First build a phase table on a consistent basis

Calibrate the device clock separately for each rank. Keep the fit residual, the intercept and the
span/event comparison. The instrumented build is for locating; the normal build is for selection.
Record at least: norm+QKV, attention+O prefetch, merge+late-phase prefetch, AR1,
norm/router/shared, gate-up/down, AR2, and the time outside the decoder.

For each row, write the measurement, the bytes/FLOPs reference of that model itself, the absolute
gap and the implementation's extra work. Prioritize intervals that explain large blocks of time.
Do not sort only by time share or by lowest percentage. When a prefetch crosses a boundary,
compare the merged interval. If the reference/measured ratio of a small O-projection interval
exceeds 100%, the load cost of that compute may be booked in the previous phase. After the kernel
tail changes from a global handoff to a root-WG return, the old and new tail clocks no longer
represent the same completion event.

Normalize the reference model by its own operator sizes and semantics too. Full attention/GDN,
TopK, TP, quantization and rounding differ, so absolute layer latency cannot be used to decide
which implementation wins. In session 6, the reference's attention front phase itself was also far
below 70%; "every phase should reach 70%" is not a valid target.

For the roofline definition and denominator management, see [roofline-and-accounting.md](roofline-and-accounting.md).

## 3. Choose the next structural optimization by evidence

| Observation | Next step |
|---|---|
| A few WGs arrive late in QKV | List each WG's tiles, K partials and last completion time; balance the work first |
| A lane's consecutive logical tiles actually span a large stride | Compare the physical layout, the final load message and the cost of a one-time pack |
| Few valid jobs for short-context attention | Check chunk/cohort assignment, KV reuse and partial/merge; keep the original reduction order |
| send→wait is long and late-phase compute is idle | Find an independent prefetch window, then check the actual overlap in the final ISA |
| AR/handoff is expensive | Separate producer, payload receive, acquire and tail join; keep the full memory ordering |
| The kernel is clearly faster but the TPOT gain is small | Check input copies, metadata, lm_head, sampler, scheduling and the launch environment |

For the specific mechanisms see [fp8-dataflow-and-layout.md](fp8-dataflow-and-layout.md); for sync
and math constraints see [mono-correctness-contract.md](mono-correctness-contract.md). Close the
large gaps first, then do small sweeps. Do not keep changing prefetch constants on the same
baseline that has already failed.

## 4. L0 → L1 → milestone E2E

- **L0**: independent math reference, layout/precision contract, real IPC, changed-input Graph,
  and the full kernel ISA where needed. Wrong results cannot be timed for selection.
- **L1**: normal full-layer Graph A/B/A with the same frozen inputs, KV, routes and addresses.
  Make the multi-layer weight stream exceed the effective cache capacity. Cover the target
  dtype/context and the directly affected control shapes. An independent projection probe can
  explain the cause, but cannot replace the full layer. Declare the gain and drift thresholds in
  advance; the 3% used historically is not a fixed standard for every task. Save all raw rounds;
  do not repeat until it passes based on the results.
- **Milestone**: after beneficial items accumulate, run a direct cumulative A/B/A of the normal
  model, accuracy, the actual JIT ISA and state validation. Do not reload the whole model for every
  small change. State the incremental baseline explicitly. At the end, measure start to end
  directly; do not add percentages from different rounds.

Test completeness is not a performance gain. L1 beneficial is not E2E beneficial. Checkpoint-free
CI does not replace local whole-model validation. Report a pass only for the version, shapes and
launch config that were actually executed.

## 5. Leave records that can change the next decision

For each candidate, record the base, the change, the numerical contract, the actual codegen, the
normal-layer result, the E2E status and the rejection reason. Record separately: numerical
failure, control-code gate failure, not timed, and no performance gain. After a change of
layout, compiler, working set or dispatch, old failures count only as conditional evidence. "Best"
always means best among the validated configurations.

For the index of this round's evidence and corrections to old lessons, see [mono-evidence-and-corrections.md](mono-evidence-and-corrections.md).
