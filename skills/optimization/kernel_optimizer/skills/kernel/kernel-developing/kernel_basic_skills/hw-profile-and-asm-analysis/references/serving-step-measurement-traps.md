# Measuring kernels inside a serving step: event inflation, host-bound check, bench state

Lessons from a five-agent decode optimization of Qwen4-35B-A3B (UD-Q4_K_M, DFlash2 speculative decode, B70,
~476 kernels per verify round, no SYCL graph), 2026-12-22. Companion to
[`sycl-cold-measurement-traps.md`](sycl-cold-measurement-traps.md) (cold cache, NULL ablation, clocks) and
[`resident-kernel-timing-methods.md`](resident-kernel-timing-methods.md).

## 1. Per-kernel event timing in a full engine inflates small kernels

Turning on per-kernel profiling events in the engine (queue profiling + one event read per kernel, the kind of
switch an engine exposes as "event prof" / "trace kernels") changes the step itself:

- The round went from 15.7 ms to 18.4 ms with ~476 kernels: about **+5.7 us per kernel**.
- The added time is spread evenly per launch, so **small kernels are inflated the most**. Measured against
  standalone benches on the same card:

  | kernel | event-profiled in engine | standalone bench | effect on the analysis |
  |---|---|---|---|
  | MoE block (4 kernels, m=5) | ~55% of roofline | 72% | headroom overstated about 2x |
  | HC mix (one call) | 22 us | 15.3 us (back-to-back) | 1.8 ms/round looked like 1.24 |

- If the engine records only one timestamp that is meaningful (for example `end`), "per-kernel time" becomes
  `end[i] - end[i-1]`, which includes launch gaps and host work. Check: if `end - start` is a constant ~0.1 us for
  every kernel, the start stamp is not a device start.

**Rule:** use the event-profiled breakdown to rank kernels and count launches. Do not use it to size headroom or to
set a target. Re-measure every candidate in a standalone bench with real shapes (cold weights, real routing / expert
sets, interleaved with the baseline) before estimating the saving.

## 2. Is the host the bottleneck? Measure GPU idle, not host CPU

- **Engine thread CPU = 100% does not mean host-bound.** A thread that spins on a sync or polls the queue is also at
  100%.
- **DRM fdinfo engine cycles (`drm-cycles-ccs`) do not show idle.** In a calibration run with 80% host gaps they still
  read ~100% busy.
- **What works:**
  1. GPU idle per step = step wall time minus the sum of true kernel device times (from a short device-timing trace
     or from the standalone-bench times). In the case above: 15.94 ms round vs 14.4-14.7 ms device time, so
     **1.2-1.5 ms idle per round**.
  2. Host sensitivity: add a known host delay (or an env-guarded host profiler) and see how much the step grows.
     Here +2.1 ms of host work grew the round by only +0.39 ms, so ~18% of host time is on the critical path.
  3. Find the serial host segments between dependent GPU phases (here draft -> verify: embedding dequant on the host
     105 us, per-layer-embedding ids/prefetch 71 us, history sync + scratch 84 us = ~250-300 us per round).
- Count syncs per step (device-to-host copies). Here there were 2 per round. With an in-order queue the host only
  limits the GPU after each sync and in runs of very short kernels (a few us each).
- **Decision:** a per-step graph (SYCL graph per verify width) or a megakernel pays when GPU idle is a large share of
  the step. A cheap fusion test tells the same thing: fusing 9 launches into 2 in the drafter saved 25 us/layer in the
  bench but only 0.07 ms/round end to end, so that part was GPU-kernel bound, not launch bound.

## 3. Bench state and flag hygiene (fake 11% win, found and reverted)

A multi-variant bench selected variants and ablations through bit fields of one integer. One new variant bit
(`FL_RC = 128`) overlapped an ablation field (`abl = (av >> 6) & 63`), which turned on the ablation "router
work-groups skip the top-k tail". With it, the first kernel never wrote the expert list, and the later kernels ran on
the list left by the previous variant. The bench timed 93.7 us (-11%) for a variant whose output was wrong.

- **Keep variant flags and ablation flags in disjoint bit ranges**, and assert that no ablation is set in a timed
  production variant.
- **Check outputs on every timed iteration** (or at least the last one), not only on the first N records before the
  timing loop. State-dependent bugs (stale lists, counters not reset, tickets) only show up after other calls ran.
- **Run each variant alone as well as in the multi-variant sweep.** Different results between the two runs mean
  leftover state between calls.
- **Look out for runtime knobs that stay on.** A leftover runtime prefetch knob added 4-5 us to every form of one
  kernel and made every candidate look "no faster than baseline".
