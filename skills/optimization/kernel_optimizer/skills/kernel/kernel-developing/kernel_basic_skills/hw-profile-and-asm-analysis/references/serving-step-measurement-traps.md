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

## 4. Speculative decode: what an e2e A/B number means (2026-12-23, same model, B70)

Round 2 of the same work (31K prompt, DFlash2 adaptive, 1024 new tokens, 2nd request of a cold server):

- **A numerics change moves the acceptance length by luck.** Any change that is not bitwise (another summation
  order, a sparse attention, a DPAS form) can flip a near-tie token; the new continuation then has its own
  acceptance. Same build pair on 5 prompts of ~31K tokens: acceptance +1.2 / +7.8 / -2.6 / +0.6 / -2.7%, decode
  -0.4 / +7.3 / -1.6 / -0.3 / -1.9%, at equal ms per round. One prompt can show a 3% "regression" or a 7% "gain"
  that is neither. Judge on ms per round at a fixed width plus several prompts; keep a bitwise change's text md5
  identical as its proof.
- **The adaptive width controller makes the baseline bimodal.** The base build's first run after the card had been
  idle chose width 4 (262.7 tok/s, acceptance 3.60) instead of width 5 (292-294 tok/s, 4.26), with the same text:
  its policy prices widths from measured round times, and a cold first run makes wide rounds look expensive. Report
  the mode (width histogram) with every number and compare like with like.
- **Size policy headroom with forced widths** before tuning kernels: forced widths 7 / 8 gave 366 tok/s where the
  adaptive policy held width 5 at 315; a new rate-based policy then reached 371.6 without any kernel change.
- **Some prompts are not deterministic run to run on any build** (the 16K sweep prompt: 3 different texts in 3 cold
  runs of the base). Use >= 5 runs there or drop the point.
- **Two cards of one box measured at the same time slowed one run ~20%** (17.98 vs 14.87 ms per round). Serialize
  A/B runs across cards of one host.
- **A streaming client's TTFT is not the prefill time when the engine returns the whole generation at once**: the
  bench TTFT was prefill + all 1024 decode tokens (6,506 ms = 3,655 prefill + ~2,750 decode). Use the engine's
  prefill time.

## 5. Bisecting a crash or regression on a multi-turn e2e case

A device-lost crash appeared on one case of a 200-case multi-turn tool-call benchmark, at the case's 4th request.
A knob bisect on the whole case "cleared" four knobs, but each of those knobs changes numerics: with it off, turns
1-3 produced different text, so the crashing 4th request was never sent. Only the bitwise knobs kept the trajectory
and gave valid answers.

- Capture the exact requests (a logging proxy in front of the server), replay the failing request **alone** on a
  fresh server, and bisect on that replay. Here every arm crashed, including the base build: the bug was older
  than the change under test.
- Then find the kernel that never completes (per-kernel trace + sync after each launch) and test a model of the
  trigger (here: the prefill length m, crash at page-exact scratch sizes; predicted m values crashed, others did
  not, independent of the prompt text). Case and fix:
  `kernel_specific_skills/moe-kernels/moe-prefill-gguf-grouped/references/long-prompt-round-2.md` §4.
- Count a case whose server failed mid-shard as the build's real result in the score, but rerun it after a fix only
  when the fix changes no math; record which.
