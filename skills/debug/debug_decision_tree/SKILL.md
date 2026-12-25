---
name: debug-decision-tree
description: "Symptom-routed debug decision tree for LAIATH model-enablement and serving bugs. Routes observed symptoms (validation FAIL/INCONCLUSIVE, AR/MTP divergence, nondeterministic async-copy races, throughput/latency regressions, hangs, startup failures, TDR/GPU crashes, shutdown aborts, chat-template renders) to the first suspect layer before opening code. Skip only for compile errors or already-pinned root causes."
---

# Debug Decision Tree — Let the Symptom Route the Suspect

> Codifies **AR-3** (issue #755) and
> **GAP-05 · Debug Method Selection** (Decision Handbook, issue
> #699).

## Trigger Keywords

Trigger immediately, BEFORE opening any component or proposing a fix, whenever debugging a correctness/quality/serving/validation symptom on LAIATH inference (Qwen / Gemma4 / any model enablement, AR / MTP / radix / KV / chunk-prefill / TurboQuant):
- Output-quality words: 'wrong output', 'garbage', 'gibberish', 'repetition', 'repeats', 'loops', 'incoherent', 'low accept rate', 'accept rate', 'MTP broken', 'diverges', 'divergence', 'cosine drop', 'cosine dip', 'logits differ', 'wrong token', 'quality bug', 'degeneration'.
- Position/length words: 'diverges late', 'late in the sequence', 'after N tokens', 'long context fails', 'specific token position', 'position N'.
- New-model-enablement words: 'new dtype', 'new quant combination', 'page fault', 'use-after-free', 'missing kernel', 'scalar fallback', 'not vectorized', 'inconsistent across requests', 'flaky', 'sometimes correct sometimes garbage', 'chunk boundary', 'prefill chunk', 'radix cache', 'prefix cache', 'cache hit', 'A/B kernel swap', 'kernel dispatch swap'.
- Async-copy/race words (Branch K): 'nondeterministic kernel', 'same input different output', 'kernel output varies', 'bit-identical input', 'race condition GPU', 'memcpy_async', 'copy engine', 'in-order queue', 'divergence rate differs by platform', 'worse on Linux', 'rare on Windows', 'accept length collapse', 'accept rate drops on one platform'.
- More phrasings: 'wrong output', 'garbled output', 'gibberish', 'repetition', 'infinite loop', 'incoherent', 'low acceptance rate', 'MTP is broken', 'divergence', 'drift', 'cosine drop', 'logits mismatch', 'long-context error', 'specific position', 'new quant type', 'dangling pointer', 'missing kernel', 'scalar fallback', 'inconsistent results', 'chunk boundary', 'prefix cache', 'radix cache'.
- Radix-miss words (Branch N): 'radix not hit', 'radix miss', 'low radix hit', 'no cache hit', 'cached_tokens 0', 'cached_tokens is zero', 'prefix reuse missing', 'hit rate low', 'm2_radix_hit false', 'GDN slot', 'gdn-snapshot-slots', 'pool-blocks', 'KV pool too small', 'prefill re-computes shared prefix', 'follower re-prefills'.
- Serving/orchestration words (Branches G/H/I, direction-only): 'throughput regression', 'latency regression', 'TPS dropped', 'server hangs', 'request never completes', 'no reply', 'won't start', 'server unhealthy', 'health check failing'.
- GPU crash / TDR words (Branch J, hand-off decision): 'TDR', 'driver watchdog', 'GPU crash', 'GPU hang', 'device lost', 'DEVICE_LOST', 'kernel crash dump', 'WATCHDOG dump', 'devcoredump', 'bugcheck', 'Faulted Address', 'Engine memory CAT error', 'Timedout job', 'xe page fault', 'GPU page fault'.
- Test / criterion / driver / env words (Branch 0, the FIRST fork, before any engine layer): 'FAIL', 'INCONCLUSIVE', 'exit code', 'pass criterion', 'driver', 'scenario driver', 'assertion failed', 'expect', 'regex did not match', 'timeout', 'target-down', 'runner', 'fixture', 'at-base', 'container', 'tool missing', 'validation case', 'driver prints PASS but case INCONCLUSIVE', 'guard refused', 'gate threshold', 'null spread', 'evidence pattern', 'exit 127', 'TESTSET-WRONG', 'flaky gate', 'same code PASS then FAIL', '503', 'server_overloaded', 'pool exhausted'.

Skip only if: (a) it is a build/compile error, or (b) the root cause is already pinned with evidence.

## The gap this closes

When a symptom appears during enablement, the harness tends to **open the most
visible component first** instead of letting the symptom pick the suspect — so
it fixes the wrong layer, the fix doesn't hold, and it loops, burning rounds.
**The symptom already tells you where to look.** A wrong first suspect means a
partial fix and another wasted loop.

This skill turns *"where do I look?"* into a **deterministic step**.

---

## The tree

**Branch 0 is the first fork** (below): decide whether the failure signal itself
is trustworthy and whether the defect is in the test, criterion, driver or
environment, before treating it as an engine bug. Then fork on the SHAPE of the
observed symptom and descend into the matching subtree. Branches G/H/I/J are direction- or hand-off-only
(sparser coverage, see their own sections; G and I each have one hardened item) — 0, A-F and K have a fully worked
subtree here, because those shapes have each accumulated a hardened,
file:line-backed incident to map a causal order this deep.

```
observed symptom
├─ a validation case / test FAILs or is INCONCLUSIVE, or the signal itself is suspect
│    └─ signal | test | criterion | driver | env — check these first          [Branch 0]
├─ output is wrong
│    ├─ AR good, MTP bad
│    │    └─ look at VERIFY (not draft) — MTP verify runs the same main-model
│    │       forward as AR, so divergence points at the verify path
│    └─ AR bad — WHERE does it diverge?
│         ├─ gradual, growing late in a long sequence
│         │    └─ suspect KV re-use / offset (not kernel math)              [Branch B]
│         ├─ step-function, exactly AT a chunk/resume/pass boundary
│         │    └─ suspect a DECOUPLED GATE / stale shadow-buffer handoff
│         │       (not gradual KV growth)                                   [Branch E]
│         └─ uniform from early positions
│              └─ suspect kernel math / op-level logic                     [Branch C]
├─ a specific kernel's output varies despite a hash-verified bit-identical input
│    └─ suspect the ASYNC COPY feeding it before the kernel itself           [Branch K]
├─ throughput/latency regressed — no crash, no wrong output (G is NOT H)
│    └─ candidate directions, not yet a hardened ruling                     [Branch G]
│       (a non-zero deadline / watchdog / latch counter or a deadline/join miss:
│        the paragraph "Branch G: deadline, watchdog or latch counter" below, first)
├─ process alive, request never completes / case timed out (hang; NOT G)
│    └─ use the captured stacks: spinning / blocked / gpu-wait              [Branch H]
├─ server won't start / unhealthy at launch
│    └─ items 0-1 hardened (#1490, order-10 guard), rest direction-only    [Branch I]
├─ GPU crash / Windows TDR / driver watchdog with a dump artifact
│    └─ Windows: gather_tdr_info + user-mode dump; Linux DEVICE_LOST
│       without TDR: devcoredump (proc_snapshot.py gpu); xe journal
│       `Faulted Address`: xe_gpu_fault (VA -> buffer/kernel/layer)          [Branch J]
├─ abort / crash during /shutdown or process exit
│    └─ cleanup race (sycl::free throwing through the FFI)                  [Branch L]
└─ garbled text from a chat template (rendered 'true' vs HF 'True')
     └─ compare the tokenizer/template render against HF                    [Branch M]
```

Also route here if the symptom isn't "wrong" but **inconsistent across
repeated identical requests** on a long-lived server (sometimes coherent,
sometimes garbage, latency differs between attempts) — see **Branch F**
before assuming kernel/model nondeterminism.

Also route here if a specific GPU kernel appears to produce **different
output from a hash-verified bit-identical input** (not just "the final answer
varies" — the actual buffers feeding one kernel call hash the same across
runs, yet its output differs) — see **Branch K** before concluding the kernel
itself is nondeterministic. This is easy to conflate with Branch F's
"inconsistent across requests" framing but the suspect is different: Branch F
is about cache/session state across requests; Branch K is about async-copy
ordering feeding a single kernel call within one request.

**Deterministic drift from a recorded baseline** (greedy output is the same on
every run and under per-kernel host sync, yet differs from a baseline taken
at an older commit; not Branch K): first read the logit margin at the first
diverging token (a near-tie flip vs a real defect), then bisect the commit range
with fresh builds and check kernel changes that alter reduction / fold order or
FMA contraction. Incident: S2Q V25, a matvec ncols==64 path summed 64 FMAs in
column order instead of the old tree fold and flipped one near-tie token
(debug-graph-14 exp-v25-nc64-ab). Whether a last-bit change may stand is the
case's spec, not the debugger's call.

**A/B and bisect arm validity.** An arm counts only with proof its binary was
built from that arm's tree: `Compiling` lines for every changed crate, a binary
hash / mtime that differs from the previous arm, or a per-arm target dir. A
shared `CARGO_TARGET_DIR` printing `Finished` in under a second with no
`Compiling` line ran the previous arm's engine (S2Q V25: two bisect arms and one
A/B arm invalid this way, debug-graph-14 exp-v25-h2d-ab).

Then, before declaring **any** root cause: **read the complete reference
implementation first** — stopping at the first difference yields a partial fix
and another wasted loop. That full-reference-first discipline is itself
[Branch D](branches/branch-d-read-complete-reference.md).

---

## Branch 0 — first fork: signal, test, criterion, driver or env

Before any engine layer, ask the first question: **is the failure signal itself
trustworthy?** (a gate/test/assertion is code and can be wrong). Verify the symptom
against raw ground truth, then pick exactly one subclass and read
[branches/branch-0-signal-test-env.md](branches/branch-0-signal-test-env.md):

| Subclass | Meaning |
|---|---|
| signal | crash, abort, TDR / device-lost death text; is the signal real |
| test | Rust test assertion, compile error |
| criterion | evidence or pass-text mismatch, threshold, regex |
| driver | scenario driver bug, runner time cap, fixture / at-base |
| env | container env, missing tool, other tenant / GPU busy, model path |

The same file carries the hardened validation-signal sub-forks VS1-VS6 (guard / host
precondition, caller env, tier / order cycle, judge / threshold / constant, measurement
statistic, handshake / evidence format; task 10-20, #1659), each with a fixed first action.

Record it in the debug graph `branch` field as `N/A: branch-0/<subclass>`. If none
of the five fits, the defect is in the engine: continue with the symptom tree.

---

## Live capture: when to attach and when NOT to

Live capture (`skills/debug/live_capture/SKILL.md`, `proc_snapshot.py`) gives
all-thread stacks of a process we started: use it for Branch H (hang/timeout:
split threads into `spinning`, `blocked`, `gpu-wait`) and Branch J / DEVICE_LOST.
The harness already captures before it kills a hung or device-lost case: look
for the `CAPTURE` line and its `summary.json`. A deadline or join miss that was
handled (the process kept running) leaves the engine's `CAPTURE kind=moment` dump
instead: see the paragraph "Branch G: deadline, watchdog or latch counter" below.

**Linux xe page fault** (Branch J): when `journalctl -k` shows `Faulted Address` / `Engine memory CAT error`, read `skills/debug/xe_gpu_fault/SKILL.md` and run `xe_fault.py` (fault VA -> buffer, kernel, layer; no root).

**Linux DEVICE_LOST without a TDR** (Branch J): run
`proc_snapshot.py gpu --since <epoch>` (xe devcoredump: readable by root, one dump
at a time, first wins, 60 min expiry; collect promptly) and check the fdinfo
`drm-cycles-*` counters for growth. A never-ending SYCL kernel produces NO
devcoredump (xe LR queues have timeout 0): growing `drm-cycles-*` plus a host
stack in `queueFinish` / wait is the GPU-spin signature.

### When NOT to attach

Do not attach a debugger or capture stacks when:
- **Timing races**: never attach on the race path (attaching changes the timing and
  hides or moves the race); use logs, counters and the race-specific branch (F, K)
  there. A capture triggered after the event fired (any signal: a `TIMEOUT` or
  `TIMEOUT-SIGNAL` line, a `[laiath] DEADLINE-MISS`, a stated failure) does not perturb
  the race before it and is allowed: it is one shot, detaches after the snapshot, and
  the windows after the attach count as neither repro nor non-repro.
- **External host processes**: only attach to processes we started; never attach
  to another tenant's or a system process on a shared box.
- **Criterion or numerics failures**: a wrong threshold, regex or tolerance, or
  numeric divergence, has no stack to show; use Branch 0 (criterion) or A-E.

Never generate repeated crashes on a shared box (the core store evicts other
runs' cores), and never kill an attaching debugger.

### Choosing a method: did the code reach this point

Moved to references/branch-rulings.md: the cheapest-first order of existing logs or counters, a log line + rebuild, and `proc_snapshot.py probe` for answering "did the code reach this point".

**Branch G: deadline, watchdog or latch counter.** A non-zero deadline, watchdog or latch counter (a bounded wait that expired, or a one-way switch that latched off) is not a throughput / latency direction yet: it first walks `Branch 0 VS7` (the bound's source, env vs reference, bound A/B, env A/B), before the moment dump read and before any throughput / latency direction. A deadline or join miss is not a capture-first gate trigger (that gate keys on the run's machine lines `TIMEOUT`, `TIMEOUT-SIGNAL` and `STUCK`, never on prose such as "join timeout"): after VS7, first read that run's `CAPTURE kind=moment` dump (`moment-<n>.txt` under the capture dir's `moment/`, the `[laiath] DEADLINE-MISS` / `[laiath] MOMENT` block in the server log: every thread's state at the moment of the miss) or its stated `reason=` (`engine-failed:<site>:<token>`, `truncated:<site>`, `no-dump-after-signal:<site>`, `no-server-log-declared`, `server-log-unreadable:<path>`). Attaching at the failure-handling point afterwards (`proc_snapshot.py probe --bt-all`, live_capture SKILL) is optional; a LOC the debugger rejects (`bad-location`) or zero hits reads as "LOC not resolvable", never as "no miss". A hang that never returns stays Branch H.

---

## Branch rulings (issue → decision → why)

Each branch's full ruling (symptom, decision, why, check-order) lives in its own file under
`branches/` — **load only the one the tree routes you to**, not all of them, to keep this
skill's context footprint small. The routing table (one-line summaries + relative
paths) is the single list of branches:


<!-- ROUTING-TABLE:BEGIN -->
| Branch | Symptom | Load |
|---|---|---|
| 0 | First fork: a validation case FAIL/INCONCLUSIVE, bad exit code or suspect signal; is it signal, test, criterion, driver or env | branches/branch-0-signal-test-env.md |
| A | AR good, MTP bad | branches/branch-a-ar-good-mtp-bad.md |
| B | AR bad, diverges only late in a long sequence | branches/branch-b-late-divergence-kv.md |
| C | AR bad, diverges uniformly from early positions | branches/branch-c-uniform-divergence-kernel-math.md |
| D | Before declaring any root cause | branches/branch-d-read-complete-reference.md |
| E | Divergence is a step function exactly at a chunk/resume/pass boundary | branches/branch-e-step-function-decoupled-gate.md |
| F | Same request repeated on a warm server gives inconsistent results | branches/branch-f-inconsistent-repeated-requests-radix.md |
| G | Throughput/latency regressed, no crash, no wrong output (not a hang) | branches/branch-g-perf-regression-directions.md |
| H | Hang / timeout: process alive, request never completes (use captured stacks) | branches/branch-h-hang-timeout.md |
| I | Server won't start / `/health` never turns green | branches/branch-i-startup-unhealthy-directions.md |
| J | GPU-side crash, Windows TDR / driver watchdog dump, or Linux DEVICE_LOST without TDR (devcoredump, `proc_snapshot.py gpu`) | branches/branch-j-tdr-gpu-crash.md |
| K | A GPU kernel's output varies across runs despite a hash-verified bit-identical input | branches/branch-k-async-copy-ordering-race.md |
| L | Abort/crash at `/shutdown` or exit: cleanup race, `sycl::free` throwing through the FFI | branches/branch-l-shutdown-race-cleanup.md |
| M | Wrong chat-template render (`true` vs HF `True`) | branches/branch-m-chat-template-render.md |
| N | Radix / prefix cache NOT hit or low hit in an e2e case (cached_tokens 0, `m2_radix_matched_tokens` low): GDN slots, chunk size, KV pool, launch-argument mismatch | branches/branch-n-radix-miss-config.md |
| dtype | New model / new dtype-combination enablement bugs | branches/new-model-dtype-enablement.md |
<!-- ROUTING-TABLE:END -->

---

## Directions, Adjacent Rulings & Application Checklist

See [references/directions-and-related-skills.md](references/directions-and-related-skills.md) for direction-only status notes (Branches G/H/I), adjacent GAP-05 rulings ([branches/adjacent-rulings.md](branches/adjacent-rulings.md), [branches/new-model-dtype-enablement.md](branches/new-model-dtype-enablement.md)), the 6-step application checklist, and related skills.
