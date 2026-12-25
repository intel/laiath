# Branch 0 — Is the failure signal itself real? (signal / test / criterion / driver / env)

**Status: seeded from the decision-tree audit** (a local-only decision-tree audit,
fix #3 and section 5). The audit found that most past debug dispatches were not engine bugs but a defect in the
gate itself; the tree had no first fork for them. Walk this branch BEFORE Branches A-M. If one subclass matches, fix
the gate (or the environment) and re-run ONLY that case; if none matches, continue with the engine branches.

## Symptom
Any harness FAIL / INCONCLUSIVE / non-zero exit code / "pass criterion not met" / driver error line, before you
have looked at the raw artifact. A gate, a test, a driver and a pass regex are code and can be wrong
(`debug.md` Step 1: "is the failure signal itself trustworthy?").

## Subclasses, cheapest-first (checklist; every item cites the audit)

1. **`signal`** — the failure is a crash, abort or device-lost death text, so there is a real process death to
   explain (not a gate mistake). Read the raw exit code and the last 50 log lines first. Then route: C++ abort at
   exit -> [Branch L](branch-l-shutdown-race-cleanup.md); GPU crash / TDR / DEVICE_LOST ->
   [Branch J](branch-j-tdr-gpu-crash.md); process alive and silent -> [Branch H](branch-h-hang-timeout.md). A
   `CAPTURE kind=... dir=...` line in the log is evidence already collected for you: read it first.
2. **`test`** — a Rust test assertion or a compile error, not a runtime defect. Helper overflow in a test helper
   (audit section 5: 3tier -5); an idle assertion made too early, before the server settled (newtest2 -10).
   Read the assertion's own arithmetic before reading the engine.
3. **`criterion`** — the pass text / evidence regex / threshold does not inspect what the case claims. Check:
   - evidence regex too strict or matching the wrong line (audit: without_gguf :765, 3tier -1);
   - `expect` text calibrated on another tokenizer (audit: without_gguf :1217);
   - `max_tokens + 1` off-by-one in the budget (audit: without_gguf resolve_session:1125, newtest2 -2).
   A criterion is never edited by you: report `TESTSET-WRONG <id>` with the file:line (`debug.md` rules).
4. **`driver`** — the scenario driver, the runner time cap, or the fixture / at-base build is wrong. Stimulus too
   weak to trigger the thing it tests (audit: newtest2 -13); the case ran under a runner time cap shorter than
   the scenario; the fixture or the at-base baseline differs from HEAD in a way the case does not expect. A
   canary / minimal probe settles this in seconds ([Branch I](branch-i-startup-unhealthy-directions.md) item 0).
5. **`env`** — container env, missing tool, another tenant using the GPU, wrong model path. Check
   `preflight` (`proc_snapshot.py preflight`), `xpu-smi` busy state, the model path, `LAIATH_*`
   exports of the wrapper prefix. `INCONCLUSIVE(target-down)` / `INFRA` lines are this class and are not an
   engine failure.

## Hardened validation-signal sub-forks VS1-VS7 (task 10-20 smoe-cpu-expert-impl, issue #1659)
14 of the 17 `debug` runs in that task were failures of the validation layer, not of inference (no wrong
text, no divergence, no crash). Each item cites its debug-graph / run log in the local-only
task dir of that run. Match the phenomenon here before the generic subclass list
above; the `Subclass` column is what goes into the graph `branch` field (`N/A: branch-0/<subclass>`).
None of the first actions needs a GPU re-run first, except VS7, whose first action is a bound A/B or env A/B: a
re-run with one changed variable, not a same-code re-run. None is a re-run of the same case on the same code
(a second same-code FAIL is final).

| Sub-fork | Subclass | Phenomenon | Fixed first action | Usual decision |
|---|---|---|---|---|
| VS1 guard / host precondition | env | Guard refuses boot (order-10 free blocks short with memory free); heavy rungs fail `host_budget` / table off because a precondition the reference data had (raised TTM limit) is not established | Read the guard line and the box state (`/proc/buddyinfo`, page-frame scan, TTM limit, swap). Check what the reference data was measured under | Environment finding: fix the box (see [Branch I](branch-i-startup-unhealthy-directions.md) item 1). A precondition the driver or plan never sets: `NEXT: plan <case> — <precondition>` |
| VS2 caller env | env | Exit 127 / 0xc0000135 on a local run; the same build passes elsewhere | A/B the **same binary** with and without the documented PATH, using the raw exe, not a recorded run (a recorded second FAIL on the same code is final) | Environment finding, not TESTSET-WRONG; report a missing local probe item |
| VS3 tier / order cycle | criterion | A tier0 case can never pass: its producer WP runs after tier0 and needs numbers from tier1/tier2 cases that need tier0 | Read the plan's WP order and the case's `tier` / `after:`; check the signal is right (the artifact really is missing) | `NEXT: plan <case> — move to the later tier + after:`; pass/run unchanged |
| VS4 judge / threshold / constant | criterion | A calibrated constant or rule fails while the engine matches its prototype; a text floor fails a coherent reply; a judge turns an unjudgeable reference into FAIL; a set-match gate flips PASS/FAIL on the same code | Recompute from logs already on disk. Read the reply in full and match it by sha to an earlier run. Compare operating points (experts per call, resident vs offloaded reference). Estimate the false-fail rate on clean feature-ON output; no natural cutoff at the threshold means a miscalibrated rule | `TESTSET-WRONG <id> <spec file:line>` with the evidence; rule already changed once: `NEXT: ask-user` (headless: auto-decide) |
| VS5 measurement statistic | criterion | MTP perf null spread above the cap while the AR spread is tiny; a point with no statistic that separates the legs | Per-request decode time and verify rounds from the engine's events; compare AR vs MTP spread to rule out box noise | Judge MTP per verify round; if no statistic separates, stop and report the spurious-INCONCLUSIVE rate |
| VS6 handshake / evidence format | driver | Driver prints PASS but the case is INCONCLUSIVE; a file heartbeat is read before the grant; a stderr line lands inside `test X ... ok` | `validation_status.py replay <task> <id> --output <log>` runs the tool's own matcher offline. For a handshake, compare the daemon event log and the answer file with what the driver read | Fix the driver wait (nonce) or `TESTSET-WRONG` for a pattern. Sweep every sibling pattern or case with the same exposure (`\d+` against a median, other stderr interleaving) |
| VS7 deadline / watchdog / latch bound | criterion+env | A counter of misses, latches or kills is non-zero while the work still completes (no wrong output, no crash) | Read the bound's source (the plan's constant row: a liveness bound or a latency budget, with its source) and the run's environment against the reference's (every failed environment RA of the task, helper scope). If the bound is unsourced or a failed environment RA covers the run, run a bound A/B and an env A/B (one changed variable each) before any mechanism instrumentation | An unsourced bound that is the root cause: `NEXT: plan <id> — UNSOURCED-BOUND <plan file:line>`. An environment difference: environment finding, fix the box or the precondition (VS1) |
| VS8 error label at a boundary | signal | HTTP 503 `server_overloaded` / "KV/GDN pool exhausted" on every request while the pool is mostly free | Read the server log `[LAIATH] run_prefill_chunk FATAL` line: `kind=other` or an `err=` that is not a pool error, or `FA=<free>/<total>` near total, means the label is wrong and the cause is the `err=` text; the cause is in the non-stream 503 body (`server could not serve the request: prefill failed: ...`) or, on a stream, the `server_overloaded` warning value (`prefill failed: ...`) | The cause is the `err=` text, not pool sizing: debug that error. Incident: S2Q V05h, debug-graph-11 (chunk start 16 not a multiple of 64, FA=135/136 free) |

Rules that hold in every VS sub-fork:
- Testset discipline in `debug.md` still applies: never edit `pass`, `expect`,
  knobs; a rule changed once goes to `ask-user`; a replacement rule is checked
  against run logs on disk, never new variance runs.
- Greedy (temperature 0) decode under offload is **not** run-to-run
  deterministic (V34: 8 of 8 CPU-off replies differed). An exact-match
  reference is invalid; judge by logprob shift or a calibrated set.
- A constant copied from a prototype is only valid at the prototype's
  operating point (V23: 40 µs at 7 experts per call vs about 2 in the engine).
- Offline repro first: call the driver's own judge/matcher function with
  synthetic or logged inputs (V34 `probe.py`, V33 `replay`) before any GPU run.

Not a validation-signal case: Any run that shows wrong output, a crash or a throughput drop in the product: use A-M. A non-zero deadline / watchdog / latch counter on work that completed walks VS7 first, before A-M. If a case FAIL turns out to hide such a symptom, say so and switch (V21: a missing init line was a product bug beside a TESTSET-WRONG text floor).

## Rule
For any subclass match: patch the gate / environment and re-run only that case (or its canary). Do not open an
engine branch while a subclass 1-5 explanation is still unrefuted by the raw artifact.

## Delegates
- `debug.md` Step 1 (trust the failure signal) and Step 3.5 (canary re-run).
- `skills/debug/live_capture/SKILL.md` for `preflight` and the `CAPTURE` lines.
- [Branch I](branch-i-startup-unhealthy-directions.md) item 0 for config/driver startup bugs.
