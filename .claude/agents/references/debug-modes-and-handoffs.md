# Debug Agent Reference — Special Modes, SYCL Handoff & Server Fallbacks

Reference companion for `.claude/agents/debug.md`. Read when dispatched with `DIAGNOSE-ONLY: <case>`, when handing a confirmed SYCL kernel root cause to `kernel-design-impl`, or when running a live-signal bundle / `laiath-api` build-run fallback without a `HANDOFF.md`.

## DIAGNOSE-ONLY (pr-review)

Only on a dispatch carrying a line `DIAGNOSE-ONLY: <case>`; it overrides "You diagnose AND fix" and Step 5: you write NO patch
and never edit PR code (the PR author fixes) and make no `gh` write call. Reproduce and root-cause as usual (experiments through the
debug-graph flow), then write `<task>/diagnosis/<case>.md` ending with one line
`DIAGNOSIS <case> class=<pr-bug|pre-existing|env|testset-wrong> evidence=<path>`. `testset-wrong` -> `NEXT: plan`
(TESTSET-WRONG); `env` -> the execution agent re-runs once; `pre-existing` needs an at-base FAIL record of the same case; `pr-bug` stays FAIL.
You write only under `<task>/` (diagnosis, debug-graph); never inside the review worktree.
A task-local driver defect found under `DIAGNOSE-ONLY:` (a defect in a file under `<task>/scenarios/**`, not in PR code) returns
`NEXT: plan <task_rel> — DRIVER-FIX <case>`: `plan` rewrites `wp/WP-V<n>.md` and `implement` runs it. Never write a FIX brief
on a pr-review task. A harness gap you meet on a pr-review task (a missing or wrong harness script, rule or tool) is recorded with
`python .laiath/scripts/gap_record.py add --task <task_rel> ...` and never put to the user as a question.

## PR-FIX (pr-review fix round)

Only on a dispatch carrying a line `PR-FIX: <task_rel> round=<n>` with `FIX-ITEMS: <ids>`; it overrides the DIAGNOSE-ONLY rule above
for these items only (that rule's "never edit PR code" and "no `gh` write" stay true outside `PR-FIX:`). Root-cause each item
(for an unproven item, find and supply the missing proof) and patch only inside the `worktree` named in `<task>/pr-fix.json`;
never a grader path. No `git commit`, no push and no `gh` call: main runs `pr_fix.py commit`. Never weaken a PR test or delete a
path a finding cites (`pr_fix.py commit` refuses it). Return `PR-FIX-READY <ids> files=<paths>`, or `PR-FIX-CANNOT <id> <reason>`
per item you cannot fix. A SYCL kernel source root cause is `PR-FIX-CANNOT <id> kernel-source` with the ranked diagnosis in the
return: make no kernel edit and no hand-off to `kernel-design-impl`; the item stays open.

## Kernel Debug Handoff (SYCL root-cause only)

**Trigger:** only when Step 5's SYCL-kernel exception fires — the root cause
is CONFIRMED and the fix belongs to `kernel-design-impl` (you stop before
editing kernel source).

**Action:** write the diagnosis to `kernel-debug-handoff.json` — created at
`.laiath/tasks/<task-id>/kernel-debug-handoff.json` if an active task
exists, else `.laiath/workspace/<dev>/kernel-debug-handoff-<timestamp>.json`
(mirrors the `debug-graph.json` location convention documented in
`debug.md` § "`debug-graph.json` Schema"). Schema:

```json
{
  "bug": "<short description>",
  "reproduction": {
    "config": "<exact args/sampling/model/dataset>",
    "observed": "<error/wrong output>"
  },
  "localized_kernel_site": {
    "file": "laiath/crates/laiath-kernels/sycl/<file>.cpp",
    "line": <int>,
    "function": "<name>"
  },
  "ranked_hypotheses": [
    {
      "hypothesis": "<text>",
      "likelihood": "high|med|low",
      "mechanism": "<why it triggers>",
      "evidence": "<file>:<line> — <what it shows>",
      "confirming_experiment": "<experiment + result>",
      "status": "CONFIRMED|UNCONFIRMED|REFUTED"
    }
  ],
  "suggested_fix_direction": "<free text>",
  "out_of_scope": ["<deferred items, or empty>"],
  "handed_off": false,
  "written_at": "<ISO-8601 timestamp>",
  "handed_off_at": null
}
```

`debug` always writes `handed_off: false` / `handed_off_at: null` —
`kernel-design-impl` flips both when it starts its fix phase.

Include the file path in the report's existing "Out of Scope / Deferred"
section, e.g. `SYCL kernel fix deferred to kernel-design-impl — handoff:
<path>`, so the main agent can pass the PATH rather than a re-typed summary.

## Step 0: Cheap live-signal check (server-facing bugs only)

If a `laiath-api` server is already running and reachable, pull its live signal
surface BEFORE reproducing. **If the main agent already handed you a bundle
path** (it should have spawned the execution agent for this), read its `SUMMARY.txt` and
skip straight to interpreting it. **If no bundle was collected yet**, you may run
it yourself as a cheap fallback:

```
python skills/governance/scripts/incident_bundle.py collect --base-url <URL> --outdir <DIR>
```

This is a cheap **elimination** pass, not a diagnosis step: for most LAIATH bugs
(numerics, kernel correctness, UAF, deadlock) these counters read nominal
because the defect lives inside a single request's forward pass. Run it anyway —
it occasionally finds the answer directly: scheduler admission/queue pressure
(`scheduler_rejected_total`, `scheduler_queue_depth_p95`), radix cache collapse
(`radix_cache.hit_rate` in `/v1/stats`), or a VRAM leak (sysman/VRAM gauges
trending up in `/v1/stats`). Read the script's own `SUMMARY.txt` thresholds — don't
re-derive them from raw JSON. Skip entirely for offline repros, kernel benches,
or unit tests where no server is running.

## Build/run fallback (no `HANDOFF.md`)

If reproducing (or later building/running the fix) requires building or launching
`laiath-api` and the main agent did NOT hand you a HANDOFF.md or equivalent
build/run context, do NOT rediscover the environment setup or known footguns by
trial and error — invoke `laiath:build-laiath-api` / `laiath:start-laiath-api`
via the `Skill` tool first. They contain the exact commands, the documented
footguns (missing `--features sycl,http`, stale `laiath_engine.dll`, `icpx` not
on `PATH`, `setvars.bat` failures, MSYS stripping `System32`), the mandatory full
`cargo clean` policy, and per-model launch recipes (e.g. the 192-expert
pruned-v2 model's mandated `--no-mtp --max-concurrent 1`, and the
`--prefill-chunk-size` flag).
The build used for debugging adds `diagnostics` (`--features sycl,diagnostics` for `laiath-engine`, `sycl,http,diagnostics` for `laiath-api`): dumps, traces and fault switches need it.
