---
type: design
---
# Repo-wide ULT at the result gate

Skipped by default (`repo_ult.REPO_ULT_SKIPPED = True`, decided 2026-12-18): finish needs no repo-ult record, `summary.gate_clear`, `check_verdict.py` and `check-gate-enforcer.py` do not read it, and main dispatches no `REPO-ULT:` execution agent (rule: docs/harness/executor-vs-runner.md). The `repo-ult` subcommand, its record, `summary.repo_ult` and pr-review still work (by hand). Setting the constant to False restores everything below.

Status: normative for the harness flow. Source design: the repo-wide ULT at the result gate design review.

Before finish a task whose diff touches a repo-ult input (`laiath/**`, `workloads/**`, `docs/**`, `tools/**`, md included, except that a `docs/` md is an input only when a file under `laiath/` names its basename: the T1 lib tests read md under `laiath/` and files under `docs/` and `tools/`; `REPO_ULT_INPUTS` in `repo_ult.py`) must have a green HEAD-keyed record of the
repo-wide registry set: every crate's unit tests (T1) and, when the diff touches a Kernel ULT input (`laiath/**` non-md or `workloads/test_markers.yaml`), the sycl Kernel ULT on the GPU.
The record is an input of `summary.gate_clear` when repo-ult is not skipped (`repo_ult.REPO_ULT_SKIPPED`).
Nothing else runs this set: tier0/tier1/tier2 sweeps, the Build+ULT stage, the loop Build+ULT and fix-verify never do.

## Run

- Command: `python .laiath/scripts/validation_status.py repo-ult <task> [--partial | --show-base | --at-base] [--detach] [--max S]`
  (module `.laiath/scripts/repo_ult.py`; the stages are the in-repo `.laiath/scripts/repo_ult_stages_local.py`). It inherits `--detach` / `wait` and the
  single-job guard of `validation_status.py`.
- `--at-base` (pr-review baseline, `docs/harness/pr-review-pipeline.md`): one `full` run at the base (a pr-review task: the intake
  `merge_base`; else `resolve_base`) in the worktree `baseline_worktree.py <task> --base <sha>` builds, recorded with `at_base: true` and
  `head` = the base sha; no gate-ready or exempt shortcut. It prints `REPO-ULT-AT-BASE <outcome> base=<12> record=<path>`; an earlier at-base
  `green`/`exempt`/`fail` record of the same base tree prints `REPO-ULT-FRESH <outcome> head=<12> at_base=1` instead. At-base records never
  feed the HEAD gate.
- On a pr-review task the head run measures the pinned review worktree from `pr-intake.json` (not the main checkout), skips the
  gate-ready precondition (`REPO-ULT-GATE skipped=pr-review`) and the exempt shortcut (`REPO-ULT-EXEMPT skipped=pr-review`), and the bats
  get the pr-review scrubbed child env (`child_env.for_task`).
- Lite: an FL / DL testset (`task_types.lite_kind`, `summary.lite`) needs no repo-ult record, in interactive and headless runs alike: `summary.gate_clear`, `check_verdict.py` and `check-gate-enforcer.py` skip it (`.laiath/workflow.md` Lite Tasks).
- When not skipped: main never runs it. Once `summary.gate_ready` is true at HEAD main dispatches ONE execution agent (`executor`, since a full run is well above the executor threshold) with a line `REPO-ULT: <task>`; it runs
  `repo-ult <task> --detach` and `wait` until `WAIT-DONE`, and reports the `REPO-ULT` lines raw.
- What runs (`repo_ult_stages_local.py`): T1 runs the `rust/*` unit crates of the case catalog `workloads/tests_catalog.csv` through `per_test_run.py`
  (`cargo` over those crates, `--lib`). Kernel ULT, even if T1 failed, runs the `*_ult.rs` / `*_test.rs` targets of `laiath-kernels` with `--features sycl`
  and `-- --test-threads=1` (the GPU tests share one process-global SYCL runtime) on a GPU box (with a remote `LAIATH_GPU_EXEC`, on that box: section "Remote GPU"). A stage that cannot run is `not-run` with reason `no-gpu`, `toolchain-absent:<tool>` (`cargo`, `icpx`) or `catalog-empty`: outcome `not_green`, exit 5,
  never green; a remote `kult` stage lost to ssh is `infra-interrupted`, also `not_green`. The oneAPI environment comes from the caller's shell (local route) or from `setvars` sourced in the remote login shell (remote route); the per-run selection overrides are removed from the stage environment.
  Outside pr-review the stages get no `NoDefaultCurrentDirectoryInExePath` (it stops oneAPI `setvars.bat` from putting ocloc on PATH).
  Quarantine and registry selection are extras an external caller may add on its side, so these stages report no quarantined tests and print no `REPO-ULT-QUARANTINED` line.
- Stage module contract: `repo_ult_stages_local` provides `run_stages(ws, logs_dir, log_cb, *, base_env, pr_review, kult_exempt, gpu_probe, kult_boxes=None)`,
  `partial_cmds(stage, failed_tests, ws)`, `child_note` and `CHILD_NOTE`, and `IMPL` (`in-repo/1`), which `run_stages` returns as `impl`.
- The run needs a clean `laiath/` + `workloads/` (untracked files count) and re-checks HEAD and cleanliness after it.
- Output lines: one `REPO-ULT-STAGE <t1|kult> ...` per stage, `REPO-ULT-QUARANTINED` per quarantined test, `REPO-ULT-FAILED` per failed test,
  and a final `REPO-ULT <outcome> head=<12> kind=<full|exempt> gpu=<yes|no|n/a> reason=<r> record=<path>`. Exit 0 green or exempt, 1 fail,
  5 not green, 6 refused (no record).

## Record

One JSON line per run, appended to `<task>/repo-ult-runs.jsonl` (schema `laiath.repo-ult/v1`). Fields:

| field | meaning |
|---|---|
| `head` | the 40-hex HEAD read before the run; the record is valid for that HEAD only |
| `tree` | the tested tree (`HEAD^{tree}`; a dirty or moved tree is a run reason, outcome `not_green`) |
| `kind` / `outcome` | `full` or `exempt`; `green`, `fail`, `not_green`, `exempt` |
| `reason` | exempt reason, run reason or the first non-pass stage reason |
| `base`, `base_src`, `changed` | applicability inputs: base sha, its source (`env`, `recorded:<how>`, `stop`, `merge-base`, `created`, `none`), first 10 changed paths |
| `stages_impl` | `{"impl": <IMPL of the stages module>}` (`in-repo/1`; `null` on an exempt record); older records carry a `provider` object that nothing reads |
| `gpu` | `yes`, `no` or `n/a` (exempt record, or `kult` stage `exempt`) |
| `stages` | `t1` and `kult`, each `result` (`pass`, `fail`, `fallback`, `not-run`, `incomplete`, `env-error`; `kult` also `exempt` and `infra-interrupted`), `exit`, `reason`, `wall_s`, `counts`, `failed_tests`, `quarantined_tests`, `log` |
| `quarantined_tests` | every blocked / xfail / skip-marked test with `binary`, `name`, `status`, `reason` (the marker location) |
| `kult_boxes` | top level, only on a record whose `kult` stage has shards: the distinct shard boxes in first-seen order, excluding `-` |
| `stages.kult.shards` | only on a multi-box kult: one row per box with `box`, `exec_id`, `stems`, `est_s`, `result`, `reason`, `exit`, `wall_s`, `counts`, `failed_tests`, `log` |
| `logs_dir` | `runs/repo-ult-<stamp>/`: stage logs, JUnit, plan json and bundle copies |

Stage counts: `selected` and `unmarked` are the selection plan json `totals` (`unmarked` = selected-set tests without a
`#[laiath_test]` marker; not the `MARKER_CHECK ... unmarked=` number in the bat log). `results` / `missing` reconcile the plan against
JUnit with multiplicity (`missing = selected - results`); `passed` / `failed` / `xfail` / `ignored` / `quarantined` count JUnit rows. A
stage whose plan json was not written (a `fallback` before selection, or `plan-missing`) reports 0 for the plan counts, so read the bat
log for those. A `MARKER_CHECK` line with `kult=missing` means the Kernel ULT set was not selected.

Both stages must be `pass` for `green`, except that a `kult` stage `exempt` (see Applicability) counts as passed. `fallback` (a `RUST_SELECT_FALLBACK` line: the registry selection did not run), `incomplete`
(missing JUnit or plan, empty selection, selected tests without a result row) and `env-error` (device lost, out of device memory) are
never green and never counted as a test failure.

## Applicability

- Base: the task's recorded `base_commit` (task.json, read through `task_base.observe`; src `recorded:<how>`) when present; a recorded base
  that does not fit HEAD (`BASE-STOP`: unborn, branch changed, missing sha, not an ancestor, git error) gives src `stop` and no base, which
  means a full run. For a task with no `base_commit` (legacy): `git merge-base HEAD <task base_branch>` when that is not HEAD, else the last
  first-parent commit before the task creation time (`created`), else none. `$LAIATH_VALIDATION_BASE` is honoured only when it is an ancestor of the derived base, so it can widen the diff but
  never narrow it. No base means a full run, never exempt.
- Changed paths are COMMITTED paths only (`git diff --name-only <base> HEAD`, filtered by the required-deps globs); another task's staged
  or uncommitted file never decides it. No changed path: an `exempt` record is written and no stage is run (a `full` record at HEAD
  is never superseded by a later exempt line).
- Kernel ULT applicability: the `kult` stage builds and tests `laiath/` crates, and `laiath-test-macros/build.rs` compiles
  `workloads/test_markers.yaml` into them, so it is required only when a changed path is under `laiath/` or is that file (or no base
  resolves; `repo_ult.KULT_DEPS`). Otherwise a full run (another `workloads/**` change) runs T1 only and records `kult` as `exempt`
  (`exempt:no Kernel ULT input change vs <base12> (<src>)`, no GPU probe, `gpu=n/a`). Neither the `--at-base` run nor a pr-review head run uses this exemption.
- `validation_status.py repo-ult <task> --show-base` prints `REPO-ULT-BASE <sha|none> src=<src> changed=<n> applicability=<exempt|full>`
  and a last line `REPO-ULT-KULT <required|exempt>`, without a refusal, lock or record. `check` re-derives an exempt record's base, and a
  `kult` stage `exempt`, with it and never trusts the record's `base` field.
- A task whose diff edits a `_GUARD_PATHS` file (including `repo_ult.py` and `repo_ult_stages_local.py`) needs the `GUARD-EDITED` re-adjudication
  at the gate; `check` detects it from `git diff --name-only <base>..HEAD`, not only from the `integrity` line.

## Enforcement

- `summary.gate_clear = gate_ready and integrity_pending == 0 and (repo_ult in (green, exempt) or summary.lite or repo_ult.REPO_ULT_SKIPPED)`; `summary.repo_ult` is `missing`, `green`,
  `exempt`, `fail` or `not_green` (`repo_ult.state_at(task_dir, head)`).
- `check_verdict.py record --mode gate --verdict clear` refuses with `REFUSED repo-ult-not-green` (exit 6) when the
  state is not green or exempt (only when `REPO_ULT_SKIPPED` is False).
- `check-gate-enforcer.py` (Stop hook): when `gate_ready` is true at HEAD and the state is not green or exempt, its block text starts with
  the `REPO-ULT:` step (`missing`: dispatch the execution agent with `REPO-ULT: <task>`; `fail` / `not_green`: send the newest record's log and exit code to `debug`) (only when `REPO_ULT_SKIPPED` is False).
- `headless-main-gate.py` denies main the `repo-ult` subcommand (as it does `run`); main dispatches the execution agent.
- The tool refuses (exit 6, no record): `no-testset`, `fail-final` (a second `fail` record at HEAD), `not-gate-ready`, `dirty-tree`,
  `exempt-after-full` (a full record exists at HEAD and the diff is exempt), `repo-busy` (an OS lock on `ci-reports/.repo-ult.lock` is held), for `--partial` `partial-no-fail`, for
  `--at-base` `no-base` (no base resolves, or it is not a commit) and `base-worktree` (`baseline_worktree.py` failed or printed no
  `BASELINE_WORKTREE=` line), and on a pr-review head run `intake-missing` (no `pr-intake.json` worktree / head_sha) and `head-mismatch`
  (the review worktree HEAD is not the pinned PR head) and `run-unconfirmed` (`pr-run-confirm.json` is missing, declined, or answers
  `confirm` for another head than the intake `head_sha`; `pr_run_env.run_confirmed`, recorded by `pr_preflight.py confirm`). Each prints `REPO-ULT-REFUSED <token>: <text>`. On a pr-review task a GitHub
  credential in the environment refuses every mode except `--show-base` with `REFUSED github-credential-in-env names=<names>` (exit 6).
  `REPO-ULT-FRESH` (exit 0) means a
  green or exempt record already exists at HEAD.
- `kult-boxes` refuses a bad explicit `LAIATH_KULT_BOXES` value (fewer than two boxes, `all` with no registered box, unknown, duplicate,
  two names with the same slug, local, same host, `LAIATH_GPU_BOX` set). Unset derives the seats from the registry; `off` forces one box.
- `not-gate-ready` is the tool's own recompute, not the file's `summary.gate_ready`. The refusal reads
  `recomputed gate_ready is false at <head12> (summary file: gate_ready=<True|False|none> file_head=<12|none>); finish the tier sweeps first`,
  so a file that says true beside a recompute that says false is visible in one line. It ends with `; blocking: ` and up to 8
  items (`<id> <state>(<reasons>)`, `<id> not_run`, `<id> passes <n>/<needed>`, `+<n> more`), then `lint_errors=` / `key_edits=`
  when present. `validation_status.py summary` prints the same recompute as `gate_ready_now` and a stderr
  `SUMMARY-FILE-OUTDATED` line when the file differs; fix an outdated file with `validation_status.py build <task>`.
- The result gate (`CHECK-MODE: gate`) is skipped: no reviewer re-checks the record; `summary.gate_clear` reads its state only when `REPO_ULT_SKIPPED` is False, and main copies `repo-ult:` / `repo-ult-quarantined:` from the record into the final report (`repo-ult: skipped` when skipped).

## Re-run policy

- Exit 0 (green, exempt, FRESH): finish once `summary.gate_clear` is true. Exit 1 (fail) or 5 (not green): `debug` with the raw log and exit code; main never classifies.
- Fix proof for a red record: the execution agent with `FIX-VERIFY: repo-ult` runs `repo-ult <task> --partial --detach`, then repeats `wait <task>` until `WAIT-DONE`
  (the failing tests' crates on the working tree, no record, no status rebuild). Then the code gate on the uncommitted fix, the commit, `run <task> --stale` for the cases whose deps
  the fix touched, and ONE full run at the new HEAD.
- A first `fail` at a HEAD whose cause `debug` names as not code (environment, or a flaky test it names) gets ONE full re-run at that HEAD;
  a pass after a `fail` is recorded `not_green` (`confirm-pending`) and one more full run decides; a second `fail` at that HEAD is final
  until a commit (`fail-final`); no waiver.
- A `not_green` record (no GPU, toolchain absent, catalog empty, env-error, incomplete, tree-moved, `confirm-pending`) may be re-run at the
  same HEAD once `debug` names the cause fixed. The re-run is dispatched on debug's `NEXT: runner REPO-ULT: <task>` or `NEXT: executor REPO-ULT: <task>`.
- Any commit, including a FIX from the gate review, leaves the new HEAD without a record: the full run is needed again.

## GPU unavailable

When the `kult` stage is required (a Kernel ULT input change, see Applicability), the Kernel ULT needs a GPU: the local one
(`LAIATH_GPU_EXEC` unset or `local`, `gpu_free_mem.py` exit 0 with a `MEM ... loc=` line) or, when `LAIATH_GPU_EXEC` names a remote wrapper,
the GPU of that box (next section). Without a GPU on the chosen route the `kult` stage is `not-run`, the outcome is `not_green`, and
the gate stays blocked: there is no waiver and no skip. The stage is listed in `unverified:` as `repo-ult:kult:not-run:<reason>`. Re-run on
a box with the GPU free. A diff with no Kernel ULT input change never needs the GPU: its `kult` stage is `exempt`.

## Remote GPU (kult remote route)

When `LAIATH_GPU_EXEC` is set to a remote wrapper (not empty, not `local`) the `kult` stage runs on that box
(`repo_ult_stages_local._kult_remote`); the local GPU probe is not used. Steps:

1. `LAIATH_GPU_SYNC` ships HEAD (`remote_guard.run_sync`; contract `docs/harness/gpu-sync-contract.md`, helper `remote_sync.py`). The hook must print `SYNCED <sha>` for that commit. With `LAIATH_GPU_SYNC` unset and a `remote_test.py --box <b> --workdir <d> --` `LAIATH_GPU_EXEC`, the sync command is that line with `--sync` for its trailing `--`; `LAIATH_SYNC_TREE` and `LAIATH_TASK_DIR` are not passed to the kult sync (it always ships HEAD). `KULT-SYNC derived <line>` is logged when it is derived.
2. The remote `.synced_commit` stamp is read in the probe and must equal the commit shipped. The ship id `.synced_ship` is read in the same probe (`KULT-SHIP`).
3. One probe in a login shell with oneAPI `setvars` sourced (`/opt/intel/oneapi/setvars.sh`, or the box script named by the local `LAIATH_KULT_SETVARS` when oneAPI lives elsewhere, with a Windows MSYS path rewrite undone as for `remote_sync.py --dest`; the kult job sources the same script): the remote Level Zero GPU count (`KULT-GPU`, at least 1; lines of `$LAIATH_GPU_PROBE`, default `sycl-ls`, matching `LAIATH_GPU_EXPECT`, default `level_zero:gpu`, both taken from the local env), the `icpx` and `cargo` tools (`KULT-TOOL`), and the `*_ult.rs` / `*_test.rs` targets (`KULT-TARGET`). The probe timeout is `LAIATH_KULT_PROBE_TIMEOUT_S` (default three minutes; a value that is not a number, not finite or not above 0 falls back to the default). A probe that exceeds it returns rc 255 (`remote_job.run_from_wrapper`) and the stage is `infra-interrupted` `probe-255`: re-run at the same HEAD; a value set too low gives `not_green` on every re-run, never `fail`.
4. The cargo run is a detached `remote_job` (`remote_job.start`, in a login shell with `setvars`), decoupled from the ssh session; the local side polls (`remote_job.poll`).
5. After the job the stamp and the ship id are read again (`remote_guard.check_stamp_ship`, `compare_ship=True`): the stamp must still equal the commit and the ship id must be unchanged; a re-ship of the same commit during the job changes the ship id and is `stamp-changed` (id rule: `docs/harness/gpu-sync-contract.md`, "Ship id").
6. The result goes through the same summary parser as the local stage (`pass`, or `fail` with the failed tests).

On the container route (`LAIATH_GPU_EXEC` = `remote_test.py --box <B> --container <C> --`) every probe, start, poll and stamp call carries `LAIATH_GPU_NO_SHIP=1` (only the sync ships), so the post-job `stamp-changed` check still detects any other shipper of `/work`. `LAIATH_KULT_DEVICE_SELECTOR` (default unset; every route) exports `ONEAPI_DEVICE_SELECTOR=<value>` in the probe (so `KULT-GPU` counts only the selected devices) and in the job.
Box prerequisites the probe does not check: the OpenCL GPU runtime (`intel-opencl-icd`, `sycl-ls` lists `opencl:gpu`) and free space for the in-tree `laiath/target` on the filesystem that holds the tree (the job sets no `CARGO_TARGET_DIR`). Without the runtime, oneDNN primitives fail with `OpenCL device not found` (19 `laiath-kernels` tests, identical at the base commit); a full disk ends the stage with `No space left on device` and no summary.

Results and reasons of the stage:

| result | reason |
|---|---|
| `pass` | none |
| `fail` | `verdict=<v>` or `no-summary:job-exit:<rc>` |
| `not-run` | `remote-sync-failed` (no commit, or the hook failed or printed no matching `SYNCED`), `remote-no-sync` (`LAIATH_GPU_SYNC` unset and `LAIATH_GPU_EXEC` is not a bare-box `remote_test.py --workdir` line), `remote-no-stamp`, `remote-stale` (stamp differs from the commit), `remote-container-exec` (a container `LAIATH_GPU_EXEC` or `LAIATH_GPU_SYNC` that is not the accepted shape: EXEC `remote_test.py --box <B> --container <C> --`; SYNC unset is `remote-no-sync`, a container SYNC must name the same box and container, a non-container SYNC hook is accepted and proven by the stamp check), `no-gpu`, `toolchain-absent:icpx`, `toolchain-absent:cargo`, `catalog-empty` |
| `infra-interrupted` | `sync-255`, `probe-255` (or the probe timeout), `ssh-255` (job start), `start-failed` (`remote_job.start` raised; log line `REMOTE-JOB start-failed: ...`), `job-lost` (or the reason `remote_job.poll` gives), `stamp-changed` |

`infra-interrupted` is an ssh or job-transport loss (ssh rc 255, a lost job, a stamp or ship id that changed during the run): it is not green and not `fail`.
The outcome is `not_green`; it is re-run at the same HEAD and never counts toward `fail-final`.

Remote partial (fix proof): with a remote `LAIATH_GPU_EXEC`, `repo-ult <task> --partial` for `kult` runs, per failing test binary,
`repo_ult_stages_local.py kult-remote --test <stem> -- <tests>` (same route for one binary; exit = the job rc, 255 on `infra-interrupted`, 2 on `not-run`).
It prints `KULT-REMOTE commit=<sha> source=head|working-tree` first and `KULT-REMOTE result=<r> reason=<r>` last. The partial ships the working tree
as a snapshot commit, so an uncommitted fix reaches the box (`source=working-tree`; `source=head` when the tree equals HEAD); the full stage ships HEAD.
A re-run at the same HEAD after a recorded result starts a fresh remote job.

## Multi-box kult

With fewer than two usable registered boxes repo-ult behaves exactly as single-box: no extra flag, no extra record field, no extra log line beyond the skip notes below.

- Seats: the boxes in the task's `gpu-target.json` when repo-ult starts. A box registered after kult started is not used by that run (the next repo-ult uses it); a mid-run join exists for sweeps only (`validation-testset-c-execution-and-gate.md` section 8 rule 11).
- `LAIATH_KULT_BOXES`: unset = derive the seats from the registry; `off` = single box (the rollback); an explicit list or `all` = strict check, refused as `kult-boxes` with the `check_boxes` errors (fewer than two boxes, unknown, duplicate, slug collision, local, same host, `LAIATH_GPU_BOX` set).
- Derived skips, each printed `REPO-ULT-KULT-BOXES skip <note>`: `reason=gpu-box-set`, `reason=local-primary` (a local primary keeps single box: limitation), `box=<b> reason=local`, `box=<b> reason=same-host:<kept>` (two names on one host count once: limitation), `box=<b> reason=slug:<kept>`.
- Ignored at `--at-base` and when the kult stage is exempt: `REPO-ULT-KULT-BOXES ignored: at-base` or `REPO-ULT-KULT-BOXES ignored: kult exempt`, printed only when the variable is set and not `off`.
- Sharding is static: the probed `--test` stems are assigned longest first by the per-stem seconds of the last full record's `kult.log` (an unknown stem takes the median), each to the least loaded box. Every box probes the stem set and each stem runs on exactly one box; a box whose probed set differs is `not-run` `shard-targets-differ:<box>`.
- Merge: one stage result by `fail > infra-interrupted > not-run > pass`; there is no partial green. When every shard passes but the union of shard stems differs from the probed set (a stem missing or run twice) the stage is `not-run` with reason `shard-coverage:<n> missing`. A box that raised in the harness is `not-run` `shard-harness-error:<ExceptionName>`. The merged reason of the first shard with the winning rank is prefixed `<box>:`, except a reason that already starts with `shard-`. Counts add up; a shard lost to `stamp-changed` adds no failed tests.
- Logs: `kult.log` of the run starts with `KULT-MULTI boxes=<a,b> commit=<12>`, then per box `KULT-SHARD box=<b> stems=<n> est_s=<s>` and `KULT-SHARD-STEMS box=<b> <stem,stem,...>`, and ends with one `===== KULT-SHARD-LOG box=<b> =====` block per box holding that box's own `kult.<slug>.log` (also kept as a file). The progress log lines carry a `[<slug>]` prefix.
- Box guard: while a live multi-box repo-ult job holds a box, a plain or detached run / probe / ra on that box prints `RUN-ACTIVE box=<b> job pid=<p> case=repo-ult (multi-box kult holds this box)` and does not start; a `box-join` (by hand or a secondary's sweep entry gate) on that box is refused `BOX-JOIN-FAIL box=<b> step=host reason=busy`.
- `--partial` overlay: a failed stem is re-run on the box that ran it in the recorded `kult.shards`: `REPO-ULT-PARTIAL-BOX stem=<s> box=<b>`; a box that has left the registry prints `REPO-ULT-PARTIAL-BOX stem=<s> box=<b> unregistered -> primary` and the stem runs on the primary.
- Record: top-level `kult_boxes` and `stages.kult.shards` (Record table). There is no mode field: a single-box record has neither.
- Env registry: `laiath/crates/laiath-diag/env-registry.md` lists engine variables only and has no harness variable, so `LAIATH_KULT_BOXES` and `LAIATH_BOX_SYNC_LOCK_CAP_S` are documented here and in the reference section 8 only.

## Rollout notes

- Tasks that finished before this rule have no `repo-ult-runs.jsonl`, so their rebuilt `validation-status.json` reads `gate_clear` false;
  that is the rule working, not a regression of the task.
- A task already in flight when this lands needs the repo-ult step (or its exempt record) before its gate can clear.
- This task's own diff touches no `laiath/**` / `workloads/**` file, so its gate step writes an exempt record.

## Green carry over a no-input delta

Any commit leaves HEAD without a record of its own. When no record matches HEAD, `repo_ult.latest_at` carries the newest `full` record with outcome `green` of an ancestor head (`git merge-base --is-ancestor`) when `git diff --name-only --no-renames <ancestor> HEAD` over the repo-ult input pathspecs prints nothing (a `docs/` md counts only when a file under `laiath/` names its basename): the returned copy has `carried_from` set, and no record is written. A `fail` or `not_green` record never carries, a record at HEAD always wins, a pr-review task never carries, and any git error means no carry. After a clear result gate, run `epic.py stage-exit <task> --commit <gated sha>` before committing a harness- or doc-only fix; the fix then needs no T1 run and no gate re-judge. `repo_ult.py --show-base` prints `REPO-ULT-CARRY from=<12> to=<12>` for a carried record, else `REPO-ULT-CARRY none`.
