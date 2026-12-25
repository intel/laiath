# Validation Test Set — Candidate Pool, Provenance IDs, Gating Rules, Tier Heuristics, API Ladder & New-Case Procedure

Extracted reference module A for `.claude/commands/laiath/validation-testset.md`.

## 3. Candidate pool + enumeration (read-only)

`CAT=workloads/tests_catalog.csv` (in this repo). Every candidate pool is an in-repo source: catalog rows, perf-sweep, ModelEnable drivers under `workloads/modelenable/`, in-repo e2e tests under `workloads/tests_e2e/`, conformance tiers, and the Benchmarks repo BFCL runner (ids from an upstream BFCL checkout named by `BFCL_ROOT`). The pid prefixes `ci/*` and `suite/*` below are stage slugs of the in-repo scheme.

| Pool | Enumerate | Stage slug | Run via |
|---|---|---|---|
| Unit (crate) | catalog rows with `tier=unit` (`rust/<crate>`) | `ci/t1-unit` | `cargo test -p <crate> --lib` |
| GPU smoke / API | catalog rows with `tier=e2e` and `suite` containing `CI` or `API`; feature-enable only: keep only rows whose `feature` tags meet the task's (`acceptance_catalog.py rows --entry <gpu-smoke or api-test> --type feature-enable --caps <caps>`; the third field is the row's profile); a model-enable epic stage keeps only rows whose tags this or an earlier stage enables, the rest wait for the last stage that carries the tag (`acceptance_catalog.py rows --entry gpu-smoke --type model-enable --caps <caps> --prior-caps <earlier caps> --later-caps <later caps>`) | `ci/gpu-smoke`, `ci/api-test` | S-568 `run-case-local` |
| Perf / e2e (profile) | catalog rows with `tier=e2e`, grouped by `quant` (the profile name) | `suite/t3-e2e`, `suite/perf` | S-568 (one case) / S-561 (the selected suite) |
| BFCL | opt-in only (never auto-selected; the request names it); categories from the Benchmarks repo BFCL runner (`$LAIATH_BENCH_DIR/runners/run_bfcl.sh`); ids = the `"id"` field of each line of `$BFCL_ROOT/bfcl_eval/data/BFCL_v4_<cat>.json` | `bfcl/<category>` | `run.cmd` calling `$LAIATH_BENCH_DIR/runners/run_bfcl.sh <cat>` (doc `$LAIATH_BENCH_DIR/docs/run-bfcl-local.md`) |
| Perf sweep | catalog rows `suite=Perf` + `workloads/tests_e2e/test_perf_sweep.py`, prompts `workloads/perf-sweep/prompts.json` | `suite/perf` | S-568 (a baseline-compare wrapper follows §7b's `PERF_RATIO` contract) |
| ModelEnable | S-590 table | `me/{2a,2b,2c,row5}` (`me/2b` holds 2b-1 and 2b-2) | S-590 `modelenable-tier-run` |
| Conformance | S-586 tiers | `conf/s586/{tierA,renderer,tierB}` | S-586 `new-model-enable-conformance` |
| Unscheduled catalog rows | `suite` contains `none`; feature-enable only: only rows whose `feature` tags meet the task's (`acceptance_catalog.py rows --entry unscheduled --type feature-enable --caps <caps>`); a row joins a pool by `tier`/`suite` columns, never by a test-name substring | `catalog/none` | S-568 |
| Linux e2e (wl07/wl13) | provider-declared Linux helpers (no in-repo pool); rows: `acceptance_catalog.py rows --entry linux-e2e --caps <caps>` (feature column, never a test-name substring); for feature-enable, selected only when the task's feature tags meet M3-batching, M2-cache-l2, M5-spec-decode or VIT; a model-enable epic stage keeps only rows whose tags this or an earlier stage enables (`acceptance_catalog.py rows --entry linux-e2e --type model-enable --caps <caps> --prior-caps <earlier caps> --later-caps <later caps>`; the rest wait for the last stage that carries the tag); the row `quant` names the reference ci-profile that defines the workload's server shape, not the run config for another model | `suite/linux-e2e-wl07/wl13` | cmd |
| Linux perf | provider-declared Linux helpers (no in-repo pool) | `suite/linux-perf` | cmd |
| Replay | provider-declared replay cases (no in-repo pool) | `suite/replay` | start-laiath-api and the provider-declared check |
| T2 mock | catalog rows with a mock profile (none today) | `suite/t2-mock` | S-568 |
| WL Qwen3.8 | catalog rows with a Qwen3.8 profile in the quant column | `suite/wl-qwen38` | S-568 |
| WL11 | catalog rows named by the task (a provider-declared pool) | `suite/wl11` | S-568 |

---

## 4. Provenance ID scheme

`<job>/<stage-slug>/<case-key>@<profile>`

- `case-key` = catalog `id` verbatim (`e2e/...::test[...]` or `rust/<crate>`); BFCL `<category>_<idx>`; `session:<name>`.
- Non-catalog pools use `me/...`, `conf/s586/...` instead of `<job>/<stage-slug>/...`.
- New cases: `new/<stage-slug-it-will-join>/<key>@<profile>`; the pid stays fixed once assigned, `implement` fills in the anchor once the case is registered.
- Every case's `anchors` = the catalog line (if any) + the stage/script line; `anchors` cite the in-repo file and line.

---

**prep -> tier0 -> tier1 -> tier2 gating rules** (see §8 in `validation-testset-c-execution-and-gate.md` for the full execution loop):

1. After the Build+ULT stage reports (the last implement WP has reported; not after each WP) and after each fix iteration, the execution agent (rule: docs/harness/executor-vs-runner.md) runs `run <task> --tier tier0` once (fresh-PASS cases print SKIP-FRESH); abort early only on crash/TDR.
2. **tier0 FAIL**: every FAIL/INCONCLUSIVE goes to `debug` first (hand off raw artifact paths, not a summary); the caller does not classify it (the Build+ULT stage, `implement` on `wp/WP-BUILD-ULT.md`, builds and runs the WPs' ULT rows after the last WP reports, never a testset case), and `debug`'s `NEXT:` line decides whether `implement`/`plan` is next. After the fix, re-run tier0 with `run <task> --tier tier0` (or `--stale`) (fresh-PASS cases print SKIP-FRESH and are not re-run).
3. **tier0 PASS** → run tier1, then tier2, on the **same commit**. The order is always ULT -> prep -> tier0 -> tier1 -> tier2 (§5c); a tier1 or tier2 case never runs while tier0 is red, and nothing overrides it (`--force` does not) (a tier0 case whose `wp:` names a WP with no completed implement item, i.e. pending, in_progress or unregistered in the ledger (`$LAIATH_SUBTASKS_FILE` when set, else `<task>/subtasks.json`), counts as tier0-red (a tier1 or tier2 case is refused, exit 4, naming it `<id>(UNSTARTED-WP <WPs>)`), is dropped from sweeps with an `UNSTARTED-WP <id> ...` line, is refused as a single run (exit 6) and is not required by promote; the result gate still needs it). A `--stale` / `--remaining` sweep pulls in any not-fresh tier0 case first; a plain `--tier tier1` / `--tier tier2` call refuses its cases (exit 4 per case, sweep exit 7) while any tier0 case is not fresh PASS, so run `--tier tier0` first; and `--tier all` selects every case — only cases declaring `passes: 2` (with `passes_reason`) or with a same-code FAIL (R21) get a 2nd pass (CLAUDE.md §5). tier1 and tier2 cases run once.
4. **tier1/tier2 FAIL**: the failing case keeps its tier (a tier1/tier2 case is never promoted to tier0: that moves the slowest, noisiest cases into every fix iteration). It is routed per rule 2; the fix is proved with `run <task> <id>` to its `passes_needed` (if the fix touched a tier0 case's deps the named run exits 4 naming the stale tier0 ids: run those first, then the case), then one `run <task> --stale --target <ids>` regression sweep (impact names the affected cases; heavy cases are deferred, rule 9 below). `run <task> --tier tier1` then `--tier tier2` re-run every case not fresh PASS once, at the end (FAIL-FINAL cases are not re-run: change the code first).
5. **Gate opens** only when `validation-status.json` shows every case `state: fresh` + PASS and every case has `fresh_pass_count >= passes_needed` (1 by default; 2 for `passes: 2`, or after a FAIL on the same code, R21) (i.e. `summary.gate_ready: true`). The gate is judged on the committed view (`validation-status.json` = committed code only; uncommitted edits never flip it). This no longer requires literal `commit == HEAD` — a commit that only touches `deps_exclude` paths (docs, `doctor/`) does not invalidate a PASS. Any runtime-code self-fix by `check` invalidates the validation run (`validation_status.py build` will mark affected cases `stale`) → re-run `--tier tier0`, then `--tier tier1` and `--tier tier2`; they run every case not fresh PASS at its `passes_needed` (FAIL-FINAL cases are not re-run: change the code first).
6. **Baseline/regression** (S-561 rule): XFAIL = pass; PASS→FAIL/ERROR = regression. A case already failing on the base commit is recorded `baseline: FAIL@<sha>` and is only NOT a regression if the user explicitly accepts it. Run base-commit baselines from `python .laiath/scripts/baseline_worktree.py <task-dir>`; never `cp -r` the task dir into the worktree (drivers drift — newtest5 edited both copies).
7. **Perf numbers**: the execution agent reports raw numbers only; the case's `pass` field states the threshold + baseline source. `implement`/`debug` judge during tier0; after tier0 a perf number is judged only by its case's own `pass` (the result gate `CHECK-MODE: gate` is skipped).
8. **Escalation**: ≥2 failed fix cycles on the same case → `/laiath:task-force` debug type; main agent owns the counter.
9. **Heavy cases** (`cost: heavy`, or `est_min` >= 20, or a `suite/perf` pid) are never selected by `--stale` while the fix loop is open: `impact` lists them under `deferred`, and they run once in the final tier2 sweep at the commit, `run <task> --tier tier2` (no `--stale`; fresh cases SKIP-FRESH); a heavy case whose `driver:<id>` key review accepts with `--path-unchanged` keeps its last PASS under the new driver key (listed in `summary.carried`, printed as `CARRIED-PASS` by promote); the tool refuses the flag unless the batch is exactly one `driver:<id>` key, the case is `tier2`, the newest committed record of the case is a PASS with driver hashes, the case has no pending FAIL newer than that PASS, and the driver reference under review equals that PASS's drivers (or is carried from them); on a refusal, accept without the flag and the case re-runs; and any later driver, def or code change stales it as usual; a case may also declare `driver_carry: {paths: [<own .py deps, not under laiath/>], proof: "<local cmd>"}`, and then the same flag carries its PASS across a change confined to those tracked paths, only when the case definition is unchanged, the PASS log's sha256 and evidence replay still hold, and the proof command exits 0 (kind `driver-deps`, finding `driver-dep-edited` until a key review accepts the diff; an engine dep change, def change, FAIL or pending latest never carries); `run --remaining` does not select them (their last outcome is PASS), and `promote` does not require them, so `gate_ready` stays false until that pass runs them. tier0 cases, the fix targets and a named `run <task> <id>` are unaffected, except that a named run of any tier1/tier2 case needs green tier0 (§8 rule 3).
10. **Driver-declared INCONCLUSIVE**: a driver that cannot judge (noise over the cap, box guard refusal) exits 75 (a driver that aborts on a GPU cotenant prints the line `BOX_GUARD_ABORT reason=cotenant ...` first); the tool records INCONCLUSIVE (`driver-inconclusive`), not FAIL, so it does not feed the same-code-FAIL rule or `passes: 2` flips. A driver's own environment pre-check failure (free memory below the need, a co-tenant process holding the device) is such a refusal: exit 75, never FAIL. The co-tenant check runs before the free-memory check, so a memory shortfall caused by another process is reported as the co-tenant. When `LAIATH_GPU_RECOVER` is set and a `machine: gpu` case exits 75 with a `^BOX_GUARD_ABORT reason=cotenant` line, `validation_status.py run` runs the recover once: output `ENSURE ok reaped n=<k>` with k > 0 prints `COTENANT-REAPED` and re-runs the case once (the record is the re-run's); anything else (`ENSURE ok noop`, k = 0, refused, rc != 0) prints `COTENANT-FOREIGN` and records INCONCLUSIVE as above. Only our own leftover process is ever reaped; a foreign process always ends in INCONCLUSIVE.
11. **Staging-skip INCONCLUSIVE (plan-declared class)**: when the plan contract declares a staging step for a case (copying weights or a fixture to the box), that case's driver prints `STAGING-SKIP <what is missing>` and exits 75 when the staged input is absent, so the record is INCONCLUSIVE (`driver-inconclusive`). This is the one exception to rule 2: main sends it to the execution agent with the plan's staging command, not to `debug`, and the execution agent runs that command and re-runs the case once; a second `STAGING-SKIP` after the staging command succeeded goes to `debug` with the raw log. No script reads `STAGING-SKIP` (the routing is a rule for main, not tool-enforced), so a plan that uses the class states the staging command and the line in its contract.

---

## 5. tier0 heuristics (priority order)

1. Every coverage aspect gets >=1 tier0 case.
2. Every §2 "tier0 must contain" class is present, except a case whose input the target box cannot get (a scope precondition): it goes to tier1, so it does not hold the other tiers.
3. Cheapest e2e case per aspect (unit/mock coverage is a WP `## ULT` row, §5c); shortest ctx; perf points are tier2 (rule 9).
4. Group tier0 cases by profile to cut server boots.
5. BFCL <=5 single ids; ModelEnable 2a (2b-1, 2b-2 and 2c are tier1/tier2 only).
6. A BF task's repro case is always included (a failing tier1/tier2 case keeps its tier, §1 rule 4).
7. Budget: each tier0 case est_min <= 5, excluding build (lint B4, §7d); there is no tier-total cap for tier0, tier1 or tier2. An over-5 case is split or moved to tier1/tier2, never "accepted" by a rationale. If mandatory classes can't fit, cut cost via the §5a ladder (canary/cheap/scaled rungs, sub-case decomposition) or move the class to tier1/tier2; there is no waiver.
8. Any single case estimated over 10 min: `plan` splits it into shorter sub-cases (e.g. one perf-sweep ctx point per case, or a §5a rung/sub-case chain), unless it is a heavy tier2 case with a `latency_reason` and `covered_early_by:` (§5c); a run limit is never a reason to split a case, every run goes through `--detach` + `wait` (§8).
9. Perf points (`suite/perf` pids, incl. the 1K cheap rung and multi-chunk points) are `tier: tier2`, not tier0: they would re-run in every fix iteration. `_impact` defers affected heavy tier2 cases (perf pid, `cost: heavy`, `est_min` >= 20; §1 rule 9) to the final tier2 sweep at the commit (`run <task> --tier tier2`, no `--stale`; fresh cases SKIP-FRESH); lint warns `perf-in-smoke` (§7d). Perf is still mandatory for FE/PO (optional for ME); only its tier changes.
10. Time is a design input. Every case carries `est_min` (wall per run incl. a few seconds of start-up per case; fractions allowed; `est_min`, with `cost: heavy`, is the routing key for the execution agent: a run at or above the executor threshold goes to `executor`, else `runner`, duration unknown goes to `runner`). tier0 = the fewest cases and shortest time giving the maximum coverage of the AC / test plan and of the issues; tier1/tier2 add breadth. Prefer the shortest case that covers an AC (select the suites/tests that map to it, never a whole collection outside `neighbours`). A case above 2 min (local) / 10 min (GPU) carries `latency_reason` naming the AC or issue only that long run covers. `summary` prints `EST-LOW` when a run took > 2x `est_min`; correct the estimate.

Runtime estimates: a WL case ~3-8 min incl. server boot (35 WL cases ~= 1.5h,
per `run-ci-local.md`); a perf-sweep case ~7 min (7 points ~= 50 min); 2a
~11s; Row 5 ~78s. `--tier all` = every case in the yaml.

---

## 5a. API ladder, scaled-down variants, sub-cases (schema v2; R1-R3)

Lessons from issue #1490 (prd.md background): 8 layers / 26 debug-graph
experiments were found by rerunning one ~300s live scenario end-to-end; a
10s canary probe would have found layers 1-6 (config/driver bugs) in one
shot, and a formula-vs-observed assertion would have caught layer 8. Any
GPU E2E (with API) case set MUST be a cost-ordered ladder, cheapest first —
each rung after `canary` names a case of the next-lower rung in its
`after:` (§7a), so `validation_status.py run` sweeps (`--tier`/`--stale`) refuse (exit 5, BLOCKED,
§7b) to run an expensive rung before its cheaper gate is fresh+PASS (a single named `run <task> <id>` ignores it only in fix context).

| Rung | Proves | Typical case | Budget |
|---|---|---|---|
| `canary` | server boots with the case's effective `server.argv`; `/ready`; every endpoint the task's drivers call answers, via the drivers' own client (not raw curl) | start server -> `/ready` -> one call per driver endpoint -> stop | <=3 min |
| `cheap` | environment/perf health with one real inference | perf-sweep **1K** point | small, cheap |
| `scaled` | the SAME code path as a `rung: full` case (offload/eviction/pin pressure, N-session interleave) via small `server` settings (`pool_blocks`/`max_ctx`/`max_concurrent`/host-tier bytes) + short prompts, short runtime; `scale_of: <full-rung-case-id>` names the case it shrinks; must still satisfy every S1-S8 invariant (R4) — scaling down never produces an invalid config | 1-session variant of a 2-session live scenario | short |
| `full` | the real scenario at real ctx/prompt size (e.g. the original C13-class case); never `tier0` (R4; `tier1`, or `tier2` when heavy) | the case being validated | long |

**Sub-case chains** (R3, sub-case decomposition): a multi-session or
multi-phase scenario gets prerequisite sub-cases wired by `after:` — e.g.
1 session -> 2 sessions -> N sessions, or phase-a alone -> phase-a+b. Each
step reuses the same `server` block, changing only the dimension under
test (session count, phase set).

**Effective argv**: the `server.argv` a case declares must be the EFFECTIVE
argv AFTER ci-profile-default merge, not the profile's raw flags — get it
from `workloads/ci-profiles/resolve_run_case.py <TARGET> --format json`
(`server_args` field) or from the driver's own merge logic if the case
doesn't go through a ci-profile. This is what #1490 layer 6 (duplicate
`--max-concurrent` from profile merge) would have surfaced immediately.
`resolve_run_case.py` is a resolver, not a launcher; it must not echo
`SERVER_ARGV` — its JSON stdout is meant to be parsed (by the case author,
when writing the case, or by a driver's own merge logic), not read as a
driver-output-contract line.

**Driver output contract**: every driver that starts a server prints
`SERVER_ARGV <shell-quoted argv>` exactly once at server start, and
`PHASE <name> <seconds>s` once per phase it times. `validation_status.py`
parses both (§7b/§7c) to verify the argv actually used and to record
per-phase timings without a second rerun.

Server log declaration: a driver whose server writes its own log file prints `SERVER_LOG <path>` once after starting the server (a relative path resolves against the case cwd); `validation_status.py` watches that file for DEVICE_LOST and scans it for signal deaths, and the remote path returns its tail, next to the case log. A driver that kills its own server before the validation timeout first runs `proc_snapshot.py hang --case-tag "$LAIATH_CASE_TAG"` (skills/debug/live_capture/SKILL.md, Driver deadline).

Driver timeout line: a driver that handles a timeout of its own (`TimeoutExpired`, `TimeoutError`, `socket.timeout`, `requests.exceptions.Timeout`, `asyncio.TimeoutError`) prints one line `[case] TIMEOUT <detail>` to the case log at that point, before any kill or exit. `validation_status.py` turns a case-log line that begins with `[case] TIMEOUT` into `[validation_status] TIMEOUT-SIGNAL source=driver line=<first 120 chars>` (record field `timeout_signal`), the machine signal that capture-first reads (skills/debug/live_capture/SKILL.md, Harness integration); prose such as "timed out" never counts. Lint `driver-timeout-line` (§7d) warns when a driver named in a case `run.cmd` handles a timeout and has no `[case] TIMEOUT` literal.

Long-case driver contract: a driver that runs a child tool (a test suite, a server, a benchmark) tees the child's stdout and stderr into the case log line by line as it arrives (flush per line), so a stuck run still leaves evidence. Progress lines come only from real completion events (a test finished, a request answered, a phase ended), never from a timed heartbeat: a heartbeat looks like liveness while the child is stuck. A driver has no wall-clock kill: the harness case cap (`est_min`-derived, ends INCONCLUSIVE when no stuck evidence exists) and the stuck evidence bound the run. A kill a driver truly needs states its basis (the `est_min` or measured value it derives from) and runs `proc_snapshot.py hang` first (the Driver deadline line above); lint `driver-kill-no-capture` (§7d) warns when a driver has a kill and no `proc_snapshot` call.

Decision echo: every API response a pass decision reads is printed to the case log before it is judged, as one line
`<NAME>_RESP status=<code> body=<json or key fields>`; a derived verdict field (e.g. `X_RESULT a=...`) is never the only
record of it. A declined/no-op/already-done path in product code the driver exercises is observable in the response
(an outcome field) or a log line; when the task adds that path, its WP brief names the field or line.

Driver spawn rule: every fixture or driver that spawns processes must terminate by construction: each self- or mutual re-invocation and each spawn loop is bounded by an argument or counter visible in the fixture. Never rely on a timeout to stop it; the harness case cap (from `est_min`) bounds wall-clock time only and is not a stop for a spawn loop (locally or on the GPU box), so the bound by construction is the only stop. A test of a recursion or spawn guard carries its own hard bound.

The shared Python helper `workloads/tests_e2e/server_echo.py` implements both
lines: call `echo_server_argv(argv)` immediately before `subprocess.Popen(argv,
...)` (it echoes `argv[1:]`, dropping the exe path), and `echo_phase(name,
seconds)` at each real phase boundary (e.g. once the server answers
`/ready`). A task-local driver that does not call the helper
(e.g. a bash-based launcher) must print the line itself in the exact
same format — right before the server's own `exec`/background-launch line.

Driver launch contract (all Python drivers; helpers live in the same
`server_echo.py`): drivers MUST (1) launch the server with
`env=server_env(exe)` (prepends the exe dir to `PATH` / `LD_LIBRARY_PATH` so
the engine cdylib resolves); (2) wait for readiness via
`wait_ready(base_url, proc)`, which returns False as soon as the server
process exits instead of polling to the timeout; (3) derive `REPO_ROOT` from
`Path.cwd()` (or `$LAIATH_REPO_ROOT`), never
`Path(__file__).resolve().parents[n]` (that escapes a linked baseline task
dir, see R5c). A plan runtime-assumption row on a GPU box that starts `laiath-api` itself follows rule (1) too: `validation_status.py lint` and `ra` refuse it as `ra-launch-unwrapped` when the command sets neither `LD_LIBRARY_PATH` nor `server_env`.
Illustrative only (swap in whatever quoting the driver's own shell/language
already has, as long as the result round-trips through Python's
`shlex.split` — one flag/value token per output token, space-separated, on
a single line; avoid ANSI-C `$'...'`-style escapes in any path value, since
`shlex.split` does not interpret them):
```sh
echo "SERVER_ARGV $(printf '%q ' "${args[@]}")"
```

Only the FIRST `SERVER_ARGV` line in the run log is checked (regex
`.search`, not `.findall`); a multi-server driver (e.g. a scenario that
restarts the server mid-run) only needs its first server start to match the
case's declared `server.argv` — later restarts are not re-checked. Every
`PHASE` line, however, is collected (§7c `phases`).

A case whose `run` is a `skill:` reference to a driver that manages its own server
(e.g. the in-repo driver form `me_2b.py --manifest <m> --tier 2b1`, which starts its own server through `me_client.Server`) typically
declares no `server.argv` at all, since it never launches one — such a
case gets no argv check: the check only fires when `server.argv` is
present (§7a).

`--gguf`/`--host`/`--port` are launcher-added flags, never part of the
resolver's declared `server.argv` (consistent with "Effective argv" above —
they aren't part of the ci-profile merge either); when NOT present in a
case's declared `server.argv`, they are dropped from the echoed-vs-declared
comparison (but a duplicate `--gguf`/`--host`/`--port` in the echoed argv is
still an `argv-mismatch`, same as any other duplicated flag — see §7c).

If a task-local driver's server-launching code runs inside a pytest test
function/fixture (rather than before invoking pytest, like the 3 shared
launchers), `validation_status.py run`'s `cmd:` must invoke pytest with
`-s` (no output capture) or the `SERVER_ARGV`/`PHASE` lines never reach the
run log.

**Metric assertions**: `plan` — not the tool — chooses which observable
metric proves the invariant a scaled or full-rung case exercises (e.g. a logged
pin/cache budget vs. the memory-formula-expected value), including any new
engine log/metric point the feature design itself needs to add for
observability. Express it as an `evidence_required` item with `expect:
{value, tol_pct}` (§7a schema v2, §7c `metric_failures`) — this is what
would have caught #1490 layer 8 (soft-pin-budget arithmetic bug) in one
cheap run instead of an 8-layer live-scenario debug session.

Compact v2 ladder example (mirrors
`.laiath/scripts/tests/fixtures/testset-v2-ladder-good.yaml`):

```yaml
schema: validation-testset/v2
cases:
  - {id: C20, rung: canary, tier: tier0, server: {argv: ["--max-ctx","4096","--pool-blocks","160"], formula: {page_size: 64, max_ctx: 4096, pool_blocks: 160}}}
  - {id: C21, rung: cheap, tier: tier0, after: [C20], server: {argv: ["--max-ctx","4096","--pool-blocks","160"], formula: {page_size: 64, max_ctx: 4096, pool_blocks: 160}}}   # perf-sweep 1K
  - {id: C22a, rung: scaled, tier: tier0, after: [C21], scale_of: C22, server: {argv: ["--max-ctx","4096","--pool-blocks","160","--max-concurrent","1"], formula: {page_size: 64, max_ctx: 4096, pool_blocks: 160, max_concurrent: 1}}}  # 1 session
  - {id: C22b, rung: scaled, tier: tier0, after: [C22a], scale_of: C22, server: {argv: ["--max-ctx","4096","--pool-blocks","160","--max-concurrent","2"], formula: {page_size: 64, max_ctx: 4096, pool_blocks: 160, max_concurrent: 2}}}  # 2 sessions
  - {id: C22, rung: full, tier: tier2, after: [C22b], server: {argv: ["--max-ctx","37888","--pool-blocks","1280","--max-concurrent","2"], formula: {page_size: 64, max_ctx: 37888, pool_blocks: 1280, max_concurrent: 2}}}  # full C13-class scenario
```

---

## 5b. Adversarial coverage checklist

Single copy. `plan` (design), `red-team` (testset mode) and `check` (review mode) cite this section and do not copy it. For every FE/ME/BF/PO testset each category below gets at least one case, or an explicit reason it does not apply.

- **transition:** for each state/mode the change adds or touches, a table-driven local test over (from-state x operation x mode). It includes re-applying an operation with a *different* mode/flag to an existing entry, and asserts the state after each step.
- **rollback:** every multi-step operation that can fail part-way restores the exact pre-operation state.
- **accounting:** every charged quantity is conserved across every tier/location move and every exit path (charge == release). Test at realistic sizes with the production default budget.
- **reentrancy:** for every callback or helper called under a lock, can it take the same lock (directly or through a callee)? Back the answer with a test or a cited proof.
- **back-compat:** every pre-existing entry point is applied to state created by the new feature.
- **default-config:** every acceptance passes with default knobs. A non-default knob appears only in an additional case, alongside its default twin; plan level 1 designs both. An acceptance case that adds a non-default knob without its default twin is HIGH. A twin red-team demands later is met by L2-RT extending a default-knob case or a new local case within `reserve_rt` (see Budget below).
- **cross-scope:** shared keys (session/path/id) are used by two clients or sessions.
- **tolerance:** any `tol_pct` > 10, or any provisional value, cites existing noise data (base/earlier run logs or a recorded perf sweep, by path) or has a tightening case; never add runs just to measure noise. A pass criterion that requires zero occurrences of a timing-dependent event (a timeout, a latch, a miss) cites a measured rate (log paths of the runs it comes from) or states a tolerance (plan decides which); with neither it is `DEMAND tolerance HIGH`.
- **perf-band:** a perf criterion is one-sided by default (a no-regression lower bound: faster than base passes); a two-sided band needs a stated reason for the upper bound. Its tolerance is derived from the spread of >= 2 base samples, or from an interleaved base/head run in the same invocation; a tolerance taken from a single base sample is a provisional value (see tolerance).
- **missing measurement:** a pass/evidence branch that accepts a missing measurement (`NOT_RUN`, skipped, unset, helper absent) is an implicit waiver and is not allowed; the driver exits 75 (INCONCLUSIVE) instead. Only `{waived: "<reason>", accepted_by: user}` waives a deliverable.
- **assumption:** an acceptance that depends on engine behaviour this task does not implement carries `ASSUMPTION` evidence (see "Assumption evidence" below). A claim about runtime behaviour that the design or a pass criterion relies on (an unchanged path stays correct under the task's new config, a config fits a capacity, a host or box precondition holds for the whole run, a counter, timing or error bound holds) has a row in plan.md's `## Runtime assumptions` block (top key `ra:`, rows `RA-<n>`; row form and plan duty in `.claude/agents/plan.md` Step 3); a claim with no row is an `UNVERIFIED` ASSUMPTION (`evidence: no RA row`). Red-team recomputes every `class: capacity` inequality from its `terms` and compares it with the inequality the enforcing code uses; one that fails, omits a term that code adds, or has a term with no `source` is `DEMAND assumption BLOCK|HIGH`. A `check: none` row whose reason is false is `DEMAND assumption HIGH`. Judgement only: existing categories, no keyword list, no pattern rule. A selected existing test suite is an assumption too: "it is green on target machine" is recorded as an `ASSUMPTION` with evidence, either static anchors (no `#[ignore]`, skip, blocked or known-hang markers in the selected tests) or a recent CI result by path; with neither, the case uses the per-test form of the next item. Evidence is never a base run before implement (§5c: the prep -> tier0 -> tier1 -> tier2 order is unchanged; a base run happens only on demand, when a failure needs it for diagnosis).
- **regression-per-test:** an acceptance of the kind "existing tests still pass / unchanged" runs through the shared per-test driver, `PYTHONPATH=.laiath/scripts python -m per_test_run run --kind cargo|pytest|ctest -- <cmd ...>` (`.laiath/scripts/per_test_run.py`): no fail-fast, one `PER-TEST <name> PASS|FAIL|SKIP` line per test, verdict FAIL when any test fails. There is no absolute exit-0 check over a whole package and no hand-written allowed-failure list: a test that also fails at base is not excused when the case is correct and the feature needs it; it is fixed too. `per_test_run.py compare <head.log> <base.log>` is diagnosis only (run on demand, never a verdict). Lint `regression-per-test` (§7d) warns on a `new: true` whole-package case that does not use the driver.
- **fault injector:** when the plan selects existing GPU tests, check them for tests that deliberately inject faults (a forced hang, a device reset, a device-lost); isolate such a test from the case that needs the rest of the suite, or record it as a risk with its local test. A plan checklist item, no lint.
- **fixture-safety:** every case that executes a fixture or driver that spawns processes (self- or mutual re-invocation, re-exec, any spawn loop, in any language, locally or on the GPU box through the exec wrapper) names in its case design the bound that makes it terminate by construction (an argument or counter in the fixture), and its pass rule cannot be met by a fork error or a timeout. Nothing stops such a fixture at run time: the harness case cap (from `est_min`) bounds wall-clock time only and is not a stop for a spawn loop, so the bound by construction is the only stop. A case that tests a recursion or spawn guard carries its own hard bound. `plan` designs it and `check` review audits it; red-team does not enforce it.
- **tier-methodology:** the testset follows §5c (tiers, order, shortest/fewest cases, no case for its own sake). A heavy tier2 case's `covered_early_by:` ids really exercise its basic failure modes, and every ULT row is complementary (§5c `ULT selection`).
- **config-matrix:** for each `CANDIDATE` of `python .laiath/scripts/config_candidates.py <task>` that the touched code branches on, a case for the non-default arm or a reason it does not apply. Plan records them in plan.md under `Config matrix` (one row per candidate id, plus an `unmapped` row when engine files are touched and `UNMAPPED-FEATURES` is above 0: case ids or `n/a: <reason>`; lint `config-dimension-uncited`, §7d).

**Scope intent in cases.** A case whose `required_by` names a must-do scope deliverable asserts evidence specific to the path that deliverable's `what` or `requires[].why` names (the event or value on that path under that trigger), not only the behaviour plan's design chose; a case that would also pass on a design that leaves that path out does not cover the deliverable. A gated path (a branch taken only when a trigger holds: a threshold, gate, fallback, retry or `auto` mode) is covered only by a case that reaches it through its natural trigger in the gate's default (non-forced) mode and whose pass rule reads both the raw trigger value (e.g. the score against the gate) and the branch taken; a run that forces the branch (`always`, `force`, a debug knob) is an extra case, like a knob twin, never the only cover. `red-team` reports such a gap as `DEMAND scope`, `check` as a coverage FINDING (a gated-path case whose driver does not print the raw trigger value is `evidence-condition-weakened`, check item 4).

### C-RT line format (`<task>/testset-redteam*.md`)

Producer: `red-team`. Consumers: plan level 2, the `implement` dispatch gate, `check`.

```
DEMAND <category> <BLOCK|HIGH|MED|LOW> RT-<id> | <case sketch: setup -> operation -> observable assertion> | basis: <file:line or plan §>
OK <category> | <existing case ids>
ASSUMPTION RT-<id> <claim> | evidence: <file:line | case id at rung canary | no RA row> | VERIFIED|UNVERIFIED
REVIEWED-CASES: <every testset case id red-team reviewed, space separated>
REVIEWED-WPS: <every wp/ brief id red-team reviewed, space separated>
```

The two `REVIEWED-` lines state what red-team saw; `validation_status.py redteam --verify --only plan` prints `RT-OPEN NEW <id> red-team` for a case or WP brief of the task that no `REVIEWED-` line of any `testset-redteam*.md` names (a delta red-team file adds its own lines), and `RT-OPEN REVIEWED-SET red-team` when a task created from 2026-11-09 on has a red-team file with neither line. An untagged `DEMAND` is HIGH. The file ends with a verdict line `VERDICT: <n> BLOCK, <n> HIGH, <n> MED, <n> LOW`. `REDTEAM-FAILED` appears only as the could-not-finish first line. `<category>` is one of the ten names above or `scope` (plan.md items vs `<task>/prd.md`, under a `## Scope review` heading; `.claude/agents/red-team.md`). A category or `scope` exclude row the red-team file does not cover is listed as `REDTEAM-INCOMPLETE cat:<category>` / `scope:D<n>` / `scope:C<n>`; `check` closes each with `RT-CLEARED cat:<category>` / `RT-CLEARED scope:D<n>` / `RT-CLEARED scope:C<n>` or a FINDING carrying it. Every category gets at least one `DEMAND` or `OK` line, so a skipped category is visible. At most 5 DEMANDs are BLOCK/HIGH (red-team severity budget, `.claude/agents/red-team.md`); `validation_status.py redteam` keeps the first 5 BLOCK/HIGH (BLOCK first, then file order) as `RT-DISPOSE` and lists the overflow as `RT-CHECKLIST` with its severity (`RT-CAP kept=<k> overflow=<n>`). `scope` DEMANDs are outside the budget and always `RT-DISPOSE`; so is each `UNVERIFIED` ASSUMPTION (`RT-SPLIT ... unverified=<n>`), which `--verify --only plan` closes only with a `verified: <file>:<line> <description>`, `probe -> V<nn>` / `extend V<nn>` (case must exist), `ra -> RA-<n>` (the RA id must exist in the `## Runtime assumptions` block; the answer to `evidence: no RA row` once plan adds the row) or `accepted risk: <reason>` row in plan.md. The verifier reads those rows only from the first `Red-team disposition` heading outside a code fence (`_REDTEAM_DISP_HEADING_RE`, `validation_status.py:8500`) up to the next heading of equal or fewer `#` (`_extract_plan_section`, `validation_status.py:8504-8541`, called at `:8779`), so a row above that heading or after that section ends does not count; the `verified:` cite is `<file>:<line>`, optionally in one pair of backticks (`_ASSUME_ROW_RE`, `validation_status.py:8498-8499`).

Required coverage `<category>` tokens on `DEMAND` and `OK` lines are the 11 literal `_RT_CATEGORIES` tokens: `transition`, `rollback`, `accounting`, `reentrancy`, `back-compat`, `default-config`, `cross-scope`, `tolerance`, `assumption`, `config-matrix`, `scope` (plus `DEMAND tier-methodology HIGH` when `.claude/agents/red-team.md` Prep tier triggers; §5b sub-guidance bullets — `perf-band`, `missing measurement`, `regression-per-test`, `fault injector`, `fixture-safety` — report under their parent `_RT_CATEGORIES` token such as `tolerance` or `assumption`, never as `DEMAND missing-measurement` or `OK perf-band`, which do not satisfy `_RT_CATEGORIES` coverage and leave `REDTEAM-INCOMPLETE cat:<category>`).
Runtime-assumption (RA) lines. `validation_status.py redteam <task>` also prints `RT-DISPOSE RA-<n>` for each RA whose recorded check result is `fail` or `inconclusive` (uncapped, like an `UNVERIFIED` ASSUMPTION); the result lives in `<task>/ra-results.json`, written by `validation_status.py ra <task>`. `redteam <task> --verify` prints `RT-OPEN RA-<n> plan` for such an RA with no valid disposition row, `RT-OPEN RA-<n> unrun` for a row with a check and no result for its current check, and `RT-OPEN RA-FORM plan <what>` for a malformed RA block or a case `ra:` id absent from it; each counts in `RT-VERIFY open=<n>`. Red-team itself never runs the RA checks and never judges a failed RA result.

### Red-team testset-mode procedure

After plan level 1 writes the testset, main dispatches `red-team` in testset mode (in parallel with the level-2 `research` dispatches); when it returns, main dispatches the plan L2-RT spawn in parallel with research. It reads prd/plan/wp/testset plus the code the plan touches, applies this section category by category, and writes `<task>/testset-redteam.md` in C-RT format (plus `<task>/claims/red-team-<slug>.yaml` for claims). When plan.md has a `## Runtime assumptions` block it also applies the 5b assumption and tolerance bullets to the RA rows and to every runtime claim of the Design text. When the block has rows with a check, main dispatches one execution agent for `validation_status.py ra <task>` right after plan level 1, in parallel with red-team, for any task type; the plan L2-RT spawn waits for red-team and for that execution agent. It edits no product code and no testset. If it cannot finish, its first line is `REDTEAM-FAILED <reason>` (reason >= 15 chars), followed by any partial C-RT lines.

### Plan "Red-team disposition" table

`RT-DISPOSE` demands (at most 5 BLOCK/HIGH, plus any `UNPARSED` line and every `scope` id) are dispositioned by the plan L2-RT spawn in a "Red-team disposition" section of plan.md: every `RT-DISPOSE` id becomes a case (a local unit case where possible), a rejection with a reason, or a user decision (an `RA-<n>` id, a failed or inconclusive RA check result: `RA-<n> | revise -> <WP<n>|§<x>>: <what>` (what changes in the design, >= 8 chars), `RA-<n> | blocked -> V<nn>[ V<nn>]` (each named case exists and carries `ra: [RA-<n>]`, so `run` refuses it with exit 5 `ENV-MISSING` while that RA is not `ok`) or `RA-<n> | user gap: <reason, >= 15 chars>` (headless: auto-decide, the row records Decision/Target/Rejected); the row starts with the RA id, then `|`, then the form; every case whose result depends on an `environment` RA lists it in `ra: [RA-<n>]`; a scope id: `in scope -> WP<n> / <case>`, `rejected: <file>:<line> "<what it shows>"`, `rejected: scope:C<n> <exclude|not_done> "<reason>"` or `scope-revision scope:C<n> "<reason>"` (a prd.md quote is never a refutation; see the forbidden counter-example in `.claude/agents/plan.md` L2-RT); headless runs use auto-decide, never a user decision). Every `RT-CHECKLIST` demand (MED, LOW and BLOCK/HIGH overflow) goes to the `check` review checklist: each is answered `RT-CLEARED <id> <evidence>` or a FINDING carrying the id. The `check` gate runs `validation_status.py redteam <task> --verify`.

**Budget.** The testset header carries `budget: {max_cases, reserve_rt}` (defaults 20 / 1): a case count, never time. Level 1 designs at most `max_cases - reserve_rt` cases. Levers: one case per test command with rows/evidence patterns, local over GPU, one cheap tier0 case per WP. L2-RT order: extend an existing case (`extend V<nn>` row) -> a new local case covering several RT ids -> a new GPU case; new cases <= `reserve_rt`; overflow is a `user decision` row. Never remove a designed case to make room. A case L2-RT adds carries `required_by:` (a PRD/plan R id, a spec section, or a test-design doc section `doc:<path>#<anchor>`; never an RT id). A demand is supported only when an AC or a test-design doc section backs it; one that names neither — stress/repeat, an extra perf point, a bench — is met by extending an existing case (a `REPEAT_RUN` loop, an evidence pattern or pass clause), rejected with reason `no AC`, or a user decision; never a new case. A missing default-config twin is not in that list: extend a default-knob case, or add a new local case within `reserve_rt`. L2-RT never edits `mandatory:` lists. `why` says what the pattern proves in one short clause; RT traceability lives in plan.md's disposition table (`RT-xx | extend V<nn> | ...`), not in `why`. Lint: `case-without-required-by` (non-exempt new case; warning before red-team, error after) and `case-text-verbose` (warning).

**Invariant checklist.** For every ME/FE/BF task `plan` also reads `.laiath/acceptance/_invariants.md` (axes A1..A9, invariant table, checklist questions, anti-waiver rule) and answers each line in plan.md. No lint depends on it.

### Fallback rule

The `implement` dispatch gate applies in headless and interactive mode to FE/ME/BF/PO tasks. It allows the dispatch when `testset-redteam.md` has a `DEMAND`/`OK` line, or a `REDTEAM-FAILED <reason>` line, or the ledger has a `red-team` item that is `completed` or `cancelled`. With a `DEMAND`/`OK` file and no completed `implement` item, it also needs `validation_status.py redteam <task> --verify --only plan` clean (a tool error allows, except when plan.md carries a `## Runtime assumptions` block or `<task>/ra-results.json` exists: then a tool error denies, naming the cause (`timeout` or `rc <n>`) and the command to run by hand; the same pre-implement wait covers `RT-OPEN RA-<n> unrun`, `RT-OPEN RA-<n> plan` and `RT-OPEN RA-FORM plan`). The RA part of the gate (a `## Runtime assumptions` heading plus its yaml fence, or `ra-results.json`) applies to any task type, MAINT included, as `implement-dispatch-gate.py` `_check_redteam` does. A re-plan that changes the `## Runtime assumptions` block re-runs `validation_status.py ra <task>` (one execution agent) and dispositions its new `RT-DISPOSE RA-<n>` ids before the next implement, also after the first implement has completed: the hook no longer enforces the wait then, the rule does. If red-team crashed or returned nothing, `REDTEAM-FAILED <reason>` or a settled ledger item lets implement proceed, and `check` review mode then owns the section 5b coverage review of the testset (it writes `FINDING ... <category>` lines).

---

## 5c. Test tiers and methodology (binding)

Single copy. `plan` (design), `red-team` (testset mode) and `check` (review) apply it with §5b. It binds FE/ME/BF/PO testsets; MAINT keeps its §2 row (tier0 may equal tier1/tier2).

**Tiers.** The order is always ULT -> prep -> tier0 -> tier1 -> tier2, with no override: a tier1 or tier2 case never runs while tier0 is red (`run` exits 4; `--force` does not override it). The tiers are defined once in §1 (Tier ladder).
- **ULT** (unit/integration tests): written by a WP as `## ULT` rows `| U<n> | requirement | design | est_min | command |` and run by the Build+ULT stage with the build; never a testset case. Most take under 1 min, none over 2 min; no long ULT. ULT is the first tier: it catches basic logic and contract problems. The `ult/*` taxonomy buckets (`ci/t1-unit`, `suite/t2-mock`, `conf/s586/renderer`, `suite/linux-perf`) are ULT (lint `ult-in-tier`).
- **prep:** e2e measurement cases that run before the tier0 sweep: any case a plan schedules before that sweep (measure-before-build, an earlier phase's prerequisite baseline) is `tier: prep` with `wp:`, never a tier1/tier2 case run by name. When a phased plan's earlier phase is proved by a prep case, the plan writes a per-phase Build+ULT stage brief `wp/WP-BUILD-ULT-<k>.md` and its dispatch order is that stage, then the execution agent for `run <task> --tier prep` (on the working tree, no commit first; the record is pending). A prep PASS is one-shot (§1 Tier ladder). Order inside a testset: a prep case may be `after:` another prep case only; tier0, tier1 and tier2 cases may be `after:` a prep case.
- **tier0:** e2e cases only (the `GPU E2E (with API)` bucket; lint `smoke-not-e2e`); each tier0 case est_min <= 5 (a `tier0 case est_min > 5` is lint B4); no tier-total cap for tier0, tier1 or tier2. tier0 is the second tier: it catches basic e2e problems (server start, flags, a short request on each new path, the driver's verdict path).
- **tier1:** e2e cases that are not heavy; they run after tier0 is green.
- **tier2:** e2e. Long cases (`cost: heavy`, `est_min` >= 20, perf pid) run last (the sweep orders them after the light ones) and exist only for a problem that needs a long run to trigger, named in their `latency_reason`; a heavy case is never the first case that can catch a basic problem, so it names `covered_early_by:` (below).

**ULT selection (every Build+ULT run, the first included).** A run executes U1 plus the selected rows only: the tests the change adds, plus the fewest existing tests that cover the code it changes. It never runs all rows, and never a whole collection estimated at >= 1 min. A row is selected or added only if it catches a failure earlier and more cheaply than tier0, tier1 or tier2 would; its requirement cell names that failure, or the case or tier it runs ahead of. For a harness/MAINT task with no testset the ULT rows are the proof and this test does not apply.
- Limits (inclusive): each row est_min <= 2 (a measured `secs` replaces the estimate); the selected rows total <= 5 min (U1 excluded). An existing test measured or estimated over 2 min is never a candidate.
- Harness-file edits (a path under `.claude/hooks`, `.claude/agents`, `CLAUDE.md`, `AGENTS.md`, `docs/harness`): the brief lists `python3 .claude/hooks/tests/run_tests.py --changed` and `python3 .claude/hooks/tests/run_tests.py --file meta/test_runner_manifest.py` as rows (about 170 s; lint `ULT-HARNESSROW`, warn-only); a harness ULT row over 2 min is `ULT-SLOW`, non-blocking.
- The repo-wide registry set (§8 rule 11) is never a ULT row and never part of a Build+ULT run.
- Empty selection: a brief may carry `## ULT` with one line `none: <reason>` and no rows; the stage still runs U1 and `validation_status.py lint <task>` (when the task has a testset). The doc-only skip is unchanged.
- Who selects: `plan` in the WP briefs (the stage brief holds U1 plus the WPs' selected rows, deduplicated); the FIX-brief author in the FIX brief; `debug` in its `rows` list. The stage never selects.
- Loop: the dispatch carries one line `ULT-ROWS: <tokens>`, each token `<stem>` (all rows of wp/<stem>.md), `<stem>/U<n>` (one row), `U<n>` (that row of the dispatched stage brief, key `U<n>`), `` `<cmd>` (<est_min>) `` (a free command) or `none`. After `FIX-READY:` main writes `ULT-ROWS: FIX<n>`; after a debug patch main copies debug's `rows` list. The stage reports loop rows with hyphen keys `<stem>-U<n>` and `X<k>`.
- Timing: the stage appends `secs <key>=<s>` per row to the round line; a row over 120 s is reported as `ULT-SLOW <key> <s>s`. It does not block, and it disqualifies the command from later selections.
- Accounting: `python .laiath/scripts/ult_rows.py <task> --brief wp/<stage brief> [--ult-rows "<tokens>"]` prints every key the stage must account for (U1 and the selected rows, `<stem>-U<n>`, `X<k>`, `LINT`). The stage reports each key once in one `### ULT rows` table, as PASS with the command as printed or `NOT-MINE: <why>`; a missing key blocks the stage stop.

**`covered_early_by:`** (optional case field, a list). A `tier: tier2` case (heavy: perf pid, `cost: heavy`, or est_min >= 20) names the earlier cases that catch its basic problems: each token is a tier0 case id of this testset or `<brief stem>/U<n>`, a ULT row in `<task>/wp/<stem>.md`. Lint `covered-early-by` (§7d, warning) checks the mechanical part; `plan`, `check` and `red-team` judge that the named ids really exercise the heavy case's basic failure modes (same server/flags start, a short request on the same path, the same driver verdict path). The list includes a tier0 case that runs the heavy case's own driver and verdict logic at HEAD on 1-2 targets (a pre-run under 5 min, `est_min` < 5; lint `covered-early-by` warns `not-own-driver` / `pre-run-too-long`); a list of only `<stem>/U<n>` ULT tokens warns `ult-only`, since new-code ULT alone does not exercise the driver. The pre-run checks the driver and its verdict path only, not the feature's long behaviour. When `debug` returns `REPRO-SMOKE`, `plan` appends the new tier0 case to the heavy case's `covered_early_by:`.

**Methodology.**
- **Coverage-driven.** The testset covers every pass criterion and every must-do scope item of the task; the plan coverage map names, per case, the R ids and scope D ids it covers, and an item with no case names the ULT row that proves it. One case may cover several pass criteria or scope items (rows or evidence patterns) to keep the case count down; merging stops where the merged case would break the per-case tier0 limit or rule 8, or where its single duration outweighs the case it saves. A criterion's run-time need (short, or needs a long run) is one input to the tier0-vs-tier1/tier2 choice: a criterion a short run proves goes to a tier0 case, one that needs a long run to trigger goes to a heavy tier2 case with `covered_early_by:`; the tier roles (Tiers above) are the other input. There is no tier-total cap for tier0, tier1 or tier2; run time is bounded by the per-case limits, `max_cases` and this balance, which plan, red-team and check judge under `tier-methodology`.
- The fewest and shortest cases that give the widest coverage; each problem is caught in the earliest tier that can catch it (basic checks short and early).
- No case for its own sake: every case is effective and necessary, naming the requirement only it proves.
- Balanced ULT / tier0 / tier1 / tier2 counts: breadth in ULT, a thin e2e tier0, the long scenarios only in tier2.

## 6. New-case procedure (prompt-reuse ladder)

**Reuse first.** A testset reuses existing cases (catalog rows, BFCL ids, in-repo tests listed in `workloads/tests_catalog.csv`) before adding any new one. A non-exempt `new: true` case (not a canary, not a driver selftest/replay) also declares `lands_at:` (the tracked repo file the test lives in after merge: `laiath/crates/<c>/tests/`, `laiath/crates/<c>/src/` or `workloads/`, never `.laiath/`, `.claude/`, an absolute path or `..`) and `enroll: ci|nightly` (the catalog `suite` it joins: `CI` / `Nightly`; the selector matches case-sensitively). A lib unit test under an existing `rust/<crate>` row joins CI T1 with no catalog edit (featureless, `--lib`); an integration test under `laiath-kernels/tests/` joins kernel-ult; no other crate test has a catalog path (lint `new-case-without-landing`). A test that lands in the repo but no quality-suite job runs keeps its `lands_at:` path with `enroll: todo-nightly` + `todo:` (>= 15 chars, the job/suite that must run it); it does not block the check gate and is listed by `python3 .laiath/scripts/pr_todo.py <task>` in the PR description's "TODO: enable in nightly" block (harness runs: the PR body, never the issue). `lands_at: none` stays for one-off checks only; a reason that describes a CI gap is flagged. The landing is chosen at L1. A one-off acceptance check that is not permanent coverage uses `lands_at: none` + `landing_reason` (>= 15 chars).

1. **Reuse an existing case unchanged** on a different profile (new `quant`/ci-profile only). No new prompt needed.
2. **New case, existing prompt**, cited as `<path>#<key>`. Sources: fixtures under `workloads/prompts/`; `workloads/perf-sweep/prompts.json#{1K..64K}` (catalog `input` uses `perf-sweep/prompts.json[1K]`); prompts of the `workloads/modelenable/` drivers; BFCL `BFCL_v4_<cat>.json` ids; for a BF task, the failing request pulled straight from the bug's trace/log.
3. **New prompt, only as a last resort**: a fixture file under `workloads/prompts/` (never inline in the yaml), with `prompt_source: "new — <why no reuse>"`; `check` audits the justification at the gate.

Registration reuses existing skills, it does not invent new plumbing: catalog
row + ci-profile + pytest via **S-584** `wl-catalog-add` (`suite` = `CI` for `enroll: ci`, `Nightly` for `enroll: nightly`); marker registration via **S-540** `wl-test-add-marker`; Rust T1/T2
stubs via **S-537** `wl-test-add`; wire-visible evidence via **S-556**
`evidence-driven-verification` Tier A. A new catalog row's `input` cites the
case's `prompt_source`; `implement` writes the registered
`workloads/tests_catalog.csv:<line>` back into the case's `anchors`.

**Replay fixture rule.** A new GPU case that runs a scenario driver has a local case that runs `validation_status.py replay <task> <case> --output <fixture>`, which prints `REPLAY <case> matched=<n>/<m> missing=[...]` and exits 0 iff every `evidence_required` pattern matches. The fixture is copied from a real `server.log` (an at-base run or an earlier GPU run), never hand-written; after a driver's first GPU run its checker/replay fixtures are refreshed from that run's `server.log` for later no-GPU replays; the fixture lives under `<task>/`, so the refresh never stales a GPU case and needs no re-run (that GPU run already checked the same log). The capture step is the execution agent's: right after the driver's first HEAD GPU run, the execution agent copies that run's `server.log` to the fixture path the replay case names and lists the copy in its report; no other agent captures it, and until it has run the replay case replays the committed seed fixture. A replay case that only reads recorded evidence (no GPU) is not an e2e case, so lint `smoke-not-e2e` refuses it in tier0 unless its `provenance.pid` is in the `GPU E2E (with API)` bucket (§7b); give it tier1, where it still runs after tier0 is green. `expect` values are informational in replay because fixture numbers are not real.

**Driver selftest rule.** WP-V ships a `--selftest` local case for every scenarios driver or checker of a non-local case. An HTTP driver's selftest runs the request flow against an in-process stub server whose bodies and content types are copied from the real handlers (cite file:line), never from another mock; checker fixtures are copied from real files or logs. HTTP drivers decode responses with a text-tolerant helper (a non-JSON body becomes `{"_raw": text}`); reference `.laiath/scripts/tests/fixtures/round7/http_client_ref.py`. `replay: skip` or `selftest: skip` plus a reason of at least 15 characters are the only exits.

**Embedding-path deps rule.** A case that launches `laiath-api` lists `laiath/crates/laiath-engine-base/src/model/utils.rs` (the embedding lookup) in its `deps`, so a fix to the embedding dtype arms stales the case. A launched GGUF whose `token_embd` dtype is not an `embed_lookup` arm is a plan blocker (plan.md "Comprehensive GGUF Inspection"), not a case to run and see fail.

**Prompt-length rule.** A case whose pass depends on prompt length (a perf point, a context-limit case, a cache-reuse case) carries a token-count assertion. The driver sizes the prompt by tokens: it counts the fixture with `laiath/target/release/token-count <gguf> --file <fixture>` (`skills/pipeline/token-count.md`), or, when that binary cannot be built on the generator box, calibrates chars per token on the real tokenizer and records the calibration in the case. The case's `evidence_required` includes the server's `prompt_tokens` line with an `expect` within the planned tolerance of the planned token count (§7a). A prompt sized by character count, with no `prompt_tokens` assertion, is a FAIL of this rule at red-team testset mode; `validation_status.py lint` does not check it.

**Assumption evidence rule.** An acceptance that depends on engine behaviour this task does not implement (a granularity, a reuse condition, a default) carries `ASSUMPTION` evidence in C-RT form: a cited code anchor, or a `rung: canary` case that measures the behaviour and runs before the scenario case (`after:`). If the evidence refutes the assumption, plan redesigns the *scenario* (setup, ordering, sizes) at the same or a stricter criterion; a criterion change after a FAIL goes through the integrity guard (§8). An `ASSUMPTION` or canary evidence line names the fallback behaviour the engine would take if the assumption is false and uses a signal that FAILS under that fallback; output equality alone is not enough when a cold/fallback recompute yields the same output, so use a path/counter/flag field the fallback cannot produce. An assumption about EXISTING engine behaviour is canaried before the scenario cases that depend on it (`after:`); a `new: true` canary runs at HEAD (`run --at-base` refuses it, exit 6).
