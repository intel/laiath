---
description: Design the prep/tier0/tier1/tier2 validation-testset.yaml case list with provenance, ladders, and pass criteria.
---

# Validation Test Set — design the tier0/tier1/tier2 case list that proves a task works

> Design (not run) the set of cases that prove a task's change works: pick
> existing catalog/BFCL/ModelEnable cases with
> provenance, specify any genuinely new cases (reusing existing prompts
> wherever possible), split them into **tier0** (the short e2e gate, run after
> every implement/fix iteration) and **tier1/tier2** (every other case, run once
> tier0 passes, gate the task; tier2 = the long cases). Owned by `plan` at Design time; persisted as
> `.laiath/tasks/<task>/validation-testset.yaml`; executed by the execution agent (rule: docs/harness/executor-vs-runner.md);
> gated by `check`/`task-done-audit`. This skill designs and records the
> test set — it does not itself run cases (that's S-568/S-561/S-571/S-590/
> S-586, delegated to in §8).

**Slash command**: `/laiath:validation-testset`

---

## 1. When to use / roles

Use this at Design time for any task with observable behaviour, perf, or a
bug to reproduce — Feature-Enable, Model-Enable, Bug-Fix, Perf-Opt tasks (see
§2 for the full task-type table; pure refactor/harness/docs/CI tooling with
no intended behaviour change is `MAINT`, which this skill still classifies
but requires no new cases).

| Duty | Owner | Output |
|---|---|---|
| Classify task type | main agent in brainstorm (PRD `## Task Type`); `plan` may correct | prd.md |
| Design test set: pick existing, specify new, split tier0/tier1/tier2, provenance, pass criteria | `plan` (opus) writes `.laiath/tasks/<task>/validation-testset.yaml` itself (allowlist enforced by the `plan-write-gate` hook) | `.laiath/tasks/<task>/validation-testset.yaml` |
| Wire into gate: pin the testset for check and implement | `plan` writes it into `.laiath/tasks/<task>/context-plan.yaml` (main does not author that yaml) | `context-plan.yaml` pins; check.jsonl reason `Validation` → Ralph loop requires `VALIDATION_FINISH` (no code change) |
| Build new cases, write anchors back | `implement` via S-584/S-540/S-537/S-556 | repo changes + yaml `anchors` |
| Stamp commit/fingerprint before dispatch | the execution agent (`validation_status.py stamp <task-dir>`) | `.validation-stamp.json` |
| Run tier0, then tier1, then tier2 | the execution agent (one case list per dispatch, serialized) | raw per-case report + artifacts |
| Append one result per case | the execution agent (`validation_status.py append <task-dir> <record>`, no interpretation) | `validation-runs.jsonl` line |
| Rebuild derived status | the execution agent (or main agent) once dispatch completes (`validation_status.py build <task-dir>`) | `validation-status.json` |
| tier0 verdict per iteration | `debug` (every FAIL/INCONCLUSIVE; raw artifact paths), then its `NEXT:` line | fix |
| Final gate: `validation-status.json` `summary.gate_ready`, perf judged | finish is mechanical on `summary.gate_clear` at HEAD (`check-gate-enforcer.py`); the result gate `CHECK-MODE: gate` is skipped and runs only to record a terminal `fail` after `debug` `CANNOT-FIX`; the code gate (`CHECK-MODE: review <sha>`) emits `GATE-REVIEW-CLEAR <sha>`; `task-done-audit` cites `validation-status.json` | `gate` |
| Design alignment | `check` review also audits the realized test set | |

**Tier ladder (defined once; every other place cites it).** The testset `tier:` field names the tier of a case:

- `prep` = a one-shot e2e measurement that runs before the tier0 sweep (measure-before-build, prerequisite baselines of an earlier implement phase). It declares `wp:` (the WPs it needs; it may run once those have completed implement items, while later-phase WPs are pending or unregistered), carries `est_min` and `latency_reason` when long (no tier0 5-minute cap), and runs with `run <task> --tier prep` (no `AD-HOC-SWEEP:` line). It is one-shot: one PASS record at any commit satisfies it; later commits that touch its deps do not make it stale, `--stale`, `--remaining`, `--tier` sweeps and `impact` never re-run it, and the result gate accepts its PASS at its own commit. Lint `prep-wp` and `prep-after` (§7d) bind it.
- `tier0` = the short e2e gate (est_min <= 5 each; §5c); run after every implement/fix iteration.
- `tier1` = every other case that is not heavy.
- `tier2` = the heavy cases (a `suite/perf` pid, `cost: heavy`, or `est_min` >= 20); lint `tier-declared` ties a declared `tier1`/`tier2` to that rule.
- Order: ULT -> prep -> tier0 -> tier1 -> tier2, one `--tier` call each (`run <task> --tier prep` when the testset has prep cases, then `run <task> --tier tier0`, then `--tier tier1`, then `--tier tier2`; `--tier all` selects every case), the next call only after the previous one exits 0.
- Legacy read only (legacy names are still accepted in old testsets, status files and `--tier`; nothing writes them): legacy `smoke` = tier0; legacy `full` = tier1 or tier2 by the heavy rule above.
- Do not rewrite tier names in a testset that already has run records; legacy names are permanent there (a tier edit changes the def hash and opens a def: integrity item).

The task argument of every `validation_status.py` subcommand is the repo-relative path `.laiath/tasks/<task-name>`. For the numbered `prep -> tier0 -> tier1 -> tier2` gating rules (1–11), read `.claude/commands/laiath/references/validation-testset-a-gating-and-design.md`.

---

## 2. Task types (5; a task with multiple types is the union of their rows)

| Type | Means | Mandatory case classes (tier1/tier2) | tier0 must contain |
|---|---|---|---|
| **FE** Feature-Enable (engine/API/kernel behaviour, incl. kernel FE at task level) | new/changed observable behaviour | (a) ≥1 case per coverage aspect; S-556 Tier A evidence if wire-visible; (b) regression neighbours: catalog rows sharing the task's `feature` tag **and** target profile/model family (plan records the cap + rationale); (c) T1 touched crates as WP `## ULT` rows (not testset cases, §5c); (d) **perf sweep, mandatory**: every ctx point of the target model's `CASES_*` table (`test_perf_sweep.py:39-95`); (e) **API ladder** (§5a, mandatory for any GPU E2E/served-API case): `rung: canary` + `rung: cheap` (1K) + `scale_of` scaled-down sub-cases for any complex live scenario | 1 case/aspect (e2e), canary + cheap rung + scaled-down scenario sub-cases (§5a); perf points are `tier: tier2`; see §5 rule 9 |
| **ME** Model-Enable | new arch / GGUF / re-quant | (a) S-586 all three tiers; (b) S-590 2a, 2b-1, 2b-2, 2c (row5 only for a perf change on a model with a committed baseline); (c) perf sweep: optional for Model-Enable (existing `CASES_*` or new rows via S-584 reusing `perf-sweep/prompts.json`, if included); (d) workload e2e subset: only if the issue's acceptance criteria name it; otherwise ModelEnable 2a, 2b-1, 2b-2, 2c + S-586 suffice (precedent: the Qwen3.8 workload subset); (e) one thinking-default case (see Thinking in the request); (f) BFCL only when the request names it (catalog `bfcl` is opt-in: `acceptance_catalog.select` never returns it; add it through scope `user_tests`); (g) `target.guard` and `mandatory.guards`: the model-bound guards (acceptance_catalog.py guards, selected by tag) are mapped to cases in the first stage's testset only; a GGUF-add task must map every applicable guard (agents/plan.md Step 3b) | S-586 Tier A, 2a (~11s), (renderer golden = a WP `## ULT` row), one WL-01 case if (d) applies; perf points are `tier: tier2`; see §5 rule 9 |
| **BF** Bug-Fix | defect fix | (a) **repro case** (the failing case, or a new case reusing the failing request/fixture); (b) neighbours sharing `feature` tag; (c) T1 touched crates as WP `## ULT` rows; perf 1K+8K only if the decode/prefill hot path was touched | repro case (always) + 1 neighbour |
| **PO** Perf-Opt | perf change incl. profiling → kernel-perf-optimization | (a) perf sweep every point on affected profile(s); (b) quality guard S-590 row5 + 2c; (c) neighbours; (d) kernel R2R ≥2x stays with `kernel-design-impl` (referenced, not duplicated) | hotspot's ctx point + Row 5 |
| **MAINT** refactor/harness/docs/CI tooling | no intended behaviour change (S-556 Tier C) | T1 touched crates; `ci/gpu-smoke` stage cases if runtime code touched; harness-only changes use their own validators (`check_index.py`, `pytest --collect-only`, `workloads/ci-profiles/resolve_run_case.py --dry-resolve`). No new cases. A no-testset MAINT task whose `laiath/**`/`workloads/**` diff is a token rename declares `<task>/maint-rename.yaml` (`from`, `to`, `decision`); `required` then recomputes the diff from git and prints `MAINT: rename-only <from>-><to>: <n> lines in <k> files vs <base> (decision <d-id>)` (exit 0), else `MISSING`. | tier0 may equal tier1/tier2 |

Score-floor case (a pass rule that is a score floor on model output, e.g. the S-590 2c MCQ case): give it the `model_limit:` block and the `MCQ-ROW` / `MCQ-SUMMARY` driver output (`f1_samples` at least 80) of `skills/test/modelenable-tier-run.md:46`. Without them a floor miss cannot be told apart as model limit or engine bug (debug returns it as TESTSET-WRONG).

Epic child (task.json `meta.epic_tests`): a bound item (`.laiath/acceptance-catalog.json` `bind`) runs in full at its owning entry and is never deferred, only a deferrable item may be deferred to a later stage per `meta.epic_tests`, and none is waived or dropped; the testset maps it in `epic_items` (b-schema `epic_items:`).

---

## 2a. Machine selection (S-591 enforcement L7/L8/L9)

Every case gets a `machine: gpu|local|any` field (§7a). D4 (locked): plain
CPU unit tests run `local`; anything whose result depends on device
numerics/perf — kernel ULT (`-p laiath-kernels`, `--features sycl`, esimd
tests), GPU bench, GPU E2E (served API) — must run `gpu`, on the GPU machine
designated for that run (env-configured). Never
`any` when the case's pass criterion depends on device behaviour; `any` is
only for cases that are genuinely indifferent to which machine ran them
(e.g. a pure git/yaml check).

When `machine` is omitted, `validation_status.py` defaults it from the
case's taxonomy bucket (§7b) + `run.cmd`: `ult/GPU bench (non-API)` and
`GPU E2E (with API)` always default to `gpu`; `ult/kernel` defaults to `gpu`
iff `run.cmd` matches the gpu signature regex below (else `local`, since
that bucket mixes plain CPU T1 unit tests with kernel/sycl ULT); `harness`
defaults to `local`; anything else defaults to `any`.

```
_GPU_SIG_RE = r"--features[= ]\S*\bsycl\b|-p\s+laiath-kernels\b|esimd|LAIATH_TEST_GPU=1|tests_e2e|/v1/"
```

`validation_status.py build` enforces this as a guard, not just a default: a
case with an explicit `machine` value outside `gpu|local|any` (e.g. a `GPU`
typo), an explicit `machine: local` or `machine: any` whose `run.cmd`
matches `_GPU_SIG_RE`, or a `GPU bench`/`GPU E2E` bucket case not marked
`machine: gpu`, is a `machine_error` — listed in `validation-status.json`'s
`machine_errors` and forces `summary.gate_ready: false`, exactly like
`unclassified_case_ids`.

`machine: gpu` cases run through `validation_status.py run`'s probe-then-
sync-then-exec protocol — never hand-run over ssh/docker exec (that
produces no `validation-runs.jsonl` record and can't gate anything; see §8).
The protocol is configured by env (set per the GPU mode); every preflight failure records `INCONCLUSIVE` with an
`inconclusive_reason` (§7c) instead of executing:

| env | meaning |
|---|---|
| `LAIATH_GPU_EXEC` | wrapper taking the command as one arg (`local` = run directly). Unset → `no-gpu-exec`. |
| `LAIATH_GPU_MACHINE` | machine label recorded as the run's `machine` (defaults to `gpu`). |
| `LAIATH_GPU_PROBE` / `LAIATH_GPU_EXPECT` | probe command (default `sycl-ls`) run via EXEC, and regex (default `level_zero:gpu`); first matching line = `device`, cached per machine+commit in `.validation-stamp.json`. Probe fails/no match → `no-gpu`. `LAIATH_GPU_PROBE` is read by `run`'s device probe and by the kult remote route's probe (run through `LAIATH_GPU_EXEC` in a login shell, `docs/harness/repo-wide-ult-gate.md`, "Remote GPU"); the kult probe only counts the lines matching the regex (`grep -c -E`, at least 1) and does not cache, so the regex must be valid in both Python `re` and ERE; `validation_status.py probe` runs `gpu_env_probe.sh` through EXEC and ignores it; on an image-toolchain box the env probe is wrapped through the SYNC hook's `EXEC` line. |
| `LAIATH_GPU_SYNC` | optional local command, given the case command in `LAIATH_CASE_CMD`; must print `SYNCED <sha>` (≠ `LAIATH_SYNC_COMMIT` — HEAD, or the verify snapshot commit for an uncommitted scope — or missing → `remote-stale`) and may print one `EXEC <cmd>` line that replaces `run.cmd` on the remote; also given `LAIATH_TASK_DIR` (the case's task dir, repo-relative, so SYNC can ship gitignored task files); on `remote-stale` the sync output is saved as the run's `artifact` (`runs/<case>-<ts>-sync.log`) and its tail printed to stderr. |

The command then runs as `$LAIATH_GPU_EXEC "export LAIATH_TEST_GPU=1; export LAIATH_VALIDATION_ROLE=head; <cmd>"`; a `run --at-base` run exports `LAIATH_VALIDATION_ROLE=base LAIATH_VALIDATION_BASE=<base sha>` instead.
On the GPU box itself (local iGPU), set `LAIATH_GPU_EXEC=local` and `LAIATH_GPU_MACHINE`; the oneAPI and render-group wrapping of the whole `validation_status.py` call is in the execution-agent cards (`.claude/agents/runner.md`, Linux Bring-up & Execution Wrappers item 2; `.claude/agents/executor.md` shares it).
An exit-0 log matching a known GPU-skip message → `gpu-skipped` (the GPU case of the
general self-skip rule below: any other self-skip signal is `env-skipped`); then
`evidence_required` applies as usual. Independently of all env (D3), a
`machine: gpu` case whose `run.cmd` contains `cargo test` must declare at
least one positive `evidence_required` pattern (`<name> \.\.\. ok` or
`test result: ok\. [1-9]`), else it is recorded `no-positive-evidence`
without executing.

**Capability gate (gate:).** A case whose command exercises code with a runtime capability gate (a CPU feature, a device, an OS, a feature flag, a core count) records the gate plan read: `gate: {at: <file:line>, needs: <capability>, fact: <machine fact id[.field] | RA-<n> | none>, skip: "<regex>"}`. `at:` is an existing `path:line` in the repo, `needs:` is non-empty, `fact:` is a machine-facts id, an `RA-<n>` or `none`, `skip:` (optional) is the regex of the gate's skip print and compiles. Lint `gate-record` (error) checks the form; `gate-fact-unknown` needs `ra:` for a fact recorded `unknown`; `skip-unobservable` fires when `skip:` is set and the cmd runs `cargo test` without `--nocapture` (or `--show-output`) or filters through `grep` that keeps neither `SKIP` nor the skip text. A run whose output carries a self-skip signal (the `skip:` regex, a `SKIP:` line, a runner skip outcome) is never PASS: it is INCONCLUSIVE with `inconclusive_reason: env-skipped` (`gpu-skipped` for the GPU print on a `machine: gpu` case), the log gets `SKIP-REASON <line>` and the record `skip_reason`. `run --remaining` leaves a fresh env-skipped case out and prints `ENV-SKIPPED <id> reason=<skip_reason>`; `promote` lists a former PASS the same way and still refuses (no waiver). The route is `debug` -> `NEXT: plan <id> — TESTSET-WRONG <gate file:line> env-skipped` -> plan places the case on a box that satisfies the gate; a placement edit changes the case key and the case runs again. `validation_status.py skipcheck <log>` reads any log the same way.

A live scenario reproduced from a quality run (e.g. a batch of ad-hoc curls
against a running server) must become a case whose `run.cmd` starts the
server and drives a script with `evidence_required` on the *observable
effects* — prefer reusing an existing e2e pytest/WL fixture; otherwise
`plan` writes the request sequence + expected effects under the case's
`scenario:` key and `implement` writes
`.laiath/tasks/<task>/scenarios/<id>.py` (emitting `SERVER_ARGV`, `PHASE`, and `[case] TIMEOUT <detail>` on driver timeouts per §5a). Ad-hoc curl/ssh exploration during
design is fine; it is never itself evidence for the gate.

---

## Reference Modules (Read on Demand)

- **`.claude/commands/laiath/references/validation-testset-a-gating-and-design.md`** — candidate pool + enumeration (§3), provenance ID scheme (§4), `prep -> tier0 -> tier1 -> tier2` gating rules, tier0 heuristics (§5), API ladder & driver contracts (§5a), adversarial coverage checklist & C-RT disposition (§5b), test tiers & ULT selection methodology (§5c), and new-case prompt-reuse/replay/selftest procedure (§6).
- **`.claude/commands/laiath/references/validation-testset-b-schema-and-lints.md`** — `validation-testset.yaml` v1/v2 schema, `validation-status.json` & `PERF_RATIO`/`summary` contracts, `validation-runs.jsonl` pending/promote rules, and full `validation_lint.RULES` catalog (§7–§7d).
- **Lite testsets (`task_type: [FL]` or `[DL]`; §7d, `.laiath/workflow.md` Lite Tasks).** Six lint rules bind them: `lite-type-mismatch` (exactly one lite token, matching the task's type), `lite-tier` (tier0 only), `lite-cases` (at most 10), `lite-time-cap` (top-level `time_cap: {case_min: 1..15, total_min: 1..30}`; each `est_min` within `case_min`, their sum within `total_min`), `lite-perf` (no perf-sweep, perf pid or `cost: heavy` case) and `lite-not-e2e` (FL only: every case GPU E2E on `machine: gpu`, or `harness/unit` for a harness-product task with no `laiath/` dep; no `cargo test` or ULT-bucket case; DL is not checked).
- **`.claude/commands/laiath/references/validation-testset-c-execution-and-gate.md`** — execution-agent loop, `REPO-ULT`, protected-path/integrity guard, runner brief template, gate checklist, anti-patterns, and sibling skills (§8–§11).
