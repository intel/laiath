---
type: arch_decision
---
# Epic summary: analysis summary, orchestration modes, stage input/output

Status: design reference. Companion to `docs/architecture/capability-model.md`. Authoritative sources are the files named in each section.

## 1. Orchestration modes

`task_types.orchestration(task_dir)` derives the mode; it is never stored.

- `direct`: light task types (debug, doc, experiment); no scope stage.
- `epic`: heavy task whose children carry `meta.stage_id`; each stage runs as its own sub-session.
- `scope`: heavy task in one session with a sealed `scope.json`.

`task_types.default_mode(scope_json)` picks the default for a heavy task: `epic` when the confirmed roadmap has at least 2 stages, otherwise `scope`; a feature-enable (FE) roadmap (stages with `path`) defaults to `scope`, run as path mode (see Path mode below). An untyped task is heavy.

The user's answer is stored only when given: `epic.py confirm <task> --by user --mode epic|scope` writes `roadmap_confirmed.mode` in `handoff.json`; without `--mode` nothing is stored. `task_types.chosen_mode(task_dir)` returns `epic` when `handoff.json` has a non-empty `stages` list, `scope` when `path-handoff.json` exists, else the stored `mode`, else `default_mode`. `epic.py create` refuses an explicit `mode: scope` and an existing `path-handoff.json`; `epic.py path-start` refuses an explicit `mode: epic` and an existing epic. Headless runs take the default.

## 2. Analysis summary

`python .laiath/scripts/epic.py summary <parent>` writes `<parent>/analysis-summary.md` (at most 12 KB); `summary --check` reports drift against the sealed scope. Headings: Subject, Platforms, Directions, Stages, Acceptance, Research. A fenced json block `analysis-summary` (schema `laiath.analysis-summary/v1`) holds `subject`, `task_type`, `directions[]`, `stages[]`, `platforms[]`. For a feature-enable scope each path stage row also shows ` | path: <path> (<parts>) | score: <total>` and the summary lists `paths_dropped`; the summary stays within 12 KB. `epic.render_stage_context` injects only the stage's own row plus the stage titles (about 2 KB) into a stage child's session.

## 3. Stage input/output standard

Table `.laiath/stage-io.json` (schema `laiath.stage-io/v1`), checker `python .laiath/scripts/stage_io.py check <stage> <task-dir> [--kind consumes|produces|all] [--flag-only]`. Output lines: `STAGE-IO <stage> <consumes|produces> <id> ok|missing: <why>`; exit 1 on a missing predicate, `--flag-only` always exits 0.

| Stage | Title | Applies |
|---|---|---|
| S0 | typed entry | always |
| S0b | host readiness (consumes `task-type`, produces `host-ready`) | task uses a target box |
| S1 | platform profile | always |
| S2 | analysis | always |
| S3 | scope | always |
| S4 | analysis summary | always |
| S5 | epic create | epic parent |
| S5m | combined session (headless) | headless epic parent |
| S5p | path start | scope-carrying FE task with a path roadmap |
| S6 | stage start | stage child |
| S6p | path session start | path mode |
| S7 | stage plan L1 | always |
| S8 | implement WP | always |
| S9 | validate | always |
| S10 | stage exit | stage child |
| S10p | path session exit | path mode |

S5 produces `session-prompts` (`<parent>/session-prompts.md`, written by `epic.py create`).

S5p is run by `epic.py path-start <task>` (after `epic.py confirm <task> --by user` interactively): it produces `path-handoff` (`<task>/path-handoff.json`) and `path-prd` (`<task>/path-prd.md`). S6p consumes the prior handoff; S10p consumes `gate-clear` and produces `handoff-valid`.

S5m (headless only, in place of S5; interactive S5 is unchanged) is run by `python .laiath/scripts/epic.py merge <parent>`: it maps the scope `request_map` to the roadmap sessions, writes `<parent>/merged-prd.md` and then `<parent>/session-merge.json` (S5m produces `session-merge`), and binds the session's task pointer to the parent. The selected sessions are planned and done as one ordinary task in the current session; `epic.py create` is refused in a headless run.

Enforcement: the implement dispatch gate (consumes of S8), the SessionStart flag (`--flag-only`), and `epic.py stage-exit` (produces).

## Two sessions per stage

- Children: each roadmap stage has a quality child (`meta.session: quality`) and, unless skipped, a perf child
  (`meta.session: perf`) that starts after the quality child exits and takes its result as input. Strictly
  sequential: the next stage's quality child starts only after the previous stage's perf child, or its recorded skip.
- Skip rule: the perf child is skipped only when every capability of the stage has graph `perf_session: skipped`
  (pure feature gate: forward pass equals ar_decode); scope may flip a row, a flip to `skipped` needs
  `perf_session_quote`. Unsure stays required. Path stage skip rule: a path stage skips its perf session only when
  the stage itself carries `perf_session: "skipped"` with the user's verbatim `perf_session_quote`
  (`scope-path-perf-skip-noquote`); its `basis: ratio` entries then move to the quality acceptance and stay
  `passes: 2` and not waivable.
- Path mode: a feature-enable task in one session keeps the same two sessions per stage as entries of
  `<task>/path-handoff.json` (`laiath.path-handoff/v1`, written only by `epic.py`; entries have the v2 entry shape plus
  `start: {head, at}` and `perf_dir`), with no child tasks and no `session-prompts.md`. The cursor is the first
  entry not finished; `epic.py stage-exit <task> --commit <sha>` closes it and prints `PATH-NEXT <sid>/<session>` or
  `PATH-DONE`. The perf files of stage S<n> live in `<task>/paths/<sid>/`.
- Handoff v2 entries: per stage a quality entry, a perf entry or a skip entry, and perf shortfall / waiver fields.
- Base commits: the perf child's base commit is the quality child's exit commit; later stages follow the same chain.
- Perf miss and waiver: below the target the stage closes with the shortfall recorded. The target is decode
  75% (AR) / 65% (speculative) minus 1 per extra batch (max -10) of the tier-penalized roofline, and prefill 60% at
  the measured prefill clock (`roofline_basis.py` v2, S-311 `references/achievable-roofline-penalty.md`; `epic.py stage-exit`
  reads the recorded `PERF_RATIO` lines); the user may waive it with `epic.py waive` and their own words.
- Perf optimization offer: every perf session, met or missed, runs `epic.py perf-followup <child>` after the perf
  sweep as a per-case loop: each round takes one perf point, `profiling` ranks its hotspot, then the user answers
  run / next / waive / skip; rounds are recorded as handoff `perf.followup` (`perf.followup.rounds`). A perf session
  runs no `--at-base` run: its baseline is the first perf measurement before the first optimization round (round 1
  `before`, taken on the session start HEAD), and each round's `after` is compared to its own `before`.
  A missed target makes `stage-exit` refuse until the loop is finished. The loop ends after at most 5 prefill rounds and 5 decode rounds (outer loop only; the kernel_optimizer attempt budget inside a round is separate), after 3 consecutive rounds without an end-to-end gain (> 0.5% on the round's point), or on a declined / waived answer; while the target is missed, the unmet points are offered again. Each round implements one optimization batch with cost budget 1.0: it packs mandatory items (`skills/pipeline/laiath-optimization-mandatory-items.md`) and the round's perf point by cost (G0-G1 0.1, G2-G3 0.2, G4 0.5, G5-G7 1.0, non-kernel 0.5; a KO item is re-charged by its actual spend when it ends, so an early-stopped run frees budget for the batch), runs a light mini-test after each item, one full test at the end and bisect-reverts on failure (accuracy gate: `plan-epic-and-stage-modes.md` perf session, no BFCL inside a round); plan table `<task>/perf-batch-r<round>.md`, item G only rises across rounds, and the first round records a decision for every mandatory item (`skills/pipeline/laiath-kernel-reuse-levels.md` §3, §6). When the loop ends, `perf-followup` and `stage-exit` print `EXIT-REPORT` lines (per point: % of roofline, measured value, roofline value with penalty, target %; how to continue; a warning for points already at their target); main relays them verbatim and gives the penalty formula only when the user asks. The user may continue a finished loop with `perf-followup <child> --extend --quote "<words>"` (one more round per phase each time, recorded in `perf.followup.extensions`). A `run` answer is the request for the kernel_optimizer
  workflow (no separate confirmation; AGENTS.md hand-off duty (a)). A `waive` answer yields the automatic waiver. A `run` answer optimizes in the session:
  `epic.py perf-followup <child> --run-result integrated|not-integrated|reverted --commit <sha>` (or
  `--accept-regression`), then re-measurement and the next round; after the last optimization the perf child's
  result gate runs once on the optimization commit; a perf session never re-runs the quality child (correctness per
  round: kernel-design-impl review, R2R >= 2x, full-domain check, perf-point coherence check); `stage-exit` uses the new value, shows before/after and refuses a
  regression the user has not accepted. Keep rule at round close (`_keep_check`, medians of the round window's
  runs): the round's point needs >= 1.12x the last kept state (1.00-1.12 is a doubt); every other point needs
  >= 0.95x the last kept state and x S0 (0.88-0.95 is a doubt); a point at its target must stay at it. A fail on
  the first run drops the round; a doubt prints `ROUND-DOUBT` and asks for another run of the same case at the
  same commit (at most 3 runs, the median decides; still not keep at 3 runs is a fail).
- v1 epics (one session per stage) are unchanged.

## Session prompts

`epic.py create` writes `<parent>/session-prompts.md`: a table of the stage sessions (stage, session, path, score, task) and one fenced prompt per session. `epic.py prompts <parent>` rewrites it from the handoff; `stage-exit` writes it when absent and prints the next session's prompt. The user pastes prompt k into a new, empty Claude session after session k-1's stage-exit succeeded. The prompt runs `epic.py context <child>` first (exit 1 not a stage child, 3 missing S6 consume, 4 context not renderable), then `task.py start`, then the stage session flow: scope projection, plan L1, implement per WP, Build+ULT, validate tier0 -> tier1 -> tier2, check gate, (perf session: the offer via `epic.py perf-followup`, see Perf optimization offer above), `epic.py stage-exit`. A PR opened for the session (`epic.py stage-exit` itself pushes the branch (an epic is one worktree on one branch end to end, a convention not enforced by code; the remote and base come from `.laiath/worktree.yaml`) and opens it with `gh pr create` as its last step, warning-only and skipped without the configured remote (`worktree.yaml`), gh, a session branch or with an open PR or `LAIATH_NO_AUTO_PR=1`; with no authorization question; merge stays user-authorized) states the session's total elapsed time and cost and the epic total so far, read from the harness monitor `epic` section (`rows[focus].duration_s`, `cost_usd`, `cost_missing`; `total`), with the snapshot time; the keys are defined in `skills/governance/harness-monitor/reference.md`. The PR also names the single-file finish page: `epic.py stage-exit` renders `python skills/governance/harness-monitor/scripts/local_monitor.py --repo . --task <epic task> --once --single-file --out <session task>/monitor-final/index.html` and zips it to `<session task>/monitor-final/monitor-final.zip` on every successful exit (the exiting session's own folder, the page shows the whole epic; a failed render is a stderr warning, not a blocker), and main adds one body line `Harness monitor finish page: <path> (<size>); GitHub cannot attach html via gh, drag the zip into a PR comment to share.` A check gate that records `VALIDATION_FAIL` ends the session there, as an early exit: main runs no stage-exit, ends the run with the `TERMINAL VALIDATION-FAIL ...` line of `validation_status.py terminal <task>` as its last line, and the later sessions do not start. Path details: `docs/architecture/feature-enable-paths.md`.

## Epic test scope (epic-plan.json, epic-tests.json)

Mandatory cases (acceptance catalog entries, guards, `scope.user_tests`) are bound or deferrable (`.laiath/acceptance-catalog.json` `bind`; user tests carry the same field, default bound). A bound item runs in full and passes at its owning entry (`first`; a user test's owner is the first session of its kind) and is never deferred or replaced by a light rung: `bound-deferred` (create, validate-plan, validate, attach) refuses it, and a non-final stage-exit refuses a session whose bound item has not passed, recovered by running the item in that session and re-running stage-exit. Only deferrable items may be deferred to a later stage, never waived or dropped.

- `<parent>/epic-plan.json` (`laiath.epic-plan/v1`): one plan format for the harness and the external epic driver. Authored by `plan` (EPIC-PLAN mode): `epic`, `title`, `task_type`, `items[]`, `sessions[]` (`k`, `stage`, `session`, `caps`, `goal`, `acceptance`, `out_of_scope`, `tests: {tiers, run, defer: [{item, to, light}]}`). Computed by `epic.py validate-plan <parent> --enrich`, never by hand: `parent`, `plan_sha`, `mandatory[]`, `mandatory_sha`. Plain `validate-plan` is read-only (exit 1 prints findings, e.g. `tier0-missing`, `defer-dangling`, `mandatory-unplaced`, `waive-forbidden`).
- `epic.py create` (harness) or `epic.py attach <task> --plan <file> --k <k>` (external epic driver; allowed headless) writes `meta.epic_tests` into each child task.json: `{parent, plan_sha, mandatory_sha, k, stage, session, final, tiers, run, defer, plan_file, tests_file}`. `validation_status.py` reads only this key; no key means a non-epic task with unchanged behaviour. The child testset maps items to cases in `epic_items:` (b-schema).
- Gate: every stage needs tier0 and its `run` items fresh; the final stage also needs `<parent>/epic-tests.json` (`laiath.epic-tests/v1`) with `accepted: true` at the final HEAD. `epic.py tests <parent> [--final] [--write]` builds it; `--final` is a holder selector that runs every mandatory and placed case not fresh-PASS at HEAD (heavy cases included), not a plain `run --stale`. An early stop reports unrun mandatory items in `unrun`; the child lint `epic-bound-light` errors when the owning session maps a bound item only to light cases, and in the external epic driver flow (attach, no stage-exit) `session-finish` ends the session `failed` with reason `bound-not-pass` while an owned bound item does not pass.
- Without the parent dir (external driver workspace fallback) attach reads a session-local copy of the plan, `tests_file` is `<task>/epic-tests.json`, and `epic.py tests --plan F --sessions F` reads the external driver's sessions file.
- External driver, one format: session 0 runs `plan` with `EPIC-PLAN: <task dir>`; the driver validates the plan file through `epic.py validate-plan` and defines no plan schema of its own.
- Roadmap split: `sessions[]` follow `capabilities.roadmap_sessions(scope)` (stage x quality/perf, in order, skipped perf entries dropped). `not_done` lists the sessions cut by `--max-sessions N` as `"S<k>/<session>"`; a `caps` regroup against the roadmap needs `deviation_reason` (>= 20 non-space characters). `epic.py validate-plan` checks this against the scope roadmap also when no handoff exists (the external driver case), so a non-roadmap split is a finding.

## 4. Inputs that need the user

- HF input: `model_intake.py` builds no converter; the user supplies a GGUF (`--gguf`) or `--converter-cmd`, else exit 3.
- Roofline: MoE weight bytes need per-layer `expert_used_count`; the default pass threshold is 60% of the measured roofline basis (`roofline_basis.py`).
- Platform: a profile is `trusted: false` until a live run; the user confirms it (`platform_profile.py confirm`; in a headless run main runs it and it records `confirmed_by: headless-auto`); windows and linux targets are measured, a target os other than windows or linux is refused unless the user supplies the platform data.
