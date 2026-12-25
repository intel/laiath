---
type: reference
---
# Scope stage (up-front scope/research, structured artifacts)

Status: normative for the harness flow. Source design: the scope-stage design review.

## What it is

A separate stage, run by the opus `scope` agent, before `plan` level 1, and after the GGUF analysis stage on a GGUF task (the `plan` agent in GGUF-analysis mode writes `<task>/gguf-analysis.md` first; scope reads and cites it, never redoes it). If the GGUF changes after the analysis, recovery is: delete gguf-analysis.md, run the analysis spawn again, then re-run scope. It decides *what the issue requires* and writes `<task>/scope/scope.json` (schema `laiath.scope/v2`). Acceptance criteria are not part of it: design owns them. Reference-repo sync is not part of the stage; it runs in a prepare step of the headless run and the stage reads the synced snapshots.

## Why a separate stage

1. Separation of duties: the agent that designs (and pays implementation cost) must not also decide the requirement. A decision made before any design cost is known, which plan may not flip, removes the incentive to narrow.
2. Context cost: plan is spawned several times per task; reading reference repos inside plan is repaid on every spawn. A compact `scope.json` is read once per spawn.
3. `research` has no Bash (its `Write` is gated to its brief/notes and `claims/research-<slug>.yaml`); a named `scope` agent (`opus`, dedicated `scope/*.{json,md}` and `claims/scope-<slug>.yaml` scope) is detectable by `subagent_type` alone (gates, monitor) with no prompt regex.
4. A separate artifact is reviewable by the user before design and archived by a headless run.

## Schemas

### C-SCOPE (`laiath.scope/v2`)

Written only by the `scope` agent; validated by `.laiath/scripts/scope_validate.py` (`--print-schema` emits the schema; `--gate`, `--headless`, `--landed`, `--registry` modes). Fields: `schema`, `conclusions` (first key, see C-CONCL), `task`, `prd_sha256`, `revision`, `decision_log[]`, `produced_by`, `components[]` (`id C<n>`, `kind`, `source` quotes of prd.md lines, `decision include|exclude|needs-user`, `rationale`, `evidence`, `engine_refs`, `laiath_refs`, `deliverables[] D<n>`, `ref_research`), `non_requirement_lines[]`, `registry_proposals[] P<n>`, `reference_engines[]`, `reference_findings[] F<n>`. v1 files (`config_dimensions[]`, `open_questions[]`) stay readable. Every non-blank prd.md line is accounted for by a component source or a `non_requirement_lines` entry (wording-free completeness).

Gate rule: plan L1 needs validator exit 0, no `needs-user` component and no blocking open question. A `deferred` component or `conclusions.deferred` item does not block plan L1: it routes to `plan`, which settles it. Headless runs (`LAIATH_HEADLESS_GOAL=1`) never leave `needs-user` and write no route-user item: a component the issue asks for is `include`, logged as `by: auto-decide` and recorded as an assumption in the conclusions chapter. `scope_validate.py <task> --gate [--headless] --seal` writes `scope/scope.seal.json` (revision + digest of the scope-authored content); `scope-sealed-changed` / `scope-seal-missing` flag a later deletion or rewrite.

### C-CONCL (the conclusions chapter)

`scope.json conclusions` is the first key and the part later stages follow strictly: `must_do[]` (include components with their deliverables), `not_done[]` (exclude components with reason, the prd lines they rest on, and `no_dependency`: the recorded check that no must-do item needs them), `reference` (`used[]` finding -> must-do item and how, `not_used[]`, `conclusion`, which is `Nothing referenced - <reason>` when nothing is used), `assumptions[] A<n>` (what scope decided itself, marked so a human can correct it) and `conclusions.deferred[] Q<n>` (an item scope cannot decide, with a meaningful reason: `missing`, `why_scope_cannot`, `options`, `default`, and `route: design` with `design_will_have`, or `route: user` with `why_user_only`, interactive runs only). `plan` settles every deferred item and appends `plan_decision {choice, outcome, basis, by, revision}` to the item with Edit (never deleting or rewriting a scope-authored field); in every run plan decides each deferred item through the option pipeline (`laiath:auto-decide`) unless it is one of the four question kinds or a section 4 condition, which plan returns as `ask-user <d-id>: <question>` with its escalation record, and main never decides or answers a deferred item itself (main relays only an item that carries such a d- id, asking with that id; the "Questions to the user" bullet of CLAUDE.md owns the rule). Otherwise no decision is left to a later stage. plan copies the chapter; red-team and check verify conformance to it. The derivation (components, quotes, evidence, decision log) stays for review.

### C-PROP (`docs/features/platform-properties.json`)

Platform/model properties that are not registry features, as data (`id`, label, `kind`, `code_refs`, `applies_if`). The config interaction of a change is decided by plan, not scope: `.laiath/scripts/config_candidates.py <task>` lists candidates mechanically (feature-registry `evidence.code_refs` and property `code_refs` overlapping the files the plan touches), and plan's Config matrix names each candidate with covering case ids or `n/a: <reason>`.

### C-REF (reference engines)

Registry `.laiath/reference-repos.json` (`laiath.reference-repos/v1`): `repos[]` of `{id, url, branch, focus, enabled}`; adding a repo is one array element. The active registry is gitignored and generated per task or run (`ref_repos.py init` locally, a headless run's `REFERENCE_REPOS` parameter); the format is shown in `.laiath/reference-repos.example.json` (fake entries only). A bare link syncs the default branch, a `/tree/<branch>` link that branch; `focus: []` is the default (whole repo). Each task pins the registry it used at `<task>/scope/reference-repos.json`, and `scope_validate.py` checks `searched` repo ids against that pin only; an empty pin (`repos: []`) allows `skipped` with a reason. `.laiath/scripts/ref_repos.py sync` keeps immutable per-sha shallow snapshots `<cache>/<id>/<sha>/` plus a `CURRENT` pointer, under a lock, and writes `reference-repos.lock.json` (`laiath.reference-repos-lock/v1`). A failed repo keeps `CURRENT` (`status: stale`) or is `missing`; sync never fails the build. `scope.json reference_engines[]` copies the lock; `reference_findings[]` records per component what design can borrow (`borrowable yes|partial|no`, `laiath_counterpart`). Plan disposes each borrowable finding in a `Reference borrow` row.

## De-coupling from engine features

| Concern | Mechanism |
|---|---|
| Which engine features exist | data: `feature-registry.yaml` and `platform-properties.json`; no feature list in harness code or agent docs |
| Is the issue fully accounted for | scope stage plus mechanical line accounting (`scope-line-unaccounted`), no keyword regexes |
| Did design keep the decision | structured compare of plan Scope rows (`C<n>`) with scope.json ids: `scope-decision-flipped`, `scope-component-uncited`, `scope-deliverable-uncited` |
| Config matrix completeness | `config-dimension-uncited`: candidates come from `config_candidates.py` (plan side), not from scope.json |
| New engine concept | `registry_proposals[] P<n>` (else `scope-engine-unregistered`); plan lands each in its registry (`registry-proposal-unlanded`); `scope_validate.py --landed` at the check gate; the proposal lands as a registry or property entry. No code change at any step; a task created at or before `SCOPE_STAGE_SINCE` without scope.json prints `scope-legacy:` (rc 0) under `--landed`, the same cutoff the monitor's `scope-legacy` row uses |
| Kind label | the scope agent's call, checked by path against the `platform-properties.json` `engine_roots` (`scope-kind-mismatch`) |

Every check has a matching duty in the agent that must satisfy it (scope.md, plan.md, red-team.md, check.md); see `.claude/agents/plan.md`.

## Components, evidence and dependencies

- Title unity: line 1 of the prd (or of `scope/request.md`) is a requirement line, never a non-requirement line. Every title part is covered by a title-sourced deliverable whose `what` starts with the quoted part; one deliverable never spans several title parts.
- `requires`: each deliverable answers "if the other part were dropped, would this one still achieve the issue's goal?" as `requires[]` rows (`on` = the needed deliverable's D id, never the deliverable's own id or its own component id; a D id of the same component is a valid `on`, and "same component" is never a `requires_reason`; `why`; `evidence`) or `requires: []` with a `requires_reason`. Parts that need each other share one component.
- Line-class conflict: a line cited as evidence (`evidence`, `requires[].evidence`) is a requirement line and cannot also be listed as a non-requirement line.
- Evidence conditions: a driver evidence line prints only under the condition its case `why` states in fields and values the driver reads (mechanically checkable); a weakened condition is the `evidence-condition-weakened` finding and is never DEFERRED.

## Mandatory scope and on-demand research

- Heavy types (model-enable, feature-enable, untyped) always run scope before plan L1; a light type has no scope stage; the recorded task type is the reason, not a skip line. A task without prd.md is scoped from `<task>/scope/request.md` (line 1 `# <task title>`, then the request text), which the scope agent treats as the prd.
- Reference research is decided per component: `done` (at least one reference finding cites the component), `none-found` (with `searched`), `not-needed` (with a reason; `searched` too on an engine component) or `skipped` (only when every repo is missing from the lock status).
- Eager sync decision: keep the Prepare sync every run. Reason: the user asked for the latest sync each run; a sync on an unchanged branch is one `git ls-remote` per repo and reuses the `<id>/<sha>` snapshot, a moved branch costs one `--depth 1` clone in Prepare before the claude session (not inside a stage's tool budget), and every other container reads the cache read-only, so readers never race a writer. Lazy sync would need a rw mount and the host lock inside the resolve container.

## Gate and metrics rules

- Fail-closed gate: any error while validating scope (validator raises, no session-bound task, no scope.json) denies the plan L1 dispatch; it never allows.
- `searched` lives under `ref_research`; every component whose research is not `done` is judged by red-team as `scope:C<n>`.
- One `token_efficiency` rule (C-MET2): a single function `hra_lib.token_efficiency(run)` (billable tokens from transcript usage, each agent once; rework = `debug` agents plus `plan`/`scope` agents spawned after the first `implement`), called by the monitor; `flow.json` `rework` flags are graph data only.

## Metrics

Measured per run by harness-monitor (`collect.py`, `problems.py`, `flow.json` node `scope`) and `hra`:

- `stages.<node>`: `{calls, wall_s, cost_usd, tokens: {input, output, cache_read, cache_create}}`; `wall_s` is the union of activity intervals.
- `billable(a) = input + output + cache_create`; cache_read is excluded (priced lower, dominated by context reuse).
- `token_efficiency = 1 - rework_billable / total_billable`, where rework = activities on nodes marked `rework: true` plus plan/scope spawns after the first implement. Range [0, 1]; 1 = no token spent redoing work. Companion `cost_per_gate_case = cost_usd / cases PASS at HEAD`.
- Scope cost: `scope_cost_usd`, `scope_wall_min`, `scope_revisions`, `plan_l1_calls`, `replan_count`.
- Problems: `scope-revised-after-plan`, `scope-missing-at-plan`, `scope-over-budget` (more than 60 scope calls).

Saving case: scope.json carries per-component LAIATH anchors, which cuts plan L1 exploration, and an avoided re-plan or audit FAIL from a scope miss costs more than the scope stage itself.

## Mark pass

On an ME task or a feature-enable task that loads its own weights and whose input names no GGUF, the scope agent runs a mark pass before the GGUF analysis: it writes the `gguf_analysis` key and `scope/gguf-input.md` (the candidate GGUF repo ids and files and the proposed one) and stops with `GGUF-ANALYSIS-NEEDED`; it does no other scope work. The mark pass does not run step 0 (machine facts); the full pass after the analysis runs step 0 and regenerates `scope/machine-facts.json`, so there is one probe per full pass and no conflict between the two. `scope_validate.py <task> --mark` checks what the pass leaves: scope.json holds only the key `gguf_analysis` with a value of the schema enum, and `scope/gguf-input.md` names at least one candidate (repo id and `.gguf` file name), the proposed one, and the line `which GGUF: main/user to confirm` when more than one candidate remains; a full scope.json fails it. Without `--mark` the validator exits 1 on the stub (not a complete scope.json); that exit is expected, so validate the stub only with `--mark` and run `--gate` after the full pass.

## Stage projection

A stage child (the task has a `parent` or `meta.stage_id`) does not decide scope again: it projects the parent's rows (rule `stage-projection`, owner text in `.claude/agents/scope.md`). Its components are the stage's capabilities, every one `include`, the count equal to the stage capability count; rows are copied verbatim from the parent and no state is flipped; the child scope.json carries no `capabilities` and no `roadmap` keys. A path stage child has one include component per `feature_modules` entry. A child that re-decides a row, or drops one, fails the stage gate. Deferred placement: a later-stage item is a capability row `deferred` with a stage and its component stays `include`; a `conclusions.deferred` item exists only for a component with `decision: deferred` (owner text in `.claude/agents/scope.md`).

## Frozen request

`scope/request.md` is frozen after the first scope run: it holds the request as the user gave it and nobody edits it later, so the line accounting and the seal stay valid. A fact the user gives after that run goes into `scope/request-addendum.md`, written by main with the date and the fact verbatim. Scope reads it on the next run and records each fact it uses in `conclusions.assumptions` (an addendum line is not a prd line and is not line-accounted).

## Machine facts

Scope step 0 writes `<task>/scope/machine-facts.json` (schema `laiath.machine-facts/v1`) with `python .laiath/scripts/machine_facts.py <task>`, under a child subtask registered with `--parent <scope SUBTASK id> --owner scope --kind design`. The file records per fact a status (`known` or `unknown`), a summary and its source; an unknown fact stays unknown and the file is never edited by hand. Plan copies the summaries into `## Machine facts` and the lint `machine-facts` checks them against the file.

## Title source (C-TITLE)

The C-TITLE rules read the title only when `prd.md` line 1 is an ATX H1 (`# <title>`); a headless launcher's `--issue-body-file` path writes that line, the `gh issue view` fallback does not, and then the title rules are silent.
