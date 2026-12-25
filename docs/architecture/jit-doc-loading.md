# JIT doc loading: design

Input: an audit of the existing doc-loading mechanism; its findings are restated here.

## 1. Problem in one paragraph
Today docs reach an agent over three channels (workflow slices by type, per-task `<agent>.jsonl` lists, hook-computed extras). The jsonl list is the only per-agent, plan-aware channel, and it is dead in practice: plan cannot write `*.jsonl` (`plan.md:36`, RC25), so plan writes prose and main must run `task.py add-context` by hand (`plan.md:703-705`); no gate forces it, `create` does not call `init-context`, and 0 of the 13+ tasks since 12-08 have a list . The list is append-only, per-task not per-stage, and its `Loaded:` line is never checked (1c). Docs carry no metadata and ~100 are unreachable (2.9-2.10). Separately, some "read nothing else" wording can make agents skip local research.

## 2. Principles
P1. Fixed load step, computed set. Every stage/card states one constant line (`LOAD:`); the doc set is computed, never enumerated in a card.
P2. Plan owns the judgement, in a file plan may write, read by the hook directly. No main hand-off exists to bypass.
P3. Everything injected is advisory and says so. The agent may search, grep and read any repo doc itself, and judges docs against code and runtime truth.
P4. Stale or conflicting doc found -> harness gap line, recorded by main.
P5. Fail visible: any resolver failure prints `LOAD-FALLBACK <reason>` and falls back to today's behaviour; never a silent empty injection.

## 3. Components

### 3.1 The fixed LOAD step (P1)
One line, identical in every agent card and every hook-built dispatch block:

`LOAD: python .laiath/scripts/doc_resolve.py --task <task> --agent <type> [--stage <s>] [--wp <WPn>]`

The hook (inject-subagent-context.py, PreToolUse on Agent) runs the resolver itself and pastes its output as the "Required reads" block, substituting the real `<task>`; so an agent gets the block even if it never runs the line, and may re-run the line (idempotent) after scope or WP change. `--task` is explicit, which also removes the `.laiath/.current-task` dependency (audit 1d, 2.15; see 3.8).

### 3.2 Plan-written cache: `<task>/context-plan.yaml` (P2)
Allowed by plan-write-gate (`.laiath/tasks/**/*.yaml`); no gate change. Plan writes it at L1 and rewrites it at the L2 decision spawn and on any re-plan. It holds hints and pins, not a full doc enumeration:

```yaml
schema: laiath.context-plan/v1
inputs: {scope_sha: <sha256 of scope/scope.json>, plan_sha: <sha256 of plan.md>, wp_sha: {<brief-stem>: <sha>, ...}}
topics: [kv-cache, mtp]                  # resolver query terms plan derived from scope components
globs:  ["laiath/crates/laiath-engine-base/src/model/**"]   # touched-path hints
stages:                                  # optional per-stage/per-WP overlays, keyed by agent
  implement:
    <brief-stem>: {pins: [{path: docs/features/hierarchical-kv.md, why: "this brief edits the KV tier", mode: read}]}
  debug:   {pins: [...]}
  default: {pins: [...]}                 # per agent, any stage
exclude: [docs/models/old-arch.md]       # plan knows it is off-topic here
```
`wp_sha` and `stages.<agent>` keys are brief stems (a stem `wp-a` resolves `wp/wp-a.md`); `inputs` is optional (a lite task has no `plan.md`; it may hash `plan-lite.md` as `plan_lite_sha`). Rules: pins are few (target <= 5 per agent/WP) and carry a `why`; topics/globs let the resolver add docs plan did not name. Hash fields make staleness mechanical (3.6). The plan card replaces the "list per subagent ... main registers with add-context" sentence (`plan.md:703-705`, `workflow.md:246-248`) with "write `<task>/context-plan.yaml`; main does nothing". Legacy `<agent>.jsonl` and `spec.jsonl` keep working as additive overrides (users/main may still `add-context`).

### 3.3 Doc metadata: sidecar first (input to the resolver)
`docs/_doc-index.yaml` (sidecar, incremental, no edit of the existing doc files; front-matter allowed later with identical keys, sidecar wins on conflict):
```yaml
- path: docs/features/hierarchical-kv.md
  class: normative|guide|reference-only|archive
  stage: [design, implement, check, debug]
  agent: [plan, implement, check, debug]
  task-type: [feature-enable, model-enable]
  topics: [kv-cache, tiering]
  paths: ["laiath/crates/laiath-cache/**"]
  requires: [docs/architecture/authoritative-architecture.md]   # one hop
  verified: 2026-12-22        # last human/agent check; shown to the reader (P3)
```
Seed: the ~20 docs already named by `context-types.json`, agent cards and `plan.md`; bulk-tag the rest by directory (3.7).

### 3.4 Resolver `.laiath/scripts/doc_resolve.py`
Inputs: `task.json` (type, current_phase), `--agent`, `--stage` (default from phase), `--wp` (brief `## Files` globs), `scope.json` component ids, `context-plan.yaml`, legacy jsonl, `git diff --name-only` (cheap, bounded), failing-path hits (reuse `get_loop_reads_lines`, `inject-subagent-context.py:604-633`).
Order of output (dedup by path, ordered): (1) plan pins for agent/stage/WP, (2) `class: normative` docs matching stage+agent+type, (3) score-ranked docs by topic and glob hits, (4) legacy jsonl entries, (5) channel-A `files:` still honoured until step 4 of migration (a `files:` entry is a path string for any agent, or `{"path": ..., "agent": [...]}` for only the listed agents). Caps: <= 12 paths; inline only when <= 4,000 chars, else `read`; total under the existing `TOTAL_INJECT_MAX_CHARS` (`:372-373`) and the 8,500-char hook cap (`context_size_guard.py:35-38`). Output rows: `path | reason | bytes | mode | verified`. A path that does not exist prints `MISSING <path>` (never silently dropped: audit 2.4). Truncation is printed, not silent.
Pure function of repo state (no network, no write), so it is testable by fixtures.

### 3.5 Advisory banner and gap rule (P3, P4)
Every block the hook or resolver emits starts with this fixed text (one constant in the resolver; the hook imports it):

`DOCS-ADVISORY: This list is a starting set, not a limit. Search and read any other repo doc you need (git grep -n, Glob). Docs may be out of date: judge each against the code and what actually runs; the code and measured truth win. If a doc is stale or two docs conflict, add a line to your report: HARNESS-GAP: <doc path>:<line> | stale|conflict | <what you saw, evidence file:line>. Main records it with gap_record.py add. Then print: Loaded: <paths you read>.`

Subagents cannot call `gap_record.py` for the shared file (main owns it, `CLAUDE.md` gap bullet); they return the line. A SubagentStop check (warn-only) greps the report for `HARNESS-GAP:` and writes a load-log row so main sees it in the notice; main runs `gap_record.py add` before the next dispatch. `verified:` dates in the index let the reader see age at a glance.

### 3.6 Refresh and staleness
Two layers, so freshness never depends on a person: dynamic part (topics/globs/scope/diff) is recomputed at every dispatch; pinned part is plan's judgement. The hook compares `context-plan.yaml.inputs` to current hashes of `scope.json`, `plan.md` and the dispatched WP brief; on mismatch it still injects (resolver output is fresh) and prints `CONTEXT-PLAN-STALE <which input changed>; plan must refresh pins`, and adds the item to the hook's notice that main sees. Triggers where plan rewrites the file: L1, L2 decision spawn, scope-revision/re-plan, TESTSET-WRONG/contract-wrong spawns, escalation resolution. A cheap validator `doc_resolve.py check <task>` (run by plan before return, same place as `--check-briefs`) verifies pins exist, `why` non-empty, hashes current.

### 3.7 Reliability (P5)
1. Reachability test (hook test, `run_tests.py --file`): every `docs/**/*.md` is selected by the resolver for at least one (type, stage, agent), or is cited by an instruction file, or has `class: reference-only|archive`. Starts with an allowlist baseline of the current orphans (exact count measured on the first run) and may only shrink (ratchet). Bulk tagging by directory: `docs/features/*` topic from `feature-registry.yaml`, `docs/models/**` reference-only, provenance/archive dirs archive.
2. Resolver fixtures: per (type, stage, agent) expected top docs; size-cap test; MISSING and truncation printed.
3. Index lint: unknown agent/stage values, globs matching no file, `requires` cycles, `verified` in the future.
4. Load log: hook appends `{ts, task, agent, stage, wp, docs[], mode, truncated[], missing[], fallback}` to the telemetry stream (events.ndjson; schema not yet investigated, define in Step 2). SubagentStop diffs the agent's `Loaded:` against required reads: warn first, block only on a missing `class: normative` read after two clean weeks.
5. Fallback: resolver exception/timeout (2 s) -> hook uses current jsonl + spec fallback + channel A and prints `LOAD-FALLBACK <reason>`; for implement/check an empty result prints `LOAD-FALLBACK empty` (today silent/).
6. Shadow mode first (migration 1): resolver runs log-only and the log records the diff against the jsonl list, giving real data before it becomes authoritative.

### 3.8 Worktree sessions
- `.current-task` is gitignored and per checkout, so a fresh worktree has no pointer: the hook must take the task from the dispatch (`--task` filled by the `SUBTASK:`/`WP-BRIEF:` path in the prompt: `<task>/wp/WPn.md` names the task dir) before the pointer, and the pointer only as last resort. Then a stale or foreign pointer  cannot load another task's list.
- `.laiath/tasks/<task>/` must exist in the worktree; the resolver resolves everything relative to `find_repo_root` (in `.laiath/scripts/doc_resolve.py`: nearest `.git` file or dir), reads `context-plan.yaml` from the task dir given, and prints `LOAD-FALLBACK task-dir-missing <path>` when absent. Tasks may or may not be tracked or copied into worktrees (see `docs/architecture/task-isolation-worktree.md`); doc_resolve must work with either.
- Docs themselves are tracked, so `docs/_doc-index.yaml` is present in every worktree.

## 4. Restrictive-wording sites (requirement 4)
Search: `git grep` over `.claude/agents`, `.claude/hooks/*.py`, `.claude/commands`, `.laiath/workflow.md`, `context-types.json`, `docs/harness`, `CLAUDE.md`, `AGENTS.md` for never/do-not/only/nothing-else read-or-load patterns. Result: the literal phrase the user remembers ("beyond the above, never read other instruction files") is NOT present in tracked text (not yet investigated: it may live in an untracked/user-global or dynamically assembled prompt; Step 4 adds a lint over the assembled hook output so it cannot return). Sites that exist:

| Site | Text | Verdict |
|---|---|---|
| `.claude/agents/claim-audit-dispatcher.md:28-29` | read only the block files named; "Never read any other file, the claim ledger included" | Legitimate: independent audit seat isolation (also `claim-seat-isolation.py:229`). Keep; add one clause "this binds the audit round only". |
| `.claude/hooks/claim-seat-isolation.py:229` | judge from own evidence pointers only | Legitimate (independence). Keep. |
| `.claude/commands/laiath/rules-reminder.md:22` | "Do NOT open any file while running this card -- not CLAUDE.md, not AGENTS.md, not docs, not code" | Legitimate for a 1-line self-audit but unscoped and injected text can leak into a longer session. Reword: "While emitting the one-line self-audit open no file; this limits this card only and never limits research or doc loading for the task." |
| `.claude/agents/kernel-implement.md:11-12` | "Loads only the kernel skills the design doc names by S-ID, never discovers others, never loads the global INDEX.md" | Legitimate for skill selection (mechanical translator, no design calls). Reword scope to skills: "skill discovery is closed; repo docs/code may be searched for facts; a doc conflicting with the design doc -> STOP and HARNESS-GAP". |
| `.claude/agents/kernel-design-impl.md:7`, `.laiath/workflow.md:110,118` | "Loads ONLY the kernel skill index" / kernel skills loaded only by that agent | Legitimate (keeps kernel knowledge off general context). Reword to "skill index" explicitly so it is not read as "no other docs". |
| `.claude/hooks/inject-subagent-context.py:599,696` | "Required reads (open each ... before acting ...)" | Ambiguous: reads as the whole allowed set. Replace the header by the 3.5 banner (starting set, not a limit). |
| `.claude/agents/plan.md:705` / workflow.md "Other agent types get no list" | no list for some agents | Reword: "no pinned list; they may search docs; resolver still applies where listed" after migration step 4. |
| `.claude/agents/plan.md:124` (header-only GGUF fallback), `debug.md:526` (do nothing else after writing entry) | about procedure/output, not doc loading | Legitimate, no change. |
Enforcement so it stays fixed: Step 4 adds a test that greps cards and the hook's assembled text for the pattern set (`never (read|load)`, `load nothing else`, `only .* files`, `no other (file|doc)`) against an allowlist of the legitimate sites above, each with a reason; a new hit fails the test.

## 5. Rejected alternatives
- Explicit doc list per step in cards (user rejected; rots).
- Let plan write `*.jsonl` (needs relaxing RC25 gate; wider blast radius). A yaml cache inside the allowlist needs no gate change.
- Main runs `add-context` from plan prose (current; unenforced,).
- Pure resolver, no plan input: loses plan's task-specific judgement (e.g. "Step 3 edits the KV tier"), contradicts requirement 2.

## 6. Work packages (incremental order; each ships behind shadow mode)
Registration, briefs and testset are for the follow-up plan spawn; this is the grouping.

| WP | Goal | Files | ULT rows |
|---|---|---|---|
| Step 1 | Resolver + index seed, pure function, `check` subcommand | new `.laiath/scripts/doc_resolve.py`, `docs/_doc-index.yaml` (seed ~20 docs), new `.laiath/scripts/tests/test_doc_resolve.py` | U1 `run_tests.py --file <manifest key of test_doc_resolve>` (fixtures per type/stage/agent, cap, MISSING, truncation, cycle lint) |
| Step 2 | Hook integration, shadow mode, banner, LOAD-FALLBACK, task-from-prompt, load log | `.claude/hooks/inject-subagent-context.py`, `.claude/hooks/tests/core_gates/test_core_gates.py` (+ new inject test), `.laiath/scripts/context_size_guard.py` only if caps change | U1 inject test file via `run_tests.py --file`; U2 `run_tests.py --changed`; U3 `run_tests.py --file meta/test_runner_manifest.py`; U4 `core_gates/test_silent_pass.py`, `option_pipeline/test_hook_message_contract.py` (hook edit rule) |
| Step 3 | Plan cache: schema, validator, plan card and workflow text, staleness message | `.claude/agents/plan.md`, `.claude/agents/plan-lite.md`, `.laiath/workflow.md` (lines ~246-248), new `.laiath/schemas/context-plan.schema.json` (or inline in validator), `.laiath/scripts/doc_resolve.py` (`check`) | U1 validator test; U2 `implement-dispatch-gate.py --check-briefs` unchanged-green; U3 harness `--changed` rows |
| Step 4 | Reword restrictive sites + wording lint | `.claude/agents/claim-audit-dispatcher.md`, `kernel-implement.md`, `kernel-design-impl.md`, `.claude/commands/laiath/rules-reminder.md`, `.laiath/workflow.md`, new wording-lint test under `.claude/hooks/tests/meta/` | U1 lint test (allowlist = section 4 table); U2 `run_tests.py --changed` |
| Step 5 | Orphan ratchet and bulk tagging | `docs/_doc-index.yaml`, new reachability test under `.laiath/scripts/tests/`, baseline file `.laiath/scripts/tests/doc-orphans-baseline.txt` | U1 reachability test (fails on a new orphan, passes on baseline) |
| Step 6 | Authoritative switch for implement/check/debug; `init-context` becomes no-op wrapper; add-context only for manual pins | `inject-subagent-context.py`, `.laiath/scripts/task_cmds.py:285-343`, `.laiath/scripts/task.py` | U1 hook test: no jsonl present -> block still injected; U2 task_cmds tests |
| Step 7 | Extend to research/red-team/plan/scope/runner and main SessionStart slice (replaces `context-types.json files:`); SubagentStop `Loaded:`/`HARNESS-GAP:` audit, warn-only | `.laiath/context-types.json`, `.laiath/scripts/context_load.py`, new SubagentStop hook or extension, `.claude/settings.json` registration (hook-governance rules apply) | U1 context_load tests; U2 stop-audit test (missing Loaded -> warn row, HARNESS-GAP line surfaced) |

Order: Step 1 -> Step 2 (shadow, collect data) -> Step 3 and Step 4 in parallel -> Step 5 -> Step 6 (only after shadow diff shows no regression) -> Step 7. Rollback: each WP is reverted by flipping the hook to "legacy only" (single constant), keeping `LOAD-FALLBACK` text.

## 7. Open items / risks
- not yet investigated: exact orphan count; telemetry event schema; whether prompt rewrites above 10,000 chars spill; `handle_send_message` read refresh (resume should rerun the resolver: include in Step 2); worktree task-dir tracking.
- Risk: sidecar drift (index lists a moved doc) -> `MISSING` printed + index lint in Step 1/Step 5.
- Risk: resolver over-injection -> caps and shadow data before Step 6.
- Open option set for main (T1+, not recorded by plan): block vs warn on missing normative reads after the warn period. Plan's pick: warn two weeks, then block for `class: normative` only; reversible by a constant.
