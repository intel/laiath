# Development Workflow

> Based on [Effective Harnesses for Long-Running Agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)

---

## Table of Contents

1. [Quick Start (Do This First)](#quick-start-do-this-first)
2. [Workflow Overview](#workflow-overview)
3. [Session Start Process](#session-start-process)
4. [Development Process](#development-process)
5. [Session End](#session-end)
6. [File Descriptions](#file-descriptions)
7. [Best Practices](#best-practices)

---

## Quick Start (Do This First)

### Step 0: Initialize Developer Identity (First Time Only)

The developer name is the output of `git config user.name` (when that is empty, use `agent`); when `get_developer.py` reports no identity, main runs `python3 ./.laiath/scripts/init_developer.py "$(git config user.name)"` itself without asking the user. It creates `.laiath/.developer` (gitignored); the hook creates `.laiath/workspace/<your-name>/` on use.

### Step 1: Understand Current Context

The SessionStart hook injects the current state in `<current-state>` (the output of `python3 ./.laiath/scripts/get_context.py`); run that script only to refresh it (`--json` for JSON).

### Step 2: Read Project Guidelines [MANDATORY]

**CRITICAL**: Read guidelines before writing any code. This project has no
`.laiath/spec/` guideline tree — read
`docs/architecture/authoritative-architecture.md` for architecture context
before coding.

---

## Workflow Overview

### Core Principles

1. **Read Before Write** - Understand context before starting
2. **Follow Standards** - [!] **MUST read `docs/architecture/authoritative-architecture.md` before coding**
3. **Incremental Development** - Complete one task at a time
4. **Record Promptly** - Update tracking files immediately after completion

### File System

```
.laiath/
|-- .developer           # Developer identity (gitignored)
|-- scripts/             # See `ls -R .laiath/scripts/` for the current,
|                        # authoritative file list — this tree is not
|                        # reproduced here because it drifts as scripts are
|                        # added (core entry points: init_developer.py,
|                        # get_developer.py, task.py, get_context.py, common/)
|-- workspace/           # Developer workspaces (skill-usage log, created on use)
|   +-- {developer}/     # Per-developer directories
|-- tasks/               # Task tracking
|   +-- {MM}-{DD}-{name}/
|       +-- task.json
+-- workflow.md             # This document
```

### Harness gaps and pausing

A standing rule for every task of every type, interactive or headless; no prompt has to ask for it. When an instruction or a tool (a rule, a step, an agent or tool description, a hook message, a script) is missing, wrong, contradicts another one or cannot be reached, and the agent had to decide, guess or work around it, that is a harness gap.
Record it at the moment it is hit, never at the end of the task, as one row in `.laiath/tasks/<task>/harness-gaps.md`. Main writes every row with `python .laiath/scripts/gap_record.py add` and checks the file with `python .laiath/scripts/gap_record.py check <file>`; a subagent returns its gap in its reply and main writes the row (`plan-write-gate` lets `scope` and `research` write only their own artifacts, not this file).
When a gap is fixed or found blocked, update its row in the same turn with `gap_record.py close` or `block`; a row left `open` after its fix is a defect. A subagent that fixed a gap names its row id and evidence in its reply; main then runs the command.
**Hook blocks:** a hook that blocks or denies your call is a hook event even when its text says it is not an error; the third block by the same hook in a task, and every pause or task end, run `python .laiath/scripts/gap_record.py scan-denies --events .laiath/telemetry/events.ndjson --task <task dir> --write` (it never blocks) and review each row it wrote; a hook failure you saw yourself goes in the `## Hook errors` table with `gap_record.py hook`.
An empty `## Hook errors` table at a pause is correct only when no hook blocked in the task. `docs/harness/gap-recording-guidance.md` owns
everything else (row fields, evidence tags, the hook-error table, the self-audit, the README written at a pause), `CLAUDE.md` step 19 owns when
a run may pause on ordinary steps, and `docs/harness/pause-rule-policy.md` owns gap-driven stops. Waiting is a state, not a step: a closing
line that says you are waiting on, or will wait for, a result names a live agent id or background command id that exists now (check ListAgents
or the process list first), whether or not tool calls ran in the turn; with nothing live the line is an announced step, the Stop hook blocks
it (S8), and the next action that needs no wait is taken in the same turn. This workflow restates neither file.

---

## Session Start Process

### Step 1: Get Session Context

The current state is injected at session start (`<current-state>`); see Quick Start Step 1.

### Step 2: Read Development Guidelines [!] REQUIRED

**[!] CRITICAL: MUST read guidelines before writing any code.**
This project has no `.laiath/spec/` guideline tree — for architecture
context, read `docs/architecture/authoritative-architecture.md`.

### Step 2.5: Consult Harness & Knowledge Base

**[!] Before coding, check relevant skills and knowledge:**

```bash
# Browse knowledge base (architecture, specs, reports)
ls docs/architecture/ docs/harness/ docs/features/

# Browse the global (non-kernel) skill manifest index
cat .harness/INDEX.md

# Check state machine rules (query-before-code)
cat .harness/state_machine.yaml
```

> **Kernel skills are split out.** `.harness/INDEX.md` no longer lists the
> SYCL-ESIMD kernel skills (kernel-basic / kernel-specific / kernel-toolchain).
> They live in **`.harness/INDEX-kernel.md`** (entry point
> `skills/optimization/kernel_optimizer/skills/kernel/kernel-developing/SKILL.md`) and the kernel skill index is loaded **only** by the
> `kernel-design-impl` agent — see the routing rule below. Do NOT `cat` the
> kernel index from a general agent; dispatch the work instead.

**Routing rule — SYCL kernel design & implementation:**
All SYCL-ESIMD kernel design and implementation
(`laiath/crates/laiath-kernels/sycl/…`) MUST be dispatched to the
`kernel-design-impl` agent — not `implement` / `check`. That agent
loads only the kernel skill index (it still reads any other repo doc it needs), keeping kernel knowledge off the general context
path. This is enforced at dispatch time by the
`.claude/hooks/kernel-routing-gate.py` PreToolUse hook (it denies an
implement/check dispatch whose prompt is about SYCL/ESIMD kernel work and
tells you to re-dispatch to `kernel-design-impl`). Detection is intentionally
broad (sycl/esimd tokens, the kernel source path, OR any `laiath-kernels/sycl`
`.cpp`/`.hpp` filename), so it can occasionally over-block genuinely non-kernel
work that merely mentions SYCL (e.g. host-side Rust glue). If that happens, add
the marker **`[kernel-routing:override]`** to the dispatch prompt to bypass the
gate.

**`debug` is exempt from this gate — diagnosis always goes to `debug`, kernel
or not.** Root-cause/diagnosis work is a different concern from design/
implementation authorship: `debug` carries the most debug-specific knowledge
(the debug decision tree, the reproduce → rank → confirm → fix workflow) and
routing a kernel-shaped symptom around it to satisfy this gate wastes a
diagnosis pass and tokens for no benefit — the gate exists to stop
`implement`/`check` from *authoring* kernel source, not to stop `debug` from
*diagnosing* it. `debug`'s own scope boundary (see `debug.md`) already
restricts it to READ-ONLY on kernel source: it may rank root-cause hypotheses,
add temporary env-gated diagnostic instrumentation, and even validate a
candidate fix mechanism via a host-side probe, but the actual kernel-source
fix/design still goes to `kernel-design-impl` once `debug`'s diagnosis is
confirmed (see the Kernel Issue-Debug Workflow in `kernel-design-impl.md`).

**Skills structure** (yaml manifests; the kernel families are now indexed by
`.harness/INDEX-kernel.md`, the rest by `.harness/INDEX.md`):
```
.harness/skills/definitions/
  kernel-basic/      — ESIMD, DPAS, HW info, LSC, nbarrier   ┐
  kernel-specific/   — GEMV, attention, MoE, topk, SDP, GEMM ├ INDEX-kernel.md
  kernel-toolchain/  — build, profiling, testing, integration┘
  inference/         — GGUF forward, model internals, UMA
  meta/              — model-match
  tooling/           — feature/perf test harnesses, benchmark fairness, incident triage
  commands/          — /laiath:* slash-command skills (process/meta tools)
```
Category-to-skill-count is not reproduced here (it drifts) — run
`cat .harness/INDEX.md` for the current per-category counts and rows.

**Skill-usage discipline (applies to every agent and both indexes):**

When you load a skill, present it as a short **contract** instead of scattered
prose — all three lines come straight from the skill's yaml, nothing new to
maintain:

- **START** ← the skill entry: `id` / `source` / `description`
- **SUPPORT** ← its `prerequisites.skills` + `prerequisites.knowledge`
- **CHECK** ← its `prerequisites.tools` (the `cargo build`/`cargo test`/… commands
  that verify the work)

Then: **If you pulled a skill into context but never called it, state why in one
line.** This keeps both indexes
honest about what is actually used. The contract renders identically for a skill
from `.harness/INDEX.md` or `.harness/INDEX-kernel.md` — the yaml fields are the
same. (The `kernel-design-impl` agent already self-applies this for kernel skills.)

**Code review after writing** (enforced by PostToolUse hook):
```bash
/laiath:code-review    # Architecture compliance check
```

### Step 3: Select Task to Develop

Use the task management script:

```bash
# List active tasks
python3 ./.laiath/scripts/task.py list

# Create new task (creates directory with task.json)
python3 ./.laiath/scripts/task.py create "<title>" --slug <task-name>
```

---

## Development Process

### Task Development Flow

```
0. Host bring-up (Linux target, only when machine facts show the box lacks the toolchain or GPU runtime, or the task has not run on this box before)
   --> main dispatches ONE execution agent (rule: docs/harness/executor-vs-runner.md) before the first build or GPU step, to check the Linux build prerequisites listed in `.claude/commands/laiath/build-laiath-api.md`
       (base tools, GPU runtime, oneAPI, Rust; installs follow `docs/setup/PREFLIGHT_GUIDE.md`;
       there is no submodule to initialise: llguidance/toktrie come from crates.io)
   --> a step that needs root on a box where `sudo -n` is refused is reported as `ENV-MISSING <item>: <command + error>` (the form `debug` uses) and main routes it to a test-environment fix; the task does not plan around a toolchain that is not installed.
       Sudo route: no agent asks for, stores or types a sudo password; the root-only steps are written as one script of the root-only steps in a scratch directory and handed to the host owner, who runs it; a box where `sudo -n true` succeeds needs no handover
   --> a Windows target skips this stage
   --> a PDF renderer (for reading paper PDFs) is a host package, not an agent tool: install it in this stage as a host action and confirm it first
       (`Read` without `pages` comes first); without it a paper is read from its abstract page and the model repo's README

1. Create or select task
   --> python3 ./.laiath/scripts/task.py create "<title>" --slug <name> or list
   --> after creating the working branch (`feat/<slug>` in the task's worktree) and before the first task commit, run `python3 ./.laiath/scripts/task.py set-base-commit <task-dir>`:
       it records the task's base (the code before its changes); nothing captures it automatically, and a skipped step makes base reads stop `BASE-STOP branch-changed`
   --> every rebase of the task branch, the pre-merge one included, runs `python3 ./.laiath/scripts/task.py set-base-commit <task-dir> <onto sha>` in the same step, before any further validation or gate;
       rebase happens only before merge unless the user asks earlier, and only while unpushed and before evidence cites the SHAs, with an old-to-new SHA map kept in the task dir; merging upstream into the task branch is not supported

1b. Scope — scope agent (opus), before Design: establishes what the issue requires (components include/exclude/needs-user, deliverables, reference-engine findings) and writes .laiath/tasks/<task>/scope/scope.json (laiath.scope/v2); acceptance criteria are left to Design.
    Validate with python3 ./.laiath/scripts/scope_validate.py <task-dir> --gate; on a GGUF task (the task input names a `.gguf` file, or scope marks an ME / own-weights task) the GGUF analysis stage runs first
    (`plan` agent in GGUF-analysis mode writes <task>/gguf-analysis.md; main never writes it) and scope reads and cites it; otherwise main dispatches scope first, and the plan L1 dispatch is denied until it exits 0 (design: docs/harness/scope-stage.md).
    Heavy types (model-enable, feature-enable, untyped) always run scope before plan L1; a light type has no scope stage (light: debug, doc, experiment, general; no fixed pipeline: main orchestrates the agents the work needs;
    only model-enable and feature-enable (engine work) run the fixed pipeline; a pr-review task, the type for reviewing an external PR, is neither light nor the enable pipeline and runs its own fixed review pipeline R0..R6 with `scope/pr-scope.json` instead of `scope.json`, see PR Review Tasks);
    the recorded task type is the reason, not a skip line; a task without prd.md is scoped from <task>/scope/request.md (line 1 `# <task title>`, then the request text).
    Main never answers or auto-decides a deferred scope item (`conclusions.deferred`): deferred items do not block plan L1; `plan` settles each in plan.md and writes its decision back into scope.json;
    plan decides each deferred item through the option pipeline (`laiath:auto-decide`) in every run, unless it is one of the four question kinds or a section 4 condition (the "Questions to the user" bullet of CLAUDE.md owns that rule),
    which plan returns as `ask-user <d-id>: <question>` with its escalation record; main relays only such an item, asking with that d- id, and re-spawns plan with the verbatim answer; every other plan question is decided and recorded, never relayed
   --> paper-only ME request (a paper URL, no `.gguf` input, no prd.md): main writes `scope/request.md` from the request text and dispatches `scope` first; scope's mark pass writes `scope/gguf-input.md` (candidate GGUF repo ids and files, the proposed one) and stops `GGUF-ANALYSIS-NEEDED`;
       main picks the GGUF from the candidates against the request, records the choice and its reason in `scope/gguf-input.md` and records the pick with `decide.py record` (it does not ask the user which one; questions to the user are owned by the "Questions to the user" bullet of `CLAUDE.md`),
       then dispatches `plan` with `GGUF-ANALYSIS: .laiath/tasks/<task>`; the dispatch also lists the size family (when one model is offered in several repos or files, such as the vendor repo, GGUF repos, sibling quants and an mmproj, every repo with its file list, so the analysis covers the family and not one file)
       and the source precedence for vendor facts that disagree (GGUF metadata and tokenizer keys first, then the vendor's config and serving code, then model-card prose, then README prose; a disagreement is written as a Risk with both quotes and is not settled silently);
       scope then runs again and cites `gguf-analysis.md`. The paper is read by `research` (it holds the web tools; scope and main have none and no PDF reader): main dispatches `research` with `RESEARCH-READ:` on the paper URL and saves the returned notes to `scope/paper-notes.md`;
       with no web tool or PDF renderer the notes say `paper body: unread` (installing a renderer is a host action, see Dependencies and access)
   --> mark pass: main's first scope dispatch on a paper-only ME says "mark pass" (never a full scope); check what it leaves with `python3 ./.laiath/scripts/scope_validate.py <task-dir> --mark`
       (exit 0: stub plus `scope/gguf-input.md` with candidates, the proposed one and, for several candidates, the line `which GGUF: main/user to confirm`); `--gate` is for the full pass only
   --> before the first scope dispatch main runs `python .laiath/scripts/ref_repos.py status`; on `"registry": "missing"` or an empty registry it does not ask the user at intake:
       it uses the reference repos the request or prd names, runs `ref_repos.py init` with them, and with none named scope records `ref_research: skipped` and the task proceeds (questions to the user are owned by CLAUDE.md)
   --> model-enable: the weight licence is a precondition recorded in the plan:
       record it, proceed, and ask the user only when the licence forbids the intended use (questions to the user are owned by CLAUDE.md)
   --> plan Scope rows cite component ids (C<n>) and never change a decision; a plan narrowing of a must-do deliverable or a rejected red-team scope row needs file:line evidence against the scope.json rationale,
       a scope:C<n> exclude or not-done decision, or a scope-revision item (never a prd.md quote), and check judges it against scope.json; changing scope = re-spawn scope
   --> research-only tasks (`meta.workflow: "research"`) follow the Research Flow below instead and run no scope

2. Design — plan agent: implementation plan + validation test set (/laiath:validation-testset, S-591); plan writes .laiath/tasks/<task>/validation-testset.yaml itself; plan.md opens with an R->WP->case table;
    main agent: mirrors the R->WP->case table into task.json meta.wps before dispatching WPs (so context compaction cannot drop requirements) —
    two-level: plan L1 (plan.md + skeleton briefs `wp/WP<n>.md` + testset) -> main registers briefs (`subtasks.py add --brief --est-calls`) -> research (model sonnet) fills Facts for WPs est >= 30 or > 2 files ->
    one execution agent runs the cards' test commands at base -> plan L2 splits any WP re-estimated > ~50; each implement dispatch cites exactly one `WP-BRIEF:` (implement-dispatch-gate.py)
   --> Read docs/architecture/authoritative-architecture.md and relevant K-articles
   --> plan writes `.laiath/tasks/<task>/context-plan.yaml` itself (at level 1, at the level-2 decision spawn, and on re-plan, TESTSET-WRONG, contract-wrong and escalation resolution): topics, path globs and at most 5 pins per agent/WP, each with a `why`; plan runs `python .laiath/scripts/doc_resolve.py check <task>` before it returns; main registers nothing by hand
       (every dispatch gets one fixed line `LOAD: python .laiath/scripts/doc_resolve.py --task <task> --agent <type> [--stage <s>] [--wp <WPn>]` and the resolver's advisory doc list; the hook warns `CONTEXT-PLAN-STALE` when scope.json, plan.md or a WP brief changed since plan wrote the file; legacy `<agent>.jsonl` and `spec.jsonl` entries, added with `task.py add-context`, stay supported as additive manual overrides)

3. Implement — code + any new cases (S-584/S-540/S-537), anchors written back; an `implement` on a WP brief builds and tests nothing
   --> Build+ULT stage: after the last WP reports, main dispatches ONE `implement` on `wp/WP-BUILD-ULT.md` (the Build+ULT stage); it builds once, runs U1 and the ULT rows selected for the change (validation-testset §5c `ULT selection`), fixes mechanical failures in place and logs to `<task>/build-ult.md`.
       It stops when a round's failing set repeats the failing set of an earlier round, or at 2 x the brief's `est_calls`, and reports each stuck row as `NOT-MINE: FAIL -> debug <log>`; main sends each such row to `debug` with the log path.
       A failure in kernel source is never fixed by the stage: it reports `NOT-MINE: KERNEL -> kernel-design-impl <log>` and main dispatches `kernel-design-impl` with that log path. After those fixes main reopens the stage item (`subtasks.py set <tN> pending`) and re-dispatches the stage brief.
       On the loop it runs U1 and the rows of the dispatch's `ULT-ROWS:` line, and the stage also runs `python .laiath/scripts/validation_status.py lint <task>`; a testset-side lint finding exits as `LINT-TESTSET <id> <rule>` to `plan`.
       Parallel sub-worktree exception: when WPs run in sub-worktrees (see "Task isolation"), main merges each sub branch into the L1 branch, runs the Build+ULT stage on L1 after each merge, and starts tier0 only after the last merge.
       When the stage is green main commits the WP work as one cluster commit with COMMIT and dispatches `check` review in parallel with tier0. A doc-only change (CLAUDE.md `doc-only skip`) gets no stage: main cancels the stage item with `doc-only: <files>` and commits the WP work.
   --> Fix loop: implement `FIX-READY: <ids>` -> loop Build+ULT (a doc-only fix skips the loop Build+ULT) -> main dispatches the execution agent with `FIX-VERIFY: <ids>` (stage exits and `UNSTARTED` targets: CLAUDE.md, bullet "Fix loop").
       The loop does not call `plan`: the hook adds the repo files the failing check names (test and traceback paths, at most 8) to the `debug` and fix-brief `implement` Required-reads list, next to the plan-time list.
   --> PIN (main's pin of the uncommitted fix): `I=$(git rev-parse --git-path pin-<task>.idx); GIT_INDEX_FILE=$I git read-tree HEAD && GIT_INDEX_FILE=$I git add -- <fix files> && S=$(GIT_INDEX_FILE=$I git commit-tree "$(GIT_INDEX_FILE=$I git write-tree)" -p HEAD -m "<msg>")`
   --> COMMIT (path-limited, new files added first): `git add -- <fix files> && git commit -m "<msg>" -- <fix files>`

4. Review — `check` (`CHECK-MODE: review <sha>`) audits the diff against `<task>/design-alignment.md` (plan's checklist) and the WP briefs, and for code quality, in parallel with tier0
    (a FIX brief from this review goes through the fix loop to its promote + commit before main dispatches a tier0 sweep that has not started yet, so tier0 never runs on that uncommitted fix; a sweep already running is not stopped);
    `plan` is re-spawned only when check reports `contract-wrong`. A small re-plan (one `contract-wrong` finding or one `TESTSET-WRONG` case fix) goes straight back to `implement` / the fix loop;
    a re-plan that rewrites the overall approach, or revises the design on user feedback (a changed direction or an added requirement), goes through the pre-implement plan review again (`red-team` in testset mode, then the L2-RT dispositions) before the next `implement`.

5. Validate — execution agent: TIER0 (per fix iteration: `--stale` / `--tier tier0`, fresh PASS skipped) → TIER1 → TIER2 (each only after the previous PASS, same commit; legacy alias on read: `smoke` = tier0, `full` = tier1 + tier2); stamp before dispatch, append each result to validation-runs.jsonl, rebuild validation-status.json
   Waiting rule (cache TTL, wait caps, poll or end the turn): docs/harness/waiting-time-playbook.md.
5a. Late briefs — after the last tier1/tier2 sweep reports and before finish, main registers every brief the plan listed as `after the tier1/tier2 sweeps`
    (`python .laiath/scripts/subtasks.py add --brief <task>/wp/<file>.md --est-calls <N>`), dispatches its implement, and confirms no `TBD (<WP>)` remains in plan.md.
5b. Repo-wide ULT (result gate only) — skipped by default (`repo_ult.REPO_ULT_SKIPPED = True`): main dispatches no `REPO-ULT:` execution agent and `summary.gate_clear` does not read the record. When the constant is False: once `summary.gate_ready` is true at HEAD and before finish, main dispatches ONE execution agent with a line `REPO-ULT: <task>` for `validation_status.py repo-ult <task> --detach` (+ `wait`):
    the CI tooling registry set (T1 unit tests of all crates, the sycl Kernel ULT on the GPU only when the diff touches a Kernel ULT input: `laiath/**` non-md or `workloads/test_markers.yaml`), or an exempt record when the task diff touches no file under `laiath/**`, `workloads/**`, `docs/**` or `tools/**` (md included); the HEAD-keyed record in `<task>/repo-ult-runs.jsonl` is a `summary.gate_clear` input.
    Nothing else runs it (tier sweeps, Build+ULT, loop Build+ULT, fix-verify never do). Red (exit 1 / 5) -> `debug` with the raw log and exit code; fix proof = `repo-ult <task> --partial` (no record); after the fix commit and `run <task> --stale`, ONE full run at the new HEAD. Any commit leaves HEAD without a record.
    A first `fail` at a HEAD whose cause `debug` names as not code (environment, or a flaky test it names) gets ONE full re-run at that HEAD on debug's `NEXT: runner REPO-ULT: <task>` (or `NEXT: executor REPO-ULT: <task>`);
    a pass after a `fail` is recorded `not_green` (`confirm-pending`) and one more full run decides; a second `fail` at that HEAD is final until a commit (`fail-final`); no waiver.
    A green full record of an ancestor carries to HEAD when the delta touches no repo-ult input (`REPO-ULT-CARRY`, shown by `repo-ult <task> --show-base`); a `fail` or `not_green` record never carries, and md under `laiath/`, `docs/` or `tools/` is an input.

6. Commit (main commits on the task's `feat/<slug>` branch in its worktree at stage boundaries, one commit per cluster (D9 of docs/architecture/task-isolation-worktree.md), never on `main`; subagents do not commit; a non-force push of `feat/<slug>` and `gh pr create` need no approval (D10), merge into a protected branch, release and force-push stay with a person)
   --> git add <files>   (in the task's worktree)
   --> Commit message: "type(scope): description"
       Format: feat/fix/docs/refactor/test/chore

```

### Dependencies and access

What a fresh clone or a fresh box may lack. Each item says whether it is required, how to check it, and what a task does when it is missing; the full list is `docs/harness/host-dependencies.md`.

- **Submodules, private repos and path variables.** The `vtune-lite` submodule (llguidance/toktrie come from crates.io (Cargo.toml); no submodule; `kernel_optimizer` is in-tree, not a submodule), host readiness for light tasks, the external CI repos, the unreachable-repo waiver and the `LAIATH_*` path defaults: `docs/harness/host-dependencies.md`.
  A missing item is reported to main as blocked or an environment gap, never as a pass; main asks the user for repo access and for a waiver, and no agent writes `accepted_by: user` on its own. This rule is owned here.
- **Host readiness (`host_ready.py`, stage `S0b`).** `python .laiath/scripts/host_ready.py check --task <task> --exec <target>` writes `<task>/host-ready.json`; stage `S0b` (host readiness) runs before platform profile S1, for every task that uses a target box.
  When an item fails, main may dispatch ONE `runner` (short run) with a line `HOST-READY: <task>` that runs the host commands main names for the failed items (e.g. `id`, `ls -l /dev/dri`, `cargo fetch --locked`) and reports raw output.
  That runner runs no `validation_status.py` command: `validation_status.py probe` checks the task's validation test set and is the WP-V step after plan, a different probe from S0b.
- **Remote execution rule.** The task-declared target (`platforms-input.json`) is the source of truth; `$LAIATH_GPU_EXEC` is derived from it for the validation runner (`exec_adapter.py` `to_gpu_exec`), never the reverse.
  A `$LAIATH_GPU_EXEC` wrapper is run-only (no file transfer), so `platform_profile.py measure` needs an `ssh` target; `remote_test.py --box` (`skills/pipeline/remote-build-test.md`) stays the build-only third path.
- **Reference repos registry (`.laiath/scripts/ref_repos.py`).** There is no default registry. On a missing registry `status` and `sync` print a hint and `"registry": "missing"`; `init` with no links writes an empty registry.
  With an empty registry scope records `ref_research: skipped` (a task is doable with no reference repo). The registry has links before scope runs only when the request or prd names reference repos, which main passes to `ref_repos.py init` (flow step 1b).
- **Pinned model GGUFs.** A GGUF that a task or an architecture arm names as the pinned file is recorded with its source repo id, file name and sha256, in a comment at its arm in `laiath/crates/laiath-model/src/arches.rs` or in `docs/models/<model>/`.
  When no such record exists, the agent that needs the file names the GGUF it actually used, marks it `proxy for <pinned file>` with its own sha256, and reports the missing record to main; it never presents the substitute as the pinned file.
- **PDF renderer and web tools.** `scope` and the main agent have no web tool; only `research` does (exa, chrome-devtools). Having no web tool does not mean no network route: a shell `curl` through the env proxy still reaches the hosts of the next bullet, so a fact is not called unreadable on that ground.
  To read a paper PDF, first try `Read` on the PDF without `pages`; a PDF renderer installed on the host is needed only when that returns no text. Installing it is a host action (flow step 0), not a tool grant; until it is installed a paper is read from its abstract page and the model repo's README, and the notes say `paper body: unread`.
- **Host check before "unverified".** Before an agent marks an external fact (a repo id, a README, a file listing, a GGUF header) `unverified`, it runs `curl -sI --max-time 20 https://<host>/<path>` once on the fact's host (`huggingface.co`, `api.github.com`, `raw.githubusercontent.com`) through the env proxy and writes the HTTP status line, or `timeout`, next to the fact.

### Task isolation (session pointer + worktree)

- Each session has its own task pointer `.laiath/.sessions/<sid>.task` (sid from the hook payload, else env `CLAUDE_CODE_SESSION_ID`/`CLAUDE_SESSION_ID`/`LAIATH_SESSION_ID`); a session never inherits another session's pointer or the shared legacy `.laiath/.current-task` (used only when no sid exists).
- Bind with `task.py create` then `task.py start <task dir>`; in a new or resumed session rebind with `task.py start` or `task.py resume`. `task.py current` prints the bound task.
- Code work happens in the task's worktree (`meta.worktree`, branch `feat/<slug>`): `worktree_create.py`, `worktree_merge.py`, `worktree_finish.py`. `.laiath/tasks` in the worktree is a symlink to the primary checkout, so artifacts (prd, plan, logs) are written there and survive removal; remove keeps artifacts, purge deletes them and needs user approval.
- Commit on the task's feature branch from its worktree: main commits at stage boundaries, one commit per cluster (D9 of docs/architecture/task-isolation-worktree.md), never on `main`; push of `feat/<slug>` and PR create run without asking (D10 of the design doc), merge, release and force-push stay with a person; the base comes from `.laiath/worktree.yaml`.
- Parallel WPs in sub-worktrees: merge each sub branch into L1 (`worktree_merge.py`), run Build+ULT on L1 after each merge, start tier0 only after the last merge; commit-tree pins are taken in L1 after the merge.
- Closing, archiving and purging a task: see the refusal text of `task.py create` (who, when, order; purge needs user approval). A task another session holds is closed only on the user's explicit request, with `--cross-session`.
- Session pointers, ledgers and artifacts of other tasks are out of scope; never use a bare `git stash` (the stash stack is shared by all worktrees).
- Changing a rule that many files state (a design switch, a policy): follow `docs/harness/design-alignment-playbook.md` (design, per-bullet research, ledger, correction, closure sweep); lessons in `docs/harness/design-alignment-lessons.md`.

### Research Flow (research-only tasks)

A research-only task studies a paper, survey or design comparison and changes no code. Its marker is `task.json` `meta.workflow: "research"` (`python ./.laiath/scripts/task.py create "<title>" --slug <s> --workflow research`).
It follows `/laiath:research-flow` instead of the Task Development Flow: no scope, plan, WP briefs, testset, implement, Build+ULT, runner/executor or check. The flow is interactive only (refuse under `LAIATH_HEADLESS_GOAL=1`).
Run `python ./.laiath/scripts/task.py start <task dir>` right after create and again in every new session (it binds only this session's pointer `.laiath/.sessions/<sid>.task`; a session never inherits another's); `task.py finish` at the end.
The line `REQUIRED NEXT STEP: Launch Task Force` that `task.py start` prints for a research task does not apply: the parallel reading agents of step R2 below replace it (`/laiath:research-flow` owns the steps).

```
R1 Frame      main <-> user: clarify the question, one question at a time; `research` RESEARCH-RECON reads first; main offers 2-3 directions with trade-offs and a recommendation; the user confirms the direction; main writes research-brief.md
R2 Read       main dispatches parallel `research` agents (RESEARCH-READ, model sonnet); each returns cited findings
R3 Synthesize main dispatches one `research` agent (RESEARCH-SYNTH, opus); main saves its report verbatim to research-report.md
R4 Check      main dispatches `task-done-audit` on the report against research-brief.md; CONDITIONAL/FAIL -> R3
R5 Review     main logs the R4 verdict in the report's Review log, then reviews the findings with the user; more sources -> R2, rework -> R3; verdicts go to the Review log
R6 Promote    only on user request: main writes the report with `type: report` frontmatter to docs/models/<model>/<slug>.md (Write tool) and runs git add on it
```

### General Tasks (type `general`)

Any work that is not engine model/feature enablement (harness or tooling changes, investigations, small edits) is a `general` task: no scope stage, no fixed pipeline, and no per-case table.
Main composes the pipeline for the work at hand from the agents it has (`research`, `plan`, `implement`, `check`, `debug`, `runner`, `executor`, `red-team`, `task-done-audit`) and states it in one line before starting. Principles, not cases:

- Spend model strength where an error is expensive: a design or root-cause decision goes to `plan` / `debug` (opus), reading and mechanical work to `research` / `implement` (sonnet), and to `runner` (haiku by default); `runner` defaults to haiku (judgment-free); main may pass an explicit `model: "sonnet"` for a command whose output needs more care; `executor` is always haiku. Waiting rule (cache TTL, wait caps, poll or end the turn): docs/harness/waiting-time-playbook.md.
- Understand before deciding, decide before writing, review before committing: add only the steps the work needs (a task with no open design question skips `plan`; one that changes no code skips `implement`).
- Whatever changes behaviour gets an independent `check`; a change to hooks, gates or `.laiath/scripts` always does.
- Task reports name no phase, stage or part label unless prd.md defines it; report against the Definition of done.
- Dispatch gates (SUBTASK / WP-BRIEF) apply as everywhere; the pipeline may change mid-task when the work turns out different, and main restates it.
- Main asks the user only for a decision that is the user's to make (product or design direction, scope the request does not settle), never "which pipeline". If the work turns out to be model or feature enablement, re-type it with `task.py set-type` and follow the fixed pipeline.

### Lite Tasks

Two short flows for small work; this section owns both.

- **When:** a small engine feature (type `feature-lite`: <= 2 WPs, <= ~8 files, no on-disk format / public API / shared-contract change, no perf acceptance) or a debug of an issue with 1-10 known failing cases (type `debug` with a DL testset; the default flow for a `debug` task); the user may ask for lite on a larger task (see Upgrade).
- **Feature-lite sequence:** `task.py create "<t>" --type feature-lite` -> `plan-lite` (`plan` with a standalone line `PLAN-MODE: lite` is still accepted) -> implement WP(s) -> commit -> Build+ULT (build the touched crates, run only the tests of the changed code) -> `check` `CHECK-MODE: review <sha>` in parallel with `run <task> --tier tier0` -> fix loop lite -> finish (`summary.gate_clear`; the result gate is skipped).
  No scope, red-team, research L2, L2-RT, `ra`, `probe`, `--at-base`, tier1/tier2, `--stale`, `--remaining`, or local repo-ult.
- **Box:** for an engine FL task (or a gpu DL) plan-lite runs `host_ready.py check`; a failed item is obtained or asked, never avoided (`.claude/agents/plan-lite.md`).
- **Claims:** lite mode runs with claim audit off; `plan-lite` writes no claim. In a session whose claim mode is `full`, main dispatches `plan` with a standalone `PLAN-MODE: lite` line instead (it keeps its claim step, so the implement null check finds `claims/plan-*.yaml`).
- **Upgrade:** When the user asked for lite, a fired trigger is a suggestion only: plan-lite writes `-> lite (user-forced)` and a `Suggestion:` line, main relays it, the task stays lite.
  When the user asks for lite after a deny or a `-> upgrade` line, main appends the user's words verbatim to prd.md `## Request` and re-spawns `plan-lite` to rewrite the LITE-CHECK line.
  Otherwise a plan-lite `LITE-CHECK: ... -> upgrade` line, or the `lite-check` deny, means `task.py set-type <dir> feature-enable`, then scope; the lite artifacts are not reused as plan.md. A user-forced lite task is never upgraded by any trigger; its `Suggestion:` line is information only. The testset caps (Time line) still bind.
- **Fix loop lite (both flows):** `debug` (or a check FIX brief, or `kernel-design-impl` for a kernel root cause) -> loop Build+ULT -> FIX-VERIFY the failing case(s) to `passes_needed` -> `CHECK-MODE: review <S>` -> `promote <task> --target <ids>` -> commit.
- **Debug-lite:** Default for every `debug` task (an issue to fix): `plan-lite` writes only the DL testset (the failing command(s), `new: false`, no `wp:`) and `wp/WP-BUILD-ULT.md`; then the fix loop lite; when the issue names no failing command, main dispatches `debug` to reproduce first and plan-lite writes the DL testset from that command.
- **Kernel (both flows):** a SYCL kernel change is allowed in lite and keeps the kernel rules: design and implementation by `kernel-design-impl` (FL: the kernel WP brief is dispatched to it, never to `implement`; DL: `debug` hands the confirmed root cause over with `kernel-debug-handoff.json`); `kernel-implement` output is accepted only after the `kernel-design-impl` diff review and R2R >= 2x.
  Those runs are `kernel-design-impl`'s own and are not testset cases, so `time_cap` does not count them. Perf optimization (`profiling`, `kernel-perf-optimization`, perf acceptance) is not part of lite: a user-forced task with perf=yes stays lite, does not do the perf part, and names it in its `Suggestion:` line and the report.
- **GGUF:** A `.gguf` model named in a lite prd is the model to run, not a GGUF task: no GGUF analysis; write `gguf-analysis.md` or retype to model-enable when one is needed.
- **Finish:** `summary.gate_clear` needs no repo-ult for an FL/DL testset (`summary.lite`); repo-wide unit tests run in PR CI.
- **Time:** testset: at most 10 cases, `time_cap: {case_min <= 15, total_min <= 30}`; a case over `case_min` ends INCONCLUSIVE.
- **Testset:** FL tier0 = GPU E2E cases per changed function (reuse, else add; harness-only: `harness/unit`). Unit tests: Build+ULT rows (lint `lite-not-e2e`). DL: its failing command.

### PR Review Tasks (type `pr-review`)

Reviewing an external PR before merge is a `pr-review` task, parallel to model-enable / feature-enable: `task.py create "<title>" --type pr-review --pr <N|url>`.
It runs a fixed review pipeline R0 intake -> R1 PR scope -> R1b impact -> R2 test design -> R3 static review -> R4 run -> R5 red-team -> R6 score (`stage_io.py next` names the stage; runbook `/laiath:pr-review`, design `docs/harness/pr-review-pipeline.md`).
The pipeline is REPORT ONLY: it writes `review-report.md` and `review-score.json` and never posts to GitHub (no `gh` write call); a human reads the report and decides whether to post.
Agents never edit the PR code; a failing test gets a `debug` `DIAGNOSE-ONLY:` diagnosis, not a patch. Main computes nothing by hand: `review_score.py` produces C, T, R, F and the verdict, and an unproven relevant item (unrun reach key, unrun claim case) is never a pass; the verdict is PASS or FAIL.

### Code Quality Checklist

**Must pass before commit**:
- [OK] Lint checks pass (project-specific command)
- [OK] Type checks pass (if applicable)
- [OK] Manual feature testing passes
- [OK] validation-testset.yaml (if the task has one): validation-status.json summary.gate_ready true (S-591 §9)

---

## Session End

### Pre-end Checklist

Use `/laiath:finish-work` command to run through:
1. [OK] All code committed on the task's feature branch (in its worktree), commit message follows convention
2. [OK] No lint/test errors
3. [OK] Working directory clean (or WIP noted)
4. [OK] Spec docs updated if needed
5. [OK] Harness findings file copied to `docs/harness/evidence/<task-name>.md` and committed (see `docs/harness/harness-evidence.md`)

The PR body ends with the output of `python3 .laiath/scripts/pr_todo.py <task-dir>` (the "TODO: enable in nightly"
block; empty when the testset has no CI-unreachable new case). a headless launcher may append it
automatically; harness runs put it in the PR body only, never the issue.

The result gate is skipped, so no `## gate` section is written. Main copies the `criteria-loosened:` lines of the key reviews (`## integrity <sha>` sections of `check-findings.md`) and lists every case not PASS at HEAD as `unverified:` verbatim into the final report always, and into the PR body when main opens the PR. A NEXT line of a tool that still says "the result gate" (for example `epic.py`) means finish once `summary.gate_clear` is true.

After `gh pr create` (from the task's worktree; needs no approval, D10), run `python .laiath/scripts/task.py sync <dir> --pr-url auto` so task.json records the PR.

### Post-Step / Post-Task Audit [MANDATORY — harness-enforced]

One `task-done-audit` subagent (never Agent Teams or Task Force) audits at three tiers; each hook owns its trigger, state file and bypass marker: step tier `post-step-done-audit-reminder.py` (PostToolUse:TodoWrite, an item turns `completed`),
task tier `post-task-done-audit-reminder.py` (PostToolUse:TaskUpdate `completed`), verbal-claim tier `stop-audit-enforcer.py` (Stop: a whole-task done claim with no audit in the recent transcript is blocked).
Archive order and rules: see the refusal text of `task.py create` (another session's task: only on the user's explicit request, `--cross-session`). `audit-loop-enforcer.py` (SubagentStop:task-done-audit) returns a CONDITIONAL or FAIL gap list to main to fix and re-audit, at most 3 rounds, and only on PASS emits the design-doc reminder (`/laiath:task-design-doc <task>`).
The audit checks done claims against the diff, lists gaps, checks `docs/architecture/authoritative-architecture.md` compliance and intent alignment (`.claude/agents/task-done-audit.md`). Bypass markers: `SKIP_STEP_AUDIT`, `SKIP_DONE_AUDIT`, `SKIP_DESIGN_DOC`, `SKIP_AUDIT_LOOP`.
Background: `docs/harness/post-task-enforcement.md`; a multi-agent decision before implementation uses `/laiath:task-force` (`type=brainstorm` or `type=debug`) for a high-risk case: a multi-file refactor affecting crate or module structure, or a user who explicitly challenges a completion claim.

---

## File Descriptions

### 1. workspace/ - Developer Workspaces

**Purpose**: Per-developer directory; holds the skill-usage log written by `.claude/hooks/post-step-k-skill-reminder.py` (created on use)

**Structure** (Multi-developer support):
```
workspace/
+-- {developer}/          # Per-developer directory
```

### 2. Tasks - Task Tracking

Each task is a directory containing `task.json`:

```
tasks/
|-- 01-21-my-task/
|   +-- task.json
+-- archive/
    +-- 2026-01/
        +-- 01-15-old-task/
            +-- task.json
```

**Commands**:
```bash
python3 ./.laiath/scripts/task.py create "<title>" [--slug <name>]   # Create task directory
python3 ./.laiath/scripts/task.py set-base-commit <task-dir> [<sha>]  # Record the task's base (code before its changes); also after every rebase
python3 ./.laiath/scripts/task.py archive <name>  # Archive to archive/{year-month}/ (only after worktree destroy; worktree-archive moves with it)
python3 ./.laiath/scripts/task.py list            # List active tasks
python3 ./.laiath/scripts/task.py list-archive    # List archived tasks
```

---

## Best Practices

### [OK] DO - Should Do

1. **Before session start**:
   - Run `python3 ./.laiath/scripts/get_context.py` for full context
   - [!] **MUST read** `docs/architecture/authoritative-architecture.md`

2. **During development**:
   - [!] **Follow** existing code patterns and architecture conventions
   - For cross-layer features, verify consistency with `/laiath:finish-work`
   - Develop only one task at a time
   - Run lint and tests frequently

3. **After development complete**:
   - Use `/laiath:finish-work` for completion checklist
   - After fix bug, use `/laiath:break-loop` for deep analysis
   - Main commits on `feat/<slug>` in the task's worktree after testing passes (never on `main`; push of `feat/<slug>` and PR create need no approval, merge does: D10)

### [X] DON'T - Should Not Do

1. [!] **Don't** skip reading `docs/architecture/authoritative-architecture.md`
2. **Don't** develop multiple unrelated tasks simultaneously
3. **Don't** commit code with lint/test errors
4. **Don't** forget to capture learnings in a K-article or design doc
5. [!] **Don't** commit on `main` or from a subagent: only main commits, on the task's `feat/<slug>` branch in its worktree; push of `feat/<slug>` and PR create need no approval (D10); never push `main`, never merge, release or force-push
6. [!] **Don't** (main agent) write production source yourself — see Decision Discipline below
7. [!] **Don't** (sub-agents) silently substitute when the brief contradicts a constraint — see Decision Discipline below

---

## Decision Discipline & Orchestration Boundaries

> Two rules that apply to every Laiath session, regardless of task type.
> Established 2026-05-04 by user directive after a δ-3 implementation session
> where the main agent burned context on direct source edits and a sub-agent
> silently substituted a marker value the brief specified.

### Rule 1 — Main agent orchestrates; sub-agents implement

**The main agent does NOT write production source itself.** Production source =
anything under `crates/`, `laiath/`, or any path that ships in a release artifact.

| Action | Owner |
|---|---|
| Read source to understand it | main agent (own `Read` tool) |
| Run cargo / git / pytest verification | main agent (own `Bash` tool) |
| Plan, decompose, set up tasks | main agent (`TaskCreate`, `AskUserQuestion`, `/laiath:*` skills) |
| Spawn / coordinate sub-agents | main agent (`Agent` tool, `SendMessage`) |
| Edit / Write production source files | **`implement` sub-agent only** |
| Review + fix code-quality issues | **`check` sub-agent only** |
| Diagnose + fix bugs | **`debug` sub-agent only** |
| Architecture / Conflict-Matrix / red-team review | corresponding sub-agent |

The main agent's routine for any non-trivial code change:
1. Read enough source to brief the sub-agent precisely (file:line citations).
2. Spawn the sub-agent with PRD + plan + acceptance gates inline.
3. Verify the sub-agent's report by `Read` / `Bash`.
4. Decide flagged trade-offs (Rule 2) and report acceptance results to the user.

Concurrent subagents leave slots for claim-audit seats: see "Audit seat budget" in `docs/harness/claim-audit-hook-gate-mechanism.md`.

**Coordination artifacts** (allowed for main agent to edit directly):
- Planning docs under `.laiath/tasks/<task>/` (`prd.md`, `plan.md`, `info.md`, fix logs).
- Task tracking files (`task.json`, in-session `TaskCreate` items).
- Memory files under `~/.claude/projects/.../memory/`.
- This workflow doc and agent definitions in `.claude/agents/`.
- K-knowledge tree under `docs/` (`docs/architecture/`, `docs/harness/`, etc.).
- `.harness/` skill / state-machine files.

These are NOT production source. Editing them in main is fine.

### Rule 2 — Sub-agents flag trade-offs; main decides them against the stated target

**Any deviation from the PRD, plan ADRs, or task brief is a trade-off and is never made silently.** Sub-agents who encounter an unspecified trade-off or a constraint
that contradicts the brief MUST flag the trade-off in their report. The main agent
then decides each flagged trade-off against the stated target (CLAUDE.md bullet "Decide against the stated target, do not present option menus", `/laiath:auto-decide`),
records the decision as `/laiath:auto-decide` Step 4 says (inline in its reply), and asks the user only for a case the CLAUDE.md bullet "Questions to the user" sends to the user.

Examples of trade-offs that must be flagged:

- Validator / schema rejects the value the brief specified (e.g. marker
  `wl='CANCEL-LATENCY'` rejected by the marker vocabulary schema).
- Brief specifies behavior X that contradicts a rule under a K-doc or the authoritative architecture doc.
- Performance / tolerance / trial-count / timeout / poll-cadence values not pinned
  in the brief — pick a reasonable default AND flag what default was chosen.
- ABI / public-API surface change beyond what the brief described.
- Test fixture data shape that the brief didn't specify.
- File / module location decisions where the brief was ambiguous.

What "flag the trade-off" looks like in a sub-agent report:

```
### Trade-offs / decisions made (main decides and records)

1. **Marker substitution** — brief said `wl='CANCEL-LATENCY'` but
   the marker vocabulary only allows `WL-01..WL-10` or `ALL`. Substituted
   with `wl='ALL'` plus inline comment naming conceptual workload.
   Alternative: amend the marker vocabulary to allow the literal string.
   Chosen default: `wl='ALL'`. Main decides.

2. **Tolerance** — brief said "P95 ≤ baseline + 10%"; this is the gate-mode
   threshold used. Alternative: 5% (tighter, more flake risk) or 15% (looser).
   Chosen default: 10%. Main decides.

[etc. — every silent decision visible]
```

The sub-agent picks a reasonable default to keep moving (it doesn't need to ask
before continuing — main settles the trade-off post-implementation), but
**every silent decision is visible** in the report. The main agent decides each
flagged trade-off against the stated target as above.

### Rule 3 — Record state before tests, especially E2E

> Established 2026-05-04 by user directive after a δ-3 session where a
> cancel-latency P95 baseline was about to be captured against a live
> server with no written record of what the gate was checking, what
> tolerance had been agreed, or what the next move was on a fail.

**Before running any test that takes >30s, hits a real server / model / GGUF,
or carries a `PENDING_*` / `SKIP_*` marker — write down current status, what's
next, and the reason for every decision and trade-off you accepted along the
way.** The record lands *before* the `pytest` / `cargo test` / `cargo bench`
invocation, not after the result is known.

The right place to land it:
- The task's `prd.md`, `plan.md` `### Revision log`, or a fix-log under
  `.laiath/tasks/<task>/`.
- For multi-test sessions, a single pre-test record at session start is fine —
  cite it from each subsequent test invocation.

What the record must capture:

| Field | Content |
|---|---|
| Current state | Branch / commit, build mode (`--release` / features), relevant `file:line` citations, what changed since the last green test |
| What's next | The exact test invocation, what gate this unblocks, what downstream task depends on the result |
| Decision being verified | The hypothesis the test is checking (e.g. "ADR-3 cancel discipline establishes ≤ baseline+10% P95") |
| Alternatives considered | Other approaches ruled out, with one-line "why not" |
| Trade-offs accepted | Perf / scope / coverage / latency budget / tolerance — every numeric default |
| Pass criterion | What "passing" means concretely (numeric threshold, presence of frame, exit-code, regex on stderr, …) |
| Fail follow-up | If this fails, the next move — fix it / abandon / escalate / ask user |

**Why this rule.** E2E tests are slow, environment-sensitive, and produce
ambiguous failures. Without a written "what we believed before the test, what
trade-offs we accepted, what we're trying to verify," a failed E2E reads as
"something broke" rather than "the assertion behind decision X didn't hold."
Re-running without prior state means re-deriving from logs every time, and the
most expensive part of an E2E session is rebuilding the mental model of why
this test matters now. Capture-mode runs (where the test self-populates a
baseline file) are the highest-risk case: there's no prior baseline to
sanity-check against, so the recorded reasoning is the only evidence the
captured value is the right value.

**How to apply.** If you're about to spawn a sub-agent to run tests, the brief
MUST include the record (or cite it by `file:line`), not just the run command.
For regression gates (baseline-vs-gate tests), the record names the prior
baseline value AND the tolerance you accepted. For capture-mode runs, the
record names the expected order-of-magnitude AND the fail-loud condition that
would mean the captured value is wrong (e.g. "P95 < 10ms means cancel didn't
actually cross FFI; investigate before saving").

For validation runs, the task's validation-testset.yaml (pass criteria,
fail_followup) plus its validation-status.json (per-case commit/state) IS
this record — cite them by path in the execution-agent brief.

### Rule 4 — One `laiath-api` server at a time; serialize runner/executor/kernel-design-impl dispatches

> Established 2026-07-19: two parallel server-launching repros both stalled 30+ min on a box that supports ONE loaded `laiath-api` server (~12-13GB); `tasklist` showed two orphaned servers, zero GPU activity.

**Never dispatch two `runner` / `executor` / `kernel-design-impl` agents that each launch a
server in parallel.** Before spawning any agent that starts `laiath-api`,
confirm (or have the agent confirm) zero `laiath-api.exe` processes are
running first. If a second server-touching run is queued, run it strictly
AFTER the first one reports completion and confirms its server is shut down
— never fan them out together, even when the two repros are logically
independent (e.g. "compare model A vs model B").

**Long executions are split out.** Main keeps every command at or above the executor threshold out of an `implement`, `debug` or `check` brief and runs it through its own `executor` (docs/harness/executor-vs-runner.md section 12). Waiting rule (cache TTL, wait caps, poll or end the turn): docs/harness/waiting-time-playbook.md.

**If a `runner` or `executor` dispatch repeatedly stalls / goes unresponsive
across multiple direct nudges** (not just slow model-load — no report at all
after several follow-ups): stop the stuck task (`TaskStop`), confirm via
`tasklist` whether an orphaned server needs cleanup, then re-dispatch the
SAME task. `runner` and `executor` default to haiku (`docs/harness/executor-vs-runner.md`). If a stall recurs
anyway, capture what made a retry work (exact command sequence, launch
method, timing) into a skill update (via `add-skill-or-knowledge`) so future
dispatches don't hit the same stall.

**Shared-GPU exception (recommended practice, not a gate).** Two agents that each run GPU work
(for example two kernel agents optimising different kernels for the same box)
may run in parallel when ALL of the following hold: builds happen off the GPU
box or outside the lock; every GPU command (test binary, ULT, `laiath-api`
run, profiler collection) goes through the flock wrapper
`skills/optimization/kernel_optimizer/tools/gpu_lock.sh <lock> <tag> timeout -s KILL <s> <cmd>`
with ONE lock file per GPU; one locked section is one test or one A/B block.
The lock gives the "one server at a time" guarantee of this rule without
serialising the build and design time. The lock is held by the process that
uses the GPU; never by a watcher loop waiting on a session or another process
(a holder waiting on an ssh ControlMaster session deadlocked the queue once,
since that session never exits).

### Why these rules

- **Context economy**: main agent's context budget is finite. Burning it on Rust
  source edits leaves no room for cross-commit coordination on long PRs (the δ-3
  flip is 12–18 kLOC across 6 commits).
- **Decision auditability**: trade-offs documented in a sub-agent report stay
  visible in the conversation transcript and can be revisited; silent
  substitutions disappear into git history with no trace.
- **Single source of truth for "what was decided"**: every PRD deviation lands
  in `prd.md` or `plan.md`'s `### Revision log` before code, not after.
- **Test-state continuity** (Rule 3): a green test that nobody can re-derive
  the meaning of is barely better than a red one. The pre-test record is what
  lets the next session pick up cold and trust the result.
- **Resource serialization** (Rule 4): parallel dispatch is only free when the
  agents don't share a scarce resource; a shared single-instance GPU server is
  exactly the case where "independent" tasks aren't actually independent.

### Bypasses

- **Trivial 1–2 line edits** (typo fix, comment update, lint fix in an
  already-touched file): main may edit directly. Threshold: if the edit fits
  in a single `Edit` tool call AND doesn't change runtime behavior, main can do it.
- **Coordination artifacts** (see Rule 1's table): main owns those.
- **Time-critical hotfixes**: if the user is observing a live failure and the
  fix is obvious, main can edit directly and flag the bypass in the next message.
- **Rule 3 — fast tests on a clean tree** (`cargo check`, lint, doctests,
  short < 30s unit tests with no external deps): no pre-test record required.
  Threshold: if a failure would force you to re-derive state from logs, write
  the state down first. If the test takes longer than reading the prior
  record, the record is already paying for itself.

Otherwise: spawn the sub-agent.

---

## Quick Reference

### Must-read Before Development

| Task Type | Must-read Document |
|-----------|-------------------|
| All work | `docs/architecture/authoritative-architecture.md` |
| Engine / model / perf / bug-fix work | /laiath:validation-testset (S-591) |
| Any commit message, PR text, source comment or instruction you write | `docs/harness/self-contained-references.md` (no task-local ids in durable text) |
| Opening or updating a pull request | `docs/harness/pr-creation-playbook.md` |
| Working in a worktree, or any git action of the task | `docs/architecture/task-isolation-worktree.md` |
| Changing a rule that many files state (a design or policy switch) | `docs/harness/design-alignment-playbook.md` |

### Commit Convention

Run in the task's worktree, on `feat/<slug>`:

```bash
git commit -m "type(scope): description"
```

**Type**: feat, fix, docs, refactor, test, chore
**Scope**: Module name (e.g., auth, api, ui)

### Common Commands

```bash
# Session management
python3 ./.laiath/scripts/get_context.py    # Get full context

# Task management
python3 ./.laiath/scripts/task.py list      # List tasks
python3 ./.laiath/scripts/task.py create "<title>" # Create task

# Slash commands
/laiath:finish-work          # Pre-commit checklist
/laiath:break-loop           # Post-debug analysis
```

---

## Summary

Following this workflow ensures:
- [OK] Continuity across multiple sessions
- [OK] Consistent code quality
- [OK] Trackable progress
- [OK] Knowledge accumulation in spec docs
- [OK] Transparent team collaboration

**Core Philosophy**: Read before write, follow standards, record promptly, capture learnings
