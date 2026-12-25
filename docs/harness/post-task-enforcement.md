---
id: post-task-enforcement
spec_id: post-task-enforcement
type: design
domain: [harness, audit, knowledge_capture]
tags: [post_task_audit, stop_hook, archive_gate, stale_pointer, task_design_doc, knowledge_base, hld_lld_sas]
status: historical
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
harness_env_candidate: true
---

# Harness Post-Task Enforcement & Knowledge Capture

> Closes four audit-bypass paths (verbal done-claim, archive shortcut, stale session task pointer (legacy `.current-task` without a sid), Stop safety net) and adds an auto-generated HLD/LLD/SAS design doc per completed task.
>
> **Note (2026-05-16 H-KMA refactor)**: the legacy write target was a three-file shape under the now-deleted dot-knowledge tree (pointer + long-form + master INDEX). After the H-KMA refactor, the write target is a **single** `.laiath/tasks/<task>/design-doc.md` per task (no K-NNN issued, no INDEX). The historical write-shape is preserved verbatim below for archaeology.

## Key Points

- **Stop hook** (`stop-audit-enforcer.py`) scans final assistant reply against 12 EN+ZH whole-task done-claim regex patterns; if claim detected without recent `Agent(task-done-audit)` call in the last 80 transcript entries, returns `{"decision":"block"}` to force re-entry.
- **Archive gate** (`task.py cmd_archive`) refuses to run unless `task.json.status == "completed"`; `--force` for abandoned tasks only. Prior `archive` silently set `status=completed` itself, bypassing the task-tier audit hook.
- **Stale-pointer warning** in `get_context.py` surfaces a dangling session task pointer (`.laiath/.sessions/<sid>.task`; legacy `.laiath/.current-task` only without a sid) with fix hint, preventing the audit subagent from being handed a dead path.
- **Design-doc pipeline** (`/laiath:task-design-doc` skill + `task.py design-scaffold`): the standalone `post-task-design-doc-reminder.py` hook was retired (no longer in `.claude/hooks`), so `TaskUpdate status=completed` no longer triggers the reminder; it now comes from the audit-loop hook on PASS. Legacy write shape (pre-H-KMA): pointer + long-form + INDEX atomic three-file commit. Post-H-KMA: single `.laiath/tasks/<task>/design-doc.md`.
- Skill owns context gathering (scaffold), scope decision, writing, indexing, and the atomic three-file commit. Python scaffolder provides structured JSON (PRD, acceptance, plan, commits, touched_files, next K-ID, suggested paths); LLM reasoning does the actual doc content.
- Bypass markers consistent across tiers: `SKIP_DONE_AUDIT` (Stop + per-turn) and `SKIP_DESIGN_DOC` (per-task description + env var).
- Hook text no longer names the bypass markers or env variables (SKIP_DONE_AUDIT, SKIP_STEP_AUDIT, SKIP_STEP_USAGE); they stay here for users only.

## Status

- **Acceptance**: 11/13 reconstructed criteria PASS, 2 CONDITIONAL (empty-PRD template and commit-ownership text).
- **Audit verdict**: **CONDITIONAL** — 6 gaps from self-audit, 3 HIGH/MEDIUM unfixed:
  1. Scaffolder over-broad commit attribution when `createdAt` empty (returns all history).
  2. Skill Step 6 vs hook text disagree on who commits (skill vs user).
  3. `touched_files` silently excludes `.laiath/` prefix — harness tasks get empty surface.
- **Deferred**: retroactive doc generation for 70+ historical archived tasks (manual on-demand only); LOW-severity gaps 4-6 (K-ID cross-check, skill SKIP marker, empty-PRD template block).

## References

- **Related**: `docs/harness/hook-path-convention.md` (hook path convention)
- **Commits**: `23f09a0b`, `91140ca7`

---

**Task**: reconstructed from commits (no formal `.laiath/tasks/` entry — harness self-improvement work)
**Status**: conditional
**Date**: 2026-04-18
**Audit verdict**: CONDITIONAL (6 gaps from self-audit, 3 HIGH/MEDIUM not yet fixed)
**Branch / Commits**: `post_phase_check` @ `23f09a0b..91140ca7`

---

## 1. HLD — High-Level Design

### 1.1 Problem

The original post-step / post-task done-audit hooks (commits `c6b40651`, `fc111424`) only fired on `PostToolUse:TodoWrite` and `PostToolUse:TaskUpdate`. An audit of an archived task surfaced two classes of failure:

1. **Audit bypass paths** — four concrete routes where a "done" claim reached the user without any audit having run:
   a. Main agent declares completion in natural-language output without invoking `TodoWrite` or `TaskUpdate` — no `PostToolUse` hook matches plain text.
   b. `task.py archive` silently set `task.json.status = "completed"` inside the archive command (task.py:738 at pre-patch), bypassing `TaskUpdate` and therefore the task-tier audit hook. Flash-MoE itself archived through this path; the audit never ran.
   c. the session task pointer (`.laiath/.sessions/<sid>.task`; legacy `.laiath/.current-task` only without a sid) could point to a directory deleted or archived elsewhere; audit subagent handed a dead path would fail to read PRD/acceptance.
   d. No Stop-event safety net on the main agent's turn end.
2. **No structural record of completed work** — git commit bodies capture diffs, but there is no durable design/implementation/status document per task that future agents or new team members can retrieve. The one technical report written for an early task was hand-written; the pattern did not repeat for other tasks.

Evidence for (1): self-audit of commit `32c6ac70 docs(moe): Flash-MoE technical report` found no `task-done-audit` invocation in the commit trail before that task archived. Evidence for (2): the then-extant master knowledge INDEX showed 32 K-articles covering architecture, specs, references, environment — but no per-task design captures despite 70+ tasks having passed through the workflow.

### 1.2 Goals / Non-Goals

**Goals**:
- Every done-claim, regardless of which tool (or lack thereof) carried it, is verified by the `task-done-audit` subagent before the main agent stops.
- `task.py archive` cannot be used to sidestep the task-tier audit.
- Dangling pointers (the session task pointer `.laiath/.sessions/<sid>.task`; legacy `.laiath/.current-task` only without a sid) surface as warnings, not silent bad-data into the audit subagent.
- After every task passes audit (PASS/CONDITIONAL), a two-file design doc (pointer + long-form) lands in the knowledge base, indexed for retrieval.

**Non-Goals**:
- Automated content generation for the design doc itself. Content requires LLM reasoning over PRD + diff + source; the harness only scaffolds context and prompts the main agent. A Python-only approach cannot write a meaningful design doc.
- Retroactive doc generation for already-archived tasks. The skill can be invoked manually for that; it is not auto-triggered on historical archives.

### 1.3 Architecture Overview

```
                              main agent turn
                                     │
                                     ▼
           ┌───────────────────────────────────────────────┐
           │             tool invocations                  │
           │                                               │
           │  TodoWrite → PostToolUse:TodoWrite            │
           │              → post-step-done-audit-reminder  │
           │                                               │
           │  TaskUpdate   → PreToolUse:TaskUpdate         │
           │   status=      → kernel-validation-gate       │
           │   completed    → test-suite-gate              │
           │              → PostToolUse:TaskUpdate         │
           │                  → post-task-done-audit-      │
           │                    reminder                   │
           │                                               │
           │                                               │
           └───────────────────────────────────────────────┘
                                     │
                                     ▼
                         main agent runs audit subagent,
                         then (if PASS/CONDITIONAL) invokes
                             /laiath:task-design-doc
                                     │
                                     ▼
                            Stop event fires last
                                     │
                                     ▼
                        stop-audit-enforcer.py              ← NEW (23f09a0b)
                        scans final reply for done-claim
                        patterns (EN/ZH). If claim without
                        recent Agent(task-done-audit) call,
                        returns {"decision":"block"} so
                        Claude re-enters and runs audit.

                       task.py archive <name>               ← HARDENED (23f09a0b)
                       refuses to run unless
                       task.json.status == "completed"
                       (--force bypass for abandoned tasks).

                       get_context.py                       ← HARDENED (23f09a0b)
                       session pointer (legacy .current-task) points to missing dir?
                       print "[!] STALE POINTER" with fix hint.
```

### 1.4 Key Interfaces

- `.claude/hooks/stop-audit-enforcer.py:main` — `Stop` event handler. Reads `transcript_path` from payload, scans final assistant message against `DONE_CLAIM_PATTERNS` (EN + ZH), scans recent 80 entries against `AUDIT_INVOCATION_PATTERNS`. Emits `{"decision": "block", "reason": ...}` JSON on stdout when a claim lacks a nearby audit.
- `.laiath/scripts/task_cmds.py::cmd_archive` — status gate. Refuses archive when `task.json.status != "completed"`; `--force` CLI flag bypasses.
- `.laiath/scripts/task_laiath.py::cmd_design_scaffold` — new subcommand `design-scaffold <task>`. Emits JSON with `task_json`, `prd`, `acceptance`, `plan`, `commits`, `touched_files`, `next_k_id`, `suggested_slug`, `suggested_paths`. Called by the `/laiath:task-design-doc` skill.
- `.laiath/scripts/common/git_context.py::get_context_text` — stale-pointer detection. When the session task pointer (legacy `.current-task` only without a sid) resolves to a non-existent directory, prints `[!] STALE POINTER` warning instead of silently rendering empty task metadata.
- `.claude/commands/laiath/task-design-doc.md` — skill definition. 7-step recipe for the main agent: scaffold → scope decide → write long-form → write pointer → update INDEX → commit → report.

### 1.5 Data Flow

A completed task walks this path:

```
(1) Developer marks task done via TaskUpdate(taskId, status="completed")
       │
       ▼
(2) PostToolUse:TaskUpdate hooks fire in order:
       post-task-done-audit-reminder.py     → additionalContext #1
       │
       ▼
(3) Main agent reads both reminders. Runs:
       Agent(subagent_type="task-done-audit", ...)
       │
       ▼
(4) Audit subagent returns PASS/CONDITIONAL/FAIL report.
       If FAIL: rework, loop back to (3).
       If PASS/CONDITIONAL: proceed.
       │
       ▼
(5) Main agent invokes:
       Skill(skill="laiath:task-design-doc", args="<task>")
       │
       ▼
(6) Skill steps through task-design-doc.md:
       5a. python task.py design-scaffold <task>   → JSON
       5b. Read scaffold + source + audit report
       5c. (post-H-KMA refactor) Write .laiath/tasks/<task>/design-doc.md
           (legacy shape was: long-form + pointer + INDEX update; eliminated
           per HLD §3.1 anti-pattern #1)
       5f. git add + git commit (atomic, 3 files; in the task's worktree, on its feature branch)
       │
       ▼
(7) Main agent reports summary to user (~10 lines).
       │
       ▼
(8) Main agent turn ends → Stop event fires:
       stop-audit-enforcer.py scans final reply
       Audit ran in step (3)? → pattern found → exits 0
       (no block)
```

---

## 2. LLD — Low-Level Design

### 2.1 Module Breakdown

| Module / File | Role | Key Symbols |
|---|---|---|
| `.claude/hooks/stop-audit-enforcer.py:198-259` | Stop-event done-claim detector | `main`, `DONE_CLAIM_PATTERNS`, `AUDIT_INVOCATION_PATTERNS`, `AUDIT_LOOKBACK_ENTRIES=80` |
| `.claude/hooks/stop-audit-enforcer.py:66-96` | Transcript JSONL reader + content flattener | `_load_jsonl`, `_extract_text_from_content` |
| `.claude/hooks/stop-audit-enforcer.py:99-131` | Role-scoped text extraction | `_last_assistant_text`, `_last_user_text`, `_recent_transcript_text` |
| `.claude/hooks/stop-audit-enforcer.py:31-52` | Pattern libraries | `DONE_CLAIM_PATTERNS` (12 regexes EN+ZH), `AUDIT_INVOCATION_PATTERNS` (2 regexes) |
| `.laiath/scripts/task_cmds.py::cmd_archive` | Archive status gate | `force_archive` check, refuse path |
| `.laiath/scripts/task_laiath.py::cmd_design_scaffold` | Scaffold context gatherer | `_next_k_id`, `_touched_files_for_task`, `_commits_since_task_started`, `cmd_design_scaffold` |
| `.laiath/scripts/common/git_context.py:231-268, 571-591` | Stale-pointer warning | `get_context_text` |
| `.claude/commands/laiath/task-design-doc.md` | Skill definition (7 steps) | N/A — markdown |

### 2.2 Data Structures

- **`DONE_CLAIM_PATTERNS`** (`stop-audit-enforcer.py:31`): list of 12 regex strings. EN patterns use `\b` word boundaries to avoid matching `completely` / `completion`. ZH patterns match the phrase with a whole-task subject (`任务已完成` "task done", `全部完成` "all done", `没什么要做的` "nothing left to do", etc.; bare `已完成` "done" / `结束了` "finished" / `搞定了` "got it done" are not patterns, they are sub-step reports), guarded by lookbehind/lookahead for named items, negation and conditions — no `\b` because CJK has no word boundary concept in `re`. The list is tuned against case 8 of the smoke test (`completely replaces` must not trigger).
- **`AUDIT_INVOCATION_PATTERNS`** (`stop-audit-enforcer.py:54`): 2 regexes matching either `"subagent_type": "task-done-audit"` (JSON-serialized tool_use input) or `subagent_type="task-done-audit"` (Python-style call syntax in assistant text). Case-insensitive via `re.IGNORECASE`.
- **Scaffold JSON schema** (`task_laiath.py::cmd_design_scaffold`):
  ```json
  {
    "task_dir": "<rel-path>",
    "task_json": { ... },
    "prd": "<markdown string>",
    "acceptance": "<markdown string>",
    "plan": "<markdown string>",
    "commits": [{"sha": "...", "subject": "..."}, ...],
    "touched_files": ["<rel-path>", ...],
    "next_k_id": "K-NNN",
    "suggested_slug": "<kebab-case>",
    "suggested_paths": {
      "design_doc": ".laiath/tasks/<task>/design-doc.md"
    }
  }
  ```
- **Hook payload** (common to all three new hooks): `{hook_event_name, tool_name?, tool_input?, transcript_path?, cwd, stop_hook_active?}`. All hooks exit 0 on malformed input (smoke-test case 7).

### 2.3 Algorithms

- **Stop-hook decision**:
  1. If `SKIP_DONE_AUDIT` env var set → exit 0.
  2. If `stop_hook_active` in payload → exit 0 (loop prevention).
  3. Load transcript JSONL. Extract last assistant message text.
  4. If `SKIP_DONE_AUDIT` in user prompt or assistant reply → exit 0.
  5. Match `DONE_CLAIM_PATTERNS` against assistant text. No hits → exit 0.
  6. Match `AUDIT_INVOCATION_PATTERNS` against last 80 transcript entries. Hit → exit 0 (audit already ran).
  7. Emit `{"decision": "block", "reason": ...}` on stdout, exit 0.
- **Next K-ID** (`_next_k_id:712-729`): legacy mechanism — scanned the then-extant master INDEX for `K-(\d{3,4})` matches and returned `K-{max+1:03d}`. Eliminated post-H-KMA refactor (per-task design-doc workspace shape does not issue K-IDs).
- **Commit attribution heuristic** (`_commits_since_task_started:746-778`): `git log --since=<task.json.createdAt>`, then filter by subjects containing the task name or slug tokens. If filter matches 0 → return all commits since createdAt. **Known bug** (Gap #1, §4.2): when `createdAt=""`, `--since` is empty and `git log` returns entire history. Skill Step 1 currently instructs main agent to prune manually; scaffolder should cap at e.g. 20 commits.
- **Touched-files extraction** (`_touched_files_for_task:731-744`): `git show --stat --format= --name-only <sha>` per commit, dedupe, exclude paths starting with `.laiath/`. **Known bug** (Gap #6): the `.laiath/` exclusion silently hides harness-task surfaces — a harness task's own scaffold returns empty `touched_files`.

### 2.4 Error Handling

All three new hooks exit 0 on any failure:
- `json.JSONDecodeError` on stdin → exit 0 (smoke-test case 7).
- Missing `transcript_path` / unreadable JSONL → exit 0 (empty entries list).
- Missing session task pointer (legacy `.laiath/.current-task` only without a sid) → pass through (reminder text shows `(unknown)`).

Archive status gate returns exit 1 with colored stderr message when `status != "completed"` and no `--force`; this is intentional and caller-facing.

Stale-pointer detection in `git_context.py` prints the warning but does not fail; the pointer is not cleared automatically (user's in-progress work could legitimately straddle such state).

### 2.5 Concurrency / Sequencing

Sequencing: `post-task-done-audit-reminder.py` is the single `PostToolUse:TaskUpdate` reminder; each hook's `additionalContext` accumulates into the main agent's next turn. (The design-doc reminder that once followed it was retired.)

Stop hook is single-threaded per turn. `stop_hook_active` flag prevents recursion when the hook blocks and the main agent re-enters.

---

## 3. SAS — Software Architecture Spec

### 3.1 Platform / Hardware Constraints

Windows-specific UTF-8 setup via `sys.stdout.reconfigure(encoding="utf-8", errors="replace")` in all three new hooks — matches the sibling pattern (`post-task-done-audit-reminder.py:20-23`, `post-step-done-audit-reminder.py:30-33`). Required because default Windows console codec is cp1252 and done-claim patterns include CJK characters.

Python 3.14 verified on the reference machine. Earlier Python 3.x should work; `dict | None` union syntax is 3.10+ (already required by sibling hooks).

### 3.2 Dependencies

No new third-party dependencies. Uses stdlib only: `json`, `os`, `re`, `sys`, `tempfile` (tests only), `subprocess` (tests only), `pathlib`, `datetime`. Hooks run under the Python interpreter resolved by `$(git rev-parse --show-toplevel)/.claude/settings.json` hook commands (`python` on PATH).

### 3.3 Integration Points

- **`.claude/settings.json`** is the wiring point. The Stop hook was registered:
  - `Stop` → `stop-audit-enforcer.py` (timeout 15s).
- **`.laiath/scripts/task.py`** subcommand registry (`commands` dict at `task.py:1405-1409`): adds `design-scaffold` entry.
- **`.claude/commands/laiath/task-design-doc.md`** auto-discovered by Claude Code's skill loader — becomes available as `Skill(skill="laiath:task-design-doc")` and `/laiath:task-design-doc` slash command.
- **Output target (post-H-KMA refactor)**: `.laiath/tasks/<task>/design-doc.md` (single workspace file; no K-NNN issued, no INDEX). The legacy dot-knowledge write-shape is preserved here for archaeology only.

### 3.4 Build / Deployment

No build step. Hooks are registered per-session at Claude Code startup. **Known constraint**: new hooks do not take effect in the currently-running session; user must restart Claude Code. Documented in this session's commit reports.

---

## 4. Current Status

### 4.1 Implementation Map

The work had no formal PRD with numbered acceptance criteria. Reconstructed criteria from the two commit bodies:

| Acceptance criterion | Status | Evidence |
|---|---|---|
| Stop hook catches verbal "done" claims (EN) | PASS | retired test `_test_stop_audit_enforcer.py` case 1 (no longer in the repo); 12 regex patterns in `stop-audit-enforcer.py:31-51` |
| Stop hook catches verbal "done" claims (ZH) | PASS | smoke-test case 7 (`没什么要做的` "nothing left to do" pattern) |
| Stop hook does not double-block after own re-entry | PASS | `stop-audit-enforcer.py:211-213` checks `stop_hook_active`; smoke-test case 4 |
| Stop hook respects `SKIP_DONE_AUDIT` bypass | PASS | cases 5, 6; `stop-audit-enforcer.py:196, 226-228` |
| Stop hook avoids false positive on `completely`/`completion` | PASS | case 8; word-boundary `\b` enforcement |
| `task.py archive` refuses non-completed status | PASS | manually verified in prior turn: `status=planning` rejected with exit 1 |
| `task.py archive --force` still allows archival | PASS | manually verified: exit 0, `task.json.status→completed`, `completedAt` set |
| Session task pointer (legacy `.current-task`) stale-pointer warning in text output | PASS | `get_context_text` output shows `[!] STALE POINTER` on current session (points to a task directory that no longer exists) |
| `task.py design-scaffold` emits all 10 promised JSON keys | PASS | self-audit §1; live dry-run against an archived task |
| Skill handles empty PRD (archived task) | CONDITIONAL | skill Step 1 mentions reconstruction path but Step 3 template assumes PRD content; **Gap #5 below** |
| Design-doc atomic-commit (three files as one commit) | CONDITIONAL | skill Step 6 specifies it, but hook text contradicts; **Gap #3 below** |

### 4.2 Gaps / Deferred

From the self-audit (report filed in prior turn, verdict CONDITIONAL, 6 gaps):

**HIGH / MEDIUM severity — not yet fixed**:
1. **`_commits_since_task_started` over-broad fallback** (`task.py`). When `task.json.createdAt == ""` AND the name heuristic matches zero commits, the function returns all repo history. A dry-run against an archived task confirmed 11+ unrelated commits bled in. Fix: cap at 20 commits when `created_at` empty, or require explicit `--since`. Deferrable because skill Step 1 tells the main agent to prune manually — functional but noisy.
2. **Commit ownership inconsistency** (`task-design-doc.md:241-260` vs the retired design-doc reminder hook). Skill Step 6 has the skill perform `git add + commit`; reminder-hook text says "do NOT commit — user reviews first" and "User commits". The two are contradictory. Fix: pick one (recommend skill auto-commits for atomicity) and align the other. Deferrable because first real invocation will force resolution.
3. **`touched_files` silently excludes `.laiath/` prefix** (`task_laiath.py::_touched_files_for_task`). Harness-task design docs (like this one) return empty `touched_files`. Fix: drop the exclusion or gate it on task type. Deferrable for laiath inference tasks; **material for this doc itself** — had to reconstruct manually.

**LOW severity — not fixed**:
4. `_next_k_id` fallback `max_id=32` was hardcoded; obsoleted by H-KMA refactor (no K-ID issuance).
5. Skill does not check `SKIP_DESIGN_DOC` on manual invocation (hook does). Fix: add marker check at Step 1 or explicitly document "manual = override".
6. Skill template (Step 3) assumes PRD content exists; no explicit "empty-PRD degradation" block. Fix: add a conditional template section for archived / PRD-less tasks.

**Intentionally deferred** (not gaps):
- Retroactive design-doc generation for the 70+ historical archived tasks. Manual on-demand via `/laiath:task-design-doc <name>` is supported; no batch driver.
- Level Zero `zeMemAllocDevice` follow-up from Flash-MoE §5.6 — different task, not this scope.

### 4.3 Benchmarks

Not a performance change. Hook latency budgets (from `settings.json` timeouts):
- `stop-audit-enforcer.py`: 15s (reads transcript JSONL, regex matching on up to last 80 entries)

Typical observed: <100ms per hook on Python 3.14 Windows.

### 4.4 Audit Findings

**Verdict**: CONDITIONAL. Independent audit subagent ran this turn.

Headline findings:
- Pipeline wiring is correct: all three new hooks registered in `settings.json` with `$(git rev-parse --show-toplevel)/` prefix per `docs/harness/hook-path-convention.md` convention, smoke tests pass (8/8 for Stop hook, 7/7 for design-doc hook), sibling hook-pattern match is clean.
- Three actionable HIGH/MEDIUM gaps in the scaffolder + skill text inconsistency, listed verbatim in §4.2 above. None block first use; all block "zero-noise" use.
- Stop hook's own detection triggered on this turn's `verdict: PASS/CONDITIONAL/FAIL` phrase in the commit body — a true positive for the pattern, false positive for intent (descriptive, not declarative). Word-boundary tuning is the mitigation path; no action required yet.

Do not upgrade this verdict: CONDITIONAL stays until §4.2 gaps 1, 2, 3 are resolved.

---

## References

- **Commits**:
  - `23f09a0b` harness(audit): close 4 bypasses — Stop hook, archive gate, stale-pointer detection
  - `91140ca7` harness(knowledge): auto-generate HLD/LLD/SAS design doc on task completion
- **Related knowledge**:
  - K-032 — hook path convention used (now at `docs/harness/hook-path-convention.md`)
- **Related harness docs**:
  - `.laiath/workflow.md` §"Post-Step / Post-Task Audit"
  - `.claude/agents/task-done-audit.md` — the subagent this pipeline funnels work to
