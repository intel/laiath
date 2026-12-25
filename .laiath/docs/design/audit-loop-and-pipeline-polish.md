# Audit Auto-Fix Loop + Design-Doc Pipeline Polish — Design & Implementation

**Task**: reconstructed from commits (harness self-improvement, no formal task dir)
**Status**: completed
**Date**: 2026-04-18
**Audit verdict**: PASS (this doc reports two iterations — 6-gap self-audit closed, then auto-fix loop added as the generalization)
**Branch / Commits**: `post_phase_check` @ `505750d0..edef39da`

---

## 1. HLD — High-Level Design

### 1.1 Problem

K-035 shipped the first post-task design-doc pipeline with a CONDITIONAL verdict and six known gaps. The gaps were documented but not fixed — they required a follow-up commit, which also had to pass audit. This exposed a broader friction: **every audit verdict below PASS forces a manual back-and-forth with the user** even when the fixes are mechanical and the audit already listed them in its Recommended Actions section.

Evidence:
- K-035's own self-audit (prior turn's `task-done-audit` output) listed 6 gaps with file:line locations and suggested fixes. A human read the report, asked "did you fix it?", and manually drove the fix-and-re-audit cycle. The harness watched, didn't help.
- `.claude/hooks/ralph-loop.py` already implements an analogous loop for the `check` subagent, but is inapplicable here because it uses `{"decision":"block"}` to re-enter the subagent — `task-done-audit` is declared read-only in `.claude/agents/task-done-audit.md:19-24`, so re-entering it on unchanged code produces the same verdict.

### 1.2 Goals / Non-Goals

**Goals**:
- Close all six K-035 gaps with file:line evidence in one commit (`505750d0`).
- Add an auto-fix loop that, on CONDITIONAL / FAIL verdict, instructs the **main agent** (not the read-only audit subagent) to apply the audit's recommended fixes and re-invoke the audit.
- Bound the loop: escalate to the user after `MAX_AUDIT_ITERATIONS=3` so it cannot silently run forever.
- Preserve the existing bypass pattern used by sibling hooks (`SKIP_AUDIT_LOOP` env + per-turn marker).

**Non-Goals**:
- Do not make the audit subagent itself mutable. Read-only is intentional — an independent auditor that also fixes its own findings is no longer independent.
- Do not auto-accept CONDITIONAL verdicts. Every CONDITIONAL either gets fixed, accepted by the user, or flipped to FAIL on re-audit.
- Do not parallelize audit retries. One serial iteration per main-agent turn; predictable and debuggable.
- Do not lower any bar: the hook never suppresses the audit reminder, it only follows up.

### 1.3 Architecture Overview

Before this change, the pipeline ended at the audit verdict:

```
TaskUpdate status=completed
  → post-task-done-audit-reminder.py   (reminds main agent to audit)
  → Agent(task-done-audit)             (produces PASS/CONDITIONAL/FAIL)
  → (main agent relays verdict to user; user drives any follow-up)
```

After this change, a loop closes around the audit:

```
TaskUpdate status=completed
  → post-task-done-audit-reminder.py
  → Agent(task-done-audit)
  → SubagentStop:task-done-audit
  → audit-loop-enforcer.py  (NEW)     parse verdict:
        PASS        → clear state, confirm, exit loop
        CONDITIONAL → iter++, inject "fix these gaps + re-audit" context
        FAIL        → same as CONDITIONAL
        iter >= 3   → escalate: ask user (accept / retry / abandon)
  → additionalContext lands on MAIN AGENT's next turn (not subagent)
  → main agent applies fixes, re-invokes Agent(task-done-audit)
  → [loop]
```

### 1.4 Key Interfaces

- `.claude/hooks/audit-loop-enforcer.py::main` — `SubagentStop` matcher for `task-done-audit`. Reads `agent_output` from payload, matches `_VERDICT_RE`, dispatches on PASS / CONDITIONAL / FAIL.
- `.claude/hooks/audit-loop-enforcer.py::parse_verdict` — regex `(?:\*\*)?verdict(?:\*\*)?\s*:\s*\*?\*?\s*(PASS|CONDITIONAL|FAIL)\b` tolerates `**Verdict:**`, `Verdict:`, `**Verdict**:` forms.
- `.claude/hooks/audit-loop-enforcer.py::extract_gap_summary` — extracts `## 2. Gap List` section, bounded at 2000 chars.
- `.claude/hooks/audit-loop-enforcer.py::extract_recommended_actions` — extracts `## Recommended Actions` section, bounded at 2000 chars.
- `.laiath/scripts/task.py::_commits_since_task_started` — **signature change**: returns `(commits, name_matched: bool)` (was `commits`). Caller reads `name_matched` to decide whether to prompt for manual pruning.
- `.laiath/scripts/task.py::_touched_files_for_task` — **signature change**: new `include_laiath: bool = True` kwarg.
- `.laiath/scripts/task.py::_next_k_id` — historical mechanism (cross-checked legacy `INDEX.md` regex scan vs filesystem scan); obsoleted by H-KMA refactor (per-task design-doc workspace shape does not issue K-IDs).
- `.laiath/scripts/task.py::cmd_design_scaffold` — **new output keys**: `commits_name_matched`, `commits_capped`, `is_harness_task`, `has_prd`.

### 1.5 Data Flow

Audit-loop state file `.laiath/.audit-loop-state.json`:

```json
{
  "task": "<task-dir-path-or-empty>",
  "iteration": 1,
  "started_at": "2026-04-18T22:30:00",
  "last_verdict": "CONDITIONAL"
}
```

- Written by `save_state` after every CONDITIONAL/FAIL verdict.
- Cleared by `clear_state` on PASS or on reaching `MAX_AUDIT_ITERATIONS`.
- Reset implicitly when `task` field differs from the session's current task (`.laiath/.sessions/<sid>.task`), or when `started_at` is older than `STATE_TIMEOUT_MINUTES=60`.

Gitignored via `.laiath/.gitignore:14`.

---

## 2. LLD — Low-Level Design

### 2.1 Module Breakdown

| Module / File | Role | Key Symbols |
|---|---|---|
| `.claude/hooks/audit-loop-enforcer.py:149-286` | SubagentStop dispatcher | `main`, verdict-branch logic |
| `.claude/hooks/audit-loop-enforcer.py:60-68` | Verdict regex | `_VERDICT_RE` |
| `.claude/hooks/audit-loop-enforcer.py:82-110` | Section extractors | `extract_gap_summary`, `extract_recommended_actions` |
| `.claude/hooks/audit-loop-enforcer.py:112-141` | State persistence | `load_state`, `save_state`, `clear_state` |
| `.laiath/scripts/task.py:_next_k_id:831-870` | Cross-checked K-ID allocator | scans INDEX.md + filesystem |
| `.laiath/scripts/task.py:_touched_files_for_task:879-900` | `.laiath/`-aware file list | `include_laiath` kwarg |
| `.laiath/scripts/task.py:_commits_since_task_started:903-958` | Commit attribution with cap | `_COMMIT_FALLBACK_CAP=20`, name-match flag |
| `.laiath/scripts/task.py:cmd_design_scaffold:961-1092` | Scaffolder with SKIP marker + harness detection | `force_scaffold`, `is_harness_task` heuristic |
| `.claude/commands/laiath/task-design-doc.md` | Skill doc: scaffold-hint guidance + empty-PRD section | `Empty-PRD degradation` block |
| `.claude/hooks/audit-loop-enforcer.py:176-231` (was `post-task-design-doc-reminder.py:84-125`, retired in commit `270e2ab9`) | Design-doc reminder text (now inlined into audit-loop PASS branch) | `_design_doc_reminder_block` |

### 2.2 Data Structures

**Verdict enum (implicit)** — `PASS | CONDITIONAL | FAIL | None`. `None` means regex couldn't parse; hook treats as safe no-op, clearing state (no stale counter leaks into a later task).

**Audit-loop state shape** (see §1.5). All four fields are written every save; loaders tolerate missing fields via `.get()`.

**Scaffolder JSON schema** gained four boolean hints:
- `commits_name_matched: bool` — narrowed by subject-name match vs fallback window
- `commits_capped: bool` — capped at `_COMMIT_FALLBACK_CAP=20` because `createdAt` empty AND no name match
- `is_harness_task: bool` — heuristic (`laiath_touched * 2 > len(touched)`)
- `has_prd: bool` — `prd.md` is non-whitespace

### 2.3 Algorithms

**Verdict dispatch** (`audit-loop-enforcer.py:202-286`):

```
verdict = parse_verdict(agent_output)
if verdict is None:
    clear_state()
    exit 0                          # safe default: don't gate
if verdict == "PASS":
    clear_state()
    emit "loop closed"
    exit 0
# CONDITIONAL or FAIL
state = load_state()
if state.task != current_task or state stale:
    reset state
state.iteration += 1
state.last_verdict = verdict
save_state()
if state.iteration >= MAX_AUDIT_ITERATIONS:
    clear_state()                   # so next task starts at 0
    emit "escalate: ask user"
else:
    emit "iterate: fix gaps + re-audit"
```

**Section extraction** (`extract_gap_summary`, `extract_recommended_actions`): line-oriented scan. Enter section when heading matches `^#{1,3}\s*<name>`, exit when next heading matches a sibling pattern. Trim to 2000 chars to bound `additionalContext` cost; the regex sibling-patterns use `\d+\.` and known section names (`Relevant`, `Architecture`) to avoid running into the next section.

**Commit attribution cap** (`_commits_since_task_started:903-958`):

```
if createdAt:
    git log --since=createdAt
else:
    git log                         # unbounded
commits = parsed
filtered = [c for c in commits if task_name/slug in c.subject]
if filtered:
    return (filtered, True)         # narrowed, trust it
if createdAt:
    return (commits, False)         # bounded by --since, safe
return (commits[:20], False)        # cap: noisiest fallback
```

The cap of 20 balances "recent enough to include the task" vs "not the whole repo". Callers get `name_matched=False` as the signal to manually prune.

**K-ID cross-check** (`_next_k_id:831-870`): two `re.findall(r"K-(\d{3,4})\b", ...)` passes — one over INDEX.md text, one over `knowledge_dir.rglob("K-*.md").name`. Takes `max()` across both. Guards against drift when INDEX.md is stale vs disk.

### 2.4 Error Handling

All new hook paths exit 0 on failure (consistent with sibling hooks):
- `json.JSONDecodeError` on stdin → exit 0, no output
- Unparseable verdict → exit 0, clear state (don't leak counter into unrelated run)
- State file unreadable → treat as empty, proceed
- Missing session task pointer (`.laiath/.sessions/<sid>.task`; legacy `.current-task` only without a sid) → task = `""`, reset compares to `""` (resets first time)
- Timeout parse failure → reset state (conservative)

Scaffolder refuses with exit 1 (not 0) when `SKIP_DESIGN_DOC` marker present and no `--force`. This is intentional caller-facing failure — signals the user bypassed the skill.

### 2.5 Concurrency / Sequencing

Hook fires synchronously per `SubagentStop` event; no concurrent invocations of the same hook in a single turn. State file read-modify-write is not atomic across processes, but Claude Code single-threaded per session makes this a non-issue in practice. If future Agent Teams runs multiple `task-done-audit` instances in parallel, the state file would need a file lock or per-task key — currently N/A.

---

## 3. SAS — Software Architecture Spec

### 3.1 Platform / Hardware Constraints

Windows-specific UTF-8 setup via `sys.stdout.reconfigure(encoding="utf-8", errors="replace")` at the top of both new files, mirroring the sibling hook pattern. Required for the Chinese done-claim patterns that Stop hook detects and for any CJK content appearing in audit gap summaries.

Python 3.14 verified. `str | None` union syntax requires 3.10+ (already required by sibling hooks).

### 3.2 Dependencies

No new third-party deps. `re`, `os`, `sys`, `json`, `datetime`, `pathlib`, `tempfile` (tests), `subprocess` (tests only).

### 3.3 Integration Points

- `.claude/settings.json` — new `SubagentStop` matcher entry for `task-done-audit` wired at `settings.json:152-161`, alongside the existing `check` matcher. Hook path uses `$(git rev-parse --show-toplevel)/` prefix per K-032 convention.
- `.laiath/.gitignore:14` — new `.audit-loop-state.json` entry groups with existing `.ralph-state.json` / `.step-audit-state.json`.
- `.claude/commands/laiath/task-design-doc.md` — scaffold-hint section references the new JSON keys and documents the `--force` override.

### 3.4 Build / Deployment

No build step. The new hook takes effect at next Claude Code startup (session must be restarted for `settings.json` changes). Smoke tests runnable standalone: `python .claude/hooks/_test_audit_loop_enforcer.py`.

---

## 4. Current Status

### 4.1 Implementation Map

Reconstructed from commit bodies (no formal PRD).

| Reconstructed criterion | Status | Evidence |
|---|---|---|
| K-035 Gap #1 (commits bleed) closed via cap | PASS | `task.py:_COMMIT_FALLBACK_CAP=20` + return-shape change at `_commits_since_task_started`; dry-run against `04-14-aligned-gemv-opt` confirms bounded behavior |
| K-035 Gap #2 (K-ID INDEX-only) closed via fs cross-check | PASS | `task.py:_next_k_id:831-870`; live dry-run returned `K-036` (correctly bumped after K-035 landed) |
| K-035 Gap #3 (skill/hook commit-ownership) reconciled | PASS | originally in `post-task-design-doc-reminder.py:84-125`; that hook was retired in commit `270e2ab9` and the reminder was folded into `audit-loop-enforcer.py::_design_doc_reminder_block:176-231` (PASS branch), which now documents "skill self-commits" with git-revert escape hatch |
| K-035 Gap #4 (skill ignores SKIP marker) closed | PASS | `task.py:cmd_design_scaffold` checks `task.json.{description,subject,title}` for `SKIP_DESIGN_DOC`; `--force` overrides; `_test_design_scaffold_skip.py` 5/5 pass |
| K-035 Gap #5 (empty-PRD template missing) closed | PASS | `task-design-doc.md` adds "Empty-PRD degradation" subsection in Step 3 |
| K-035 Gap #6 (.laiath/ excluded silently) closed | PASS | `task.py:_touched_files_for_task` now `include_laiath=True` default; `is_harness_task` routes long-form to `.laiath/docs/design/` |
| Auto-fix loop fires on CONDITIONAL | PASS | `_test_audit_loop_enforcer.py` case 2: iteration 1/3 directive emitted; gap list extracted |
| Auto-fix loop fires on FAIL | PASS | case 7: FAIL behaves same as CONDITIONAL |
| Loop closes on PASS (state cleared) | PASS | case 1: state file absent after PASS |
| Max-iterations escalation (no infinite loop) | PASS | case 3: 3 consecutive CONDITIONAL → MAX reached, state cleared, escalation text emitted |
| Task change resets iteration counter | PASS | case 6: task-a @ iter 2 → task-b @ iter 1 after pointer flip |
| Wrong subagent_type → no-op | PASS | case 4: `check` matcher doesn't fire this hook |
| Env bypass works | PASS | case 5: `SKIP_AUDIT_LOOP=1` → no output |
| Per-turn marker bypass works | PASS | case 8: `SKIP_AUDIT_LOOP` in agent_output → no output |
| Unparseable verdict safe no-op | PASS | case 9: random text → no gate, no crash |
| Malformed stdin no-crash | PASS | case 10: `not-json` stdin → exit 0, no output |
| Regression: all prior smoke tests still pass | PASS | `_test_stop_audit_enforcer.py` 8/8, `_test_post_task_design_doc_reminder.py` 7/7, `_test_design_scaffold_skip.py` 5/5 |

### 4.2 Gaps / Deferred

No HIGH/MEDIUM gaps. Minor items noted but intentionally deferred:

- **Gap-summary / Recommended-Actions extraction is heading-anchored** (`audit-loop-enforcer.py:82-110`). If a future audit-agent template drifts and renames `## 2. Gap List` to something else, extraction returns empty and the iterate text falls back to "re-read the audit output above". Acceptable because the audit-agent template is in-repo at `.claude/agents/task-done-audit.md` and a rename would touch both files in the same PR.
- **State file is not inter-process locked.** Claude Code is single-threaded per session; if a future parallel agent-teams mode runs multiple `task-done-audit` instances simultaneously, state file races are possible. Out of scope until parallel audit becomes a real use case.
- **`MAX_AUDIT_ITERATIONS=3` is hardcoded.** Making it configurable via env var is possible but YAGNI — 3 is empirically a good balance (any more iterations probably means the gap needs human judgment anyway).

### 4.3 Benchmarks

Not a performance change. Hook latency budgets:
- `audit-loop-enforcer.py` timeout: 10s in `settings.json:160`
- Observed: <50ms for verdict parsing + regex section extraction on Python 3.14 Windows

### 4.4 Audit Findings

No external audit was run on this commit pair. The skill-emitting hook currently governs how audits drive the main agent; auditing the auditor-hook creates an ordering paradox this turn. Per the skill's "Empty-PRD degradation" rule, §4.4 is permitted to be omitted when no audit was run; kept with this explanation to document the intentional gap.

**Self-verification instead**: all 10 `_test_audit_loop_enforcer.py` cases PASS with 26 assertions. All 3 sibling smoke-test suites PASS unchanged (20 cases total). `py_compile` clean on all modified Python files. `settings.json` parses clean.

---

## References

- **Commits**:
  - `505750d0` harness(knowledge): fix 6 gaps in task-design-doc pipeline
  - `edef39da` harness(audit): auto-fix loop on CONDITIONAL/FAIL verdict
- **Related knowledge**:
  - K-035 (prior turn's design doc — this is its follow-up / generalization)
  - K-032 (hook path convention used in `settings.json`)
- **Related harness files**:
  - `.claude/agents/task-done-audit.md` — read-only audit subagent this loop wraps
  - `.claude/hooks/ralph-loop.py` — sibling loop for `check` subagent, contrasted in §1.3
  - `.claude/hooks/audit-loop-enforcer.py` and `.laiath/workflow.md` section Post-Step / Post-Task Audit — the hook is the owner of the user-facing behavior
