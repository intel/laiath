---
description: "Generate a consolidated HLD, LLD, SAS, and status design-doc.md inside a completed task workspace."
---

# Task Design Doc — Generate HLD / LLD / SAS / Status into the task workspace

Generate a single design document for a completed task at
`.laiath/tasks/<task>/design-doc.md` (HLD + LLD + SAS + Current Status, all
in one file). The design doc is co-located with the task per HLD §2.1.

**No K-NNN pointer is issued. No INDEX is updated. No separate long-form
file is written.** Cross-task wisdom (architecturally reusable trade-offs)
is promoted manually to the design-trade-off registry as a separate step.

**Intended trigger**: After a task is marked completed via `TaskUpdate status=completed`
and the `task-done-audit` subagent has returned `PASS`. The reminder to
invoke this skill is emitted from `.claude/hooks/audit-loop-enforcer.py`'s
PASS branch (function `_design_doc_reminder_block`). Earlier versions
registered a separate `post-task-design-doc-reminder.py` hook on
`PostToolUse:TaskUpdate`, but that fired before the audit could run and
let ordering-blind agents write design docs with unknown verdicts — that
hook was retired in commit `270e2ab9`. If audit returns CONDITIONAL or
FAIL, the design-doc reminder is intentionally withheld until the loop
closes with PASS (or the user accepts the remaining gaps on escalation
and manually invokes the skill).

**Manual invocation**: `/laiath:task-design-doc <task-name-or-path>`

---

## Step 1: Gather task context `[AI]`

Run the scaffolder to collect PRD, acceptance criteria, plan, touched files, and
commit history for the target task:

```bash
python3 .laiath/scripts/task.py design-scaffold <task-name-or-path>
```

The output is a single JSON object with these fields:
- `task_dir` — path under `.laiath/tasks/` or `archive/`
- `task_json` — full `task.json` contents
- `prd`, `acceptance`, `plan` — raw markdown strings (empty if file missing)
- `commits` — list of `{sha, subject}` heuristically attributed to this task
- `commits_name_matched` — `true` if the scaffolder narrowed commits by
  subject-name match; `false` means the list is the fallback window (you
  must manually prune)
- `commits_capped` — `true` when the list was capped at 20 because
  `createdAt` was empty AND no name match (noisiest case)
- `touched_files` — deduped list from those commits' `git show --name-only`,
  filtered by path class: workflow metadata (`.laiath/tasks/`,
  `.laiath/workspace/`, runtime state files) is excluded; implementation
  (`.laiath/scripts/`, `.laiath/workflow.md`,
  `.laiath/docs/`, all of `.claude/`, `laiath/**`) is included regardless
  of task type
- `touched_files_empty` — `true` when the filter yielded nothing.
  If `true`, the `is_harness_task` heuristic defaults to `false`; inspect
  the raw commit list and pick a routing manually before writing
- `is_harness_task` — heuristic: `true` when majority of touched files are
  under `.laiath/` or `.claude/`; informational only — does not affect the
  output location (which is always the task workspace)
- `has_prd` — `false` if `prd.md` is missing or whitespace-only; drives the
  empty-PRD degradation path in Step 3
- `suggested_slug` — kebab-case slug derived from `task.json.name`
- `suggested_paths.design_doc` — `.laiath/tasks/<task>/design-doc.md`

**Respect the `SKIP_DESIGN_DOC` marker**: the scaffolder refuses to run when
`task.json.description`/`subject`/`title` contains it (exit 1). Override with
`--force` only when the user explicitly asks for the doc anyway.

Read the scaffold JSON. Then independently verify using the hint flags:

- **`commits_name_matched=false`** or **`commits_capped=true`**: the commit
  list is noisy or capped. Run `git show <sha>` / `git log --oneline --grep`
  to prune to the commits that actually implement the task.
- **`touched_files`**: confirm this is the real implementation surface. Ignore
  lockfiles, generated targets, trivial test scaffolding.
- **`has_prd=true`**: use PRD acceptance criteria as-is; note any gap between
  PRD and code.
- **`has_prd=false`**: use the empty-PRD degradation template in Step 3 — do
  not fabricate acceptance criteria.

If the task is archived and `task.json` is empty, reconstruct design intent from
commit messages and touched files. Use the most recent `task-done-audit` report
from the transcript if available.

---

## Step 2: Decide scope `[AI]`

Before writing, decide what sections genuinely apply. A refactor doesn't need a
"SAS / Deployment" section; a new kernel doesn't need "Integration Points" if it
sits inside an existing FFI boundary. Omit sections that would only contain
filler. The template below is the maximum surface — cut what doesn't fit.

Ask: what would a new engineer need this doc for? Write for that reader, not
for audit compliance.

---

## Step 3: Plan the document body `[AI]`

The single design doc lives at `suggested_paths.design_doc`
(typically `.laiath/tasks/<task>/design-doc.md`). It carries HLD + LLD + SAS +
Current Status in one file. Use the template in Step 5.

### Empty-PRD degradation (when `has_prd=false`)

The template assumes an authoritative PRD. When `has_prd=false` (archived
tasks, harness self-improvement, ad-hoc refactors without a formal PRD),
make these substitutions:

- **§1.1 Problem**: reconstruct from commit bodies. Cite the commit subject
  that first mentioned the problem. Do not invent a narrative the commits
  don't support.
- **§1.2 Goals / Non-Goals**: infer from the diff's scope. If a commit
  touched A and B but not C, "not C" is a non-goal — call it out.
- **§4.1 Implementation Map — Acceptance criteria column**: replace
  "from PRD" with "reconstructed from commits". Use the commit subjects as
  the per-row header:

  ```
  | Reconstructed criterion | Status | Evidence |
  |---|---|---|
  | <distilled from commit subject> | PASS / FAIL / N/A | `<file:line>` |
  ```

  Do not fabricate acceptance criteria that no commit supports. If there
  were none, write `§4.1 — No formal acceptance criteria; this was an ad-hoc
  task. See commits list for intent.` and stop.
- **§4.4 Audit Findings**: if no `task-done-audit` was run (the task
  predates the audit hook), omit this section entirely and note in the
  header: `Audit verdict: not run (task predates audit hook)`.

**Writing rules**:
- Cite `file:line` for every claim about code. Grep-friendly names only.
- Do not restate the diff; explain intent, contracts, invariants.
- Keep prose tight. One page of signal beats ten pages of boilerplate.
- No emojis, no marketing language.
- If audit was `CONDITIONAL`, mirror caveats in §4.4 — do not upgrade the verdict.

---

## Step 4: (reserved)

(Previously: "write the pointer article." No pointer is issued under the
co-located workspace design-doc shape. Step retained as a placeholder so
downstream step numbering stays stable.)

---

## Step 5: Write the workspace design doc `[AI]`

Write to `suggested_paths.design_doc`
(`.laiath/tasks/<task>/design-doc.md`).

### Template

```markdown
# <Task Title> — Design & Implementation

**Task**: `<task_dir>`
**Status**: <completed | conditional | partial>
**Date**: <YYYY-MM-DD>
**Audit verdict**: <PASS | CONDITIONAL | FAIL — omit if audit not run>
**Branch / Commits**: `<branch>` @ <first-sha>..<last-sha>

---

## 1. HLD — High-Level Design

### 1.1 Problem
<Why this task exists; what was broken, missing, or inefficient. Cite concrete
evidence: a benchmark number, a stack trace, a failing test. Do not restate the
PRD verbatim — distill it.>

### 1.2 Goals / Non-Goals
- **Goals**: <bulleted, verifiable>
- **Non-Goals**: <explicitly out of scope — often the more important list>

### 1.3 Architecture Overview
<ASCII diagram or prose of new/changed component boundaries. Do not redraw the
whole system — only show what changed.>

### 1.4 Key Interfaces
<Signatures of public functions / traits / FFI entries touched. Use the actual
symbol names as they appear in code (grep-friendly).>

### 1.5 Data Flow
<How data moves through the change. Omit if no data-flow change.>

---

## 2. LLD — Low-Level Design

### 2.1 Module Breakdown
| Module / File | Role | Key Symbols |
|---|---|---|
| `<file:line>` | <one-liner> | <function/struct names> |

### 2.2 Data Structures
<New types with fields and invariants. Cite `file:line`.>

### 2.3 Algorithms
<Non-obvious algorithmic choices. Complexity, edge cases, why this over
alternatives.>

### 2.4 Error Handling
<What fails, how it surfaces, what the caller sees. Skip if no new error paths.>

### 2.5 Concurrency / Sequencing
<Thread safety, queue ordering, async boundaries. Skip if single-threaded.>

---

## 3. SAS — Software Architecture Spec

### 3.1 Platform / Hardware Constraints
<Arc-specific, Xe2-specific, UMA vs dGPU branching, memory budget.>

### 3.2 Dependencies
<New crates / oneAPI / SYCL features / external tools.>

### 3.3 Integration Points
<Where this plugs in: FFI boundary, KernelBackend trait, ModelConfig field,
CLI flag.>

### 3.4 Build / Deployment
<Build-script changes, feature flags, runtime requirements. Skip if none.>

---

## 4. Current Status

### 4.1 Implementation Map
| Acceptance criterion | Status | Evidence |
|---|---|---|
| <from PRD> | PASS / FAIL / N/A | `<file:line>` or `<test name>` |

### 4.2 Gaps / Deferred
<Explicitly-deferred items (link to PRD section) plus gaps found by audit.
Each: what's missing, where, and what signals it's safe to defer.

**Forward-deferred items**: open a GitHub issue assigned to the current
owner; label `deferred`. Cite the issue here as `see issue #NNN`. The
legacy `docs/pending-tasks/` tree has been removed; defer via issues only.>

### 4.3 Benchmarks (if applicable)
| Metric | Baseline | After | Delta |
|---|---|---|---|

### 4.4 Audit Findings
<Verdict + headline findings from `task-done-audit`. If CONDITIONAL, list the
caveats. If FAIL, this doc should not have been generated — escalate instead.>

---

## References

- **Commits**: <sha list>
- **Related task workspaces**: <other .laiath/tasks/* the reader should consult>
- **External refs**: <papers, upstream PRDs, hardware docs>
```

The doc lives only in the task workspace. No INDEX, no pointer, no separate
long-form file.

---

## Step 6: Cross-task wisdom promotion (manual, separate channel) `[AI]`

If this task produced an architecturally-reusable trade-off (cross-task,
spans multiple files, would be lost in the per-task workspace), promote it
manually to the design-trade-off registry. This is the channel described in
memory `feedback_k085_per_phase` and is INTENTIONALLY a separate, manual
step from the auto-emitted workspace design doc.

The auto-emission path does NOT touch the registry. The registry update is
performed by the human (or by an explicit follow-up task), not by this skill.

If nothing in this task crosses task boundaries, skip this step entirely.

---

## Step 7: Report to the user `[AI]`

Keep the report to ~10 lines:

```
Design doc generated for <task-dir>:
  Path:   .laiath/tasks/<task>/design-doc.md  (<N> lines)

Highlights:
  - <1 line from §1.2 Goals>
  - <1 line about audit verdict>
  - <1 line about any deferred items>

Cross-task wisdom (manual follow-up, if any):
  - <one-line summary of any trade-off worth promoting to the registry>
```

Do not re-render the whole doc.

---

## What NOT to do

- **Do not write a design doc for a trivial task** (typo, comment, single-line
  change). If the scaffold shows fewer than ~30 lines of touched code, skip
  this skill.
- **Do not upgrade the audit verdict.** CONDITIONAL stays CONDITIONAL.
- **Do not invent acceptance criteria not in the PRD.** If PRD lacks criteria,
  say so in §4.1.
- **Do not duplicate the commit body.** Commit has its own audience (git
  history); design doc is for future engineers reading the codebase.
- **Do not issue a K-NNN pointer.** The co-located workspace design doc is
  the only output. K-NNN issuance for workspace design docs was retired
  when the legacy central knowledge tree was removed.
- **Do not write any INDEX file.** No INDEX is maintained for workspace
  design docs.

---

## Bypass

- Per-task: include `SKIP_DESIGN_DOC` in the task description. The reminder
  hook will not fire.
- Per-session: `export SKIP_DESIGN_DOC=1` before launching Claude Code.
