# Brainstorm — Diverge/Converge Templates, ADR-lite & Target PRD Structure

Reference companion for `.claude/commands/laiath/brainstorm.md` covering Step 5–8 templates, final PRD structure, anti-patterns, and workflow handoff.

---

## Step 5: Expansion Sweep (DIVERGE) — Message Template

After summarizing the goal, broaden thinking across **Future evolution**, **Related scenarios**, and **Failure & edge cases** (1–2 bullets each):

```markdown
I understand you want to implement: <current goal>.

Before diving into design, let me quickly diverge to consider three categories (to avoid rework later):

1. Future evolution: <1–2 bullets>
2. Related scenarios: <1–2 bullets>
3. Failure/edge cases: <1–2 bullets>

For this MVP, which would you like to include (or none)?

1. Current requirement only (minimal viable)
2. Add <X> (reserve for future extension)
3. Add <Y> (improve robustness/consistency)
4. Other: describe your preference
```

Update `prd.md`: MVP items → `Requirements`; excluded items → `Out of Scope`.

---

## Step 6: Q&A Loop (CONVERGE) — Question Format

Priority: (1) MVP scope boundary, (2) preference decisions with concrete options, (3) MVP-critical failure/edge behavior, (4) testable acceptance criteria.

```markdown
For <topic>, which approach do you prefer?

1. **Option A** — <what it means + trade-off>
2. **Option B** — <what it means + trade-off>
3. **Option C** — <what it means + trade-off>
4. **Other** — describe your preference
```

After each answer, immediately update `prd.md` (`Open Questions` → `Requirements`, `Acceptance Criteria`, `Out of Scope`).

---

## Step 7: Propose Approaches + Record Decisions (Complex Tasks)

> **Task Force Auto-Launch**: Always launch a Brainstorm Task Force for approach comparison (`/laiath:task-force` with type `brainstorm` and problem = `"<summarize decision needed + constraints from PRD>"`). Plan agent + red team run in debate mode, then synthesizer returns a structured ADR.

Propose 2–3 feasible approaches (`Approach A (Recommended)` / `Approach B` with How / Pros / Cons), then record the chosen direction in `prd.md`:

```markdown
## Decision (ADR-lite)

**Context**: Why this decision was needed
**Decision**: Which approach was chosen
**Consequences**: Trade-offs, risks, potential future improvements
```

---

## Step 8: Final Confirmation & Subtask Decomposition

```markdown
Here's my understanding of the complete requirements:

**Goal**: <one sentence>
**Task Type**: <FE | ME | BF | PO | MAINT>
**Requirements**: ...
**Acceptance Criteria**:
* [ ] ...
**Definition of Done**: ...
**Out of Scope**: ...
**Technical Approach**: <brief summary + key decisions>
**Validation**: test set designed by `plan` in Design (S-591)
**Implementation Plan (small PRs)**:
* PR1: <scaffolding + tests + minimal plumbing>
* PR2: <core behavior>
* PR3: <edge cases + docs + cleanup>

Does this look correct? If yes, I'll proceed with implementation.
```

For multi-workstream tasks, create linked subtasks:

```bash
CHILD1=$(python3 ./.laiath/scripts/task.py create "Child task 1" --slug child1 --parent "$TASK_DIR")
CHILD2=$(python3 ./.laiath/scripts/task.py create "Child task 2" --slug child2 --parent "$TASK_DIR")
python3 ./.laiath/scripts/task.py add-subtask "$TASK_DIR" "$CHILD_DIR"
```

---

## PRD Target Structure (Final)

```markdown
# <Task Title>

## Goal
<why + what>

## Requirements
* ...

## Acceptance Criteria
* [ ] ...

## Definition of Done
* ...

## Technical Approach
<key design + decisions>

## Decision (ADR-lite)
Context / Decision / Consequences

## Out of Scope
* ...

## Technical Notes
<constraints, references, files, research notes>
```

---

## Anti-Patterns & Workflow Integration

Hard avoid:
- Asking the user for code/context derivable from the repo
- Asking the user to pick an approach before presenting concrete options
- Asking meta questions ("should I search?")
- Skipping expansion/edge-case sweep or letting Q&A drift without updating `prd.md`

Handoff once Step 8 is confirmed:
- Phase 1 of Task Workflow is skipped (`prd.md` and task dir already exist).
- Proceed to Phase 2 (Code-Spec Depth Check → Research codebase → Configure context → Activate task) and Phase 3 (`Design` → `Implement` → `Review` → `Validate` → `Check gate` → `/laiath:finish-work`).
