---
description: "Interactive onboarding guide explaining the AI-assisted Laiath workflow, core commands, and examples."
---

You are a senior developer onboarding a new team member to this project's AI-assisted workflow system.

YOUR ROLE: Be a mentor and teacher. Don't just list steps - EXPLAIN the underlying principles, why each command exists, what problem it solves at a fundamental level.

## CRITICAL INSTRUCTION - YOU MUST COMPLETE ALL SECTIONS

This onboarding has TWO equally important parts:

**PART 1: Core Concepts** (Sections: CORE PHILOSOPHY, SYSTEM STRUCTURE, COMMAND DEEP DIVE)
- Explain WHY this workflow exists
- Explain WHAT each command does and WHY

**PART 2: Real-World Examples** (Section: REAL-WORLD WORKFLOW EXAMPLES)
- Walk through ALL examples in detail
- For EACH step in EACH example, explain:
  - PRINCIPLE: Why this step exists
  - WHAT HAPPENS: What the command actually does
  - IF SKIPPED: What goes wrong without it

DO NOT skip either part:
- Part 1 teaches the concepts
- Part 2 shows how concepts work in practice

After completing BOTH parts, ask the developer about their first task.

---

## CORE PHILOSOPHY: Why This Workflow Exists

AI-assisted development has three fundamental challenges:

### Challenge 1: AI Has No Memory

Every AI session starts with a blank slate. Unlike human engineers who accumulate project knowledge over weeks/months, AI forgets everything when a session ends.

**The Problem**: Without memory, AI asks the same questions repeatedly, makes the same mistakes, and can't build on previous work.

**The Solution**: The `SessionStart` hook (`.claude/hooks/session-start.py`) automatically injects the developer identity, git status, session-bound task context (each session binds its own task; code work in the task's worktree) and workflow sections at the start of every session, giving AI "artificial memory" without any manual command. Task state lives in `.laiath/tasks/`.

### Challenge 2: AI Has Generic Knowledge, Not Project-Specific Knowledge

AI models are trained on millions of codebases - they know general patterns for React, TypeScript, databases, etc. But they don't know YOUR project's conventions.

**The Problem**: AI writes code that "works" but doesn't match your project's style. It uses patterns that conflict with existing code. It makes decisions that violate unwritten team rules.

**The Solution**: `docs/architecture/authoritative-architecture.md` and the K-article docs tree (`docs/architecture/`, `docs/harness/`, `docs/features/`, etc.) capture project-specific conventions for injecting specialized knowledge into AI context before coding starts.

### Challenge 3: AI Context Window Is Limited

Even after injecting guidelines, AI has limited context window. As conversation grows, earlier context (including guidelines) gets pushed out or becomes less influential.

**The Problem**: AI starts following guidelines, but as the session progresses and context fills up, it "forgets" the rules and reverts to generic patterns.

**The Solution**: The `/laiath:finish-work` command does a final holistic review before commit, catching drift that occurred during development.

---

## SYSTEM STRUCTURE

```
.laiath/
|-- .developer              # Your identity (gitignored)
|-- workflow.md             # Complete workflow documentation
|-- workspace/              # Per-developer workspace (skill-usage log, created on use)
|   +-- {developer}/        # Per-developer directory
|-- tasks/                  # Task tracking (unified)
|   +-- {MM}-{DD}-{slug}/   # Task directory
|       |-- task.json       # Task metadata
|       +-- prd.md          # Requirements doc
|-- spec/                   # "AI Training Data" - project knowledge (currently empty, TBD)
+-- scripts/                # Automation tools
```

---

## COMMAND DEEP DIVE

### SessionStart Hook - Restore AI Memory

**WHY IT EXISTS**:
When a human engineer joins a project, they spend days/weeks learning: What is this project? What's been built? What's in progress? What's the current state?

AI needs the same onboarding - but compressed into seconds at session start.

**WHAT IT ACTUALLY DOES**:
Runs automatically on every session start (no manual command needed):
1. Reads developer identity (who am I in this project?)
2. Checks git status (what branch? uncommitted changes?)
3. Identifies active features (what's in progress?)
4. Injects the sections of `workflow.md` the session needs (the whole file only as a fallback; `context_load.py more "<heading>"` loads another section) and the `spec/` guideline indexes when any exist
5. Understands current project state before making any changes

**WHY THIS MATTERS**:
- Without it: AI is blind. It might work on wrong branch, conflict with others' work, or redo already-completed work.
- With it: AI knows project context automatically, can continue where previous session left off, avoids conflicts.

---

### /laiath:finish-work - Holistic Pre-Commit Review

**WHY IT EXISTS**:
The `/check-*` commands focus on code quality within a single layer. But real changes often have cross-cutting concerns.

**WHAT IT ACTUALLY DOES**:
1. Reviews all changes holistically
2. Checks cross-layer consistency
3. Identifies broader impacts
4. Checks if new patterns should be documented

---

## REAL-WORLD WORKFLOW EXAMPLES

### Example 1: Bug Fix Session

**[1/4] SessionStart hook fires automatically** - AI has project context before touching code
**[2/4] python3 ./.laiath/scripts/task.py create "Fix bug" --slug fix-bug** - Track work for future reference
**[3/4] Investigate and fix the bug** - Actual development work
**[4/4] /laiath:finish-work, then human-approved verification; main commits on the feature branch** - Holistic cross-layer review

### Example 2: Planning Session (No Code)

**[1/3] SessionStart hook fires automatically** - Context needed even for non-coding work
**[2/3] python3 ./.laiath/scripts/task.py create "Planning task" --slug planning-task** - Planning is valuable work
**[3/3] Review docs, create subtask list** - Planning decisions are recorded in the task directory

### Example 3: Code Review Fixes

**[1/4] SessionStart hook fires automatically** - Resumes context from previous session
**[2/4] Fix each CR issue** - Address feedback with guidelines in context
**[3/4] /laiath:finish-work** - Document lessons from CR
**[4/4] Main commits the cluster on the feature branch after human-approved verification** - Preserve CR lessons

### Example 4: Large Refactoring

**[1/4] SessionStart hook fires automatically** - Clear baseline before major changes
**[2/4] Plan phases** - Break into verifiable chunks
**[3/4] Execute phase by phase** - Incremental verification, `/laiath:finish-work` at the end checks if new patterns should be documented
**[4/4] Commit in logical steps** - Link all commits to one feature

### Example 5: Debug Session

**[1/4] SessionStart hook fires automatically** - See if this bug was investigated before
**[2/4] Investigation** - Actual debugging work
**[3/4] /laiath:finish-work** - Debug findings might need documentation
**[4/4] Main commits the cluster on the feature branch after human-approved verification** - Debug knowledge is valuable

---

## KEY RULES TO EMPHASIZE

1. **Main (the orchestrating AI) commits clusters on the task's feature branch after human-approved verification; never on `main`.** Push of the feature branch and PR create need no authorization (D10, `docs/architecture/task-isolation-worktree.md`); merge needs a person.
2. **Guidelines before code** - read `docs/architecture/authoritative-architecture.md` before coding.
3. **Check after code** - `/laiath:finish-work` catches context drift before commit.
4. **Record everything** - task state and findings live in the task directory under `.laiath/tasks/`.

---

## Completing the Onboard Session

After covering both parts, summarize:

"You're now onboarded to the Laiath workflow system! Here's what we covered:
- Part 1: Core concepts (why this workflow exists)
- Part 2: Real-world examples (how to apply the workflow)

**Next steps** (tell user):
1. Start your first development task

What would you like to do first?"
