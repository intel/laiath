---
type: reference
---

# Prompt: General Harness, Tooling, or Investigation Task (`general`)

**Use when:** Harness scripts, Claude Code hooks, developer tooling, CI scripts, small refactors, or investigations that are not engine model/feature enablement.  
**Pipeline:** Composed by Main from the agents the work actually needs (stated in one line before starting); requires a `## Definition of done` in `prd.md`.  
**Hardware needed:** Usually CPU-only (any laptop); GPU only if your tooling tests touch GPU code.  
**Typical artifacts:** `.laiath/tasks/<task>/prd.md`, optional `plan.md`, `check-findings.md`, commits on `feat/<slug>`.

---

## What the harness will run

```text
Your prompt (with explicit Definition of done)
  │
  ├─▶ Main creates task (--type general) + worktree (feat/<slug>)
  ├─▶ Main writes prd.md with ## Definition of done & states the 1-line pipeline
  │
  ├─▶ [if design/trade-off exists] plan (opus) ──▶ design + work-package briefs
  ├─▶ implement (sonnet) ──▶ edits scripts/hooks/tooling + unit tests
  ├─▶ runner ──▶ executes pytest / linters
  ├─▶ check (opus) ──▶ independent review (mandatory for hooks/gates/scripts)
  └─▶ Main commits on feat/<slug>
```

> **Automatic re-typing:** If investigation reveals the task is actually engine model or feature enablement, the harness re-types it (`task.py set-type <task> feature-enable`) and enters the full gated pipeline.

---

## Copy-and-fill template

```text
--- copy from here ---
Task type: general

Goal: {{WHAT TOOL, SCRIPT, HOOK, OR INVESTIGATION TO DO}}

Context:
- Relevant files: {{PATHS TO SCRIPTS, HOOKS, OR CONFIGS}}
- Current behaviour: {{WHAT HAPPENS TODAY}}
- Desired behaviour: {{WHAT SHOULD HAPPEN INSTEAD}}

Definition of done:
- {{CONCRETE VERIFIABLE CHECK 1, e.g. pytest command passes}}
- {{CONCRETE VERIFIABLE CHECK 2, e.g. independent check review is clear}}
- {{CONCRETE VERIFIABLE CHECK 3, e.g. no regressions in existing CLI flags}}

Out of scope:
{{WHAT NOT TO TOUCH}}
--- copy to here ---
```

---

## Filled-in example

```text
Task type: general

Goal: Add a `--json` flag to `.laiath/scripts/task.py list` so external scripts can inspect active tasks without parsing human-formatted text.

Context:
- Relevant files: `.laiath/scripts/task.py`, `.laiath/scripts/task_cmds.py`, `.laiath/scripts/tests/`
- Current behaviour: `task.py list` prints indented bullet lines only.
- Desired behaviour: `task.py list --json` prints a JSON array of objects (`name`, `title`, `status`, `task_type`, `branch`, `assignee`, `parent`) sorted by name. Default text output stays unchanged.

Definition of done:
- `python .laiath/scripts/task.py list --json` exits 0 and outputs valid JSON matching active `task.json` files.
- Unit tests cover `--json` alone, `--json --mine`, `--json --status in_progress`, and unchanged text output.
- `.venv/bin/python -m pytest .laiath/scripts/tests/ -q` passes with zero regressions.
- Independent `check` review reports clear.

Out of scope:
Do not modify `task.json` schema or any hook scripts.
```

---

## Check it yourself when done

- Run the Python harness test suite from the worktree:
  ```bash
  .venv/bin/python -m pytest .laiath/scripts/tests/ -q
  ```
- Confirm self-contained references and open-source parity checks pass:
  ```bash
  .venv/bin/python .laiath/scripts/ref_lint.py check
  .venv/bin/python .laiath/scripts/scan_refs.py --diff
  ```

← Back to [Try the harness](../try-the-harness.md) · [All prompt templates](README.md)
