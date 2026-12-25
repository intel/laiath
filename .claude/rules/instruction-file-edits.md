---
paths:
  - "CLAUDE.md"
  - "AGENTS.md"
  - ".claude/rules/**"
  - ".laiath/workflow*.md"
  - ".claude/hooks/injection-budget.json"
  - ".claude/agents/**"
  - ".claude/commands/**"
  - ".claude/hooks/*.py"
---

# Instruction-File Edits

Editing a file that agents load as instructions needs the tests that read it. The table is `.claude/hooks/instruction-edit-tests.json` (path globs -> tests -> docs); this file does not copy it. Print the commands for your change: `python3 .claude/hooks/pre-push-harness-check.py --instruction-tests <changed paths>`.

- Always-loaded files (`CLAUDE.md`, `AGENTS.md`, `.claude/rules/**`, `.laiath/workflow*.md`, the budget manifest) -> injection budget, rule card, rule-sentence sync and context-limit tests -> load `docs/harness/hook-injection-methodology.md`.
- Agent cards (`.claude/agents/**`) -> agent-definition, executor-alignment and runner-manifest tests -> load `docs/harness/executor-vs-runner.md`.
- Commands (`.claude/commands/**`) -> context-limit and rule-sentence sync tests -> load `docs/harness/design-alignment-playbook.md` when many files state the same rule.
- Hook message sources (`.claude/hooks/*.py`) -> the hook's `verified_by` test in the budget manifest -> load `docs/harness/hook-injection-methodology.md`.
- Any added sentence -> run `python3 .laiath/scripts/ref_lint.py` and load `docs/harness/self-contained-references.md`; write no task-local id.
- Before the commit run each printed command (`run_tests.py --file` for a manifest key, plain `pytest` for a `.laiath/scripts/tests` file); a failure that also fails on a clean base is named as such in the PR text, never ignored.
- A Build+ULT stage for an instruction-file edit uses the `--instruction-tests` output as its ULT rows (under 2 minutes each).
