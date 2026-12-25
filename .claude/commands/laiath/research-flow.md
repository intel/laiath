---
description: Research-only flow (study a paper / survey / compare designs; no code change)
---

# /laiath:research-flow

Procedure for a research-only task (`task.json` `meta.workflow: "research"`). Interactive only. Not run: scope, plan, WP briefs, testset, implement, Build+ULT, runner/executor, check.

## 0. Entry
- Research-only = study a paper / survey / compare designs, no code change. Main decides at the first prompt; ask one question if unclear.
- Under `LAIATH_HEADLESS_GOAL=1` refuse: "research flow is interactive only".
- Create with `python ./.laiath/scripts/task.py create "<title>" --slug <s> --workflow research`, then `python ./.laiath/scripts/task.py start <task dir>` at once (the subtasks ledger and the monitor resolve the task through the session pointer `.laiath/.sessions/<sid>.task`). Run `task.py start` (or `task.py resume`) first thing in every new session (a new session has no pointer); `task.py finish` when the flow ends.
- The session-start task status ("NOT READY ... Write PRD" / "Continue with implement or check") does not apply to a research task: ignore it. The `task.py start` Task Force line: R2's parallel RESEARCH-READ agents are this flow's research step.

## R1 Frame
Read first: dispatch `research` with `RESEARCH-RECON: <question>`, `model: "sonnet"`, before asking. Then ask one focused question per message (one question at a time), prefer multiple choice. Offer 2-3 directions with trade-offs and a recommendation; the user confirms. Main writes `<task>/research-brief.md`: question, confirmed direction, sub-questions, out-of-scope. No `RESEARCH-READ` dispatch before the confirmation.

## R2 Read
Parallel `research` agents, one sub-question each, prompt line `RESEARCH-READ: <sub-question>`, `model: "sonnet"`. Each returns findings with numbered sources (repo `path:line`; external URL + short quote).

## R3 Synthesize
One `research` agent, prompt line `RESEARCH-SYNTH: <task dir>` (agent default model, opus); inputs = research-brief.md + the READ returns. The prompt carries the line `Explicitly asked: judge, compare and recommend.` Main writes the return unchanged to `<task>/research-report.md` with sections `## Question`, `## Answer / Conclusions`, `## Findings` (each claim cites `[n]`), `## Options compared` (when asked), `## Sources` (numbered), `## Review log`.

## R4 Check
Dispatch `task-done-audit` on research-report.md against research-brief.md. CONDITIONAL/FAIL -> back to R3 with the gaps. The audit-loop ITERATE text means, for a research task: re-dispatch RESEARCH-SYNTH with the gaps (no implement, check-findings.md or typecheck); its PASS design-doc reminder does not apply.

## R5 Review
Main first logs the R4 verdict as the first `## Review log` line (Edit of research-report.md), then plays the findings back in short chunks, one question at a time, and records each user verdict in `## Review log`. More sources -> R2; rework -> R3 (then R4 again). Log-only edits need no re-audit.

## R6 Promote
Only when the user asks: main creates `docs/models/<model>/<slug>.md` with the Write tool, the file starting with a `---` / `type: report` / `---` frontmatter, then runs `git add docs/models/<model>/<slug>.md` in the task's worktree. A headless run cannot promote (headless-main-gate.py classes a `workloads` path as source). No commit unless asked.

## Rules
- Main does no reading or searching itself and never asks the user what an agent can read.
- Each dispatch carries a `SUBTASK: t<N>` line (register with `subtasks.py add --owner research` / `--owner task-done-audit`).
- The Stop hooks stop-audit / phase-audit skip a research task, so check-ins may use ordinary words.
- The close message names the R4 `task-done-audit` verdict and carries the `## Phase Research — Skill/Knowledge Audit` block (kept for quality, not enforced).
