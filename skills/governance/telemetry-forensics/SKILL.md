---
name: telemetry-forensics
description: LAIATH telemetry forensics playbook suite (`S-608`). Multi-dimensional archive and in-flight transcript forensics (ten discovery dimensions, encrypted-thinking side-channel triage), six stage playbooks (fetch, parse, audit, root cause, policy-gated fix, close), a standalone pause/stop verification and replay section on the user's TP/FP/IB/VB definitions, role cards for runner/executor/research/debug/check dispatches, templates, appendices of agreements, glossary, failure patterns and decisions, and a suite self-check script. Use when given a compressed Claude Code / LAIATH telemetry archive (`.7z`, `.tar.zst`, `.tar.gz`, `.zip`), an extracted session folder, or an in-flight transcript to audit gaps, hook errors, Stop-gate pause/stop outcomes, user-prompt hazards, and silent reasoning/conduct defects, then root-cause and fix them.
---

# LAIATH Telemetry Forensics Playbook Suite (`S-608`)

This file is a thin router. Stage procedures, templates, role cards and appendices live next to it; the index and the inventory of every existing telemetry instruction is [README.md](README.md). Self-check: `python3 -I skills/governance/telemetry-forensics/scripts/suite_check.py`.

## 0. Why Multi-Channel + Cold-Start Behavioral Analysis Is Mandatory

On Claude Code `>= 2.1.322`, **`>99%` of `assistant` `"type":"thinking"` blocks are encrypted** (`"thinking": ""`, `"thinkingDisplay": "updates"`). Note also that raw grep over debug logs counts echoed request-history blobs (`api-request-blob`), so parsers MUST filter `record.type == "assistant"`.

Relying solely on `harness-gaps.md`, `hookErrors`, or `.message.content[].thinking` misses silent failures. Every telemetry audit therefore combines:
1. **Deterministic 10-Dimension Extraction (`scripts/telemetry_forensics.py`, `D1`–`D10`)** across main + subagent JSONLs, Antigravity `transcript.jsonl` / `history.jsonl`, `.laiath/tasks/**`, `.laiath/.claim-ledger/**`, `.laiath/.option-pipeline/events.jsonl`, and unmerged git branches; and
2. **Standalone Cold-Start Behavioral Analysis** — an independent read-only subagent acting as a semantic trajectory analyzer (not a regex rule executor) over human turns, skill loads, claim audits, and decision escalations.

## 1. Safe Extraction & 10-Dimension Scanner (`scripts/telemetry_forensics.py`)

Run stdlib-only `telemetry_forensics.py` into an untracked scratch directory:

```bash
python3 -I skills/governance/telemetry-forensics/scripts/telemetry_forensics.py \
  --archive "<archive-file-or-dir>" \
  --work-dir "<scratch-dir>" \
  --repo-root "." \
  --stall-min 10 \
  --json-out "<out-dir>/forensics-report.json" \
  --md-out "<out-dir>/forensics-summary.md"
```

- **Archive safety (`extract_archive_safely`):** Before extracting `.7z`, `.tar.zst`, `.tar.gz`, `.tgz`, `.tar`, or `.zip`, every member is inspected; absolute paths, `..` traversal components, and symlinks/hardlinks escaping `--work-dir` abort with `exit 2` before writing a byte.

### The 10 Discovery Dimensions

| Dim | Target Signal | Primary Sources & Fast Locators |
| :-- | :------------ | :------------------------------ |
| **`D1`** | Recorded harness gaps & hook runtime exceptions | `<task>/harness-gaps.md` (`HG-*`), `<task>/README.md`, `<task>/hook-errors.jsonl` / `.laiath/.hook-errors.jsonl`, `telemetry_local/events.ndjson` / `.laiath/telemetry/events.ndjson` |
| **`D2`** | Repo hook blocks, denies, & parser drops | Transcript `hookErrors`, `.claim-ledger/*.jsonl` (`author_block`, `hold_block`, `main_block`, `step_denied`, `reg_denied`, `verdict_recorded` `note: "no-parse: ..."`, `author-foreign-id`), `.option-pipeline/events.jsonl` (`deny`, `block`, `error:*`) |
| **`D3`** | User-prompt context, corrections, & escalation hazards | `.claude/history.jsonl` + genuine human JSONL turns (Claude + Antigravity `USER_INPUT`) + `AskUserQuestion` Q&A (`±5` records): user rebukes/questions, plaintext password/secret leaks (`sudo`, token literals), and same-turn `decide.py record` + `AskUserQuestion` batching |
| **`D4`** | Pipe-masked soft CLI & environment errors | `Bash` `tool_result` with `is_error == false` whose output matches `(^|\n)(ERROR:|usage:|Traceback \(most recent|UR_RESULT_ERROR|exit=[1-9]|rc=[1-9])` (swallowed by `\| head`, `\| tail`, `;`) |
| **`D5`** | Platform auto-mode classifier false blocks | `toolDenialKind == "automode-blocked"` / `reasonCode == "classifier:auto-mode"` / `[Undermining Oversight]`, isolated so RCA never misattributes server classifier blocks to `.claude/hooks/` |
| **`D6`** | Subagent sidechain pollution & tool ergonomic misfires | `SessionStart:compact` firing inside `.../subagents/agent-*.jsonl` (or `.option-pipeline/events.jsonl` `"SessionStart:compact"` with `subagent: false` at subagent timestamps), `exceeds maximum allowed size` (`>256KB` `Read`), parallel `File has been modified since read` races, and `Bash`/`Monitor` self-matching `pgrep -f` wait loops (`self-matching-pgrep-loop`) |
| **`D7`** | Silent reasoning, narration contradictions, & conduct drift | Unencrypted `assistant` `thinking` blocks, assistant `text` self-admissions (`haven't checked`, `didn't check`, `didn't run`, `didn't read`, `was a no-op`, `did not use .* format`), `SubagentHandback` prose reconciliations, and post-deny `d-*` ID rewording trajectories |
| **`D8`** | Sibling-branch de-duplication | Resolved base ref (the `.laiath/worktree.yaml` base first, e.g. `<base-remote>/main`, else `origin/HEAD`, else `origin/main`, else `main`) `--no-merged` changed files & commit subjects so active fixes on unmerged branches are excluded rather than duplicated (`d8_error` on git failure) |
| **`D9`** | Background subagent stall detection | User stall/hang queries across `history.jsonl`, Claude turns, and Antigravity `USER_INPUT` (`stall-user-query`), plus incomplete `subagents/agent-*.jsonl` transcripts idle `>= --stall-min` minutes (default `10`) behind session activity or with intra-transcript gaps (`stale-subagent-jsonl`) |
| **`D10`** | Indirect transcript corrections without gap rows | Indirect verification/correction prompts across Claude + Antigravity `transcript.jsonl` (`USER_INPUT`) with `±5` surrounding context, cross-checked against `<task>/harness-gaps.md` (`indirect-correction-no-gap`) |

## 2. Stage Router

Run the stages in order; each playbook ends with a `Next` link. Role cards are prompt bodies for existing agent types (no new type): paste a card, fill its dispatcher fields, dispatch.

| Stage | Playbook | Agent card | Template |
| :-- | :-- | :-- | :-- |
| 01 fetch (archive or in-flight transcript) | [01-fetch](references/01-fetch.md) | [fetch-parse](templates/agents/fetch-parse.md) | [evidence-index](templates/evidence-index.md) |
| 02 parse (scanner, digest, recount) | [02-parse](references/02-parse.md) | [fetch-parse](templates/agents/fetch-parse.md) | [evidence-index](templates/evidence-index.md) |
| 03 audit (lanes, cold-start behavioral) | [03-audit](references/03-audit.md) | [auditor](templates/agents/auditor.md) | [lane-charter](templates/lane-charter.md), [finding-ledger-row](templates/finding-ledger-row.md) |
| 04 root cause | [04-rca](references/04-rca.md) | [rca](templates/agents/rca.md) | [finding-ledger-row](templates/finding-ledger-row.md) |
| 05 policy-gated fix | [05-fix](references/05-fix.md) | [rca](templates/agents/rca.md) | [fix-plan](templates/fix-plan.md) |
| 06 close (verify, ledger, checkpoint) | [06-close](references/06-close.md) | [verifier](templates/agents/verifier.md) | [checkpoint](templates/checkpoint.md) |
| pause/stop verification and TP/FP/IB/VB replay | [pause-stop-verify-replay](references/pause-stop-verify-replay.md) | [verifier](templates/agents/verifier.md) | none |
| fix-plan policies `P-IMPL` `P-ADMIT` `P-ZERO-FP` `P-ALIGN` | [fix-plan-policies](references/fix-plan-policies.md) | none | [fix-plan](templates/fix-plan.md) |
| appendix: agreements (standing rules, user indications) | [appendix-agreements](references/appendix-agreements.md) | none | none |
| appendix: glossary and rate definitions | [appendix-glossary](references/appendix-glossary.md) | none | none |
| appendix: failure patterns | [appendix-failure-patterns](references/appendix-failure-patterns.md) | none | none |
| appendix: decision records | [appendix-decisions](references/appendix-decisions.md) | none | none |

### Cold-start behavioral checklist

The three-item checklist (skill and command fidelity, claim-audit semantic integrity, option-pipeline and question conduct) lives only in [03-audit](references/03-audit.md).

### Standing rules (each is detailed in [appendix-agreements](references/appendix-agreements.md))

- Open items stay visible: a row closes only with a deliverable on disk and a check ([appendix-agreements](references/appendix-agreements.md)).
- A pause with open items and no live agent or task id is a defect, not a rest ([appendix-agreements](references/appendix-agreements.md)).
- Ask the user only the four kinds: credential, secret, resource-access, authorization ([appendix-agreements](references/appendix-agreements.md)).
- Recount every number against raw rows; a worker count is a claim ([appendix-agreements](references/appendix-agreements.md)).
- Quote the user only from raw human rows, never from a compaction summary ([appendix-agreements](references/appendix-agreements.md)).

## 3. Fix, Validators and Self-Check

Read [fix-plan-policies](references/fix-plan-policies.md) before authoring any code and verify every planned change passes all four gates. The loop is cold-start plan review, test-first fix, archive replay with `0` false positives, repository suites (`.claude/hooks/tests/run_tests.py`, `pytest`, `context_size_guard.py`, `flow_verify.py`, `check_index.py`, `check_ingestion.py`), and a final cold-start code and behavioral review ([05-fix](references/05-fix.md), [06-close](references/06-close.md)).

Check the suite itself after any edit:

```bash
python3 -I skills/governance/telemetry-forensics/scripts/suite_check.py
```

It prints `SUITE-FAIL <rule> <path>: <detail>` per defect and ends with `SUITE-CHECK: ok`. Rules S1-S7 are listed in [README](README.md).
