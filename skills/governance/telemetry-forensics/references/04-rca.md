# 04 Root cause (RCA)

Stage 4 of the suite ([README](../README.md) stage map). Input: finding rows from [03-audit](03-audit.md). Output: one RCA row per finding with layer, cause class, cause and origin rule. Agent type: `debug`; prompt body: [rca card](../templates/agents/rca.md). Row shape: [finding-ledger-row](../templates/finding-ledger-row.md).

## 1. First question: is the failure signal trustworthy?

Before theorizing a cause, check the symptom against raw ground truth (the raw transcript row, the exact stderr and exit code). A gate, test or assertion is itself code that can be wrong (`.claude/agents/debug.md`; AGENTS.md debug paragraph). Whoever ran the reproduction hands `debug` the unprocessed artifacts through scratch files under `.laiath/tmp/` (full logs, exit codes, raw rows), never a pre-digested interpretation and never a hypothesis ("this may indicate X").

## 2. Live-source rule

Open every implicated file with `Read` and a `path:start-end` range before naming a cause: hooks in `.claude/hooks/`, scripts in `.laiath/scripts/`, agents in `.claude/agents/`, `CLAUDE.md`, `docs/harness/` (`skills/governance/telemetry-forensics/SKILL.md` section 3 item 1; at HEAD, `git show HEAD:skills/governance/telemetry-forensics/SKILL.md`). Never plan from memory, from a compaction summary or from log text alone. A transcript may describe a hook that has changed since (W50 lesson, see [appendix-failure-patterns](appendix-failure-patterns.md)).

## 3. Per finding

Fill every field; a blank field is an open row ([06-close](06-close.md)).

| Field | Rule |
| :-- | :-- |
| Layer | tool layer (scripts, instructions, hooks) or child-repository layer (source, tests, CI); file the evidence and the amendment at that layer only (ND `playbooks/remediation-rca.md` Stage 2) |
| Cause class | one of Mechanical Guard Gap, Instruction Ambiguity, Policy Omission, Cognitive/Attention Drift (`skills/governance/telemetry-forensics/SKILL.md:54-58` at HEAD; definitions in [appendix-glossary](appendix-glossary.md)) |
| Cause | `absent-prior-information` or `context-entanglement`, with the loaded `file:section` as evidence. "Model quality" and "drift" are not causes (ND `playbooks/remediation-rca.md`, Stage 2 Classify) |
| Origin rule | the one rule whose repair stops this class of finding (section 5) |
| Standalone verification | a second reader, with no context from the finder, confirms the defect at the cited `path:line` |

## 4. A root cause needs standalone verification

The user's standing rule (raw human messages, see [appendix-agreements](appendix-agreements.md)): stating the mistake without locating the defect or gap is itself a defect. A row is not an RCA until a cold-start reader has opened the cited lines and agrees. Hand that reader the file, the line range and the raw row, not your conclusion. Verifier prompt: [verifier card](../templates/agents/verifier.md).

## 5. Origin rule and siblings

- Group findings by origin rule, not by symptom. In W50 (ND session `20261207-minicpm5-transcript-9550`) 245 findings reduced to six origin rules R1 to R6, fixed rule first and instances second, one commit per origin rule. Group sizes here are labelled "per W50".
- Track A (ND `playbooks/remediation-rca.md` Stage 1): fix the state, then sweep the repository for every sibling of the same class and fix them in the same pass.
- Track B (same playbook, Stage 3; topic `dual-track-remediation`): amend the governing rule text, confirm it is reachable on the hot path from the always-loaded context, and remediate the amendment itself if the same drift returns. Closing an incident with a surface fix and no amendment is a defect.
- Write the gap matrix (failure, deficient rule text, repair) before implementing anything.

## 6. Corrections by questioning

Every user prompt that questions or corrects the agent is evidence of a rule that failed. Extract the human prompts from the transcript (the ND equivalent is `core.log_extract`; in this repository filter rows with `"origin":{"kind":"human"}` and queued-command attachments, read with `python3 -I`) and log each as `Correction: by questioning` (or `indication`) with its raw row number. Quote only from raw human rows, never from a summary.

## Next

[05-fix](05-fix.md).
