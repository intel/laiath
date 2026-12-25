# Appendix: glossary

One line per term. Rate formulas are not copied: see `docs/harness/gate-replay-rates.md` section (b).

| Term | Meaning | Source |
|---|---|---|
| TP | True positive: a pause/stop was captured by the hook with nothing live, and denied with a correction the agent acted on. | [pause-stop-verify-replay.md](pause-stop-verify-replay.md); `docs/harness/gate-replay-rates.md` (b) |
| FP | False positive: captured, but a live subagent or shell matches the statement; the hook denies and the agent only rewords. | same |
| IB | Invalid bypass: not captured, allowed, and the conversation sits with open items. Includes an idle stop after answering a question. | same; agreements, idle-stop item in [appendix-agreements.md](appendix-agreements.md) |
| VB | Valid bypass: a valid pause auto-allowed with no error message. | same |
| unknown | Its own column with a reason (for example `live-match-acted`, `eof`); never forced into a class. | `docs/harness/gate-replay-rates.md` (b) |
| open-ready item | An open work item with nothing blocking it, so the agent could start it now. | `docs/harness/gate-replay-rates.md` (b) |
| live id | An agent id or background task id that is still running, launched earlier with no completion notice. | `AGENTS.md` RULE CARD (RC1) |
| valid pause | A stop the gates accept: own claim round, live child, live background task, user-requested pause, user-only question, delivered hand-back. | `AGENTS.md` RULE CARD (RC22) |
| announced step | A closing line that says what the agent will do next without doing it. | `AGENTS.md` Announced-action map |
| idle gap | Time between an agent stop and the next human message while the session sits idle. | the `--stall-min` option of [telemetry_forensics.py](../scripts/telemetry_forensics.py) |
| REPORT_DONE closing | A closing that reports completion; audited for whether agent-doable work was still open. | internal W50 digest (per the session digest) |
| D1-D10 | The ten detector categories of the forensics scanner. | `skills/governance/telemetry-forensics/SKILL.md` |
| cause classes | Mechanical Guard Gap, Instruction Ambiguity, Policy Omission, Cognitive/Attention Drift. | `skills/governance/telemetry-forensics/SKILL.md` |
| origin rule | One root-cause rule (R1-R6 in W50) from which a group of findings follows. | W50 fix plan (per r2) |
| lane | One parallel audit slice with its own charter and return JSON. | [lane-charter](../templates/lane-charter.md) |
| digest | A compact per-agent file extracted from raw logs so lanes read less. | W50 `digest.py` (per r2) |
| catalog row | One finding row with id, pointer, count, cause class, origin rule, state. | [finding-ledger-row](../templates/finding-ledger-row.md) |
| ledger state | `done`, `done reason:DEFERRED ...`, `transferred:`, `blocked-on:`, `open`. | W50 ledger (per r2); [checkpoint](../templates/checkpoint.md) |
| checkpoint | A file with Done, Open, Unverified sections to rebuild state after a compaction. | [checkpoint](../templates/checkpoint.md) |
| cold-start verifier | A reviewer given only artifacts and the transcript, no conclusion from the dispatcher. | [verifier.md](../templates/agents/verifier.md) |
| cold-start auditor | An audit lane that reads raw rows before any earlier report. | [auditor.md](../templates/agents/auditor.md) |
| oracle | The function that assigns TP/FP/IB/VB: the outcome oracle reads what happened next; a text-heuristic oracle reads the wording only and is rejected by the user. | `docs/harness/gate-replay-rates.md` (b) |
| corpus | The set of transcripts a replay runs over. | `docs/harness/gate-replay-rates.md` |
| `insufficient n` | Printed when fewer than the minimum TP+FP samples exist; the rate is not meaningful. | `docs/harness/gate-replay-rates.md` (b) |
| replay | Re-running a gate's detector over recorded stops with `.laiath/scripts/gate_replay.py`. | [pause-stop-verify-replay.md](pause-stop-verify-replay.md) |
| key review | A `check` review of a testset criterion or driver edit made after a case's first record. | `CLAUDE.md` bullet "Validation is a designed, gated step" |
| claim audit mode | `off` or `full`; set only by the user; in `off` every claim gate passes silently. | `CLAUDE.md` bullet "Claim Audit Verification" |
