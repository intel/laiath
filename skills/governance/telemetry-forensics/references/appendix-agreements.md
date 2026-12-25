# Appendix: agreements and standing rules

Purpose: one place for what the user and the harness have agreed, so a telemetry audit does not re-derive it. Source transcript: one recorded audit-conversation session (Claude Code project transcript JSONL). Evidence was collected from that transcript by a research pass.

Status values: `verified-raw` (the human row was read raw and the quote is copied as is), `unverified-summary` (taken from a compaction summary or an agent paraphrase; no quote is given, re-read the raw row before relying on it), `file` (the source is a repo file).

Quotes are the user's own spelling, copied unchanged, at most 25 words each.

## 1. Agreements

| # | Agreement | Source | Status |
|---|---|---|---|
| 1 | TP/FP/IB/VB are outcome-based, per pause or stop. IB also covers an idle stop with open items after answering a question. User quote: "another IB is just like last response that you stopped after answering my question without proceeding if there is prior task item in open?" Definitions: [pause-stop-verify-replay.md](pause-stop-verify-replay.md). | user message | verified-raw |
| 2 | Open items must stay visible in summary reports; an idle gap with open items is a defect. User quote: "it's also one of the biggest problem on idle gaps that agent reports without proceeding even though there are open items requiring to proceed." | user message | verified-raw |
| 3 | A pause with no live background subagent or shell, while items are open and the task is incomplete, is a defect. User quote: "for all pause no proceeding with no background subagent/shell command are defects when there are open items and task not completed from my view." | user message | verified-raw |
| 4 | A main-thread stop is valid in four cases: a live background agent or shell id, no open work, a user-only question with a d- id or a section-4 escalation, a user-requested pause or opinion. The four bullets are also an audit criterion for the stop-hook source. User quote: "the four bullets listed in \"A main-thread stop is valid only in one of these cases:\" should also be one critiera to audit the source code" | user message | verified-raw (quote); the four-case wording is a summary |
| 5 | Every own decision above T0 goes through option-scout and option-reviewer; T0 is recorded with `decide.py record`. User quote: "for all approvmenet, decision, you didn't call option-scoute/option-reviewer for the first round of self-decision." | user message | verified-raw |
| 6 | Only credential, secret, resource-access and authorization questions go to the user, through AskUserQuestion, never plain text. User quote: "only ask the allowed category scope of questions and decesions to user, otherwise, all depends on your analzying based on current context." | user message | verified-raw |
| 7 | Decisions pre-approved by the user within the allowed category scope: all except the claim-audit changes. User quote: "except the claim-audit changes, approve for other decisions within my (user) allowed category scope" | user message | verified-raw |
| 8 | Claim-audit mode is off by user choice; The claim-audit changes is held for the user's approval. | user message | unverified-summary (two earlier messages); the latest verified-raw |
| 9 | Hook correction text is an exact copy of the visible instruction; rules are tiered; summaries may serve as hook messages. User quote: "it must be exact whole or part copy from the instruction (must be visible to agent during execution)" | user message | verified-raw |
| 10 | Closing lines must not announce an unstarted step; a wait line names a live id. User quote: "still has issues with no-pause policy on \"I'm starting the hook-gate fix next, because it breaks Build+ULT rows." | user message | verified-raw (first message); a later one unverified-summary |
| 11 | Give a root cause with standalone verification, not only a statement of the mistake. User quotes: "there is still no reliable reason and root cause with standalone verification on your root cause." and "you states the mistake but without locate, root cause the defects/gaps?" | user message | verified-raw; one later message unverified-summary |
| 12 | Main orchestrates and edits no code. | `AGENTS.md` RULE CARD (RC10) | file |
| 13 | Never commit `laiath/third_party/`. Commit trailer is the attribution line the session gives. Temp files go under `.laiath/tmp/`, never `/tmp`. Do not edit replay thresholds to make rates pass. | `AGENTS.md` RULE CARD (RC30) for temp; the rest from a compaction summary | unverified-summary (except temp: file) |
| 14 | Phase-audit summaries must come from the whole transcript, not the current context window. Audit workflow: merge and dedupe, verify against latest source, fix and close, refresh the verification entries, re-run replay as a gate. User quote: "run the re-play to confirm the rate of true-positive, false-positive, invalid bypass and valid bypass as one of the hook gating pass critierias." | user message | verified-raw; earlier ones unverified-summary |

Further user instruction worth keeping, each verified raw: a user message "go through all stop hook error to confirm the false-positive, true-positive, none-detected, valid pausing"; another message states the TP/FP/IB/VB definitions (the four lines are copied in the pause/stop playbook, not here).

## 2. Corrections of agent behavior

| # | Behavior | Counter-rule | Source |
|---|---|---|---|
| 1 | Violating the option-pipeline and ask-user policy | Record every own choice with `decide.py record`; T1/T2 through the option pipeline; ask only the four kinds. | quotes in section 1 |
| 2 | Plain-text "held for your approval" lists | A held item is a decision: record it or route it through the pipeline; never a prose list. | unverified-summary |
| 3 | Announcing a step and not starting it | Make the tool call first, then write the report. | unverified-summary |
| 4 | Naming a non-live id as a wait ("Waiting on runner or executor a0123456789abcdef") | Check the process or agent list before writing a wait line. | user message (unverified-summary) |
| 5 | "I'm starting the hook-gate fix next" slipped past the detector | Same as 3; a closing naming a next step starts it. | user message (verified-raw) |
| 6 | Stating a mistake without locating its root cause | Locate `file:line`, show the failing input, then fix. | user message (verified-raw) |
| 7 | Reporting without proceeding while open items exist | Start the next open item with a tool call in the same turn. | user message (verified-raw) |
| 8 | A summary report that hid held items | List every open and held item in the report. | user message |
| 9 | Assuming ".hook-errors.jsonl has 0 rows" with no source | Read the file and the writer before stating a count. | user message (unverified-summary) |
| 10 | Claiming `.current-task` was cut at 2KB without evidence | Name the hook and line that truncates before saying so. | user message (unverified-summary) |
| 11 | Text-heuristic oracle labels instead of the outcome-based TP/FP/IB/VB | Outcome oracle only; the heuristic stays a secondary column. | user message (verified-raw) |
| 12 | Too many task sessions per conversation | Reuse the parent task; one child per stage of work. | user message (unverified-summary) |
| 13 | Edits denied by the auto-mode classifier, routed around | Never route a denial around; report it blocked. | user message (unverified-summary) |
| 14 | Reopening the wrong ledger item while adding rows | Check the item id and title before `subtasks.py set`. | user message (unverified-summary) |

## 3. Question policy summary

Four kinds go to the user: credential, secret, resource-access, authorization (section 4 conditions 3 to 7 also, with option-pipeline evidence). The rule text is not copied here: read the bullet "Questions to the user" in `CLAUDE.md`. The tier rule card is the RULE CARD at the top of `AGENTS.md`. The four valid-stop cases are in agreement 4 above.

Headless differences: an authorization is approved by the run itself and logged; only a credential or a secret ends the run; a missing input follows step 16 of the same bullet.

## 4. Where to use this appendix

- Auditor and verifier cards cite agreement numbers instead of restating them.
- A finding that contradicts an agreement is escalated to the plan stage, never silently dropped.
- Terms are in [appendix-glossary.md](appendix-glossary.md); decisions in [appendix-decisions.md](appendix-decisions.md); failure patterns in [appendix-failure-patterns.md](appendix-failure-patterns.md).
