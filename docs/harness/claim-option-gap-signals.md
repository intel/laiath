---
type: reference
---
# Claim ledger and option pipeline: gap signals

Version 0.1. These are the signals of the claim ledger and the option pipeline that a pause policy for harness gaps
scores. The ids SIG-1 to SIG-6 are stable; thresholds are initial values, checked on one session only.

## Signals

Each flag opens a finding for scoring within the same stage; it does not by itself set a level.

| id | signal | threshold | source |
|---|---|---|---|
| SIG-1 | enforcement gap marker | any `hook_gap` row with `data.kind = combo_unproved` for a caller class on the required path of a hard gate | claim ledger `.kind == "hook_gap"` |
| SIG-2 | expected-event absence | after a registration call (`Agent` -> `claim-audit-dispatcher`), no `declared` row from that caller within 60 s | claim ledger `declared` rows by `.owner` and `.ts` |
| SIG-4 | report/ledger mismatch | any difference between an agent's reported seat count or verdict and the ledger rows for the same claim and round | ledger `verdict` rows vs the agent's final report |
| SIG-5 | tier mismatch | an option-pipeline event or record tier differs from the tier on the decision record for the same question | `events.jsonl` `.tier` vs `decide.py list` |
| SIG-6 | unrecorded decision | a decision listed in a subagent return has no `decide.py` record 1 stage after the return, and is not marked "folded into <id>" | subagent returns vs `decide.py list` |
| SIG-3 source | repeat hold/deny (the same actor receives >= 3 consecutive `hold_block` or `guard_denied` rows with no `declared`, `dispatched` or `verdict` row for that actor between them) | the threshold of the generic signal | claim ledger rows by `.owner`, `.seq` |
| SIG-7 source | gate-event volume (>= 6 gate events, any hook, any actor, within one stage) | the threshold of the generic signal | ledger rows, plus hook-error texts in the transcript |

Measurement limits: hooks outside the claim ledger and `events.jsonl` (for example `plan-write-gate`) leave no log row
that can be read, so SIG-3 and SIG-7 count those only from agent reports or the transcript; mark such counts
`[reported]`.

## Replay

The thresholds were first replayed on one session (2026-11-05); more sessions are needed to calibrate them.

Replay of the triggers P1-P4 on that session's claim ledger:

| trigger | would have fired at | basis |
|---|---|---|
| SIG-1 | seq 5 | `hook_gap` `combo_unproved` `subagent:Agent`, on the registration path |
| P2 (SIG-3) | seq 12 | third consecutive `hold_block` for the held author (seq 6, 9, 12) with no `declared` row for it |
| P1 | after SIG-1 is scored | a scorer needs E=3, L=3, F=3 (inf): S = 9 or more |
| P4 (SIG-7) | later in the session | about 9 gate events in the session, of which 4 are from the claim ledger and the rest `[reported]` |
| the old rule "10 gaps" | after the forensic ledger read, well after seq 12 | passive logging had about 5 gaps in these two components by then |

## Measurement commands (read-only; one command per call because `protected-path-gate` rejects chained reads of hook-owned state)

- Gate events for an actor:
  `jq -c 'select(.kind=="hold_block" or .kind=="guard_denied") | [.seq,.kind,.owner,.ts]' <ledger>`
- Enforcement-gap markers:
  `jq -c 'select(.kind=="hook_gap") | [.seq,.ts,.data]' <ledger>`
- Registration rows by caller:
  `jq -c 'select(.kind=="declared") | [.seq,.claim_id,.owner,.ts]' <ledger>`
- Verdict seats for a report/ledger check (SIG-4):
  `jq -c 'select(.kind=="verdict") | [.seq,.claim_id,.data.model,.data.verdict,.data.seat,.ts]' <ledger>`
- Option-pipeline tier per surface (SIG-5):
  `jq -c '{ts,stage,tier,surface,outcome}' .laiath/.option-pipeline/events.jsonl` and `python .laiath/scripts/decide.py list`
- Note: the ledger event name is in `.kind`; `agent_write_attempt` rows include reads (`data.mode`), so exclude `mode == "read"` when counting gate events.

## Failed mechanism step

Claim-audit and option-pipeline gaps follow the same schema. Add to the row the mechanism step that failed (which call, which hook decision, which file the hook read), because the fix session for those two areas works from the mechanism flow.

## Provisional values and reroute example

Ceiling of the claim ledger area (provisional):

| item | value | note |
|---|---|---|
| author hold ceiling (same actor, same stop) | 3 | the current harness value is 5 (`C8_author_hold_ceiling`); the pause policy proposes 3 |
| registration-call response window | 60 s | SIG-2; provisional |

Known weakness: the 60 s window in SIG-2 is a guess.

Reroute example: when an author cannot register claims, main may register them as a documented reroute of an actor
stop.

Gate event, claim-ledger form: a hook-originated block or hold (a PreToolUse deny, a Stop hold, a `hold_block`, a
`guard_denied`). This is the claim-ledger form of the generic gate event that SIG-3 and SIG-7 count.

Counting note for these two areas: P6 counts new root causes of any area, not only the claim auditor and the option
pipeline.
