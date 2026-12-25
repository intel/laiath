# 06 Close

Stage 6. Input: fixed findings from [05-fix](05-fix.md). Output: an open-work ledger at zero open rows and a checkpoint. Agent type: `check`; verifier prompt: [verifier card](../templates/agents/verifier.md); checkpoint shape: [checkpoint template](../templates/checkpoint.md).

## 1. Closure rule

A ledger row ends only as `closed` (the deliverable is on disk and a check ran against it) or `blocked` by a named dependency (ND `playbooks/transcript-defect-audit-and-closure.md`; ND appendix `defect-lenses-and-closure.md`, closure row). A row with a deliverable and no check, or a promise and no deliverable, stays `open`. The gate is zero `open` rows at the end (W50 and W49 sessions, per W50 ledger).

Ledger table: `ID | Item | Resolution / Pointer | State`. States: `done`, `done reason:DEFERRED blocker:<x> follow-up:<registry>#<session>:<F-id>`, `transferred:<session>`, `blocked-on:<row>`, `open`. The checkpoint tells a reader how to rebuild the state after a compaction and points at the ledger as the source of truth.

## 2. Verification

- Use cold-start verifiers (ND `playbooks/verify.md`: three independent verifiers, consensus before the next phase). In W50 the verifiers returned 0 of 3 passing in two rounds, so a green local script is never enough.
- Silence from a detector on record types the parser skips is not evidence of absence (ND `verify.md`); name the skipped record types.
- Recount every number against raw rows; a worker count is a claim.
- For a changed pause/stop gate, closure also needs the replay of [pause-stop-verify-replay](pause-stop-verify-replay.md): IB rows get a regression test row before close.

## 3. Reporting rules

- Open items stay visible in the summary (user instruction): list every open and blocked row with its blocker.
- A report with open agent-doable work is not a closing. In W50, 8 of 31 `REPORT_DONE` closings had agent-doable work open (per W50); that is the idle gap the user calls the biggest problem.
- A closing line never announces an unstarted step; a wait line names a live agent or task id.

## Next

Back to the [README](../README.md) stage map for the next transcript, or [appendix-failure-patterns](appendix-failure-patterns.md) to add a new pattern.
