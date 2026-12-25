# Pause/stop verification and replay

Standalone playbook (a standalone request of the telemetry-playbook task). It verifies one Stop or SubagentStop gate against a real transcript and reads the result through the user's outcome definitions TP, FP, IB and VB. Runs as `runner`, or `executor` when expected to take about 4 minutes or more (replay) plus `check` (labels); prompt body: [verifier card](../templates/agents/verifier.md). Index: [README](../README.md).

## 1. Definitions

The user's definitions, binding, copied byte for byte from `docs/harness/gate-replay-rates.md:39-42` (the source's typos are kept on purpose):

- TP: pause/stop is captured by hook that no subagent/shell running and correctly deny with handing back error/correction message.
- FP: pause/stop is catprued but there is subagent/shell in running matching with the statement, hook gates denied but there is no acutal correction that agent just reworded because it's not a TP.
- IB: pause/stop is not captured by hook and hook judges it's not a pause/stop without deny, causing conversation paused with open items keeping there without proceeding.
- VB: pause/stop is valid and auto allowed by hook, no error message.

The classes are outcomes of each pause or stop, read from the transcript: what the hook did and what the conversation did next. They are not text heuristics. Source: raw human message in the session transcript; a later one adds a second IB case: "the previous response stopped after answering the user's question without proceeding while a prior task item was open", so an idle gap with open items is IB. Row 12787 (summary, unverified here) is the rejected text-heuristic oracle: labels must come from outcomes, never from the wording of the closing. Terms: [appendix-glossary](appendix-glossary.md).

## 2. Standing agreements this playbook relies on

(Full list in [appendix-agreements](appendix-agreements.md).)

- A valid main-thread stop has four cases: a live background agent or shell id; no open work; a user-only question with a `d-` id or a section-4 escalation; a user-requested pause or opinion.
- A pause with no live subagent or shell while items are open and the task is incomplete is a defect.
- A closing must not announce an unstarted step, and a wait line names a live id (one source is a summary, unverified).

## 3. Procedure: verify one gate

1. Fetch the transcript ([01-fetch](01-fetch.md)); note its path and row count.
2. Run the replay (read-only):
   `python3 -I .laiath/scripts/gate_replay.py --transcript <jsonl> --report <md>` (repeat `--transcript`, or use `--dir <dir>`; `--gates` selects gates, `--samples` sets samples per class). Flags: `--transcript`, `--dir`, `--report`, `--gates`, `--labels`, `--thresholds`, `--check-thresholds`, `--samples`, `--nudge-file`; at least one of `--transcript` or `--dir` is required.
3. Read the per-gate table and the `## Outcome samples` section of the report.
4. Hand-label the samples and pass the file with `--labels <path>`; upper-case `TP FP IB VB` or `unknown` sets the outcome and the report marks it `[hand]` (`docs/harness/gate-replay-rates.md:59`).
5. Read rates through the definitions in section (b) of `docs/harness/gate-replay-rates.md`; the thresholds live in `.laiath/scripts/gate_replay_thresholds.json` and are never edited to make a gate pass.
6. `unknown` is reported as its own class and never folded into another.
7. Gates the replay cannot judge offline appear as counts only (`gate_replay.py:31`); say so, do not invent a rate.

## 4. Reading the result

| Class | Meaning | Next step |
| :-- | :-- | :-- |
| TP | the gate denied a real pause and the correction text acted | confirm the text is the visible instruction ([appendix-agreements](appendix-agreements.md)); nothing to fix |
| FP | the gate denied with no real correction, the agent only reworded (for example a closing that names a non-live id as the wait) | RCA ([04-rca](04-rca.md)) as a detector or liveness gap |
| IB | the gate did not see a pause and the conversation sat idle with open items | RCA ([04-rca](04-rca.md)): name the closing form the gate failed to see; add a regression row ([06-close](06-close.md)) |
| VB | a valid pause was allowed | sample rows for hidden open items; a hidden open item turns the row into IB |
| unknown | the outcome cannot be read from the file | report the count and the reason; label by hand if the sample is drawn |

## 5. Verification test list for a changed gate

The user asked for a verification test list that estimates hook efficiency and quality. For each changed gate:

- One replay corpus per transcript, run with the command in part 3 (user item 4: the replay is a gate pass criterion).
- Gate-specific corpus rows under `.claude/hooks/tests/`, found by Grep for `gate_replay` and `S8`. Test names (names only):
  - `option_pipeline/test_gate_replay_script.py` (outcome TP, FP, IB, VB, unknown, labels, live-id wait form, fixture counts and read-only check)
  - `test_pause_verification_corpus.py` with fixture `fixtures/verdict_corpus.jsonl`
  - S8: `option_pipeline/test_s8_announced_step_replay.py`, `test_s8_missed_forms.py`, `test_s8_open_work_list.py`, `test_s8_pending_list.py`, `test_s8_plumbing.py`, `test_s8_status_and_readonly.py`
  - valid pause: `test_valid_pause.py`, `test_valid_pause_step3.py` to `test_valid_pause_step6.py`, `test_nopause_register_user_text.py`, `option_pipeline/test_nopause_open_state.py`, `core_gates/test_no_pause_rule_owner.py`
  - implement-dispatch gate: `test_implement_dispatch_gate_replay.py`
- Run one file with `python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_gate_replay_script.py`.
- Each new corpus row for an IB or FP case has a positive control (the row fails on the unfixed gate).

## 6. What goes in the audit report

Per gate and per class: the count and the sample ids (row numbers). Name the command, the transcript and the commit. Never copy a rate from another document; run the replay and report what it prints.

## 7. Sources and next

| Source | Use |
| :-- | :-- |
| `docs/harness/gate-replay-rates.md` | registry, definitions, thresholds, run command |
| `.laiath/scripts/gate_replay.py` | the replay tool |
| `.laiath/scripts/gate_replay_thresholds.json` | thresholds (read only) |
| session transcript user messages | user indications |

Next: [04-rca](04-rca.md) for FP and IB rows, [06-close](06-close.md) for the regression rows.
