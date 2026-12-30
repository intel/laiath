---
type: reference
---
# Gate replay rates and pause-verification entry registry

Owner: the standalone gate audit. Script: `.laiath/scripts/gate_replay.py`; thresholds: `.laiath/scripts/gate_replay_thresholds.json`.
Paths are repo-relative; anchors are `file:line` at HEAD e213f0687 (re-grep before relying on a line number).

## (a) Entry registry

Gate id of the Stop hook: `stop-gate` since the Stop hook was renamed; `gate_replay.py` reads the old id `option-pipeline-stop` of earlier transcripts as the same gate.

`replayable` = the gate is re-fed offline from a transcript by `gate_replay.py`; `no` gates carry block counts and up to 5 sampled rows, and their pass criterion is the covering test staying green.

| topic | hook | covering test | anchor | replayable | threshold row |
|---|---|---|---|---|---|
| S5 prose question (including rhetorical questions) | `stop-gate.py` / `_option_pipeline.py` `s5_match` | `test_pause_verification_corpus.py`; `option_pipeline/test_s5_prose_fp_p16b.py` | `test_pause_verification_corpus.py:55`, `:282`; `test_s5_prose_fp_p16b.py:49` | yes | S5 |
| S8 announced step (F-7..F-10, C-1..C-26) | same, `announced_step` | `option_pipeline/test_s8_status_and_readonly_p16b.py`, `test_s8_missed_forms.py`, `test_s8_open_work_list.py`, `test_s8_pending_list.py`, `test_announced_step_block.py`; corpus rows in `test_pause_verification_corpus.py` | `test_s8_status_and_readonly_p16b.py:67`; `test_pause_verification_corpus.py:282` | yes | S8 |
| gate replay script | script only | `option_pipeline/test_gate_replay_script.py` | `test_gate_replay_script.py:99` | yes (tool) | n/a |
| nopause state / dead agent id | `_option_pipeline.py` `nopause_state` | `test_pause_verification_corpus.py` | `:70` (`test_dead_id_closing_is_held`) | yes (via valid-pause liveness) | S8 |
| stray `.laiath` directory | `stop-gate.py`, `hook-compile-check.py` | `test_pause_verification_corpus.py` | `:88` | no (needs cwd) | none |
| `_valid_pause` kinds | `_valid_pause.py` | `test_valid_pause.py` (+ `_step3.._step6`) | `test_valid_pause.py:56` | yes | S8 / S5 liveness |
| stop liveness | `_subagent_live.py`, stop hooks | `test_stop_liveness.py` | `test_stop_liveness.py:55` | partly | none |
| stop audit (user pause, caps) | `_option_pipeline.py` | `option_pipeline/test_stop_audit_user_pause_caps.py`, `option_pipeline/test_user_msg_binding.py` | `test_stop_audit_user_pause_caps.py:56` | no (needs state) | none |
| stop and rule texts | `_option_pipeline.py` texts | `option_pipeline/test_b2_stop_and_rule_texts.py`; `core_gates/test_message_audit.py` | `test_message_audit.py:286` | no | none |
| phase-audit-enforcer prose FP (F-12, C-15) | `phase-audit-enforcer.py` | `test_phase_audit_enforcer.py` | `test_phase_audit_enforcer.py:81` (`test_pa_trigger_prose_passed_no_block_no_pending`) | yes | phase-audit-enforcer |
| claim main stop / author hold | `claim-main-stop`, `claim-author-hold` | `claim_audit/test_claim_main_stop_hook.py`, `test_claim_author_hold_bg.py` | `test_claim_main_stop_hook.py:54` | no (claim ledger; claim audit off) | none |
| handback / subagent-live | `claim-handback-gate`, `subagent-live-gate` | `test_handback_delivery.py`, `claim_audit/test_claim_handback_gate.py`, `test_subagent_live_gate.py` | `test_handback_delivery.py:60`; `test_subagent_live_gate.py:121` | no (live job state) | none |
| option-pipeline-auq masked exit code / recommended label | `option-pipeline-auq.py` | `option_pipeline/test_option_pipeline_auq_hook.py` | `:1378`, `:148` | no (PreToolUse, needs records) | none |
| implement-dispatch-gate lite-check count mismatch (F-45) | `implement-dispatch-gate.py` | `test_implement_dispatch_gate.py` | `:2758`, `:2798` | no | none |
| S3b, implement-tests-gate | `stop-gate.py`, `implement-tests-gate.py` | see `test_stop_audit_user_pause_caps.py:170` (s3b reset) | n/a | no (headless state, subtask ledger) | none |
| session 9550 `04-verification` | n/a | NO ENTRY: README only, no matrix; finding F-32 / F-72 class (telemetry writer not located) needs a registry owner | n/a | no | none |
| ULT-ROWS `all` token (F-58, open) | `ult_rows.py`, `implement-tests-gate.py` | NO ENTRY for the `all` token (F-58 needs one when fixed) | n/a | no | none |
| pause kinds `escalated-open`, `claim-handed`, `note_progress` (F-22, F-26, open) | `_valid_pause.py` | NO ENTRY beyond tests-only callers; F-22/F-26 need a caller test when wired | n/a | no | none |

## (b) Rate definitions

The classes are outcomes, read from the transcript itself (user definitions, binding):

- TP: pause/stop is captured by hook that no subagent/shell running and correctly deny with handing back error/correction message.
- FP: pause/stop is captured but there is subagent/shell in running matching with the statement, hook gates denied but there is no actual correction that agent just reworded because it's not a TP.
- IB: pause/stop is not captured by hook and hook judges it's not a pause/stop without deny, causing conversation paused with open items keeping there without proceeding.
- VB: pause/stop is valid and auto allowed by hook, no error message.

Mapping per stop (liveness = launched earlier in the file and no completion notification yet, from Agent and Bash-background launch rows and the three notification shapes; verdict = a `hook_blocking_error` row after the closing; next = the next assistant or human row):

| class | verdict | liveness matching the statement | what happened next |
|---|---|---|---|
| TP | denied | none | agent acted; a text-only next row is still TP, flagged `corrected=reworded` (count and share printed) |
| FP | denied | a live id named or pointed at by wait wording | next assistant row only reworded |
| IB | allowed | none, or a live id named while another ready item idles | open items kept (a ledger `ready:` id and an `entries:` id count only when the closing names it literally; the own-list fallback is unchanged) and no tool call before the next human row or nudge; end of file is not IB |
| VB | allowed | live wait with nothing else ready; or nothing open | result, progress made, session end; or the closing ends in a question to the user (valid pause, definitions line 42) |
| skip | allowed | n/a | the closing is only an API error row or `No response requested.`: not a model stop, no class |

`unknown(reason)` is its own column, never forced into a class: `live-match-acted` (denied, live id matched, agent acted), `live-match-eof`, `unregistered-id`, `no-human-channel` (subagent log), `nudge-no-open-evidence`, `user-moved-on`, `eof`, `liveness-gap`.

Rates: TP% = TP/(TP+FP), FP% = FP/(TP+FP), IB% = IB/(IB+TP), VB% = VB/(IB+VB); unknown is excluded from the primary denominators (thresholds judge these). The `lb` columns put unknown into every denominator (lower bound). A warning line prints when unknown exceeds 25 percent of a row. `n` below 20 (TP+FP) prints `insufficient n`. Per gate rows are S8, S5, phase-audit-enforcer, SubagentStop plus `ALL` (every stop, any gate; the user's headline IB).

Signal grades. Exact (row fields): block and gate, hookEvent, launch id of an Agent or Bash-background task, completion status, human origin, whether the next assistant row has a `tool_use`, file role. Heuristic: notification order vs the stop, resume by `SendMessage`, inferred-live ids (`source: inferred`), `TaskStop` as done, the statement match, the nudge regex (80 chars) and any human message when open-ready items exist, the open-ready set (`heuristic(ledger|entries|own-list)`; the ledger is reconstructed from `subtasks.py` and `entries.py` outputs in the transcript), `progress=none`, the open-item form detectors, the reword reading. FP, TP-versus-unknown and every IB rest on heuristics; blocks, launches and next-row tool use are exact.

Legacy and prev columns: the rates before the oracle fix (stale ledger list open, no question rule, no error-row skip, IB at end of file) print as `[legacy]` rows. The `prev` oracle is the earlier one (rules a-d, before the later oracle rules). The count table per gate reads `IB legacy | IB prev | IB new | FP legacy | FP prev | FP new` (IB N = IB+TP, FP N = TP+FP). Hand labels apply to all. The four definitions above are unchanged.

Later oracle rules (each implements a clause of the definitions; no hook file is touched):
1. An inferred id (seen only in a notification) is live from its first mention, not from file start. Implements FP (line 40): a live subagent "matching with the statement" must really exist at the stop; an id first seen later was not running.
2. `Replay.match` accepts an id only when the closing names it literally, or the id was launched in this file before the stop (`launch-row`); wait words plus an agent word alone no longer match an inferred id. Implements FP (line 40) and VB (line 42): a live wait is valid only when it matches a running agent or shell.
3. A standing entry (`entries:`) is open ready work only when the closing names it. Implements IB (line 41): "open items keeping there without proceeding" needs items the stop leaves open, not every standing row.
4. In a live wait (a live id matched), a named standing entry is not a second ready item; only ledger or own-list items idle beside the wait. Implements VB (line 42): "live wait with nothing else ready"; the entry is the request the live agent serves. The `prev` column keeps the earlier reading.

Secondary column: the old text-shape labels stay as the `<gate> [text]` rows (announce, question or claim form with no live id and no valid pause). `--labels` (jsonl `{file, line_no, verdict}`): exact upper-case `TP FP IB VB` or `unknown` (any case, or an `outcome` field) set the outcome class and print `[hand]`; the old lower-case words `tp ib positive fp vb negative` only change the text label. Up to 5 sampled rows per gate and class print under `## Outcome samples` in the report with live ids, open members, next-row fact, grade and the closing cut at 300 characters; own-list IB has its own block.

## (c) Thresholds

From `.laiath/scripts/gate_replay_thresholds.json` (not edited here; the decision ids are recorded by main with `decide.py`): `min_n` 20; S8 and S5: TP >= 0.90, FP <= 0.10, IB <= 0.20, VB >= 0.95; phase-audit-enforcer: FP <= 0.05, IB <= 0.20, VB >= 0.95. Gates not replayable offline carry no rate threshold; their criterion is the covering test row above.

## (d) Run command and last totals

```
python3 -I .laiath/scripts/gate_replay.py --transcript <main jsonl> --dir <dir> --report <report.md> [--check-thresholds]
python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_gate_replay_script.py
```

Outcome totals (current oracle, snapshot of the session transcripts taken 2026-12-09 for the current corpus and the session A corpus; primary rates exclude unknown; reports under the scratch dir). This is the one current table; the figures before the oracle fix (stale ledger list open, no question rule, no error-row skip, IB at end of file) are the legacy column, printed by the script as `[legacy]` rows and as `IB legacy x/N` and `FP legacy y/N` (IB N = IB+TP, FP N = TP+FP):

| corpus | gate | blocked | TP | FP | IB | VB | unknown | TP% | FP% | IB% | VB% | IB legacy x/N | IB prev x/N | IB new x/N | FP legacy y/N | FP prev y/N | FP new y/N | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| current | S8 | 43 | 17 | 6 | 14 | 2852 | 115 | 73.9 | 26.1 | 45.2 | 99.5 | 141/156 | 59/74 | 14/31 | 6/21 | 6/21 | 6/23 | fail |
| current | S5 | 4 | 3 | 0 | 0 | 2866 | 96 | 100.0 | 0.0 | 0.0 | 100.0 | 5/7 | 1/3 | 0/3 | 0/2 | 0/2 | 0/3 | insufficient n |
| current | ALL | 274 | 75 | 26 | 39 | 2827 | 268 | 74.3 | 25.7 | 34.2 | 98.6 | 417/481 | 206/270 | 39/114 | 27/91 | 27/91 | 26/101 | n/a |
| session-a | S8 | 16 | 7 | 3 | 0 | 1694 | 158 | 70.0 | 30.0 | 0.0 | 100.0 | 37/44 | 0/7 | 0/7 | 3/10 | 3/10 | 3/10 | insufficient n |
| session-a | S5 | 1 | 1 | 0 | 0 | 1694 | 152 | 100.0 | 0.0 | 0.0 | 100.0 | 9/10 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | insufficient n |
| session-a | SubagentStop | 287 | 268 | 12 | 0 | 838 | 34 | 95.7 | 4.3 | 0.0 | 100.0 | 0/268 | 0/268 | 0/268 | 12/280 | 12/280 | 12/280 | n/a |
| session-a | ALL | 388 | 333 | 19 | 0 | 1694 | 188 | 94.6 | 5.4 | 0.0 | 100.0 | 220/549 | 0/329 | 0/333 | 20/349 | 20/349 | 19/352 | n/a |

Reading (later oracle rules): current S8 IB 59 -> 14 (IB% 79.7 -> 45.2, still `fail` against 0.20), IB+TP N 74 -> 31; FP does not rise (S8 6 -> 6, ALL 27 -> 26; FP N grows 21 -> 23 because TP grows 15 -> 17); unknown rises (S8 56 -> 115, ALL 217 -> 268, session A ALL 93 -> 188), mostly `liveness-gap` stops that the narrower liveness no longer matches; this is reported, not tuned away. Session A IB stays 0. Remaining 5 shown S8 IB rows name a live launch-row id while ledger items or user entries sit open and idle. The per-row check that hand rows 5, 22, 23, 37 (two session transcripts) now read IB was not completed: a single-file run exceeds 110 s and only 5 IB samples print per gate. Session A S8 and S5 are `insufficient n` (TP+FP below 20). These are oracle labels, not hand labels: the user hand-labels the sampled rows (`## Outcome samples` in each report) and passes them back with `--labels`. The earlier text-shape figures measured announce-text shape and survive only as the `[text]` rows.

Non-replayable gates: counts plus up to 5 sampled rows in the same reports.

## (e) Rows added for the standalone audit

- S5: `P16_S5_BLOCK` (C-17 offers, real asks), `P16_S5_FREE` (F-3 rhetorical question answered in the line) in `test_pause_verification_corpus.py`, test `test_p16_s5_rows`.
- S8 free: `P16_S8_FREE` (C-1, C-2, C-5, C-6, C-8, C-11, C-26: status list, read-only/interpretive `I'll`, report-back contingency); S8 block: `P16_S8_BLOCK` (C-4, C-7, C-10, C-13: own announced step, open-work list, own step in a list item), test `test_p16_s8_rows`.
- The verified F-9 and F-10 rows read `open` in the verification notes, but `option_pipeline/test_s8_status_and_readonly_p16b.py` fixes them at HEAD; the rows are pinned as passing. No `expectedFailure` row was needed: no stop-gate FP finding remains open with a text fixture. Quoted-text FP (a quoted `I'll` inside a quote) has no row because no verified fixture text was available.
- phase-audit-enforcer C-15: verified `fixed` (F-12), so no new row.

## (f) Hand audit of the 59 current-corpus S8 IB rows

Method: raw closings of all 59 rows (scratch export) read against launch/notification/SendMessage timelines (scratch output). The IB verdict is the historical hook's allow; HEAD `announced_step` re-run on each closing.
- Live-wait (VB, oracle over-reports): about 41 rows name a literal agent id whose notification arrives after the stop (rows 1-4, 6-11, 13-20, 24-29, 31-34, 36, 38-41, 45, 47, 48, 50-54, 56-58, 0-based).
- Ghost match (not IB): 0, 12 (offer), 42, 43 (interim notice), 55 (session restart). Cause: ids with source `inferred` are live from file start (`gate_replay.py` `tl_update`/`live_at`, `Replay.match`), so wait wording matches 1000+ ids.
- Nothing live (10 rows): 5, 22, 23, 37 are real stops with open entries; 21, 30, 35, 44, 46, 49 are status/offer/user-owned asks (VB).
- HEAD `announced_step`: rows 5, 23 (plain announce) are denied today; 43 rows are wait-form; 11 return None (1, 12, 20, 21, 22, 37, 39, 44, 46, 52, 55).
- Residual true IB at HEAD: row 22 (states "next step is X" with user-owned asks, borderline) and row 37 (`I'll record this as a harness gap` sits in a bold-led report paragraph, exempt by design at `_announced_full`, `_option_pipeline.py:3910-3912`). No hook change made: widening that exemption re-opens the FP the pinned rows cover.
- True IB about 2-4 of 59 (3-7%), not 79.7%. The headline is an oracle artifact (inferred-id liveness, loose wait-word match, standing entries counted ready); fix belongs to `gate_replay.py` (outside this task's allow-list).
