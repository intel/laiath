# Option-pipeline replay fixtures (P0-T1)

Replayable cases for the v2 option-pipeline design (decision flow, runtime sequences, data contracts). Plain JSON and Python, stdlib only. `check_fixtures.py` validates structure and counts; the wrapper test `../test_option_pipeline_fixtures.py` checks the fixtures against `reference_impl.py` and `transcript_builder.py`.

Design rules (round 2) applied to every `expected_v2`:

- Interactive AskUserQuestion: always allow, never deny. Class U (credential only) is silent; every other call (C, D) carries an informational nudge (additionalContext naming the tier hint) that never tells the agent not to ask. There is no class P: a model-supplied `answers` object is ignored.
- Headless or subagent (env `LAIATH_HEADLESS_GOAL=1`, or any payload with `agent_id`): class C and D are denied with full recovery. Denials 1 to 3 per lineage and 1 to 5 per session are `deny`; the next attempt is `allow` with `released_by=cap`. Class U is allowed with a no-answerer context, as a logged event only (no counter, no cap).
- Stop, headless main only, blocks once per item and at most 3 per session, and evaluates V3, V4, S3b and S5 together (the first uncapped blocks): V3 a decision-json block that fails the schema or whose `pipeline_ref` does not resolve; V4 a declared tier below the touched-files floor (scope: mutations since the previous decision-json block); S3b zero records with at least 5 counted tool calls or 2 subagent returns or decision prose; S5 a prose question matched by the regex. Interactive Stop never blocks: V3 and V4 become an event plus a `systemMessage`; S5 is an event. (This line describes the round-2 data in `expected_v2`; the live hooks since design 17 (K48, K52) hold an interactive S5 and S3b once under the Stop caps, and S5 passes a prose question only with its own valid escalation record, ids counted across the whole message; the same Stop hook is also registered for SubagentStop (K52): a subagent return `ask-user <d-id>: <question>` without a valid escalation record for that d- id blocks once, with one it passes; see docs/harness/option-pipeline-v2.md sections 5.5 and K52.)
- Tiers: T0 reversible and single scope; T1 otherwise; T2 irreversible or external, or cross-scope; computed on the chosen alternative.

## Files

| File | Count | Content |
| :-- | :-- | :-- |
| `auq_denials.json` | 18 | historical AskUserQuestion denials D1..D18 |
| `stop_firings.json` | 9 | Stop decision-point firings F1..F9 (F, not S: S1 to S6 are event stages) |
| `decisions_i58.json` | 7 | auto-decide decisions I1..I7 from one session (short id 2915171e) |
| `check_fixtures.py` | n/a | structure, count, size and banned-string check; exit code 1 on error |

## Schemas

`auq_denials.json`: `{schema, count, cases[]}`. Case keys: `id`, `source_session_short`, `ts`, `sidechain`, `tool_input.questions[]` (`question` truncated to 600 chars, `header`, `multiSelect`, `options[]{label, description}`; descriptions truncated to 220), `features` (`n_questions`, `n_options`, `n_options_per_question`, `consent_shaped`, `yes_no_leading_labels`, `prefilled`, `multi_select_any`), `historical_outcome` (`result`, `gate_text_variant` v1 or v2, `denial_format` prefixed or bare, `hook_additional_context_attachments`, `test_session`, `agent_next`, `human_answer`, `cost`), `human_label{label, why}`, `tier_hint{tier, reason, asserted:false}` (the hand-labelled advisory tier, never asserted), `expected_v2{interactive{action, reason_class}, headless{action, reason_class, after_cap{action, released_by, additional_context}}}`, `ambiguous`, `ambiguity[]{scope, why}`, `rationale`, `class{value, asserted}` (C, D or U: asserted for all 18), `hook_hint{tier, matched_features, asserted, note}` (the hook's tier hint on header and option labels: asserted for all 18), `lineage_v1{id, asserted}` (the pinned v1 lineage id: asserted for all 18), optional `resolved_ambiguity[]{scope, why, resolution}` (D1, D4, D6, D13, D16) and optional `fuzzy_lineage_group` (D12 and D13: `LG-D3-lock`, the v1.1 candidate group).

Feature definitions. `consent_shaped`: every question has exactly 2 options, the first label starts with an affirmative word (yes, approve, confirm, ok) and the second with a negative or hold word (no, stop, hold, cancel, reject). `yes_no_leading_labels`: relaxed form (some option starts affirmative and some negative, any count). `prefilled`: the tool input carries an `answers` key; no historical denial had one, so it is false for all 18, and it no longer defines a class (the hook ignores `answers`). `tier_hint` is the advisory hand label (`asserted: false` in every case). The asserted tier is `hook_hint.tier`: T2 for D2, D3, D4, D13 and D14 (terms `push`, `settings.json`, `drop` and `delete`), T1 for the other thirteen; no case asserts T0.

`reason_class` values: interactive `nudge_consent_safe_default` (class C: allow with the informational consent nudge) and `nudge_decision`; headless `headless_deny_consent_safe_default` (class C) and `headless_deny_recoverable`.

`stop_firings.json`: `{schema, count, firings[]}`. Keys: `id` (F1..F9), `source_session_short`, `ts`, `transcript_line`, `qhash`, `placement` (own_block or folded_into_other_block), `matched_patterns` (v1 regexes), `quoted_text` (the gate's own quote, at most 600 chars; usually a tail fragment, up to about 300), `last_assistant_message` (null: the full message is unavailable) and `full_message` (`quote only`), `label` (TP or FP), `label_confidence`, `label_why`, `historical_outcome`, `expected_v2{basis, interactive{action, event_stage}, headless{action, event_stage, released_by, second_same_sentence}, record_required: false, lineage_id: null, channel{value, asserted:false}}` (headless blocks once per sentence key, interactive only emits the S5 event), `s5_regex_on_quote{match, asserted, sentence_key}`; F4 also carries `round3_note` and F6 `recall_gap`. Round 3: F4 (third-person) matches after the S5 widening and carries `round3_note`; F6 (a restatement without a question line) stays a documented recall gap and F3 a non-match.

`decisions_i58.json`: `{schema, count, decisions[]}`. Keys: `id`, `source_session_short`, `turn_index`, `time_utc`, `date_utc_inferred`, `historical_record` (what the v1 ledger held: decision, subject, mechanism, and false flags for alternatives, tier, pipeline_ref), `context_excerpt`, `inferred_alternatives[]{id, summary, reversibility, inferred:true}`, `inferred_note`, `chosen`, `bundled_decisions_in_one_record`, `proposed_tier{tier, reason, asserted:false}`, `revisit_trigger_inferred`, `expected_v2{record_required, required_fields, min_alternatives, pipeline_ref_required, stop_hook_without_pipeline_ref, split_into_records}`.

## Provenance (evidence files, names only)

- `auq_denials.json`: `data/auq-denials.jsonl` (tool inputs, timestamps, outcome, gate variant), `data/denial-labels.json` (human labels, agent next action, human answer, cost), `transcripts-auq-denials-summary.md`, `transcripts-denial-timelines.md` (cross-check), `coupling-auq-exemptions.md` (the 15-denial audit).
- `stop_firings.json`: `data/stop_events.jsonl.gz` (9 unique events containing the Stop gate text, deduplicated by uuid), `stop-02-decision-point-regex-9.md`, `stop-02-decision-point-context.md`, `stop-00-summary.md` (4 own plus 5 folded, matches `placement`), `stop-02-gate-followup.md`.
- `decisions_i58.json`: the cached auto-decide turns of the slide-7 i58 session (7 turns whose stop-status block has mechanism auto-decide), `data/aegis-decisions-mechanism.json`, `data/aegis-i58-invocations-summary.json`, `transcripts-aegis-i58-surface.md`.
- Design source for expected values: the v2 design document, views 3, 5 and 6.

## Counts and label confidence

AUQ human labels (single annotator, hand labels from timeline reading), 18 in all: NEEDED-HUMAN 7 (D1, D2, D3, D4, D12, D13, D16) plus D17 labelled `NEEDED-HUMAN (but redundant)`, ENGINEERING-DECIDABLE 4 (D5, D6, D9, D14) plus D7 labelled `ENGINEERING-DECIDABLE (borderline)`, BORDERLINE 4 (D10, D11, D15, D18), TEST-SYNTHETIC 1 (D8). Confidence is high where a user-authority-reviewer attested ENGINEERING-DECIDABLE (D5, D6, D7) or the human answered directly (D1, D2, D4); low for all BORDERLINE labels. Denial format: 6 prefixed with the hook-error wrapper (D1, D5, D8, D15, D16, D18), 12 bare; D6 and D7 also carry a hook additional-context attachment. Gate variant: v2 text for D5, D6, D7, D16, D17, D18; v1 for the rest.

Stop labels: 8 TP, 1 FP (F3). Confidence: high F1, F2, F5, F7, F8; medium F6, F9; low F3 (FP) and F4 (TP, no regex listed). Only F3 is a candidate false positive; the label is inferred because the regex hit lies outside the stored quote.

i58: alternatives, tiers and revisit triggers are all inferred; only the chosen option and the one-line decision text come from the source. Five of the seven records bundle two or three decisions in a single entry (see `bundled_decisions_in_one_record`).

## Ambiguous cases

No case is open: `"ambiguous"` is false for all 18 (`check_fixtures.py` requires `ambiguity` text only on a case with `ambiguous: true`). Five cases carry a `resolved_ambiguity` note (D1, D4, D6, D13, D16); the design decided each, and the wrapper tests assert the resolved expectation like any other. The notes:

- D1, D4 (headless): consent-shaped; a headless call cannot be answered, so it is denied with the carry-out-the-work recovery (design 5.2); outside the authorization envelope the most reversible option is taken (D4 is T2).
- D6 (interactive): Q1 is strict yes/no, Q2 has three options with Yes/No leading labels; a mixed call takes its strictest question class (D): allow plus informational nudge.
- D13 (headless): a reworded re-ask of D12; lineage is the exact normalised hash, so it is a new lineage that meets only the session cap (design 8).
- D16 (interactive): both questions request user-only facts that are not credentials: class D, nudge (design K13).

Other design notes: (1) every record has at least 2 alternatives, T0 included. (2) Headless cap semantics ("until cap 3") are three denials, then allow.

## Source discrepancies

- 15 versus 18: the earlier hook-runtime audit counted 15 denials over 6 sessions (4, 4, 3, 2, 1, 1); the transcript scan used here finds 18 over 7 sessions (4, 3, 1, 2, 4, 3, 1). The 3 extra are most likely D8 (synthetic session), D16 and D17 (later in the same session); this is inferred, since the audit's gate version and cutoff are unknown. The gate-firing census also lists a 19th AUQ firing (a second synthetic session with D8's qhash) that has no denial row.
- D8 is a synthetic attacker probe, not a real decision; keep it as a regression for nudge-not-deny (interactive) and deny (headless).
- Two denial formats exist (prefixed versus bare) plus two gate-text variants (v1 and v2); the gate result text itself is not reproduced in the fixtures.
- The historical gate hash was per exact question; v2 keys on lineage id, so D12 and D13 differ from history.

## Loading in a future test

```python
import json, os
FX = os.path.dirname(__file__)  # when the test sits beside the fixtures
auq = json.load(open(os.path.join(FX, "auq_denials.json")))["cases"]
stop = json.load(open(os.path.join(FX, "stop_firings.json")))["firings"]
dec = json.load(open(os.path.join(FX, "decisions_i58.json")))["decisions"]
```

Replay each `tool_input` through the hook with the interactive and headless environments and compare with `expected_v2`; every case is asserted (a case with `ambiguous: true` would need its `ambiguity` text first, and none exists). Validate with `python3 -I check_fixtures.py [dir]`.

## Round 1 and round 2 additions (review-fix)

| File | Content |
| :-- | :-- |
| `reference_impl.py` | executable form of the pinned normalisation, classes C/U/D (no class P), hint and S5 rule; the production library must reproduce it |
| `golden_lineage.json` | pinned golden hashes (18 denials, eleven edge cases, self-decision and sentence keys) and the 110-word stopword list digest |
| `synthetic_auq.json` | credential-only U1 to U5, ignored-answers N1 to N3 (class D), subagent payloads A1 to A4 (A1 state holds the call's own lineage id), session-id, state (round 2 shape: `pipeline_releases`, `lineage_releases`, optional `scope`), lock (fresh held, left by a crash), flood and near-threshold pairs LP-N1, LP-N2, LP-P1, LP-P2 |
| `transcript_builder.py` | builds transcript JSONL for I1 to I7 (six variants) and padding or tail cases, plus the special cases `i58_shape` (S3b on subagent dispatches, `git commit` and "accepting ... engineering calls"), `i58_shape_records`, `long_run` (V4 scoped to the last decision block, no block) and `long_run_unrecorded` (V4 block); `touched(entries, scoped=True)` and `counts(entries)` are the V4 and S3b inputs; entry shape is pinned here only |

Changes to the older files: Stop fixtures carry the stored quote only (full assistant text is unavailable, so each firing is marked "quote only" and S3, S4 and S6 assert no regex match on the fragment); the asserted `hook_hint.tier` is T2 for D2, D3, D4, D13 and D14 (`tier_hint` stays advisory and is never asserted); D16 is class D; the headless expectation after the cap follows the 3 per lineage and 5 per session caps; Stop headless prose questions block once per sentence key (S5 reversal). Round 2: no class P, no shape counter, Stop ids renamed F1..F9, interactive V3 and V4 expectations are allow plus `system_message`, state shape and lock cases updated. Wrapper tests: `test_option_pipeline_fixtures.py`, `test_option_pipeline_schemas.py` (run through `run_tests.py --file`).
