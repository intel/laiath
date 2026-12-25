#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Promotion metrics for the claim-audit slices, computed from the claim ledgers (claim-audit plan section 10).

Reads `.laiath/.claim-ledger/*.jsonl` of the project root `--root` (default: the root this script lives in; every worktree
has its own ledgers, kill-switch file and report) for all sessions, or `--session <id>`, folds each ledger and prints one
JSON object. Every reader of rows sees the rows the fold sees (malformed and newer-version rows skipped, older ones
upcast). Rates are over CALLS: rows that carry the same `call` (the tool_use_id of the hook payload) are one call, a
row without one is its own call. A LAUNCH CALL is a call with a `reviewer_launched` row or an `unmatched(launch_*)` row, or an
`unmatched(launcher)` row (a launch whose header names no claim, or a launch by a non-dispatcher that names none, writes
only that unmatched row and is still a launch call, R18-C-2); the three launch rates below are over
launch calls. Definitions (denominators are explicit; a rate is null when its denominator is 0):
  orphan_rate            claims in ORPHANED / declared claims, every ledger FOLDED at the report time (`now`, default the
                         wall clock): ORPHANED, no_seat and hold expiries are lazy and back-dated, so a claim whose deadline
                         passed with no hook reading the ledger afterwards counts as the row would have said, and the
                         written rows are never the count (plan section 10, denominators)
  ceiling_hits           sessions where any owner reached the round ceiling / sessions with a dispatch
  redispatch_compliance  WINDOW sessions only: declared claims that have a `dispatched` row with `second: true` within
                         T1 of their `declared` row / declared claims (by-design denies are not a denominator)
  launch_downgrade_rate  WINDOW sessions only: calls with an `unmatched` row of kind `launch_*` (a non-conforming launch
                         downgraded to a non-vote) / launch calls whose launcher is the dispatcher type
                         (numerator: dispatcher launch calls only; section 10: at most 5%); `unmatched_by_kind` and `launches_by_launcher` give the split.
                         ROUND 1 ONLY (R19-C-13): a launch call whose rows name `round` 2 or more is not in the rate. Round 2 is
                         derived by the fold from verdict rows (S2) or T2, so before the recorder the dispatcher's round-2 launch
                         always finds no open round; `window.round2_launches` and `window.round2_downgraded` count those calls
  unmatched_rate         (calls with an `unmatched` row + reviewer seats with a verdict row without `prompt_ok: true`) /
                         launch calls (S2 criterion: at most 5%). Both parts count in the unit of a call: an `unmatched` row of a
                         launch carries its `call`; the rows of the recorder (kinds `revision` and `unknown_id`, one per claim
                         section) and the verdict rows without `prompt_ok` count once per reviewer SEAT (R4-A-8), so a seat that
                         answered a three-claim batch adds 1, never 3; `unmatched_by_kind` counts a seat under the kind of its first row
  launcher_unknown_share launch calls whose launcher is `unknown` / launch calls
  first_parse            (S2) verdict rows whose report section parsed (not a row the recorder marked `unparsed: true`, the
                         structured flag it writes for a section it could not read; the reviewer's own `reason` text is never
                         looked at, R2-B-4) / all verdict rows, over every
                         ledger; `first_parse_by_model` gives the same rate per `verdict.model` (`unknown` for a row without
                         one, a version 1 row or an unreadable transcript); null while there is no verdict row (section 10: at
                         least 90 percent PER MODEL: `meets` is true only when the aggregate AND every model's rate reach the
                         threshold, R4-A-7, so a model at 50 percent is not hidden by a dominant one at 100 percent)
  s2_counters            (S2, R1-C-14) {verdicts, insufficient, no_parse, late_quorum, orphaned, no_seat, reconciled,
                         round2_derived, unresolved, late_verdicts, closed_quorum, rounds_to_close}: `verdicts` and `insufficient` count verdict rows (the
                         latter those with verdict INSUFFICIENT), `no_parse` those with `unparsed: true`;
                         `late_quorum`, `orphaned`, `no_seat`, `reconciled` count the rows of that kind (`reconciled_by_outcome`
                         splits the last); `round2_derived` counts claims whose folded round is 2 or more; `unresolved` claims
                         in UNRESOLVED; `late_verdicts` the verdicts the fold took as late (another revision, no revision, past
                         the seat cap); `closed_quorum` counts the rows of that kind and `rounds_to_close` splits them by the
                         round they closed (`{"1": n, "2": n}`, the plan R-02 counter, R4-A-1). `duplicate_stop` and `dup_section` of the plan table are NOT produced: the recorder
                         writes nothing for a duplicate stop or a second section (R-19, R-26), so there is nothing to count
                         (interface-errata, DR-S2-15)
  s3_counters            (S3) {holds_opened, author_blocks, hold_waits, closed_disposition, blocked_admitted, handed_to_main, handed_by_cause,
                         blocks_by_kind, hold_duration_p95, holds_ended, holds_live, holds_beyond_cap, holds_unseen}: every row counts
                         only under the guard the fold applies to it (its owner's hold began and is not over): `holds_opened` (also
                         given as `author_holds_opened`: author holds only, step and main holds are in S4 and S5) counts
                         `hold_opened_author` rows once per owner, `author_blocks` the non-free `hold_block` rows (the legacy `C1_author_blocks` split, retired under `C8_author_hold_ceiling` which counts all held stops) and `hold_waits`
                         the free ones (kind `author-round-open`); `closed_disposition` the rows that ended a hold (`blocked_admitted` those with state
                         `blocked`, the plan's H-14 counter; the plan's `waiting_admitted` of H-11 is NOT produced: that admission writes no row, DR-B-3),
                         `handed_to_main`
                         the rows with cause in `F.HAND_CAUSES` (`ceiling`, `t4`, `idle-after-report`, `needs-main`, and historic `c1`; `handed_by_cause` splits them), each once per owner; a hold lasts from the first `declared` of its
                         owner (never main) to its ending row (a `declared` of an owner whose hold ended starts a new hold, as the fold does, R4-C-2),
                         `hold_duration_p95` being the nearest-rank 95th percentile in
                         seconds over the ended holds (null with none); `holds_live` counts holds the fold still holds live and
                         `holds_beyond_cap` those among the holds the hook saw (with a `hold_opened_author` row) whose latest row of the
                         hook (opening or block) is older than T4 plus T1 at the report time: the hook has been silent for longer than a
                         wait can last (a hook killed by its timeout leaves such a hold, H-27; the S3 criterion is zero). A hold that
                         stays live on purpose reads as a breach only when it is silent that long: an admitted `waiting` return writes
                         no row (H-11), so an author that returned `waiting` and has not stopped again for T4 plus T1 is counted, and
                         a kill AFTER a block is not seen before that block is T4 plus T1 old (DR-B-3); `holds_unseen` the live holds without that row (an agent outside the schema's `author_agents`,
                         which no SubagentStop of the hook can end, or an author that has not stopped: DR-S3-24). Not in `meets`: the plan's "50 synthetic runs"
                         is the replay corpus and the differential, not a ledger measure (DR-S3-14)
  s5_counters            (S5) {holds_opened, blocks_by_cause, decisions_accepted (by option), accepted_risk, rejected_by_why, c3_exhausted
                         (`discuss` rows of cause c3), t1_ends, exec_blocks, exec_skipped, closed_hook_rule, hold_step_decisions,
                         step_holds {opened, expired, released, dropped}, headless_blocks, headless_false_blocks, acted}; `acted` counts
                         the claims the main Stop acted on (a row of `hold_opened_main`, `closed_hook_rule`, `decision`, `ladder_rejected`
                         or `hold_opened_step`), which is the S5 window unit (DR-S5-8). A headless `main_block` is FALSE when it is of
                         cause exec, its `n` is past C3 (or not an int), or no hold of its target is open at the row (target `reject` is a
                         rejection budget and needs none). `s5_c3_exhausted` = c3_exhausted / holds_opened (null with no hold);
                         `s5_headless_false_blocks` = headless_false_blocks; both are `meets` criteria of slice S5 (at most
                         `promotion.s5_c3_exhausted_max` and `promotion.s5_headless_false_blocks_max`). Not computed: the manual canary
                         cases (Stop payload fields, the probe 6 retry dump)
  step_gate              (S4) {denies, denies_by_type, denies_by_caller, denies_standing, holds_opened, hold_expired, gate_released,
                         step_dropped, step_released, hold_expiry_rate, standing_denies_now, combo_unproved, window, window_met}:
                         `denies` counts `step_denied` rows, each its own call (DR-S4-5: no `call`), by data.type and data.caller
                         (a value that is no string is `unknown`), `denies_standing` those with `standing: true`; the HOLD figures are
                         derived from the fold at the report time, one HOLD per (claim, type): `holds_opened` all of them,
                         `hold_expired` those that T3 or C3 ended (`gate_released` of a reversible claim, `step_dropped` of an
                         irreversible one), `step_released` those a close released (an open HOLD at the close, and a STEP-DROPPED one the close ended), `standing_denies_now` the dropped HOLDs of claims
                         that are not closed; `hold_expiry_rate` = hold_expired / holds_opened (null with none); `combo_unproved` counts
                         the `hook_gap` rows of that kind written by S4 (`slice: S4`; S1's row of the same kind is not an S4 figure) by combination. `window` is the S4 unit (OQ-S4-3): canary sessions that hold
                         a row owned by `claim-step-gate` and the claims in them with a `downstream_agent`; `window_met` is True when it
                         reaches `promotion.window_returns` claims and `promotion.window_sessions` sessions (informational: S4 has no
                         threshold criterion, plan section 10). `step_denies_for_review` (a top-level list) holds one entry per
                         `step_denied` row `{session, seq, type, caller, standing, blockers: [{claim_id, state, cause, blocking_why,
                         reversible, hold_state}]}` read from the ledger folded UP TO that row (`hold_state` is the HOLD before the deny:
                         none, open or dropped); `blocking_why` is the first true of declared_critical, claim_kind_root_cause,
                         guarded_downstream, irreversible, inherited_floor_3, grade_3_<state>, critical, and a deny that was WRONG by the
                         plan 10 reading reads `wrong_type` (the claim gates another type), `closed` or `not_blocking`: the operator's
                         "zero denies judged wrong" is the absence of those three. Not computed: the manual canary cases
  reg_denied_by_kind     `reg_denied` rows by data.kind
  window                 canary sessions of slice `--slice` (default S1): a session is in the window when it holds at
                         least one row written by a hook of that slice (event owner matrix of claim_schema.json);
                         {slice, sessions, claims declared in them, dispatcher_launches, downgraded_launches}
  by_state, by_cause     claim counts by final state and by (state, cause)
  rested                 one {session, claim_id, state, cause} per claim in a resting state (FAIL, UNRESOLVED, AWAITING_MAIN,
                         ORPHANED), so an operator finds the claim without reading a ledger (R19-C-10)
  fail_open              one {session, seq, kind, what} per `bypass`, `hook_gap`, `flag_off` and `lock_timeout` row, `what` being
                         `<kind or slice>:<detail>`, the detail being the row's what, combo, problem or attempted value
                         (`field_unreadable:skill_args`, `combo_unproved:main:Agent`), either part alone when the other is missing (R20-C-4)
  events                 row counts by kind (fail-open and attempt kinds included: bypass, lock_timeout, hook_gap,
                         flag_off, child_launched, agent_write_attempt)
  problems               ledger defects found while reading (chain, gap, corrupt, anchor)
  meets                  every promotion criterion of `--slice` against the schema `promotion` thresholds (all eleven keys are
                         read): `window_returns` and `window_sessions` (S1 and S2; for S5 the window counts the claims the main
                         Stop acted on and gates only the S5 criteria), redispatch_compliance and launch_downgrade_rate (S1),
                         unmatched_rate and first_parse (S2), orphan_rate (S3), s5_c3_exhausted and s5_headless_false_blocks (S5), s7_false_denies (S7: with the window pair, the one S7 criterion a ledger
                         measures; the replay and canary criteria of the S7 plan are not ledger measures, DR-B-19):
                         true, false (a rate over a window below the thresholds is false), or null while the rate is null; a
                         criterion that a LATER slice than `--slice` owns, and `orphan_synthetic_runs` (the synthetic runs are the
                         replay corpus, not a ledger measure), is `not_applicable`, never false
  pass_gate              S7 block `s7` (counts of `pass_denied` by why, `supplement_injected` by mode, supplement fallbacks denied or allowed
                         without, `cut_rows`, `false_denies` (a no_standing deny while a listed id had standing: must be 0) and
                         `denied_then_registered` within T1) and the rates `supplement_giveup_rate` and `cut_rate` over supplement blocks;
                         for S7 `window.claims` is the author returns (`hold_opened_author` rows) of the window sessions (DR-S7-8)
  s6_counters            (S6) {guard_denied_rows (the count of `guard_denied` rows), by_rule (counts per `rule` field)}: s6_counters counts guard_denied
                         rows; an identical repeated deny adds no row, so the count is distinct denies, not attempts.
  thresholds             the `promotion` block the report was judged against

Usage:
  python .laiath/scripts/claim_funnel.py [report] [--root <dir>] [--session <id>] [--slice S1]
  python .laiath/scripts/claim_funnel.py states [--session <id>] [--root <dir>]   one row per claim: claim_id state cause round session downstream owner label (`-` when empty; the label is last); writes nothing
  python .laiath/scripts/claim_funnel.py status <claim_id> [--session <id>] [--root <dir>]   one claim: state, cause, round, the seats with their verdicts per round, and the history of its state changes with times (UTC); exit 2 when the claim is not found; an id held by several sessions prints the current session's block (environment session id) or every block, with a NOTE line; writes nothing
  python .laiath/scripts/claim_funnel.py flag <slice or *> [--minutes N] [--reason R] [--all-sessions] [--root <dir>]   kill switch (bound to the current session id when known; --all-sessions writes the checkout-wide line), N at most 240; --reason is the text of why (not read here: a headless run is required to give it, its guard records it); a headless run may use every slice except S6 and * (its integrity hook refuses those two)
  python .laiath/scripts/claim_funnel.py flag off [<slice>] [--root <dir>]                remove the switch (file only)
  python .laiath/scripts/claim_funnel.py mode [off|full|unset] [--root <dir>]             claim-audit mode: no argument prints the effective mode; off/full write the mode file, unset removes it (user-only)
  python .laiath/scripts/claim_funnel.py supplement-check --session <id> [--root <dir>] [--subagents-dir <dir>]   compare each updated_input supplement block hash with the block in a subagent transcript (match, mismatch, unverified, no_transcript); exit 1 on a mismatch, an unverified row (more than 200 transcripts), an unlistable transcript directory (a missing explicit one included) or a ledger problem, exit 2 when the session has no readable ledger; writes nothing
  python .laiath/scripts/claim_funnel.py handback-annotations <events.ndjson|dir|session id> [--root <dir>]   one JSON object over the `claim.handback_annotated` rows of a telemetry events file (a session id reads `<root>/.laiath/telemetry/events.ndjson` and keeps that session's rows): {rows, by_event, owner_found_true, state_counts_nonempty, subagent_handback_rows (rows whose tool_name is SubagentHandback; expected 0 today, the hook writes Agent PostToolUse rows only), newest (the last 2 rows)}; exit 0 on a readable file, 2 on a missing or unreadable one; writes nothing
  python .laiath/scripts/claim_funnel.py integrity [--root <dir>] [--session <id>] [--transcript <main transcript>] [--subagents-dir <dir>]   read-only audit (S6): hash-chain and seal problems (`verify_seals`, each session's own key `key_path(session=...)` is loaded and never created; `CLAIM_AUDIT_SEAL_KEY_FILE` names one key for all), W1 declared-downstream mismatch (`child_launched` of a downstream type while an open claim names no such downstream), W2 silent author returns (author-agent subagent transcripts whose owner has no `declared`, `hold_opened_author`, `hold_block`, `closed_disposition` or `handed_to_main` row), W5 lost reviewer launches (`claim-reviewer` Agent or Task `tool_use` ids of `--transcript` against the `data.call` of the five call-carrying kinds; `declared` and `dispatched` are `not_auditable`), W22 lock starvation (`lock_timeout` rows plus spooled lines per session, at least 3 is starved); exit 1 when a session has a chain or seal problem (W1, W2, W5 and W22 are measures), exit 2 when no ledger is readable, exit 3 for an audit error or an incomplete audit (wall budget reached, or a scan cap cut W1 at 200 launches or W2 at 200 transcripts, DR-B-20) with no chain or seal problem; writes nothing
  python .laiath/scripts/claim_funnel.py replay <corpus dir>   feed every corpus entry (*.json) through gate_decision (kind registration, launch), record_decision (kind record), author_decision (kind hold), stop_decision (kind stop) or step_decision (kind step), pass_gate_decision (kind pass_gate) or guard_decision (kind integrity), in-process
(`replay` entry: {name, kind (registration, launch, record, hold, stop, step, pass_gate or integrity; any other is a mismatch), caller, tool, payload (kind record: the recorder view {agent_type, agent_id, session_id, report, prompt, model}; kind hold: the author view {agent_type, agent_id, session_id, report, background, waited, files {path: mtime}}), ledger [rows], ext {ref: [dossier, inherit, what]}, prove "<caller>:<tool>,..",
now (default: one second after the last row), ledger_problems (kind stop: [str], what `read_rows` found, e.g. `chain_break:seq3` fails the decision open), ks (kinds record, hold and stop: [off, source, wanted]), kind stop: payload is the main Stop payload, carrier (the decision text; null is an unreadable carrier; absent reads the payload), env {name: value} (LAIATH_HEADLESS_GOAL), expect {decision, kind, reason, system, carrier_unreadable, skipped, rows [[kind, claim_id, owner, data, at]]} (the four extra fields are compared for kind stop and default to null, null, false, 0); kind step: payload is the PreToolUse Agent call, prove "<caller>:Agent" names the proved combination, ks, and `expect` adds text and system (defaults empty and null, compared for kind step); kind pass_gate: payload is the PreToolUse Agent call, prove and prove_update "<caller>:Agent" name the proved deny and updatedInput combinations, ks, and `expect` adds text, system and updated_input (defaults empty, null, null); kind integrity: payload is the PreToolUse call of a write tool, Bash or SendMessage, root (default /replay/project) and cwd resolve its paths, env {HOME} names the seal key directory, prove "<caller>:<tool>" the proved combination, target_type the guarded type a SendMessage goes to, ks, and `expect` adds text and system (defaults empty and null)); exit 0 all match, 1 a mismatch (an unreadable or raising entry is a mismatch), 2 a missing, unreadable or empty corpus directory or no argument.)
  python .laiath/scripts/claim_funnel.py replay --rewrite <corpus dir> [--out <dir> | --in-place] [--explain]   re-run every entry and write it with its `expect` fields (decision, kind, rows and the kind's compared fields) set to the produced decision, into `--out` (default `<corpus dir>-rewritten`; the corpus itself only with `--in-place`); an unchanged entry is copied byte for byte; `--explain` prints one line per changed field `<entry> <field>: <old JSON> -> <new JSON>` (`(absent)` for a missing field), then the JSON summary {cases, changed, unchanged, failed, residual, out}; exit 1 when an entry cannot be run (`failed`, copied unchanged) or still mismatches after the rewrite (`residual`: a caller/tool pair the rewrite never edits), 2 a usage error or an unreadable or empty corpus
  python .laiath/scripts/claim_funnel.py replay --derive <sibling entry> --payload <payload.json> --out <new entry> [--explain]   a new corpus entry: the sibling with its payload replaced, `name` set to the new file's base name and `expect` set to the decision produced for the new payload; never overwrites `--out` (exit 2); `--explain` prints the sibling's values against the new ones; exit 1 when the new entry cannot be run (nothing written)
"""
import json
import os
import re
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
import _claim_fold as F  # noqa: E402
import _claim_author as AU  # noqa: E402
import _claim_gate as G  # noqa: E402
import _claim_integrity as IG  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_record as REC  # noqa: E402
import _claim_register as REG  # noqa: E402
import _claim_pass_gate as PG  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_step as SG  # noqa: E402
import _claim_stop as ST  # noqa: E402
import _claim_schema as S  # noqa: E402
import _safe_io as IO  # noqa: E402


S2_UNMATCHED = tuple(S.schema()["unmatched_s2_kinds"])      # the `unmatched` kinds the S2 recorder writes (one row per claim section of a seat)
DISPATCHER = "claim-audit-dispatcher"      # the one launcher type whose launches are vote launches (plan section 2 step 4)
RESTING = ("FAIL", "UNRESOLVED", "AWAITING_MAIN", "ORPHANED")      # claim states that rest until a decision or an amendment
FAIL_OPEN_KINDS = ("bypass", "hook_gap", "flag_off", "lock_timeout")


def _rate(n, d):
    return None if not d else round(n / d, 4)


def _p95(values):
    """Nearest-rank 95th percentile of the finite numbers of `values` (None when there are none)."""
    vals = sorted(v for v in values if S.finite_number(v) and v >= 0)
    return None if not vals else vals[max(0, -(-95 * len(vals) // 100) - 1)]


AUTHOR_COUNTED = ("hold_opened_author", "hold_block", "closed_disposition", "handed_to_main")


def _s3_row(s3, k, data, r, starts, ended, durations, opened=None):
    """The S3 counters of one row (see `s3_counters`), every one behind the guard the fold applies to the same row (R1-B-3): a
    row counts only while the hold of its owner began (`starts`) and is not over (`ended`), an opening row once per owner
    (`opened`, a set the caller shares across the rows of one session; None means a fresh one), and an ending row once per
    owner (a `handed_to_main` of another cause, an S5 row, ends nothing here). A row the fold ignores counts nowhere."""
    owner = r.get("owner")
    live = isinstance(owner, str) and owner in starts and owner not in ended
    opened = set() if opened is None else opened
    if k == "hold_opened_author":
        if live and owner not in opened:
            opened.add(owner)
            s3["holds_opened"] += 1
    elif k == "hold_block":
        if not live:
            return
        if data.get("kind") == F.FREE_BLOCK:
            s3["hold_waits"] += 1
        else:
            s3["author_blocks"] += 1
            kind = str(data.get("kind"))
            _bump(s3["blocks_by_kind"], kind)
    elif live and ((k == "closed_disposition" and data.get("state") != "waiting")
                   or (k == "handed_to_main" and data.get("cause") in F.HAND_CAUSES)):
        if k == "handed_to_main":
            cause = str(data.get("cause"))
            s3["handed_to_main"] += 1
            _bump(s3["handed_by_cause"], cause)
        else:
            s3["closed_disposition"] += 1
            if data.get("state") == "blocked":
                s3["blocked_admitted"] += 1                                  # H-14
        ended.add(owner)
        if S.finite_number(r.get("at")):
            durations.append(max(0, r["at"] - starts[owner]))


# Promotion criteria (plan section 10). metric -> (schema `promotion` key, direction, owning slice). A criterion of a LATER
# slice than the one reported is `not_applicable`, never failed: an S1-only canary session rests every claim ORPHANED, so
# the S3 orphan criterion says nothing about S1.
CRITERIA = {"redispatch_compliance": ("redispatch_compliance_min", "min", "S1"),
            "launch_downgrade_rate": ("s1_launch_downgrade_max", "max", "S1"),
            "unmatched_rate": ("unmatched_max", "max", "S2"),
            "first_parse": ("first_parse_min", "min", "S2"),
            "orphan_rate": ("orphan_rate_max", "max", "S3"),
            "s5_c3_exhausted": ("s5_c3_exhausted_max", "max", "S5"),
            "s5_headless_false_blocks": ("s5_headless_false_blocks_max", "max", "S5"),
            "s7_false_denies": ("s7_false_denies_max", "max", "S7")}
# Criteria whose measure a later slice owns (the funnel cannot compute it from the ledgers): name -> (key, owning slice)
LATER = {"orphan_synthetic_runs": ("orphan_synthetic_runs", "S3")}
# The window (plan section 10): at least `window_returns` claims declared and `window_sessions` sessions, for S1 and S2
# (later slices count author returns, which this funnel does not). name -> (key, field of the `window` metric)
WINDOW = {"window_returns": ("window_returns", "claims"), "window_sessions": ("window_sessions", "sessions")}
WINDOW_SLICES = ("S1", "S2")
S7_WINDOW = "S7"       # S7 counts the author returns (`hold_opened_author` rows, the S3 hold opening) of its window sessions in `window.claims`; it owns no rate criterion, only `s7_false_denies` (DR-B-19)
S5_WINDOW = "S5"       # S5 counts the claims the main Stop acted on (`s5.acted`), not every declared claim (DR-S5-8); it gates only its own criteria
NA = "not_applicable"


def _every_model_meets(by_model, threshold):
    """The S2 criterion reads `first-parse at least 90% per model` (plan 67 section 10): true when every model of `by_model` has a
    rate of at least `threshold`. No `first_parse_by_model` key at all (a hand-fed metrics dict that carries only the aggregate) leaves
    the aggregate standing; a value that is no dict, or a model rate that is no number (a null rate has no verdict row) is not met."""
    if by_model is None:
        return True
    if not isinstance(by_model, dict):
        return False
    return all(S.finite_number(v) and v >= threshold for v in by_model.values())


def meets(metrics, slice_id="S1"):
    """Per criterion: True or False against the threshold in the schema `promotion` block (the one place the numbers
    live), None while the rate is null (its denominator is 0), `not_applicable` for a criterion a later slice owns.
    A rate over a window below `window_returns` claims or `window_sessions` sessions is False: no criterion is met on
    too little data. `first_parse` is also judged per model (`first_parse_by_model`, R4-A-7). Every key of `promotion` is read here
    (CRITERIA, LATER, WINDOW)."""
    order = S.schema()["slice_ids"]
    if slice_id not in order:
        raise ValueError(f"unknown slice {slice_id!r}")
    promo, out = S.schema()["promotion"], {}
    win = metrics.get("window") or {}
    window_ok = None                                  # the window verdict; for S5 it gates the S5 criteria below only, not the earlier slices' rates
    if slice_id in WINDOW_SLICES or slice_id in (S5_WINDOW, S7_WINDOW):
        window_ok = True
        for name, (key, field) in WINDOW.items():
            out[name] = win.get(field, 0) >= promo[key]
            window_ok = window_ok and out[name]
    else:
        out.update({name: NA for name in WINDOW})
    for name, (key, kind, owner) in CRITERIA.items():
        v = metrics.get(name)
        if order.index(owner) > order.index(slice_id):
            out[name] = NA
        elif v is None:
            out[name] = None
        elif window_ok is False and (owner == slice_id if slice_id in (S5_WINDOW, S7_WINDOW) else owner in WINDOW_SLICES):
            out[name] = False
        else:
            out[name] = v >= promo[key] if kind == "min" else v <= promo[key]
            if name == "first_parse" and out[name] is True:
                out[name] = _every_model_meets(metrics.get("first_parse_by_model"), promo[key])
    for name in LATER:
        out[name] = NA
    return out


S5_ACTED = ("hold_opened_main", "closed_hook_rule", "decision", "ladder_rejected", "hold_opened_step")
S5_MAIN_END = ("discuss", "closed_hook_rule", "decision", "handed_to_main")      # rows after which the main hold of a claim is over
S5_STEP_END = ("hold_expired", "step_released", "step_dropped", "gate_released")


def _s5_counters():
    return {"holds_opened": 0, "blocks_by_cause": {}, "decisions_accepted": {}, "accepted_risk": 0, "rejected_by_why": {},
            "c3_exhausted": 0, "t1_ends": 0, "exec_blocks": 0, "exec_skipped": 0, "closed_hook_rule": 0, "hold_step_decisions": 0,
            "step_holds": {"opened": 0, "expired": 0, "released": 0, "dropped": 0}, "headless_blocks": 0, "headless_false_blocks": 0,
            "acted": 0}


def _s5_row(s5, k, data, r, session, acted, open_main, open_step):
    """The S5 counters of one row (see `s5_counters`). `open_main` and `open_step` are the claims whose main hold and the
    (claim, type) step holds are open at this row, shared across the rows of one session, so a headless block can be judged
    against its hold. A headless block is FALSE when it is of cause `exec`, past C3, or has no open hold (target `reject`
    needs none: it is a rejection budget, not a hold)."""
    cid = r.get("claim_id")
    ck = cid if isinstance(cid, str) else None       # a forged claim_id (list, dict) is never a set member: every set operation below needs `ck`
    if k in S5_ACTED and ck is not None:
        if (session, ck) not in acted:
            acted.add((session, ck))
            s5["acted"] += 1
    if k == "hold_opened_main":
        if ck is not None:
            s5["holds_opened"] += 1
            open_main.add((session, ck))
    elif k == "hold_opened_step":
        if ck is not None:
            s5["step_holds"]["opened"] += 1
            open_step.add((session, ck, str(data.get("type"))))
    elif k == "main_block":
        cause = str(data.get("cause"))
        target = data.get("target")
        if cause == "handback_noted" or target == "handback_noted":
            return
        _bump(s5["blocks_by_cause"], cause)
        if data.get("headless") is True:
            s5["headless_blocks"] += 1
            n = data.get("n")
            held = target == "reject" or (ck is not None and ((session, ck) in open_main if target == "main"
                                                                 else (session, ck, str(target)) in open_step))
            if cause == "exec" or not held or not isinstance(n, int) or isinstance(n, bool) or n > S.const("C3_main_blocks"):
                s5["headless_false_blocks"] += 1
    elif k == "decision":
        chosen = str(data.get("chosen"))
        _bump(s5["decisions_accepted"], chosen)
        s5["accepted_risk"] += data.get("accepted_risk") is True
        s5["hold_step_decisions"] += chosen == "hold-step"
    elif k == "ladder_rejected":
        why = str(data.get("why"))
        _bump(s5["rejected_by_why"], why)
    elif k == "discuss":
        if data.get("cause") == "c3":
            s5["c3_exhausted"] += 1
        elif data.get("cause") == "t1":
            s5["t1_ends"] += 1
    elif k == "exec_block":
        s5["exec_blocks"] += 1
    elif k == "exec_skipped":
        s5["exec_skipped"] += 1
    elif k == "closed_hook_rule":
        s5["closed_hook_rule"] += 1
    elif k == "hold_expired":
        s5["step_holds"]["expired"] += 1
    elif k == "step_released":
        s5["step_holds"]["released"] += 1
    elif k == "step_dropped":
        s5["step_holds"]["dropped"] += 1
    if k in S5_MAIN_END and ck is not None:
        open_main.discard((session, ck))
    if k in S5_STEP_END and ck is not None:
        open_step.discard((session, ck, str(data.get("type"))))


def _s4_counters():
    return {"denies": 0, "denies_by_type": {}, "denies_by_caller": {}, "denies_standing": 0, "holds_opened": 0, "hold_expired": 0,
            "gate_released": 0, "step_dropped": 0, "step_released": 0, "hold_expiry_rate": None, "standing_denies_now": 0,
            "combo_unproved": {}, "window": {"claims": 0, "sessions": 0}, "window_met": False}


def _str_or_unknown(v):
    return v if isinstance(v, str) and v else "unknown"


KEY_CAP = 32            # distinct keys of one report counter keyed by a string of a ledger row; a new key beyond it counts under KEY_OTHER
KEY_OTHER = "other"


def _bump(d, key):
    """`d[key] += 1` for a counter dict keyed by a string a ledger row carries (R1-B-4): a ledger of forged rows with a thousand distinct values
    cannot grow the report, the keys past `KEY_CAP` fold into `other`. Returns the key used, so a paired counter can share it."""
    k = key if key in d or len(d) < KEY_CAP else KEY_OTHER
    d[k] = d.get(k, 0) + 1
    return k


def _s4_denied(s4, review, inc, session, r, data):
    """One `step_denied` row: its counters (each row is its own call, DR-S4-5) and its review entry, read from `inc`, the ledger folded up
    to the rows BEFORE it (so a claim closed since the deny does not hide a wrong one). A blocker id that is no string is not listed."""
    typ, caller = _str_or_unknown(data.get("type")), _str_or_unknown(data.get("caller"))
    standing = data.get("standing") is True
    s4["denies"] += 1
    _bump(s4["denies_by_type"], typ)
    _bump(s4["denies_by_caller"], caller)
    s4["denies_standing"] += standing
    if S.finite_number(r.get("at")):
        inc.expire(r["at"])
    out = []
    for cid in (x for x in S.as_list(data.get("blockers")) if isinstance(x, str)):
        c = inc.claims.get(cid)
        if c is None:
            out.append({"claim_id": cid, "state": None, "cause": None, "blocking_why": "unknown_claim", "reversible": None, "hold_state": None})
            continue
        why = ("wrong_type" if c.downstream != typ else "closed" if c.state in F.CLOSED else
               SG.blocking_why(c) if inc.blocking(c) else "not_blocking")
        out.append({"claim_id": cid, "state": c.state, "cause": c.cause, "blocking_why": why, "reversible": not c.irrev,
                    "hold_state": F.Fold.step_effective(c, typ)})
    review.append({"session": session, "seq": r.get("seq"), "type": typ, "caller": caller, "standing": standing, "blockers": out})


def _s4_holds(s4, f):
    """The HOLD figures of one session, from the fold at the report time (a lazy end counts as the row would have said): one HOLD per
    (claim, type), whoever opened it."""
    for c in f.claims.values():
        for h in c.step.values():
            s4["holds_opened"] += 1
            if h["state"] == "dropped" and c.state not in F.CLOSED:
                s4["standing_denies_now"] += 1
            if h["cause"] in ("t3", "c3"):
                s4["hold_expired"] += 1
                s4["step_dropped" if h["state"] == "dropped" else "gate_released"] += 1
            if h["cause"] == "closed" or h.get("closed_at") is not None:      # a close released it, or ended a STEP-DROPPED one
                s4["step_released"] += 1


S7_ROWS = ("pass_denied", "supplement_injected", "supplement_fallback")


def _s7_counters():
    return {"guarded_calls": 0, "pass_denied": 0, "pass_denied_by_why": {}, "supplement_injected": 0, "injected_by_mode": {},
            "fallback_denied": 0, "fallback_allowed_without": 0, "supplement_giveup_rate": None, "cut_rows": 0, "cut_rate": None,
            "false_denies": 0, "denied_then_registered": 0, "flag_off": 0}


def _s7_row(s7, inc, pend, r, data):
    """One S7 row (`pass_denied`, `supplement_injected`, `supplement_fallback`): its counters, each row being its own call (no `call`). A
    `no_standing` deny is read against `inc`, the session folded up to the rows BEFORE it: when a listed id had standing there, the deny was
    WRONG (`false_denies`, the operator's "zero false denies": the absence of it). A deny that names the owner is pending until a `declared` or
    `dispatched` row of the same owner follows within T1 (`denied_then_registered`, information: the deny reached the author)."""
    k = r["kind"]
    s7["guarded_calls"] += 1
    if k == "pass_denied":
        why = _str_or_unknown(data.get("why"))
        s7["pass_denied"] += 1
        _bump(s7["pass_denied_by_why"], why)
        listed = [x for x in S.as_list(data.get("listed")) if isinstance(x, str)]
        if why == "no_standing" and listed and isinstance(data.get("downstream"), str):
            if S.finite_number(r.get("at")):
                inc.expire(r["at"])
            s7["false_denies"] += bool(inc.has_standing(data["downstream"], listed))
        if S.finite_number(r.get("at")) and isinstance(r.get("owner"), str):
            pend.setdefault(r["owner"], []).append(r["at"])
        return
    s7["cut_rows"] += isinstance(data.get("cut"), int) and not isinstance(data.get("cut"), bool) and data["cut"] > 0
    if k == "supplement_injected":
        s7["supplement_injected"] += 1
        mode = _str_or_unknown(data.get("mode"))
        _bump(s7["injected_by_mode"], mode)
    elif data.get("outcome") == "denied":
        s7["fallback_denied"] += 1
    elif data.get("outcome") == "allowed_without":
        s7["fallback_allowed_without"] += 1


def _s7_reached(s7, pend, r, t1):
    """A `declared` or `dispatched` row of an owner with a pending S7 deny within T1 of it: that deny reached the author (once each)."""
    at, owner = r.get("at"), r.get("owner")
    if not S.finite_number(at) or owner not in pend:
        return
    keep = []
    for t in pend[owner]:
        if t <= at <= t + t1:
            s7["denied_then_registered"] += 1
        elif at <= t + t1:
            keep.append(t)
    pend[owner] = keep


def _ident(session, row, data, key):
    """Identity of the CALL a row belongs to: the `call` of its data (the tool_use_id of the hook payload), else the row
    itself, so rows of one call count once and a row without a call id counts as its own call (rates are over calls)."""
    call = data.get(key)
    return (session, "call", call) if isinstance(call, str) and call else (session, "row", row.get("seq"))


def _what(data):
    """The one operator view of a fail-open row: `<kind or slice>:<detail>` with the detail from `what` (the unreadable field or
    reason), `combo`, `problem` or `attempted`, so the field and the combination are not hidden behind the kind (R20-C-4)."""
    head = next((str(data[x]) for x in ("kind", "slice") if data.get(x)), None)
    detail = next((str(data[x]) for x in ("what", "combo", "problem", "attempted") if data.get(x)), None)
    return f"{head}:{detail}" if head and detail and head != detail else head or detail


def _writer(events, kind, data):
    """`<hook>:<slice>` that wrote a row: the event owner matrix of the schema (one writer per kind), except `hold_opened_step`, which has
    two: the S4 gate (`source` deny) and the S5 Stop (`source` decision, a hold-step decision). A row is attributed to the slice that wrote
    it, so a session whose only S4-named row is an S5 decision is not in the S4 window (R4-G-4)."""
    if kind == "hold_opened_step" and isinstance(data, dict) and data.get("source") == "decision":
        return "claim-main-stop:S5"
    return events.get(kind, "")


def compute(root, only_session=None, now=None, slice_id="S1"):
    d = L.ledger_dir(root)
    sessions = sorted(f[:-6] for f in os.listdir(d) if f.endswith(".jsonl") and f != "gaps.jsonl") \
        if os.path.isdir(d) else []
    if only_session:
        sessions = [s for s in sessions if s == only_session]
    owner = S.schema()["events"]
    now = time.time() if now is None else now      # every ledger is folded at the report time (lazy events count, H15)
    declared = orphaned = compliant = dispatch_sessions = ceiling_sessions = window_sessions = 0
    launch_calls, unknown_calls, unmatched_calls = set(), set(), set()
    w_claims = w_compliant = w_dispatcher = w_downgraded = w_r2 = w_r2_down = 0
    rested, fail_open = [], []
    by_state, by_cause, events, denied, problems = {}, {}, {}, {}, []
    by_kind, by_launcher = {}, {}
    foreign_kinds = {}                                  # the distinct kinds of rows the schema does not know (forged): bounded like every counter keyed by a row string
    parse_n, parse_bad = {}, {}
    s2 = {"verdicts": 0, "insufficient": 0, "no_parse": 0, "late_quorum": 0, "orphaned": 0, "no_seat": 0, "reconciled": 0,
          "round2_derived": 0, "unresolved": 0, "late_verdicts": 0, "closed_quorum": 0, "rounds_to_close": {}}
    reconciled_by = {}
    s3 = {"holds_opened": 0, "author_blocks": 0, "hold_waits": 0, "closed_disposition": 0, "blocked_admitted": 0, "handed_to_main": 0, "handed_by_cause": {},
          "blocks_by_kind": {}, "hold_duration_p95": None, "holds_ended": 0, "holds_live": 0, "holds_beyond_cap": 0,
          "holds_unseen": 0}
    durations = []
    s5, s5_acted, s5_open_main, s5_open_step = _s5_counters(), set(), set(), set()
    s5_window_claims = 0
    s4, s4_review = _s4_counters(), []
    s7, w_returns = _s7_counters(), 0
    s6 = {"guard_denied_rows": 0, "by_rule": {}}
    thresholds = dict(S.schema()["promotion"])
    cap = S.const("C4_rounds_per_owner")
    t1 = S.const("T1_idle_s")
    for s in sessions:
        rows, probs = L.read_rows(root, s)
        problems += [f"{s}:{p}" for p in probs]
        f = F.fold(rows, now)
        rows = F.usable_rows(rows)                       # the rows the fold reads (malformed and newer ones skipped)
        starts, ended, opened = {}, set(), set()        # S3: when each owner's hold began, which holds ended, which have an opening row
        last_hold = {}                                   # S3: the time of the hook's latest row (opening or block) per owner
        s_dcalls, s_dcalls_down, s_r2 = set(), set(), set()
        decl_at, second_at = {}, {}
        in_window = False
        s5_before, s3_before, s7_pend = s5["acted"], s3["holds_opened"], {}
        inc, s4_in = F.Fold(), False                     # S4: the session folded row by row (the review list reads the state before a deny)
        for r in rows:
            k = r["kind"]
            ek = k if k in owner else _bump(foreign_kinds, k)      # `owner` lists every kind the schema knows; a forged kind shares KEY_CAP keys and `other` (R4-I-4)
            events[ek] = events.get(ek, 0) + 1
            data = r.get("data") or {}
            if k == "step_denied":
                _s4_denied(s4, s4_review, inc, s, r, data)
            elif k == "hook_gap" and data.get("kind") == "combo_unproved" and data.get("slice") == "S4":
                combo = _str_or_unknown(data.get("combo"))
                _bump(s4["combo_unproved"], combo)
            if k == "guard_denied":
                s6["guard_denied_rows"] += 1
                _bump(s6["by_rule"], _str_or_unknown(data.get("rule")))
            if k in S7_ROWS:
                _s7_row(s7, inc, s7_pend, r, data)
            elif k == "flag_off" and data.get("slice") == "S7":
                s7["flag_off"] += 1
            elif k in ("declared", "dispatched"):
                _s7_reached(s7, s7_pend, r, t1)
            inc.apply(r)
            writer = _writer(owner, k, data)
            if writer.endswith(":S4"):
                s4_in = True
            if writer.endswith(":" + slice_id):
                in_window = True
            if k in FAIL_OPEN_KINDS:
                fail_open.append({"session": s, "seq": r.get("seq"), "kind": k, "what": _what(data)})
            if k == "reg_denied":
                _bump(denied, str(data.get("kind")))
            elif k == "reviewer_launched" or (k == "unmatched" and (str(data.get("kind")).startswith("launch_")
                                                                      or data.get("kind") == "launcher")):
                # a LAUNCH call: a `reviewer_launched` row, an `unmatched(launch_*)` row or an `unmatched(launcher)` row (a
                # launch that names no claim writes only that one: it is still a launch, so it is in every denominator,
                # plan section 10; the by-launcher count and launcher_unknown_share therefore see it)
                call = _ident(s, r, data, "call")
                launcher = data.get("launcher") or "unknown"
                if call not in launch_calls:                # one call may name several claims: one row each, one call
                    launch_calls.add(call)
                    _bump(by_launcher, str(launcher))
                    if launcher == "unknown":
                        unknown_calls.add(call)
                if launcher == DISPATCHER:
                    s_dcalls.add(call)
                    if isinstance(data.get("round"), int) and data["round"] >= 2:      # round 2: no recorder before S2
                        s_r2.add(call)
            if k == "declared" and isinstance(r.get("owner"), str) and r["owner"].rsplit(":", 1)[-1] != "main" \
                    and S.finite_number(r.get("at")):
                if r["owner"] in ended and isinstance(r.get("claim_id"), str) and r["claim_id"] and r["claim_id"] not in decl_at:
                    ended.discard(r["owner"])            # a resumed author: the fold opens a fresh hold for it (R4-C-2), so does the count
                    opened.discard(r["owner"])
                    last_hold.pop(r["owner"], None)
                    starts[r["owner"]] = r["at"]
                else:
                    starts.setdefault(r["owner"], r["at"])
            if writer.endswith(":S5") or k in ("hold_opened_step", "handed_to_main"):
                _s5_row(s5, k, data, r, s, s5_acted, s5_open_main, s5_open_step)
            if k in AUTHOR_COUNTED:
                _s3_row(s3, k, data, r, starts, ended, durations, opened)
                if k in ("hold_opened_author", "hold_block") and isinstance(r.get("owner"), str) and r["owner"] in starts \
                        and r["owner"] not in ended and S.finite_number(r.get("at")):
                    last_hold[r["owner"]] = r["at"]
            if k == "closed_quorum":
                s2["closed_quorum"] += 1
                rnd = data.get("round")
                if isinstance(rnd, int) and not isinstance(rnd, bool) and rnd >= 1:
                    _bump(s2["rounds_to_close"], str(rnd))
            if k in ("late_quorum", "orphaned", "no_seat", "reconciled"):
                s2[k] += 1
                if k == "reconciled":
                    _bump(reconciled_by, str(data.get("outcome")))
            if k == "verdict":
                s2["verdicts"] += 1
                s2["insufficient"] += data.get("verdict") == "INSUFFICIENT"
                s2["no_parse"] += data.get("unparsed") is True
                model = data.get("model") if isinstance(data.get("model"), str) and data.get("model") else "unknown"
                model = _bump(parse_n, model)                    # the unparsed count shares the (bounded) key
                parse_bad[model] = parse_bad.get(model, 0) + (data.get("unparsed") is True)
            if k == "unmatched" or (k == "verdict" and data.get("prompt_ok") is not True):
                # an audit-only verdict (its reviewer's own prompt was not the hook-built one) is one reviewer seat, one call
                # the unit is the CALL: a launch row carries its `call`; a recorder row (kind in `unmatched_s2_kinds`, one per claim section,
                # no `call`) and a verdict without `prompt_ok` are one reviewer SEAT, whatever number of claim sections it answered (R4-A-8)
                if k == "unmatched" and data.get("kind") not in S2_UNMATCHED:
                    call = _ident(s, r, data, "call")
                elif isinstance(data.get("seat"), str) and data.get("seat"):
                    call = (s, "seat", data.get("seat"))
                else:
                    call = (s, "row", r.get("seq"))
                if call not in unmatched_calls:
                    unmatched_calls.add(call)
                    if k == "unmatched":
                        kind = str(data.get("kind"))
                        _bump(by_kind, kind)
                        if kind.startswith("launch_") and data.get("launcher") == DISPATCHER:
                            s_dcalls_down.add(call)
            elif k == "declared" and r.get("at") is not None and isinstance(r.get("claim_id"), str):      # a row without `at` is well
                decl_at.setdefault(r["claim_id"], r["at"])      # formed (the fold dates it by the previous row) but has no time of its own here
            elif k == "dispatched" and data.get("second") is True and r.get("at") is not None and isinstance(r.get("claim_id"), str):
                second_at.setdefault(r["claim_id"], r["at"])
        window_sessions += in_window
        s5_window_claims += (s5["acted"] - s5_before) if in_window else 0
        w_returns += (s3["holds_opened"] - s3_before) if in_window else 0
        if in_window:
            w_dispatcher += len(s_dcalls - s_r2)
            w_downgraded += len(s_dcalls_down - s_r2)
            w_r2 += len(s_r2)
            w_r2_down += len(s_dcalls_down & s_r2)
        s2["late_verdicts"] += sum(1 for a in f.audit if len(a) > 1 and a[1] == "late_verdict")
        _s4_holds(s4, f)
        if s4_in:
            s4["window"]["sessions"] += 1
            s4["window"]["claims"] += sum(1 for c in f.claims.values() if c.downstream is not None)
        for cid, c in f.claims.items():
            declared += 1
            s2["round2_derived"] += c.round >= 2
            s2["unresolved"] += c.state == "UNRESOLVED"
            w_claims += in_window
            _bump(by_state, c.state)
            key = f"{c.state}:{c.cause}" if c.cause else c.state
            _bump(by_cause, key)
            orphaned += c.state == "ORPHANED"
            if c.state in RESTING:
                rested.append({"session": s, "claim_id": cid, "state": c.state, "cause": c.cause})
            ok = cid in second_at and cid in decl_at and second_at[cid] - decl_at[cid] <= t1
            compliant += ok
            w_compliant += ok and in_window
        for o, h in f.holds.items():
            if h["live"]:
                s3["holds_live"] += 1
                if h["row"]:       # the hook saw this hold (its opening row exists): only then is a cap breach a hook kill
                    s3["holds_beyond_cap"] += o in last_hold and now - last_hold[o] > S.const("T4_author_wait_s") + t1
                else:              # no stop of an author ever reached the hook: a hold of an agent outside `author_agents`, or
                    s3["holds_unseen"] += 1   # an author that is still running or never stopped (R1-B-4)
        if any(c.opened for c in f.claims.values()):
            dispatch_sessions += 1
        # a PASS gives its rounds back (P1), so the end count alone can sit below the cap after the owner hit it: a `ceiling` row also counts
        if any(n >= cap for n in f.rounds_by_owner.values()) or any(r.get("kind") == "ceiling" for r in rows):
            ceiling_sessions += 1
    m = {"sessions": len(sessions), "declared": declared,
            "orphan_rate": _rate(orphaned, declared),
            "ceiling_hits": _rate(ceiling_sessions, dispatch_sessions),
            "redispatch_compliance": _rate(w_compliant, w_claims),
            "launch_downgrade_rate": _rate(w_downgraded, w_dispatcher),
            "unmatched_rate": _rate(len(unmatched_calls), len(launch_calls)),
            "unmatched_by_kind": by_kind, "launches_by_launcher": by_launcher,
            "launcher_unknown_share": _rate(len(unknown_calls), len(launch_calls)),
            "first_parse": _rate(sum(parse_n.values()) - sum(parse_bad.values()), sum(parse_n.values())),
            "first_parse_by_model": {mod: _rate(parse_n[mod] - parse_bad[mod], parse_n[mod]) for mod in sorted(parse_n)},
            "s2_counters": s2, "reconciled_by_outcome": reconciled_by, "s3_counters": s3,
            "reg_denied_by_kind": denied,
            "s5_counters": s5,
            "s5_c3_exhausted": _rate(s5["c3_exhausted"], s5["holds_opened"]),
            "s5_headless_false_blocks": s5["headless_false_blocks"], "s7_false_denies": s7["false_denies"],
            "step_gate": s4, "step_denies_for_review": s4_review, "pass_gate": s7, "s6_counters": s6,
            "window": {"slice": slice_id, "claims": s5_window_claims if slice_id == S5_WINDOW else w_returns if slice_id == S7_WINDOW else s4["window"]["claims"] if slice_id == "S4" else w_claims,
                       "sessions": window_sessions,
                       "dispatcher_launches": w_dispatcher, "downgraded_launches": w_downgraded,
                       "round2_launches": w_r2, "round2_downgraded": w_r2_down},
            "by_state": by_state, "by_cause": by_cause, "rested": rested, "fail_open": fail_open, "events": events, "problems": problems,
            "thresholds": thresholds}
    s4["hold_expiry_rate"] = _rate(s4["hold_expired"], s4["holds_opened"])
    blocks = s7["supplement_injected"] + s7["fallback_denied"] + s7["fallback_allowed_without"]
    s7["supplement_giveup_rate"] = _rate(s7["fallback_allowed_without"], blocks)
    s7["cut_rate"] = _rate(s7["cut_rows"], blocks)
    s4["window_met"] = (s4["window"]["claims"] >= thresholds["window_returns"] and s4["window"]["sessions"] >= thresholds["window_sessions"])
    s3["holds_ended"] = len(durations)
    s3["hold_duration_p95"] = _p95(durations)
    s3["author_holds_opened"] = s3["holds_opened"]      # same figure under a label that says it counts author holds only (step and main holds are in s4 and s5)
    m["meets"] = meets(m, slice_id)
    return m


GATES_OFF = os.path.join(".laiath", ".claim-gates-off")


def flag(root, slice_id, minutes, now=None, sid=None):
    """Kill switch (plan section 4.0, R59): writes the line `<slice or *>:<expiry epoch>[:<sid>]` (`[:<sid>]` only when `sid` is given; `--all-sessions` on the command line passes none and writes the checkout-wide line) to `.laiath/.claim-gates-off`,
    replacing an earlier line of the same slice. `minutes` is 1..240 (the 4 h bound of the reader); a slice token that
    the reader would call invalid is refused here so an operator never writes a value that records `flag-invalid`.
    A headless run may call this form itself (`flag <slice> --minutes N --reason "<why>"`, the integrity hook lets exactly that call through for every slice except S6 and `*`; its Bash guard records each call);
    the `--reason` text of the command line is not read here."""
    L.kill_switch_write(root, slice_id, minutes, now, allow_star=True, sid=sid)    # the one writer lives in _claim_ledger; `sid` binds the line to one session (None = checkout-wide)
    return _lines(os.path.join(root, GATES_OFF))                          # the lines now in the file, as before


def flag_off(root, slice_id=None):
    """Removes the lines of `slice_id`, or the whole file when it is None. Returns the lines left."""
    path = os.path.join(root, GATES_OFF)
    left = [] if slice_id is None else [ln for ln in _lines(path) if ln.split(":")[0] != slice_id]
    if left:
        IO.replace_text(path, "\n".join(left) + "\n")
    elif os.path.exists(path):
        os.remove(path)
    return left


def mode_write(root, word):
    """Claim-audit mode file `.laiath/.claim-audit-mode`: `off` or `full` writes the word, `unset` removes the file."""
    path = os.path.join(root, ".laiath", L.MODE_FILE)
    if word == "unset":
        if os.path.exists(path):
            os.remove(path)
    else:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        IO.replace_text(path, word + "\n")


class _StubFiles:
    """The file facts of a `hold` replay entry: `exists` and `newer_than` over a `{path: mtime}` object (no file is read)."""

    def __init__(self, files):
        self.files = files

    def exists(self, path):
        return isinstance(path, str) and path in self.files

    def newer_than(self, path, ts):
        m = self.files.get(path) if isinstance(path, str) else None
        return S.finite_number(m) and S.finite_number(ts) and m > ts


REPLAY_KINDS = ("registration", "launch", "record", "hold", "stop", "step", "pass_gate", "integrity")


def _fold_of(entry, rows, now):
    """The fold of a replay entry's ledger at `now`, carrying the `ledger_problems` the entry names (what `read_rows` hands a decision;
    `chain_break:seq3` makes it fail open): without the field the fold has none."""
    f = F.fold(rows, now)
    p = entry.get("ledger_problems")
    f.ledger_problems = [x for x in p if isinstance(x, str)] if isinstance(p, list) else []
    return f


def _result_fields(kind):
    """The `(field, default)` pairs of the decision result that a replay entry of `kind` compares besides decision, kind and rows
    (an absent expectation means the default)."""
    if kind == "stop":
        return (("reason", None), ("system", None), ("carrier_unreadable", False), ("skipped", 0))
    if kind == "pass_gate":
        return (("text", ""), ("system", None), ("updated_input", None))
    if kind == "hold":
        return (("reason", None), ("why", None), ("cause", None), ("free", None))
    if kind in ("step", "integrity"):      # the claim hooks carry no user-only copy any more: an absent `system` is None, as the corpus says (SID-009 M3)
        return (("text", ""), ("system", None))
    return ()


def _decide(entry):
    """`(problems, result, got)` of one corpus entry: the decision result and its row specs `[[kind, claim_id, owner, data, at]]`,
    or a non-empty problem list (and None, None) when the entry cannot be run. Raises what the decision raises."""
    if not isinstance(entry, dict) or not isinstance(entry.get("payload"), dict) or not isinstance(entry.get("expect"), dict):
        return ["entry needs object fields payload and expect"], None, None
    if entry.get("kind") not in REPLAY_KINDS:
        return [f"unknown kind {entry.get('kind')!r}: expected one of {', '.join(REPLAY_KINDS)}"], None, None
    rows = []
    for i, r in enumerate(entry.get("ledger") or [], 1):
        if not isinstance(r, dict):
            return [f"ledger row {i} is not an object"], None, None
        rows.append({"v": S.schema()["schema_version"], "seq": i, "at": 1000.0 + i, **r})
    now = entry["now"] if isinstance(entry.get("now"), (int, float)) else max([r["at"] for r in rows] or [1000.0]) + 1
    if entry["kind"] == "stop":
        ks = tuple(entry["ks"]) if isinstance(entry.get("ks"), list) and len(entry["ks"]) == 3 else None
        env = {k: v for k, v in (entry.get("env") or {}).items() if isinstance(k, str) and isinstance(v, str)} \
            if isinstance(entry.get("env"), dict) else {}
        carrier = entry["carrier"] if isinstance(entry.get("carrier"), str) or entry.get("carrier") is None and "carrier" in entry else ST.UNSET
        result, specs = ST.stop_decision(entry["payload"], rows, _fold_of(entry, rows, now), now, ks, env, carrier=carrier)
    elif entry["kind"] == "step":
        ks = tuple(entry["ks"]) if isinstance(entry.get("ks"), list) and len(entry["ks"]) == 3 else None
        env = {k: entry[f] for f, k in (("prove", "CLAIM_GATE_PROVE"), ("unprove", "_CLAIM_TEST_UNPROVE"))
               if isinstance(entry.get(f), str)}
        result, specs = SG.step_decision(entry["payload"], rows, F.fold(rows, now), now, ks, env)
    elif entry["kind"] == "pass_gate":
        ks = tuple(entry["ks"]) if isinstance(entry.get("ks"), list) and len(entry["ks"]) == 3 else None
        env = {k: entry[f] for f, k in (
            ("prove", "CLAIM_GATE_PROVE"),
            ("prove_update", "CLAIM_GATE_PROVE_UPDATE"),
            ("unprove", "_CLAIM_TEST_UNPROVE"),
        ) if isinstance(entry.get(f), str)}
        result, specs = PG.pass_gate_decision(entry["payload"], rows, F.fold(rows, now), now, None, ks, env)
    elif entry["kind"] == "integrity":
        ks = tuple(entry["ks"]) if isinstance(entry.get("ks"), list) and len(entry["ks"]) == 3 else None
        env = {k: v for k, v in (entry.get("env") or {}).items() if isinstance(k, str) and isinstance(v, str)} if isinstance(entry.get("env"), dict) else {}
        if isinstance(entry.get("prove"), str):
            env["CLAIM_GATE_PROVE"] = entry["prove"]
        if isinstance(entry.get("unprove"), str):
            env["_CLAIM_TEST_UNPROVE"] = entry["unprove"]
        root = entry["root"] if isinstance(entry.get("root"), str) and entry["root"] else "/replay/project"
        ttype = entry["target_type"] if isinstance(entry.get("target_type"), str) else None
        result, specs = IG.guard_decision(entry["payload"], rows, F.fold(rows, now), now, root, ks, env, ttype)
    elif entry["kind"] in ("record", "hold"):
        ks = tuple(entry["ks"]) if isinstance(entry.get("ks"), list) and len(entry["ks"]) == 3 else None
        if entry["kind"] == "hold":
            view = {k: v for k, v in entry["payload"].items() if k != "files"}
            files = entry["payload"].get("files")
            view["fs"] = _StubFiles(files if isinstance(files, dict) else {})
            result, specs = AU.author_decision(view, rows, F.fold(rows, now), now, ks)
        else:
            result, specs = REC.record_decision(entry["payload"], rows, F.fold(rows, now), now, ks)
    else:
        ext = {k: tuple(v) for k, v in (entry.get("ext") or {}).items() if isinstance(v, list) and len(v) == 3}
        env = {k: entry[f] for f, k in (
            ("prove", "CLAIM_GATE_PROVE"),
            ("prove_reg_update", "CLAIM_GATE_PROVE_REG_UPDATE"),
            ("unprove", "_CLAIM_TEST_UNPROVE"),
            ("unprove_reg_update", "_CLAIM_TEST_UNPROVE_REG_UPDATE"),
        ) if isinstance(entry.get(f), str)}
        result, specs = G.gate_decision(entry["payload"], rows, F.fold(rows, now), now, ext, env=env)
    got = [[k, cid, owner, data, at] for k, cid, owner, data, at in specs]      # `at` is compared: a back-dated row is part of the decision (R2-C-9)
    return [], result, got


# HOOK-CHANGE-TRIAGE 2026-11-29 replay-mismatch-span: claim_funnel.py replay mismatch text shows the first differing span of a long value instead of a cut at 400/600;
# failure was "the differing text of a long field was cut away"; verdict: HOOK-WRONG;
# evidence: claim_funnel.py _span (long mismatch text); action: hook fixed.
def _span(got, exp, cut=400):
    """`got expected exp` of two JSON dumps for a mismatch text. A pair no longer than `cut` characters is shown whole; a longer pair
    is shown as the first differing offset with 120 characters of context from each side, so the differing text is never cut away."""
    if len(got) <= cut and len(exp) <= cut:
        return f"{got} expected {exp}"
    i = next((k for k, (a, b) in enumerate(zip(got, exp)) if a != b), min(len(got), len(exp)))
    lo = max(0, i - 120)
    return f"{got[lo:i + 120]} (from offset {lo}) expected {exp[lo:i + 120]} (from offset {lo}; first difference at {i})"


def _replay_one(entry):
    """Mismatch strings of one corpus entry (empty: the decision is as expected). Total over any JSON value. The entry `kind`
    picks the decision: `registration` and `launch` run `gate_decision`, `record` runs `record_decision` (S2), `hold` runs
    `author_decision` (S3: the payload is the author view, its `files` object `{path: mtime}` being the file facts), `stop` runs
    `stop_decision` (S5; its `notes` text is compared when `expect` holds `notes`), `step` runs `step_decision` (S4: the payload is the PreToolUse call, `prove` the proved combination) and
    `pass_gate` runs `pass_gate_decision` (S7: `prove` the proved deny combination, `prove_update` the proved `updatedInput` combination;
    `updated_input` of the result is compared too) and `integrity` runs `claim_integrity.guard_decision` (S6: the payload is the PreToolUse call, `prove`
    the proved `<caller>:<tool>` combination, `env` more environment, `root` the project root, `target_type` the guarded type a `SendMessage` goes
    to, `ks` the kill-switch triple); any other kind is a mismatch of that entry."""
    problems, result, got = _decide(entry)
    if problems:
        return problems
    exp = entry["expect"]
    bad = []
    hit = G.classify(entry["payload"]) if entry["kind"] not in ("record", "hold", "stop", "step", "pass_gate", "integrity") else None
    if entry["kind"] == "integrity" and IG.classify(entry["payload"]) is not None:
        hit = (None, IG.classify(entry["payload"]))
    if entry["kind"] == "step" and SG.classify_step(entry["payload"]) is not None:
        hit = (None, SG.TOOL)
    if entry["kind"] == "pass_gate" and PG.classify(entry["payload"]) is not None:
        hit = (None, PG.TOOL)
    if hit is not None:
        combo = ("subagent" if entry["payload"].get("agent_id") else "main", hit[1])
        if (entry.get("caller"), entry.get("tool")) != combo:
            bad.append(f"caller/tool {entry.get('caller')}/{entry.get('tool')} but the payload is {combo[0]}/{combo[1]}")
    if result["decision"] != exp.get("decision"):
        bad.append(f"decision {result['decision']} expected {exp.get('decision')}")
    if result.get("kind") != exp.get("kind"):
        bad.append(f"kind {result.get('kind')} expected {exp.get('kind')}")
    if entry["kind"] in ("stop", "step", "pass_gate", "integrity", "hold"):      # every field of the result is compared (an absent expectation means None / False)
        for f, default in _result_fields(entry["kind"]):
            if json.loads(json.dumps(result.get(f, default))) != exp.get(f, default):
                bad.append(f"{f} {_span(json.dumps(result.get(f, default)), json.dumps(exp.get(f, default)))}")
    if entry["kind"] == "stop" and "notes" in exp and json.loads(json.dumps(result.get("notes"))) != exp["notes"]:      # R1-w7fixa-O2: the allow's note text, compared where the entry carries it
        bad.append(f"notes {_span(json.dumps(result.get('notes')), json.dumps(exp['notes']))}")
    if json.loads(json.dumps(got)) != exp.get("rows", []):
        bad.append(f"rows {_span(json.dumps(got, sort_keys=True), json.dumps(exp.get('rows', []), sort_keys=True), 600)}")
    return bad


def replay(corpus):
    """Run every `*.json` corpus entry of a directory (plan section 9.1). Returns {cases, passed, mismatches[{name, problems}]}.
    An unreadable file or a decision that raises is a mismatch of that entry, never a crash of the replay."""
    names = sorted(n for n in os.listdir(corpus) if n.endswith(".json"))
    if not names:
        raise ValueError(f"no *.json corpus entries in {corpus}")
    out = []
    for n in names:
        try:
            bad = _replay_one(json.loads(IO.read_text(os.path.join(corpus, n), 16 * 1024 * 1024)))
        except Exception as e:                           # one bad entry is one mismatch
            bad = [f"{type(e).__name__}: {str(e)[:200]}"]
        if bad:
            out.append({"name": n, "problems": bad})
    return {"cases": len(names), "passed": len(names) - len(out), "mismatches": out}


ABSENT = "(absent)"


def _norm(v):
    return json.loads(json.dumps(v))


def _produced_expect(entry, result, got):
    """The `expect` object of `entry` with every compared field set to what the decision produced now. Key order is kept; a field the
    old expectation leaves out stays out when the produced value is its default (the replay reads an absent field as the default)."""
    old = entry["expect"]
    new = dict(old)

    def put(f, v, default):
        if old.get(f, default) != v:                     # an equal value keeps the old text (key order of nested objects included)
            new[f] = v

    put("decision", _norm(result["decision"]), None)
    put("kind", _norm(result.get("kind")), None)
    fields = _result_fields(entry["kind"]) if entry["kind"] in ("stop", "step", "pass_gate", "integrity", "hold") else ()
    for f, default in fields:
        put(f, _norm(result.get(f, default)), default)
    if entry["kind"] == "stop" and "notes" in old:
        put("notes", _norm(result.get("notes")), None)
    put("rows", _norm(got), [])
    return new


def _explain(name, old, new):
    """One line per field whose value differs: `<name> <field>: <old JSON> -> <new JSON>` (an absent field reads `(absent)`)."""
    out = []
    for f in list(old) + [k for k in new if k not in old]:
        a, b = old.get(f, ABSENT), new.get(f, ABSENT)
        if a != b:
            sa = ABSENT if f not in old else json.dumps(a, sort_keys=True)
            sb = ABSENT if f not in new else json.dumps(b, sort_keys=True)
            out.append(f"{name} {f}: {sa} -> {sb}")
    return out


def _dump_entry(entry, newline=True):
    return json.dumps(entry, indent=1, ensure_ascii=False) + ("\n" if newline else "")


def rewrite(corpus, out_dir=None, in_place=False):
    """Re-run every `*.json` entry of `corpus` and write each entry with its `expect` fields set to the produced decision. The entries go to
    `out_dir` (default `<corpus>-rewritten`), never back into `corpus` unless `in_place` is true. An unchanged entry is copied byte for
    byte; an entry that cannot be run (malformed or raising) is copied unchanged and listed in `failed` (an unreadable file is listed
    and not copied). An entry that still mismatches after its `expect` is rewritten (its caller/tool pair disagrees with the payload,
    which the rewrite never edits) is listed in `residual`.
    Returns {cases, changed[names], unchanged, failed[{name, problems}], residual[{name, problems}], out, explain[lines]}."""
    names = sorted(n for n in os.listdir(corpus) if n.endswith(".json"))
    if not names:
        raise ValueError(f"no *.json corpus entries in {corpus}")
    target = os.path.abspath(corpus if in_place else (out_dir or os.path.normpath(corpus) + "-rewritten"))
    if not in_place and os.path.realpath(target) == os.path.realpath(corpus):
        raise ValueError("the output directory is the corpus itself: pass --in-place to rewrite the corpus")
    os.makedirs(target, exist_ok=True)
    changed, failed, residual, lines = [], [], [], []
    for n in names:
        text = body = None
        try:
            text = body = IO.read_text(os.path.join(corpus, n), 16 * 1024 * 1024)
            entry = json.loads(text)
            problems, result, got = _decide(entry)
            if not problems:
                new = _produced_expect(entry, result, got)
                diff = _explain(n, entry["expect"], new)
                if diff:
                    entry["expect"] = new
                    body = _dump_entry(entry, text.endswith("\n"))
                    changed.append(n)
                    lines += diff
                left = _replay_one(entry)
                if left:
                    residual.append({"name": n, "problems": left})
        except Exception as e:                           # one bad entry is copied unchanged and reported, never a crash of the rewrite
            problems = [f"{type(e).__name__}: {str(e)[:200]}"]
        if problems:
            failed.append({"name": n, "problems": problems})
        if body is not None and (body is not text or not in_place):
            with open(os.path.join(target, n), "w", encoding="utf-8", newline="") as f:
                f.write(body)
    return {"cases": len(names), "changed": changed, "unchanged": len(names) - len(changed) - len(failed), "failed": failed,
            "residual": residual, "out": target, "explain": lines}


def derive(sibling, payload_file, out_path):
    """A new corpus entry from the entry at `sibling` with its payload replaced by the JSON object in `payload_file`, its `name` set to
    the base name of `out_path` and its `expect` fields set to the decision produced for the new payload. Refuses an existing
    `out_path`. Returns {out, problems, explain[lines]} (old values are the sibling's expectation); nothing is written on a problem."""
    if os.path.exists(out_path):
        raise ValueError(f"{out_path} exists: derive never overwrites an entry")
    text = IO.read_text(sibling, 16 * 1024 * 1024)
    entry = json.loads(text)
    payload = json.loads(IO.read_text(payload_file, 16 * 1024 * 1024))
    if not isinstance(entry, dict) or not isinstance(payload, dict):
        raise ValueError("the sibling entry and the payload must each be a JSON object")
    name = os.path.basename(out_path)
    name = name[:-5] if name.endswith(".json") else name
    entry["payload"] = payload
    if "name" in entry:
        entry["name"] = name
    try:
        problems, result, got = _decide(entry)
    except Exception as e:
        problems = [f"{type(e).__name__}: {str(e)[:200]}"]
    if problems:
        return {"out": None, "problems": problems, "explain": []}
    new = _produced_expect(entry, result, got)
    lines = _explain(name, entry["expect"], new)
    entry["expect"] = new
    with open(out_path, "x", encoding="utf-8", newline="") as f:
        f.write(_dump_entry(entry, text.endswith("\n")))
    return {"out": os.path.abspath(out_path), "problems": [], "explain": lines}


def _block_of(text):
    """The `VERIFIED CLAIMS` block of a prompt text, or None: from the LAST line that starts with the head line (an author's text is clipped to one
    line behind a label, so no author line starts with it) through the first line after it that IS the end line (an end marker inside a clipped
    author line does not end the block). Total over any value."""
    if not isinstance(text, str):
        return None
    lines = text.split("\n")
    heads = [i for i, x in enumerate(lines) if x.startswith(R.SUPPLEMENT_HEAD.split("{")[0])]
    if not heads:
        return None
    for j in range(heads[-1], len(lines)):
        if lines[j].rstrip() == R.SUPPLEMENT_END:
            return "\n".join(lines[heads[-1]:j + 1])
    return None


def default_subagents_dir(root, session):
    """Where Claude Code keeps the transcripts of the subagents of `session`: `~/.claude/projects/<root with / and . as ->/<session>/subagents`."""
    return os.path.join(os.path.expanduser("~"), ".claude", "projects", root.replace("/", "-").replace(".", "-"), session, "subagents")


SUBAGENT_FILES = 200      # the newest subagent transcripts `supplement_check` reads
_BLOCK_CLAIM = re.compile(r"^CLAIM (\S+) \(render_version", re.M)      # the head line of a claim in a block: author text is one clipped line behind a label


def supplement_check(root, session, subagents_dir=None):
    """The canary check of what a subagent REALLY received (plan S7 section 8, DR-S7-9): for every `supplement_injected` row of `session` whose
    mode is `updated_input`, the block in the first user message of some subagent transcript must hash (`block_sha`) as the row says.
    Returns `{rows: [{seq, block_sha, result}], mismatch, unverified, capped, listing_error, problems}`; `result` is
      match        a transcript holds a block with the row's `block_sha`;
      unverified   no match, and the transcript scan was capped (more than `SUBAGENT_FILES` transcripts: an older one may hold it) or the directory could not be listed
                   (`listing_error`, the exception class: a permission or I/O fault, a path that is no directory, or an explicit `subagents_dir` that does not exist;
                   only a missing DEFAULT directory is an empty one, no subagent ever ran: R4-I-3);
      mismatch     no match, the scan was complete, and a transcript block names one of the row's claim ids with another hash (the block that
                   reached the subagent is not the block the hook hashed), or the row's `block_sha` is no string (a forged row);
      no_transcript no transcript block names a claim of the row (the dispatch never launched, another hook denied it, or its transcript is gone).
    A row carries no agent id, so any transcript may match it. `problems` are the ledger read problems (chain break, corrupt line, anchor).
    Raises ValueError when the session has no ledger under `root` or it cannot be read (a wrong `--root` or session id is no pass), OSError
    as the readers do. Reads only; writes nothing."""
    rows, probs = L.read_rows(root, session)
    for p in probs:
        if p.startswith("read_error"):
            raise ValueError(f"ledger of session {session!r} unreadable: {p}")
    if not rows and not probs and not os.path.exists(L.ledger_path(root, session)):
        raise ValueError(f"no ledger of session {session!r} under {root}")
    sub = subagents_dir or default_subagents_dir(root, session)
    seen, capped, listing_error = [], False, None            # (block_sha, claim ids of the block) per transcript that holds a block
    try:
        names, capped = IO.newest_names(sub, "agent-", ".jsonl", SUBAGENT_FILES)
    except FileNotFoundError as e:
        names = []
        if subagents_dir:                                    # a wrong explicit directory is a fault; the default one is absent when no subagent ever ran
            listing_error = e.__class__.__name__
    except OSError as e:
        names, listing_error = [], e.__class__.__name__      # unlistable is not empty: the rows read `unverified`, never `no_transcript` (R4-I-3)
    for n in names:
        block = _block_of(REC.transcript_facts(os.path.join(sub, n))[0])
        if block is not None:
            seen.append((PG.block_sha(block), set(_BLOCK_CLAIM.findall(block))))
    shas = {s for s, _ids in seen}
    out = []
    for r in rows:
        d = r.get("data")
        if r.get("kind") != "supplement_injected" or not isinstance(d, dict) or d.get("mode") != "updated_input":
            continue
        sha = d.get("block_sha")
        ids = {x for x in S.as_list(d.get("ids")) if isinstance(x, str)}
        if not isinstance(sha, str):
            res = "mismatch"
        elif sha in shas:
            res = "match"
        elif capped or listing_error:
            res = "unverified"
        elif any(ids & b for _s, b in seen):
            res = "mismatch"
        else:
            res = "no_transcript"
        out.append({"seq": r.get("seq"), "block_sha": sha if isinstance(sha, str) else None, "result": res})
    return {"rows": out, "mismatch": sum(x["result"] == "mismatch" for x in out), "unverified": sum(x["result"] == "unverified" for x in out),
            "capped": capped, "listing_error": listing_error, "problems": probs}


STARVED_LOCK_TIMEOUTS = 3          # a session with at least this many `lock_timeout` rows plus spooled lines is reported starved (W22)
SAMPLE_CAP = 50                    # rows or agents named per finding list; the count is always the full count
CHILD_ROWS_CAP = 200               # `child_launched` rows checked per session (W1: each needs a fold of its prefix)
INTEGRITY_WALL_S = 20.0            # wall budget of the W1 and W2 measures of `integrity`; the chain and seal checks always run in full (a cut is `incomplete`, exit 3)
TRANSCRIPT_MAX_BYTES = 64 * 1024 * 1024
CALL_KINDS = ("reviewer_launched", "unmatched", "reg_denied", "launch_denied", "lineage_cap")      # the S1 pinned set of rows that carry `data.call`
OWNED_KINDS = ("declared", "hold_opened_author", "hold_block", "closed_disposition", "handed_to_main")      # a row of one of these says an author return was seen


class NoLedger(ValueError):
    """No readable ledger directory or session under `--root` (a wrong root: CLI exit 2); any other exception of the audit is an audit error (exit 3)."""


def _spool_lines(root):
    """`(lines, problem)`: the parsed lines of `gaps.jsonl` (objects only) and the exception class name of why it could not be read, None when it was read or is absent. An
    oversized, non-regular or unreadable spool is a problem the audit reports (`w22.spool_error`, an audit error), never an empty list read as zero spooled timeouts. Total."""
    try:
        text = IO.read_text(os.path.join(L.ledger_dir(root), "gaps.jsonl"), L.GAPS_READ_MAX_BYTES)
    except FileNotFoundError:
        return [], None
    except (OSError, ValueError) as e:
        return [], e.__class__.__name__
    out = []
    for ln in text.splitlines():
        try:
            g = json.loads(ln)
        except (ValueError, RecursionError):
            continue
        if isinstance(g, dict):
            out.append(g)
    return out, None


def _w1(rows, deadline=None):
    """W1, declared-downstream mismatch: `child_launched` rows whose `child_type` is a downstream type (`downstream_known`) while the session's
    fold at that row holds a claim that is not closed (`F.CLOSED`: PASS, REFUTED, DEFERRED, CORRECTED) and no such claim declares that type as its
    downstream agent. Structured fields only; a forged `child_type` of another type names no downstream type. At most `CHILD_ROWS_CAP` launches and,
    with a `deadline` (`time.monotonic()`), until then; the second result is True when either cut the scan short. The observer writes its launch row for a
    call the step gate then denies (W7 F-5a), in either order of the two hooks, so a `child_launched` row that is the launch of a denied call is no launch:
    `_claim_author.denied_launches` pairs each `step_denied` row with the launch row of that owner and type nearest to it in time (R1-w7fixa-5, R2-w7review2a-3)."""
    known = set(S.schema()["downstream_known"])
    found, checked = [], 0
    gone = AU.denied_launches(rows)
    for i, r in enumerate(rows):
        d = r.get("data")
        ctype = d.get("child_type") if isinstance(d, dict) else None
        if i in gone:
            continue
        if r.get("kind") != "child_launched" or not isinstance(ctype, str) or ctype not in known:
            continue
        checked += 1
        if checked > CHILD_ROWS_CAP or (deadline is not None and time.monotonic() > deadline):
            return found, True
        at = r.get("at") if S.finite_number(r.get("at")) else 0.0
        fold = F.fold(rows[:i], at)
        open_ids = [cid for cid, c in fold.claims.items() if c.state not in F.CLOSED]
        if open_ids and not any(fold.claims[cid].downstream == ctype for cid in open_ids):
            found.append({"seq": r.get("seq"), "child_type": ctype, "open_claims": open_ids[:SAMPLE_CAP],
                          "declared_downstream": sorted({str(fold.claims[cid].downstream) for cid in open_ids})})
    return found, False


def _owners(rows):
    """The owner strings of the rows of `OWNED_KINDS` (a forged owner of another type names no agent)."""
    return {r.get("owner") for r in rows if r.get("kind") in OWNED_KINDS and isinstance(r.get("owner"), str)}


def _w2(root, session, rows, subagents_dir, sessions=None, owners=None):
    """W2, silent returns: subagent transcripts of an author agent (`author_agents`: the `agentType` of `agent-<id>.meta.json`) whose owner has no row of
    `OWNED_KINDS`. `not_auditable` (with the reason) when the transcript directory cannot be listed. With `sessions` and `owners` (the owner strings
    of all of them) the directory is read once for all sessions (an explicit `--subagents-dir` holds the transcripts of every session): a transcript
    is silent only when no session owns it, and the result says `scope: directory`."""
    sub = subagents_dir or default_subagents_dir(root, session)
    authors = set(S.schema()["author_agents"])
    try:
        names, capped = IO.newest_names(sub, "agent-", ".jsonl", SUBAGENT_FILES)
    except OSError as e:
        return {"not_auditable": "transcript directory unreadable: " + e.__class__.__name__}
    own = _owners(rows) if owners is None else owners
    mine = sessions or [session]
    silent, checked = [], 0
    for n in names:
        typ = L._meta_type(os.path.join(sub, n))
        if typ not in authors:
            continue
        checked += 1
        aid = n[len("agent-"):-len(".jsonl")]
        if not any(L.owner_key(s, aid) in own for s in mine):
            silent.append({"agent_id": aid, "agent_type": typ})
    res = {"checked": checked, "silent": len(silent), "agents": silent[:SAMPLE_CAP], "capped": capped}
    return dict(res, scope="directory") if sessions else res


def _launch_ids(path):
    """The `tool_use` ids of the `Agent` and `Task` calls whose `subagent_type` is `claim-reviewer`, in a main transcript. OSError or ValueError when
    the file cannot be read; a line that is no JSON, no object or has no content list is skipped."""
    ids = []
    for ln in IO.read_text(path, TRANSCRIPT_MAX_BYTES).splitlines():
        try:
            o = json.loads(ln)
        except (ValueError, RecursionError):
            continue
        msg = o.get("message") if isinstance(o, dict) else None
        content = msg.get("content") if isinstance(msg, dict) else None
        for b in S.as_list(content):
            inp = b.get("input") if isinstance(b, dict) else None
            if (isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") in ("Agent", "Task") and isinstance(b.get("id"), str)
                    and isinstance(inp, dict) and inp.get("subagent_type") == "claim-reviewer"):
                ids.append(b["id"])
    return ids


W_FORMULAS = {
    "w1": "count of child_launched rows whose child_type is in downstream_known while the fold of the rows before it holds a claim not in "
          "F.CLOSED and none of those open claims declares that type as downstream (expected 0 when every launch matches its claim; plan "
          "or check launches while an implement-bound claim is open count)",
    "w2": "per author-agent subagent transcript (author_agents) whose owner key has no OWNED_KINDS row in the ledger (expected 0 for an "
          "author that registered or returned a claim; an author with no claim work counts by design)",
    "launches": "unique tool_use ids of Agent/Task calls in type=assistant entries of one transcript (api-request-blob echoes are not "
                "counted); equals the child_launched rows written for that transcript's owner",
}


def _agent_launches(path):
    """The Agent and Task calls of one transcript, each tool_use id once, from `type: assistant` entries only (an api-request blob repeats
    earlier calls: PI-4 found 96 raw rows against 55 unique ids). OSError or ValueError when the file cannot be read. Returns {id: subagent_type}."""
    found = {}
    for ln in IO.read_text(path, TRANSCRIPT_MAX_BYTES).splitlines():
        try:
            o = json.loads(ln)
        except (ValueError, RecursionError):
            continue
        if not isinstance(o, dict) or o.get("type") != "assistant":
            continue
        msg = o.get("message")
        for b in S.as_list(msg.get("content") if isinstance(msg, dict) else None):
            if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") in ("Agent", "Task") and isinstance(b.get("id"), str):
                inp = b.get("input")
                found.setdefault(b["id"], str(inp.get("subagent_type")) if isinstance(inp, dict) and inp.get("subagent_type") else "")
    return found


def _w5(rows_by_session, transcript):
    """W5, lost launches: the reviewer launches of a main transcript (`--transcript`) against the `data.call` of the rows of `CALL_KINDS`. A launch id no
    row names is lost. `declared` and `dispatched` rows carry no `call`, so a lost one is `not_auditable` (plan 6.1: detected by `hook_gap` where a
    trace exists, not repaired)."""
    base = {"declared": "not_auditable", "dispatched": "not_auditable"}
    if not transcript:
        return dict(base, not_auditable_reviewer="no --transcript")
    try:
        ids = _launch_ids(transcript)
    except (OSError, ValueError) as e:
        return dict(base, not_auditable_reviewer="transcript unreadable: " + e.__class__.__name__)
    seen = {d.get("call") for rows in rows_by_session.values() for r in rows if r.get("kind") in CALL_KINDS
            for d in [r.get("data")] if isinstance(d, dict) and isinstance(d.get("call"), str)}
    lost = [i for i in dict.fromkeys(ids) if i not in seen]
    return dict(base, launches=len(set(ids)), matched=len(set(ids)) - len(lost), lost=len(lost), lost_ids=lost[:SAMPLE_CAP])


def integrity(root, only_session=None, transcript=None, subagents_dir=None, key_file=None):
    """The read-only integrity audit of the claim ledgers of `root` (all sessions, or `only_session`): a measure of what the guard and the seal
    would catch, writing nothing (each session's own seal key, `key_path(session=...)`, is loaded, never created; `CLAIM_AUDIT_SEAL_KEY_FILE` names one key for all). Returns
      sessions, seal {enabled, key_available, sealed_sessions, status (`off`, `verified`, or `unverifiable`: seal on or rows sealed and a session with no usable key; `key_available` is true only when every audited session's key loaded)}, chain {session: problems}, seals {session: problems},
      formulas {w1, w2, launches} (the definition of each count, W_FORMULAS), launches {transcript_unique, by_type} with `--transcript`,
      w1 {mismatches, count, capped}, w2 {session: silent returns} (one `*` entry with `scope: directory` when an explicit `--subagents-dir` serves
      several sessions), w5 {launches, matched, lost}, w22 {timeouts, spooled, starved, threshold, spool_error} (`spool_error`: the exception class of an unreadable, oversized
      or non-regular `gaps.jsonl`, also in `errors` under `*spool`: the spooled count is then unknown, not zero),
      problems (the number of sessions with a chain or seal problem), incomplete (the wall budget `INTEGRITY_WALL_S`, or a scan cap, cut W1 or W2 short: W1 reads at most
      `CHILD_ROWS_CAP` launches of a session and W2 the newest `SUBAGENT_FILES` transcripts, and a mismatch beyond them would be unseen: a capped scan is an incomplete audit, DR-B-20),
      errors {session: exception class} (a session whose audit raised: the others are still reported).
    `chain` is what `read_rows` found, `seals` what `verify_seals` found. Raises `NoLedger` (a ValueError) when no readable ledger exists (a wrong
    `--root`); the CLI exits 1 for `problems`, 3 for `errors` or `incomplete` with no problem, 2 for `NoLedger`. One session's rows are held at a time."""
    d = L.ledger_dir(root)
    try:
        sessions = sorted(f[:-6] for f in os.listdir(d) if f.endswith(".jsonl") and f != "gaps.jsonl")
    except OSError as e:
        raise NoLedger(f"no readable ledger directory under {root}: {e.__class__.__name__}")
    if only_session:
        sessions = [s for s in sessions if s == only_session]
    if not sessions:
        raise NoLedger(f"no ledger under {root}" + (f" for session {only_session!r}" if only_session else ""))
    keys_missing = []                                  # sessions whose own seal key could not be loaded (UD-8: one key per session; the env override names one key for all)
    spool, spool_error = _spool_lines(root)
    deadline = time.monotonic() + INTEGRITY_WALL_S
    out = {"sessions": len(sessions), "chain": {}, "seals": {}, "w1": {"mismatches": [], "count": 0, "capped": False}, "w2": {}, "w22": {
        "timeouts": {}, "spooled": {}, "starved": [], "threshold": STARVED_LOCK_TIMEOUTS, "spool_error": spool_error},
           "errors": {"*spool": spool_error} if spool_error else {}, "incomplete": False, "wall_s": INTEGRITY_WALL_S}
    calls, owners_all, sealed = {}, set(), 0
    shared = bool(subagents_dir) and len(sessions) > 1
    for s in sessions:
        key = L.load_key(key_file or L.key_path(session=s, root=root), create=False)          # outside the try: a failing key load aborts the audit (exit 3), as before
        if key is None:
            keys_missing.append(s)
        try:
            rows, probs = L.read_rows(root, s)
            calls[s] = [r for r in rows if r.get("kind") in CALL_KINDS]
            owners_all |= _owners(rows)
            if probs:
                out["chain"][s] = probs[:SAMPLE_CAP]
            sealed += any("s" in r for r in rows)
            sp = L.verify_seals(rows, key, L.read_anchor(root, s))
            if sp:
                out["seals"][s] = sp[:SAMPLE_CAP]
            n = sum(r.get("kind") == "lock_timeout" for r in rows)
            sp_n = sum(g.get("kind") == "lock_timeout" and g.get("session") == L._safe(s) for g in spool)
            if n:
                out["w22"]["timeouts"][s] = n
            if sp_n:
                out["w22"]["spooled"][s] = sp_n
            if n + sp_n >= STARVED_LOCK_TIMEOUTS:
                out["w22"]["starved"].append(s)
            if time.monotonic() > deadline:
                out["incomplete"] = True               # the measures below are skipped: a cut audit says so
                continue
            found, capped = _w1(rows, deadline)
            out["w1"]["count"] += len(found)
            out["w1"]["mismatches"].extend([dict(f, session=s) for f in found][:max(0, SAMPLE_CAP - len(out["w1"]["mismatches"]))])
            out["w1"]["capped"] = out["w1"]["capped"] or capped
            if not shared:
                out["w2"][s] = _w2(root, s, rows, subagents_dir)
            out["incomplete"] = out["incomplete"] or time.monotonic() > deadline
        except Exception as e:                         # one session's audit error must not hide the others (or a problem found in them)
            out["errors"][s] = e.__class__.__name__
    if shared and not out["incomplete"]:
        try:
            out["w2"]["*"] = _w2(root, sessions[0], [], subagents_dir, sessions, owners_all)
        except Exception as e:
            out["errors"]["*"] = e.__class__.__name__
    out["incomplete"] = out["incomplete"] or out["w1"]["capped"] is True or any(isinstance(v, dict) and v.get("capped") is True for v in out["w2"].values())
    key_ok = not keys_missing and not out["errors"].keys() & set(sessions)                # every audited session's own key loaded
    out["seal"] = {"enabled": S.seal_enabled(), "key_available": key_ok, "sealed_sessions": sealed,
                   "status": ("verified" if key_ok else "unverifiable") if (S.seal_enabled() or sealed) else "off"}
    out["w5"] = _w5(calls, transcript)
    out["formulas"] = W_FORMULAS
    if transcript:
        try:
            ids = _agent_launches(transcript)
            by_type = {}
            for t in ids.values():
                by_type[t or "unknown"] = by_type.get(t or "unknown", 0) + 1
            out["launches"] = {"transcript_unique": len(ids), "by_type": by_type}
        except (OSError, ValueError) as e:
            out["launches"] = {"not_auditable": "transcript unreadable: " + e.__class__.__name__}
    out["problems"] = len(set(out["chain"]) | set(out["seals"]))
    return out


def _lines(path):
    """The non-empty lines of the kill-switch file; [] only when it is absent. A FIFO, device or oversized file raises
    `OSError` (the CLI reports it and writes nothing): it is never read as empty and then rewritten (R3-X-2)."""
    try:
        return [ln.strip() for ln in IO.read_text(path, 16 * 1024 * 1024).splitlines() if ln.strip()]
    except FileNotFoundError:
        return []


def _opt(argv, name, default=None):
    i = argv.index(name) + 1 if name in argv else 0
    return argv[i] if 0 < i < len(argv) else default                 # a trailing flag with no value is the default, never an IndexError


def _flag_minutes(argv):
    """`--minutes N` (or `--minutes=N`) of the `flag` form as an int; absent is 60. A value that is no whole number, or outside
    1..240 (the funnel's and the headless guard's one window), is a ValueError and nothing is written."""
    raw = None
    for i, a in enumerate(argv):
        if a == "--minutes":
            raw = argv[i + 1] if i + 1 < len(argv) else ""
        elif a.startswith("--minutes="):
            raw = a.partition("=")[2]
    if raw is None:
        return 60
    try:
        n = int(raw)
    except ValueError:
        n = 0
    if not 1 <= n <= 240:
        raise ValueError("--minutes must be 1..240 (one window is at most 240 minutes)\n"
                         "NEXT: call flag again with --minutes set to a whole number from 1 to 240 (or leave it out for 60), "
                         "and flag again when the window ends.")
    return n


class _Trace(F.Fold):
    """A fold that notes every state change of one claim as `(time, state, cause, round)` (`_set` is the one place a state changes)."""

    def __init__(self, claim_id):
        super().__init__()
        self.want, self.trail = claim_id, []

    def _set(self, c, state, cause="", ts=None):
        super()._set(c, state, cause, ts)
        if c.claim_id == self.want:
            self.trail.append((c.last_ts, state, cause, c.round))


def _sessions(root, only=None):
    d = L.ledger_dir(root)
    names = sorted(f[:-6] for f in os.listdir(d) if f.endswith(".jsonl") and f != "gaps.jsonl") if os.path.isdir(d) else []
    return [s for s in names if s == only] if only else names


def _utc(ts):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def states(root, only_session=None, now=None):
    """Lines `claim_id state cause round session downstream owner label`, one per claim, sessions in name order, claims in declaration
    order (R1-rework-11: a reader of an `agent_write_attempt` row can tell the claim, its downstream agent and whose it is). `-` for an
    empty cause, no downstream agent, no owner or no label; the label is last, whitespace-collapsed, and may hold spaces."""
    now = time.time() if now is None else now
    out = []
    for s in _sessions(root, only_session):
        for cid, c in F.fold(L.read_rows(root, s)[0], now).claims.items():
            label = " ".join(c.label.split()) if isinstance(c.label, str) and c.label.strip() else "-"
            out.append(f"{cid} {c.state} {c.cause or '-'} {c.round} {s} {c.downstream or '-'} {c.owner or '-'} {label}")
    return out


def _normalize_task_rel(root, task):
    """Normalize `<task>` (slug, `tasks/<name>`, `.laiath/tasks/<name>`, or abs path under `root`) to a repo-relative path when possible."""
    t = (task or "").strip().rstrip("/")
    if not t:
        return ""
    if os.path.isabs(t):
        try:
            rel = os.path.relpath(os.path.realpath(t), os.path.realpath(root))
            if not rel.startswith("..") and rel != ".":
                return rel.replace(os.sep, "/")
        except ValueError:
            pass
        return t
    if t.startswith("tasks/"):
        return ".laiath/" + t
    if "/" not in t and "\\" not in t and not t.startswith(".laiath"):
        return ".laiath/tasks/" + t
    return t


def _task_claim_files(root, task, which="own"):
    """Discover `<task>/claims/*.yaml` (`which='own'`) or `claims/plan-*.yaml` (`which='null'`) via `REG.task_claim_files` when available."""
    t = (task or "").strip().rstrip("/")
    if not t:
        return []
    rel = _normalize_task_rel(root, t)
    if hasattr(REG, "task_claim_files"):
        out, seen = [], set()
        for cand in dict.fromkeys(x for x in (rel, t) if x):
            for p in REG.task_claim_files(root, cand, which=which) or ():
                item = p[0] if isinstance(p, tuple) else p
                full = item if os.path.isabs(item) else os.path.join(root, item)
                if os.path.isfile(full):
                    rp = os.path.realpath(full)
                    if rp not in seen:
                        seen.add(rp)
                        out.append(full)
            if out:
                return out
    cands = [t] if os.path.isabs(t) else list(dict.fromkeys(
        x for x in (rel, t, os.path.join(".laiath", t), os.path.join(".laiath", "tasks", t)) if x
    ))
    seen, out = set(), []
    for base in cands:
        cdir = os.path.join(base, "claims") if os.path.isabs(base) else os.path.join(root, base, "claims")
        if not os.path.isdir(cdir):
            continue
        for fn in sorted(os.listdir(cdir)):
            if not fn.endswith(".yaml"):
                continue
            if which == "null" and not fn.startswith("plan-"):
                continue
            full = os.path.join(cdir, fn)
            if os.path.isfile(full):
                rp = os.path.realpath(full)
                if rp not in seen:
                    seen.add(rp)
                    out.append(full)
        if out:
            return out
    return out


def _read_claim_texts(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
    except (OSError, UnicodeError):
        return []
    texts, _unreadable = SG._parse_claim_lines(lines)
    return texts


def standing(root, typ, task=None, only_session=None, now=None):
    """R1-rework-5 (CL-8): lines `claim_id session`, the claims that stand for a dispatch to `typ`: the set the step gate computes
    (`PG.pass_ids_for`: PASS, not superseded, `downstream` equal to `typ`), the one owner of the rule. With `task` (a task dir) only the claims
    whose text is in that task's `claims/*.yaml`, as the gate narrows it for a task that has one."""
    now = time.time() if now is None else now
    own = set()
    if task:
        for fp in _task_claim_files(root, task, which="own"):
            own.update(S.norm_text(t) for t in _read_claim_texts(fp))
    out = []
    for s in _sessions(root, only_session):
        fold = F.fold(L.read_rows(root, s)[0], now)
        for cid in PG.pass_ids_for(fold, typ, limit=len(fold.claims) + 1):
            if task and not any(x in own for x in SG._claim_texts_of(fold.claims[cid], fold.claims)):
                continue
            out.append(f"{cid} {s}")
    return out


def _resolve_ids_file(root, task, file_filter):
    """Resolve `--file F` under the repo, `<task>/`, or `<task>/claims/`; raises ValueError if missing."""
    if os.path.isfile(file_filter):
        return file_filter
    cands = [os.path.join(root, file_filter)]
    t = (task or "").strip().rstrip("/")
    rel = _normalize_task_rel(root, t)
    for base in dict.fromkeys(x for x in (t, rel, os.path.join(".laiath", t), os.path.join(".laiath", "tasks", t)) if x):
        root_base = base if os.path.isabs(base) else os.path.join(root, base)
        cands.append(os.path.join(root_base, file_filter))
        cands.append(os.path.join(root_base, "claims", file_filter))
    for c in cands:
        if os.path.isfile(c):
            return c
    raise ValueError(f"file not found: {file_filter}")


def _yaml_cids_and_texts(path):
    """`(cids, texts)` from a claim YAML file."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()
    except (OSError, UnicodeError):
        return set(), set()
    cids, texts = set(), set()
    entries, _probs, _saw = _parse_full_yaml_entries(raw)
    for e in entries:
        cid = e.get("claim_id")
        if isinstance(cid, str) and cid.strip():
            cids.add(cid.strip())
        if isinstance(e.get("claim"), str) and S.norm_text(e["claim"]):
            texts.add(S.norm_text(e["claim"]))
    parsed_texts, _unreadable = SG._parse_claim_lines(raw.splitlines())
    for t in parsed_texts:
        texts.add(S.norm_text(t))
    return cids, texts


def ids(root, task, file_filter=None, prompt=False, only_session=None, now=None):
    """Lines `label -> cid (session)` for `<task>` (`claims/*.yaml` and matching ledger rows); with `prompt=True`,
    appends id-only dispatch prompts built with `G.dispatch_prompt`, split into batches of `batch_cap` ids per session."""
    now = time.time() if now is None else now
    norm_task = _normalize_task_rel(root, task)
    if file_filter is not None:
        files = [_resolve_ids_file(root, task, file_filter)]
    else:
        files = _task_claim_files(root, task, which="own")
    file_cids, file_texts = set(), set()
    for fp in files:
        cs, ts = _yaml_cids_and_texts(fp)
        file_cids |= cs
        file_texts |= ts
    out, batches = [], []
    cap = S.const("batch_cap")
    for s in _sessions(root, only_session):
        fold = F.fold(L.read_rows(root, s)[0], now)
        matched_cids = []
        for cid, c in fold.claims.items():
            c_task = getattr(c, "task", None)
            if isinstance(c_task, str) and c_task and c_task != norm_task:
                continue
            if file_filter is not None:
                in_scope = cid in file_cids or any(t in file_texts for t in SG._claim_texts_of(c, fold.claims))
            else:
                task_match = isinstance(c_task, str) and bool(c_task) and c_task == norm_task
                file_match = cid in file_cids or any(t in file_texts for t in SG._claim_texts_of(c, fold.claims))
                in_scope = task_match or file_match
            if not in_scope:
                continue
            lbl = " ".join(c.label.split()) if isinstance(c.label, str) and c.label.strip() else "-"
            out.append(f"{lbl} -> {cid} ({s})")
            matched_cids.append(cid)
        if prompt and matched_cids:
            for i in range(0, len(matched_cids), cap):
                batches.append(G.dispatch_prompt(fold, matched_cids[i:i + cap], session=s))
    if prompt and batches:
        out.append("")
        out.append("\n\n".join(batches))
    return out


def _hold_lines(c):
    """The dispatch holds of one folded claim, one line each: an open hold names the time it ends by (`hold_until`: its opening plus
    `T3_hold_step_s`, the latest end of a hold; a claim that closes first releases it earlier), an ended one its state and cause."""
    out = []
    for typ, h in sorted(c.step.items()):
        eff = F.Fold.step_effective(c, typ)
        if eff == "open":
            out.append(f"  hold {typ} open opened {_utc(h['opened'])} hold_until {_utc(h['opened'] + S.const('T3_hold_step_s'))}"
                       + (" (irreversible claim: after that the dispatch stays denied until the claim closes)" if c.irrev else ""))
        else:
            out.append(f"  hold {typ} {eff} cause {h.get('cause') or '-'}")
    return ["step holds:"] + out if out else []


def _owner_transcript(session, aid):
    """The transcript of subagent `aid` of `session` under the Claude projects dir, else None (read-only lookup)."""
    import glob
    base = os.path.join(os.path.expanduser("~"), ".claude", "projects", "*", str(session), "subagents", "agent-%s.jsonl" % aid)
    hits = sorted(glob.glob(base))
    return hits[0] if hits else None


def _hold_state_line(c, session, now):
    """Render `hold: <agent id> live=<ids> bound_left=<s>` for a subagent owner (read-only, from `_subagent_live`); the handed-off
    label is appended when the claim was handed to main. Empty for main or an owner whose transcript cannot be found."""
    try:
        import _subagent_live as SL
        agent = str(c.owner or "").rsplit(":", 1)[-1]
        if not agent or agent == "main":
            return ""
        tp = _owner_transcript(session, agent)
        live, left = [], SL.t5()
        if tp:
            entries = []
            with open(tp, encoding="utf-8", errors="replace") as f:
                for ln in f:
                    try:
                        e = json.loads(ln)
                    except (ValueError, RecursionError):
                        continue
                    if isinstance(e, dict):
                        entries.append(e)
            sdir = SL.subagents_dir(tp)
            live = SL.live_children(entries, None, {}, sdir)
            left = SL.bound_left(SL.launch_ts(entries, live, loose=True) if live else None, now)
        line = f"hold: {agent} live={','.join(live) if live else '-'} bound_left={int(left)}"
        if c.state in ("AWAITING_MAIN", "ORPHANED"):
            line += f" handed={c.cause or c.state}"
        return line
    except Exception:
        return ""


def _split_flow_top(inner):
    """Split the body of a YAML flow list or mapping on top-level commas, respecting quotes and nested `[]`/`{}`."""
    parts, cur = [], []
    depth_sq = depth_cu = 0
    in_dq = in_sq = escaped = False
    for ch in inner:
        if in_dq:
            cur.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_dq = False
            continue
        if in_sq:
            cur.append(ch)
            if ch == "'":
                in_sq = False
            continue
        if ch == '"':
            in_dq = True
        elif ch == "'":
            in_sq = True
        elif ch == "[":
            depth_sq += 1
        elif ch == "]":
            depth_sq -= 1
            if depth_sq < 0:
                return None
        elif ch == "{":
            depth_cu += 1
        elif ch == "}":
            depth_cu -= 1
            if depth_cu < 0:
                return None
        elif ch == "," and depth_sq == 0 and depth_cu == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    if in_dq or in_sq or depth_sq != 0 or depth_cu != 0:
        return None
    tail = "".join(cur).strip()
    if tail or parts:
        parts.append(tail)
    return parts


def _find_flow_colon(item):
    """Index of the first top-level `:` in a flow mapping entry, or -1."""
    depth_sq = depth_cu = 0
    in_dq = in_sq = escaped = False
    for idx, ch in enumerate(item):
        if in_dq:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_dq = False
            continue
        if in_sq:
            if ch == "'":
                in_sq = False
            continue
        if ch == '"':
            in_dq = True
        elif ch == "'":
            in_sq = True
        elif ch == "[":
            depth_sq += 1
        elif ch == "]":
            depth_sq -= 1
        elif ch == "{":
            depth_cu += 1
        elif ch == "}":
            depth_cu -= 1
        elif ch == ":" and depth_sq == 0 and depth_cu == 0:
            return idx
    return -1


def _parse_flow_scalar(tok):
    if not tok:
        return None
    if tok[:1] == '"':
        try:
            v = json.loads(tok)
        except Exception:
            return None
        return v if isinstance(v, str) else None
    if tok[:1] == "'":
        return tok[1:-1].replace("''", "'") if len(tok) >= 2 and tok.endswith("'") else None
    return tok


def _parse_flow_json(val):
    """Parse a JSON or YAML flow list/mapping (`[docs/x.md]`, `{reason: x, addresses: [f1]}`), quoting bare flow scalars."""
    if not isinstance(val, str):
        return None
    s = val.strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        parts = _split_flow_top(inner)
        if parts is None:
            return None
        out = []
        for item in parts:
            if not item:
                return None
            if item[0] in "[{":
                sub = _parse_flow_json(item)
                if sub is None:
                    return None
                out.append(sub)
            else:
                sc = _parse_flow_scalar(item)
                if sc is None:
                    return None
                out.append(sc)
        return out
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        if not inner:
            return {}
        parts = _split_flow_top(inner)
        if parts is None:
            return None
        out = {}
        for item in parts:
            pos = _find_flow_colon(item)
            if pos <= 0:
                return None
            k_raw, v_raw = item[:pos].strip(), item[pos + 1:].strip()
            k = _parse_flow_scalar(k_raw)
            if not isinstance(k, str) or not k:
                return None
            if v_raw[:1] in "[{":
                v = _parse_flow_json(v_raw)
                if v is None:
                    return None
            elif v_raw.lower() in ("true", "false"):
                v = v_raw.lower() == "true"
            else:
                v = _parse_flow_scalar(v_raw)
                if v is None:
                    return None
            out[k] = v
        return out
    return None


# HOOK-CHANGE-TRIAGE 2026-11-29 funnel-refusal-construct-hint: claim_funnel.py the three "cannot be read" refusals of the full reader name the first unsupported construct and its file line, via the register helper;
# failure was "entry 1: the claim text cannot be read (no hint which construct failed)"; verdict: HOOK-WRONG; evidence: the refusal sites below call the register helper _construct_hint, the old text gave no hint; action: script fixed (text only, accepted and refused inputs unchanged)
def _parse_full_yaml_entries(text):
    """Parse full `claims/*.yaml` entries preserving raw `label` (no `claim-<k>` substitution) and nested/inline `amendment`."""
    lines = text.splitlines() if isinstance(text, str) else []
    blocks = REG.entry_blocks(lines)
    if not blocks:
        return [], ["claim file lists no claim"], False
    seq_indent = len(REG.YAML_SEQ.match(lines[blocks[0][0]]).group(1))
    entries, problems = [], []
    saw_schema_key = False
    for k, (a, b) in enumerate(blocks, 1):
        raw_block = lines[a:b]
        m_seq = REG.YAML_SEQ.match(raw_block[0])
        if not m_seq or len(m_seq.group(1)) != seq_indent:
            problems.append(f"entry {k}: inconsistent sequence indentation")
            continue
        head = REG.YAML_ITEM.match(raw_block[0])
        if not head:
            head_scan = [(a, m_seq.group(2))] + [(a + t, None) for t in range(1, b - a)]
            problems.append(f"entry {k}: the claim entry cannot be read" + REG._construct_hint(text, head_scan, "start the entry with a key, as '- label: <name>'"))
            continue
        base = len(head.group(1))
        block = [f"{' ' * head.start(2)}{head.group(2)}:{head.group(3)}"] + list(raw_block[1:])
        e, dup_keys, key_line, i = {}, [], {}, 0
        while i < len(block):
            m = REG.YAML_KEY.match(block[i])
            if not m or len(m.group(1)) <= base:
                i += 1
                continue
            indent, key, val = len(m.group(1)), m.group(2), m.group(3).strip()
            if indent == head.start(2):
                key_line.setdefault(key, i)
            i += 1
            if key not in ("claim", "label"):
                saw_schema_key = True
            if key in e:
                dup_keys.append(key)
            if key == "claim":
                e[key] = REG.scalar(val)
            elif key == "evidence" and not val:
                items = []
                while i < len(block) and (
                    not block[i].strip() or block[i].lstrip().startswith("#") or block[i].lstrip().startswith("-")
                ):
                    s_ln = block[i].lstrip()
                    if s_ln.startswith("-"):
                        items.append(REG.scalar(s_ln[1:]))
                    i += 1
                e[key] = items if all(isinstance(x, str) for x in items) else None
            elif key == "evidence" and val.startswith("["):
                parsed_ev = _parse_flow_json(val)
                e[key] = parsed_ev if isinstance(parsed_ev, list) and all(isinstance(x, str) for x in parsed_ev) else None
            elif key == "evidence":
                e[key] = None
            elif key == "amendment":
                if val.startswith("{"):
                    parsed_am = _parse_flow_json(val)
                    e[key] = parsed_am if isinstance(parsed_am, dict) else val
                elif not val:
                    am = {}
                    while i < len(block):
                        if not block[i].strip() or block[i].lstrip().startswith("#"):
                            i += 1
                            continue
                        m2 = REG.YAML_KEY.match(block[i])
                        if not m2 or len(m2.group(1)) <= indent:
                            break
                        sub_indent, subkey, subval = len(m2.group(1)), m2.group(2), m2.group(3).strip()
                        i += 1
                        if subkey == "addresses" and not subval:
                            addrs = []
                            while i < len(block) and (
                                not block[i].strip()
                                or block[i].lstrip().startswith("#")
                                or (len(block[i]) - len(block[i].lstrip()) >= sub_indent and block[i].lstrip().startswith("-"))
                            ):
                                s_sub = block[i].lstrip()
                                if s_sub.startswith("-"):
                                    addrs.append(REG.scalar(s_sub[1:]))
                                i += 1
                            am[subkey] = addrs if all(isinstance(x, str) for x in addrs) else None
                        elif subkey == "addresses" and subval.startswith("["):
                            parsed_ad = _parse_flow_json(subval)
                            am[subkey] = parsed_ad if isinstance(parsed_ad, list) else subval
                        elif subval.lower() in ("true", "false"):
                            am[subkey] = subval.lower() == "true"
                        else:
                            am[subkey] = REG.scalar(subval)
                    e[key] = am
                else:
                    e[key] = val
            elif val.lower() in ("true", "false"):
                e[key] = val.lower() == "true"
            else:
                e[key] = REG.scalar(val)
        if dup_keys:
            problems.append(f"entry {k}: duplicate key {', '.join(dup_keys)}")
            continue
        if "claim" not in e or not isinstance(e["claim"], str):
            hint = REG._construct_hint(text, REG._key_scan(block, a, key_line["claim"], head.start(2)), "write the claim on one line, as 'claim: \"<text>\"'") if "claim" in key_line else ""
            problems.append(f"entry {k}: the claim text cannot be read" + hint)
            continue
        if "evidence" in e and e["evidence"] is None:
            hint = REG._construct_hint(text, REG._key_scan(block, a, key_line["evidence"], head.start(2)), "'evidence:' then one indented '- \"<path>\"' line per item") if "evidence" in key_line else ""
            problems.append(f"entry {k}: the evidence list cannot be read" + hint)
            continue
        entries.append(e)
    return entries, problems, saw_schema_key


def _ledger_folds_by_claim(root, now=None):
    """Map `claim_id -> list[(session, fold, target)]` across all session ledgers in `root` for stamped-YAML normalization."""
    now = time.time() if now is None else now
    found = {}
    for s in _sessions(root):
        try:
            fold = F.fold(L.read_rows(root, s)[0], now)
        except Exception:
            continue
        for cid, c in fold.claims.items():
            found.setdefault(cid, []).append((s, fold, c))
    return found


def check_yaml(path, root=ROOT, strict=False):
    """`(problems, lines)` for a claim YAML file or directory: the claim entries read with `_claim_step._parse_claim_lines`,
    plus full schema, amendment, and batch validation when registration/schema fields are present (or `strict=True`)."""
    if os.path.isdir(path):
        cdir = os.path.join(path, "claims") if os.path.isdir(os.path.join(path, "claims")) else path
        files = [os.path.join(cdir, fn) for fn in sorted(os.listdir(cdir))
                 if fn.endswith(".yaml") and os.path.isfile(os.path.join(cdir, fn))]
        if not files:
            return 1, [f"{path}: no *.yaml claim files found"]
        total, lines_out = 0, []
        for fp in files:
            p, lns = check_yaml(fp, root=root, strict=strict)
            total += p
            lines_out.append(f"== {fp} ==")
            lines_out.extend(lns)
        return total, lines_out
    with open(path, "r", encoding="utf-8") as f:
        raw_text = f.read()
    lines = raw_text.splitlines()
    bad = []
    texts, _unreadable = SG._parse_claim_lines(lines, bad)
    out = [f"line {n}: the claim entry cannot be read (an alias, a tag, a flow value, an unclosed quote, an unknown escape or an empty value)" for n in bad]
    schema_errs = []
    if not texts and not bad:
        out.append("the file holds no claim entry (a claim is a line `- claim: <text>`)")
    elif texts and not bad:
        entries, parse_errs, saw_schema_key = _parse_full_yaml_entries(raw_text)
        has_schema_keys = strict or saw_schema_key
        if has_schema_keys:
            schema_errs.extend(parse_errs)
            if not parse_errs and len(entries) != len(texts):
                schema_errs.append(f"entry count mismatch ({len(entries)} YAML batch item(s) vs {len(texts)} claim line(s))")
            known = _ledger_folds_by_claim(root) if any(isinstance(e.get("claim_id"), str) for e in entries) else {}
            norm_entries = []
            for k, e in enumerate(entries, 1):
                cid = e.get("claim_id").strip() if isinstance(e.get("claim_id"), str) else None
                matched_fold = None
                matched_target = None
                e_val = e
                if cid and cid in known:
                    for _s, fld, tgt in known[cid]:
                        cand = G._normalize_stamped_entry(e, fld)
                        if cand is not e or not any(x in e for x in ("supersedes", "ext_ref", "reason_pass_wrong")):
                            matched_fold, matched_target, e_val = fld, tgt, cand
                            break
                norm_entries.append(e_val)
                for p in S.validate_claim(e_val, root=root):
                    schema_errs.append(f"entry {k}: {p}")
                if matched_fold is not None and matched_target is not None:
                    d = matched_fold.dossier(matched_target.claim_id)
                    cur = S.current_from_dossier(d)
                    cls = S.classify_redeclaration(e_val, cur)
                    if cls != "same" or "amendment" in e_val:
                        for p in S.validate_amendment(e_val, cur) + (S.validate_addresses(e_val, d) if cls == "amend" else []):
                            schema_errs.append(f"entry {k}: {p}")
                elif "claim_id" in e_val or "amendment" in e_val:
                    for p in S.validate_amendment(e_val, {}, _only_reason=True):
                        schema_errs.append(f"entry {k}: {p}")
            if not schema_errs:
                for p in S.batch_problems(norm_entries):
                    schema_errs.append(f"batch: {p}")
            out.extend(schema_errs)
    out.append(f"{len(texts)} claim(s) read, {len(bad)} unreadable")
    return len(bad) + len(schema_errs) + (0 if texts or bad else 1), out


def _c9_cap():
    return S.schema()["constants"].get("C9_rounds_lifetime", 24)


def owners(root, only_session=None, now=None):
    """Per-session owner debt (`<n>/C4`), lifetime (`<n>/C9`), `audit_owner`, and round-budget rows."""
    now = time.time() if now is None else now
    cap = S.const("C4_rounds_per_owner")
    c9 = _c9_cap()
    rows = []
    for s in _sessions(root, only_session):
        raw_rows = L.read_rows(root, s)[0]
        fold = F.fold(raw_rows, now)
        c2_rows = _bypass_rows(raw_rows, flag_invalid=False)
        debt_map = getattr(fold, "debt", None)
        life_map = getattr(fold, "lifetime", None)
        seen_owners = set(fold.rounds_by_owner) | {c.owner for c in fold.claims.values() if c.owner}
        seen_owners |= {getattr(c, "audit_owner", None) for c in fold.claims.values() if getattr(c, "audit_owner", None)}
        seen_owners |= {r.get("owner") for r in c2_rows if isinstance(r.get("owner"), str) and r.get("owner")}
        if isinstance(debt_map, dict):
            seen_owners |= {k[0] for k in debt_map if isinstance(k, tuple) and len(k) == 2}
        if isinstance(life_map, dict):
            seen_owners |= {k[0] for k in life_map if isinstance(k, tuple) and len(k) == 2}
        for ow in sorted(seen_owners):
            own_claims = [c for c in fold.claims.values() if c.owner == ow]
            n_pass = sum(1 for c in own_claims if c.state == "PASS")
            n_open = sum(1 for c in own_claims if c.state not in F.CLOSED)
            if isinstance(debt_map, dict):
                debt_by_task = {(t or "-"): n for (o, t), n in debt_map.items() if o == ow}
            else:
                debt_by_task = {"-": fold.rounds_by_owner.get(ow, 0)}
            if isinstance(life_map, dict):
                life_by_task = {(t or "-"): n for (o, t), n in life_map.items() if o == ow}
                life_total = sum(life_by_task.values())
            else:
                life_by_task = {}
                life_total = 0
            audit_owners = sorted({getattr(c, "audit_owner", None) or c.owner for c in own_claims if (getattr(c, "audit_owner", None) or c.owner)})
            ow_c2 = [r for r in c2_rows if r.get("owner") == ow]
            c2_kinds = sorted({r["data"]["kind"] for r in ow_c2 if isinstance(r["data"].get("kind"), str) and r["data"]["kind"]})
            rows.append({
                "session": s,
                "owner": ow,
                "rounds_used": fold.rounds_by_owner.get(ow, 0),
                "rounds_cap": cap,
                "claims_total": len(own_claims),
                "claims_pass": n_pass,
                "claims_open": n_open,
                "audit_owner": audit_owners or [ow],
                "debt": debt_by_task,
                "lifetime": life_total,
                "lifetime_cap": c9,
                "lifetime_by_task": life_by_task,
                "c2_bypasses": len(ow_c2),
                "c2_bypass_kinds": c2_kinds,
            })
    return rows


def rounds(root, task, only_session=None, now=None):
    """Audit rounds opened for the claims of `<task>`: rows `{session, owner, claims, rounds, by_state}` per (session, owner)
    and a totals row. `rounds` is the C9 lifetime count of the fold (`fold.lifetime[(owner, task)]`, never released on a PASS),
    so a closed claim still counts; `claims` and `by_state` count each claim of the task once."""
    now = time.time() if now is None else now
    want = _normalize_task_rel(root, task)
    per, tot = {}, {"claims": 0, "rounds": 0, "by_state": {}}

    def slot(s, o):
        return per.setdefault((s, o or "-"), {"claims": 0, "rounds": 0, "by_state": {}})

    for s in _sessions(root, only_session):
        fold = F.fold(L.read_rows(root, s)[0], now)
        for c in fold.claims.values():
            if c.task and _normalize_task_rel(root, c.task) == want:
                for d in (slot(s, c.owner), tot):
                    d["claims"] += 1
                    d["by_state"][c.state] = d["by_state"].get(c.state, 0) + 1
        for (o, t), n in fold.lifetime.items():
            if t and _normalize_task_rel(root, t) == want:
                slot(s, o)["rounds"] += n
                tot["rounds"] += n
    rows = [{"session": s, "owner": o, **d} for (s, o), d in sorted(per.items())]
    return {"task": want, "rows": rows, "total": tot}


USAGE = """claim_funnel.py: read-only views of the claim ledgers, and the promotion metrics.

usage:
  claim_funnel.py states [--session <id>] [--root R]       one line per claim: id, state, cause, round, session, downstream, owner, label
  claim_funnel.py owners [--session <id>] [--root R] [--json]
                                                           per-owner debt (<n>/C4), lifetime (<n>/C9), audit_owner, and claim counts
  claim_funnel.py rounds <task> [--session <id>] [--root R] [--json]
                                                           audit rounds charged for the claims of one task, per session and owner, and the total
  claim_funnel.py status <claim id> [--session <id>] [--root R]
                                                           state, cause, audit_owner, debt, lifetime, seats of each round, dispatch holds
                                                           with hold_until, and state history of one claim
  claim_funnel.py standing <agent type> [--task <dir>] [--session <id>] [--root R]
                                                           the claim ids that stand for a dispatch to that type, one line
                                                           `claim_id session` each: the set the step gate uses (PASS, not
                                                           superseded, downstream_agent equal to the type); --task: only the
                                                           claims of that task's claims/*.yaml; list them in a brief's ## Claims
  claim_funnel.py ids <task> [--file F] [--prompt] [--session <id>] [--root R]
                                                           list `label -> claim_id (session)` for a task (claims/*.yaml); --file
                                                           filters to one file; --prompt prints id-only dispatch prompt(s) per batch_cap
  claim_funnel.py check-yaml <dir|file> [--root R] [--strict]
                                                           read a claim YAML file or directory and validate registration schema,
                                                           closed enums, raw labels, and amendment.reason (exit 1 on any problem)
  claim_funnel.py [report] [--session <id>] [--slice S1] [--root R]
                                                           the promotion metrics as one JSON object (also the default with no command)
  claim_funnel.py flag <slice or *> [--minutes N] [--reason R] | flag off [<slice>]
  claim_funnel.py mode [off|full|unset] [--root R]         claim-audit mode: no argument prints {"mode","source"}; off/full write .laiath/.claim-audit-mode, unset removes it (user-only)
  claim_funnel.py replay <corpus dir>
  claim_funnel.py replay --rewrite <corpus dir> [--out <dir> | --in-place] [--explain]
                                                           re-run every entry and write it with its expect fields set to the
                                                           produced decision into a copy (default <corpus dir>-rewritten; the
                                                           corpus only with --in-place); --explain prints one line per changed
                                                           field: <entry> <field>: <old> -> <new>; exit 1 when an entry cannot be
                                                           run or still mismatches after the rewrite
  claim_funnel.py replay --derive <sibling entry> --payload <payload.json> --out <new entry> [--explain]
                                                           a new entry: the sibling with the payload replaced and expect set to the
                                                           decision produced for it (never overwrites); --explain prints the
                                                           sibling's values against the new ones
  claim_funnel.py handback-annotations <events.ndjson|dir|session id> [--root R]
                                                           counts of the claim.handback_annotated rows of a telemetry events file:
                                                           {rows, by_event, owner_found_true, state_counts_nonempty, subagent_handback_rows,
                                                           newest}; subagent_handback_rows counts rows whose tool_name is SubagentHandback,
                                                           expected 0 today (the hook writes Agent PostToolUse rows only); exit 2 on a missing file
  claim_funnel.py supplement-check --session <id> [--subagents-dir D]
  claim_funnel.py integrity [--session <id>] --transcript <main.jsonl> [--subagents-dir D] [--root R]
                                                           hash-chain, seal, W1/W2/W5/W22 audit (requires --transcript <main.jsonl>
                                                           for complete W5 check; omitting --transcript exits 3)
  claim_funnel.py --help | -h | help                       this text

exit codes: 0 done, 1 a problem found (check-yaml, replay, integrity, supplement-check), 2 usage error or not found, 3 audit error."""


_SESSION_ENV = ("CLAUDE_SESSION_ID", "CLAUDE_CODE_SESSION_ID", "SESSION_ID", "LAIATH_SESSION_ID")


def _current_session():
    """The session id of this process from the environment, only when the variables name exactly one (decide.py's rule), else None."""
    sid = L.payload_sid(None)                            # same sources as `_task_pointer.session_id` (payload, then its env keys)
    if sid and L.session_ok(sid):
        return sid
    ids = {v for v in (os.environ.get(k) for k in _SESSION_ENV) if v and L.session_ok(v)}   # plus `SESSION_ID`
    return next(iter(ids)) if len(ids) == 1 else None


def status(root, claim_id, only_session=None, now=None):
    """Lines of the status view of `claim_id` (empty when no session holds it). Claim ids are per session, so an id can collide:
    with `only_session` that session alone; without it, when several sessions hold the id, the current session's block (if the
    environment names it) or every block, and a NOTE line naming the sessions."""
    if only_session:
        return _status_lines(root, claim_id, only_session, now)
    blocks = {}
    for s in _sessions(root):
        lines = _status_lines(root, claim_id, s, now)
        if lines:
            blocks[s] = lines
    cur = _current_session()
    if len(blocks) < 2:
        out = [x for b in blocks.values() for x in b]
        if len(blocks) == 1 and cur and cur not in blocks:
            out.append(f"NOTE: claim {claim_id} is held by session {next(iter(blocks))}, not by the environment session ({cur}); pass --session <id> to pick one")
        return out
    if cur in blocks:
        others = ", ".join(x for x in blocks if x != cur)
        return blocks[cur] + [f"NOTE: claim {claim_id} is also held by other session(s) ({others}); pass --session <id> to see one"]
    note = f"NOTE: claim {claim_id} is held by {len(blocks)} sessions ({', '.join(blocks)}); the environment names none of them; pass --session <id> to pick one"
    return [note] + [x for b in blocks.values() for x in b]


def _status_lines(root, claim_id, only_session=None, now=None):
    """Lines of the status view of `claim_id` in each session that holds it (empty when none does)."""
    now = time.time() if now is None else now
    out = []
    c4 = S.const("C4_rounds_per_owner")
    c9 = _c9_cap()
    for s in _sessions(root, only_session):
        rows = L.read_rows(root, s)[0]
        fold = _Trace(claim_id)
        for r in rows:
            fold.apply(r)
        fold.expire(now)
        c = fold.claims.get(claim_id)
        if c is None:
            continue
        d = fold.dossier(claim_id)
        cur = d["revisions"][-1]
        audit_owner = getattr(c, "audit_owner", None) or c.owner
        task_val = getattr(c, "task", None)
        task_key = task_val or ""
        task_lbl = task_val if task_val else "-"
        debt_map = getattr(fold, "debt", None)
        debt_n = debt_map.get((audit_owner, task_key), 0) if isinstance(debt_map, dict) else fold.rounds_by_owner.get(audit_owner, 0)
        life_map = getattr(fold, "lifetime", None)
        life_n = life_map.get((c.owner, task_key), 0) if isinstance(life_map, dict) else 0
        out += [f"claim {claim_id} session {s}", f"state {c.state}", f"cause {c.cause or '-'}", f"round {c.round}",
                f"kind {c.claim_kind or '-'}", f"downstream {c.downstream or '-'}",
                f"owner {c.owner or '-'}", f"audit_owner {audit_owner or '-'}",
                f"debt {audit_owner or '-'} {task_lbl} {debt_n}/{c4}",
                f"lifetime {life_n}/{c9}"]
        sup_printed = False
        if len(d["revisions"]) > 1 and d["revisions"][0].get("reason") and not d["revisions"][0].get("amendment"):
            out.append("supersedes reason: " + " ".join(str(d["revisions"][0]["reason"]).split()))
            sup_printed = True
        if cur.get("reason"):
            lbl = "supersedes reason: " if (c.revision == 1 and not cur.get("amendment")) else "amendment reason: "
            if not (sup_printed and lbl == "supersedes reason: "):
                out.append(lbl + " ".join(str(cur["reason"]).split()))
        addrs = [str(a) for a in S.as_list((cur.get("amendment") or {}).get("addresses") if isinstance(cur.get("amendment"), dict) else None) if str(a).strip()]
        if addrs:
            out.append("amendment addresses: " + ", ".join(" ".join(x.split()) for x in addrs))
        stored_eh = cur.get("evidence_hash") if isinstance(cur.get("evidence_hash"), dict) else {}
        if stored_eh:
            live_eh = S.evidence_hashes(cur.get("evidence") or [], root)
            drifted = [p for p in sorted(set(stored_eh) | set(live_eh)) if live_eh.get(p) != stored_eh.get(p)]
            out.append(f"evidence_drift: drifted ({', '.join(drifted)})" if drifted else "evidence_drift: clean")
        else:
            out.append("evidence_drift: clean")
        out.append("seats:")
        for rnd in sorted({k[0] for k in c.seats}):
            out.append(f"  round {rnd}: " + " ".join(f"{k[1]}={v}" for k, v in c.seats.items() if k[0] == rnd))
        if c.state == "PENDING" and c.round:
            answered = sum(1 for k in c.seats if k[0] == c.round)
            out.append("amend: a PENDING claim's amendment is refused amend_pending; amend a REGISTERED or decided claim only"
                       f" (open round {c.round}, {answered} answer(s) in; amendments used {c.amends} of {S.const('C7_amend_cap')})")
        out += _hold_lines(c)
        hl = _hold_state_line(c, s, now)
        if hl:
            out.append(hl)
        if c.state == "REGISTERED":
            out.append("next: dispatch it by id (the registration's dispatch prompt), or amend it")
        opts = fold.decision_options(c)
        if opts:                                            # RC-S2: the options the main fold accepts in this state, nothing else
            out.append("options: " + ", ".join(opts))
        out.append("history:")
        out.append(f"  {_utc(c.declared_at)} REGISTERED cause=- round=0")
        out += [f"  {_utc(t)} {st} cause={ca or '-'} round={rd}" for t, st, ca, rd in fold.trail]
        fi_rows = _bypass_rows(rows, flag_invalid=True)
        if fi_rows:
            last_val = str((fi_rows[-1].get("data") or {}).get("value") or "-")
            out.append(f"flag_invalid: {len(fi_rows)} invalid kill-switch entry(s) ignored (last={last_val})")
    return out


# HOOK-CHANGE-TRIAGE 2026-11-29 handback-annotations-view: claim_funnel.py gains the read-only `handback-annotations` view of the claim.handback_annotated telemetry rows;
# failure was "none (new coverage)"; verdict: ADDED; evidence: claim-handback-ledger.py:155-170 (_emit_event row fields); action: subcommand and test added, hook unchanged.
def handback_annotations(arg, root):
    """The counts of the `claim.handback_annotated` rows of one telemetry events file. `arg` is an events file, a directory holding
    `events.ndjson`, or a session id (then `<root>/.laiath/telemetry/events.ndjson`, that session's rows only). A line that is not a JSON
    object is skipped. Raises OSError when the file is missing or unreadable."""
    session = None
    if os.path.isdir(arg):
        path = os.path.join(arg, "events.ndjson")
    elif os.path.isfile(arg) or os.sep in arg or "/" in arg or arg.endswith(".ndjson"):      # a path (a missing one is an OSError below)
        path = arg
    elif L.session_ok(arg):
        path, session = os.path.join(root, ".laiath", "telemetry", "events.ndjson"), arg
    else:
        raise OSError(f"no such events file: {arg}")
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except (ValueError, RecursionError):      # HOOK-CHANGE-TRIAGE 2026-11-29 jsonl-recursion-guard: HOOK-WRONG, test_every_jsonl_loop_catches_recursion_error; a too-deep line is skipped like a bad one
                continue
            if isinstance(r, dict) and r.get("event_name") == "claim.handback_annotated" and (session is None or r.get("session_id") == session):
                rows.append(r)
    by_event = {}
    for r in rows:
        k = str(r.get("event"))
        by_event[k] = by_event.get(k, 0) + 1
    return {
        "rows": len(rows),
        "by_event": by_event,
        "owner_found_true": sum(1 for r in rows if r.get("owner_found") is True),
        "state_counts_nonempty": sum(1 for r in rows if isinstance(r.get("state_counts"), dict) and r["state_counts"]),
        "subagent_handback_rows": sum(1 for r in rows if r.get("tool_name") == "SubagentHandback"),
        "newest": rows[-2:],
    }


def main(argv):
    if argv[:1] == ["help"] or any(a in ("--help", "-h") for a in argv):
        print(USAGE)
        return 0
    root = os.path.abspath(_opt(argv, "--root", ROOT))
    if argv[:1] == ["check-yaml"]:
        pos = [a for i, a in enumerate(argv[1:], 1) if not a.startswith("--") and argv[i - 1] != "--root"]
        if len(pos) != 1:
            print("claim_funnel check-yaml: usage: check-yaml <dir|file> [--root R] [--strict]", file=sys.stderr)
            return 2
        try:
            problems, lines = check_yaml(pos[0], root=root, strict=("--strict" in argv[1:]))
        except (OSError, UnicodeError) as e:
            print(f"claim_funnel check-yaml: {e}", file=sys.stderr)
            return 2
        print("\n".join(lines))
        return 1 if problems else 0
    if argv[:1] == ["owners"]:
        sess = _opt(argv, "--session")
        if sess and not L.session_ok(sess):
            print("claim_funnel owners: usage: owners [--session <id>] [--root R] [--json]", file=sys.stderr)
            return 2
        rows = owners(root, sess)
        if "--json" in argv[1:]:
            print(json.dumps(rows, indent=2, sort_keys=True))
        elif rows:
            out_lines = []
            for r in rows:
                ao = ",".join(r["audit_owner"]) if r["audit_owner"] else "-"
                debt_parts = ", ".join(
                    f"debt {r['owner']} {t} {n}/{r['rounds_cap']}" for t, n in sorted(r["debt"].items())
                ) or f"debt {r['owner']} - {r['rounds_used']}/{r['rounds_cap']}"
                line = (
                    f"{r['session']} {r['owner']} rounds={r['rounds_used']}/{r['rounds_cap']} "
                    f"claims={r['claims_total']} pass={r['claims_pass']} open={r['claims_open']} "
                    f"audit_owner={ao} {debt_parts} lifetime {r['lifetime']}/{r['lifetime_cap']}"
                )
                if r.get("c2_bypasses", 0) > 0:
                    kinds_s = ",".join(r.get("c2_bypass_kinds") or []) or "-"
                    line += f" c2_bypasses={r['c2_bypasses']}({kinds_s})"
                out_lines.append(line)
            print("\n".join(out_lines))
        return 0
    if argv[:1] == ["rounds"]:
        sess = _opt(argv, "--session")
        pos = [a for i, a in enumerate(argv[1:], 1) if not a.startswith("--") and argv[i - 1] not in ("--root", "--session")]
        if len(pos) != 1 or (sess and not L.session_ok(sess)):
            print("claim_funnel rounds: usage: rounds <task> [--session <id>] [--root R] [--json]", file=sys.stderr)
            return 2
        res = rounds(root, pos[0], sess)
        if "--json" in argv[1:]:
            print(json.dumps(res, indent=2, sort_keys=True))
        else:
            def _st(d):
                return ",".join(f"{k}={v}" for k, v in sorted(d["by_state"].items())) or "-"
            out_lines = [f"{r['session']} {r['owner']} claims={r['claims']} rounds={r['rounds']} {_st(r)}" for r in res["rows"]]
            t = res["total"]
            out_lines.append(f"total {res['task']} claims={t['claims']} rounds={t['rounds']} {_st(t)}")
            print("\n".join(out_lines))
        return 0
    if argv[:1] == ["ids"]:
        sess = _opt(argv, "--session")
        pos = [a for i, a in enumerate(argv[1:], 1) if not a.startswith("--") and argv[i - 1] not in ("--root", "--session", "--file")]
        if len(pos) != 1 or (sess and not L.session_ok(sess)):
            print("claim_funnel ids: usage: ids <task> [--file F] [--prompt] [--session <id>] [--root R]", file=sys.stderr)
            return 2
        try:
            lines = ids(root, pos[0], _opt(argv, "--file"), "--prompt" in argv[1:], sess)
        except (OSError, ValueError) as e:
            print(f"claim_funnel ids: {e}", file=sys.stderr)
            return 2
        if lines:
            print("\n".join(lines))
        return 0
    if argv[:1] == ["standing"]:
        sess = _opt(argv, "--session")
        pos = [a for i, a in enumerate(argv[1:], 1) if not a.startswith("--") and argv[i - 1] not in ("--root", "--session", "--task")]
        if len(pos) != 1 or (sess and not L.session_ok(sess)):
            print("claim_funnel standing: usage: standing <agent type> [--task <dir>] [--session <id>] [--root R]", file=sys.stderr)
            return 2
        lines = standing(root, pos[0], _opt(argv, "--task"), sess)
        if lines:
            print("\n".join(lines))
        return 0
    if argv[:1] == ["states"]:
        sess = _opt(argv, "--session")
        if sess and not L.session_ok(sess):
            print("claim_funnel states: usage: states [--session <id>] [--root R]", file=sys.stderr)
            return 2
        lines = states(root, sess)
        if lines:
            print("\n".join(lines))
        return 0
    if argv[:1] == ["status"]:
        sess = _opt(argv, "--session")
        pos = [a for i, a in enumerate(argv[1:], 1) if not a.startswith("--") and argv[i - 1] not in ("--root", "--session")]
        if len(pos) != 1 or (sess and not L.session_ok(sess)):
            print("claim_funnel status: usage: status <claim_id> [--session <id>] [--root R]", file=sys.stderr)
            return 2
        lines = status(root, pos[0], sess)
        if not lines:
            print(f"claim_funnel status: claim {pos[0]} not found", file=sys.stderr)
            return 2
        print("\n".join(lines))
        return 0
    if argv[:1] == ["flag"]:
        pos = [a for i, a in enumerate(argv[1:], 1) if not a.startswith("--") and argv[i - 1] not in ("--root", "--minutes", "--reason")]
        try:
            if pos[:1] == ["off"]:
                print(json.dumps({"left": flag_off(root, pos[1] if len(pos) > 1 else None)}))
            elif len(pos) == 1:
                # bound to the current session id when one is known; `--all-sessions` writes the checkout-wide (unbound) line
                bind = None if "--all-sessions" in argv else _current_session()
                print(json.dumps({"lines": flag(root, pos[0], _flag_minutes(argv), sid=bind)}))
            else:
                raise ValueError("usage: flag <slice or *> [--minutes N] [--reason R] | flag off [<slice>]")
        except (OSError, ValueError) as e:
            print(f"claim_funnel flag: {e}", file=sys.stderr)
            return 2
        return 0
    if argv[:1] == ["mode"]:
        pos = [a for i, a in enumerate(argv[1:], 1) if not a.startswith("--") and argv[i - 1] != "--root"]
        try:
            if len(pos) > 1 or (pos and pos[0] not in ("off", "full", "unset")):
                raise ValueError("usage: mode [off|full|unset]")
            if pos:
                mode_write(root, pos[0])
            m, s = L.claim_mode(root)
            print(json.dumps({"mode": m, "source": s}))
        except (OSError, ValueError) as e:
            print(f"claim_funnel mode: {e}", file=sys.stderr)
            return 2
        return 0
    if argv[:2] == ["replay", "--rewrite"]:
        explain, in_place = "--explain" in argv, "--in-place" in argv
        pos = [a for i, a in enumerate(argv[2:], 2) if not a.startswith("--") and argv[i - 1] not in ("--out", "--root")]
        if len(pos) != 1 or (in_place and _opt(argv, "--out")):
            print("claim_funnel replay: usage: replay --rewrite <corpus dir> [--out <dir> | --in-place] [--explain]", file=sys.stderr)
            return 2
        try:
            rep = rewrite(pos[0], _opt(argv, "--out"), in_place)
        except (OSError, ValueError) as e:
            print(f"claim_funnel replay: {e}", file=sys.stderr)
            return 2
        if explain and rep["explain"]:
            print("\n".join(rep["explain"]))
        print(json.dumps({k: v for k, v in rep.items() if k != "explain"}, indent=2, sort_keys=True))
        return 1 if rep["failed"] or rep["residual"] else 0
    if argv[:2] == ["replay", "--derive"]:
        sib, payload, out = _opt(argv, "--derive"), _opt(argv, "--payload"), _opt(argv, "--out")
        if not sib or sib.startswith("--") or not payload or not out:
            print("claim_funnel replay: usage: replay --derive <sibling entry> --payload <payload.json> --out <new entry> [--explain]", file=sys.stderr)
            return 2
        try:
            rep = derive(sib, payload, out)
        except (OSError, ValueError) as e:
            print(f"claim_funnel replay: {e}", file=sys.stderr)
            return 2
        if "--explain" in argv and rep["explain"]:
            print("\n".join(rep["explain"]))
        print(json.dumps({k: v for k, v in rep.items() if k != "explain"}, indent=2, sort_keys=True))
        return 1 if rep["problems"] else 0
    if argv[:1] == ["replay"]:
        if len(argv) < 2 or argv[1].startswith("--"):
            print("claim_funnel replay: usage: replay <corpus dir>", file=sys.stderr)
            return 2
        try:
            rep = replay(argv[1])
        except (OSError, ValueError) as e:
            print(f"claim_funnel replay: {e}", file=sys.stderr)
            return 2
        print(json.dumps(rep, indent=2, sort_keys=True))
        return 1 if rep["mismatches"] else 0
    if argv[:1] == ["handback-annotations"]:
        pos = [x for i, x in enumerate(argv[1:], 1) if not x.startswith("--") and argv[i - 1] != "--root"]
        if len(pos) != 1:
            print("claim_funnel handback-annotations: usage: handback-annotations <events.ndjson|dir|session id> [--root R]", file=sys.stderr)
            return 2
        try:
            res = handback_annotations(pos[0], root)
        except OSError as e:
            print(f"claim_funnel handback-annotations: {e}", file=sys.stderr)
            return 2
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    if argv[:1] == ["supplement-check"]:
        sess = _opt(argv, "--session")
        if not sess or not L.session_ok(sess):
            print("claim_funnel supplement-check: usage: supplement-check --session <id> [--root R] [--subagents-dir D]", file=sys.stderr)
            return 2
        try:
            res = supplement_check(root, sess, _opt(argv, "--subagents-dir"))
        except (OSError, ValueError) as e:
            print(f"claim_funnel supplement-check: {e}", file=sys.stderr)
            return 2
        print(json.dumps(res, indent=2, sort_keys=True))
        return 1 if res["mismatch"] or res["unverified"] or res["problems"] or res["listing_error"] else 0
    if argv[:1] == ["integrity"]:
        try:
            res = integrity(root, _opt(argv, "--session"), _opt(argv, "--transcript"), _opt(argv, "--subagents-dir"))
        except NoLedger as e:
            print(f"claim_funnel integrity: {e}", file=sys.stderr)
            return 2
        except Exception as e:                      # an audit error is not a chain or seal problem: its own exit code, no report
            print(f"claim_funnel integrity: audit error: {e.__class__.__name__}: {e}", file=sys.stderr)
            return 3
        print(json.dumps(res, indent=2, sort_keys=True))
        if res["problems"]:
            return 1                                # a chain or seal problem found (the report may also hold `errors` or be `incomplete`)
        return 3 if res["errors"] or res["incomplete"] else 0
    if argv[:1] == ["report"]:
        argv = argv[1:]
    try:
        print(json.dumps(compute(root, _opt(argv, "--session"), time.time(), _opt(argv, "--slice", "S1")), indent=2, sort_keys=True))
    except ValueError as e:
        print(f"claim_funnel report: {e}", file=sys.stderr)
        return 2
    return 0


def _bypass_rows(rows, flag_invalid=False):
    """Usable `bypass` ledger rows, selecting either `flag-invalid` or C2 bypass entries."""
    out = []
    for r in F.usable_rows(rows):
        if r.get("kind") != "bypass":
            continue
        d = r.get("data")
        if not isinstance(d, dict):
            continue
        if (d.get("kind") == "flag-invalid") == flag_invalid:
            out.append(r)
    return out


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
