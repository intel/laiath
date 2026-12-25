# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Decision function of `claim-main-stop` (claim-audit plan sections 3, 4.0, 4.1 and 8, slice S5).

`stop_decision(payload, rows, fold, now, ks=None, env=None, carrier=UNSET, reconcile=None, subagents_dir=None, root=None)` is the
decide function of `_claim_ledger.transact` for a Stop of the MAIN thread: pure apart from what the shell injects (`carrier`, the
text of the decision carrier, read before the lock; `reconcile`, the scan of the subagent transcripts), total over any payload and
any ledger, and the one function `claim_funnel.py replay` calls on a corpus entry of kind `stop`. The hook file `claim-main-stop.py`
is the thin shell (stdin, kill switch, the carrier read, `transact`, the one block JSON). It returns `(result, specs)`: `result` =
`{decision: none|flag_off|fail_open|allow|block, kind?, reason?, system?, carrier_unreadable}`, `specs` = the (kind, claim_id,
owner, data, at) rows of ONE append.

ONE STOP, in this order (the reference model `Model.main_stop` is the oracle, `test_claim_stop_differential.py` runs both):
  1. guards: not a dict, a non-blank `agent_id` (a subagent), no usable session id, a kill switch honoured for S5, a hash-chain break;
  2. the lazy rows that are due (library: orphaned, no_seat, T3 and close ends of step holds, T1 hand-offs and `discuss`);
  3. the records of the decision carrier, judged first and one by one (`_claim_ladder`) while some claim is not closed (a ledger
     with none reads no carrier, row A09); an accepted one writes `decision`
     (`hold_opened_step` and `research_row` for a hold-step) and `exec_block` (`exec_skipped` when headless), a refused one
     `ladder_rejected`; a record already read for its claim is skipped (idempotent re-read); a `fix-full` or `fix-staged` record may name
     a registered fix as `successor` (C round 2d): `Fold.successor_ok` judges it after the ladder (`successor_invalid`), the `decision`
     row carries it and the fold closes the decided claim CORRECTED (superseded); records are applied in order, so one successor per claim;
  4. every non-closed claim in creation order: its open dispatch-step HOLDs (one counted block each, a fresh one is not counted in
     the Stop that opened it; at C3 blocks the HOLD ends: `hold_expired` and `gate_released`, `step_dropped` for an irreversible
     claim), then, when no author hold is live, the hand-off rows (`closed_hook_rule`, `handed_to_main`) and the main-decision HOLD
     (`hold_opened_main`, `ladder_requested`, one `main_block` per Stop up to C3, then `discuss` c3 and the claim rests);
  4b. every `needs-main` hand-off of an author that could not register (R1-rework-1): while main has not registered a claim of
     the session under each name the hand-off lists, one counted `main_block` (target `register`, field `of` = the author) per
     Stop up to C3, then the hand-off rests (no row: the fold counts the blocks);
  5. a refused record that no hold covers spends its claim's budget (`main_block` target `reject`), a record that names no claim the
     session's (while that budget lasts, at most `RECORDS_NOCLAIM_MAX` per Stop: such a record has no read marker, so a resent block
     would append its rows at every Stop; it takes no place in the judged cap of the records that name a claim);
  5b. main-Stop hand-back fallback: once per `(owner, end state)` in `{FAIL, UNRESOLVED, AWAITING_MAIN, ORPHANED, NO CLAIM}` for
     non-main owners whose hold is not live, deduped by `handback_noted {owner, state}` and capped at `min(8500, stop_reason_max_chars)`;
  6. the block: one JSON with the sections of what was delivered. At most `ladder_notice_claims_max` claims (notices, reminders and
     step lines together) and `stop_reason_max_chars` characters per Stop: a line cut from the text is not delivered, so the rows of
     that line (its section of the claim: the main hold or the step hold) are dropped and spend nothing. A Stop with nothing to deliver prints nothing.
It never reads `prompt_id` and counts only its own `main_block` rows; it never reads `stop_hook_active`. The block of a damaged ledger (the bound `chain_break_failopen_max` of fail-opens spent, DR-F2) is released after `C3_main_blocks` blocks, counted by the same per-session counter. Stdlib only.
"""
import json
import re
import time

import _claim_fold as F
import _claim_ladder as LD
import _claim_ledger as L
import _claim_render as R
import _claim_schema as S
import _handback as H
import _safe_io as IO

SLICE = "S5"
UNSET = object()
TAIL_MAX_BYTES = 1_048_576          # the end of the main transcript read when the payload field is empty (fallback carrier)
RECORDS_SCAN_MAX = 500              # records of one carrier looked at
RECORDS_JUDGED_MAX = 12             # records of one carrier judged that name a claim (the others wait for the next Stop: they are not marked read)
RECORDS_NOCLAIM_MAX = 3             # records of one carrier that name no claim (or an unknown one) refused in one Stop; they take no place in the judged cap
LINE_MAX_CHARS = 240                # one clipped line of the text (a label, a refusal)
OPEN_ITEMS_KINDS = ("bypass", "hook_gap", "flag_off")
KIND_ORDER = ("rejected", "exec", "notice", "reminder", "step_hold", "register", "handback_noted")
HANDBACK_STATES = ("FAIL", "UNRESOLVED", "AWAITING_MAIN", "ORPHANED")
HANDBACK_FALLBACK_MAX_AGE_S = 4 * 3600   # the main-Stop hand-back fallback ignores an owner whose newest ledger row is older than this (a stale end state of an earlier part of a long session)
_CAUSE_TO_ROUTE = {
    "ceiling": "R1",
    "t4": "R2",
    "idle-after-report": "R3",
    "revision-cap": "R5",
    "main-stop": "R6",
    "timer": "R7",
}
_HANDBACK_BLOCK_TEXT = (
    "a subagent stopped with an unverified or non-PASS claim hand-back.",
    "review the [claim-result] hand-back lines below and resolve, decide, or register the claims before proceeding; each (owner, end state) is blocked once, so a hand-back you already know to be stale or not a result of the running audits needs no ladder decision: stop again.",
)
# the payload field name comes from the schema list (the AST test of `test_no_prose_verdict.py` allows the literal only in
# `_handback.py` and `stop-gate.py`)
FIELD = next(f for f in S.schema()["unreadable_fields"] if f.endswith("_message"))


# ---- the carrier text -------------------------------------------------------------------------------------------------
def _transcript_text(path):
    """The text of the last assistant entry with text in the tail of the transcript at `path`, else None. Total: an unreadable,
    missing, non-regular or oversized-line file gives None."""
    if not isinstance(path, str) or not path or "\x00" in path:
        return None
    try:
        raw, truncated = IO.read_tail(path, TAIL_MAX_BYTES)
    except (OSError, ValueError):
        return None
    lines = raw.split(b"\n")
    if truncated and lines:
        lines = lines[1:]                               # the first line is cut mid-record
    for line in reversed(lines):
        try:
            rec = json.loads(line.decode("utf-8", errors="replace"))
        except (ValueError, RecursionError):
            continue
        msg = rec.get("message") if isinstance(rec, dict) else None
        if not isinstance(msg, dict) or not (msg.get("role") == "assistant" or rec.get("type") == "assistant"):
            continue
        text = H._text(msg.get("content"))
        if text.strip():
            return text
    return None


def carrier_text(payload):
    """The decision carrier text of a main Stop payload: the payload's final message (through `_handback.report_text`: a main Stop
    has no `agent_transcript_path`, a forged one is dropped), else the last assistant text of `transcript_path`; None when neither
    yields text (the field is unreadable: the shell records `hook_gap`). Total."""
    if not isinstance(payload, dict):
        return None
    try:
        t = H.report_text({k: v for k, v in payload.items() if k != "agent_transcript_path"})
    except Exception:
        t = None
    if isinstance(t, str) and t.strip():
        return t
    return _transcript_text(payload.get("transcript_path"))


def subagents_dir(payload):
    """The directory of the session's subagent transcripts for `reconcile`: the main transcript path without `.jsonl`, plus
    `/subagents` (the library contract of `_claim_ledger.reconcile` and the layout `_option_pipeline.read_subagents` reads), else
    None. A payload without a transcript path ending in `.jsonl` has no directory to scan (DR-S5-31). Total."""
    path = payload.get("transcript_path") if isinstance(payload, dict) else None
    if not isinstance(path, str) or not path.endswith(".jsonl") or "\x00" in path:
        return None
    return path[:-len(".jsonl")] + "/subagents"


# ---- text ------------------------------------------------------------------------------------------------------------------
def _line(x, n=LINE_MAX_CHARS):
    s = " ".join(str(x).split())
    return s if len(s) <= n else s[:max(0, n - 3)].rstrip() + "..."


def _kind_text(kind):
    cause, fix = _block_pair(kind)
    return f"{cause} {fix}"


def _block_pair(kind):
    bt = S.schema().get("block_text") or {}
    if kind in bt:
        return bt[kind]
    if kind in ("handback_noted", "handback"):
        return bt.get("handback_noted") or bt.get("handback") or _HANDBACK_BLOCK_TEXT
    return bt["rejected_told"]


def _noclaim_release_line(agent):
    sch = S.schema()
    tpl = sch.get("noclaim_release") or (sch.get("text") or {}).get("noclaim_release")
    if isinstance(tpl, (list, tuple)):
        tpl = " ".join(str(x) for x in tpl)
    if not isinstance(tpl, str) or not tpl.strip():
        tpl = "register a no-claim claim for <agent>: state what was checked"
    msg = tpl.replace("<agent>", agent).replace("{agent}", agent)
    if agent not in msg:
        msg = f"{msg} ({agent})"
    return f"- noclaim-release ({agent}): {msg}"


def _why_text(why):
    cause, fix = S.schema()["ladder_text"][why]
    return f"{cause} {fix}"


def _is_subagent(payload):
    aid = payload.get("agent_id")
    return aid is not None and not (isinstance(aid, str) and not aid.strip())


def _chain_break_block():
    """The block of a Stop whose ledger is damaged once the bound of fail-opens is spent (DR-F2): the schema's `deny_text` sentences, the same as the deny of the gates."""
    cause, fix = S.schema()["deny_text"]["chain_break_denied"]
    return {"decision": "block", "kind": "chain_break_denied", "reason": S.contract_message("claim-main-stop", "blocked", "chain_break_denied", cause, fix)}      # no user-only copy


# ---- the decision ----------------------------------------------------------------------------------------------------------
def stop_decision(payload, rows, fold, now, ks=None, env=None, carrier=UNSET, reconcile=None, subagents_dir=None, root=None, dispatcher_pred=None):
    """The decision of one Stop of the main thread (see the module text). Never raises on a payload or a ledger of any shape."""
    if not isinstance(payload, dict) or _is_subagent(payload):
        return {"decision": "none"}, []
    session = payload.get("session_id")
    if not L.session_ok(session) or not S.finite_number(now):
        return {"decision": "none"}, []
    off, _why, wanted = ks if ks else (False, "", [])
    if off:
        return {"decision": "flag_off"}, L.kill_switch_specs(rows, wanted)
    verdict, cb = L.chain_break_gate(fold, session, "stop", rows, root, env, SLICE, release_after=S.const("C3_main_blocks"))
    if verdict == "allow":                              # a hash-chain break: the rows may be forged, nothing rests on them; bounded and recorded (DR-F2)
        return {"decision": "fail_open"}, cb
    if verdict == "deny":                               # the bound `chain_break_failopen_max` is spent: a block, released after `C3_main_blocks` of them
        return _chain_break_block(), []
    rows = F.mark_usable(rows)                          # one validation of the ledger for the six readers of this decision (R4-E-4)
    text = carrier_text(payload) if carrier is UNSET else carrier
    specs = list(L.kill_switch_specs(rows, wanted))
    specs += L.write_due_rows(fold, now, rows)
    specs += L.lazy_step_specs(fold, now, rows)
    if reconcile is not None and isinstance(subagents_dir, str) and subagents_dir:
        rows1 = L.pseudo_rows(rows, specs, now)
        specs += reconcile(root, session, F.fold(rows1, now), now, rows1, subagents_dir)
    rows2 = L.pseudo_rows(rows, specs, now)
    run = _Stop(session, now, F.fold(rows2, now), rows2, specs, L.is_headless(env), env=env)
    run.dpred = dispatcher_pred if dispatcher_pred is not None else _default_dispatcher_pred(payload, root, now)
    return run.go(text)


def _main_entries(payload):
    """The parsed records of the tail of main's transcript (the caller side of the dispatcher end signal), else []."""
    path = payload.get("transcript_path") if isinstance(payload, dict) else None
    if not isinstance(path, str) or not path or "\x00" in path:
        return []
    try:
        raw, truncated = IO.read_tail(path, TAIL_MAX_BYTES)
    except (OSError, ValueError):
        return []
    lines = raw.split(b"\n")
    out = []
    for line in (lines[1:] if truncated and lines else lines):
        try:
            rec = json.loads(line.decode("utf-8", errors="replace"))
        except (ValueError, RecursionError):
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


def _default_dispatcher_pred(payload, root, now, caller_entries=None, sdir=None):
    """Build `pred(claim id) -> (live, dead)` from the `dispatches:` items of the task claim files and `_subagent_live.dispatcher_live`.
    The files and the transcript tail are read once, on the first call. Total: any failure reads as no dispatcher (the old policy applies).
    `caller_entries` and `sdir` (the author hold, whose dispatcher's caller is the author, not main) replace the main transcript and the main subagents dir."""
    state = {}

    def load():
        items = {}
        try:
            import _claim_register as CR
            for f in CR._all_claim_yamls(root) if isinstance(root, str) and root else ():
                try:
                    entries, _p = CR.yaml_entries(IO.read_text(f, S.YAML_MAX_BYTES))
                except Exception:
                    continue
                for e in entries:
                    cid, raw = e.get("claim_id"), e.get("dispatches")
                    if isinstance(cid, str) and isinstance(raw, str):
                        try:
                            v = json.loads(raw)
                        except (ValueError, RecursionError):
                            continue
                        if isinstance(v, list):
                            items.setdefault(cid, []).extend(x for x in v if isinstance(x, dict))
        except Exception:
            pass
        state["items"] = items
        state["entries"] = (caller_entries if caller_entries is not None else _main_entries(payload)) if items else []

    def pred(cid):
        try:
            if "items" not in state:
                load()
            its = state["items"].get(cid)
            if not its:
                return False, []
            import _subagent_live as SL
            return SL.dispatcher_live(cid, now, items=its, caller_entries=state["entries"],
                                      payload_bg=payload.get("background_tasks") if isinstance(payload, dict) else None,
                                      sdir=sdir if sdir is not None else subagents_dir(payload))
        except Exception:
            return False, []
    return pred


def _frame_max():
    """The longest frame (verdict line, NEXT, STOP) one block of the schema's `block_text` can carry: room the claim lines never use."""
    return max(len(S.contract_message("claim-main-stop", "blocked", k, c, f)) for k, (c, f) in S.schema()["block_text"].items())


_AUDIT_NOTE = "audit at release: round {round}, seat verdicts {seat_verdicts}, lost seat {lost_seat}"


class _Stop:
    def __init__(self, session, now, f2, rows2, specs, headless, env=None):
        self.session, self.now, self.f, self.rows, self.specs, self.headless, self.env = session, now, f2, rows2, specs, headless, env
        self.owner = L.owner_key(session)
        self.seq = max((r.get("seq", 0) for r in rows2 if isinstance(r.get("seq"), int)), default=0)
        self.c3 = S.const("C3_main_blocks")
        self.deliv = {}                 # claim id -> its delivery specs (retracted when the claim is cut from the text)
        self.fresh = set()              # (claim id, step type) opened by a decision of this Stop: not counted yet
        self.rej_lines, self.exec_lines, self.hold, self.step = [], [], [], []
        self.rej_inline = []            # (claim id, why) of each refusal that asks a resend: the compact inline payload lines
        self.rej_whys = []              # the `why` of each refusal line, in order of `rej_lines` (R2-w7review2a-4)
        self.rej_ids, self.noclaim, self.own = [], False, []     # `own`: the counted `main_block` specs of this Stop; `noclaim`: a record naming no claim was refused
        self.hold_counted = set()       # claims whose main-hold block of this Stop carries their refusal text (G29)
        self.n0 = len(specs)
        self.skipped = 0                # records of the carrier already read for their claim (idempotent re-read)
        self.step_ask = False           # a step-hold line asks for a decision (the record format then rides in the text)
        self.step_notes = []            # (claim id, line) of a step hold that asks no decision: a non-blocking note, never a counted block (R1-w7design-5, F-6)
        self.notes = ""                 # the non-blocking message of an allow: the exec lines and the step notes (R1-w7design-10, F-16)
        self.reg = []                   # lines of the `register` section: the claims a `needs-main` hand-off asks main to register (R1-rework-1)
        self.fb_lines = []              # lines of the main-Stop hand-back fallback section
        self.fb_noted = []              # `(owner, state)` pairs to record as `handback_noted` when the block is emitted
        self.dpred = None               # claim id -> (dispatcher live, presumed-dead dispatchers); None reads as no dispatcher
        self._dl = {}

    def dlive(self, cid):
        """`(live, dead)` of claim `cid`'s claim-audit-dispatcher (cached for this Stop); `(False, [])` without a predicate."""
        if cid not in self._dl:
            try:
                self._dl[cid] = self.dpred(cid) if self.dpred else (False, [])
            except Exception:
                self._dl[cid] = (False, [])
        return self._dl[cid]

    @staticmethod
    def dead_line(cid, dead):
        aid, idle, bound = dead[0]
        return f"dispatcher {_line(aid, 80)} presumed dead (no activity {idle} s, bound {bound} s); you must decide {_line(cid, 80)}"

    # -- rows -------------------------------------------------------------------------------------------------------------
    def emit(self, kind, cid, data, deliver=None, at=None):
        """One row of this Stop. `deliver` names the text section the row belongs to (`hold` or `step`): a row of a section that is cut
        from the text is retracted with that section only (R4-E-3). `at` is the row time when it must equal the time the in-memory fold
        used (a row whose time keys a later row, `discuss` c3 and the `orphaned` row after it, R4-E-2); None is the write time."""
        spec = (kind, cid, self.owner, data, at)
        self.specs.append(spec)
        self.seq += 1
        self.f.apply({"v": S.schema()["schema_version"], "seq": self.seq, "ts": self.now, "at": self.now if at is None else at,
                      "kind": kind, "claim_id": cid, "owner": self.owner, "data": data})
        if deliver and cid is not None:
            self.deliv.setdefault((cid, deliver), []).append(spec)
        return spec

    def block_row(self, cid, target, n, cause, deliver=None):
        self.own.append(self.emit("main_block", cid, {"target": target, "n": n, "cause": cause, "headless": self.headless}, deliver))

    # -- the Stop ---------------------------------------------------------------------------------------------------------
    def go(self, text):
        unreadable = text is None
        pending = any(c.state not in F.CLOSED for c in self.f.claims.values())
        records, problem = ([], LD.ABSENT) if unreadable or not pending else LD.parse_carrier(text)      # A09: nothing pending reads no carrier
        if problem == LD.SHAPE and self.noclaim_open():
            self.noclaim = True
            self.reject(None, "record_shape", LD.rec_hash(text), None, None)
        self.judge(records[:RECORDS_SCAN_MAX])
        covered = self.claims_loop()
        self.register_loop()
        self.charge(covered)
        self.handback_fallback()
        reason, kind = self.build()
        new = self.specs[self.n0:]
        self.specs += L.write_due_rows(self.f, self.now, L.pseudo_rows(self.rows, new, self.now))      # the `orphaned` row of a C3 end
        need = any(c.state in LD.DECIDABLE for c in self.f.claims.values())
        result = {"carrier_unreadable": bool(unreadable and need), "skipped": self.skipped}
        if kind is None:
            result["decision"] = "allow"
            if self.notes:
                result["notes"] = self.notes
            return result, self.specs
        result.update(decision="block", kind=kind, reason=reason,
                      system=None)      # no user-only copy
        return result, self.specs

    # -- records ----------------------------------------------------------------------------------------------------------
    def noclaim_open(self):
        """A record that names no claim (or an unknown one) is refused, written and charged to the session budget only while that
        budget lasts: it has no `rec_seen` slot, so a resent block would append its rows at every later Stop (DR-S5-30)."""
        return self.f.norec < self.c3

    def view(self, c, rec=None):
        """The claim facts `_claim_ladder.validate_record` judges a record against. A `re-audit` record for a claim that `reaudit_open`
        admits is judged as undecided: a decided fix that has no executable path is no reason to refuse the exit (BD-10)."""
        reaudit = isinstance(rec, dict) and rec.get("chosen") == "re-audit" and F.Fold.reaudit_open(c, self.f)
        holdfix = isinstance(rec, dict) and self.f.hold_fix_open(c, rec.get("chosen"), rec.get("successor"))   # issue 33 change 4a
        return {"state": c.state, "decided": bool(c.decided and c.state == "AWAITING_MAIN" and not reaudit and not holdfix),
                "ignore_decided": bool(reaudit or holdfix), "blocking": self.f.blocking(c),
                "downstream": c.downstream if F.Fold.holds(c) else None, "irrev": c.irrev, "rev_exhausted": c.rev_exhausted,
                "blocks_target": F.Fold.blocks_target(self.f, c),
                "judged_current": not F.Fold.never_judged(c, current=True),
                "lineage_room": F.Fold.lineage_room(self.f, c)}

    def reject(self, cid, why, h, winner, state, echo=None, decided=None, decided_seq=0):
        data = {"why": why, "rec_hash": h}
        if winner is not None:
            data["winner"] = winner
        if state is not None:
            data["state"] = state
        self.emit("ladder_rejected", cid, data)
        label = "claim " + _line(cid or echo, 80) if (cid or echo) else "a record"
        extra = ""
        if winner is not None:                                          # only `winner_mismatch` carries one
            extra = f" The computed winner is {winner}."
        if state is not None:
            extra += f" The claim is {state}."
        # HOOK-CHANGE-TRIAGE 2026-11-28: _claim_stop.py the already_decided refusal names the recorded option;
        # failure was "none (new coverage)"; verdict: ADDED; evidence: claim_audit/test_claim_main_stop_decided_notice.py (option only: the fold keeps no turn);
        # action: both (new test; hook text added; the 30 stop replay-corpus pins that carried the old text are triaged TEST-WRONG at claim_audit/test_claim_gate_decision.py test_corpus_replays_clean...).
        # HOOK-CHANGE-TRIAGE 2026-11-29: _claim_stop.py the already_decided refusal also names the turn (`decided_seq` of the fold);
        # failure was "Recorded decision: fix-full." (the old text carried no turn); verdict: TEST-WRONG; evidence: claim_audit/test_claim_main_stop_decided_notice.py;
        # action: both (hook text extended; the assertion and the replay entry stop-rejected-already-decided pin "(turn <n>)").
        if why == "already_decided" and decided:                        # The earlier decision's option and turn (the fold keeps `decided` and `decided_seq`)
            extra += f" Recorded decision: {_line(decided, 40)}" + (f" (turn {decided_seq})" if decided_seq else "") + "."
        self.rej_lines.append(_line(f"- {label} refused ({why}): {_why_text(why)}{extra}", 2 * LINE_MAX_CHARS))
        self.rej_whys.append(why)
        if why != "already_decided":
            self.rej_inline.append(((cid or echo) if (cid or echo) else None, why))

    def judge(self, records):
        judged = noclaim = 0
        for rec in records:
            if judged >= RECORDS_JUDGED_MAX:
                break
            cid = LD.claim_ref(rec)
            c = self.f.claims.get(cid) if cid is not None else None
            if c is None:
                if not self.noclaim_open() or noclaim >= RECORDS_NOCLAIM_MAX:
                    continue                    # the session budget is spent, or enough refused this Stop: no row, no place in the judged cap
                noclaim += 1
                self.noclaim = True
                if cid is None:
                    self.reject(None, "record_shape", LD.rec_hash(rec), None, None)
                else:
                    self.reject(None, "unknown_claim", LD.rec_hash(rec), None, None, echo=cid)
                continue
            h = LD.rec_hash(rec)
            if h in c.rec_seen:
                self.skipped += 1
                continue
            judged += 1
            v = LD.validate_record(rec, self.view(c, rec))
            if v["why"] is None and v["chosen"] == "re-audit" and not F.Fold.reaudit_open(c, self.f):
                v = dict(v, why="reaudit_refused")      # RC-S2: the ladder knows only the option names; the fold's guard decides re-audit
            if v["why"] is None and "successor" in rec and not self.f.successor_ok(c, rec["successor"], v["chosen"]):
                v = dict(v, why="successor_invalid")    # C round 2d: the decision-time link has the fold's one rule
            if v["why"] is not None:
                state = c.state if v["why"] in ("not_decidable", "already_decided") else None
                self.reject(cid, v["why"], h, v["winner"] if v["why"] == "winner_mismatch" else None, state, decided=c.decided, decided_seq=c.decided_seq)
                if v["why"] != "already_decided":       # F-16: a repeat of a decided record is refused in the ledger and costs no block (the claim has no budget to spend)
                    self.rej_ids.append(cid)
                continue
            self.accept(cid, c, v, h, rec)

    @staticmethod
    def _options_with_reason(v, rec):
        """The validated options (`_claim_ladder.OPTION_KEYS` only) with the model's per-option `reason` put back (G30, R1-W3-11): the
        validator keeps the option order and length, so option i of the record is option i of `v`. A blank or non-string reason is no key."""
        raw = rec.get("options") if isinstance(rec, dict) else None
        out = []
        for i, o in enumerate(v["options"]):
            o = dict(o)
            r = raw[i].get("reason") if isinstance(raw, list) and i < len(raw) and isinstance(raw[i], dict) else None
            if isinstance(r, str) and r.strip():
                o["reason"] = r.strip()[:S.const("supplement_item_max_chars")]
            out.append(o)
        return out

    def accept(self, cid, c, v, h, rec=None):
        data = {"chosen": v["chosen"], "winner": v["winner"], "accepted_risk": v["accepted_risk"], "forced": v["forced"],
                "containment": v["containment"], "revisit": v["revisit"], "downstream_type": v["dtype"],
                "options": self._options_with_reason(v, rec), "rec_hash": h}
        if isinstance(rec, dict) and "successor" in rec:
            data["successor"] = rec["successor"]                      # judged by `successor_ok` in `judge`; the fold links it
        self.emit("decision", cid, data)
        if c.successor:
            succ = f" (CORRECTED: superseded by {_line(c.successor, 80)})"
        elif v["chosen"] in F.FIX_DECISIONS:
            succ = " (requires fix or re-decision with successor=<id>)"
        else:
            succ = ""
        if v["chosen"] == "hold-step":
            typ = v["dtype"]
            self.emit("hold_opened_step", cid, {"type": typ, "source": "decision"})
            self.emit("research_row", cid, {"type": typ, "reason": "hold-step decision: dispatch of " + typ + " held until the claim closes"})
            self.fresh.add((cid, typ))
        if self.headless:
            self.emit("exec_skipped", cid, {"chosen": v["chosen"], "headless": True})
        else:
            self.emit("exec_block", cid, {"chosen": v["chosen"]})
            self.exec_lines.append(f"- claim {_line(cid, 80)}: {v['chosen']}{succ}")

    # -- claims -----------------------------------------------------------------------------------------------------------
    def tags(self, c):
        t = ""
        if F.Fold.holds(c):
            t += f"; blocks dispatch of {_line(c.downstream, 60)}"
        if c.irrev:
            t += "; irreversible"
        return t

    def options(self, c):
        """`; options: a, b` with the decision options the fold accepts for the claim now (RC-S2), else empty."""
        opts = self.f.decision_options(c)
        return "; options: " + ", ".join(opts) if opts else ""

    def hold_end(self, c, typ):
        """FA2: how a step hold of (claim, type) ends, for the end of a hold line: a reversible hold ends by its opened time plus `T3_hold_step_s` at the latest
        (printed as HH:MM:SS UTC), an irreversible one stays denied until the claim closes."""
        if c.irrev:
            return "; irreversible: the dispatch stays denied until the claim closes"
        opened = (c.step.get(typ) or {}).get("opened")
        if not isinstance(opened, (int, float)):
            return ""
        return "; the hold ends by " + time.strftime("%H:%M:%S", time.gmtime(opened + S.const("T3_hold_step_s"))) + " UTC at the latest"

    def _handoff_info(self, cid, c):
        """Return `(route, released_unverified, audit)` for claim `cid` from ledger rows, emitted specs, and fold state; `audit` holds the ceiling-release audit summary
        keys (`round`, `seat_verdicts`, `lost_seat`) of the ceiling release row that names the claim, else empty."""
        route = None
        audit = {}
        if c.cause == "handed-main":
            route = "R6"
        elif c.cause == "handed-timer":
            route = "R7"
        elif c.cause == "revision-cap":
            route = "R5"

        released_unverified = False
        entries = [(r.get("kind"), r.get("claim_id"), r.get("owner"), r.get("data")) for r in F.usable_rows(self.rows)]
        entries += [(s[0], s[1], s[2], s[3]) for s in self.specs]
        for kind, rcid, rowner, raw_d in reversed(entries):
            d = raw_d if isinstance(raw_d, dict) else {}
            if kind == "amended" and rcid == cid:
                break
            if kind == "decision" and rcid == cid and d.get("chosen") == "re-audit":
                break
            claims = [x for x in S.as_list(d.get("claims")) if isinstance(x, str)]
            names_claim = (rcid == cid) or (cid in claims)
            by_owner = (not claims and rcid is None and isinstance(rowner, str) and rowner == c.owner)
            if kind == "author_released_unverified":
                if names_claim or (by_owner and c.cause == "handed"):
                    released_unverified = True
                    if not audit:
                        audit = {k: d[k] for k in ("round", "seat_verdicts", "lost_seat") if k in d}
                    if route is None:
                        route = "R1"
            elif kind == "handed_to_main" and (names_claim or by_owner):
                rc = d.get("cause")
                if isinstance(rc, str) and rc in _CAUSE_TO_ROUTE and route is None:
                    route = _CAUSE_TO_ROUTE[rc]
            elif kind == "rev_exhausted" and rcid == cid and route is None:
                route = "R5"
        return route, released_unverified, audit

    # HOOK-CHANGE-TRIAGE 2026-11-28: _claim_stop.py the hand-off notice carries one cause word (no_seat, insufficient or refuted);
    # failure was "none (new coverage)"; verdict: ADDED; evidence: claim_audit/test_claim_main_stop.py TestHandOffCause;
    # action: both (new tests; hook text added; the 30 stop replay-corpus pins that carried the old text are triaged TEST-WRONG at claim_audit/test_claim_gate_decision.py test_corpus_replays_clean...).
    def _handoff_cause(self, c):
        """The one cause word of a hand-off, from the claim's fold state: `no_seat` (no real verdict ever existed), `refuted` (a REFUTE
        quorum, or FAIL / REFUTED) or `insufficient` (verdicts exist, none a quorum). `insufficient` and `no_seat` are the S2 counter names of `claim_funnel.py` (its `s2_counters`); `refuted` has no counter."""
        if F.Fold.never_judged(c, current=True):
            return "no_seat"
        if c.state in ("FAIL", "REFUTED") or self.f._quorum(c)[0] == "FAIL":
            return "refuted"
        return "insufficient"

    def _handoff_note(self, cid, c):
        route, released_unverified, audit = self._handoff_info(cid, c)
        debt_amt = c.charged + sum(c.carried.values())
        task_s = c.task if c.task else "''"
        ao = c.audit_owner or self.owner
        key_s = f"({ao}, {task_s})"
        parts = []
        if route is not None:
            rel = " (released unverified)" if released_unverified else ""
            parts.append(f"route {route}{rel}, re-audit owner: main")
            parts.append(S.schema()["text"]["handoff-cause"].format(cause=self._handoff_cause(c)))
            if audit:                           # how much audit the claim had when the author was released
                parts.append(_AUDIT_NOTE.format(**{"round": audit.get("round", 0), "seat_verdicts": audit.get("seat_verdicts", 0),
                                                   "lost_seat": "yes" if audit.get("lost_seat") else "no"}))
        elif c.owner != self.owner:
            parts.append("re-audit owner: main")
            parts.append(S.schema()["text"]["handoff-cause"].format(cause=self._handoff_cause(c)))
        if c.owner != self.owner:
            parts.append(f"transfer from {_line(c.owner, 40)}: debt {debt_amt} moved to {key_s}")
        elif c.carried:
            parts.append(f"transfer debt {debt_amt} at {key_s}")
        elif route is not None:
            parts.append(f"debt {debt_amt} at {key_s}")
        return ("; " + "; ".join(parts)) if parts else ""

    def claims_loop(self):
        covered = set()
        for cid, c in list(self.f.claims.items()):
            if c.state in F.CLOSED:
                continue
            for typ, h in list(c.step.items()):
                if h["state"] != "open" or (cid, typ) in self.fresh:
                    continue
                if h["blocks"] < self.c3:
                    ask = F.Fold.decision_open(c)
                    if not ask:                        # F-6: nothing the main thread can decide: no block, one note, the step gate keeps denying the dispatch
                        self.note_step_hold(cid, typ, c)
                        continue
                    n = h["blocks"] + 1
                    self.block_row(cid, typ, n, "step_hold", deliver="step")
                    self.step_ask = self.step_ask or ask
                    self.step.append((cid, f"- claim {_line(cid, 80)} ({c.state}): dispatch of {_line(typ, 60)} is held (block {n} of {self.c3}); "
                                      + "decide it with a claim-decisions block" + self.options(c) + self.hold_end(c, typ)))
                else:
                    self.emit("hold_expired", cid, {"type": typ, "cause": "c3"})      # the cause is `c3` (block cap) or `t3` (time); no writer emits another name.
                    if c.irrev:
                        self.emit("step_dropped", cid, {"type": typ, "cause": "c3"})
                    else:
                        self.emit("gate_released", cid, {"type": typ})
            if self.f.owner_hold_live(c.owner):
                continue
            blk = self.f.blocking(c)
            if c.state == "FAIL" and c.sev == 1 and not blk:
                self.emit("closed_hook_rule", cid, {"rule": "grade1-nonblocking"})
                continue
            if (c.state == "FAIL" and (c.sev >= 2 or blk)) or c.state == "UNRESOLVED":
                self.emit("handed_to_main", cid, {"cause": "main-stop", "claims": [cid]})
            if (c.state in ("AWAITING_MAIN", "ORPHANED") and not c.mhold_done and not c.decided
                    and (c.state == "AWAITING_MAIN" or blk)):
                covered.add(cid)
                first = c.mhold is None
                if first:
                    self.emit("hold_opened_main", cid, {"state": c.state}, "hold")
                    self.emit("ladder_requested", cid, {}, "hold")
                blocks = c.mhold["blocks"] if c.mhold is not None else 0
                if blocks < self.c3:
                    cause = "rejected" if (cid in self.rej_ids or self.noclaim) else ("notice" if first else "reminder")
                    self.block_row(cid, "main", blocks + 1, cause, deliver="hold")
                    self.hold_counted.add(cid)
                    line = f"- claim {_line(cid, 80)} ({c.state}{', ' + c.cause if c.cause else ''}){self.tags(c)}"
                    if c.label:
                        line += ": " + _line(c.label, 120)
                    line += f"; block {blocks + 1} of {self.c3} for this claim"
                    line += self._handoff_note(cid, c)
                    line += self.options(c)
                    self.hold.append((cid, "notice" if first else "reminder", line))
                else:
                    self.emit("discuss", cid, {"cause": "c3"}, at=self.now)
        return covered

    def register_loop(self):
        """An author whose dispatcher call was not intercepted (historic R4 `needs-main` hand-off) hands its stop to main
        with the names of the claims main must register (`handed_to_main` cause `needs-main`). While a name has no claim of main (any
        state: a claim main registered is registered), one counted block per Stop up to C3 lists the names left; then the hand-off rests."""
        for owner, e in list(self.f.needs_main.items()):
            left = [n for n in e["names"] if not self.f.registered_by_main(owner, n)]
            if not left or e["blocks"] >= self.c3:
                continue
            n = e["blocks"] + 1
            self.own.append(self.emit("main_block", None, {"target": "register", "n": n, "cause": "register", "headless": self.headless, "of": owner}))
            agent = owner.rsplit(":", 1)[-1]
            names = "; ".join(_line(x, 120) for x in left)
            self.reg.append(_line(f"- from {agent} (block {n} of {self.c3}): {names}", 4 * LINE_MAX_CHARS))

    def note_step_hold(self, cid, typ, c):
        """F-6: a step hold whose claim takes no decision (its audit is pending, or its decided fix is awaited) is told once per hold of a (claim, type) as a
        non-blocking note; the evidence row is a `research_row` (the fold ignores it), found again in the rows of the next Stop."""
        reason = "step hold noted: dispatch of " + typ + " is held, no decision is asked"
        opened = (c.step.get(typ) or {}).get("opened")                        # R1-w7fixa-6: once per HOLD: a note of an earlier, ended hold of the same (claim, type) does not count
        for r in self.rows:
            d = r.get("data") if isinstance(r, dict) else None
            if (isinstance(d, dict) and r.get("kind") == "research_row" and r.get("claim_id") == cid and d.get("type") == typ
                    and isinstance(d.get("reason"), str) and d["reason"].startswith("step hold noted")
                    and (not isinstance(opened, (int, float)) or not isinstance(r.get("at"), (int, float)) or r["at"] >= opened)):
                return
        self.emit("research_row", cid, {"type": typ, "reason": reason}, deliver="note")
        fixes = [s for s in self.f.claims if self.f.hold_fix_open(c, "fix-full", s)][:3]      # issue 33 change 4a: a verified fix closes a hold-step claim
        fix = ("; a PASS fix exists: decide fix-full or fix-staged with successor " + ", ".join(_line(s, 80) for s in fixes)) if fixes else ""
        self.step_notes.append((cid, f"- claim {_line(cid, 80)} ({c.state}): dispatch of {_line(typ, 60)} is held; "
                                + ("its fix is awaited" if c.decided else "its audit is pending") + ", no decision is asked" + fix + self.hold_end(c, typ)))

    def charge(self, covered):
        """A refused record whose text no main-hold block carries is one counted block of its own (R10, R39): it spends its claim's
        budget, and past the budget (`c.rej >= C3`) or when the hold already ended at C3 (`discuss`, no block) it is still counted and
        delivered, not dropped (G29, R1-W3-10). One block per refused record: the re-read of the same record is skipped (`rec_seen`),
        so a block repeats only for a new refused record. A record that names no claim keeps the session budget (DR-S5-30)."""
        for cid in dict.fromkeys(self.rej_ids):
            c = self.f.claims[cid]
            if cid not in self.hold_counted:
                self.block_row(cid, "reject", c.rej + 1, "rejected")
        if self.noclaim and not covered:                                  # set only while the session budget was open (`noclaim_open`)
            self.block_row(None, "reject", self.f.norec + 1, "rejected")

    def handback_fallback(self):
        """Main-Stop fallback (canon clause 18): block once per `(owner, end state)` in
        `{FAIL, UNRESOLVED, AWAITING_MAIN, ORPHANED, NO CLAIM}` for non-main owners whose hold is not live and whose newest row is at most
        `HANDBACK_FALLBACK_MAX_AGE_S` old, deduped by `handback_noted {owner, state}`."""
        usable = F.usable_rows(self.rows)
        noted = set()
        last_open, last_release = {}, {}
        released_noclaim = set()
        for idx, r in enumerate(usable):
            kind = r.get("kind")
            d = r.get("data") if isinstance(r.get("data"), dict) else {}
            if kind == "handback_noted":
                own_v, st_v = d.get("owner"), d.get("state")
                if isinstance(own_v, str) and isinstance(st_v, str):
                    noted.add((own_v, st_v))
            elif kind in ("declared", "hold_opened_author"):
                own_v = r.get("owner")
                if isinstance(own_v, str) and own_v:
                    last_open[own_v] = idx
            elif kind == "author_released_unverified":
                own_v = r.get("owner")
                if isinstance(own_v, str) and own_v:
                    last_release[own_v] = idx
                    if not S.as_list(d.get("claims")):
                        released_noclaim.add(own_v)
                    else:
                        released_noclaim.discard(own_v)

        newest = {}                                                # owner -> newest numeric `at` of its rows and of the rows of its claims (the age filter below)
        for r in usable:
            cl_v = self.f.claims.get(r.get("claim_id")) if isinstance(r.get("claim_id"), str) else None
            at_v = r.get("at")
            if not S.finite_number(at_v):
                continue
            for own_v in {r.get("owner"), cl_v.owner if cl_v is not None else None}:
                if isinstance(own_v, str) and at_v > newest.get(own_v, at_v - 1):
                    newest[own_v] = at_v
        candidates = []
        seen_owners = set()
        for own in [c.owner for c in self.f.claims.values()] + list(self.f.holds) + list(last_release):
            if isinstance(own, str) and own and own.rsplit(":", 1)[-1] != "main" and own not in seen_owners:
                seen_owners.add(own)
                if own in newest and S.finite_number(self.now) and self.now - newest[own] > HANDBACK_FALLBACK_MAX_AGE_S:
                    continue                                   # there was no session-age filter before; an owner idle past the horizon is not re-announced
                candidates.append(own)

        hb_cap = min(8500, S.const("stop_reason_max_chars"))
        auth_default = next(iter(S.schema().get("author_agents") or ()), None)
        for own in candidates:
            rel_after_open = last_release.get(own, -1) >= last_open.get(own, -1) and own in last_release
            if self.f.owner_hold_live(own) and not rel_after_open:
                continue
            owned = [c for c in self.f.claims.values() if c.owner == own]
            endc = [cid for cid, c in self.f.claims.items() if c.owner == own and c.state in HANDBACK_STATES]
            # HOOK-CHANGE-TRIAGE 2026-11-29: _claim_stop.py handback_fallback announces only the end-state claims with no live dispatcher;
            # failure was "an owner with one live and one FAIL claim listed the live claim too"; verdict: HOOK-WRONG;
            # evidence: .claude/hooks/tests/claim_audit/test_claim_main_stop.py TestHandbackLiveDispatcher; action: hook fixed.
            live_ids = {cid for cid in endc if self.dlive(cid)[0]}
            endc = [cid for cid in endc if cid not in live_ids]    # a claim whose dispatcher still runs is not announced: no `handback_noted` for it, the next Stop re-examines
            if live_ids and not endc:
                continue                                           # a dispatcher still runs for every end-state claim
            if not owned:
                if own in self.f.needs_main and own not in released_noclaim:
                    continue
                end_states = ["NO CLAIM"]
            else:
                end_states = list(dict.fromkeys(c.state for c in owned if c.state in HANDBACK_STATES and c.claim_id not in live_ids))
            new_states = [st for st in end_states if (own, st) not in noted]
            if not new_states:
                continue
            author_type = auth_default if (not owned and own not in self.f.holds and own not in self.f.needs_main and own in released_noclaim) else None
            lines = R.handback_lines(self.f, own, author_type=author_type, cap=hb_cap, skip_ids=live_ids)
            if not owned and own in released_noclaim:
                agent = own.rsplit(":", 1)[-1]
                lines.append(_noclaim_release_line(agent))
            if not lines:
                continue
            for cid in endc:
                live, dead = self.dlive(cid)
                if dead and not live:
                    lines.append(self.dead_line(cid, dead))
            self.fb_lines.extend(lines)
            for st in new_states:
                self.fb_noted.append((own, st))
                noted.add((own, st))

    # -- the text ---------------------------------------------------------------------------------------------------------
    def build(self):
        cap = S.const("stop_reason_max_chars")
        n_max = S.const("ladder_notice_claims_max")
        head, kinds = [], []
        told = bool(self.rej_whys) and all(w == "already_decided" for w in self.rej_whys)      # R2-w7review2a-4: only already_decided refusals: told, not counted, nothing to resend
        rej_part = ([f"[rejected] {_kind_text('rejected_told' if told else 'rejected')}"] + self.rej_lines) if self.rej_lines else []      # R1-w7fixa-2: told in a block and in an allow
        if rej_part:                                                        # a Stop with no counted block is an allow below, whatever was refused
            kinds.append("rejected")
            head += rej_part
        exec_part = ([f"[exec] {_kind_text('exec')}"] + self.exec_lines) if self.exec_lines else []      # F-16: told, never a block of its own
        head += exec_part
        fixed = "\n".join(head)
        room = cap - len(fixed) - 1800 - _frame_max()                      # the format block, the open items and the frame (verdict, NEXT, STOP)
        inline = []                                                        # payload lines (not DETAIL): refused ids with their reason, the undecided ids
        cut, listed, body = [], [], []                                     # `cut`: (claim id, section) of a line that did not fit

        def take(cid, line, section):
            """Does the line fit? The cap is on CLAIMS of the whole block (notices, reminders and step lines together): a claim already
            listed may add its other line, a new claim only while fewer than `n_max` are listed; the room is in characters."""
            nonlocal room
            if (cid not in listed and len(listed) >= n_max) or room - len(line) - 1 < 0:
                cut.append((cid, section))
                return False
            if cid not in listed:
                listed.append(cid)
            room -= len(line) + 1
            return True

        for cid in dict.fromkeys([x[0] for x in self.hold] + [x[0] for x in self.step]):      # a claim whose dispatcher still runs is not told this turn, not counted
            if cid is not None and self.dlive(cid)[0]:
                self.retract(cid, "hold")
                self.retract(cid, "step")
        shown = []
        for label in ("notice", "reminder"):
            lines = [line for cid, k, line in list(self.hold) if k == label and take(cid, line, "hold") and not shown.append(cid)]
            if lines:
                kinds.append(label)
                body.append(f"[{label}] {_kind_text(label)}")
                body += lines
        ids = [f"{_line(self.f.claims[cid].label, 80)} -> {cid}" for cid in shown if self.f.claims[cid].label]
        if ids:                                                            # NF-05: main learns the hook-assigned ids of the claims it must decide
            body.append(_line("ids: " + ", ".join(ids) + "; `python3 .laiath/scripts/claim_funnel.py ids <task>` prints every label to id map", 2 * LINE_MAX_CHARS))
        for cid in shown:
            live, dead = self.dlive(cid)
            if dead and not live:
                body.append(self.dead_line(cid, dead))
        if shown or self.rej_lines:                                        # name the claims still undecided (not the ones this reply decided) and count the notices
            undecided = [cid for cid, c in self.f.claims.items() if c.state not in F.CLOSED and F.Fold.decision_open(c) and not self.dlive(cid)[0]]
            if self.rej_inline and not told:
                for rid, why in self.rej_inline[:n_max]:
                    first = _why_text(why).split(". ")[0].rstrip(".") + "."
                    inline.append(_line(f"{_line(rid, 80) if rid else 'a record'} refused ({why}): {first}", 200))
                if len(self.rej_inline) > n_max:
                    inline.append(f"(+{len(self.rej_inline) - n_max} more in DETAIL)")
                if undecided:
                    inline.append(_line("still undecided: " + ", ".join(_line(x, 80) for x in undecided[:n_max])
                                        + (f" (+{len(undecided) - n_max} more)" if len(undecided) > n_max else ""), 200))
            if undecided:
                body.append(_line("still undecided: " + ", ".join(_line(x, 80) for x in undecided[:n_max]) + "; a claim not named here needs no decision", 2 * LINE_MAX_CHARS))
            if shown:
                body.append(f"main-stop notices this session: {self.notice_count()}")
        lines = [line for cid, line in list(self.step) if take(cid, line, "step")]
        if lines:
            kinds.append("step_hold")
            body.append(f"[step_hold] {_kind_text('step_hold')}")
            body += lines
        if self.reg:                                                       # R1-rework-1: not cut by the claim cap (a hand-off names no claim yet)
            kinds.append("register")
            body.append(f"[register] {_kind_text('register')}")
            body += self.reg
        note_lines = [line for cid, line in list(self.step_notes) if take(cid, line, "note")]
        note_part = note_lines      # told, never counted (the lines only; the `[step_note]` header sentence is gone)
        for cid, section in dict.fromkeys(cut):                            # not delivered: no hold, no block, no row of that section
            self.retract(cid, section)
        lost = {cid for cid, _s in cut} - set(listed)                      # claims with no line at all
        if lost:
            body.append(f"({len(lost)} more claim(s) are not listed here; they are not counted and come at your next stop.)")
        part = len({x for x in cut if x[0] in listed})                    # a listed claim whose other line did not fit
        if part:
            body.append(f"({part} more line(s) of listed claims are not listed here; they are not counted and come at your next stop.)")
        if self.fb_lines:
            kinds.append("handback_noted")
            body.append("[handback] subagent hand-back(s) with unverified or non-PASS claims:")
            body += self._dedupe_fb(set(shown) | {cid for cid, _l in self.step})
            for own, st in self.fb_noted:
                self.emit("handback_noted", None, {"owner": own, "state": st})
            alive = {id(s) for s in self.specs}
            if not any(id(s) in alive for s in self.own):
                self.block_row(None, "handback_noted", 1, "handback_noted")
        alive = {id(s) for s in self.specs}
        if not any(id(s) in alive for s in self.own):
            self.notes = "\n".join(rej_part + exec_part + note_part)        # nothing counted: an allow that carries the refusal (an already_decided one is never counted), the exec and the step notes as a message
            return None, None
        if exec_part:
            kinds.insert(1 if "rejected" in kinds else 0, "exec")
        detail = [x for part in head + body + note_part for x in part.split("\n")]
        raw = []
        if any(k in kinds for k in ("rejected", "notice", "reminder")) or (self.step_ask and "step_hold" in kinds):
            raw = list(S.schema()["text"]["ladder-format"])              # the format block rides in the detail file (copy-exact DETAIL lines); NEXT names it
        items = self.open_items(n_max, {cid for cid, _k, _l in self.hold} | {cid for cid, _l in self.step})
        if items:
            detail += ["Open items:"] + items
        kind = next((k for k in KIND_ORDER if k in kinds), kinds[0] if kinds else None)
        lead = next((k for k in KIND_ORDER if k in kinds and not (told and k == "rejected")), None)      # a told-only refusal asks for nothing: NEXT is the next kind's
        cause, fix = _block_pair(lead or "rejected_told")
        mk = lambda d: S.contract_message("claim-main-stop", "blocked", lead or kind, cause, fix, d, inline, None, raw)      # line 1 names the one lead kind, so one cause keeps one id whatever extra sections ride along
        reason = mk(detail)
        if len(reason) > cap:                                              # the cap of the whole text: the claim lines give way, the verdict, NEXT and the format block stay
            room = max(0, cap - len(mk([])) - 12 * len(detail) - 3)
            joined = "\n".join(detail)
            detail = (joined[:room].rstrip() + "...").split("\n") if len(joined) > room else detail
            reason = mk(detail)
            while len(reason) > cap and len(detail) > 1:
                detail = detail[:-1]
                if detail[-1] != "...":
                    detail[-1] = "..."
                reason = mk(detail)
        return reason, kind

    def _dedupe_fb(self, told):
        """Emit at most one notice per claim id per stop. A hand-back claim line (`[<marker>] <cid> ...` and its indented continuation lines)
        whose claim a notice, reminder or step line of this block already names is dropped; the `[claim-result]` header stays."""
        out, skip = [], False
        for ln in self.fb_lines:
            m = re.match(r"\[[^\]]+\] (c\d+)\b", ln)
            if ln.startswith("[claim-result]") or (m is None and not ln.startswith(" ")):
                skip = False
            elif m is not None:
                skip = m.group(1) in told
            if not skip:
                out.append(ln)
        return out

    def notice_count(self):
        """Return the notices and reminders (counted `main_block` rows of target `main`) of this session, this Stop included."""
        n = sum(1 for r in F.usable_rows(self.rows) if r.get("kind") == "main_block" and (r.get("data") or {}).get("target") == "main")
        return n + sum(1 for s in self.own if s[0] == "main_block" and (s[3] or {}).get("target") == "main")

    def retract(self, cid, section):
        """Drop the rows and the line of ONE section of a claim (`hold` or `step`): the other section of the claim stays delivered and counted."""
        gone = self.deliv.pop((cid, section), [])
        if not gone:
            return
        ids = {id(s) for s in gone}
        self.own = [s for s in self.own if id(s) not in ids]
        self.specs[:] = [s for s in self.specs if id(s) not in ids]
        if section == "hold":
            self.hold = [h for h in self.hold if h[0] != cid]
        else:
            self.step = [h for h in self.step if h[0] != cid]

    def open_items(self, n_max, shown):
        out = []
        for cid, c in self.f.claims.items():
            if self.dlive(cid)[0]:
                continue                                                                   # its dispatcher still runs
            if c.state in F.DECIDABLE and cid not in shown and not (c.decided and c.state == "AWAITING_MAIN"):      # a claim already decided is not an open item of this notice
                out.append(f"- claim {_line(cid, 80)}: {c.state}{' (' + c.cause + ')' if c.cause else ''}")
            for typ, h in c.step.items():
                if h["state"] == "dropped":
                    out.append(f"- claim {_line(cid, 80)}: dispatch of {_line(typ, 60)} stays denied (step dropped)")
        counts = {}
        for r in F.usable_rows(self.rows):
            if r.get("kind") in OPEN_ITEMS_KINDS:
                counts[r["kind"]] = counts.get(r["kind"], 0) + 1
        out += [f"- {k}: {n} row(s) in the ledger" for k, n in counts.items()]
        if len(out) > n_max:
            out = out[:n_max] + [f"- ({len(out) - n_max} more item(s) not listed)"]
        return out
