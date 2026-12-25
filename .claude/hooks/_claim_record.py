# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Decision function of `claim-verdict-recorder` (claim-audit plan sections 2 steps 5-7, 3, 4.0 and 7, slice S2).

`record_decision(view, rows, fold, now, ks)` is the decide function of `_claim_ledger.transact` for a SubagentStop of a
`claim-reviewer`: pure (no I/O, no clock; the one exception is the `reconcile` function the hook shell injects, which scans the subagent
directory), total over any view and any ledger the library hands it, and the one function that `claim_funnel.py replay` calls on
a corpus entry of kind `record` (with no `reconcile`). The hook file `claim-verdict-recorder.py` is the thin shell
(stdin, kill switch, the report and transcript reads, `transact`); its name has a hyphen and cannot be imported. It returns
`(result, specs)`: `result` = `{decision: none|flag_off|fail_open|record}`, `specs` = the (kind, claim_id, owner, data, at) rows of ONE
append. It never denies and the shell prints nothing: the recorder only writes rows (the outcome table of the S2 plan says which).

The VIEW is what the shell read: `agent_type`, `agent_id` (the seat), `session_id`, `report` (the final report text, read through
`_handback.final_report` only), `pending` (true when a readable transcript holds no SubagentHandback at a first stop: no section is
recorded, R1-rework-9; not when the transcript shows the tool was not offered), `subagents_dir` (the directory of the session's subagent transcripts, None when unknown: no reconcile; read only when `reconcile` is injected), `root`, `prompt` (the reviewer's own first user message, None when its transcript could not be read) and
`model` (`message.model` of the first assistant record, None when absent). The credit of a verdict is `prompt_ok`, true only when
that prompt equals the hook-built `reviewer_prompt` (`_claim_render.prompt_credit`); the fold alone decides what a verdict does to
a claim, so this module writes the row in its credited shape and derives the completion rows from the fold before and after.

Also here, the only transcript readers: `transcript_facts` (first user message and model, from a bounded head) and
`transcript_report` (the final report of a subagent transcript, for the reconcile scan). Stdlib only.
"""
import json
import re

import _claim_fold as F
import _claim_ledger as L
import _claim_render as R
import _claim_schema as S
import _handback
import _safe_io as IO

REVIEWER = "claim-reviewer"
SLICE = "S2"
HEAD_MAX_BYTES = 1024 * 1024         # the head of a transcript that is read for the first user message and the model
HEAD_MAX_LINES = 400                 # records looked at in that head
MODEL_MAX_CHARS = 80
REASON_MAX_CHARS = 400               # one line, the supplement item cap
SEAT_MAX_CHARS = 200
TRANSCRIPT_MAX_BYTES = 16 * 1024 * 1024      # a subagent transcript the reconcile scan reads whole (over this it is skipped)
NO_PARSE, NO_FINDING = "no-parse", "no-finding"      # `verdict.reason` of an INSUFFICIENT the recorder made (Q-S2-4)
NO_EVIDENCE = "CONFIRM needs a cited path:line for each fact"      # `verdict.reason` of a CONFIRM the recorder turned down (F-12)
EVIDENCE_RE = re.compile(r"\bread:|\bcmd:|\S:\d|\blines? \d", re.I)      # a `read:` or `cmd:` token, a `path:line` locator or `line N` / `lines a-b`, any case (DEF-R4-2); fixed width, no judgment

NONE = {"decision": "none"}


# ---- transcripts ------------------------------------------------------------------------------------------------------
def _records(raw, limit=None, cut=False):
    """The JSON objects of the lines of a transcript, in order. A line that is no JSON (or nests deeper than the parser allows)
    or is no object is skipped. `cut` is true for a head that the read bound ended (`_safe_io.read_head`): its last line may
    be cut by the bound and is never parsed. A whole file read (`cut` false) keeps its last line even without a newline (R1-A-4:
    the `SubagentHandback` record of a transcript may be the final line). At most `limit` lines are looked at."""
    lines = raw.split(b"\n")
    if cut and lines and lines[-1]:
        lines = lines[:-1]
    for ln in lines[:limit]:
        try:
            rec = json.loads(ln.decode("utf-8", errors="replace"))
        except (ValueError, RecursionError):
            continue
        if isinstance(rec, dict):
            yield rec


def _content(rec):
    msg = rec.get("message")
    return msg.get("content") if isinstance(msg, dict) else None


def transcript_facts(path):
    """`(first_user_text, model)` of an agent transcript, each None when absent or when the file is unreadable (missing, not a
    regular file, a FIFO). The first user message is the first `type:"user"` record whose content is plain text (a string, or
    only text blocks), skipping a record whose content holds a `tool_result` block (Q-S2-1); the model is `message.model` of
    the first `type:"assistant"` record (one line, at most `MODEL_MAX_CHARS`). Only the head of the file is read (`HEAD_MAX_BYTES`):
    a first message that does not fit is None, which the caller records as an unproved prompt. Never raises."""
    try:
        raw, cut = IO.read_head(path, HEAD_MAX_BYTES)
    except (OSError, ValueError, TypeError):
        return None, None
    first, model = None, None
    for rec in _records(raw, HEAD_MAX_LINES, cut):
        kind, content = rec.get("type"), _content(rec)
        if kind == "user" and first is None:
            if isinstance(content, str):
                text = content
            elif isinstance(content, list) and not any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
                text = "\n".join(b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text"
                                 and isinstance(b.get("text"), str))
            else:
                text = ""
            if text.strip():
                first = text
        elif kind == "assistant" and model is None:
            m = rec["message"].get("model") if isinstance(rec.get("message"), dict) else None
            if isinstance(m, str) and m.strip():
                model = S.norm_text(m)[:MODEL_MAX_CHARS]
        if first is not None and model is not None:
            break
    return first, model


def transcript_report(path):
    """The final report of a subagent transcript, for the reconcile scan (a stopped reviewer's payload is not available there):
    the message of its last `SubagentHandback` call, or None when the transcript has none (the reviewer is still running or
    died: its plain text is not known to be final, so nothing is repaired from it). The file must be a regular file of at
    most `TRANSCRIPT_MAX_BYTES`; anything else is `OSError` (the caller skips the transcript). Reads the transcript records,
    never the `last_assistant_message` payload key (`test_no_prose_verdict.py`). A reviewer that was never given the tool
    (`_handback.offered` False: a headless `claude -p` subagent) has no handback to send: its report is the text of its last
    assistant record when that record ended the turn (`stop_reason` `end_turn`), else None (still running), read by
    `_handback.last_text`."""
    raw = IO.read_bytes(path, TRANSCRIPT_MAX_BYTES)
    handback, handback_msg_id, sibling_text, pre_enforce_text = None, None, "", ""
    by_id = {}
    for rec in _records(raw):
        if rec.get("type") not in (None, "assistant"):
            continue
        msg_obj = rec.get("message")
        msg_id = msg_obj.get("id") if isinstance(msg_obj, dict) else None
        msg_id = msg_id if isinstance(msg_id, str) and msg_id else None
        content = _content(rec)
        if not isinstance(content, list):
            continue
        local_texts = []
        saw_handback = False
        for b in content:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "text" and isinstance(b.get("text"), str) and b.get("text").strip():
                local_texts.append(b["text"])
            elif b.get("type") == "tool_use" and b.get("name") == "SubagentHandback":
                msg = b.get("input", {}).get("message") if isinstance(b.get("input"), dict) else None
                if isinstance(msg, str):
                    handback = msg
                    handback_msg_id = msg_id
                    saw_handback = True
        if msg_id is not None and local_texts:
            if msg_id not in by_id and len(by_id) >= 64:
                by_id.pop(next(iter(by_id)))
            by_id.setdefault(msg_id, []).extend(local_texts)
        if saw_handback:
            sibling_text = "\n\n".join(by_id.get(msg_id, []) if msg_id is not None else local_texts)
        elif msg_id is not None and msg_id == handback_msg_id and local_texts and handback is not None:
            sibling_text = "\n\n".join(by_id.get(handback_msg_id, []))
        if not saw_handback and handback is None and rec.get("type") == "assistant" and isinstance(msg_obj, dict) and msg_obj.get("stop_reason") == "end_turn":
            cand = "\n\n".join(by_id.get(msg_id, [])) if msg_id is not None and by_id.get(msg_id) else "\n\n".join(local_texts)
            if cand and _handback._CLAIM_ID_RE.search(cand):
                pre_enforce_text = cand
    if handback is None and _handback.offered(path) is False:
        return _handback.last_text(path)
    if handback is not None and not _handback._CLAIM_ID_RE.search(handback):
        if sibling_text and _handback._CLAIM_ID_RE.search(sibling_text):
            return sibling_text + "\n\n" + handback
        if pre_enforce_text and _handback._CLAIM_ID_RE.search(pre_enforce_text):
            return pre_enforce_text + "\n\n" + handback
    return handback


# ---- helpers ----------------------------------------------------------------------------------------------------------
def _line(text, n=REASON_MAX_CHARS):
    return S.norm_text(text)[:n]


def _key(row):
    """The idempotence key of a recorded answer: (claim, revision, round, seat), the same for a `verdict` and for the
    `unmatched` rows the recorder writes (R-19). Fields a row lacks are None."""
    d = row.get("data") or {}
    return (row.get("claim_id"), d.get("revision"), d.get("round"), d.get("seat"))


def _seen_keys(rows):
    out, s2 = set(), S.schema()["unmatched_s2_kinds"]
    for r in F.usable_rows(rows):
        if r.get("kind") == "verdict" or (r.get("kind") == "unmatched" and (r.get("data") or {}).get("kind") in s2):
            k = L.hashable_key(*_key(r))               # an unhashable field of a forged row is no key
            if k is not None:
                out.add(k)
    return out


def _has(rows, kind, test):
    return any(r.get("kind") == kind and test(r.get("claim_id"), r.get("data") or {}, r) for r in F.usable_rows(rows))


def _answered(c, rnd):
    return sum(1 for (r, _s), v in c.seats.items() if r == rnd and v != "NOSEAT")


# ---- the sections of a report ------------------------------------------------------------------------------------------
def verdict_data(sec, rnd, rev, seat, credit, model):
    """The `verdict` row data of one report section (R-01 to R-06, R-22): an unparsed verdict is INSUFFICIENT `no-parse`, a
    REFUTE or INSUFFICIENT without a finding is INSUFFICIENT `no-finding` (Q-S2-4), a CONFIRM carries no finding and, without a `read:` or `path:line` token in its reason, is INSUFFICIENT `NO_EVIDENCE` (F-12); every other
    shape keeps the reviewer's verdict, reason and finding. `credit` is `prompt_ok`; round, revision, seat and model are
    written only when known."""
    _cid, verdict, finding, ok, reason = sec
    reason = _line(reason)
    unparsed = False
    if not ok:
        verdict, reason, finding, unparsed = "INSUFFICIENT", NO_PARSE, None, True
    elif verdict == "CONFIRM":
        finding = None
        cited = S.norm_text(sec[4]) + " " + S.norm_text(getattr(sec[4], "evidence", ""))     # CAND-04: a cite under Evidence counts too
        if not EVIDENCE_RE.search(cited):                        # F-12: the whole reason, before the line cut
            verdict, reason, unparsed = "INSUFFICIENT", NO_EVIDENCE, True
    elif finding is None:
        verdict, reason, unparsed = "INSUFFICIENT", NO_FINDING, True
    d = {"verdict": verdict, "prompt_ok": bool(credit)}
    if unparsed:                                   # structured, never inferred from `reason`, which a reviewer writes (R2-B-4)
        d["unparsed"] = True
    for k, v in (("round", rnd), ("revision", rev), ("seat", seat), ("model", model)):
        if v is not None:
            d[k] = v
    if reason:
        d["reason"] = reason
    if finding is not None:
        d["finding"] = finding
    return d


class _Sections:
    """The rows of the sections of one report, in report order (before the completion rows): `items` are
    `(kind, claim_id, owner, data, at, tag)` with `tag` the (claim, round, seat) of a `verdict` row (the completion rows are
    derived for it) or None."""

    def __init__(self, view, rows, fold, now, only=None):
        self.v, self.rows, self.fold, self.now, self.only = view, rows, fold, now, only
        self.session = view.get("session_id")
        agent = view.get("agent_id")
        self.agent = agent if isinstance(agent, str) and agent.strip() else None
        # the owner of an audit row: a SubagentStop of a `claim-reviewer` is never `main`, whatever its `agent_id` is (R1-A-2)
        self.who = self.agent if self.agent is not None else "agent-unreadable"
        self.seat_ok = self.agent is not None and not self.agent.startswith("__noseat")
        self.seat = self.agent[:SEAT_MAX_CHARS] if self.agent else None
        model = view.get("model")
        self.model = _line(model, MODEL_MAX_CHARS) or None if isinstance(model, str) else None
        prompt = view.get("prompt")
        self.prompt = prompt if isinstance(prompt, str) else None
        self.hdr = R.parse_reviewer_header(self.prompt) if self.prompt is not None else None
        self.credit = None
        self.seen = _seen_keys(rows)
        self.gaps = {w for w in ((r.get("data") or {}).get("what") for r in F.usable_rows(rows)
                                 if r.get("kind") == "hook_gap" and (r.get("data") or {}).get("kind") == "header_without_dispatch")
                     if isinstance(w, str)}
        self.items = []
        self.outcome = {}                              # claim id -> list of what was written for it (for the reconcile caller)

    def _credit(self):
        if self.credit is None:
            self.credit = bool(self.seat_ok and self.prompt is not None and R.prompt_credit(self.prompt, self.fold))
        return self.credit

    def _add(self, kind, cid, owner, data, tag=None):
        self.items.append((kind, cid, owner, data, self.now, tag))

    def run(self):
        secs, seen_ids, out = R.parse_reviewer_report(self.v.get("report"), self.hdr[0] if self.hdr is not None else ()), set(), []
        for sec in secs:
            if sec[0] not in seen_ids:                  # R-26: the first section of an id counts, a second is ignored
                seen_ids.add(sec[0])
                out.append(sec)
        if self.hdr is not None:                        # R-04: an id the header names and the report has no section for
            out += [(cid, None, None, False, "") for cid in self.hdr[0] if cid not in seen_ids]
        for sec in out:
            self.section(sec)
        return self.items

    def section(self, sec):
        cid = sec[0]
        c = self.fold.claims.get(cid)
        rnd = self.hdr[1] if self.hdr is not None else None
        rev = self.hdr[2].get(cid) if self.hdr is not None else None
        seat_part = {} if self.seat is None else {"seat": self.seat}
        owner = L.owner_key(self.session, self.who)
        if c is None:                                   # R-08: the id is not a claim of this session
            if self.only is not None:
                return
            key = (None, None, rnd, self.seat)
            if key not in self.seen:
                self.seen.add(key)
                self._add("unmatched", None, owner, {"kind": "unknown_id", **({"round": rnd} if rnd is not None else {}),
                                                     **seat_part})
            return
        if self.prompt is None:                         # R-22: the prompt cannot be proved, the answer is audit-only
            if self.only is not None:
                return
            key = (cid, None, None, self.seat)
            if key not in self.seen:
                self.seen.add(key)
                self._add("verdict", cid, c.owner, verdict_data(sec, None, None, self.seat, False, self.model))
            return
        if rev != c.revision:                           # R-07: a revision that is missing, unknown or not the current one
            if self.only is not None:
                return
            key = (cid, rev, rnd, self.seat)
            if key not in self.seen:
                self.seen.add(key)
                self._add("unmatched", cid, c.owner, {"kind": "revision", **({"round": rnd} if rnd is not None else {}),
                                                      **({"revision": rev} if rev is not None else {}), **seat_part})
            return
        if rnd not in c.opened:                         # R-10: a header for a round that no dispatch opened
            what = f"{cid} revision {rev} round {rnd}"
            if what not in self.gaps:
                self.gaps.add(what)
                self._add("hook_gap", None, owner, {"kind": "header_without_dispatch", "what": what, "slice": SLICE})
            self.outcome.setdefault(cid, []).append("gap")
            return
        if self.only is not None and (cid, rev, rnd) not in self.only:
            return
        key = (cid, rev, rnd, self.seat)
        if key in self.seen:                            # R-19: a duplicate stop of the same seat writes nothing
            return
        self.seen.add(key)
        self._add("verdict", cid, c.owner, verdict_data(sec, rnd, rev, self.seat, self._credit(), self.model),
                  tag=(cid, rnd, self.seat))
        self.outcome.setdefault(cid, []).append("verdict")


def _completion(before, after, tag, data, owner, now):
    """The completion rows that follow an accepted verdict (R-02, R-12, R-13, R-17): derived from the claim before and after the
    verdict row, so the fold stays the only judge of what a verdict does. Nothing for a verdict that did not take a seat
    (late, audit-only, duplicate)."""
    cid, rnd, seat = tag
    b, a = before.claims.get(cid), after.claims.get(cid)
    if b is None or a is None or (rnd, seat) not in a.seats or (rnd, seat) in b.seats:
        return []
    rev, answered = a.revision, _answered(a, rnd)
    if b.state == "PENDING":
        if a.quorate:
            return [("round_complete", cid, owner, {"round": rnd, "revision": rev, "seats": answered, "outcome": "quorum"}, now, None),
                    ("closed_quorum", cid, owner, {"round": rnd, "revision": rev,
                                                   "outcome": "confirm" if a.state == "PASS" else "refute"}, now, None)]
        if answered >= S.const("seat_cap"):
            return [("round_complete", cid, owner, {"round": rnd, "revision": rev, "seats": answered, "outcome": "no_quorum"},
                     now, None)]
    elif b.state in ("ORPHANED", "UNRESOLVED", "AWAITING_MAIN") and a.quorate and not b.quorate:
        return [("late_quorum", cid, owner, {"round": rnd, "revision": rev, "seat": seat, "verdict": data.get("verdict")},
                 now, None)]
    return []


def section_specs(view, rows, fold, now, only=None):
    """`(specs, outcome)` for the report of `view` alone (no kill switch, no lazy rows): the `verdict`, `unmatched` and
    `hook_gap` rows of its sections, each accepted verdict followed by its completion rows. `only`, a set of (claim, revision,
    round) keys, restricts the claims that are processed (the reconcile scan: a transcript is repaired only for the keys that
    lack an answer). `outcome` maps a claim id to what was written for it (`verdict`, `gap`)."""
    sec = _Sections(view, rows, fold, now, only)
    items = sec.run()
    specs = [(k, cid, o, d, at) for k, cid, o, d, at, _t in items]
    if not any(t for *_x, t in items):
        return specs, sec.outcome
    after = F.fold(L.pseudo_rows(rows, specs, now), now)
    out = []
    for k, cid, o, d, at, tag in items:
        out.append((k, cid, o, d, at))
        if tag is not None:
            out += [x[:5] for x in _completion(fold, after, tag, d, o, now)]
    return out, sec.outcome


# ---- lazy rows --------------------------------------------------------------------------------------------------------
def round_complete_rows(fold, rows):
    """R-20: the recorder's own `round_complete(no_quorum)` for every round whose T2 passed with missing seats, at the deadline,
    once per (claim, revision, round)."""
    out = []
    for cid, rnd, deadline, _slots, answered in L.due_t2(fold):
        c = fold.claims[cid]
        if not _has(rows, "round_complete", lambda rc, d, _r: rc == cid and d.get("round") == rnd and d.get("revision") == c.revision):
            out.append(("round_complete", cid, c.owner, {"round": rnd, "revision": c.revision, "seats": answered,
                                                         "outcome": "no_quorum"}, deadline))
    return out


# ---- the decision -----------------------------------------------------------------------------------------------------
def record_decision(view, rows, fold, now, ks=None, reconcile=None):
    """The decision of one SubagentStop (see the module text). `ks` is `kill_switch_eval(root, "S2")`, a triple
    `(off, source, wanted)` (None: no switch). `reconcile` is the one thing here that may do I/O: the scan of the subagent
    transcripts, `_claim_ledger.reconcile` (given the pseudo-state of this decision, the view's `subagents_dir`), passed by the
    hook shell and by nobody else; without it the decision is pure and a `subagents_dir` in the view is ignored (the replay of
    `claim_funnel.py` and every differential case run without it, R1-A-6). Order: not a `claim-reviewer` (R-25) or no usable session: nothing; kill switch
    on (R-23): the `flag_off` row and nothing else; a hash-chain break: nothing (a ledger that may be forged is not extended
    with credit); else the kill-switch rows of an invalid value, the due lazy rows (R-20, R-20b), the rows of every
    report section (R-01 to R-19, R-22, R-26)."""
    v = view if isinstance(view, dict) else {}
    if v.get("agent_type") != REVIEWER or not L.session_ok(v.get("session_id")):
        return dict(NONE), []
    off, _why, wanted = ks if ks else (False, "", [])
    if off:
        return {"decision": "flag_off"}, L.kill_switch_specs(rows, wanted)
    if L.fails_open(fold):
        return {"decision": "fail_open"}, []
    specs = list(L.kill_switch_specs(rows, wanted))
    specs += L.write_due_rows(fold, now, rows)
    specs += round_complete_rows(fold, rows)
    if v.get("pending") is not True:               # R1-rework-9: a report not sent yet (no handback at a first stop) records no section
        sec, _outcome = section_specs(v, rows, fold, now)
        specs += sec
    sub = v.get("subagents_dir")
    if reconcile is not None and isinstance(sub, str) and sub:    # R-21, R-10: repair the answers of reviewers whose stop was missed
        rows2 = L.pseudo_rows(rows, specs, now)
        specs += reconcile(v.get("root"), v.get("session_id"), F.fold(rows2, now), now, rows2, sub)
    return {"decision": "record"}, specs
