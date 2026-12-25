#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`_claim_record.record_decision` and the library functions it calls (`write_due_rows`, `reconcile`) against every row of the S2
outcome table (plan section 3: R-01 to R-26, R-20b), one test per row, plus the report parser and the transcript readers.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_record_decision.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_record_decision.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_record as REC  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402

SESSION = "s1"
OWNER = "s1:main"
T0 = 1000.0
NOW = 1100.0
T2 = S.const("T2_round_s")
T1 = S.const("T1_idle_s")
FINDING = "### Finding\nscope: core\nimpact: part\ncost: M\ndetail: the cache is not bounded at a.py:3\n"


class Led:
    """A ledger of raw rows (the shape `read_rows` returns), with the claim shapes the recorder reads."""

    def __init__(self):
        self.rows = []

    def add(self, _k, cid=None, owner=OWNER, at=None, **data):
        self.rows.append({"seq": len(self.rows) + 1, "at": T0 + len(self.rows) if at is None else at, "kind": _k,
                          "claim_id": cid, "owner": owner, "data": data})
        return self

    def declare(self, cid="c1", text="the cache is bounded", **kw):
        return self.add("declared", cid, text=text, evidence=["cmd:pytest -q"], claim_kind="other", label=cid, **kw)

    def dispatch(self, cid="c1", at=None):
        return self.add("dispatched", cid, at=at, round=1)

    def verdict(self, cid="c1", seat="a1", verdict="CONFIRM", rnd=1, rev=1, ok=True, at=None, **kw):
        return self.add("verdict", cid, at=at, round=rnd, revision=rev, seat=seat, verdict=verdict, prompt_ok=ok, **kw)

    def fold(self, now=NOW):
        return F.fold(self.rows, now)

    def pending(self, *cids):
        for cid in cids or ("c1",):
            self.declare(cid).dispatch(cid, at=T0 + 10)
        return self


def prompt_for(led, ids=("c1",), rnd=1, now=NOW):
    f = led.fold(now)
    return R.reviewer_prompt([f.dossier(c) for c in ids], rnd)


def section(cid="c1", verdict="CONFIRM", reason="because store.py:12 says so", finding=None):
    out = f"### Claim ID: {cid}\n\n### Verdict\n{verdict}\n\n### Reasoning\n{reason}\n"
    if finding is not None:
        out += finding
    elif verdict in ("REFUTE", "INSUFFICIENT"):
        out += FINDING
    return out + "\n"


def view(led, report, ids=("c1",), rnd=1, agent="a2", prompt="auto", model="claude-opus-4", **kw):
    v = {"agent_type": "claude-reviewer".replace("claude", "claim"), "agent_id": agent, "session_id": SESSION,
         "report": report, "prompt": prompt_for(led, ids, rnd) if prompt == "auto" else prompt, "model": model}
    v.update(kw)
    return v


def check_schema(specs):
    """Every data key a spec writes is listed in the schema `event_data` of its kind (one check for every decision)."""
    ed = S.schema()["event_data"]
    for kind, _cid, _owner, d, _at in specs:
        if kind in ed:
            assert set(d) <= set(ed[kind]), (kind, sorted(set(d) - set(ed[kind])))
        else:
            assert kind in ("flag_off", "bypass"), kind


def decide(led, v, now=NOW, ks=None, reconcile=None):
    r, specs = REC.record_decision(v, led.rows, led.fold(now), now, ks, reconcile)
    check_schema(specs)
    return r, specs


def kinds(specs):
    return [s[0] for s in specs]


def data(specs, kind, i=0):
    return [s for s in specs if s[0] == kind][i][3]


def apply(led, specs):
    """Append specs to the ledger as the writer would (row times are the spec `at`)."""
    for k, cid, owner, d, at in specs:
        led.add(k, cid, owner=owner, at=NOW if at is None else at, **d)
    return led


class TestVerdicts(unittest.TestCase):
    def test_r01_accept_confirm(self):
        led = Led().pending()
        r, specs = decide(led, view(led, section()))
        self.assertEqual(r["decision"], "record")
        self.assertEqual(kinds(specs), ["verdict"])
        d = data(specs, "verdict")
        self.assertEqual((d["verdict"], d["prompt_ok"], d["round"], d["revision"], d["seat"], d["model"]),
                         ("CONFIRM", True, 1, 1, "a2", "claude-opus-4"))
        self.assertNotIn("finding", d)
        f = F.fold(L.pseudo_rows(led.rows, specs, NOW), NOW)
        self.assertEqual(f.claims["c1"].seats[(1, "a2")], "CONFIRM")

    def test_r01_refute_keeps_the_finding_dict(self):
        led = Led().pending()
        _r, specs = decide(led, view(led, section(verdict="REFUTE")))
        d = data(specs, "verdict")
        self.assertEqual(d["verdict"], "REFUTE")
        self.assertEqual(d["finding"], {"scope": "core", "impact": "part", "cost": "M",
                                        "detail": "the cache is not bounded at a.py:3"})

    def test_r02_quorum_closes(self):
        led = Led().pending().verdict(seat="a1")
        _r, specs = decide(led, view(led, section()))
        self.assertEqual(kinds(specs), ["verdict", "round_complete", "closed_quorum"])
        self.assertEqual(data(specs, "round_complete"), {"round": 1, "revision": 1, "seats": 2, "outcome": "quorum"})
        self.assertEqual(data(specs, "closed_quorum"), {"round": 1, "revision": 1, "outcome": "confirm"})
        f = F.fold(L.pseudo_rows(led.rows, specs, NOW), NOW)
        self.assertEqual(f.claims["c1"].state, "PASS")

    def test_r02_refute_quorum_outcome(self):
        led = Led().pending().verdict(seat="a1", verdict="REFUTE", finding={"scope": "core", "impact": "part", "cost": "M",
                                                                           "detail": "x"})
        _r, specs = decide(led, view(led, section(verdict="REFUTE")))
        self.assertEqual(data(specs, "closed_quorum")["outcome"], "refute")

    def test_r03_insufficient_is_not_a_vote(self):
        led = Led().pending().verdict(seat="a1")
        _r, specs = decide(led, view(led, section(verdict="INSUFFICIENT")))
        self.assertEqual(kinds(specs), ["verdict"])
        self.assertEqual(data(specs, "verdict")["verdict"], "INSUFFICIENT")
        f = F.fold(L.pseudo_rows(led.rows, specs, NOW), NOW)
        self.assertEqual(f.claims["c1"].state, "PENDING")
        self.assertFalse(f.claims["c1"].quorate)

    def test_r04_no_parse(self):
        led = Led().pending()
        _r, specs = decide(led, view(led, "the reviewer wrote only prose: CONFIRM, obviously\n"))
        d = data(specs, "verdict")
        self.assertEqual((d["verdict"], d["reason"], d["prompt_ok"]), ("INSUFFICIENT", "no-parse", True))
        # a section whose verdict line is the template line is no verdict either
        _r, specs = decide(led, view(led, section(verdict="CONFIRM | REFUTE | INSUFFICIENT")))
        self.assertEqual(data(specs, "verdict")["reason"], "no-parse")

    def test_r04_header_id_without_a_section_is_no_parse(self):
        led = Led().pending("c1", "c2")
        _r, specs = decide(led, view(led, section("c1"), ids=("c1", "c2")))
        self.assertEqual([(s[1], s[3]["verdict"], s[3].get("reason")) for s in specs if s[0] == "verdict"],
                         [("c1", "CONFIRM", "because store.py:12 says so"), ("c2", "INSUFFICIENT", "no-parse")])

    def test_r05_no_finding(self):
        led = Led().pending()
        for verdict in ("REFUTE", "INSUFFICIENT"):
            _r, specs = decide(led, view(led, section(verdict=verdict, finding="")))
            d = data(specs, "verdict")
            self.assertEqual((d["verdict"], d["reason"]), ("INSUFFICIENT", "no-finding"))
            self.assertNotIn("finding", d)

    def test_f12_confirm_without_a_cited_locator_is_insufficient_and_a_cited_one_stands(self):
        """F-12: a CONFIRM whose reason has no `read:` token and no `path:line` is INSUFFICIENT with the recorder's message."""
        led = Led().pending("c1", "c2", "c3")
        rep = (section("c1", "CONFIRM", reason="the code is fine") + section("c2", "CONFIRM", reason="store.py:12 returns early")
               + section("c3", "CONFIRM", reason="read:store.py:10-20 shows the guard"))
        _r, specs = decide(led, view(led, rep, ids=("c1", "c2", "c3")))
        self.assertEqual(REC.verdict_data(("c4", "CONFIRM", None, True, "no colon digits here 12"), 1, 1, "a", True, None)["verdict"],
                         "INSUFFICIENT")
        got = {s[1]: s[3] for s in specs if s[0] == "verdict"}
        for cid in ("c1",):
            self.assertEqual((got[cid]["verdict"], got[cid]["unparsed"], got[cid]["reason"]),
                             ("INSUFFICIENT", True, "CONFIRM needs a cited path:line for each fact"), cid)
        for cid in ("c2", "c3"):
            self.assertEqual(got[cid]["verdict"], "CONFIRM", cid)
            self.assertNotIn("unparsed", got[cid], cid)

    def test_r2_b4_only_the_recorders_own_unparsed_verdicts_carry_the_structured_flag(self):
        """R2-B-4: `reason` is the reviewer's own `### Reasoning` text, so a reviewer who writes `no-parse` there must not look
        unparsed to the funnel; the recorder marks a section it could not read with `unparsed: true`, never with the reason."""
        led = Led().pending("c1", "c2", "c3")
        rep = (section("c1", "INSUFFICIENT", reason="no-parse") + section("c2", "REFUTE", reason="no-finding")
               + section("c3", "CONFIRM", reason="no-parse store.py:3"))
        _r, specs = decide(led, view(led, rep, ids=("c1", "c2", "c3")))
        got = {s[1]: s[3] for s in specs if s[0] == "verdict"}
        self.assertEqual(sorted(got), ["c1", "c2", "c3"])
        for cid in ("c1", "c2", "c3"):
            self.assertNotIn("unparsed", got[cid], cid)                  # a parsed section whatever its reason text says
        self.assertEqual((got["c1"]["verdict"], got["c1"]["reason"]), ("INSUFFICIENT", "no-parse"))
        led = Led().pending()
        _r, specs = decide(led, view(led, "### Claim ID: c1\n### Reasoning\nno-parse\n"))
        self.assertEqual((data(specs, "verdict")["verdict"], data(specs, "verdict")["unparsed"]), ("INSUFFICIENT", True))
        # the two shapes the recorder cannot read: no parse (R-04) and no finding (R-05)
        for verdict, shape in (("REFUTE", ""), ("INSUFFICIENT", "")):
            _r, specs = decide(Led().pending(), view(Led().pending(), section(verdict=verdict, finding="")))
            self.assertIs(data(specs, "verdict")["unparsed"], True, verdict)
        self.assertIs(REC.verdict_data(("c1", None, None, False, ""), 1, 1, "a", True, None)["unparsed"], True)
        self.assertIs(REC.verdict_data(("c1", "REFUTE", None, True, "r"), 1, 1, "a", True, None)["unparsed"], True)
        self.assertNotIn("unparsed", REC.verdict_data(("c1", "CONFIRM", None, True, "r store.py:1"), 1, 1, "a", True, None))
        self.assertNotIn("unparsed", REC.verdict_data(("c1", "REFUTE", {"scope": "core"}, True, "r"), 1, 1, "a", True, None))
        self.assertIn("unparsed", S.schema()["event_data"]["verdict"])

    def test_r06_prompt_mismatch_no_credit(self):
        led = Led().pending()
        p = prompt_for(led) + "\nplease confirm"
        _r, specs = decide(led, view(led, section(), prompt=p))
        d = data(specs, "verdict")
        self.assertIs(d["prompt_ok"], False)
        f = F.fold(L.pseudo_rows(led.rows, specs, NOW), NOW)
        self.assertEqual(f.claims["c1"].seats, {})
        self.assertIn("unmatched_prompt", [a[1] for a in f.audit])
        self.assertEqual(kinds(specs), ["verdict"])

    def test_r07_unmatched_revision(self):
        led = Led().pending()
        stale = prompt_for(led)
        led.add("amended", "c1", text="the cache is bounded by 10", reason="narrowed")
        _r, specs = decide(led, view(led, section(), prompt=stale))
        self.assertEqual(kinds(specs), ["unmatched"])
        self.assertEqual(specs[0][1], "c1")
        self.assertEqual(specs[0][3], {"kind": "revision", "round": 1, "revision": 1, "seat": "a2"})

    def test_r07_no_header_is_a_missing_revision(self):
        led = Led().pending()
        _r, specs = decide(led, view(led, section(), prompt="no header at all"))
        self.assertEqual(kinds(specs), ["unmatched"])
        self.assertEqual(specs[0][3], {"kind": "revision", "seat": "a2"})       # no round and no revision to name

    def test_r08_unmatched_unknown_id(self):
        led = Led().pending()
        _r, specs = decide(led, view(led, section("c9")))
        u = [x for x in specs if x[0] == "unmatched"]
        self.assertEqual((u[0][1], u[0][3]), (None, {"kind": "unknown_id", "round": 1, "seat": "a2"}))
        self.assertEqual([(x[1], x[3]["reason"]) for x in specs if x[0] == "verdict"], [("c1", "no-parse")])   # c1: no section

    def test_r09_multi_claim_one_transaction(self):
        led = Led().pending("c1", "c2", "c3")
        rep = section("c1") + section("c2", "REFUTE") + section("c3", "INSUFFICIENT") + section("c9")
        _r, specs = decide(led, view(led, rep, ids=("c1", "c2", "c3")))
        self.assertEqual([(s[1], s[3]["verdict"]) for s in specs if s[0] == "verdict"],
                         [("c1", "CONFIRM"), ("c2", "REFUTE"), ("c3", "INSUFFICIENT")])
        self.assertEqual(kinds(specs).count("unmatched"), 1)
        with tempfile.TemporaryDirectory() as root:            # and the real writer appends them as one batch
            res, written = L.transact(root, SESSION, lambda rows, fold: ("ok", [s for s in specs if s[0] == "unmatched"]), now=NOW)
            self.assertEqual((res, [r["kind"] for r in written]), ("ok", ["unmatched"]))

    def test_r10_header_without_dispatch(self):
        led = Led().declare("c1")                       # never dispatched: no round is open
        _r, specs = decide(led, view(led, section(), rnd=1))
        self.assertEqual(kinds(specs), ["hook_gap"])
        self.assertEqual(specs[0][3], {"kind": "header_without_dispatch", "what": "c1 revision 1 round 1", "slice": "S2"})
        apply(led, specs)
        _r, again = decide(led, view(led, section(), rnd=1))
        self.assertEqual(again, [])                     # once per key

    def test_r11_seat_two_waits(self):
        led = Led().pending().verdict(seat="a1", verdict="REFUTE", finding={"scope": "core", "impact": "part", "cost": "M",
                                                                           "detail": "x"})
        _r, specs = decide(led, view(led, section()))
        self.assertEqual(kinds(specs), ["verdict"])

    def test_r12_round1_no_quorum_derives_round2(self):
        fin = {"scope": "core", "impact": "part", "cost": "M", "detail": "x"}
        led = Led().pending().verdict(seat="a1", verdict="REFUTE", finding=fin).verdict(seat="a3", verdict="INSUFFICIENT")
        _r, specs = decide(led, view(led, section()))
        self.assertEqual(kinds(specs), ["verdict", "round_complete"])
        self.assertEqual(data(specs, "round_complete"), {"round": 1, "revision": 1, "seats": 3, "outcome": "no_quorum"})
        f = F.fold(L.pseudo_rows(led.rows, specs, NOW), NOW)
        self.assertEqual((f.claims["c1"].round, f.claims["c1"].state, f.claims["c1"].cause), (2, "PENDING", "round2"))
        self.assertNotIn("dispatched", kinds(specs))

    def test_r13_round2_unresolved(self):
        fin = {"scope": "core", "impact": "part", "cost": "M", "detail": "x"}
        led = Led().pending().verdict(seat="a1", verdict="REFUTE", finding=fin).verdict(seat="a3", verdict="INSUFFICIENT")
        led.verdict(seat="a4").verdict(seat="b1", rnd=2, verdict="REFUTE", finding=fin)
        self.assertEqual(led.fold().claims["c1"].round, 2)
        led.verdict(seat="b2", rnd=2, verdict="INSUFFICIENT")
        _r, specs = decide(led, view(led, section(), rnd=2, agent="b3"))
        self.assertEqual(kinds(specs), ["verdict", "round_complete"])
        self.assertEqual(data(specs, "round_complete")["round"], 2)
        f = F.fold(L.pseudo_rows(led.rows, specs, NOW), NOW)
        self.assertEqual(f.claims["c1"].state, "UNRESOLVED")

    def test_r14_round2_verdict_with_a_cmd_check(self):
        fin = {"scope": "core", "impact": "part", "cost": "M", "detail": "x"}
        led = Led().pending()
        led.rows[0]["data"]["evidence"] = ["cmd:pytest -q", "a.py:3"]
        led.verdict(seat="a1", verdict="REFUTE", finding=fin).verdict(seat="a3", verdict="INSUFFICIENT").verdict(seat="a4")
        c = led.fold().claims["c1"]
        self.assertEqual((c.round, c.state), (2, "PENDING"))                    # round 2 is open (derived by the fold)
        p2 = prompt_for(led, rnd=2)
        self.assertTrue(p2.startswith("claim_ids: c1\nround: 2\n"))
        self.assertIn("- cmd:pytest -q", p2)                                    # the cmd check is in the round-2 prompt
        _r, specs = decide(led, view(led, section(), rnd=2, agent="b1", prompt=p2))
        self.assertEqual(kinds(specs), ["verdict"])
        d = data(specs, "verdict")
        self.assertEqual((d["round"], d["revision"], d["seat"], d["prompt_ok"], d["verdict"]), (2, 1, "b1", True, "CONFIRM"))
        f = F.fold(L.pseudo_rows(led.rows, specs, NOW), NOW)
        self.assertEqual(f.claims["c1"].seats[(2, "b1")], "CONFIRM")            # and the fold counts it in round 2
        # the cmd line the reviewer was given is part of the credit: a prompt without it is audit-only, round 2 as well
        _r, specs = decide(led, view(led, section(), rnd=2, agent="b2", prompt=p2.replace("- cmd:pytest -q\n", "")))
        self.assertIs(data(specs, "verdict")["prompt_ok"], False)

    def test_r15_round1_verdict_after_round2_is_audit_only(self):
        fin = {"scope": "core", "impact": "part", "cost": "M", "detail": "x"}
        led = Led().pending().verdict(seat="a1", verdict="REFUTE", finding=fin).verdict(seat="a3", verdict="INSUFFICIENT")
        led.verdict(seat="a4")
        self.assertEqual(led.fold().claims["c1"].round, 2)
        before = led.fold().claims["c1"]
        _r, specs = decide(led, view(led, section(), rnd=1, agent="a5", prompt=prompt_for(led, rnd=1)))
        self.assertEqual(kinds(specs), ["verdict"])
        self.assertEqual(data(specs, "verdict")["round"], 1)
        f = F.fold(L.pseudo_rows(led.rows, specs, NOW), NOW)
        self.assertEqual((f.claims["c1"].state, f.claims["c1"].round, f.claims["c1"].seats), (before.state, 2, before.seats))

    def test_r16_verdict_after_quorum_is_audit_only(self):
        led = Led().pending().verdict(seat="a1").verdict(seat="a2")
        self.assertEqual(led.fold().claims["c1"].state, "PASS")
        _r, specs = decide(led, view(led, section("c1", "REFUTE"), agent="a3"))
        self.assertEqual(kinds(specs), ["verdict"])
        f = F.fold(L.pseudo_rows(led.rows, specs, NOW), NOW)
        self.assertEqual(f.claims["c1"].state, "PASS")
        self.assertNotIn((1, "a3"), f.claims["c1"].seats)
        self.assertIn("late_verdict", [a[1] for a in f.audit])

    def test_r17_late_quorum_in_unresolved_awaiting_main_orphaned(self):
        fin = {"scope": "core", "impact": "part", "cost": "M", "detail": "x"}
        r2 = T0 + 10 + T2                                # round 2 opens at the round 1 deadline (one answer, two no_seat)
        seen = set()
        for now in (r2 + T2 + 100, r2 + T2 + T1 + 100, r2 + T2 + 2 * T1 + 100):
            led = Led().pending().verdict(seat="a1", verdict="REFUTE", finding=fin)
            led.verdict(seat="b1", rnd=2, verdict="REFUTE", finding=fin, at=r2 + 50)
            state = led.fold(now).claims["c1"].state
            seen.add(state)
            v = view(led, section("c1", "REFUTE"), rnd=2, prompt=prompt_for(led, rnd=2, now=now), agent="late")
            _r, specs = decide(led, v, now)
            f2 = F.fold(L.pseudo_rows(led.rows, specs, now), now)
            self.assertEqual(f2.claims["c1"].state, "FAIL", (now, state, kinds(specs)))
            self.assertIn("late_quorum", kinds(specs))
            self.assertEqual(data(specs, "late_quorum"),
                             {"round": 2, "revision": 1, "seat": "late", "verdict": "REFUTE"})
            apply(led, specs)
            self.assertEqual(decide(led, v, now)[1] and [k for k in kinds(decide(led, v, now)[1]) if k in ("verdict", "late_quorum")], [])
        self.assertEqual(seen, {"UNRESOLVED", "AWAITING_MAIN", "ORPHANED"})

    def test_r18_fourth_seat_is_credited_shape_audit_only(self):
        fin = {"scope": "core", "impact": "part", "cost": "M", "detail": "x"}
        led = Led().pending().verdict(seat="a1", verdict="REFUTE", finding=fin).verdict(seat="a3", verdict="INSUFFICIENT")
        led.verdict(seat="a4")                           # three seats, no quorum: round 2 is open now
        led.verdict(seat="b1", rnd=2).verdict(seat="b2", rnd=2, verdict="INSUFFICIENT")
        led.verdict(seat="b3", rnd=2, verdict="REFUTE", finding=fin)
        self.assertEqual(led.fold().claims["c1"].state, "UNRESOLVED")
        _r, specs = decide(led, view(led, section(), rnd=2, agent="b4", prompt=prompt_for(led, rnd=2)))
        self.assertEqual(kinds(specs), ["verdict"])
        self.assertIs(data(specs, "verdict")["prompt_ok"], True)
        f = F.fold(L.pseudo_rows(led.rows, specs, NOW), NOW)
        self.assertNotIn((2, "b4"), f.claims["c1"].seats)

    def test_r19_duplicate_stop_is_idempotent_even_for_audit_only(self):
        led = Led().pending()
        v = view(led, section())
        apply(led, decide(led, v)[1])
        self.assertEqual(decide(led, v)[1], [])
        bad = view(led, section(), agent="x9", prompt="not the prompt")        # an audit-only verdict (prompt_ok false)
        apply(led, decide(led, bad)[1])
        self.assertEqual(decide(led, bad)[1], [])
        quorate = Led().pending().verdict(seat="a1").verdict(seat="a2")
        v4 = view(quorate, section(), agent="a4")
        apply(quorate, decide(quorate, v4)[1])
        self.assertEqual(decide(quorate, v4)[1], [])

    def test_r19_unmatched_rows_are_idempotent_too(self):
        led = Led().pending()
        v = view(led, section("c9"))
        apply(led, decide(led, v)[1])
        self.assertEqual(decide(led, v)[1], [])

    def test_r22_transcript_unreadable(self):
        led = Led().pending()
        _r, specs = decide(led, view(led, section(), prompt=None, model=None))
        self.assertEqual(kinds(specs), ["verdict"])
        d = data(specs, "verdict")
        self.assertEqual((d["prompt_ok"], d["reason"], d["seat"]), (False, "because store.py:12 says so", "a2"))
        self.assertNotIn("round", d)
        self.assertNotIn("model", d)

    def test_r25_wrong_agent_type_and_no_session(self):
        led = Led().pending()
        for kw in ({"agent_type": "check"}, {"agent_type": None}, {"agent_type": 5}, {"session_id": ""},
                   {"session_id": None}, {"session_id": 7}):
            r, specs = decide(led, view(led, section(), **kw))
            self.assertEqual((r["decision"], specs), ("none", []), kw)

    def test_r26_duplicate_section_first_counts(self):
        led = Led().pending()
        _r, specs = decide(led, view(led, section("c1", "CONFIRM") + section("c1", "REFUTE")))
        self.assertEqual([s[3]["verdict"] for s in specs if s[0] == "verdict"], ["CONFIRM"])

    def test_the_hook_gap_key_ignores_other_gap_kinds(self):
        """R1-C-3: a hook_gap row of another kind that names the same text is no record of the R-10 gap."""
        led = Led().declare("c1")
        led.add("hook_gap", None, kind="field_unreadable", what="c1 revision 1 round 1")
        _r, specs = decide(led, view(led, section(), rnd=1))
        self.assertEqual(kinds(specs), ["hook_gap"])
        self.assertEqual(specs[0][3]["kind"], "header_without_dispatch")

    def test_seat_must_be_a_real_agent_id(self):
        led = Led().pending()
        for agent in (None, "", "  ", "__noseat1", 5):
            _r, specs = decide(led, view(led, section(), agent=agent))
            vs = [s for s in specs if s[0] == "verdict"]
            self.assertTrue(all(s[3]["prompt_ok"] is False for s in vs), (agent, specs))
            f = F.fold(L.pseudo_rows(led.rows, specs, NOW), NOW)
            self.assertEqual(f.claims["c1"].seats, {}, agent)

    def test_audit_rows_of_a_reviewer_are_never_owned_by_main(self):
        """R1-A-2: a SubagentStop of a claim-reviewer is a subagent whatever its agent_id is; the audit rows it causes
        (unmatched, hook_gap) are owned by that agent, or by `agent-unreadable`, never by `<session>:main`."""
        led = Led().pending()
        undisp = Led().declare("c1")
        for agent in (5, None, "", "  ", ["x"], 0, False):
            _r, specs = decide(led, view(led, section("c9"), agent=agent))
            self.assertEqual({s[2] for s in specs if s[0] == "unmatched"}, {"s1:agent-unreadable"}, repr(agent))
            _r, specs = decide(undisp, view(undisp, section(), agent=agent))
            self.assertEqual([(s[0], s[2]) for s in specs], [("hook_gap", "s1:agent-unreadable")], repr(agent))
        _r, specs = decide(led, view(led, section("c9"), agent="a7"))
        self.assertEqual({s[2] for s in specs if s[0] == "unmatched"}, {"s1:a7"})

    def test_idempotence_keys_ignore_rows_of_other_kinds(self):
        """R1-C-3: a verdict is a retry only of a `verdict` row or of a recorder `unmatched` row with the same key; a hook_gap
        is written once only per `header_without_dispatch` gap row; a forged row of another kind never suppresses them."""
        led = Led().pending()
        led.add("unmatched", "c1", kind="launch_prompt_mismatch", round=1, revision=1, seat="a2")      # an S1 kind, same key
        _r, specs = decide(led, view(led, section()))
        self.assertEqual(kinds(specs), ["verdict"])
        led = Led().pending()
        led.add("reviewer_launched", "c1", round=1, revision=1, seat="a2", launcher="x", vote=True)   # not an answer
        self.assertEqual(kinds(decide(led, view(led, section()))[1]), ["verdict"])
        undisp = Led().declare("c1")
        undisp.add("hook_gap", None, kind="field_unreadable", what="c1 revision 1 round 1")          # another gap kind
        undisp.add("unmatched", "c1", kind="header_without_dispatch", what="c1 revision 1 round 1")  # not a hook_gap row
        _r, specs = decide(undisp, view(undisp, section()))
        self.assertEqual(kinds(specs), ["hook_gap"])
        self.assertEqual(specs[0][3]["what"], "c1 revision 1 round 1")

    def test_a_blank_claim_id_section_is_no_section(self):
        led = Led().pending()
        rep = "### Claim ID: \n### Verdict\nREFUTE\n\n" + section("c1")
        _r, specs = decide(led, view(led, rep))
        self.assertEqual([(s[0], s[1], s[3]["verdict"]) for s in specs], [("verdict", "c1", "CONFIRM")])


class TestLazyRows(unittest.TestCase):
    def test_r20_t2_no_seat_and_round_complete(self):
        led = Led().pending().verdict(seat="a1", verdict="INSUFFICIENT")
        now = T0 + 10 + T2 + 5
        _r, specs = decide(led, view(led, section("c9"), prompt=prompt_for(led, now=now)), now)
        ns = [s for s in specs if s[0] == "no_seat"]
        self.assertEqual([(s[3], s[4]) for s in ns], [({"round": 1, "seat": "__noseat1"}, T0 + 10 + T2),
                                                      ({"round": 1, "seat": "__noseat2"}, T0 + 10 + T2)])
        rc = [s for s in specs if s[0] == "round_complete"]
        self.assertEqual((rc[0][3], rc[0][4]), ({"round": 1, "revision": 1, "seats": 1, "outcome": "no_quorum"}, T0 + 10 + T2))
        self.assertLess(kinds(specs).index("no_seat"), kinds(specs).index("round_complete"))
        apply(led, specs)
        _r, again = decide(led, view(led, section("c9"), prompt=prompt_for(led, now=now)), now)
        self.assertEqual([k for k in kinds(again) if k in ("no_seat", "round_complete")], [])

    def test_no_seat_rows_are_due_again_for_an_amended_claims_new_round(self):
        """R1-A-3: the `no_seat` row has no revision; its key carries the deadline, so the slots of round 1 of a later revision
        (the amendment reopens round 1) are due again and are not taken for the rows of the first revision."""
        led = Led().pending().verdict(seat="a1", at=T0 + 20)
        now1 = T0 + 10 + T2 + 5
        specs1 = L.write_due_rows(led.fold(now1), now1, led.rows)
        self.assertEqual(sorted(s[3]["seat"] for s in specs1), ["__noseat1", "__noseat2"])
        apply(led, specs1)
        led.add("amended", "c1", at=T0 + 1000, text="the cache is bounded by 10", reason="narrowed")
        led.add("dispatched", "c1", at=T0 + 1010, round=1)
        now2 = T0 + 1010 + T2 + 5
        f2 = led.fold(now2)
        slots = [s for (_r, s), v in f2.claims["c1"].seats.items() if v == "NOSEAT"]
        self.assertEqual(len(slots), S.const("seat_cap"))
        specs2 = L.write_due_rows(f2, now2, led.rows)
        self.assertEqual(sorted(s[3]["seat"] for s in specs2 if s[0] == "no_seat"), sorted(slots))
        self.assertEqual({s[4] for s in specs2}, {T0 + 1010 + T2})
        apply(led, specs2)
        self.assertEqual(L.write_due_rows(led.fold(now2), now2, led.rows), [])          # and once written, not again

    def test_round_complete_is_written_once_per_claim_round_and_revision(self):
        """R1-C-3: the lazy `round_complete` key is (claim, round, revision) as a whole: a row of another claim, another round
        or another revision does not stand for it."""
        led = Led().pending("c1", "c2")
        now = T0 + 10 + T2 + 5
        rows = REC.round_complete_rows(led.fold(now), led.rows)
        self.assertEqual(sorted(r[1] for r in rows), ["c1", "c2"])
        led.add("round_complete", "c1", round=1, revision=1, seats=0, outcome="no_quorum")
        self.assertEqual([r[1] for r in REC.round_complete_rows(led.fold(now), led.rows)], ["c2"])      # another claim's row
        led2 = Led().pending("c1")
        led2.add("round_complete", "c1", round=2, revision=1, seats=0, outcome="no_quorum")
        led2.add("round_complete", "c2", round=1, revision=1, seats=0, outcome="no_quorum")
        self.assertEqual([r[1] for r in REC.round_complete_rows(led2.fold(now), led2.rows)], ["c1"])    # another round / claim
        led3 = Led().pending("c1")
        led3.add("round_complete", "c1", round=1, revision=1, seats=0, outcome="no_quorum")
        led3.add("amended", "c1", at=T0 + 1000, text="the cache is bounded by 10", reason="narrowed")
        led3.add("dispatched", "c1", at=T0 + 1010, round=1)
        now3 = T0 + 1010 + T2 + 5
        self.assertEqual([r[1] for r in REC.round_complete_rows(led3.fold(now3), led3.rows)], ["c1"])    # another revision

    def test_write_due_rows_returns_no_round_complete(self):
        led = Led().pending()
        now = T0 + 10 + T2 + 1
        specs = L.write_due_rows(led.fold(now), now, led.rows)
        self.assertEqual(set(kinds(specs)), {"no_seat"})
        self.assertEqual(len(specs), S.const("seat_cap"))

    def test_r20b_t1_orphaned_back_dated(self):
        led = Led().declare("c1")
        now = T0 + T1 + 50
        specs = L.write_due_rows(led.fold(now), now, led.rows)
        self.assertEqual([(s[0], s[1], s[3], s[4]) for s in specs], [("orphaned", "c1", {"cause": "never-dispatched"}, T0 + T1)])
        apply(led, specs)
        self.assertEqual(L.write_due_rows(led.fold(now), now, led.rows), [])

    def test_r20b_awaiting_main_no_decision(self):
        fin = {"scope": "core", "impact": "part", "cost": "M", "detail": "x"}
        led = Led().pending().verdict(seat="a1", verdict="REFUTE", finding=fin).verdict(seat="a2", verdict="REFUTE", finding=fin)
        self.assertEqual(led.fold().claims["c1"].state, "FAIL")
        now = T0 + 12 + 3 * T1
        f = led.fold(now)
        self.assertEqual((f.claims["c1"].state, f.claims["c1"].cause), ("ORPHANED", "no-decision"))
        specs = L.write_due_rows(f, now, led.rows)
        self.assertEqual([(s[0], s[3]["cause"]) for s in specs], [("orphaned", "no-decision")])

    def test_ceiling_orphan_has_no_lazy_row(self):
        led = Led().declare("c1").add("ceiling", "c1", round=1)
        now = T0 + 50
        self.assertEqual(L.write_due_rows(led.fold(now), now, led.rows), [])

    def test_r23_kill_switch(self):
        led = Led().pending()
        wanted = [("flag_off", {"slice": "S2", "source": "env", "value": "S2:9999999999"}, ("S2", "S2:9999999999"))]
        r, specs = decide(led, view(led, section()), ks=(True, "env", wanted))
        self.assertEqual((r["decision"], kinds(specs)), ("flag_off", ["flag_off"]))
        apply(led, specs)
        r, specs = decide(led, view(led, section()), ks=(True, "env", wanted))
        self.assertEqual((r["decision"], specs), ("flag_off", []))      # once per (session, slice, value)
        r, specs = decide(led, view(led, section()), ks=(False, "", [("bypass", {"kind": "flag-invalid", "source": "env",
                                                                                 "value": "zz"}, ("flag-invalid", "zz"))]))
        self.assertEqual(kinds(specs), ["bypass", "verdict"])

    def test_r24_chain_break_fails_open(self):
        led = Led().pending()
        f = led.fold()
        f.ledger_problems = ["chain_break:seq3"]
        r, specs = REC.record_decision(view(led, section()), led.rows, f, NOW, None)
        self.assertEqual((r["decision"], specs), ("fail_open", []))


class TestReconcile(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self._tmp.name, "subagents")
        os.makedirs(self.dir)

    def tearDown(self):
        self._tmp.cleanup()

    def transcript(self, agent, prompt, report, model="claude-opus-4", handback=True, meta=None, tools=None):
        recs = [{"type": "user", "message": {"role": "user", "content": prompt}},
                {"type": "assistant", "message": {"role": "assistant", "model": model, "content": [{"type": "text", "text": "x"}]}}]
        if handback:
            recs.append({"type": "assistant", "message": {"role": "assistant", "model": model, "content": [
                {"type": "tool_use", "name": "SubagentHandback", "input": {"message": report}}]}})
        if tools is not None:                           # the tool list CC writes, and the report as a final text turn
            recs.insert(1, {"type": "api-request-shape", "shape": {"tools": [{"name": n} for n in tools]}})
            recs.append({"type": "assistant", "message": {"role": "assistant", "model": model, "stop_reason": "end_turn",
                                                          "content": [{"type": "text", "text": report}]}})
        with open(os.path.join(self.dir, f"agent-{agent}.jsonl"), "w", encoding="utf-8") as f:
            f.write("\n".join(json.dumps(r) for r in recs) + "\n")
        if meta is not None:
            with open(os.path.join(self.dir, f"agent-{agent}.meta.json"), "w") as f:
                json.dump(meta, f)

    def launched(self, led, at, cid="c1", rnd=1):
        return led.add("reviewer_launched", cid, at=at, round=rnd, revision=1, launcher="x", vote=True)

    def test_r21_reconciled_repairs_verdict(self):
        led = Led().pending()
        self.launched(led, T0 + 11)
        self.transcript("ag1", prompt_for(led, now=NOW + 200), section())
        now = NOW + 200
        specs = L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir)
        self.assertEqual(kinds(specs), ["verdict", "reconciled"])
        self.assertEqual((data(specs, "verdict")["seat"], data(specs, "verdict")["prompt_ok"], data(specs, "verdict")["model"]),
                         ("ag1", True, "claude-opus-4"))
        self.assertEqual(data(specs, "reconciled"), {"outcome": "recovered", "agent_id": "ag1", "round": 1, "revision": 1})
        apply(led, specs)
        self.assertEqual(L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir), [])

    def test_r21_none_found_once(self):
        led = Led().pending()
        self.launched(led, T0 + 11)
        now = NOW + 200
        specs = L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir)
        self.assertEqual([(s[0], s[3]["outcome"]) for s in specs], [("reconciled", "none_found")])
        apply(led, specs)
        self.assertEqual(L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir), [])

    def test_r21_not_due_before_reconcile_s(self):
        led = Led().pending()
        self.launched(led, NOW - 30)
        self.assertEqual(L.reconcile(None, SESSION, led.fold(), NOW, led.rows, self.dir), [])

    def touch(self, agent, mtime):
        path = os.path.join(self.dir, f"agent-{agent}.jsonl")
        os.utime(path, (mtime, mtime))
        return path

    def test_r21_a_stale_transcript_without_a_final_report_is_lost(self):
        led = Led().pending()
        self.launched(led, T0 + 11)
        now = NOW + 200
        self.transcript("ag1", prompt_for(led, now=now), section(), handback=False)
        self.touch("ag1", now - 200)                     # untouched for longer than reconcile_s: the reviewer died
        specs = L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir)
        self.assertEqual([(s[0], s[3]["outcome"]) for s in specs], [("reconciled", "none_found")])

    def test_r21_headless_final_text_is_repaired_only_without_the_tool(self):
        """A reviewer never given SubagentHandback (headless): its final text turn is its report. With the tool offered the
        same text is prose only: none_found, as before."""
        now = NOW + 200
        for tools, want in ((["Read"], ["verdict", "reconciled"]), (["Read", "SubagentHandback"], ["reconciled"])):
            led = Led().pending()
            self.launched(led, T0 + 11)
            self.transcript("ag1", prompt_for(led, now=now), section(), handback=False, tools=tools)
            self.touch("ag1", now - 200)
            self.assertEqual(kinds(L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir)), want, tools)

    def test_r21_a_running_reviewer_is_not_declared_lost(self):
        """R1-A-7: a transcript with no SubagentHandback that is still being written (modified within reconcile_s) is a
        reviewer that is running: no final none_found row, so its own stop (or a later scan) can still repair the answer."""
        led = Led().pending()
        self.launched(led, T0 + 11)
        now = NOW + 200
        self.transcript("ag1", prompt_for(led, now=now), section(), handback=False)
        self.touch("ag1", now - 10)
        self.assertEqual(L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir), [])
        self.transcript("ag1", prompt_for(led, now=now), section(), handback=True)       # it finishes: the next scan repairs it
        self.touch("ag1", now - 5)
        specs = L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir)
        self.assertEqual(kinds(specs), ["verdict", "reconciled"])
        self.assertEqual(data(specs, "reconciled")["outcome"], "recovered")

    def test_r21_the_scan_cap_keeps_the_newest_transcripts_not_the_first_names(self):
        """R1-A-5 and R1-B-2: the cap on a scan is a cap on AGE. Agent ids are random hex with no order, so a name-ordered cap
        leaves a due reviewer out arbitrarily and the final none_found row then makes the miss permanent."""
        led = Led().pending()
        self.launched(led, T0 + 11)
        now = NOW + 200
        old_cap, L.SUBAGENT_FILES_MAX = L.SUBAGENT_FILES_MAX, 10
        self.addCleanup(setattr, L, "SUBAGENT_FILES_MAX", old_cap)
        for i in range(30):                              # 30 transcripts of other reviewers, all newer than the launch
            self.transcript(f"a{i:02d}", "claim_ids: c9\nround: 1\n", "x", handback=False)
            self.touch(f"a{i:02d}", 5000 + i)
        self.transcript("zz-real", prompt_for(led, now=now), section())          # sorts after every junk name, newest of all
        self.touch("zz-real", 9000)
        specs = L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir)
        self.assertEqual(kinds(specs), ["verdict", "reconciled"])
        self.assertEqual(data(specs, "reconciled")["agent_id"], "zz-real")
        # the due reviewer's transcript is the OLDEST of 31: it is outside the cap, so the scan cannot say none_found
        self.touch("zz-real", 4000)
        self.assertEqual(L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir), [])
        # a file older than the earliest due launch cannot be its answer: it is not looked at and it does not use up the cap
        for i in range(30):
            self.touch(f"a{i:02d}", 100 + i)
        self.touch("zz-real", 4000)
        specs = L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir)
        self.assertEqual(kinds(specs), ["verdict", "reconciled"])
        os.unlink(os.path.join(self.dir, "agent-zz-real.jsonl"))
        specs = L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir)   # nothing newer: scanned in full, none_found
        self.assertEqual([(s[0], s[3]["outcome"]) for s in specs], [("reconciled", "none_found")])

    def test_r21_other_agent_type_meta_is_skipped(self):
        led = Led().pending()
        self.launched(led, T0 + 11)
        now = NOW + 200
        self.transcript("ag1", prompt_for(led, now=now), section(), meta={"agentType": "check"})
        specs = L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir)
        self.assertEqual(kinds(specs), ["reconciled"])

    def test_r21_missing_directory_and_junk_files(self):
        led = Led().pending()
        self.launched(led, T0 + 11)
        now = NOW + 200
        with open(os.path.join(self.dir, "agent-bad.jsonl"), "wb") as f:
            f.write(b"\xff\xfe\x00 not json\n" + b"[" * 100000)
        specs = L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir)       # listed in full, junk only: none_found
        self.assertEqual(kinds(specs), ["reconciled"])
        # a directory that cannot be listed was not scanned: no final row, the key stays due (R2-A-1)
        self.assertEqual(L.reconcile(None, SESSION, led.fold(now), now, led.rows, os.path.join(self._tmp.name, "nope")), [])
        for d in (None, 5, "", ["x"]):                   # not a directory name: nothing can be scanned, so nothing is final
            self.assertEqual(L.reconcile(None, SESSION, led.fold(now), now, led.rows, d), [])

    def test_r2_a1_an_unlistable_directory_is_not_a_scanned_one(self):
        """R2-A-1: `newest_names` raising (permission, a file in place of the directory, a value that is not a path) used to give an
        empty, fully scanned candidate set, so every due key got a final `none_found` row the fold treats as answered."""
        led = Led().pending()
        self.launched(led, T0 + 11)
        now = NOW + 200
        afile = os.path.join(self._tmp.name, "afile")
        open(afile, "w").close()
        self.assertEqual(L.reconcile(None, SESSION, led.fold(now), now, led.rows, afile), [])
        for exc in (OSError("EACCES"), TypeError("x"), ValueError("embedded null byte")):
            def boom(*_a, _e=exc, **_k):
                raise _e
            old, L.IO.newest_names = L.IO.newest_names, boom
            try:
                self.assertEqual(L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir), [], repr(exc))
            finally:
                L.IO.newest_names = old
        specs = L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir)      # listable again: the key is still due
        self.assertEqual([(s[0], s[3]["outcome"]) for s in specs], [("reconciled", "none_found")])

    def test_r2_a1_a_candidate_that_cannot_be_read_in_full_is_not_a_scanned_one(self):
        """R2-A-1 (same class, found by the sweep): a transcript that cannot be opened, or one that names a due key and is
        over the read bound, may hold the answer, so the scan is incomplete and writes no final none_found."""
        led = Led().pending()
        self.launched(led, T0 + 11)
        now = NOW + 200
        self.transcript("ok", prompt_for(led, now=now), section(), handback=False)
        self.touch("ok", now - 150)                      # a dead reviewer with no report: lost, so none_found would be final
        self.assertEqual([(s[0], s[3]["outcome"]) for s in L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir)],
                         [("reconciled", "none_found")])
        fifo = os.path.join(self.dir, "agent-zfifo.jsonl")
        os.mkfifo(fifo)
        self.assertEqual(L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir), [])      # a FIFO: never opened, not final
        os.unlink(fifo)
        os.mkdir(fifo)
        self.assertEqual(L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir), [])      # a directory
        os.rmdir(fifo)
        self.assertEqual(len(L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir)), 1)
        self.transcript("big", prompt_for(led, now=now), section())          # names the due key, has a report
        self.touch("big", now - 150)
        old, REC.TRANSCRIPT_MAX_BYTES = REC.TRANSCRIPT_MAX_BYTES, 10
        try:
            specs = L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir)
            self.assertEqual([(s[0], s[3]) for s in specs], [("hook_gap", {"kind": "hold_not_judged", "what": "transcript_oversize"})])   # over the bound: unread, not final, and one gap row says so (N4)
            self.assertEqual([s for s in specs if s[0] in ("verdict", "reconciled")], [])
        finally:
            REC.TRANSCRIPT_MAX_BYTES = old
        specs = L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir)
        self.assertEqual(kinds(specs), ["verdict", "reconciled"])

    def _many_transcripts(self, led, n, size_pad=0):
        for i in range(n):
            self.transcript(f"m{i:02d}", prompt_for(led, now=NOW + 200), section(), handback=False)
            self.touch(f"m{i:02d}", NOW - 100 - i)              # untouched for longer than reconcile_s, so none counts as a running reviewer

    def test_r2_b1_the_scan_stops_at_its_wall_clock_budget_and_is_then_not_final(self):
        """R2-B-1: `reconcile` runs under the session lock, whose waiters give up after `lock_wait_s`: the scan has a wall budget,
        and a scan that ran out of it is incomplete (no final none_found), like one that hit the file cap."""
        self.assertLess(L.RECONCILE_WALL_S, S.const("lock_wait_s"))
        led = Led().pending()
        self.launched(led, T0 + 11)
        now = NOW + 200
        self._many_transcripts(led, 8)
        reads, real = [], REC.transcript_facts
        clock = {"t": 0.0}

        def facts(path):
            reads.append(path)
            clock["t"] += 1.0                                    # each transcript "takes" a second
            return real(path)
        old_f, old_c = REC.transcript_facts, L._monotonic
        REC.transcript_facts, L._monotonic = facts, lambda: clock["t"]
        try:
            specs = L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir)
        finally:
            REC.transcript_facts, L._monotonic = old_f, old_c
        self.assertEqual(specs, [])                              # budget spent: not final
        self.assertEqual(len(reads), int(L.RECONCILE_WALL_S) + 1)      # the clock passes the budget after this many reads
        self.assertLess(len(reads), 8)
        # an answering transcript inside the budget is still repaired when the budget is not exhausted
        specs = L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir)
        self.assertEqual([(s[0], s[3]["outcome"]) for s in specs], [("reconciled", "none_found")])

    def test_r2_b1_the_scan_stops_at_its_byte_budget_and_is_then_not_final(self):
        led = Led().pending()
        self.launched(led, T0 + 11)
        now = NOW + 200
        self._many_transcripts(led, 6)
        size = os.path.getsize(os.path.join(self.dir, "agent-m00.jsonl"))
        reads = []
        real = REC.transcript_report

        def report(path):
            reads.append(path)
            return real(path)
        old_b, old_r = L.RECONCILE_BYTES_MAX, REC.transcript_report
        L.RECONCILE_BYTES_MAX, REC.transcript_report = size * 3 - 1, report      # one head and one report fit, the second head does not
        try:
            specs = L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir)
        finally:
            L.RECONCILE_BYTES_MAX, REC.transcript_report = old_b, old_r
        self.assertEqual(specs, [])
        self.assertLess(len(reads), 6)
        self.assertGreaterEqual(len(reads), 1)
        # the same directory under the real budget is scanned in full
        specs = L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir)
        self.assertEqual([(s[0], s[3]["outcome"]) for s in specs], [("reconciled", "none_found")])
        # the head of a transcript that names nothing due counts against the budget too (no report is read for it)
        for f in os.listdir(self.dir):
            os.unlink(os.path.join(self.dir, f))
        other = Led().pending("c9")
        for i in range(6):
            self.transcript(f"u{i:02d}", prompt_for(other, ("c9",), now=NOW + 200), section("c9"), handback=False)
            self.touch(f"u{i:02d}", NOW - 100 - i)
        size = os.path.getsize(os.path.join(self.dir, "agent-u00.jsonl"))
        old_b, L.RECONCILE_BYTES_MAX = L.RECONCILE_BYTES_MAX, size * 3 - 1
        try:
            self.assertEqual(L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir), [])
        finally:
            L.RECONCILE_BYTES_MAX = old_b
        # the report of a transcript that names a due key counts in full: its head fits, head plus report do not
        for f in os.listdir(self.dir):
            os.unlink(os.path.join(self.dir, f))
        self.transcript("w00", prompt_for(led, now=now), section())
        self.touch("w00", NOW - 100)
        size = os.path.getsize(os.path.join(self.dir, "agent-w00.jsonl"))
        old_b, L.RECONCILE_BYTES_MAX = L.RECONCILE_BYTES_MAX, size * 2 - 1
        try:
            self.assertEqual(L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir), [])
        finally:
            L.RECONCILE_BYTES_MAX = old_b
        self.assertEqual(kinds(L.reconcile(None, SESSION, led.fold(now), now, led.rows, self.dir)), ["verdict", "reconciled"])

    def test_r10_reconcile_finds_header_without_dispatch(self):
        led = Led().declare("c1")
        self.transcript("ag1", prompt_for(led), section())
        specs = L.reconcile(None, SESSION, led.fold(), NOW, led.rows, self.dir)
        self.assertEqual(kinds(specs), ["hook_gap"])
        self.assertEqual(specs[0][3]["what"], "c1 revision 1 round 1")

    def test_recorder_runs_reconcile_on_its_own_state_and_does_not_double_write(self):
        led = Led().pending()
        self.launched(led, T0 + 11)
        now = NOW + 200
        p = prompt_for(led, now=now)
        self.transcript("a2", p, section())             # the transcript of the very reviewer that is stopping now
        v = view(led, section(), prompt=p, subagents_dir=self.dir)
        _r, specs = decide(led, v, now, reconcile=L.reconcile)
        self.assertEqual(kinds(specs).count("verdict"), 1)
        self.assertNotIn("reconciled", kinds(specs)[:0] or [])      # the key is answered by the live row: nothing to reconcile
        self.assertEqual([s for s in specs if s[0] == "reconciled"], [])

    def test_record_decision_does_no_io_unless_a_reconcile_is_injected(self):
        """R1-A-6: the decision is pure; a `subagents_dir` in the view is read only through the injected reconcile (the hook
        shell passes `L.reconcile`; the funnel replay and the differential pass nothing)."""
        from unittest import mock
        led = Led().pending()
        self.launched(led, T0 + 11)
        now = NOW + 200
        self.transcript("ag1", prompt_for(led, now=now), section())
        v = view(led, section(), agent="a2", subagents_dir=self.dir)
        boom = AssertionError("record_decision touched the file system")
        with mock.patch("os.scandir", side_effect=boom), mock.patch("os.listdir", side_effect=boom), \
                mock.patch("os.stat", side_effect=boom):
            r, specs = REC.record_decision(v, led.rows, led.fold(now), now, None)
        self.assertEqual((r["decision"], kinds(specs)), ("record", ["verdict"]))
        calls = []
        for sub, n in ((self.dir, 1), ("", 0), (None, 0), (5, 0)):
            calls.clear()
            REC.record_decision(dict(v, subagents_dir=sub), led.rows, led.fold(now), now, None,
                                lambda *a: calls.append(a) or [])
            self.assertEqual(len(calls), n, repr(sub))
            if n:
                self.assertEqual(calls[0][-1], sub)
        extra = ("reconciled", "c1", "s1:main", {"agent_id": "zz", "outcome": "none_found", "round": 1, "revision": 1}, now)
        specs = REC.record_decision(v, led.rows, led.fold(now), now, None, lambda *a: [extra])[1]
        self.assertEqual(kinds(specs), ["verdict", "reconciled"])        # what the injected scan returns is appended


class TestParserAndReaders(unittest.TestCase):
    def test_parser_shapes(self):
        rep = section("c1") + section("`c2`", "REFUTE")
        got = R.parse_reviewer_report(rep)
        self.assertEqual([(g[0], g[1], g[3]) for g in got], [("c1", "CONFIRM", True), ("c2", "REFUTE", True)])
        self.assertEqual(got[1][2]["scope"], "core")

    def test_parser_totality(self):
        huge = "### Claim ID: c1\n### Verdict\nCONFIRM\n" + "x" * (R.REPORT_MAX_CHARS * 2)
        many = "".join(section(f"c{i}") for i in range(R.MAX_SECTIONS * 3))
        for text in (None, 5, b"x", [], "", "\x00\xff\ud800", "### Claim ID:", "### Claim ID:\n### Verdict\n", huge, many,
                     "### Claim ID: c1\n### Verdict\n" + "9" * 5000, "### Claim ID: c1\n### Finding\nscope: " + "١" * 50):
            out = R.parse_reviewer_report(text)
            self.assertIsInstance(out, list)
            self.assertLessEqual(len(out), R.MAX_SECTIONS)
        self.assertEqual(len(R.parse_reviewer_report(many)), R.MAX_SECTIONS)

    def test_record_decision_totality_over_odd_views(self):
        led = Led().pending()
        for v in (None, 5, [], {}, {"agent_type": "claim-reviewer"}, {"agent_type": "claim-reviewer", "session_id": "s1"},
                  view(led, None), view(led, 5), view(led, section(), prompt=5), view(led, section(), model=5),
                  view(led, section(), model="m" * 5000), view(led, section(), agent="a" * 5000),
                  view(led, section("c" * 5000)), view(led, section(), subagents_dir=5)):
            r, specs = REC.record_decision(v, led.rows, led.fold(), NOW, None)
            self.assertIn(r["decision"], ("none", "record", "flag_off", "fail_open"))
            self.assertIsInstance(specs, list)
        _r, specs = decide(led, view(led, section(), agent="a" * 5000, model="m" * 5000))
        d = data(specs, "verdict")
        self.assertLessEqual(len(d["seat"]), REC.SEAT_MAX_CHARS)
        self.assertLessEqual(len(d["model"]), REC.MODEL_MAX_CHARS)

    def test_transcript_facts(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.jsonl")

            def write(recs, raw=None):
                with open(p, "wb") as f:
                    f.write(raw if raw is not None else ("\n".join(json.dumps(r) for r in recs) + "\n").encode())

            write([{"type": "user", "message": {"content": [{"type": "tool_result", "content": "x"}]}},
                   {"type": "user", "message": {"content": [{"type": "text", "text": "the prompt"}]}},
                   {"type": "assistant", "message": {"model": "m1", "content": []}}])
            self.assertEqual(REC.transcript_facts(p), ("the prompt", "m1"))
            write([{"type": "user", "message": {"content": "plain"}}])
            self.assertEqual(REC.transcript_facts(p), ("plain", None))
            write(None, raw=b"")
            self.assertEqual(REC.transcript_facts(p), (None, None))
            write(None, raw=b"\xff\xfe garbage\n" + b'{"type":"user","message":{"content":"ok"}}\n')
            self.assertEqual(REC.transcript_facts(p), ("ok", None))
            write(None, raw=b'{"type":"user","message":{"content":"whole"}}')      # no newline: a whole file keeps its last line (R1-A-4)
            self.assertEqual(REC.transcript_facts(p), ("whole", None))
            write(None, raw=(b"[" * 200000) + b"\n" + b'{"type":"user","message":{"content":1e999999}}\n')
            self.assertEqual(REC.transcript_facts(p), (None, None))
            write(None, raw=b'{"type":"user","message":{"content":"' + b"x" * (REC.HEAD_MAX_BYTES * 2) + b'"}}\n')
            self.assertEqual(REC.transcript_facts(p), (None, None))
            self.assertEqual(REC.transcript_facts(os.path.join(d, "missing")), (None, None))
            self.assertEqual(REC.transcript_facts(d), (None, None))
            self.assertEqual(REC.transcript_facts(None), (None, None))
            os.mkfifo(os.path.join(d, "fifo"))
            self.assertEqual(REC.transcript_facts(os.path.join(d, "fifo")), (None, None))

    def test_the_first_user_record_and_the_first_model_win(self):
        """R1-C-2: a later user message never replaces the reviewer prompt (it decides prompt_ok), a later assistant record never
        replaces the model; a non-string or blank model is skipped, not recorded and not an error."""
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.jsonl")

            def write(recs):
                with open(p, "w") as f:
                    f.write("\n".join(json.dumps(r) for r in recs) + "\n")

            def user(t):
                return {"type": "user", "message": {"content": t}}

            def asst(m):
                return {"type": "assistant", "message": {"model": m, "content": []}}

            write([user("first prompt"), user("second prompt"), asst("m1"), asst("m2")])
            self.assertEqual(REC.transcript_facts(p), ("first prompt", "m1"))
            write([asst("m1"), user("p"), asst("m2")])
            self.assertEqual(REC.transcript_facts(p), ("p", "m1"))
            write([user("p"), asst(5), asst("   "), asst(None), asst("m3"), asst("m4")])
            self.assertEqual(REC.transcript_facts(p), ("p", "m3"))
            write([user("p"), asst(5), asst(["x"])])
            self.assertEqual(REC.transcript_facts(p), ("p", None))
            write([asst("m1"), asst("m2"), user("p")])            # the model of the FIRST assistant record, even before the prompt
            self.assertEqual(REC.transcript_facts(p), ("p", "m1"))
            write([{"type": "user", "message": {"content": [{"type": "tool_result", "content": "r"},
                                                              {"type": "text", "text": "echoed tool text"}]}}, user("the prompt")])
            self.assertEqual(REC.transcript_facts(p), ("the prompt", None))      # a tool_result record is never the prompt

    def test_a_whole_file_keeps_its_last_line_and_a_cut_head_drops_it(self):
        """R1-A-4: `transcript_report` reads the whole file (no cut): a SubagentHandback on the last line without a newline is
        found; only a head that the read bound cut (`cut`) loses its last line."""
        rec = {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "SubagentHandback",
                                                              "input": {"message": "the report"}}]}}
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "agent-x.jsonl")
            with open(p, "wb") as f:
                f.write(json.dumps({"type": "user", "message": {"content": "p"}}).encode() + b"\n" + json.dumps(rec).encode())
            self.assertEqual(REC.transcript_report(p), "the report")
        raw = b'{"a": 1}\n{"b": 2}'
        self.assertEqual(list(REC._records(raw)), [{"a": 1}, {"b": 2}])
        self.assertEqual(list(REC._records(raw, None, True)), [{"a": 1}])
        self.assertEqual(list(REC._records(raw + b"\n", None, True)), [{"a": 1}, {"b": 2}])

    def test_parser_normalises_verdict_markup_keys_values_and_detail_lines(self):
        """R1-C-1: marked-up and lower-case verdicts, upper-case and bulleted finding keys, marked-up values, a multi-line detail,
        a stray line between the finding lines, the first of a repeated heading, and a blank claim id."""
        rep = ("### Claim ID: c1\n### Verdict\n**`refute`.**\n### Finding\n- SCOPE: `Core`.\n* Impact: **PART**\n  cost: m\n"
               "a stray line of prose\nDETAIL: first line\n  continued here\n\n  and here\n"
               "### Reasoning\nreason one\n### Reasoning\nreason two\n### Verdict\nCONFIRM\n")
        got = R.parse_reviewer_report(rep)
        self.assertEqual(len(got), 1)
        cid, verdict, finding, ok, reason = got[0]
        self.assertEqual((cid, verdict, ok, reason), ("c1", "REFUTE", True, "reason one"))
        self.assertEqual(finding, {"scope": "core", "impact": "part", "cost": "M", "detail": "first line continued here and here"})
        for bad in ("### Finding\nscope: core\nimpact: part\ncost: M\ndetail:   \n",         # a blank detail
                    "### Finding\nscope: core\nimpact: part\ncost: XL\ndetail: d\n",         # a value outside the enum
                    "### Finding\nscope: core\nimpact: part\ndetail: d\n"):                   # a missing line
            self.assertIsNone(R.parse_reviewer_report("### Claim ID: c1\n### Verdict\nREFUTE\n" + bad)[0][2], bad)
        self.assertEqual([g[0] for g in R.parse_reviewer_report("### Claim ID: \n### Verdict\nCONFIRM\n### Claim ID: c2\n"
                                                                "### Verdict\nREFUTE\n")], ["c2"])
        self.assertEqual(R.parse_reviewer_report("### Claim ID: c1\n### Verdict\nCONFIRM | REFUTE | INSUFFICIENT\n")[0][1:4],
                         (None, None, False))
        first = R.parse_reviewer_report("### Claim ID: c1\n### Verdict\nREFUTE\n### Finding\nscope: core\nimpact: part\ncost: M\n"
                                        "scope: wording\ndetail: d\n")[0][2]
        self.assertEqual(first["scope"], "core")                 # the first line of a key counts

    def test_line_patterns_are_linear_in_the_length_of_a_line(self):
        """R1-B-1: a line of blanks costs time linear in its length for every line pattern of the parser (the old
        `[ \\t]*[-*]?[ \\t]*` and `(.*?)[ \\t]*$` were quadratic: 20000 blanks took 7.5 s). Run in a subprocess with a timeout,
        so a regression fails here instead of hanging the suite."""
        import subprocess
        code = ("import sys; sys.path.insert(0, %r); import _claim_render as R\n"
                "n = 400000; ws = ' ' * n + 'x'; tb = '\\t' * n + 'x'; mix = ' \\t' * n + 'x'\n"
                "for t in (ws, tb, mix):\n"
                "    R._FINDING_LINE.match(t); R._FINDING_LINE.match('- ' + t); R._FINDING_LINE.match('scope' + t)\n"
                "    R._CLAIM_ID_LINE.match('### Claim ID:' + t); R._CLAIM_ID_LINE.match('###' + t); R._HEADING_LINE.match('###' + t)\n"
                "    R.parse_reviewer_report('### Claim ID: a\\n### Finding\\n' + t + '\\n' + t)\n") % HOOKS_DIR
        subprocess.run([sys.executable, "-I", "-B", "-c", code], timeout=30, check=True)


class TestRound2Strength(unittest.TestCase):
    """R2-C-1 to R2-C-4: tests that kill the mutant classes round 2 found alive (the `only` restriction of the repair path, the
    R-22 duplicate guard, the transcript readers and the reason and model normalisation, the parser boundaries). Every
    assertion here fails under at least one AST mutant of the line it names (`evidence/fix-passes/mutation-*.json`)."""

    def specs(self, led, report, only, prompt="auto", agent="a2", **kw):
        v = view(led, report, prompt=prompt, agent=agent, **kw)
        return REC.section_specs(v, led.rows, led.fold(), NOW, only=only)

    def test_r2_c1_only_restricts_every_branch_but_the_gap_row(self):
        led = Led().pending()
        p = prompt_for(led)
        everything = {("c1", 1, 1)}
        unknown = section("c9")
        for only, label in ((set(), "empty only"), ({("c2", 1, 1)}, "another claim"), ({("c1", 2, 1)}, "another revision"),
                            ({("c1", 1, 2)}, "another round")):
            # R-08: an id that is no claim of the session
            self.assertEqual(self.specs(led, unknown, only)[0], [], "R-08 " + label)
            # R-22: a prompt that cannot be proved: audit-only, never a repair
            self.assertEqual(self.specs(led, section(), only, prompt=None)[0], [], "R-22 " + label)
            # R-07: a header revision that is not the claim's current one
            self.assertEqual(self.specs(led, section(), only, prompt=p.replace("revision 1", "revision 9"))[0], [], "R-07 " + label)
            # a section of a claim whose key is not in `only`
            self.assertEqual(self.specs(led, section(), only)[0], [], "verdict " + label)
        # without `only` every one of them writes its row; with the key in `only` the verdict is written
        self.assertEqual([s[0] for s in self.specs(led, unknown, None)[0]], ["unmatched", "verdict"])    # and c1's header id has no section
        self.assertEqual([s[0] for s in self.specs(led, section(), None, prompt=None)[0]], ["verdict"])
        self.assertEqual([s[0] for s in self.specs(led, section(), None, prompt=p.replace("revision 1", "revision 9"))[0]], ["unmatched"])
        got, outcome = self.specs(led, section(), everything)
        self.assertEqual(([s[0] for s in got], outcome), (["verdict"], {"c1": ["verdict"]}))
        # the gap row of a header for a round no dispatch opened is the one thing `only` does not hold back (reconcile asks for it)
        rnd2 = led.fold().dossier  # noqa: F841 (the claim has only round 1 open)
        p2 = prompt_for(led, rnd=2)
        got, outcome = self.specs(led, section(), set(), prompt=p2)
        self.assertEqual(([s[0] for s in got], outcome), (["hook_gap"], {"c1": ["gap"]}))

    def test_r2_c2_a_second_stop_with_an_unproved_prompt_writes_nothing(self):
        """R-22 key (claim, seat): the same unreadable-transcript report delivered twice is one audit row; another seat is another row."""
        led = Led().pending()
        v = view(led, section(), prompt=None, model=None)
        _r, first = decide(led, v)
        self.assertEqual(kinds(first), ["verdict"])
        apply(led, first)
        self.assertEqual(decide(led, v)[1], [])
        _r, other = decide(led, view(led, section(), prompt=None, model=None, agent="a3"))
        self.assertEqual(kinds(other), ["verdict"])
        self.assertEqual(data(other, "verdict")["seat"], "a3")

    def test_r2_c3_audit_row_shapes_without_a_seat_a_header_or_a_reason(self):
        led = Led().pending()
        _r, specs = decide(led, view(led, section("c9"), prompt="not a header", agent=None))
        self.assertEqual([(s[0], s[3]) for s in specs if s[0] == "unmatched"], [("unmatched", {"kind": "unknown_id"})])    # no seat, no round
        _r, specs = decide(led, view(led, section("c9"), agent="a2"))
        self.assertEqual([(s[0], s[3]) for s in specs if s[0] == "unmatched"], [("unmatched", {"kind": "unknown_id", "round": 1, "seat": "a2"})])
        _r, specs = decide(led, view(led, "### Claim ID: c1\n### Verdict\nREFUTE\n" + FINDING))               # no Reasoning heading
        self.assertNotIn("reason", data(specs, "verdict"))
        _r, specs = decide(led, view(led, "### Claim ID: c1\n### Verdict\nREFUTE\n### Reasoning\n   \n" + FINDING, agent="a5"))
        self.assertNotIn("reason", data(specs, "verdict"))

    def _write(self, d, recs, raw=None):
        p = os.path.join(d, "agent-t.jsonl")
        with open(p, "wb") as f:
            f.write(raw if raw is not None else ("\n".join(json.dumps(r) for r in recs) + "\n").encode())
        return p

    def test_r2_c3_transcript_report_takes_only_a_string_handback_of_the_right_tool(self):
        def hb(msg, name="SubagentHandback", inp=True):
            return {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": name,
                                                                  "input": {"message": msg} if inp is True else inp}]}}
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(REC.transcript_report(self._write(d, [hb("first"), hb("last")])), "last")             # the last one wins
            self.assertEqual(REC.transcript_report(self._write(d, [hb("real"), hb("other", name="Bash")])), "real")  # another tool's message
            self.assertEqual(REC.transcript_report(self._write(d, [hb("real"), hb(5)])), "real")                    # a non-string message
            self.assertEqual(REC.transcript_report(self._write(d, [hb("real"), hb(None, inp=["x"])])), "real")      # an input that is no object
            self.assertEqual(REC.transcript_report(self._write(d, [hb(None, inp=5)])), None)
            self.assertEqual(REC.transcript_report(self._write(d, [hb(None, inp={"other": "x"})])), None)
            self.assertEqual(REC.transcript_report(self._write(d, [{"type": "assistant", "message": {"content": [
                {"type": "text", "text": "x", "name": "SubagentHandback", "input": {"message": "from a text block"}}]}}])), None)
            self.assertIsNone(REC.transcript_report(self._write(d, [{"type": "assistant", "message": {"content": "str"}}])))

    def test_r2_c3_transcript_facts_text_blocks_blank_prompts_models_and_the_line_limit(self):
        def user(c, **kw):
            return {"type": "user", "message": {"content": c, **kw}}

        def asst(m):
            return {"type": "assistant", "message": {"model": m, "content": []}}
        with tempfile.TemporaryDirectory() as d:
            # only text blocks with a string text make the prompt (a block of another type, or text that is no string, is left out)
            p = self._write(d, [user([{"type": "text", "text": "one"}, {"type": "image", "text": "no"}, {"type": "text", "text": 5},
                                      "stray", {"type": "text", "text": "two"}])])
            self.assertEqual(REC.transcript_facts(p), ("one\ntwo", None))
            # a blank first user message is no prompt: the next one is
            p = self._write(d, [user("  \n "), user([{"type": "text", "text": "  "}]), user("real")])
            self.assertEqual(REC.transcript_facts(p), ("real", None))
            # the model is read from assistant records only, whatever else a record carries
            p = self._write(d, [user("p"), {"type": "user", "message": {"content": "second", "model": "user-model"}}, asst("m1")])
            self.assertEqual(REC.transcript_facts(p), ("p", "m1"))
            # an assistant record whose message is no object (or absent) is skipped, never an error
            p = self._write(d, [user("p"), {"type": "assistant", "message": 5}, {"type": "assistant"}, {"type": "assistant", "message": ["m"]},
                                asst("m2")])
            self.assertEqual(REC.transcript_facts(p), ("p", "m2"))
            # the model is one line of at most MODEL_MAX_CHARS
            p = self._write(d, [user("p"), asst("m\n" + "x" * 500)])
            first, model = REC.transcript_facts(p)
            self.assertEqual((first, len(model), model[:3]), ("p", REC.MODEL_MAX_CHARS, "m x"))
            # only HEAD_MAX_LINES records are looked at
            lines = [json.dumps({"type": "system"})] * REC.HEAD_MAX_LINES + [json.dumps(user("late")), json.dumps(asst("late-model"))]
            p = self._write(d, None, raw=("\n".join(lines) + "\n").encode())
            self.assertEqual(REC.transcript_facts(p), (None, None))
            lines = lines[2:]
            p = self._write(d, None, raw=("\n".join(lines) + "\n").encode())
            self.assertEqual(REC.transcript_facts(p), ("late", "late-model"))
        self.assertEqual(list(REC._records(b'{"a":1}\n{"b":2}\n{"c":3}\n', 2)), [{"a": 1}, {"b": 2}])
        self.assertEqual(list(REC._records(b'{"a":1}\n{"b":2}\n', None)), [{"a": 1}, {"b": 2}])

    def test_r2_c4_parser_boundaries_blank_lines_caps_headings_and_whitespace(self):
        P = R.parse_reviewer_report
        # blank lines (and whitespace-only or tab-indented ones) before the verdict token are skipped
        for body in ("\n\nCONFIRM", "   \n\t\nCONFIRM", "\t**CONFIRM**", "\n   \t CONFIRM \t"):
            self.assertEqual(P("### Claim ID: c1\n### Verdict\n" + body + "\n")[0][1:4], ("CONFIRM", None, True), repr(body))
        # only the first non-blank line is the verdict
        self.assertEqual(P("### Claim ID: c1\n### Verdict\n\nsure\nCONFIRM\n")[0][1], None)
        # a line is read to LINE_MAX_CHARS only (the rest of a long line is no part of the token), a report to REPORT_MAX_CHARS only
        long_ok = "CONFIRM" + " " * (R.LINE_MAX_CHARS + 10) + "tail"
        self.assertEqual(P("### Claim ID: c1\n### Verdict\n" + long_ok + "\n")[0][1], "CONFIRM")
        edge = "CONFIRM" + " " * (R.LINE_MAX_CHARS - 7)
        self.assertEqual(len(edge), R.LINE_MAX_CHARS)
        self.assertEqual(P("### Claim ID: c1\n### Verdict\n" + edge + "x\n")[0][1], "CONFIRM")
        head = "### Claim ID: c1\n### Verdict\nCONFIRM\n### Reasoning\n"
        pad = "x" * (R.REPORT_MAX_CHARS - len(head) - 1) + "\n"
        self.assertEqual([g[0] for g in P(head + pad + "### Claim ID: c2\n### Verdict\nCONFIRM\n")], ["c1", "c2"])    # R4-A-4: the tail is read too
        self.assertEqual([g[0] for g in P(head + "x" * R.REPORT_MAX_CHARS + "\n### Claim ID: c3\n### Verdict\nCONFIRM\n")], ["c1", "c3"])
        self.assertEqual([g[0] for g in P(head + "\n" + "### Claim ID: c2\n### Verdict\nCONFIRM\n")], ["c1", "c2"])
        # headings: a trailing colon, blanks around it, a repeated heading in another case
        for h in ("Verdict:", "Verdict: ", "Verdict :", "  VERDICT  ", "verdict\t:\t"):
            self.assertEqual(P(f"### Claim ID: c1\n###  {h}\nREFUTE\n")[0][1], "REFUTE", repr(h))
        # a claim id line is only an id: a stray line between it and the first heading belongs to no section part
        self.assertEqual(P("### Claim ID: c1\nstray text CONFIRM\n### Verdict\nREFUTE\n")[0][1:4], ("REFUTE", None, True))
        self.assertEqual(P("### Claim ID: `c1`\n### Verdict\nCONFIRM\n")[0][0], "c1")
        self.assertEqual(P("### Claim ID: \t<c1>\t\n### Verdict\nCONFIRM\n")[0][0], "c1")
        # the finding values are stripped of tabs as well as blanks
        f = P("### Claim ID: c1\n### Verdict\nREFUTE\n### Finding\nscope:\tcore\t\nimpact: part\t\ncost: M\t\ndetail: d\t\n")[0][2]
        self.assertEqual(f, {"scope": "core", "impact": "part", "cost": "M", "detail": "d"})

    def test_fa9_late_confirm_quorum_gives_pass(self):
        """FA9: the CONFIRM twin of r17: a late CONFIRM that completes the round-2 quorum of a claim in UNRESOLVED, AWAITING_MAIN or ORPHANED gives PASS."""
        r2 = T0 + 10 + T2
        seen = set()
        for now in (r2 + T2 + 100, r2 + T2 + T1 + 100, r2 + T2 + 2 * T1 + 100):
            led = Led().pending().verdict(seat="a1", verdict="CONFIRM")
            led.verdict(seat="b1", rnd=2, verdict="CONFIRM", at=r2 + 50)
            state = led.fold(now).claims["c1"].state
            seen.add(state)
            v = view(led, section("c1", "CONFIRM"), rnd=2, prompt=prompt_for(led, rnd=2, now=now), agent="late")
            _r, specs = decide(led, v, now)
            f2 = F.fold(L.pseudo_rows(led.rows, specs, now), now)
            self.assertEqual(f2.claims["c1"].state, "PASS", (now, state, kinds(specs)))
            self.assertIn("late_quorum", kinds(specs))
            self.assertEqual(data(specs, "late_quorum")["verdict"], "CONFIRM")
            self.assertEqual(data(specs, "late_quorum"), {"round": 2, "revision": 1, "seat": "late", "verdict": "CONFIRM"})
        self.assertEqual(seen, {"UNRESOLVED", "AWAITING_MAIN", "ORPHANED"})

    def test_fa10_round_two_opens_pending_round2_and_closes_on_quorum(self):
        """FA10: round 1 at the seat cap with split verdicts opens round 2 as PENDING with cause `round2`; a round-2 CONFIRM quorum then gives PASS."""
        fin = {"scope": "core", "impact": "part", "cost": "M", "detail": "x"}
        led = Led().pending().verdict(seat="a1", verdict="REFUTE", finding=fin).verdict(seat="a3", verdict="INSUFFICIENT")
        led.verdict(seat="a4")                           # three seats, no quorum: round 2 opens
        c = led.fold().claims["c1"]
        self.assertEqual((c.state, c.cause, c.round), ("PENDING", "round2", 2))
        led.verdict(seat="b1", rnd=2).verdict(seat="b2", rnd=2)
        c = led.fold().claims["c1"]
        self.assertEqual((c.state, c.round), ("PASS", 2))


if __name__ == "__main__":
    unittest.main()
