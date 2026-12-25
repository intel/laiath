#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Main-Stop hand-off notices (route, re-audit owner, debt transfer, block counter, successor=<id>, funnel ids),
REFUTED exclusion from main open lists, Stop view predicates (blocks_target, judged_current, lineage_room),
and the main-Stop hand-back fallback (once per owner+end-state, noclaim-release, stop_reason_max_chars cap).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_stop_refuted.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_stop_refuted.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
FIXTURES = os.path.join(TESTS_DIR, "fixtures", "claim_audit")
for p in (HERE, TESTS_DIR, FIXTURES):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)

import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402
import _claim_stop as ST  # noqa: E402
import claim_reference_model as M  # noqa: E402

SESSION = "s1"
MAIN = "s1:main"
AUTHOR = "s1:a1"
T0 = 10_000.0
FINDING = {
    1: {"scope": "wording", "impact": "none", "cost": "S", "detail": "minor wording"},
    2: {"scope": "core", "impact": "part", "cost": "S", "detail": "partial flaw"},
    3: {"scope": "core", "impact": "irreversible", "cost": "M", "detail": "critical flaw"},
}


class Led:
    def __init__(self):
        self.rows = []

    def add(self, kind, cid=None, at=T0, owner=MAIN, /, **data):
        self.rows.append({
            "seq": len(self.rows) + 1,
            "at": at,
            "kind": kind,
            "claim_id": cid,
            "owner": owner,
            "data": data,
        })
        return self

    def declared(self, cid, at=T0, owner=MAIN, task="t1", **kw):
        data = {
            "claim_kind": "other",
            "label": f"lbl-{cid}",
            "text": f"text of {cid}",
            "evidence": ["cmd:true"],
            "task": task,
        }
        data.update(kw)
        return self.add("declared", cid, at, owner, **data)

    def pending(self, cid, at=T0, owner=MAIN, **kw):
        self.declared(cid, at, owner, **kw)
        self.add("dispatched", cid, at + 1, owner, round=1)
        return self.add("reviewer_launched", cid, at + 1, owner, round=1, revision=1,
                        launcher="claim-audit-dispatcher", vote=True)

    def verdicts(self, cid, at, vs, sev=2, owner=MAIN, rnd=1, rev=1):
        for i, v in enumerate(vs):
            d = {"round": rnd, "revision": rev, "seat": f"s{i}", "verdict": v, "prompt_ok": True}
            if v != "CONFIRM":
                d["finding"] = FINDING[sev]
                d["reason"] = "checked"
            else:
                d["reason"] = "confirmed"
            self.add("verdict", cid, at + i, owner, **d)
        return self

    def fail(self, cid, sev=2, at=T0, owner=MAIN, **kw):
        self.pending(cid, at, owner, **kw)
        return self.verdicts(cid, at + 2, ["REFUTE", "REFUTE"], sev, owner)


def opt(name="fix-full", risk="LOW", income="FULL", cost="S", reversible=True):
    return {"option": name, "risk": risk, "income": income, "cost": cost, "reversible": reversible}


def rec(cid, chosen="fix-full", options=None, **kw):
    opts = options if options is not None else [opt(chosen)]
    return {"claim_id": cid, "options": opts, "chosen": chosen, **kw}


def carrier(*records):
    return "done\n```claim-decisions\n" + json.dumps({"claim_followups": list(records)}) + "\n```\n"


def stop(led, text="no block here", now=T0 + 600, env=None):
    fold = F.fold(led.rows, now)
    payload = {"session_id": SESSION, "last_assistant_message": text}
    return ST.stop_decision(payload, led.rows, fold, now, ks=(False, "", []), env=env or {},
                            carrier=ST.UNSET, root="/nonexistent")


def run(led, text="no block here", now=T0 + 600, env=None):
    res, specs = stop(led, text, now, env=env)
    led.rows = L.pseudo_rows(led.rows, specs, now)
    return res, specs, F.fold(led.rows, now)


def snapshot_model(m):
    return {
        f"c{c.cid}": (c.state, c.cause, c.round, c.quorate, c.sev, c.revision,
                      f"c{c.pass_superseded_by}" if c.pass_superseded_by else None, c.text)
        for c in m.claims.values()
    }


def snapshot_fold(f):
    return {
        cid: (c.state, c.cause, c.round, c.quorate, c.sev, c.revision, c.pass_superseded_by, c.text)
        for cid, c in f.claims.items()
    }


class TestMainStopNoticesAndView(unittest.TestCase):
    def test_main_notice_names_route_and_owner(self):
        # R1: author hold released at ceiling with author_released_unverified + handed_to_main
        led_r1 = Led().fail("c1", sev=2, at=T0, owner=AUTHOR)
        led_r1.add("author_released_unverified", None, T0 + 10, AUTHOR, cause="ceiling", claims=["c1"], stops=5)
        led_r1.add("handed_to_main", None, T0 + 10, AUTHOR, cause="ceiling", claims=["c1"])
        res_r1, _sp1, _f1 = run(led_r1, now=T0 + 20)
        self.assertEqual((res_r1["decision"], res_r1.get("kind")), ("block", "notice"))
        self.assertIn("route R1", res_r1["reason"])
        self.assertIn("re-audit owner: main", res_r1["reason"])
        self.assertIn("released unverified", res_r1["reason"])

        # R6: main-stop hand-off on main-owned failing claim
        led_r6 = Led().fail("c1", sev=2, at=T0, owner=MAIN)
        res_r6, _sp6, _f6 = run(led_r6, now=T0 + 20)
        self.assertEqual((res_r6["decision"], res_r6.get("kind")), ("block", "notice"))
        self.assertIn("route R6", res_r6["reason"])
        self.assertIn("re-audit owner: main", res_r6["reason"])

    def test_notice_shows_hg126_audit_keys(self):
        led = Led().fail("c1", sev=2, at=T0, owner=AUTHOR)
        led.add("author_released_unverified", None, T0 + 10, AUTHOR, cause="ceiling", claims=["c1"], stops=5,
                round=2, seat_verdicts=1, lost_seat=True)
        led.add("handed_to_main", None, T0 + 10, AUTHOR, cause="ceiling", claims=["c1"], round=2, seat_verdicts=1, lost_seat=True)
        res, _sp, _f = run(led, now=T0 + 20)
        self.assertIn("audit at release: round 2, seat verdicts 1, lost seat yes", res["reason"])

    def test_claim_decided_in_this_reply_gets_no_hold_line(self):
        # control: the same failing claim with no decision in the reply is held with a notice (so the test below is not vacuous)
        ctl = Led().fail("c1", sev=2, at=T0, owner=MAIN)
        res0, _sp0, _f0 = run(ctl, now=T0 + 20)
        self.assertEqual((res0["decision"], res0.get("kind")), ("block", "notice"))
        led = Led().fail("c1", sev=2, at=T0, owner=MAIN)
        res, _sp, _f = run(led, text=carrier(rec("c1")), now=T0 + 20)
        self.assertNotEqual(res.get("kind"), "notice")
        self.assertNotIn("block 1 of", res.get("reason", ""))
        self.assertNotIn("[notice]", res.get("reason", ""))

    def test_main_notice_block_counter_text(self):
        led = Led().fail("c1", sev=2, at=T0, owner=MAIN)
        for n in range(1, S.const("C3_main_blocks") + 1):
            res, _sp, _f = run(led, now=T0 + 600 + n)
            want_kind = "notice" if n == 1 else "reminder"
            self.assertEqual((res["decision"], res.get("kind")), ("block", want_kind))
            self.assertIn(f"block {n} of {S.const('C3_main_blocks')} for this claim", res["reason"])

    def test_main_notice_ids_line_names_funnel(self):
        led = Led().fail("c1", sev=2, at=T0, owner=MAIN, label="cache-bound")
        res, _sp, _f = run(led, now=T0 + 600)
        self.assertEqual(res["decision"], "block")
        self.assertIn("cache-bound -> c1", res["reason"])
        self.assertIn("`python3 .laiath/scripts/claim_funnel.py ids <task>` prints every label to id map", res["reason"])
        self.assertNotIn("id-" + "map", res["reason"])

    def test_fixfull_notice_names_successor(self):
        led = Led().fail("c1", sev=2, at=T0, owner=MAIN, downstream="check")
        run(led, now=T0 + 600)
        res, specs, fold = run(led, carrier(rec("c1", "fix-full")), now=T0 + 601)
        self.assertEqual(res["decision"], "allow")
        self.assertEqual(fold.claims["c1"].decided, "fix-full")
        self.assertIn("successor=<id>", res["notes"])
        self.assertTrue(any(s[0] == "exec_block" for s in specs))

        # With an actual successor linked, prints superseded instead of requiring successor=<id>
        led2 = Led().fail("c1", sev=2, at=T0, owner=MAIN, downstream="check")
        led2.pending("c2", at=T0 + 10, owner=MAIN, downstream="check")
        run(led2, now=T0 + 600)
        res2, _sp2, fold2 = run(led2, carrier(rec("c1", "fix-full", successor="c2")), now=T0 + 601)
        self.assertEqual(fold2.claims["c1"].state, "CORRECTED")
        self.assertIn("superseded by c2", res2["notes"])
        self.assertNotIn("successor=<id>", res2["notes"])

    def test_refuted_not_in_main_open_list(self):
        # Main refute decision closes c1 as REFUTED; c1 must not appear in open lists or fallback
        led = Led().fail("c1", sev=2, at=T0, owner=MAIN)
        led.add("decision", "c1", T0 + 10, MAIN, chosen="refute", winner="refute", accepted_risk=False,
                forced=False, containment="", revisit="", downstream_type=None,
                options=[{"option": "refute", "risk": "LOW", "income": "FULL", "cost": "S",
                          "reversible": True, "reason": "claim is false"}],
                rec_hash="a" * 16)
        res, specs, fold = run(led, now=T0 + 20)
        self.assertEqual(fold.claims["c1"].state, "REFUTED")
        self.assertEqual(res["decision"], "allow")
        self.assertEqual(specs, [])

        # Author refuted disposition also excludes REFUTED from open_items when another claim blocks
        led2 = Led().fail("c1", sev=2, at=T0, owner=AUTHOR)
        led2.add("closed_disposition", None, T0 + 10, AUTHOR,
                 dispositions=[{"claim_id": "c1", "finding_id": "f1.1.1", "action": "refuted", "ref": ""}],
                 state="done")
        led2.fail("c2", sev=2, at=T0 + 20, owner=MAIN)
        led2.fail("c3", sev=2, at=T0 + 30, owner=MAIN)
        led2.fail("c4", sev=2, at=T0 + 40, owner=MAIN)
        led2.fail("c5", sev=2, at=T0 + 50, owner=MAIN)
        led2.fail("c6", sev=2, at=T0 + 60, owner=MAIN)
        led2.fail("c7", sev=2, at=T0 + 70, owner=MAIN)
        res2, _sp2, fold2 = run(led2, now=T0 + 100)
        self.assertEqual(fold2.claims["c1"].state, "REFUTED")
        self.assertEqual(res2["decision"], "block")
        self.assertNotIn("claim c1", res2["reason"])

    def test_transfer_named_in_notice(self):
        led = Led().fail("c1", sev=2, at=T0, owner=AUTHOR, task="t42")
        led.add("author_released_unverified", None, T0 + 10, AUTHOR, cause="ceiling", claims=["c1"], stops=5)
        led.add("handed_to_main", None, T0 + 10, AUTHOR, cause="ceiling", claims=["c1"])
        res, _sp, fold = run(led, now=T0 + 20)
        self.assertEqual(fold.debt.get((MAIN, "t42")), 1)
        self.assertIn("transfer", res["reason"])
        self.assertIn("debt 1 moved to (s1:main, t42)", res["reason"])

    def test_stop_view_blocks_target(self):
        cap = S.const("C5_lineage_cap")
        rows = []

        # Build cases and check view() vs Fold predicates
        def view_for(led_obj, cid, now=T0 + 600):
            f = F.fold(led_obj.rows, now)
            st = ST._Stop(SESSION, now, f, led_obj.rows, [], False)
            return f, f.claims[cid], st.view(f.claims[cid])

        # 1. Blocking claim with live step hold -> blocks_target True
        l1 = Led().fail("c1", sev=3, at=T0, owner=MAIN, critical=True, downstream="implement")
        l1.add("hold_opened_step", "c1", T0 + 5, MAIN, type="implement", source="deny")
        f1, c1, v1 = view_for(l1, "c1", T0 + 20)
        self.assertTrue(v1["blocks_target"])
        self.assertEqual(v1["blocks_target"], f1.blocks_target(c1))

        # 2. Same claim after reversible step hold is released (c3) -> blocks_target False
        l2 = Led().fail("c1", sev=2, at=T0, owner=MAIN, critical=True, irrev=False, downstream="implement")
        l2.add("hold_opened_step", "c1", T0 + 5, MAIN, type="implement", source="deny")
        for n in range(1, S.const("C3_main_blocks") + 1):
            l2.add("main_block", "c1", T0 + 5 + n, MAIN, target="implement", n=n, cause="step_hold", headless=False)
        l2.add("hold_expired", "c1", T0 + 10, MAIN, type="implement", cause="c3")
        f2, c2, v2 = view_for(l2, "c1", T0 + 20)
        self.assertFalse(v2["blocks_target"])
        self.assertEqual(v2["blocks_target"], f2.blocks_target(c2))

        # 3. Same claim after irreversible step hold is dropped (c3) -> blocks_target False
        l3 = Led().fail("c1", sev=2, at=T0, owner=MAIN, critical=True, irrev=True, downstream="implement")
        l3.add("hold_opened_step", "c1", T0 + 5, MAIN, type="implement", source="deny")
        for n in range(1, S.const("C3_main_blocks") + 1):
            l3.add("main_block", "c1", T0 + 5 + n, MAIN, target="implement", n=n, cause="step_hold", headless=False)
        l3.add("hold_expired", "c1", T0 + 10, MAIN, type="implement", cause="c3")
        f3, c3, v3 = view_for(l3, "c1", T0 + 20)
        self.assertFalse(v3["blocks_target"])
        self.assertEqual(v3["blocks_target"], f3.blocks_target(c3))

        # 4. rev_exhausted -> blocks_target False
        l4 = Led().fail("c1", sev=2, at=T0, owner=MAIN, critical=True, downstream="implement")
        l4.add("hold_opened_step", "c1", T0 + 5, MAIN, type="implement", source="deny")
        l4.add("rev_exhausted", "c1", T0 + 10, MAIN, revision=1)
        f4, c4, v4 = view_for(l4, "c1", T0 + 20)
        self.assertFalse(v4["blocks_target"])
        self.assertEqual(v4["blocks_target"], f4.blocks_target(c4))

        # 5. judged_current: True after FAIL of current revision
        self.assertTrue(v1["judged_current"])
        self.assertEqual(v1["judged_current"], not F.Fold.never_judged(c1, current=True))

        # 6. judged_current: False for an amended revision with no re-audit
        l5 = Led().fail("c1", sev=2, at=T0, owner=MAIN)
        l5.add("amended", "c1", T0 + 10, MAIN, text="amended text of c1", reason="fix wording")
        f5, c5, v5 = view_for(l5, "c1", T0 + 20)
        self.assertFalse(v5["judged_current"])
        self.assertEqual(v5["judged_current"], not F.Fold.never_judged(c5, current=True))

        # 7. judged_current: False for an all-NOSEAT claim
        l6 = Led().pending("c1", at=T0, owner=MAIN)
        t_noseat = T0 + 1 + S.const("T2_round_s") + 5
        f6, c6, v6 = view_for(l6, "c1", t_noseat)
        self.assertFalse(v6["judged_current"])
        self.assertEqual(v6["judged_current"], not F.Fold.never_judged(c6, current=True))

        # 8. lineage_room: True when link_len <= C5_lineage_cap, False at cap
        l7 = Led().fail("c1", sev=2, at=T0, owner=MAIN, downstream="implement")
        for i in range(1, cap + 1):
            prev = f"c{i}"
            nxt = f"c{i + 1}"
            l7.add("decision", prev, T0 + 10 * i, MAIN, chosen="fix-full", winner="fix-full",
                   accepted_risk=False, forced=False, containment="", revisit="",
                   downstream_type=None, options=[opt("fix-full")], rec_hash=f"{i}" * 16)
            l7.fail(nxt, sev=2, at=T0 + 10 * i + 1, owner=MAIN, downstream="implement", succeeds=prev)
            if i == 1:
                f7_mid, c_mid, v_mid = view_for(l7, "c2", T0 + 25)
                self.assertTrue(v_mid["lineage_room"])
                self.assertEqual(v_mid["lineage_room"], f7_mid.lineage_room(c_mid))
        f7_cap, c_cap, v_cap = view_for(l7, f"c{cap + 1}", T0 + 100)
        self.assertFalse(v_cap["lineage_room"])
        self.assertEqual(v_cap["lineage_room"], f7_cap.lineage_room(c_cap))


class TestHandbackBlockText(unittest.TestCase):
    """ pin: the hand-back block text says each (owner, end state) is blocked once and that a stale hand-back needs no
    ladder decision (check-findings LOW `_claim_stop.py:69`)."""

    def test_handback_block_pair_text(self):
        for kind in ("handback_noted", "handback"):
            cause, fix = ST._block_pair(kind)
            self.assertIn("claim hand-back", cause)
            self.assertIn("blocked once", fix)
            self.assertIn("needs no ladder decision", fix)
            self.assertIn("stop again", fix)

    def test_sites_lists_handback(self):
        # check-findings LOW `_claim_ledger.py:890`: the handback site of `chain_break_gate` is a listed site
        self.assertIn("handback", L.SITES)


class TestMainStopFallback(unittest.TestCase):
    def test_fallback_once_per_owner_end_state(self):
        # 1. ORPHANED (non-blocking) for non-main author blocks once with handback_noted, then allows
        led = Led().declared("c1", at=T0, owner=AUTHOR)
        led.add("hold_opened_author", None, T0 + 1, AUTHOR, owner=AUTHOR, claims=["c1"])
        led.add("handed_to_main", None, T0 + 5, AUTHOR, cause="ceiling", claims=["c1"])
        res1, sp1, f1 = run(led, now=T0 + 10)
        self.assertEqual(f1.claims["c1"].state, "ORPHANED")
        self.assertEqual((res1["decision"], res1.get("kind")), ("block", "handback_noted"))
        self.assertIn("[claim-result] agent a1:", res1["reason"])
        self.assertIn("NOT RELIABLE", res1["reason"])
        noted_rows = [s for s in sp1 if s[0] == "handback_noted"]
        self.assertEqual([(s[3]["owner"], s[3]["state"]) for s in noted_rows], [(AUTHOR, "ORPHANED")])

        # Second Stop: deduped
        res2, sp2, _f2 = run(led, now=T0 + 15)
        self.assertEqual(res2["decision"], "allow")
        self.assertEqual(sp2, [])

        # REGISTERED / PENDING transitions print nothing and emit no handback_noted
        led_rp = Led().pending("c1", at=T0, owner=AUTHOR)
        # End hold without changing c1 out of PENDING? No, _hold_release moves seatless PENDING to ORPHANED;
        # a seated PENDING claim keeps state PENDING when hold ends via idle-after-report or closed_disposition
        led_rp.add("closed_disposition", None, T0 + 5, AUTHOR, dispositions=[], state="done")
        res_rp, sp_rp, f_rp = run(led_rp, now=T0 + 10)
        self.assertEqual(f_rp.claims["c1"].state, "PENDING")
        self.assertEqual(res_rp["decision"], "allow")
        self.assertFalse(any(s[0] == "handback_noted" for s in sp_rp))

        # Two new owners in one Stop -> one block listing both owners
        led2 = Led().declared("c1", at=T0, owner="s1:a1").declared("c2", at=T0 + 1, owner="s1:a2")
        led2.add("handed_to_main", None, T0 + 5, "s1:a1", cause="ceiling", claims=["c1"])
        led2.add("handed_to_main", None, T0 + 6, "s1:a2", cause="ceiling", claims=["c2"])
        res_two, sp_two, _ = run(led2, now=T0 + 10)
        self.assertEqual(res_two["decision"], "block")
        self.assertIn("[claim-result] agent a1:", res_two["reason"])
        self.assertIn("[claim-result] agent a2:", res_two["reason"])
        self.assertEqual({(s[3]["owner"], s[3]["state"]) for s in sp_two if s[0] == "handback_noted"},
                         {("s1:a1", "ORPHANED"), ("s1:a2", "ORPHANED")})

        # Replay a ledger holding a handback_noted row through _claim_fold and claim_reference_model -> equal fold state
        m = M.Model()
        mc = m.declare(T0, "a1", sev=2, text="text of c1")
        m.dispatch(T0 + 1, mc.cid)
        m.launch(T0 + 2, mc.cid)
        m.verdict(T0 + 3, mc.cid, 1, 0, "REFUTE")
        m.verdict(T0 + 4, mc.cid, 1, 1, "REFUTE")
        m.release_hold("a1")
        rled = Led().fail("c1", sev=2, at=T0, owner=AUTHOR)
        rled.add("handed_to_main", None, T0 + 5, AUTHOR, cause="ceiling", claims=["c1"])
        rled.add("handback_noted", None, T0 + 10, MAIN, owner=AUTHOR, state="AWAITING_MAIN")
        rf = F.fold(rled.rows, T0 + 15)
        m.expire(T0 + 15)
        self.assertEqual(rf.problems, [])
        self.assertTrue(any(k == "handback_noted" for _seq, k, _cid in rf.audit))
        self.assertEqual(snapshot_fold(rf), snapshot_model(m))

    def test_background_handback_reaches_fallback(self):
        # Background agent stops with no PostToolUse annotation; main Stop delivers fallback block
        led = Led().fail("c1", sev=2, at=T0, owner="s1:bg1")
        led.add("hold_opened_author", None, T0 + 1, "s1:bg1", owner="s1:bg1", claims=["c1"])
        led.add("handed_to_main", None, T0 + 5, "s1:bg1", cause="idle-after-report", claims=["c1"])
        res, sp, _f = run(led, now=T0 + 10)
        self.assertEqual(res["decision"], "block")
        self.assertIn("[claim-result] agent bg1:", res["reason"])
        self.assertIn("NOT RELIABLE", res["reason"])
        self.assertTrue(any(s[0] == "handback_noted" and s[3] == {"owner": "s1:bg1", "state": "AWAITING_MAIN"} for s in sp))

    def test_noclaim_release_line(self):
        led = Led()
        led.add("hold_opened_author", None, T0, AUTHOR, owner=AUTHOR, claims=[])
        led.add("author_released_unverified", None, T0 + 5, AUTHOR, cause="ceiling", claims=[], stops=5)
        led.add("handed_to_main", None, T0 + 5, AUTHOR, cause="ceiling", claims=[])
        res, sp, _f = run(led, now=T0 + 10)
        self.assertEqual((res["decision"], res.get("kind")), ("block", "handback_noted"))
        self.assertIn("NOT RELIABLE (zero claims)", res["reason"])
        self.assertIn("noclaim-release", res["reason"])
        self.assertIn("register a no-claim claim for a1: state what was checked", res["reason"])
        self.assertEqual([(s[3]["owner"], s[3]["state"]) for s in sp if s[0] == "handback_noted"], [(AUTHOR, "NO CLAIM")])
        # Deduped on next Stop
        res2, sp2, _f2 = run(led, now=T0 + 15)
        self.assertEqual(res2["decision"], "allow")
        self.assertEqual(sp2, [])

    def test_fallback_respects_stop_reason_cap(self):
        led = Led()
        for i in range(1, 21):
            led.declared(f"c{i}", at=T0 + i, owner=AUTHOR, text=("detailed claim text " * 8)[:160])
        led.add("hold_opened_author", None, T0 + 25, AUTHOR, owner=AUTHOR, claims=[f"c{i}" for i in range(1, 21)])
        led.add("handed_to_main", None, T0 + 30, AUTHOR, cause="ceiling", claims=[f"c{i}" for i in range(1, 21)])

        seen_caps = []
        orig_hl = R.handback_lines

        def spy_hl(*args, **kwargs):
            seen_caps.append(kwargs.get("cap"))
            return orig_hl(*args, **kwargs)

        with mock.patch.object(ST.R, "handback_lines", side_effect=spy_hl):
            res, _sp = stop(led, now=T0 + 40)
        self.assertEqual(res["decision"], "block")
        self.assertEqual(seen_caps, [min(8500, S.const("stop_reason_max_chars"))])
        self.assertLessEqual(len(res["reason"]), S.const("stop_reason_max_chars"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
