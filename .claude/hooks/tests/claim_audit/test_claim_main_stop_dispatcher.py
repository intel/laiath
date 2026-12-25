#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""main-stop reports no claim, this turn, while a claim-audit-dispatcher dispatched for that claim runs.
`_subagent_live.dispatcher_live` judges the `dispatches:` items (bound id, end signals, `T_bind_s`, `T6_dispatcher_wall_s`, `T6_idle_s`);
`_claim_stop` skips the hand-back fallback and the open-item notice for a live dispatcher and names the claim id for a dead one.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_main_stop_dispatcher.py

Positive control: the same ledger with no dispatcher predicate writes `handback_noted` and a notice (the `*_control` tests); a dead dispatcher
(bound passed) restores the notice and names the claim id.
"""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_claim_stop_refuted as T  # noqa: E402
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _subagent_live as SL  # noqa: E402

ST = T.ST
NOW = T.T0 + 600
ISO0 = "1970-01-01T00:00:00Z"
AT = 0.0


def item(aid="ag1", at=ISO0):
    return {"tool_use_id": "tu1", "at": at, "dispatcher_agent_id": aid, "caller": T.MAIN}


def run_with(led, pred, now=NOW):
    fold = F.fold(led.rows, now)
    payload = {"session_id": T.SESSION, "last_assistant_message": "no block here"}
    res, specs = ST.stop_decision(payload, led.rows, fold, now, ks=(False, "", []), env={}, carrier=ST.UNSET, root="/nonexistent",
                                  dispatcher_pred=pred)
    led.rows = L.pseudo_rows(led.rows, specs, now)
    return res, specs


def pred_for(items, now=NOW, **kw):
    kw.setdefault("mtime", lambda p: now)
    kw.setdefault("delivered", lambda p: False)
    return lambda cid: SL.dispatcher_live(cid, now, items=items, sdir="/x", **kw)


def handback_led():
    led = T.Led().declared("c1", at=T.T0, owner=T.AUTHOR)
    led.add("hold_opened_author", None, T.T0 + 1, T.AUTHOR, owner=T.AUTHOR, claims=["c1"])
    led.add("handed_to_main", None, T.T0 + 5, T.AUTHOR, cause="ceiling", claims=["c1"])
    return led


def notice_led():
    return T.Led().fail("c1", sev=2, at=T.T0, owner=T.MAIN)


class TestLiveDispatcher(unittest.TestCase):                                  # U1
    def test_handback_fallback_skipped_no_row(self):
        led = handback_led()
        res, specs = run_with(led, pred_for([item(at="1970-01-01T02:46:40Z")]))
        self.assertEqual(res["decision"], "allow")
        self.assertEqual([s for s in specs if s[0] == "handback_noted"], [])

    def test_handback_fallback_control_no_dispatcher(self):
        res, specs = run_with(handback_led(), None)
        self.assertEqual((res["decision"], res.get("kind")), ("block", "handback_noted"))
        self.assertTrue([s for s in specs if s[0] == "handback_noted"])

    def test_next_stop_reexamines_after_dispatcher_ends(self):
        led = handback_led()
        run_with(led, pred_for([item(at="1970-01-01T02:46:40Z")]))
        res, specs = run_with(led, None, now=NOW + 1)
        self.assertEqual(res.get("kind"), "handback_noted")
        self.assertTrue([s for s in specs if s[0] == "handback_noted"])

    def test_notice_dropped_and_not_counted(self):
        led = notice_led()
        res, specs = run_with(led, pred_for([item(at="1970-01-01T02:46:40Z")]))
        self.assertEqual(res["decision"], "allow")
        self.assertEqual([s for s in specs if s[0] == "main_block"], [])

    def test_notice_control_no_dispatcher(self):
        res, specs = run_with(notice_led(), None)
        self.assertEqual(res["decision"], "block")
        self.assertIn("claim c1", res["reason"])

    def test_still_undecided_omits_live_claim(self):
        led = T.Led().fail("c1", sev=2, at=T.T0, owner=T.MAIN).fail("c2", sev=2, at=T.T0 + 10, owner=T.MAIN)
        live = {"c1": pred_for([item(at="1970-01-01T02:46:40Z")])("c1")}
        res, _s = run_with(led, lambda cid: live.get(cid, (False, [])))
        self.assertEqual(res["decision"], "block")
        self.assertIn("still undecided: c2", res["reason"])
        self.assertNotIn("claim c1", res["reason"])


class TestDeadDispatcher(unittest.TestCase):                                  # U2
    def assert_dead_notice(self, pred):
        res, _s = run_with(notice_led(), pred)
        self.assertEqual(res["decision"], "block")
        self.assertIn("claim c1", res["reason"])
        self.assertRegex(res["reason"], r"dispatcher ag1 presumed dead \(no activity \d+ s, bound \d+ s\); you must decide c1")
        return res

    def test_dead_by_wall(self):
        self.assert_dead_notice(pred_for([item()], t6_wall=100, mtime=lambda p: NOW))

    def test_dead_by_idle(self):
        self.assert_dead_notice(pred_for([item(at="1970-01-01T02:00:00Z")], mtime=lambda p: NOW - 700, t6_wall=10 ** 9))

    def test_live_when_inside_both_bounds(self):
        live, dead = SL.dispatcher_live("c1", NOW, items=[item(at="1970-01-01T02:46:40Z")], sdir="/x", mtime=lambda p: NOW - 5,
                                        delivered=lambda p: False)
        self.assertEqual((live, dead), (True, []))

    def test_delivered_handback_ends_it(self):
        live, dead = SL.dispatcher_live("c1", NOW, items=[item(at="1970-01-01T02:46:40Z")], sdir="/x", mtime=lambda p: NOW,
                                        delivered=lambda p: True)
        self.assertEqual((live, dead), (False, []))
        res, _s = run_with(notice_led(), lambda cid: (live, dead))
        self.assertIn("claim c1", res["reason"])

    def test_dead_text_in_handback_fallback(self):
        res, _s = run_with(handback_led(), pred_for([item()], t6_wall=100))
        self.assertEqual(res.get("kind"), "handback_noted")
        self.assertRegex(res["reason"], r"dispatcher ag1 presumed dead .*you must decide c1")

    def test_payload_running_list_wins(self):
        its = [item(at="1970-01-01T02:46:40Z")]
        self.assertEqual(SL.dispatcher_live("c1", NOW, items=its, payload_bg=[{"id": "ag1", "status": "running"}], sdir="/x",
                                            mtime=lambda p: NOW - 5000, delivered=lambda p: True)[0], True)
        self.assertEqual(SL.dispatcher_live("c1", NOW, items=its, payload_bg=[{"id": "other", "status": "running"}], sdir="/x",
                                            mtime=lambda p: NOW, delivered=lambda p: False)[0], False)


class TestUnboundItem(unittest.TestCase):                                     # U3
    def test_live_until_t_bind_then_dead(self):
        un = item(aid=None, at="1970-01-01T02:46:40Z")             # at = 10000 s
        self.assertEqual(SL.dispatcher_live("c1", 10030.0, items=[un])[0], True)
        self.assertEqual(SL.dispatcher_live("c1", 10000.0 + SL.const_e72("T_bind_s") + 1, items=[un]), (False, []))

    def test_unbound_live_skips_notice_dead_restores_it(self):
        un = item(aid=None, at="1970-01-01T02:46:40Z")
        res, _s = run_with(notice_led(), pred_for([un], now=10030.0), now=NOW)
        self.assertEqual(res["decision"], "allow")
        res2, _s2 = run_with(notice_led(), pred_for([un], now=NOW), now=NOW)
        self.assertEqual(res2["decision"], "block")
        self.assertIn("claim c1", res2["reason"])


if __name__ == "__main__":
    unittest.main()
