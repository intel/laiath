#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""parts 2 and 3: the claim-main-stop notice names only the claims still undecided (a reply whose claim-decisions block
covers X and Y while Z is open names Z alone, and the refusal of an already decided record names the missing ids), and the notices
are counted per session.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_main_stop_decided_notice.py
"""
from __future__ import annotations

import os
import re
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_claim_stop_refuted as T  # noqa: E402  (shares the ledger builder and the carrier helpers)
import _claim_ledger as L  # noqa: E402

ST = T.ST


def three_open():
    led = T.Led()
    for i, cid in enumerate(("c1", "c2", "c3")):
        led.fail(cid, sev=2, at=T.T0 + 10 * i, owner=T.MAIN)
    return led


def claim_ids(text):
    return set(re.findall(r"\bclaim (c\d+)", text))


class TestDecidedClaimsNotNamed(unittest.TestCase):
    def test_reply_deciding_x_and_y_names_only_z(self):
        led = three_open()
        res, _sp, fold = T.run(led, text=T.carrier(T.rec("c1"), T.rec("c2")), now=T.T0 + 600)
        self.assertEqual(res["decision"], "block")
        self.assertEqual(fold.claims["c1"].decided, "fix-full")
        self.assertEqual(fold.claims["c2"].decided, "fix-full")
        tail = res["reason"].split("[notice]", 1)[1]
        self.assertEqual(claim_ids(tail), {"c3"})
        self.assertIn("still undecided: c3", res["reason"])

    def test_already_decided_refusal_names_missing_ids_not_decided_ones(self):
        led = three_open()
        T.run(led, text=T.carrier(T.rec("c1"), T.rec("c2")), now=T.T0 + 600)
        # the next reply repeats the two decided records: refused as already_decided, told, and the open claim is named
        res, _sp, _f = T.run(led, text=T.carrier(T.rec("c1", "fix-full", options=[T.opt("fix-full"), T.opt("defer", income="NONE")]),
                                                 T.rec("c2", "defer", options=[T.opt("defer", income="NONE")])), now=T.T0 + 601)
        self.assertEqual(res["decision"], "block")
        self.assertIn("still undecided: c3", res["reason"])
        self.assertNotIn("still undecided: c1", res["reason"])
        self.assertNotIn("c2, c3", res["reason"])
        # HOOK-CHANGE-TRIAGE 2026-11-28: _claim_stop.py the already_decided refusal names the recorded option;
        # failure was "none (new coverage)"; verdict: ADDED; evidence: .claude/hooks/_claim_stop.py reject (option only: the fold keeps no turn);
        # action: assertion added (positive control: c2 is repeated as defer, so the earlier option fix-full is read from the fold, not echoed from the record).
        self.assertIn("claim c1 refused (already_decided)", res["reason"])
        # HOOK-CHANGE-TRIAGE 2026-11-29: _claim_stop.py the already_decided refusal names the recorded option and its turn;
        # failure was "Recorded decision: fix-full." (the old text had no turn); verdict: TEST-WRONG; evidence: .claude/hooks/_claim_stop.py reject (fold `decided_seq`);
        # action: assertion strengthened (the same option phrase plus "(turn 1)"; both decisions were recorded by the first reply, one turn).
        flat = res["reason"].replace("\nDETAIL: ", " ")                    # the renderer wraps a long refusal line at a space: undo the wrap before the phrase check
        self.assertIn("Recorded decision: fix-full (turn 1).", flat)
        self.assertEqual(flat.count("Recorded decision: fix-full (turn 1)."), 2)     # c1 and c2 were both decided by the first reply

    def test_already_decided_refusal_names_the_turn_that_recorded_it(self):
        # HOOK-CHANGE-TRIAGE 2026-11-29: _claim_stop.py the already_decided refusal names the turn of the earlier decision;
        # failure was "none (new coverage)"; verdict: ADDED; evidence: .claude/hooks/_claim_fold.py _turn (positive control: c1 and c2 are decided in different replies);
        # action: new test (the turn is read from the fold, so c1 reads turn 1 and c2 turn 2, not one fixed number).
        led = three_open()
        T.run(led, text=T.carrier(T.rec("c1")), now=T.T0 + 600)
        _r, _sp, fold2 = T.run(led, text=T.carrier(T.rec("c2")), now=T.T0 + 601)
        self.assertEqual((fold2.claims["c1"].decided_seq, fold2.claims["c2"].decided_seq), (1, 2))
        res, _sp, _f = T.run(led, text=T.carrier(T.rec("c1", "fix-full", options=[T.opt("fix-full"), T.opt("defer", income="NONE")]),
                                                 T.rec("c2", "defer", options=[T.opt("defer", income="NONE")])), now=T.T0 + 602)
        flat = res["reason"].replace("\nDETAIL: ", " ")
        # HOOK-CHANGE-TRIAGE 2026-11-29 _claim_stop.py: both refused claims name their own turn (c1 turn 1, c2 turn 2);
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: .claude/hooks/_claim_fold.py _turn (positive control: c1 and c2 are decided in different replies); action: test added.
        self.assertIn("claim c1 refused (already_decided)", flat)
        self.assertIn("claim c2 refused (already_decided)", flat)
        self.assertEqual(re.findall(r"Recorded decision: fix-full \(turn (\d+)\)\.", flat), ["1", "2"])

    def test_all_decided_has_no_undecided_line(self):
        led = three_open()
        res, _sp, _f = T.run(led, text=T.carrier(T.rec("c1"), T.rec("c2"), T.rec("c3")), now=T.T0 + 600)
        self.assertNotIn("still undecided", res.get("reason", ""))


class TestNoticesCountedPerSession(unittest.TestCase):
    def test_notice_count_in_text_and_ledger(self):
        led = T.Led().fail("c1", sev=2, at=T.T0, owner=T.MAIN)
        res1, _sp, _f = T.run(led, now=T.T0 + 600)
        self.assertIn("main-stop notices this session: 1", res1["reason"])
        res2, _sp, _f = T.run(led, now=T.T0 + 601)
        self.assertIn("main-stop notices this session: 2", res2["reason"])


# F4/F5 + one notice per claim id per Stop; status prints the hold-state line
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))


def claim_lines(text, cid):
    return re.findall(r"^(?:DETAIL: )?(?:- claim %s\b|\[[^\]]+\] %s\b).*$" % (cid, cid), text, re.M)


class TestOneNoticePerClaim(unittest.TestCase):
    def test_author_claim_reported_once(self):
        led = T.Led().fail("c1", sev=2, at=T.T0, owner=T.AUTHOR)
        led.add("handed_to_main", None, T.T0 + 5, T.AUTHOR, cause="ceiling", claims=["c1"])
        res, _sp, _f = T.run(led, now=T.T0 + 10)
        self.assertEqual(res["decision"], "block")
        self.assertEqual(len(claim_lines(res["reason"], "c1")), 1, res["reason"])
        self.assertIn("[claim-result] agent a1:", res["reason"])      # the header stays

    def test_positive_control_unlisted_claim_keeps_handback_line(self):
        # a claim no notice names keeps its hand-back line (the dedupe is by claim id, not wholesale)
        led = T.Led().declared("c1", at=T.T0, owner=T.AUTHOR)
        led.add("hold_opened_author", None, T.T0 + 1, T.AUTHOR, owner=T.AUTHOR, claims=["c1"])
        led.add("handed_to_main", None, T.T0 + 5, T.AUTHOR, cause="ceiling", claims=["c1"])
        res, _sp, _f = T.run(led, now=T.T0 + 10)
        self.assertTrue(any(l.startswith("DETAIL: [ORPHANED") for l in claim_lines(res["reason"], "c1")), res["reason"])


class TestStatusHoldLine(unittest.TestCase):
    def test_hold_state_line_format(self):
        sys.path.insert(0, os.path.join(ROOT, ".laiath", "scripts"))
        import claim_funnel as CF
        import _subagent_live as SL
        c = types.SimpleNamespace(owner="s1:a1", state="AWAITING_MAIN", cause="ceiling")
        with tempfile.TemporaryDirectory() as home:
            sub = os.path.join(home, ".claude", "projects", "p", "s1", "subagents")
            os.makedirs(sub)
            open(os.path.join(sub, "agent-a1.jsonl"), "w").close()
            old = os.environ.get("HOME")
            os.environ["HOME"] = home
            try:
                line = CF._hold_state_line(c, "s1", 1000.0)
                none = CF._hold_state_line(types.SimpleNamespace(owner="s1:main", state="PASS", cause=""), "s1", 1000.0)
            finally:
                if old is None:
                    os.environ.pop("HOME", None)
                else:
                    os.environ["HOME"] = old
        self.assertEqual(line, f"hold: a1 live=- bound_left={int(SL.t5())} handed=ceiling")
        self.assertEqual(none, "")


if __name__ == "__main__":
    unittest.main()
