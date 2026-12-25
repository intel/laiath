#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A closing reply that parks items as "held for your approval" / "awaiting your decision" / "needs your
confirmation" is held once by S5, bullets included. Free text: no parked decision, negation, an approved word, a cited d- id,
quoted or code text, fences, blockquotes, mid-sentence mentions, a phrase without a possessive after awaiting/needs.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_held_for_approval_s5.py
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
for _p in (HERE, TESTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _testkit_option_pipeline import LIB, HookRunner  # noqa: E402
from _hookharness import HOOKS_DIR, REPO_ROOT as ROOT  # noqa: E402

SID = "sess-held-approval-s5"
BLOCKED = [
    "Held for your approval:\n- push the branch\n- pick the cap value",
    "Done.\n- Item A held for your approval",
    "- Item B: awaiting your decision",
    "Status: held for approval - cap value",
    "3. needs your confirmation: the kill-switch name",
    "Parked for your approval: seat channel.",
    "**Awaiting your sign-off:** the cap value.",
]
ALLOWED = [
    "All WPs complete; tests pass; commit abc123 landed.",
    "Nothing is held for your approval.",
    "- Item C held for your approval (d-item-c).",
    "- Push approved by the user, no longer awaiting your approval.",
    "The check flags replies held for your approval in prose.",
    'The reply said "held for your approval" and was routed.',
    "The rule flags `held for your approval` in a reply.",
    "```\nHeld for your approval: x\n```\nDone.",
    "> held for your approval\nDone.",
    "The PR build gets approval from CI before merge.",
    "- Item D: all done, tests pass.",
    "Held for your approval: none.",
]


class HeldForApprovalS5(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.hr = HookRunner(self.tmp.name)

    def stop(self, text, user="continue", active=False, sid=SID):
        tr = self.hr.transcript([
            {"type": "user", "uuid": "u1", "message": {"role": "user", "content": user}},
            {"type": "assistant", "uuid": "a1", "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}},
        ])
        return self.hr.run({"hook_event_name": "Stop", "session_id": sid, "transcript_path": tr,
                            "stop_hook_active": active, "last_assistant_message": text}, False)

    def test_blocked_texts_are_candidates(self):
        for t in BLOCKED:
            with self.subTest(text=t):
                self.assertTrue(LIB._s5_prose_candidates(t), t)

    def test_allowed_texts_are_free(self):
        for t in ALLOWED:
            with self.subTest(text=t):
                self.assertEqual(LIB._s5_prose_candidates(t), [], t)

    def test_blocked_texts_are_held_once(self):
        for t in BLOCKED:
            with self.subTest(text=t):
                rc, out, _e = self.stop(t, sid="%s-b%d" % (SID, BLOCKED.index(t)))
                self.assertEqual(rc, 0)
                self.assertEqual((out or {}).get("decision"), "block", t)
                self.assertIn("Stop check S5", out["reason"])

    def test_allowed_texts_pass_stop(self):
        for t in ALLOWED:
            with self.subTest(text=t):
                self.assertEqual(self.stop(t, sid="%s-a%d" % (SID, ALLOWED.index(t)))[:2], (0, None), t)

    def test_second_stop_is_released(self):
        t = BLOCKED[0]
        self.assertEqual((self.stop(t)[1] or {}).get("decision"), "block")
        self.assertEqual(self.stop(t, active=True)[:2], (0, None))

    def test_user_asked_opinion_releases(self):
        self.assertEqual(self.stop(BLOCKED[0], user="what do you think about this?")[:2], (0, None))

    def test_session_cap_releases_the_fourth(self):
        res = [self.stop("Held for your approval: item %s." % w)[1] for w in ("alpha", "beta", "gamma", "delta")]
        self.assertTrue(all((r or {}).get("decision") == "block" for r in res[:3]), res)
        self.assertIsNone(res[3])

    def test_bullet_hit_carries_stripped_sentence(self):
        c = LIB._s5_prose_candidates("- Item A held for your approval")
        self.assertEqual(c[0][0], "Item A held for your approval")

    def test_linear_time(self):
        t0 = time.time()
        for s in ("held for " * 40000, "awaiting your " * 40000, "a: " * 40000 + "held for approval", "* " * 40000):
            LIB._s5_held_hit(s)
            LIB._s5_held_hit(s, bullet=True)
        self.assertLess(time.time() - t0, 1.0)

    def test_pending_list_unchanged(self):
        self.assertTrue(LIB._s5_prose_candidates("Pending owner decisions: seat channel."))
        self.assertEqual(LIB._s5_prose_candidates("Pending owner decisions: none."), [])

    def test_rule_card_line_rc17_names_held_items(self):
        with open(os.path.join(HOOKS_DIR, "_rule_card.json"), encoding="utf-8") as f:
            ln = next(x for x in json.load(f)["lines"] if x["id"] == "RC17")
        for s in ("Do you want X or Y", "Pending owner decisions", "held for your approval", "/laiath:option-pipeline"):
            self.assertIn(s, ln["text"])
        self.assertLessEqual(len(ln["text"]), 200)
        with open(os.path.join(ROOT, "AGENTS.md"), encoding="utf-8") as f:
            # HOOK-CHANGE-TRIAGE 2026-12-09 stop-gate-tag: the Stop hook id is now stop-gate; failure was the old id option-pipeline-stop in this assertion; verdict: TEST-WRONG; evidence: _option_pipeline.py STOP_HOOK; action: id updated, assertion kept as strict.
            self.assertIn("RC17 [main] [stop-gate] " + ln["text"], f.read())


if __name__ == "__main__":
    unittest.main()
