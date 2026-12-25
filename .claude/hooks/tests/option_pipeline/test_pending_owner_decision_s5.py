#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Main closed turns with "Pending owner decisions: seat evidence channel, kill-switch over-cap." listing
technical owner decisions as pending, with no d- record and no option-pipeline run. A closing line that OPENS with a pending
owner/technical decision phrase and lists items is now an S5 prose question (the agent records or routes it itself). Free text:
negated or empty lists, lines citing a d- id, user-only kinds, quoted or code text, fences, bullets, blockquotes, mid-sentence
mentions.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_pending_owner_decision_s5.py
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

SID = "sess-pending-owner-s5"
RECORDED = ("The research report landed and the claim round is open.\n\n"
            "Pending owner decisions: seat evidence channel, kill-switch over-cap line.\n\n"
            "The plan agent amended claim c60.")
BLOCKED = [
    RECORDED,
    "Pending owner decisions: seat evidence channel, kill-switch over-cap.",
    "Open technical question: whether the ceiling release also needs the check.",
    "**Pending owner decision:** which channel the seats read.",
    "Done. Undecided design choices: tier0 or tier1 placement.",
    "Owner decision pending: seat evidence channel.",
    "Technical questions still open - the cap value and the latch name.",
    "Unresolved owner questions (cap, channel).",
]
ALLOWED = [
    "Pending owner decisions: none.",                                                        # empty list
    "Pending owner decisions: nothing is left after d-seat-channel.",                       # negated
    "No pending owner decisions remain.",                                                    # negated, not at the start
    "Pending owner decisions: seat evidence channel (d-seat-channel), recorded.",           # cites a d- id
    "Open technical question d-cap-value was recorded T0.",                                  # cites a d- id, no list
    "Pending decisions: the credential for the box (d-box-cred).",                           # user-only kind
    "Pending owner decision: the sudo password for the install (d-sudo-install).",           # user-only kind, cites its d- id (GAP-50o)
    "Open technical question: authorization to push the branch (d-push-branch).",            # user-only kind, cites its d- id (GAP-50o)
    'The reply said "Pending owner decisions: seat channel." and it was routed.',            # quoted
    "The rule flags `Pending owner decisions: seat channel` in a reply.",                    # code span
    "```\nPending owner decisions: seat channel.\n```\nDone.",                              # fence
    "> Pending owner decisions: seat channel.\nDone.",                                       # blockquote (candidates exempt it)
    "- Pending owner decisions: seat channel.\nDone.",                                       # bullet (candidates exempt it)
    "The check flags a reply that lists pending owner decisions: seat channel.",             # mid-sentence mention
    "Owner decisions are recorded with decide.py.",                                          # no pending word
    "Pending owner decisions are listed in the report.",                                     # no colon list
    "Pending owner decisions",                                                               # bare phrase, no list
    "Open design choices exist.",                                                            # no list
    "Open technical questions: 0.",                                                          # status count
    "Open design questions: handled.",                                                       # status word
    "Open owner questions - answered above.",                                                # status word
    "Outstanding design choices: the T0 default was kept.",                                  # status word
    "Summary: Open technical questions: see report.",                                        # status pointer
    "Open technical question - return the option set to main.",                              # subagent return line
]


class PendingOwnerDecisionS5(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.hr = HookRunner(self.tmp.name)

    def stop(self, text, user="continue", active=False):
        tr = self.hr.transcript([
            {"type": "user", "uuid": "u1", "message": {"role": "user", "content": user}},
            {"type": "assistant", "uuid": "a1", "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}},
        ])
        return self.hr.run({"hook_event_name": "Stop", "session_id": SID, "transcript_path": tr,
                            "stop_hook_active": active, "last_assistant_message": text}, False)

    def test_pending_lists_are_prose_questions(self):
        for t in BLOCKED:
            with self.subTest(text=t):
                self.assertTrue(LIB._s5_prose_candidates(t), t)
                self.assertIsNotNone(LIB.s5_match(t), t)

    def test_free_text_stays_free(self):
        for t in ALLOWED:
            with self.subTest(text=t):
                self.assertEqual(LIB._s5_prose_candidates(t), [], t)

    def test_free_text_shapes_that_s5_match_ignores(self):
        for t in ALLOWED:
            if t.startswith((">", "- ")):
                continue            # s5_match does not exempt bullets or blockquotes (only the candidate path does)
            with self.subTest(text=t):
                self.assertIsNone(LIB.s5_match(t), t)

    def test_long_or_dense_line_is_linear(self):
        t0 = time.time()
        for s in ("pending owner decisions: " + "a " * 40000, "pending " * 40000, "owner decision " * 20000,
                  "* " * 40000 + "open technical question: x"):
            LIB._s5_pending_hit(s)
        self.assertLess(time.time() - t0, 1.0)

    def test_the_recorded_turn_is_held_once(self):
        p = {"hook_event_name": "Stop", "session_id": SID, "transcript_path": None, "stop_hook_active": False,
             "last_assistant_message": RECORDED}
        rc, out, _e = self.hr.run(p, False)
        self.assertEqual(rc, 0)
        self.assertEqual((out or {}).get("decision"), "block")
        self.assertIn("Stop check S5", out["reason"])
        self.assertEqual(self.hr.run(dict(p, stop_hook_active=True), False), (0, None, ""))      # once, then released

    def test_allowed_texts_are_not_held(self):
        for t in ALLOWED:
            with self.subTest(text=t):
                rc, out, _e = self.stop(t)
                self.assertEqual((rc, out), (0, None), t)

    def test_user_asked_opinion_releases_the_line(self):
        rc, out, _e = self.stop(RECORDED, user="what do you think about this?")
        self.assertEqual((rc, out), (0, None))

    def test_midline_and_request_checks_are_unchanged(self):
        self.assertIsNotNone(LIB.s5_match("Do you want X or Y? I would pick X."))
        self.assertIsNotNone(LIB.s5_match("Your confirmation needed on the final variant."))
        self.assertIsNone(LIB.s5_match("The earlier reply asked 'Do you want X or Y?' before it was routed."))

    def test_rule_card_line_rc17_names_the_pending_list(self):
        with open(os.path.join(HOOKS_DIR, "_rule_card.json"), encoding="utf-8") as f:
            ln = next(x for x in json.load(f)["lines"] if x["id"] == "RC17")
        self.assertIn("Do you want X or Y", ln["text"])
        self.assertIn("Pending owner decisions", ln["text"])
        self.assertIn("/laiath:option-pipeline", ln["text"])
        self.assertLessEqual(len(ln["text"]), 200)
        with open(os.path.join(ROOT, "AGENTS.md"), encoding="utf-8") as f:
            # HOOK-CHANGE-TRIAGE 2026-12-09 stop-gate-tag: the Stop hook id is now stop-gate; failure was the old id option-pipeline-stop in this assertion; verdict: TEST-WRONG; evidence: _option_pipeline.py STOP_HOOK; action: id updated, assertion kept as strict.
            self.assertIn("RC17 [main] [stop-gate] " + ln["text"], f.read())


if __name__ == "__main__":
    unittest.main()
