#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A closing that hands an item to the user as a need ("blocked until you grant it", "waiting on you",
"needs you to decide", "Two things need you:") is held once by S5 with a distinct deny head (not a decision / one of the four
user-only kinds / decide and record). Free: a cited d- id, a user-requested pause, negation, quoted or code text, a plain
restart notice, "if you want X", "needs your attention".

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_s5_handover.py
"""
from __future__ import annotations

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

SID = "sess-s5-handover"

# a real closing, cut to its tail
CLOSING_REAL = (
    "Still open and not started: I1 and I2 (entries register). No agent is running.\n"
    "\n"
    "Two things need you:\n"
    "- **Session restart:** the CLAUDE.md and AGENTS.md changes (the RC21/RC22 text) load only when the session restarts.\n"
    "- **Timeout:** the `settings.json` timeout raise from 120 to 500 s is still blocked until you grant it."
)
BLOCKED = [
    CLOSING_REAL,
    "Two things need you:",
    "3 items need you:",
    "**Needs you:** the cap value",
    "The timeout raise is blocked until you approve it.",
    "- Deploy is blocked until you provide the token.",
    "Waiting on you for the cap value.",
    "- This needs you to decide the cap.",
    "The change requires you to confirm the rename.",
]
FREE = [
    "All WPs complete; tests pass; commit abc123 landed.",
    "The CLAUDE.md changes load only when the session restarts.",
    "Restart the session to load the new rules.",
    "This needs your attention when you next look.",
    "- the raise is blocked until you grant it (d-timeout-raise).",
    "Two things need you (d-timeout-raise):",
    "Nothing is blocked until you approve it.",
    "The raise is not blocked until you approve it; it is already approved.",
    "- The timeout raise was blocked until you granted it; granted.",
    'The reply said "blocked until you grant it" and was routed.',
    "The rule flags `waiting on you` in a reply.",
    "```\nTwo things need you:\n```\nDone.",
    "> Two things need you:\nDone.",
    "I am waiting on your approval record, which exists (d-x-record).",
]


class Handover(unittest.TestCase):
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

    def test_free_texts_are_not_candidates(self):
        for t in FREE:
            with self.subTest(text=t):
                self.assertEqual(LIB._s5_prose_candidates(t), [], t)

    def test_real_closing_is_held_with_handover_head(self):
        rc, out, _e = self.stop(CLOSING_REAL)
        self.assertEqual(rc, 0)
        self.assertEqual((out or {}).get("decision"), "block")
        r = out["reason"]
        self.assertIn("Stop check S5", r)
        self.assertIn("you handed an item to the user with no escalation record", r)

    def test_handover_next_splits_three_cases(self):
        txt = LIB._FIX_HANDOVER
        for s in ("(a)", "(b)", "(c)", "not a decision", "decide.py record --escalate --user-only-reason",
                  "AskUserQuestion", "--pipeline-ref", "/laiath:option-pipeline", "decide.py record"):
            self.assertIn(s, txt)
        v = {"code": "S5", "key": "k1", "sentence": "x blocked until you grant it", "errors": [], "kind": "handover"}
        full = LIB.stop_reason(v)
        self.assertIn("you handed an item to the user with no escalation record", full)
        self.assertIn("In a headless run nobody answers", full)    # S5_HEADLESS_LINE kept

    def test_plain_s5_keeps_old_head(self):
        rc, out, _e = self.stop("Do you want X or Y?", sid=SID + "-plain")
        self.assertEqual((out or {}).get("decision"), "block")
        self.assertNotIn("you handed an item to the user", out["reason"])

    def test_blocked_texts_are_held_once(self):
        for i, t in enumerate(BLOCKED):
            with self.subTest(text=t):
                rc, out, _e = self.stop(t, sid="%s-b%d" % (SID, i))
                self.assertEqual((out or {}).get("decision"), "block", t)
                self.assertIn("you handed an item to the user", out["reason"])

    def test_free_texts_pass_stop(self):
        for i, t in enumerate(FREE):
            with self.subTest(text=t):
                self.assertEqual(self.stop(t, sid="%s-f%d" % (SID, i))[:2], (0, None), t)

    def test_second_stop_is_released(self):
        self.assertEqual((self.stop(CLOSING_REAL)[1] or {}).get("decision"), "block")
        self.assertEqual(self.stop(CLOSING_REAL, active=True)[:2], (0, None))

    def test_user_requested_pause_releases(self):
        self.assertEqual(self.stop(CLOSING_REAL, user="what do you think about this?", sid=SID + "-pause")[:2], (0, None))

    def test_if_you_want_and_needs_attention_are_no_handover(self):
        # "If you want X" is an older S5 form of its own (not this hand-over rule); no hand-over hit for either line
        for t in ("If you want the long form, I can write it.", "This needs your attention when you next look.",
                  "The CLAUDE.md changes load only when the session restarts."):
            self.assertFalse(LIB._s5_handover_hit(t), t)

    def test_linear_time(self):
        t0 = time.time()
        for s in ("blocked until " * 40000, "need " * 40000, "a-" * 40000 + " needs you", "two a " * 40000 + "need you"):
            LIB._s5_handover_hit(s)
        self.assertLess(time.time() - t0, 1.0)


if __name__ == "__main__":
    unittest.main()
