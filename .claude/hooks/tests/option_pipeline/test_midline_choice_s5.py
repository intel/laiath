#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Main closed a turn with "Do you want the check wired into the ceiling release too, or only into the hand-back
gate? Changing the ceiling is the larger change ..." in ONE line. S5_QLINE_RE wanted `?` at the end of the line, so the question
that sat mid-line passed. A sentence that opens with a direct-address choice lead and offers an `or` alternative before its `?`
is now a prose question; quoted text, code spans, bullets, blockquotes and `asked:` reports stay free.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_midline_choice_s5.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for _p in (HERE, TESTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _testkit_option_pipeline import LIB, HookRunner  # noqa: E402
from _hookharness import HOOKS_DIR, REPO_ROOT as ROOT  # noqa: E402

SID = "sess-midline-s5"
RECORDED = ("Item 2 is covered by the stop hold.\n\n"
            "Do you want the check wired into the ceiling release too, or only into the hand-back gate? "
            "Changing the ceiling is the larger change, because C8 currently bounds a stuck audit by count.\n\n"
            "The plan agent amended claim c60.")
BLOCKED = [
    RECORDED,
    "Do you want X or Y? I would pick X.",
    "Should I keep the old cap or raise it? Raising it is cheaper.",
    "Shall I wire it into A or B? Both work.",
    "Would you prefer the long form or the short one? The long one is more complete.",
    "Done. Do you want it in tier0 or tier1? Tier1 is slower.",
    "- Do you want X or Y? The first is cheaper.",
]
ALLOWED = [
    'The reviewer asked "Do you want X or Y?" and the author answered Y.',                  # quoted
    "The earlier reply asked 'Do you want X or Y?' before it was routed.",                    # single-quoted report
    "The reply said “Do you want X or Y?” and the user rebuked it.",                # curly quotes
    "The rule flags `Do you want X or Y? more text` when it sits in a reply.",                # code span
    "```\nDo you want X or Y? more text\n```\nDone.",                                         # fence
    "> Do you want X or Y? more text\nDone.",                                                 # blockquote (candidates exempt it)
    "Which do you prefer? The first one is kept.",                                 # no `or`: unchanged free text
    "Why would you want X or Y? Because both are cheap.",                                      # not a direct-address lead
    "I decided between X or Y. It is recorded.",                                              # no question
]


class MidlineChoiceS5(unittest.TestCase):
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

    def test_the_missed_shape_is_a_prose_question(self):
        for t in BLOCKED:
            with self.subTest(text=t):
                self.assertTrue(LIB._s5_prose_candidates(t) or LIB.s5_matches(t), t)
                self.assertIsNotNone(LIB.s5_match(t), t)

    def test_free_text_stays_free(self):
        for t in ALLOWED:
            with self.subTest(text=t):
                self.assertEqual(LIB._s5_prose_candidates(t), [], t)

    def test_free_text_shapes_that_s5_match_ignores(self):
        # s5_match does not exempt bullets or blockquotes (only the candidate path does); quotes, spans and fences are free in both
        for t in ALLOWED:
            if t.startswith(">"):
                continue
            with self.subTest(text=t):
                self.assertIsNone(LIB.s5_match(t), t)

    def test_long_or_dense_line_is_linear(self):
        import time
        t0 = time.time()
        LIB._s5_midline_hit("do you want " + "a or " * 20000)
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

    def test_user_asked_opinion_releases_the_question(self):
        rc, out, _e = self.stop(RECORDED, user="what do you think about this?")
        self.assertEqual((rc, out), (0, None))

    def test_worker_report_quote_is_not_a_main_question(self):
        text = 'The worker report ended with "Do you want it wired into A or B? It is larger." and I routed it.'
        self.assertIsNone(LIB.s5_match(text))
        self.assertEqual(self.stop(text), (0, None, ""))

    def test_rule_card_line_rc17_is_in_card_and_agents_md(self):
        with open(os.path.join(HOOKS_DIR, "_rule_card.json"), encoding="utf-8") as f:
            ln = next(x for x in json.load(f)["lines"] if x["id"] == "RC17")
        self.assertIn("Do you want X or Y", ln["text"])
        self.assertIn("/laiath:option-pipeline", ln["text"])
        self.assertLessEqual(len(ln["text"]), 200)
        with open(os.path.join(ROOT, "AGENTS.md"), encoding="utf-8") as f:
            # HOOK-CHANGE-TRIAGE 2026-12-09 stop-gate-tag: the Stop hook id is now stop-gate; failure was the old id option-pipeline-stop in this assertion; verdict: TEST-WRONG; evidence: _option_pipeline.py STOP_HOOK; action: id updated, assertion kept as strict.
            self.assertIn("RC17 [main] [stop-gate] " + ln["text"], f.read())


if __name__ == "__main__":
    unittest.main()
