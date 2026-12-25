#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""S5 prose-question false positives found by a gate replay.
R1: a rhetorical question the line itself answers is free; every real ask stays blocked.
R2: bullet, blockquote and `asked:` lines are exempt on the main path and on the subagent path; a held-phrase bullet is not.
R3: a prose question that cites a d- id with an escalation record is allowed by the gate; an unknown id or no id is not.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_s5_prose_false_positives.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import LIB, HookRunner, access_probe_for  # noqa: E402

SID = "sess-s5-prose-fp"
FREE = [   # R1 must-not-block
    "Which gate applies here? The S8 gate: it fires on the closing line.",
    "Can you see the failure in log line 3? It is the empty ledger read.",
    "**Which gate applies here?**",
]
BLOCKED = [   # R1 must-block (unchanged)
    "Which option do you prefer?",
    "Which gate should I use?",
    "Can you paste the log?",
    "Can you paste the log? Then I can check.",
    "Which of A or B do you want?",
    "Can you see the log? Please paste it.",
    "Can you tell why it fails? Send me the log.",
]
R2_FREE = [
    "- Which gate applies here?",
    "> Can you see line 3?",
    "asked: which option?",
]
ESC_EVIDENCE = "the value exists only on the user's machine and no agent can read or derive it"
SUBJECT = "which final variant to confirm before the stage closes"
QUESTION = "Which final variant should I confirm before the stage closes (%s)?"


class S5ProseFp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.hr = HookRunner(self.tmp.name)

    # R1
    def test_r1_rhetorical_questions_are_free(self):
        for t in FREE:
            with self.subTest(text=t):
                self.assertIsNone(LIB.s5_match(t), t)
                self.assertEqual(LIB._s5_prose_candidates(t), [], t)

    def test_r1_real_asks_stay_blocked(self):
        for t in BLOCKED:
            with self.subTest(text=t):
                self.assertIsNotNone(LIB.s5_match(t), t)
                self.assertTrue(LIB._s5_prose_candidates(t), t)

    def test_r1_free_question_with_a_request_after_it_stays_blocked(self):
        t = "Which gate applies here? Say if you want the second one."
        self.assertIsNotNone(LIB.s5_match(t), t)

    # R2
    def test_r2_bullet_blockquote_asked_are_exempt_on_the_main_path(self):
        for t in R2_FREE:
            with self.subTest(text=t):
                self.assertEqual(LIB._s5_prose_candidates(t), [], t)

    def test_r2_same_question_as_plain_prose_is_blocked(self):
        self.assertTrue(LIB._s5_prose_candidates("Which option do you prefer?"))

    def test_r2_held_phrase_bullet_stays_blocked(self):
        t = "Status:\n- held for your approval: the claim rows"
        self.assertTrue(LIB._s5_prose_candidates(t), t)

    def test_r2_subagent_path_matches_the_main_path(self):
        for t in R2_FREE:
            with self.subTest(text=t):
                self.assertEqual(LIB.subagent_stop_questions(t, self.hr.root, SID + "-sub", {}), [], t)
        out = LIB.subagent_stop_questions("Which option do you prefer?", self.hr.root, SID + "-sub2", {})
        self.assertEqual([g["result"] for _s, g in out], ["deny"])

    # R3
    def _gate(self, text, sid):
        return [g["result"] for _s, g in LIB.prose_question_gate(text, self.hr.root, sid, {})]

    def test_r3_valid_escalation_id_is_allowed_and_unknown_or_no_id_is_denied(self):
        LIB.append_ledger(self.hr.root, SID, None, {
            "v": 1, "id": "d-fp-x", "subject": SUBJECT,
            "chosen": "ask", "escalated_to_user": True, "user_only_reason": "credential",
            "escalation_evidence": ESC_EVIDENCE, "no_pipeline_reason": "a user-only value has no options to compare",
            "access_probe": access_probe_for("credential", SUBJECT)})
        self.assertEqual(self._gate(QUESTION % "d-fp-x", SID), ["allow"])
        self.assertEqual(self._gate(QUESTION % "d-fp-unknown", SID), ["deny"])
        self.assertEqual(self._gate("Which final variant should I confirm before the stage closes?", SID), ["deny"])


if __name__ == "__main__":
    unittest.main()
