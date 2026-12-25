#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Replay: a status message that asks the user to confirm something without a question mark ("Your confirmation needed ...")
is a prose question for the S5 check of the Stop hook.

The wording is rebuilt from the recorded facts of a live run (the raw logs are not kept): the main agent wrote
"Your confirmation needed ..." in a status message, with no escalation record and no `AskUserQuestion` call; the matcher
required a question mark and a choice word, so nothing stopped the message. Only a valid escalation record (its `d-` id in the
sentence or the line before it) lets such a line through; an `AskUserQuestion` call is not prose and is not affected.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_confirmation_wording_s5.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import LIB, REF, HookRunner, access_probe_for  # noqa: E402

SID = "sess-confirm-wording"
RECORDED = ("The merged variant passed the analysis check and the readout surface is final.\n"
            "Your confirmation needed on the final variant before the stage can close.")
HITS = [
    RECORDED,
    "Variants merged.\nYour confirmation is needed on the final variant.",
    "Variants merged.\nYour approval required before the stage closes.",
    "Variants merged.\nConfirmation needed from you: the final variant.",
    "Variants merged.\nPlease confirm the final variant.",
    "Variants merged.\nAwaiting your approval of the final variant.",
    "Variants merged.\n- Please approve the final variant\n",
    "Variants merged.\n**Your confirmation needed** on the final variant.",
]
MISSES = [
    "No confirmation needed from you; the variant stays as recorded.",
    "Nothing is needed from you here.",
    "Your confirmation was recorded in the earlier turn.",
    "The earlier note says please confirm the variant, and it is confirmed in the plan file.",
    "I confirm the cap is 3 and the variant is final.",
    "Decision needed from the owner:\n- Option A keeps the cache on disk.\n- Option B moves it to memory.",
    "Let me know which layout you prefer.",
    "Done. All tests pass.",
]
ESC_EVIDENCE = "the value exists only on the user's machine and no agent can read or derive it"


class ConfirmationWordingS5(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.hr = HookRunner(self.tmp.name)

    def stop(self, text, active=False):
        p = {"hook_event_name": "Stop", "session_id": SID, "transcript_path": None, "stop_hook_active": active,
             "last_assistant_message": text}
        return self.hr.run(p, False)

    def test_the_recorded_wording_is_an_s5_match(self):
        self.assertIsNotNone(LIB.s5_match(RECORDED))
        self.assertEqual(LIB.s5_match(RECORDED), REF.s5_match(RECORDED))

    def test_confirmation_request_forms_match_and_agree_with_the_reference(self):
        for t in HITS:
            with self.subTest(text=t):
                self.assertIsNotNone(LIB.s5_match(t))
                self.assertEqual(LIB.s5_match(t), REF.s5_match(t))
                self.assertEqual(LIB.s5_matches(t)[-1][0], LIB.s5_match(t))

    def test_status_prose_without_a_request_does_not_match(self):
        for t in MISSES:
            with self.subTest(text=t):
                self.assertIsNone(LIB.s5_match(t))
                self.assertEqual(LIB.s5_match(t), REF.s5_match(t))
                self.assertEqual(LIB.s5_matches(t), [])

    def test_the_stop_hook_holds_the_recorded_wording_once_without_an_escalation_record(self):
        rc, out, _err = self.stop(RECORDED)
        self.assertEqual(rc, 0)
        self.assertIsNotNone(out, "the recorded wording was not held")
        self.assertEqual(out["decision"], "block")
        self.assertIn("Stop check S5", out["reason"])
        self.assertIn("Your confirmation needed on the final variant", out["reason"])
        self.assertEqual(self.stop(RECORDED, active=True), (0, None, ""))      # held once, then released

    def test_a_valid_escalation_record_lets_the_wording_through(self):
        LIB.append_ledger(self.hr.root, SID, None, {
            "v": 1, "id": "d-final-variant", "subject": "confirmation of the final variant before the stage closes",
            "chosen": "ask", "escalated_to_user": True, "user_only_reason": "credential",
            "escalation_evidence": ESC_EVIDENCE, "no_pipeline_reason": "a user-only value has no options to compare",
            "access_probe": access_probe_for("credential", "confirmation of the final variant before the stage closes")})   # C10
        text = "The merged variant passed.\nYour confirmation needed on the final variant before the stage closes (d-final-variant)."
        self.assertEqual(self.stop(text), (0, None, ""))


if __name__ == "__main__":
    unittest.main()
