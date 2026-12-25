#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Replay (telemetry 20261110, gap 28): after an AskUserQuestion for an install and a license was denied by C6, the main agent put the
same approval request into its replies as an offer or an instruction ("Tell me in chat to run it ...", "Say when you want me to
...", "or telling me to proceed"). The S5 check wanted a question mark or one of the S5_REQUEST_RE phrases and let all of them
through. In a session with a denied AskUserQuestion (state.denied) these phrasings are a prose question; in any other session they
stay free text. The wording below is rebuilt from the recorded replies (the raw transcript is in the telemetry archive).

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_denied_ask_prose_s5.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import LIB, HookRunner  # noqa: E402

SID = "sess-denied-ask-prose"
RECORDED = [
    "I haven't installed oneAPI, since the license acceptance is yours. Tell me in chat to run it on your behalf, "
    "or run the command from my last message yourself.",
    "The environment work I can do is finished. Say when you want me to resume the enablement.",
    "If you want to unblock it before that, the quickest route is your own `!` run of the installer, or telling me to proceed.",
    "Run it yourself or tell me to proceed.",
]
FREE = [
    "No approval is needed from you; the install stays skipped.",
    "Done. All tests pass.",
    "I installed nothing and I did not accept the license.",
]


class DeniedAskProseS5(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.hr = HookRunner(self.tmp.name)

    def stop(self, text, active=False):
        p = {"hook_event_name": "Stop", "session_id": SID, "transcript_path": None, "stop_hook_active": active,
             "last_assistant_message": text}
        return self.hr.run(p, False)

    def deny_an_ask(self):
        st = LIB.read_state(self.hr.root, SID)
        st = st[0] if isinstance(st, tuple) else st
        st = dict(st or {})
        os.makedirs(os.path.dirname(LIB.state_path(self.hr.root, SID)), exist_ok=True)
        st["denied"] = {"lq-0000000000000001": [1, "engineering-authorization"]}
        LIB.write_state(self.hr.root, SID, st)

    def test_the_recorded_offers_match_only_after_a_denied_ask(self):
        for t in RECORDED:
            with self.subTest(text=t):
                self.assertIsNone(LIB.s5_match(t))
                self.assertIsNotNone(LIB.s5_match(t, after_deny=True))

    def test_plain_status_prose_never_matches(self):
        for t in FREE:
            with self.subTest(text=t):
                self.assertIsNone(LIB.s5_match(t, after_deny=True))

    def test_stop_hook_lets_the_offer_through_without_a_denied_ask(self):
        self.assertEqual(self.stop(RECORDED[0]), (0, None, ""))

    def test_stop_hook_holds_the_offer_once_after_a_denied_ask_and_names_the_rule(self):
        self.deny_an_ask()
        rc, out, _err = self.stop(RECORDED[0])
        self.assertEqual(rc, 0)
        self.assertIsNotNone(out, "the re-asked approval was not held")
        self.assertEqual(out["decision"], "block")
        self.assertIn("Stop check S5", out["reason"])
        self.assertIn("a denied AskUserQuestion ends that ask", out["reason"])
        self.assertEqual(self.stop(RECORDED[0], active=True), (0, None, ""))      # held once, then released

    def test_s5_prose_matrix(self):
        rows = [
            ("bullet-dash", "- Which stop-release routes exist?", False, None),
            ("bullet-star", "* Should I proceed with the merge?", False, None),
            ("bullet-numbered", "1. Which approach should I take?", False, None),
            ("blockquote", "> Which stop-release routes exist?", False, None),
            ("blockquote-after-intro", "Quoted earlier:\n> Should I proceed with the merge?", False, None),
            ("asked-inline", "Asked: Which approach should I take?", False, None),
            ("asked-heading", "Questions asked:\nWhich stop-release routes exist?", False, None),
            ("asked-bold-heading", "**Questions asked:**\nShould I proceed with the merge?", False, None),
            ("plain-prose", "Which approach should I take?", True, "Which approach should I take?"),
            ("plain-after-asked-paragraph",
             "Questions asked:\n- Which stop-release routes exist?\n\nWhich option should I take now?",
             True, "Which option should I take now?"),
        ]
        for label, text, want_block, quoted_sent in rows:
            with self.subTest(label=label):
                hr = HookRunner(tempfile.mkdtemp(dir=self.tmp.name))
                p = {"hook_event_name": "Stop", "session_id": f"{SID}-{label}", "transcript_path": None,
                     "stop_hook_active": False, "last_assistant_message": text}
                rc, out, err = hr.run(p, False)
                self.assertEqual(rc, 0)
                self.assertEqual(err, "")
                if want_block:
                    self.assertIsNotNone(out, label)
                    self.assertEqual(out["decision"], "block", label)
                    self.assertIn("Stop check S5", out["reason"], label)
                    self.assertIn(f'"{quoted_sent}"', out["reason"], label)
                else:
                    self.assertIsNone(out, (label, out))
                    self.assertEqual(LIB.prose_question_gate(text, hr.root, f"{SID}-{label}", {}), [], label)


class SecondPersonRequestsS5(unittest.TestCase):
    """GAP-50n / G13: second-person requests and offers are a prose question; valid asks and menus stay as before."""

    def test_p1_50n_second_person_requests_are_caught(self):
        for text in ("Say if you want the second variant.", "Could you pick the model for the sweep?",
                     "Would you confirm the target box?", "You decide.", "I need you to pick a quant."):
            with self.subTest(text=text):
                self.assertIsNotNone(LIB.s5_match(text), text)

    def test_p1_50n_free_text_and_valid_ask_stay_free(self):
        for text in ("If you want more detail, ask.", "Done. All tests pass.", "No decision is needed from you."):
            with self.subTest(text=text):
                self.assertIsNone(LIB.s5_match(text), text)
        # a bullet menu with no question line is still exempt from the prose-candidate scan
        menu = "Options considered:\n- Say if you want A\n- Say if you want B"
        self.assertEqual(LIB._s5_prose_candidates(menu), [])

    def test_p1_g13_deny_text_ends_with_the_next_legal_step(self):
        step = "(`decide.py record`)"
        for why in ("engineering-authorization", "shared-id"):
            with self.subTest(why=why):
                self.assertIn(step, LIB.auq_scope_reason(why))
        self.assertIn(step, LIB._STOP_PROSE)



if __name__ == "__main__":
    unittest.main()
