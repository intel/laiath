#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
A finished subagent result must be reported in the turn it lands.

Gap reproduced: a `<task-notification>` (completed) arrives, the turn ends with an empty or trivial closing text; neither S8
(no announced step) nor any other Stop check fired. The Stop hook now blocks once (S8 stage, outcome `unreported-result`)
with a NEXT line that tells main to report the result.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_unreported_subagent_result.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for _p in (TESTS_DIR, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _testkit_option_pipeline import LIB, HookRunner  # noqa: E402

NOTIF = ("<task-notification>\n<task-id>a1b2c3d4e5</task-id>\n<status>completed</status>\n"
         "<summary>Agent \"Claim pipeline unification analysis\" finished</summary>\n"
         "<result>Root cause confirmed in claim_funnel; patched two files and added a regression test.</result>\n"
         "</task-notification>")
RUNNING = NOTIF.replace("completed", "running")


class UnreportedResultTests(unittest.TestCase):
    SID = "sess-unreported"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.hr = HookRunner(self.tmp.name)

    def _entries(self, text, notif=NOTIF):
        return [
            {"type": "user", "uuid": "u0", "message": {"role": "user", "content": "go"}},
            {"type": "assistant", "uuid": "a0", "message": {"role": "assistant", "content": [{"type": "text", "text": "Dispatched."}]}},
            {"type": "user", "uuid": "u1", "message": {"role": "user", "content": notif}},
            {"type": "assistant", "uuid": "a1", "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}},
        ]

    def _stop(self, text, notif=NOTIF, headless=False, active=False, bg=None):
        tr = self.hr.transcript(self._entries(text, notif))
        payload = {"hook_event_name": "Stop", "session_id": self.SID, "transcript_path": tr,
                   "stop_hook_active": active, "last_assistant_message": text}
        if bg is not None:
            payload["background_tasks"] = bg
        return self.hr.run(payload, headless=headless)

    def test_empty_closing_text_after_finished_agent_blocks_once(self):
        for headless in (False, True):
            with self.subTest(headless=headless):
                hr = HookRunner(tempfile.mkdtemp(dir=self.tmp.name))
                self.hr = hr
                rc, out, _ = self._stop("", headless=headless)
                self.assertEqual(rc, 0)
                self.assertEqual((out or {}).get("decision"), "block", out)
                self.assertIn(LIB._FIX_UNREPORTED, out["reason"])
                self.assertIn("NEXT:", out["reason"])
                ev = [e for e in hr.events() if e.get("stage") == "S8" and e.get("action") == "block"]
                self.assertEqual(len(ev), 1)
                self.assertEqual(ev[0]["outcome"], "unreported-result")
                self.assertIn("unreported_result", ev[0]["matched_features"])
                self.assertEqual(LIB.check_event(ev[0]), [], ev[0])

    def test_trivial_text_blocks_but_second_stop_in_chain_is_released(self):
        rc, out, _ = self._stop("Done.")
        self.assertEqual((out or {}).get("decision"), "block")
        rc, out2, _ = self._stop("Done.", active=True)
        self.assertEqual((rc, out2), (0, None))

    def test_text_that_reports_the_result_passes(self):
        for text in (
            "The analysis finished: root cause confirmed in claim_funnel, two files patched, regression test added.",
            "Claim pipeline unification analysis finished; patched two files.",
            "Agent a1b2c3d4e5 is done, summary below.",
            "x" * 200,
        ):
            with self.subTest(text=text[:40]):
                self.hr = HookRunner(tempfile.mkdtemp(dir=self.tmp.name))
                rc, out, _ = self._stop(text)
                self.assertEqual((rc, out), (0, None))
                self.assertEqual([e for e in self.hr.events() if e.get("action") == "block"], [])

    def test_still_running_notification_and_no_notification_pass(self):
        self.hr = HookRunner(tempfile.mkdtemp(dir=self.tmp.name))
        self.assertEqual(self._stop("", notif=RUNNING)[:2], (0, None))
        self.hr = HookRunner(tempfile.mkdtemp(dir=self.tmp.name))
        self.assertEqual(self._stop("", notif="just a user message")[:2], (0, None))

    def test_unit_unreported_result(self):
        e = self._entries("")
        self.assertIsNotNone(LIB.unreported_result(e, ""))
        self.assertIsNone(LIB.unreported_result(e, "The agent finished: root cause confirmed in claim_funnel"))
        self.assertIsNone(LIB.unreported_result(self._entries("", RUNNING), ""))
        self.assertIsNone(LIB.unreported_result([], ""))

    def test_short_legit_reports_pass(self):
        # review false-positive battery: label, sha, live agent id, short outcome naming the item
        for text in ("c16 committed 0426ad4cd; t45 running (a0ba7fd047e1d596d)", "Check a132312b0b96d88b5 is reviewing pin X",
                     "a1b2c3d4e5 done.", "c16 done; next review."):
            with self.subTest(text=text):
                n = NOTIF.replace("Claim pipeline unification analysis", "c16 gap_record tooling")
                self.assertIsNone(LIB.unreported_result(self._entries(text, n), text))
        self.assertIsNotNone(LIB.unreported_result(self._entries("Done."), "Done."))

    def test_result_handled_by_tool_call_after_notification_passes(self):
        e = self._entries("Ok.")
        e.insert(3, {"type": "assistant", "uuid": "a05", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "git status"}}]}})
        self.assertIsNone(LIB.unreported_result(e, "Ok."))

    def test_agent_message_without_notification_is_detected(self):
        # A landed subagent hand-back with no task-notification is an unreported result like a notification
        e = self._entries("", "<agent-message from=\"x\">finished the work</agent-message>")
        self.assertIsNotNone(LIB.unreported_result(e, ""))
        self.assertIsNone(LIB.unreported_result(e, "The subagent finished the work; reporting it now"))
        self.assertIsNone(LIB.unreported_result(e, "x done."))


if __name__ == "__main__":
    unittest.main()
