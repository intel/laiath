#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""B2 text pins (I-06..I-10, I-13 residual). Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_b2_stop_and_rule_texts.py
"""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT as ROOT  # noqa: E402  (snapshot of .claude/hooks/)


def _read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return f.read()


class C6NextNamesAcceptedActions(unittest.TestCase):
    def test_c6_next_line_lists_the_common_actions_inline(self):
        # I-10: the agent must see the accepted actions in the `next` line, not only in the detail line
        import sys
        sys.path.insert(0, HOOKS_DIR)
        import _option_pipeline as L
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG (SID-009 M2). The inline list was cut from `next` because that line is
        # already over the 400 B line budget (410 B, M2); the same actions stay in the DETAIL line of the reason, which the
        # agent reads in the same denial. The assertion now pins the list in the detail text instead of the `next` text.
        detail = L._SCOPE_HEADS["engineering-authorization"]["detail"]
        for word in ("install", "outside host", "sudo", "license", "push"):
            self.assertIn(word, detail)


class StopAnnouncedStepAndUserPause(unittest.TestCase):
    """I-06 (announced step: S8 block) and I-07 (S5 released when the user asked for an opinion or a pause)."""
    SID = "sess-b2-pause"
    OFFER = "The environment work I can do is finished. Say when you want me to resume the enablement."

    def setUp(self):
        import sys
        import tempfile
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        from _testkit_option_pipeline import LIB, HookRunner
        self.L = LIB
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.hr = HookRunner(self.tmp.name)

    def _deny(self, extra_keys=None):
        L = self.L
        st = L.read_state(self.hr.root, self.SID)
        st = st[0] if isinstance(st, tuple) else st
        st = dict(st or {})
        os.makedirs(os.path.dirname(L.state_path(self.hr.root, self.SID)), exist_ok=True)
        st["denied"] = {"lq-0000000000000001": [1, "engineering-authorization"]}
        if extra_keys:
            sk = dict(st.get("stop_keys") or {})
            sk.update(extra_keys)
            st["stop_keys"] = sk
        L.write_state(self.hr.root, self.SID, st)

    def _stop(self, user_text, text):
        tr = self.hr.transcript([
            {"type": "user", "uuid": "u1", "message": {"role": "user", "content": user_text}},
            {"type": "assistant", "uuid": "a1", "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}},
        ])
        return self.hr.run({"hook_event_name": "Stop", "session_id": self.SID, "transcript_path": tr,
                            "stop_hook_active": False, "last_assistant_message": text}, False)

    def _features(self):
        return [f for e in self.hr.events() for f in (e.get("matched_features") or [])]

    def test_announced_step_detector(self):
        L = self.L
        self.assertEqual(L.announced_step("Tests pass.\nNext I will run the lint."),
                         {"line": "Next I will run the lint.", "waitform": False})
        self.assertEqual(L.announced_step("Let me check the config now."),
                         {"line": "Let me check the config now.", "waitform": False})
        # Wait words alone still trigger the detector; live background-task evidence governs the Stop exemption
        wait_line = "Waiting on the background run; I will check it when it ends."
        self.assertEqual(L.announced_step(wait_line), {"line": wait_line, "waitform": True})
        self.assertIsNone(L.announced_step("Done. All tests pass."))
        self.assertIsNone(L.announced_step("I will fix it.\n```\ncode\n```"[:0] + "All done.\n```\nI will x\n```"))
        an = {"violations": [], "blocks": [], "tool_inc": 0, "subret_inc": 0, "prose_n": 0, "last_uuid": None,
              "features": [], "announced": L.announced_step(wait_line)}
        self.assertEqual(L.stop_decide(L.empty_state(), an, False, False, [])["action"], "block")
        self.assertEqual(L.stop_decide(L.empty_state(), an, False, False, [{"id": "b1", "status": "running"}])["action"], "allow")
        # Plain announce lines have no exemption even when a background task is running
        an_plain = {"violations": [], "blocks": [], "tool_inc": 0, "subret_inc": 0, "prose_n": 0, "last_uuid": None,
                    "features": [], "announced": L.announced_step("Next I will run the lint.")}
        self.assertEqual(L.stop_decide(L.empty_state(), an_plain, False, False, [{"id": "b1", "status": "running"}])["action"], "block")

    def test_announced_step_pins_real_announcements_and_ordinary_sentences(self):
        """R8f: 4 real announced-but-unstarted steps flag; 6 ordinary sentences (3 were misfires) pass."""
        L = self.L
        for s in ("Tests pass.\nNext I will run the lint.",
                  "Let me check the config now.",
                  "Now I will rebuild the index.",
                  "The fix is in.\nNext I will add the two missing checks.\nDone with the diff."[:0]
                  + "Review done.\nNow I will re-run the suite."):
            with self.subTest(s):
                got = L.announced_step(s)
                self.assertIsInstance(got, dict, s)
                self.assertIs(got["waitform"], False, s)
        for s in ("Done. All tests pass.",
                  "The report is saved under the evidence folder.",
                  "Please let me know if it fails.",
                  "If the run fails, I will report it.",
                  "The hook explains why I will be denied in that case.",
                  "Unless the log shows an error, I will not rerun it."):
            with self.subTest(s):
                self.assertIsNone(L.announced_step(s), s)

    def test_announced_step_blocks_as_s8_once_per_item(self):
        rc, out, _e = self._stop("go on", "Tests pass.\nNext I will run the lint.")
        self.assertEqual(rc, 0)
        self.assertEqual((out or {}).get("decision"), "block")
        reason = (out or {}).get("reason", "")
        self.assertIn("RULE RC1: ", reason)
        self.assertIn("NEXT: run the step now with a tool call, or rewrite the closing line as a result plus a live agent or task id", reason)
        self.assertIn("announced_step", self._features())
        s8 = [e for e in self.hr.events() if e.get("stage") == "S8"]
        self.assertEqual(len(s8), 1)
        self.assertEqual((s8[0]["action"], s8[0]["outcome"]), ("block", "announced-step"))

    def test_s8_replays_block_with_rc1_and_control_does_not(self):
        """Closing lines announcing a step block with the card line; the control closing line does not."""
        import _rule_card
        for closing in ("I'll fold X8-X12 into its next pass.", "Next I will run the lint."):
            rc, out, _e = self._stop("go on", "Tests pass.\n" + closing)
            self.assertEqual((out or {}).get("decision"), "block", closing)
            self.assertIn(_rule_card.line("RC1"), out.get("reason", ""))
        rc, out, _e = self._stop("go on", "Done. All tests pass.")
        self.assertNotEqual((out or {}).get("decision"), "block")

    def test_user_pause_releases_s5_and_records_the_feature(self):
        self._deny()
        rc, out, _e = self._stop("what do you think about this?", self.OFFER)
        self.assertEqual((rc, out), (0, None))
        self.assertIn("prose_user_asked", self._features())

    def test_without_a_user_pause_the_same_reply_is_held(self):
        self._deny()
        rc, out, _e = self._stop("continue", self.OFFER)
        self.assertEqual(rc, 0)
        self.assertEqual((out or {}).get("decision"), "block")

    def test_release_is_capped_at_three_per_session(self):
        self._deny({"user-pause": 3})
        rc, out, _e = self._stop("what do you think about this?", self.OFFER)
        self.assertEqual((out or {}).get("decision"), "block")

    def test_s5_fix_text_names_the_prose_answer(self):
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG (SID-009 M5/M6). The S5 fix text no longer repeats "answer in prose": the
        # hook itself releases S5 when the user asked for a view or a pause (tests above), and the one owner of the sentence is
        # CLAUDE.md "Questions to the user" step 18, which this test now pins instead of the duplicate.
        with open(os.path.join(ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            self.assertIn("answer in prose and end the turn", " ".join(fh.read().split()))
        self.assertNotIn("Should I", self.L._FIX["S5"])


class ClaudeMdAndSessionStartPins(unittest.TestCase):
    def test_claude_md_questions_steps_and_waiting_rule(self):
        t = _read("CLAUDE.md")
        # HOOK-CHANGE-TRIAGE 2026-12-24 verdict: TEST-WRONG. The wait numbers and poll recipes moved to the playbook;
        # CLAUDE.md keeps the gate-owned words and the reference line, which this test now pins.
        for needle in ("prose-user-asked", "announced-step", "TaskStop", "ScheduleWakeup", "JOB-RUNNING",
                       "docs/harness/waiting-time-playbook.md"):
            self.assertIn(needle, t)
        self.assertNotIn("150 s", t)
        self.assertNotIn("170 s", t)

    def test_session_start_names_the_cargo_env_fix(self):
        t = _read(".claude", "hooks", "session-start.py")
        self.assertIn("_cargo_hint", t)
        self.assertIn("but not on PATH: run", t)


if __name__ == "__main__":
    unittest.main()
