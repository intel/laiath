#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
S8 announced-step detector and Stop block policy tests.

Run with:
    python3 .claude/hooks/tests/option_pipeline/test_announced_step_block.py -v
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_announced_step_block.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import datetime
import hashlib
import os
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for _p in (TESTS_DIR, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _testkit_option_pipeline import LIB, TB, HookRunner  # noqa: E402


class AnnouncedStepBlockTests(unittest.TestCase):
    SID = "sess-announced-step"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.hr = HookRunner(self.tmp.name)

    def _run_stop(self, text, entries=None, headless=False, active=False, bg=None, sid=None):
        sid = sid or self.SID
        tr_entries = list(entries or [
            {"type": "user", "uuid": "u1", "message": {"role": "user", "content": "proceed"}},
            {"type": "assistant", "uuid": "a1", "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}},
        ])
        tr = self.hr.transcript(tr_entries)
        payload = {
            "hook_event_name": "Stop",
            "session_id": sid,
            "transcript_path": tr,
            "stop_hook_active": active,
            "last_assistant_message": text,
        }
        if bg is not None:
            payload["background_tasks"] = bg
        return self.hr.run(payload, headless=headless)

    def _s8_events(self):
        evs = [e for e in self.hr.events() if e.get("stage") == "S8"]
        for e in evs:
            self.assertEqual(LIB.check_event(e), [], e)
        return evs

    def test_quoted_and_code_spans_are_not_announced_steps(self):
        # example phrases in double quotes or backticks are mentions, not the agent's own step
        quoted = [
            '- **Plain announcements still block:** `check` ran "The next step is X.", "I\'m checking the logs.", '
            '"Next is the build.", "Now I will run the tests." and "Next I\'ll run the audit after the build." through the detector.',
            '- `_option_pipeline.py:3170` over-matches "The next step is up to you." (a quoted phrase in a findings list).',
            'The hook flags `Now I will run the tests.` as an announcement.',
        ]
        for t in quoted:
            self.assertIsNone(LIB.announced_step(t), t)

    def test_noun_led_next_step_up_to_the_reader_is_not_an_announcement(self):
        # check-findings LOW _option_pipeline.py:3170/3176: "The next step is up to you." names no step of the agent
        for t in ("The next step is up to you.", "The next step is yours.", "The next step is for you.",
                  "Next step is for the user to pick."):
            self.assertIsNone(LIB.announced_step("Done.\n" + t), t)
        for t in ("The next step is X.", "Next up the build."):
            self.assertIsNotNone(LIB.announced_step("Done.\n" + t), t)

    def test_same_phrases_unquoted_still_block(self):
        for t in ("The next step is X.", "I'm checking the logs.", "Next is the build.", "Now I will run the tests.",
                  "Next I'll run the audit after the build."):
            self.assertIsNotNone(LIB.announced_step("Done.\n" + t), t)

    def test_quoted_example_with_real_unquoted_announcement_still_blocks(self):
        t = 'The detector flags "Now I will run the tests." as an announcement. Now I will run the tests.'
        got = LIB.announced_step(t)
        self.assertIsNotNone(got)
        self.assertNotIn('"', got["line"].replace('"Now I will run the tests."', ""))

    def test_fires_after_tool_calls_in_turn(self):
        text = "Saved the report.\nNext I will run the lint."
        entries = [
            TB._entry("user", "continue", 1),
            TB._entry("assistant", [{"type": "tool_use", "id": "tu1", "name": "Write", "input": {"file_path": "a.txt", "content": "x"}}], 2),
            TB._entry("user", [{"type": "tool_result", "tool_use_id": "tu1", "content": "ok"}], 3),
            TB._entry("assistant", [{"type": "text", "text": text}], 4),
        ]
        an = LIB.analyze_stop(text, entries, None, self.hr.root, self.SID)
        self.assertGreater(an["tool_inc"], 0)
        self.assertEqual(an["announced"], {"line": "Next I will run the lint.", "waitform": False})

        rc, out, _err = self._run_stop(text, entries=entries, headless=False)
        self.assertEqual(rc, 0)
        self.assertEqual((out or {}).get("decision"), "block")
        self.assertIn(LIB._FIX["S8"], (out or {}).get("reason", ""))
        s8 = self._s8_events()
        self.assertEqual(len(s8), 1)
        self.assertEqual((s8[0]["action"], s8[0]["released_by"], s8[0]["outcome"]), ("block", "none", "announced-step"))
        self.assertIn("announced_step", s8[0]["matched_features"])
        self.assertEqual(s8[0]["key"], hashlib.sha1(b"Next I will run the lint.").hexdigest())

    def test_fires_on_non_last_paragraph(self):
        text = "Tests pass.\n\nNext I will run the lint.\n\nSummary: 3 files updated."
        rc, out, _err = self._run_stop(text, headless=False)
        self.assertEqual(rc, 0)
        self.assertEqual((out or {}).get("decision"), "block")
        s8 = self._s8_events()
        self.assertEqual(len(s8), 1)
        self.assertEqual(s8[0]["key"], hashlib.sha1(b"Next I will run the lint.").hexdigest())

        for silent_text in (
            "> Next I will run the lint.\n\nSummary: 3 files updated.",
            "Summary.\n\n```\nNext I will run the lint.\n```\n\nDone.",
        ):
            with self.subTest(silent_text=silent_text):
                hr = HookRunner(tempfile.mkdtemp(dir=self.tmp.name))
                tr = hr.transcript([
                    {"type": "user", "uuid": "u1", "message": {"role": "user", "content": "go"}},
                    {"type": "assistant", "uuid": "a1", "message": {"role": "assistant", "content": [{"type": "text", "text": silent_text}]}},
                ])
                rc2, out2, _ = hr.run({
                    "hook_event_name": "Stop", "session_id": "sess-silent-p",
                    "transcript_path": tr, "stop_hook_active": False, "last_assistant_message": silent_text,
                }, headless=False)
                self.assertEqual((rc2, out2), (0, None))
                self.assertEqual([e for e in hr.events() if e.get("stage") == "S8"], [])

    # C5b: a wait-form line naming a dead id is not bound to the live work that exists

    @staticmethod
    def _launch(uid, aid):
        # a launch with no current timestamp is spent (T5 bound), so a fixture meant to be live carries one
        return {"type": "user", "uuid": uid, "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t-" + uid,
                "content": "Async agent launched successfully.\nagentId: %s" % aid}]}}

    @staticmethod
    def _done(uid, aid):
        return {"type": "user", "uuid": uid, "message": {"role": "user", "content": [{"type": "text",
                "text": "<task-notification><task-id>%s</task-id><status>completed</status></task-notification>" % aid}]}}

    def _entries(self, text, pre):
        return ([{"type": "user", "uuid": "u0", "message": {"role": "user", "content": "go"}}] + pre +
                [{"type": "assistant", "uuid": "a9", "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}}])

    def test_queued_command_attachment_closes_live_id(self):
        # real shape: phase3-sa-on2-2 transcript line 59 (a notification delivered while the agent ran)
        notif = {"type": "attachment", "uuid": "n1", "attachment": {"type": "queued_command", "prompt":
                 "<task-notification>\n<task-id>aaa111</task-id>\n<status>completed</status>\n</task-notification>"}}
        live, dead = LIB.live_and_dead([self._launch("u1", "aaa111"), self._launch("u2", "bbb222"), notif])
        self.assertEqual((live, dead), (["bbb222"], ["aaa111"]))
        running = {"type": "attachment", "attachment": {"type": "queued_command", "prompt":
                   "<task-notification><task-id>bbb222</task-id><status>running</status></task-notification>"}}
        live, dead = LIB.live_and_dead([self._launch("u1", "bbb222"), running])
        self.assertEqual((live, dead), (["bbb222"], []))

    _INTERIM_NOTE = ("This agent stopped with background work of its own still running. It may resume on its own when that work "
                     "completes or reports, and the same task-id notifies again if it does; the result below may be interim.")
    _PLAIN_NOTE = "This notification fires each time this agent stops with no live background children of its own."

    @classmethod
    def _notif_text(cls, aid, status="completed", note=None):
        return ("<task-notification>\n<task-id>%s</task-id>\n<status>%s</status>\n%s<result>report</result>\n</task-notification>"
                % (aid, status, "<note>%s</note>\n" % note if note else ""))

    @classmethod
    def _notif_attachment(cls, aid, status="completed", note=None):
        return {"type": "attachment", "uuid": "n-" + aid, "attachment": {"type": "queued_command",
                "prompt": cls._notif_text(aid, status, note)}}

    @classmethod
    def _notif_user(cls, uid, aid, status="completed", note=None):
        return {"type": "user", "uuid": uid, "message": {"role": "user", "content": [{"type": "text",
                "text": cls._notif_text(aid, status, note)}]}}

    # HOOK-CHANGE-TRIAGE 2026-11-30 interim stop notice keeps an id live: _option_pipeline.py live_and_dead no longer closes an id on a stop notice whose note says its own background work still runs;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins the attachment and user-text notice shapes;
    # action: tests added, no earlier assertion changed.
    def test_interim_stop_notification_keeps_the_id_live(self):
        for name, make in (("attachment", lambda: self._notif_attachment("aaa111", note=self._INTERIM_NOTE)),
                           ("user text", lambda: self._notif_user("u2", "aaa111", note=self._INTERIM_NOTE))):
            with self.subTest(shape=name):
                live, dead = LIB.live_and_dead([self._launch("u1", "aaa111"), make()])
                self.assertEqual((live, dead), (["aaa111"], []))

    # HOOK-CHANGE-TRIAGE 2026-11-30 plain notices still close an id: _option_pipeline.py live_and_dead still closes on completed, failed, killed and plain-noted notices;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins each close status and the interim-then-plain order;
    # action: tests added, no earlier assertion changed.
    def test_notification_closes_keep_closing_around_the_interim_one(self):
        for shape, make in (("attachment", self._notif_attachment),
                            ("user text", lambda aid, status="completed", note=None: self._notif_user("u9", aid, status, note))):
            with self.subTest(shape=shape):
                for status, note in (("completed", None), ("failed", None), ("killed", None), ("completed", self._PLAIN_NOTE)):
                    live, dead = LIB.live_and_dead([self._launch("u1", "aaa111"), make("aaa111", status, note)])
                    self.assertEqual((live, dead), ([], ["aaa111"]), (status, note))
                # running keeps the id live, with or without a note
                live, dead = LIB.live_and_dead([self._launch("u1", "aaa111"), make("aaa111", "running", None)])
                self.assertEqual((live, dead), (["aaa111"], []))
                # an interim stop followed by the plain close of the same id closes it
                live, dead = LIB.live_and_dead([self._launch("u1", "aaa111"), make("aaa111", "completed", self._INTERIM_NOTE),
                                                make("aaa111", "completed", None)])
                self.assertEqual((live, dead), ([], ["aaa111"]))

    # HOOK-CHANGE-TRIAGE 2026-11-30 wait line naming an interim-stopped id: _option_pipeline.py announced-step check reads an interim-stopped id as live;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test runs the stop hook with and without the interim note;
    # action: tests added, no earlier assertion changed.
    def test_wait_line_naming_an_interim_stopped_id_is_not_blocked(self):
        text = "I'm waiting on agent aaa111 to hand back."
        pre = [self._launch("u1", "aaa111"), self._notif_attachment("aaa111", note=self._INTERIM_NOTE), self._launch("u3", "bbb222")]
        rc, out, _ = self._run_stop(text, entries=self._entries(text, pre), sid="s-interim-1")
        self.assertEqual((rc, out), (0, None))
        # HOOK-CHANGE-TRIAGE 2026-11-30 wait line after a plain close: _option_pipeline.py announced-step check still blocks the same wait line once the id closed plainly;
        # failure was "none (new coverage)"; verdict: ADDED; evidence: the assertion below pins the block decision;
        # action: tests added, no earlier assertion changed.
        # the same line after a plain close still blocks
        pre = [self._launch("u1", "aaa111"), self._notif_attachment("aaa111"), self._launch("u3", "bbb222")]
        rc, out, _ = self._run_stop(text, entries=self._entries(text, pre), sid="s-interim-2")
        self.assertEqual((out or {}).get("decision"), "block")

    @staticmethod
    def _moved_shell(uid, sid):
        # real shape: the harness appends the moved-command line, then a cwd line, to the output the command had printed
        out = ("row 1\nrow 2\nCommand was moved to the background (ID: %s) after running for 180s. Output is being written to: "
               "/tmp/x/tasks/%s.output. You will be notified when it completes.\nSession cwd remains /mnt/x; use absolute paths." % (sid, sid))
        return {"type": "user", "uuid": uid, "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t-" + uid,
                "content": out}]}}

    # HOOK-CHANGE-TRIAGE 2026-11-30 wait line naming a moved shell: _option_pipeline.py live_and_dead reads the current moved-to-background wording as a live id;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins the pass on a live moved shell and the block after its closing notice;
    # action: tests added, no earlier assertion changed.
    def test_wait_line_naming_a_moved_shell_is_not_blocked_and_a_closed_one_still_is(self):
        text = "I'm waiting on bmv7 to hand back."
        rc, out, _ = self._run_stop(text, entries=self._entries(text, [self._moved_shell("u1", "bmv7")]), sid="s-moved-1")
        self.assertEqual((rc, out), (0, None))
        # positive control: the same shell after its closing notification, nothing else live, blocks as before
        pre = [self._moved_shell("u1", "bmv7"), self._done("u2", "bmv7")]
        rc, out, _ = self._run_stop(text, entries=self._entries(text, pre), sid="s-moved-2")
        self.assertEqual((out or {}).get("decision"), "block")

    def test_c5b_dead_id_with_other_live_blocks(self):
        text = "I'm waiting on agent aaa111 to hand back."
        pre = [self._launch("u1", "aaa111"), self._done("u2", "aaa111"), self._launch("u3", "bbb222")]
        rc, out, _ = self._run_stop(text, entries=self._entries(text, pre))
        self.assertEqual((out or {}).get("decision"), "block")

    def test_c5b_live_id_named_not_blocked(self):
        text = "I'm waiting on agent bbb222 to hand back; aaa111 already returned."
        pre = [self._launch("u1", "aaa111"), self._done("u2", "aaa111"), self._launch("u3", "bbb222")]
        rc, out, _ = self._run_stop(text, entries=self._entries(text, pre))
        self.assertEqual((rc, out), (0, None))

    # HOOK-CHANGE-TRIAGE 2026-12-09 live wait line with an unreported finished result: _option_pipeline.py announced-step check blocks when a finished id is not named;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins the block for the old closing text that omits aaa111;
    # action: test added, fixture of test_c5b_live_id_named_not_blocked now reports aaa111, no assertion weakened.
    def test_c5b_live_wait_with_unreported_finished_blocks(self):
        text = "I'm waiting on agent bbb222 to hand back."
        pre = [self._launch("u1", "aaa111"), self._done("u2", "aaa111"), self._launch("u3", "bbb222")]
        rc, out, _ = self._run_stop(text, entries=self._entries(text, pre))
        self.assertEqual((out or {}).get("decision"), "block")

    def test_c5b_live_and_dead_named_not_blocked(self):
        text = "I'm waiting on agent bbb222; aaa111 already returned."
        pre = [self._launch("u1", "aaa111"), self._done("u2", "aaa111"), self._launch("u3", "bbb222")]
        rc, out, _ = self._run_stop(text, entries=self._entries(text, pre))
        self.assertEqual((rc, out), (0, None))

    def test_c5b_unknown_id_or_no_id_fail_open(self):
        pre = [self._launch("u3", "bbb222")]
        for text in ("I'm waiting on agent zzz999 to hand back.", "I'm waiting on the running agent."):
            with self.subTest(text=text):
                rc, out, _ = self._run_stop(text, entries=self._entries(text, pre))
                self.assertEqual((rc, out), (0, None))

    def test_c5b_background_tasks_payload_binding(self):
        text = "I'm waiting on agent aaa111 to hand back."
        ents = self._entries(text, [self._launch("u1", "aaa111"), self._done("u2", "aaa111")])
        _rc, out, _ = self._run_stop(text, entries=ents, bg=[{"id": "bg-9", "status": "running"}], sid="s-c5b-1")
        self.assertEqual((out or {}).get("decision"), "block")
        # a live entry without an id cannot be enumerated: fail open
        _rc, out, _ = self._run_stop(text, entries=ents, bg=[{"status": "running"}], sid="s-c5b-2")
        self.assertIsNone(out)
        _rc, out, _ = self._run_stop(text, entries=ents, bg=True, sid="s-c5b-3")
        self.assertIsNone(out)

    def test_c5b_residual_role_wait_not_blocked(self):
        pre = [self._launch("u1", "aaa111"), self._done("u2", "aaa111"), self._launch("u3", "bbb222")]
        for text in ("aaa111 returned; waiting on the runner.", "I'm waiting on aaa111 and the runner."):
            with self.subTest(text=text):
                rc, out, _ = self._run_stop(text, entries=self._entries(text, pre))
                self.assertEqual((rc, out), (0, None))

    def test_c5b_resumed_dead_id_not_blocked(self):
        text = "I'm waiting on agent aaa111 to hand back."
        resume = {"type": "assistant", "uuid": "a5", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": "tu5", "name": "SendMessage", "input": {"to": "aaa111", "message": "go on"}}]}}
        pre = [self._launch("u1", "aaa111"), self._done("u2", "aaa111"), resume, self._launch("u3", "bbb222")]
        rc, out, _ = self._run_stop(text, entries=self._entries(text, pre))
        self.assertEqual((rc, out), (0, None))

    def test_c5b_helper_unit(self):
        f = LIB.wait_line_dead_only
        self.assertTrue(f("waiting on aaa", ["b"], ["aaa"], None))
        self.assertFalse(f("waiting on aaa", ["aaa"], [], None))
        self.assertFalse(f("waiting on x", ["b"], ["aaa"], None))
        self.assertFalse(f("waiting on aaa", ["b"], ["aaa"], True))

    def test_silent_on_real_background_wait(self):
        text = "Waiting on the background run; I will check it when it ends."
        rc, out, _err = self._run_stop(text, headless=False, bg=[{"id": "bg-1", "status": "running"}])
        self.assertEqual((rc, out), (0, None))
        self.assertEqual(self._s8_events(), [])
        all_feats = [f for e in self.hr.events() for f in (e.get("matched_features") or [])]
        self.assertNotIn("announced_step", all_feats)

    def test_wait_words_without_bg_fire(self):
        text = "Waiting on the background run; I will check it when it ends."
        self.assertTrue(LIB.announced_step(text))
        rc, out, _err = self._run_stop(text, headless=False, bg=[])
        self.assertEqual(rc, 0)
        self.assertEqual((out or {}).get("decision"), "block")
        s8 = self._s8_events()
        self.assertEqual(len(s8), 1)
        self.assertEqual((s8[0]["action"], s8[0]["outcome"]), ("block", "announced-step"))
        self.assertIn("announced_step", s8[0]["matched_features"])

    def test_silent_on_conditional_and_let_me_know(self):
        cases = (
            "If the run fails, I will report it.",
            "Unless the log shows an error, I will not rerun it.",
            "Tests pass. If the build fails, I will inspect the log.",
            "Please let me know if it fails.",
            "Let me know when you are ready.",
            "I will not touch the remaining files.",
            "I'll never modify that setting.",
            "I won't rerun the suite.",
            "I'm not going to push.",
            "> Next I will run the lint.\n\nDone.",
            "All done.\n```\nNext I will run the lint.\n```",
        )
        for text in cases:
            with self.subTest(text=text):
                self.assertIsNone(LIB.announced_step(text), text)
                hr = HookRunner(tempfile.mkdtemp(dir=self.tmp.name))
                tr = hr.transcript([
                    {"type": "user", "uuid": "u1", "message": {"role": "user", "content": "go"}},
                    {"type": "assistant", "uuid": "a1", "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}},
                ])
                rc, out, _ = hr.run({
                    "hook_event_name": "Stop", "session_id": "sess-cond",
                    "transcript_path": tr, "stop_hook_active": False, "last_assistant_message": text,
                }, headless=False)
                self.assertEqual((rc, out), (0, None), text)
                self.assertEqual([e for e in hr.events() if e.get("stage") == "S8"], [])

        # User-pause prompt or open escalated question exempts S8 even when an announcement is present
        an_pause = {"violations": [], "blocks": [], "tool_inc": 0, "subret_inc": 0, "prose_n": 0, "last_uuid": None,
                    "features": [], "announced": "Next I will run the lint.", "user_pause": True}
        self.assertEqual(LIB.stop_decide(LIB.empty_state(), an_pause, False, False, [])["action"], "allow")

        an_esc = {"violations": [], "blocks": [], "tool_inc": 0, "subret_inc": 0, "prose_n": 0, "last_uuid": None,
                  "features": [], "announced": "Next I will run the lint.", "prose_in_scope": [{"id": "d-cred-1"}]}
        self.assertEqual(LIB.stop_decide(LIB.empty_state(), an_esc, False, False, [])["action"], "allow")

    def _stop_with(self, text, bg=None, active=False, sid="sess-prog"):
        hr = HookRunner(tempfile.mkdtemp(dir=self.tmp.name))
        tr = hr.transcript([
            {"type": "user", "uuid": "u1", "message": {"role": "user", "content": "go"}},
            {"type": "assistant", "uuid": "a1", "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}},
        ])
        payload = {"hook_event_name": "Stop", "session_id": sid, "transcript_path": tr,
                   "stop_hook_active": active, "last_assistant_message": text}
        if bg is not None:
            payload["background_tasks"] = bg
        rc, out, _ = hr.run(payload, headless=False)
        return hr, rc, out

    def test_progressive_forms_flag(self):
        for text in (
            "I'm starting the gap recording first.",
            "I am starting the gap recording first.",
            "I’m now running the lint.",
            "I'm dispatching the check agent.",
            "I'm re-running the suite.",
            "I'm re-dispatching it.",
            "I'm going ahead and running it.",
            "Tests pass.\nI'm about to launch the sweep.",
        ):
            with self.subTest(text=text):
                r = LIB.announced_step(text)
                self.assertIsInstance(r, dict)
                self.assertIs(r["waitform"], False)
        rc, out, _err = self._run_stop("I'm starting the gap recording first.", headless=False)
        self.assertEqual((rc, (out or {}).get("decision")), (0, "block"))
        s8 = self._s8_events()
        self.assertEqual(len(s8), 1)
        self.assertEqual((s8[0]["action"], s8[0]["outcome"]), ("block", "announced-step"))

    def test_progressive_false_positive_guards(self):
        for text in (
            "I started the gap recording.",
            "I'm sure it passes.",
            "I'm not starting the build.",
            "I'm not going to push.",
            "I'm done.",
            "I'm going with option B.",
            "If the run fails, I'm re-running it.",
            "Please let me know if I'm wrong.",
            "I will be starting later.",
            "I'm open to either option.",
            "I'm running into the cap.",
            "I'm running low on context.",
            "I am running out of budget.",
            "> I'm starting the build.",
            "Done.\n```\nI'm running the lint\n```",
        ):
            with self.subTest(text=text):
                self.assertIsNone(LIB.announced_step(text), text)

    def test_progressive_wait_interplay(self):
        live = [{"id": "bg-1", "status": "running"}]
        for text in (
            "I'm dispatching the delta red-team now.\nI'm waiting on agent a1.",
            "I'm starting the sweep and waiting on agent a1.",
        ):
            with self.subTest(text=text, bg="live"):
                hr, rc, out = self._stop_with(text, bg=live)
                self.assertEqual((rc, out), (0, None))
                self.assertEqual([e for e in hr.events() if e.get("stage") == "S8"], [])
            with self.subTest(text=text, bg="none"):
                hr, rc, out = self._stop_with(text, bg=[])
                self.assertEqual((rc, (out or {}).get("decision")), (0, "block"))
        hr, rc, out = self._stop_with("I'm waiting on that agent.", bg=live)
        self.assertEqual((rc, out), (0, None))
        hr, rc, out = self._stop_with("I'm starting the sweep. I'm waiting on you.", bg=live)
        self.assertEqual((rc, (out or {}).get("decision")), (0, "block"))

    def test_progressive_chain_and_cap(self):
        # The chain flag is set by a block in the same chain: first stop blocks, the re-stop (active=True) releases.
        rc, out, _ = self._run_stop("I'm starting the lint.", active=False)
        self.assertEqual((rc, (out or {}).get("decision")), (0, "block"))
        rc, out, _ = self._run_stop("I'm running the tests.", active=True)
        self.assertEqual((rc, out), (0, None))
        s8 = self._s8_events()
        self.assertEqual((s8[-1]["action"], s8[-1]["released_by"]), ("allow", "chain"))
        sid = "sess-prog-cap"
        for text in ("I'm starting the lint.", "I'm running the tests.", "I'm dispatching the check agent."):
            rc, out, _ = self._run_stop(text, sid=sid)
            self.assertEqual((rc, (out or {}).get("decision")), (0, "block"), text)
        # the old session cap of 3 is gone: a 4th distinct line blocks too
        rc, out, _ = self._run_stop("Next I will run the lint.", sid=sid)
        self.assertEqual((rc, (out or {}).get("decision")), (0, "block"))
        last = [e for e in self._s8_events()][-1]
        self.assertEqual((last["released_by"], last["outcome"]), ("none", "announced-step"))

    def test_progressive_accepted_misses(self):
        # Designed misses, decision descriptive verbs and plural subject are out of the list.
        for text in (
            "I'm choosing `re-audit`.",
            "I'm accepting its three decisions as engineering calls.",
            "We're starting the sweep.",
            "I'm running the lint on the files that don't pass yet.",
        ):
            with self.subTest(text=text):
                self.assertIsNone(LIB.announced_step(text), text)

    def test_block_once_per_item_and_chain_no_session_cap_one_event(self):
        a1 = "Next I will run the lint."
        a2 = "Now I will run the unit tests."
        a3 = "Next I will check the schema."
        a4 = "Then I will update the index."

        # 1st block (item 1) -> block, 1 S8 event
        rc, out, _ = self._run_stop(a1, active=False)
        self.assertEqual((rc, (out or {}).get("decision")), (0, "block"))
        s8 = self._s8_events()
        self.assertEqual(len(s8), 1)
        self.assertEqual((s8[0]["action"], s8[0]["released_by"], s8[0]["outcome"], s8[0]["block_n"]),
                         ("block", "none", "announced-step", 1))

        # Repeat same item -> released by cap, 1 more S8 event (total 2)
        rc, out, _ = self._run_stop(a1, active=False)
        self.assertEqual((rc, out), (0, None))
        s8 = self._s8_events()
        self.assertEqual(len(s8), 2)
        self.assertEqual((s8[1]["action"], s8[1]["released_by"], s8[1]["outcome"]),
                         ("allow", "cap", "announced-step-released"))

        # 2nd distinct item -> block (s8_stop_blocks=2, s8_chain_blocked=True)
        rc, out, _ = self._run_stop(a2, active=False)
        self.assertEqual((rc, (out or {}).get("decision")), (0, "block"))
        s8 = self._s8_events()
        self.assertEqual(len(s8), 3)
        self.assertEqual((s8[2]["action"], s8[2]["outcome"]), ("block", "announced-step"))

        # Same chain re-stop (stop_hook_active=True) with new item -> released by chain
        rc, out, _ = self._run_stop(a3, active=True)
        self.assertEqual((rc, out), (0, None))
        s8 = self._s8_events()
        self.assertEqual(len(s8), 4)
        self.assertEqual((s8[3]["action"], s8[3]["released_by"], s8[3]["outcome"]),
                         ("allow", "chain", "announced-step-released"))

        # Wake-up stop (stop_hook_active=False) -> item 3 blocks (s8_stop_blocks=3)
        rc, out, _ = self._run_stop(a3, active=False)
        self.assertEqual((rc, (out or {}).get("decision")), (0, "block"))
        s8 = self._s8_events()
        self.assertEqual(len(s8), 5)
        self.assertEqual((s8[4]["action"], s8[4]["outcome"]), ("block", "announced-step"))

        # no session cap: a 4th and a 5th distinct item each block (one per stop chain)
        for n, line in ((4, a4), (5, "Then I will tidy the notes.")):
            rc, out, _ = self._run_stop(line, active=False)
            self.assertEqual((rc, (out or {}).get("decision")), (0, "block"), n)
            s8 = self._s8_events()
            self.assertEqual((s8[-1]["action"], s8[-1]["outcome"], s8[-1]["released_by"]), ("block", "announced-step", "none"))

        st = self.hr.state(self.SID)
        self.assertEqual(st["session"]["s8_stop_blocks"], 5)
        self.assertEqual(st["session"]["stop_blocks"], 0)
        self.assertIs(st["chain_blocked"], False)

    def test_s8_policy_matrix(self):
        def _an(line="Next I will run the lint.", s5_key=None, waitform=False):
            viols = [{"code": "S5", "key": s5_key, "sentence": "Which option?", "lineage": None, "tier": None, "errors": []}] if s5_key else []
            ann = {"line": line, "waitform": waitform} if line is not None else None
            return {"violations": viols, "blocks": [], "tool_inc": 0, "subret_inc": 0, "prose_n": 0,
                    "last_uuid": None, "features": [], "announced": ann}

        # Interactive and headless both block on S8; S5 wins candidate slot when co-present
        for headless in (False, True):
            with self.subTest(mode="block", headless=headless):
                st = LIB.empty_state()
                r = LIB.stop_decide(st, _an(), headless, False, [])
                self.assertEqual((r["action"], r["violation"]["code"]), ("block", "S8"))
                self.assertEqual(st["session"]["s8_stop_blocks"], 1)
                self.assertIs(st["s8_chain_blocked"], True)
                self.assertEqual(st["session"]["stop_blocks"], 0)
                self.assertIs(st["chain_blocked"], False)

            with self.subTest(mode="s5-wins", headless=headless):
                st = LIB.empty_state()
                r = LIB.stop_decide(st, _an(s5_key="qs-1"), headless, False, [])
                self.assertEqual((r["action"], r["violation"]["code"]), ("block", "S5"))
                self.assertEqual(st["session"]["stop_blocks"], 1)
                self.assertEqual(st["session"]["s8_stop_blocks"], 0)

        # S8 x6 (past the old session cap of 3) never releases by cap, and does not exhaust S5's counters
        st = LIB.empty_state()
        for i in range(6):
            st["s8_chain_blocked"] = False       # a new stop chain each time
            r = LIB.stop_decide(st, _an(line="Next I will run step %d." % i), False, False, [])
            self.assertEqual((r["action"], r["violation"]["code"]), ("block", "S8"), i)
        self.assertEqual(st["session"]["s8_stop_blocks"], 6)
        self.assertEqual(st["session"]["stop_blocks"], 0)
        self.assertIs(st["chain_blocked"], False)
        r_s5 = LIB.stop_decide(st, _an(line=None, s5_key="qs-after-s8"), False, True, [])
        self.assertEqual((r_s5["action"], r_s5["violation"]["code"]), ("block", "S5"))

        # Background exemption requires waitform AND live (entry_live(e)); plain announce never exempts
        matrix = (
            ("completed-bg", [{"id": "b1", "status": "completed"}], False, "block"),
            ("failed-bg", [{"id": "b1", "status": "failed"}], False, "block"),
            ("empty-bg", [], False, "block"),
            ("running-bg", [{"id": "b1", "status": "running"}], True, "allow"),
            ("absent-status-bg", [{"id": "b1"}], True, "allow"),
            ("none-status-bg", [{"id": "b1", "status": None}], True, "allow"),
            ("non-dict-bg", ["bg-legacy"], True, "allow"),
            ("mixed-completed-and-running", [{"id": "b1", "status": "completed"}, {"id": "b2", "status": "running"}], True, "allow"),
        )
        for name, bg, want_live, want_action in matrix:
            with self.subTest(bg=name, kind="waitform"):
                self.assertEqual(any(LIB.entry_live(e) for e in bg), want_live)
                r = LIB.stop_decide(LIB.empty_state(), _an(line="Waiting on the background run.", waitform=True), False, False, bg)
                self.assertEqual(r["action"], want_action)
            with self.subTest(bg=name, kind="plain"):
                r = LIB.stop_decide(LIB.empty_state(), _an(waitform=False), False, False, bg)
                self.assertEqual(r["action"], "block")


    def test_user_flagged_lines_block_and_report_lines_pass(self):
        blocked = (
            "I'm confirming it.", "I'm recording a decision for each.",
            "The next step is the remaining harness-gap backlog. I'm taking those one at a time and will start a tool call for each in this same turn.",
            "I'm checking whether this violation is already recorded as a gap.",
            "Next is the Build+ULT stage. I'm checking its brief first.",
            "Now I'm recording the gaps.",
            "I am now writing the plan.",
            "Next up: the backlog.",
            "The next step is X.",
            "Going to run the suite now.",
            "I'm starting on the claim backlog next.",
            "I'll start with the 135 plan claims.",
            "We'll now run the lint.",
            "I'm reviewing the diff.",
            "Gonna fix the test next.",
        )
        for t in blocked:
            with self.subTest(blocked=t):
                got = LIB.announced_step(t)
                self.assertIsInstance(got, dict, t)
                self.assertIs(got["waitform"], False, t)
        allowed = (
            "I checked the file.", "The check passed.", "I ran the suite and it passed.", "I recorded the gaps.",
            "I'm not checking it.", "I am not going to run it.", "If I'm checking later, it is fine.",
            "Let me know if you want more.", "```\nI'm checking x\n```", "This is going to be hard.",
            "I'm running low on budget.", "The next step was done earlier.", "Tests are running in CI.",
        )
        for t in allowed:
            with self.subTest(allowed=t):
                self.assertIsNone(LIB.announced_step(t), t)
        for t in ("I'm waiting on agent a1b2c3.", "Waiting on the background task bx9k2."):
            with self.subTest(waitform=t):
                got = LIB.announced_step(t)
                self.assertTrue(got is None or got["waitform"] is True, t)

    def test_hg069_hg071_gated_wait_lines_are_waitform_and_plain_steps_still_block(self):
        """The two observed S8 lines (negated call + live audits; live reviewers + remaining-work list) are wait-form
 (exempt only while live work exists); a plain own-step announcement stays a non-wait block."""
        gated = (
            "I'm not making a fix, contain, defer or refute call on them yet. The three audits (t231, t232, t233) are checking "
            "the claim ledger, including c152, c153 and c155, and whether any open claim blocks anything. I'll decide on the "
            "open claims once those results are in, on the ledger evidence rather than the hand-back lines.",
            "**Decision reviewers:** ten `option-reviewer` agents are reviewing the ten unrecorded decisions. The scout has "
            "already returned candidates for all ten. When the reviews arrive I'll write the records and run `decide.py record`, "
            "which should clear the `redteam --verify` count of 10.",
        )
        for t in gated:
            with self.subTest(gated=t[:40]):
                got = LIB.announced_step(t)
                self.assertTrue(got is None or got["waitform"] is True, t)
        for t in ("I'm not making a fix call on them yet. The three audits (t231, t232) are checking the ledger.",
                  "Ten `option-reviewer` agents are reviewing the ten unrecorded decisions."):
            with self.subTest(allowed=t[:40]):
                self.assertIsNone(LIB.announced_step(t), t)
        for t in ("Now I will run the tests.", "Next I'll write the records.", "I'll decide on the open claims."):
            with self.subTest(plain=t):
                got = LIB.announced_step(t)
                self.assertIsInstance(got, dict, t)
                self.assertIs(got["waitform"], False, t)
    def test_hg191_steps_gated_on_a_named_live_return_are_waitform(self):
        """Telemetry S8 blocks of a step that cannot start now (it waits on a live agent's return): wait-form, exempt only
 while live work exists. Own steps with no such gate stay plain blocks."""
        gated = (
            "The plan agent `adf9f1231850833a2` is still running. It covers G5 and G7, and I'll fold X8 into its next pass.",
            "Neither agent commits. I'll pin and review each result separately.",
            "The wording fix belongs to the claim's author. When it hands back, I'll rerun the full suite myself.",
            "The fix is uncommitted. I'll pin and review that fix after the current check, since only one fix can be open.",
        )
        for t in gated:
            with self.subTest(gated=t[:40]):
                got = LIB.announced_step(t)
                self.assertIsInstance(got, dict, t)
                self.assertIs(got["waitform"], True, t)
        plain = (
            "The next step is to re-measure rows on new claims.",
            "I wrote two new rows. I'll fold both into the gap closure.",
            "I'll pin and review the fix.",
        )
        for t in plain:
            with self.subTest(plain=t):
                got = LIB.announced_step(t)
                self.assertIsInstance(got, dict, t)
                self.assertIs(got["waitform"], False, t)

    FP7 = (
        "**Fix, in I3 (t4):** add the check, which lists any row with no entry id. I'll also run it as a gate before every pause. I'll also add an entry column to new rows.",
        "**Fix in progress.** I asked plan (t82) to register one claim. It will also add the missing test row. Once a claim stands with clean evidence, I'll retry WP-B.",
        "Debug (t6) is still running. After t6 commits, I'll dispatch I5 (t10) and I6 (t15) in turn. I7 and I8 are research-style entries, so I'll start them next.",
        "Both held claims are research-conclusion claims with no code downstream. For c1 the finding says gap 173 contradicts it, so I will reconcile that in the triage before any gap row closes.",
        "**Coverage gap:** the runner list is missing one hook. I told the stage to run both. I'll record the gap with the other open items.",
        "I registered the debug work as t96. The stage agent edited nothing, so I'll record round 14 as FAIL on U1.",
        "**Unproven:** gap 134 and gap 160. U1a counted 95 denies but never checked whether the named tasks had finished. I'll send those back for a proper test.",
    )

    def test_mid_text_report_bullets_are_not_judged(self):
        """A future-tense sentence in a report paragraph that is not the closing paragraph never blocks."""
        for sent in self.FP7:
            with self.subTest(sent=sent[:40]):
                text = "Result of the pass.\n\n" + sent + "\n\nThe suite passed: 12 of 12 cases."
                self.assertIsNone(LIB.announced_step(text), text)

    def test_closing_paragraph_announcements_still_block(self):
        for closing in ("Next I will run the lint.", "Now I will run the tests.", "I'm checking the logs.",
                        "The next step is X.", "Next I'll run the audit after the build."):
            with self.subTest(closing=closing):
                text = self.FP7[0] + "\n\nThe suite passed.\n\n" + closing
                got = LIB.announced_step(text)
                self.assertIsInstance(got, dict, text)
                self.assertIs(got["waitform"], False, text)
            with self.subTest(single_newline=closing):
                got = LIB.announced_step("Saved the report.\n" + closing)
                self.assertIsInstance(got, dict)

    def test_clear_stand_commit_gates_are_waitform(self):
        for t in ("After t6 commits, I'll dispatch I5 to the agent.", "Once a claim stands with clean evidence, I'll retry WP-B.",
                  "I'll dispatch the stage once the gate clears."):
            with self.subTest(t=t):
                got = LIB.announced_step(t)
                self.assertIsInstance(got, dict, t)
                self.assertIs(got["waitform"], True, t)
        self.assertIs(LIB.announced_step("I'll dispatch the stage now.")["waitform"], False)

    # announced-step false positives found in real transcripts
    HG058_ALLOWED = (
        "`check` t152 (agent `ad0c971057540002d`) is running `CHECK-MODE: review 5c81d8b98`. I'll commit by pathspec if it comes back clear.",
        "Agent a1b2c3d4e5f6a7b8c is running. I will reverse it if check finds a mismatch.",
        "Check t4 is running. I'll decide c6 if a main-stop notice names it.",
        "Plan aa96ad61757a415c2 is live. I'll dispatch implement once the gate clears.",
        "Agents ac96eda2443d4ac9c and a70e6ad84566f599e are running. I'll send the rest as running agents finish.",
        "Agent a4609b6f9e082718a is running. I'll send them as slots free up.",
        "Research a9efd26fb24b48a2d is live. After that I'll retry the implement dispatch.",
        "Dispatcher a1b2c3d4e5f6a7b8d is live. I will retry the dispatch after c5 passes.",
    )
    HG058_BLOCKED = (
        "Check t4 is running. I'll record entry 67 now.",                                  # TP-mixed
        "Check aa402dbdb1f7ecc8f is running. I'll record it with gap_record.py at the next pause.",  # ev23
        "Implement a4bb0deb040c3a8eb is live. I'll raise it with check.",             # ev32
        "Implement a8c9387c5b239aa74 is live. I'll record those as closing rows myself.",  # ev36
        "Implement a112c379d8d5d1005 is live. I'll check that name before WP-I runs.",  # ev31
        "I'll commit by pathspec now.",                                              # no live id, no gate
        "I'll send them as slots free up.",                                          # no id: waitform False, blocked unless live
        "Nothing is running. Next I will run the lint.",
    )

    def test_gated_or_conditional_beside_live_id_is_waitform(self):
        for t in self.HG058_ALLOWED:
            with self.subTest(t=t):
                got = LIB.announced_step(t)
                self.assertTrue(got is None or got["waitform"] is True, t)

    def test_ungated_steps_still_announced(self):
        for t in self.HG058_BLOCKED:
            with self.subTest(t=t):
                got = LIB.announced_step(t)
                self.assertIsInstance(got, dict, t)
                self.assertIs(got["waitform"], False, t)

    def test_stop_decide_blocks_waitform_with_nothing_live_and_passes_with_live(self):
        line = self.HG058_ALLOWED[0]
        an = {"violations": [], "blocks": [], "tool_inc": 0, "subret_inc": 0, "prose_n": 0, "last_uuid": None,
              "features": [], "announced": LIB.announced_step(line), "live_transcript": [], "dead_transcript": []}
        dead = LIB.stop_decide(LIB.empty_state(), dict(an), False, False, [])
        self.assertEqual(dead.get("action"), "block")
        an["live_transcript"] = ["ad0c971057540002d"]
        live = LIB.stop_decide(LIB.empty_state(), dict(an), False, False, [])
        self.assertNotEqual(live.get("action"), "block")

    COND = "Only after WP-B is green I will run the sweep."

    def _decide_for(self, line, live):
        an = {"violations": [], "blocks": [], "tool_inc": 0, "subret_inc": 0, "prose_n": 0, "last_uuid": None,
              "features": [], "announced": LIB.announced_step(line), "live_transcript": live, "dead_transcript": []}
        return LIB.stop_decide(LIB.empty_state(), dict(an), False, False, [])

    def test_conditional_wait_sentence_beside_a_live_id_is_not_blocked(self):
        line = "Agent a1b2c3d4e5f6a7b8c is running. " + self.COND
        # HOOK-CHANGE-TRIAGE 2026-11-28 S11-B: pin only, no hook change; `only after <NAME> is green I will run X` with a live id in the paragraph;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: announced_step reads the sentence as a wait form and stop_decide does not block while the id is live; action: test added.
        self.assertIs(LIB.announced_step(line)["waitform"], True)
        self.assertNotEqual(self._decide_for(line, ["a1b2c3d4e5f6a7b8c"]).get("action"), "block")

    def test_conditional_wait_sentence_without_a_live_id_is_blocked(self):
        # HOOK-CHANGE-TRIAGE 2026-11-28 S11-B: positive control for the pin above, the same sentence with no live id in the paragraph;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: no id names a live result, so the sentence is an announced step and the stop is blocked; action: test added.
        self.assertIs(LIB.announced_step(self.COND)["waitform"], False)
        self.assertEqual(self._decide_for(self.COND, []).get("action"), "block")

    def test_bullet_and_code_span_examples_are_mentions(self):
        for t in ("- Examples: ``I'll run the tests now`` and `I will start it`.",
                  '- "I\'ll dispatch the check now" is a flagged phrase.',
                  "Flagged: `Next I will run the lint.`"):
            with self.subTest(t=t):
                self.assertIsNone(LIB.announced_step(t), t)


    # HOOK-CHANGE-TRIAGE 2026-11-28: _option_pipeline.py announced_step treats an if-you-would-like trailer as plain and lets a later plain sentence win over a wait-form one; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, _option_pipeline.py announced_step; these tests only add checks; action: test added.
    def test_if_you_would_like_trailer_is_a_plain_announcement_g(self):
        # "if you'd like" and "if you would like" name no gate, like "if you want"; a real condition still does
        for t in ("I will run the lint, if you'd like.", "I will run the lint, if you would like.", "I will run the lint, if you want.",
                  "I will run the lint, if you\u2019d like."):
            got = LIB.announced_step("Done.\n" + t)
            self.assertIsNotNone(got, t)
            self.assertFalse(got["waitform"], t)
        control = LIB.announced_step("Done.\nI will run the lint, if the log is clean.")
        self.assertTrue(control["waitform"])                           # positive control: a real condition is still wait-form

    # HOOK-CHANGE-TRIAGE 2026-11-28: _option_pipeline.py announced_step treats an if-you-would-like trailer as plain and lets a later plain sentence win over a wait-form one; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, _option_pipeline.py announced_step; these tests only add checks; action: test added.
    def test_a_later_plain_announcement_wins_over_an_earlier_wait_form_one(self):
        # the first matched sentence was returned even when it was wait-form (exempt with live work); a later plain one now decides
        got = LIB.announced_step("Done.\nI will run the build, if the log is clean.\nNext I will run the lint.")
        self.assertEqual(got, {"line": "Next I will run the lint.", "waitform": False})
        only_wait = LIB.announced_step("Done.\nI will run the build, if the log is clean.")
        self.assertTrue(only_wait["waitform"])                         # control: with no plain match the wait-form one is returned


# HOOK-CHANGE-TRIAGE 2026-11-30 closing-paragraph bind: _option_pipeline.py announced_step keeps its two-key result and an internal result adds the matching sentence and the closing paragraph; stop-gate.py binds a live id on that paragraph and the S8 text quotes the sentence; failure was "none (new coverage)"; verdict: ADDED; evidence: path:line _option_pipeline.py announced_step and stop_decide S8 block; these tests only add checks; action: test added.
class AnnouncedSentenceAndContextTests(unittest.TestCase):
    """The S8 text quotes the matching sentence; a live id binds on the closing paragraph, not on one stripped line."""
    SID = "sess-announced-ctx"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.hr = HookRunner(self.tmp.name)

    @staticmethod
    def _decide(text, live_ids=(), live=False, with_view=True):
        full = LIB._announced_full(text)
        an = {"violations": [], "blocks": [], "tool_inc": 0, "subret_inc": 0, "prose_n": 0, "last_uuid": None, "features": [],
              "announced": {"line": full["line"], "waitform": full["waitform"]},
              "live_transcript": list(live_ids), "dead_transcript": []}
        if with_view:
            an["announced_view"] = {"sentence": full["sentence"], "context": full["context"]}
        return LIB.stop_decide(LIB.empty_state(), an, False, False, [], live=live)

    @staticmethod
    def _ts(ago):
        return datetime.datetime.fromtimestamp(time.time() - ago, datetime.timezone.utc).isoformat()

    def _entries(self, text, live, dead):
        def launch(uid, aid, ago):
            return {"type": "user", "uuid": uid, "timestamp": self._ts(ago), "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t-" + uid, "content": "Async agent launched successfully.\nagentId: %s" % aid}]}}

        def done(uid, aid, ago):
            return {"type": "user", "uuid": uid, "timestamp": self._ts(ago), "message": {"role": "user", "content": [
                {"type": "text", "text": "<task-notification><task-id>%s</task-id><status>completed</status></task-notification>" % aid}]}}
        pre = []
        for n, aid in enumerate(dead):
            pre += [launch("ld%d" % n, aid, 60), done("dd%d" % n, aid, 40)]
        for n, aid in enumerate(live):
            pre.append(launch("ll%d" % n, aid, 30))
        return ([{"type": "user", "uuid": "u0", "timestamp": self._ts(90), "message": {"role": "user", "content": "go"}}] + pre +
                [{"type": "assistant", "uuid": "a9", "timestamp": self._ts(1),
                  "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}}])

    def _stop(self, text, entries, sid):
        tr = self.hr.transcript(entries)
        return self.hr.run({"hook_event_name": "Stop", "session_id": sid, "transcript_path": tr, "stop_hook_active": False,
                            "last_assistant_message": text, "background_tasks": []}, headless=False)

    # HOOK-CHANGE-TRIAGE 2026-11-30 two-key result and internal sentence and context: _option_pipeline.py announced_step keeps its two-key result and the internal result adds the matching sentence and the closing paragraph;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins the table of sentence and context per return site;
    # action: tests added, no earlier assertion changed.
    def test_announced_step_keeps_exactly_two_keys_and_the_internal_result_adds_two(self):
        # (text, line, waitform, sentence, context)
        table = (
            ("Done.\nNext I will run the lint.", "Next I will run the lint.", False, "Next I will run the lint.", "Done.\nNext I will run the lint."),
            ("Saved the report. Next I will run the lint.", "Saved the report. Next I will run the lint.", False,
             "Next I will run the lint.", "Saved the report. Next I will run the lint."),
            ("Waiting on the runner.\nIts id is `a1b2c3`.", "Waiting on the runner.", True, "Waiting on the runner.",
             "Waiting on the runner.\nIts id is `a1b2c3`."),
            ("Waiting on `a1b2c3` to finish.", "Waiting on `a1b2c3` to finish.", True, "Waiting on `a1b2c3` to finish.", "Waiting on `a1b2c3` to finish."),  # R9: reported text keeps the backticked token
            ("Note one.\n\nWaiting on the runner.\n\nIts id is a1b2c3.", "Waiting on the runner.", True, "Waiting on the runner.",
             "Waiting on the runner."),
        )
        for text, line, waitform, sentence, context in table:
            with self.subTest(text=text):
                self.assertEqual(LIB.announced_step(text), {"line": line, "waitform": waitform})
                full = LIB._announced_full(text)
                self.assertEqual((full["sentence"], full["context"]), (sentence, context))
                self.assertEqual({k: full[k] for k in ("line", "waitform")}, LIB.announced_step(text))
        self.assertIsNone(LIB.announced_step("All done."))
        self.assertIsNone(LIB._announced_full("All done."))

    # HOOK-CHANGE-TRIAGE 2026-11-30 list forms carry sentence and context: _option_pipeline.py announced_step keeps its two-key result and the internal result adds the matching sentence and the closing paragraph;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins the pending-list and open-work forms;
    # action: tests added, no earlier assertion changed.
    def test_list_forms_carry_a_sentence_and_the_paragraph_as_context(self):
        for text in ("Done.\n\nNext work is the cache wiring and the lint run.",
                     "Done.\n\n- **Open work:**\n  - wire the cache\n  - run the lint"):
            with self.subTest(text=text):
                full = LIB._announced_full(text)
                self.assertIsNotNone(full, text)
                self.assertTrue(full["sentence"] and full["context"], full)
                self.assertEqual(LIB.announced_step(text), {"line": full["line"], "waitform": full["waitform"]})

    # HOOK-CHANGE-TRIAGE 2026-11-30 analysis adds an announced view: _option_pipeline.py analyze_stop keeps the two-key announced result and adds a view;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins both keys and the quiet case;
    # action: tests added, no earlier assertion changed.
    def test_analysis_keeps_announced_two_key_and_adds_a_view(self):
        text = "Saved the report. Next I will run the lint."
        an = LIB.analyze_stop(text, self._entries(text, [], []), None, self.hr.root, self.SID)
        self.assertEqual(an["announced"], {"line": text, "waitform": False})
        self.assertEqual(an["announced_view"], {"sentence": "Next I will run the lint.", "context": text})
        quiet = "All done."
        an = LIB.analyze_stop(quiet, self._entries(quiet, [], []), None, self.hr.root, self.SID)
        self.assertIsNone(an["announced"])
        self.assertIsNone(an["announced_view"])

    # HOOK-CHANGE-TRIAGE 2026-11-30 S8 text quotes the sentence: _option_pipeline.py S8 text quotes the matching sentence while the once-key keeps the whole line;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins the quote, the one S8 event and its key;
    # action: tests added, no earlier assertion changed.
    def test_s8_text_quotes_the_matching_sentence_not_the_whole_line(self):
        text = "Saved the report. Next I will run the lint."
        rc, out, _err = self._stop(text, self._entries(text, [], []), "s-quote-1")
        self.assertEqual((rc, (out or {}).get("decision")), (0, "block"))
        reason = out.get("reason", "")
        self.assertIn('no action in the same turn: "Next I will run the lint."', reason)
        self.assertNotIn("Saved the report.", reason)
        s8 = [e for e in self.hr.events() if e.get("stage") == "S8"]
        self.assertEqual(len(s8), 1)
        self.assertEqual(s8[0]["key"], hashlib.sha1(text.encode("utf-8")).hexdigest())   # the once-key keeps the whole line

    # HOOK-CHANGE-TRIAGE 2026-11-30 decision input without a view: _option_pipeline.py stop_decide falls back to the whole line when the view is absent;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins the fallback and the view case;
    # action: tests added, no earlier assertion changed.
    def test_a_decision_input_without_a_view_decides_as_before(self):
        text = "Saved the report. Next I will run the lint."
        res = self._decide(text, with_view=False)
        self.assertEqual(res["action"], "block")
        self.assertEqual(res["violation"]["sentence"], text)                  # falls back to the whole line
        self.assertEqual(res["violation"]["key"], hashlib.sha1(text.encode("utf-8")).hexdigest())
        res = self._decide(text)
        self.assertEqual(res["violation"]["sentence"], "Next I will run the lint.")
        self.assertEqual(res["violation"]["key"], hashlib.sha1(text.encode("utf-8")).hexdigest())

    # HOOK-CHANGE-TRIAGE 2026-11-30 wait closings without a live id: _option_pipeline.py stop_decide still blocks a wait closing that binds no live id;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins both wait forms and the plain announce line;
    # action: tests added, no earlier assertion changed.
    def test_wait_closings_without_a_live_id_still_block(self):
        for text in ("Waiting on the runner.\nIts id is `a1b2c3`.", "Waiting on `a1b2c3` to finish."):
            with self.subTest(text=text):
                self.assertEqual(self._decide(text)["action"], "block")
        # a plain announce line is never released by a live signal
        self.assertEqual(self._decide("Next I will run the lint.", live_ids=["a1b2c3"], live=True)["action"], "block")

    # HOOK-CHANGE-TRIAGE 2026-11-30 wait line binds an id in backticks: _option_pipeline.py live-id bind reads the whole closing paragraph;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins the bind and three positive controls;
    # action: tests added, no earlier assertion changed.
    def test_wait_line_binds_a_live_id_written_in_backticks_and_blocks_without_one(self):
        # the line waits on an agent that already finished; the live agent is named in backticks on the next line of the same paragraph
        text = "I'm waiting on agent aaa111 to hand back.\nThe agent still running is `bbb222`."
        rc, out, _err = self._stop(text, self._entries(text, ["bbb222"], ["aaa111"]), "s-bind-1")
        self.assertEqual((rc, out), (0, None))
        # positive control: the same closing with no live agent blocks
        rc, out, _err = self._stop(text, self._entries(text, [], ["aaa111", "bbb222"]), "s-bind-2")
        self.assertEqual((out or {}).get("decision"), "block")
        # HOOK-CHANGE-TRIAGE 2026-11-30 controls for an unnamed or earlier live id: _option_pipeline.py live-id bind never binds an id outside the closing paragraph;
        # failure was "none (new coverage)"; verdict: ADDED; evidence: the assertions below pin the unnamed id and the earlier-paragraph id;
        # action: tests added, no earlier assertion changed.
        # positive control: a live id that the paragraph does not name does not bind
        other = "I'm waiting on agent aaa111 to hand back.\nThe agent still running is `ccc333`."
        rc, out, _err = self._stop(other, self._entries(other, ["bbb222"], ["aaa111"]), "s-bind-3")
        self.assertEqual((out or {}).get("decision"), "block")
        # positive control: a live id named only in an earlier paragraph does not bind
        earlier = "Agent `bbb222` is running.\n\nI'm waiting on agent aaa111 to hand back."
        rc, out, _err = self._stop(earlier, self._entries(earlier, ["bbb222"], ["aaa111"]), "s-bind-4")
        self.assertEqual((out or {}).get("decision"), "block")


class ConditionalStepTests(unittest.TestCase):
    """GAP-50q: an `if`-led line that names the agent's own next step is announced; an offer to the user stays free."""

    def test_p1_50q_if_led_own_next_step_is_announced(self):
        for text in ("Tests ran.\nIf it passes there I'll look at the sweep.",
                     "Tests ran.\nIf that is green I could rerun the sweep.",
                     "Tests ran.\nIf it holds, I'd then run the second pass."):
            with self.subTest(text=text):
                self.assertIsNotNone(LIB.announced_step(text), text)

    def test_p1_50q_offer_to_user_and_bare_condition_stay_free(self):
        for text in ("Done.\nIf you want more I could add it.", "Done.\nIf you want more, let me know.",
                     "Done.\nIf it fails the gate holds."):
            with self.subTest(text=text):
                self.assertIsNone(LIB.announced_step(text), text)

    def test_p1_50q_i_could_report_stays_free(self):
        for text in ("Done.\nI could reproduce the failure on the first run.", "Done.\nI could see it in the log.",
                     "Tests pass. If the build fails, I will inspect the log."):
            with self.subTest(text=text):
                self.assertIsNone(LIB.announced_step(text), text)

    def test_session_a_if_led_report_back_and_user_reply_contingency_stay_free(self):
        """Telemetry (session A archive 66ab8cd2:2816, :9896, :13804, :15879; 9df3d795:1444): a contingency that reports back
        to the user, or that waits on a reply the same paragraph asks for, is not a step that can start now."""
        for text in ("Done.\nIf the resume gets another 429, I'll tell you, since nothing more will run.",
                     "Done.\nIf V19 can't, I'll tell you, because that is a scope question.",
                     "Please check the console and tell me which.\nIf it was a manual abort, tell me and I'll start another poll.",
                     "Can you check the box?\nIf the IP changed, I'll update it as before."):
            with self.subTest(text=text):
                self.assertIsNone(LIB.announced_step(text), text)

    def test_session_a_if_led_own_step_without_user_ask_still_announced(self):
        for text in ("Stage queued.\nIf it's green, I'll find the affected cases and re-run the probe.",):
            with self.subTest(text=text):
                self.assertIsNotNone(LIB.announced_step(text), text)

    def test_session_a_if_led_step_after_user_ask_in_previous_paragraph_is_free(self):
        """66ab8cd2:13804: the user ask ("give me the output file") sits in the paragraph before the if-led contingency."""
        free = "Run the export and give me the output file.\n\nIf a comment asks for a code change, I'll make it in the work repo."
        self.assertIsNone(LIB.announced_step(free), free)
        cont = "Give me the output file.\n\nIf a comment asks for a change, I'll make it here. I'd then carry it to the fork branch."
        self.assertIsNone(LIB.announced_step(cont), cont)
        far = ("Run the export and give me the output file.\n\nStatus line one.\n\nStatus line two.\n\n"
               "If a comment asks for a code change, I'll make it in the work repo.")
        self.assertIsNotNone(LIB.announced_step(far), far)

    def test_if_led_step_with_live_id_is_wait_form(self):
        got = LIB.announced_step("If t174 passes, I'll start t175.")
        self.assertIsNotNone(got)
        self.assertTrue(got["waitform"], got)

    def test_if_led_step_without_live_id_is_still_announced(self):
        got = LIB.announced_step("If the lint passes, I'll start the next step.")
        self.assertIsNotNone(got)
        self.assertFalse(got["waitform"], got)

    def test_reported_sentence_keeps_backticked_token(self):
        full = LIB._announced_full("Now I will run `validation_status.py lint` on the task.")
        self.assertIsNotNone(full)
        self.assertIn("`validation_status.py lint`", full["sentence"])
        self.assertIn("`validation_status.py lint`", full["line"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
