#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Live-work signal tests for the S8 announced-step wait-form exemption.

Run with:
    python3 .claude/hooks/tests/option_pipeline/test_announce_live_work.py -v
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_announce_live_work.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import datetime
import hashlib
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for _p in (TESTS_DIR, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _testkit_option_pipeline import LIB, TB, HookRunner  # noqa: E402


class AnnounceLiveWorkTests(unittest.TestCase):
    SID = "sess-announce-live"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.hr = HookRunner(self.tmp.name)

    def _run_stop(self, text, entries=None, bg=None, sid=None, hr=None):
        runner = hr or self.hr
        sid = sid or self.SID
        tr_entries = list(entries) if entries is not None else [
            TB._entry("user", "proceed", 1),
            TB._entry("assistant", [{"type": "text", "text": text}], 2),
        ]
        tr = runner.transcript(tr_entries)
        payload = {
            "hook_event_name": "Stop",
            "session_id": sid,
            "transcript_path": tr,
            "stop_hook_active": False,
            "last_assistant_message": text,
        }
        if bg is not None:
            payload["background_tasks"] = bg
        return runner.run(payload, headless=False)

    def _s8_events(self, hr=None):
        runner = hr or self.hr
        # shadow events (outcome release-shadow:F<n>) are observability only; the verdict under test is the non-shadow S8 events
        evs = [e for e in runner.events() if e.get("stage") == "S8" and not str(e.get("outcome") or "").startswith("release-shadow:")]
        for e in evs:
            self.assertEqual(LIB.check_event(e), [], e)
        return evs

    @staticmethod
    def _fresh(entries):
        # a launch older than the T5 bound leaves the live set, so a fixture meant to be live carries a current timestamp
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        for e in entries:
            e["timestamp"] = ts
        return entries

    def _agent_launch_entries(self, agent_id="ag-101", idx=1):
        return self._fresh([
            TB._entry("user", "start work", idx),
            TB._entry("assistant", [{
                "type": "tool_use",
                "id": "tu-ag-%s" % agent_id,
                "name": "Agent",
                "input": {"subagent_type": "check", "prompt": "check it", "run_in_background": True},
            }], idx + 1),
            TB._entry("user", [{
                "type": "tool_result",
                "tool_use_id": "tu-ag-%s" % agent_id,
                "content": [{"type": "text", "text": "Async agent launched successfully.\nagentId: %s\noutput_file: .laiath/tmp/x" % agent_id}],
            }], idx + 2),
        ])

    def _shell_launch_entries(self, shell_id="sh-202", idx=1):
        return self._fresh([
            TB._entry("user", "run tests", idx),
            TB._entry("assistant", [{
                "type": "tool_use",
                "id": "tu-sh-%s" % shell_id,
                "name": "Bash",
                "input": {"command": "pytest", "run_in_background": True},
            }], idx + 1),
            TB._entry("user", [{
                "type": "tool_result",
                "tool_use_id": "tu-sh-%s" % shell_id,
                "content": "Command running in background with ID: %s. Output is being written to .laiath/tmp/out." % shell_id,
            }], idx + 2),
        ])

    def _task_notification(self, task_id, status="completed", idx=10):
        body = (
            "<task-notification>\n"
            "<task-id>%s</task-id>\n"
            "<status>%s</status>\n"
            "<result>done</result>\n"
            "</task-notification>" % (task_id, status)
        )
        e = TB._entry("user", body, idx)
        e["origin"] = {"kind": "task-notification"}
        return e

    def _padded_entries(self, tail_entries):
        pad_text = "x" * (LIB.TAIL_BYTES + 2048)
        return [TB._entry("assistant", [{"type": "text", "text": pad_text}], 0)] + list(tail_entries)

    def test_live_work_from_transcript(self):
        ag = self._agent_launch_entries("ag-a1")
        self.assertEqual(LIB.live_work(ag), ["ag-a1"])

        # <status>running</status> notification keeps it live; <agent-message> never closes it
        running_notif = self._task_notification("ag-a1", status="running", idx=5)
        agent_msg = TB._entry("user", '<agent-message from="ag-a1"><task-id>ag-a1</task-id><status>completed</status></agent-message>', 6)
        assistant_quote = TB._entry("assistant", [{"type": "text", "text": "<task-notification><task-id>ag-a1</task-id><status>completed</status></task-notification>"}], 7)
        self.assertEqual(LIB.live_work(ag + [running_notif, agent_msg, assistant_quote]), ["ag-a1"])

        # completed notification removes it
        done_notif = self._task_notification("ag-a1", status="completed", idx=8)
        self.assertEqual(LIB.live_work(ag + [done_notif]), [])

        # shell launch -> live; failed/completed notification -> not live
        sh = self._shell_launch_entries("bash-9z")
        self.assertEqual(LIB.live_work(sh), ["bash-9z"])
        self.assertEqual(LIB.live_work(sh + [self._task_notification("bash-9z", status="failed", idx=9)]), [])

    def test_live_agent_child_makes_wait_silent(self):
        wait_line = "Waiting on ag-child; I will inspect its output when it finishes."
        entries = self._agent_launch_entries("ag-child") + [
            TB._entry("assistant", [{"type": "text", "text": wait_line}], 5),
        ]
        rc, out, _err = self._run_stop(wait_line, entries=entries)
        self.assertEqual((rc, out), (0, None))
        self.assertEqual(self._s8_events(), [])

    def test_completed_background_entry_not_live(self):
        for status in ("completed", "failed", "killed"):
            with self.subTest(status=status):
                self.assertFalse(LIB.entry_live({"id": "b1", "status": status}))
        wait_line = "Waiting on b1; I will check the result once done."
        rc, out, _err = self._run_stop(wait_line, bg=[{"id": "b1", "status": "completed"}])
        self.assertEqual(rc, 0)
        self.assertEqual((out or {}).get("decision"), "block")
        s8 = self._s8_events()
        self.assertEqual(len(s8), 1)
        self.assertEqual((s8[0]["action"], s8[0]["outcome"]), ("block", "announced-step"))

    def test_announce_live_matrix(self):
        wait_line = "I'm waiting on c59; I will continue when it finishes."
        plain_line = "I'll run the next verification pass."

        def _fresh_hr(tag):
            return HookRunner(tempfile.mkdtemp(dir=self.tmp.name))

        # 1. wait line + running background agent (transcript) -> silent
        hr1 = _fresh_hr("1")
        e1 = self._agent_launch_entries("c59") + [TB._entry("assistant", [{"type": "text", "text": wait_line}], 5)]
        self.assertEqual(self._run_stop(wait_line, entries=e1, sid="s1", hr=hr1)[:2], (0, None))
        self.assertEqual(self._s8_events(hr1), [])

        # 2. wait line + completed notification seen -> fires
        hr2 = _fresh_hr("2")
        e2 = self._agent_launch_entries("c59") + [self._task_notification("c59", "completed", 5),
                                                  TB._entry("assistant", [{"type": "text", "text": wait_line}], 6)]
        rc2, out2, _ = self._run_stop(wait_line, entries=e2, sid="s2", hr=hr2)
        self.assertEqual((rc2, (out2 or {}).get("decision")), (0, "block"))
        self.assertEqual(self._s8_events(hr2)[0]["outcome"], "announced-step")

        # 3. wait line + payload running entry -> silent
        hr3 = _fresh_hr("3")
        self.assertEqual(self._run_stop(wait_line, bg=[{"id": "c59", "status": "running"}], sid="s3", hr=hr3)[:2], (0, None))
        self.assertEqual(self._s8_events(hr3), [])

        # 4. "I'm waiting on c59" with nothing live after 5 counted calls -> fires
        hr4 = _fresh_hr("4")
        blk = TB._fence(TB._t0_block(1, "Keep cache in memory for the test"))
        msg4 = "Notes saved.\n\n" + blk + "\nI'm waiting on c59."
        e4 = [TB._entry("user", "go", 1)]
        idx = 2
        for n in range(1, 6):
            tid = "tu-r-%d" % n
            e4.append(TB._entry("assistant", [{"type": "tool_use", "id": tid, "name": "Read", "input": {"file_path": ".laiath/tmp/f%d" % n}}], idx))
            e4.append(TB._entry("user", [{"type": "tool_result", "tool_use_id": tid, "content": "ok"}], idx + 1))
            idx += 2
        e4.append(TB._entry("assistant", [{"type": "text", "text": msg4}], idx))
        rc4, out4, _ = self._run_stop(msg4, entries=e4, bg=[], sid="s4", hr=hr4)
        self.assertEqual((rc4, (out4 or {}).get("decision")), (0, "block"))
        self.assertEqual(self._s8_events(hr4)[0]["outcome"], "announced-step")

        # 5. "waiting on you / the user" -> silent
        for umsg in ("I'm waiting on you.", "Waiting on the user."):
            hr5 = _fresh_hr("5")
            res5 = self._run_stop(umsg, bg=[], sid="s5", hr=hr5)
            if umsg == "I'm waiting on you.":
                # HOOK-CHANGE-TRIAGE 2026-12-09 waiting-on-you-handover: failure was "(0, None) expected, got a block" for the bare
                # "I'm waiting on you." (no live id, no d- id): the handover rule holds a closing that hands an item to the user with no escalation record
                # as S5; verdict: BOTH (row 5 pinned "no S8", which still holds and is asserted below; "Waiting on the user." stays silent).
                self.assertEqual((res5[0], (res5[1] or {}).get("decision")), (0, "block"))
                self.assertIn("Stop check S5", res5[1]["reason"])
            else:
                self.assertEqual(res5[:2], (0, None))
            self.assertEqual(self._s8_events(hr5), [])

        # 6. "If X returns I will Y" -> silent
        hr6 = _fresh_hr("6")
        self.assertEqual(self._run_stop("If X returns I will Y.", bg=[], sid="s6", hr=hr6)[:2], (0, None))
        self.assertEqual(self._s8_events(hr6), [])

        # 7. fenced or quoted -> silent
        for fmsg in ("Done.\n```\nNext I will run X.\n```", "Done.\n> I'm waiting on c59."):
            hr7 = _fresh_hr("7")
            self.assertEqual(self._run_stop(fmsg, bg=[], sid="s7", hr=hr7)[:2], (0, None))
            self.assertEqual(self._s8_events(hr7), [])

        # 8. foreground Agent report -> not live, wait line fires
        hr8 = _fresh_hr("8")
        fg_entries = [
            TB._entry("user", "check it", 1),
            TB._entry("assistant", [{"type": "tool_use", "id": "tu-fg", "name": "Agent", "input": {"subagent_type": "check", "prompt": "go"}}], 2),
            TB._entry("user", [{"type": "tool_result", "tool_use_id": "tu-fg", "content": [{"type": "text", "text": "Report: all 3 checks passed."}]}], 3),
            TB._entry("assistant", [{"type": "text", "text": wait_line}], 4),
        ]
        self.assertEqual(LIB.live_work(fg_entries), [])
        rc8, out8, _ = self._run_stop(wait_line, entries=fg_entries, bg=[], sid="s8", hr=hr8)
        self.assertEqual((rc8, (out8 or {}).get("decision")), (0, "block"))
        self.assertEqual(self._s8_events(hr8)[0]["outcome"], "announced-step")

        # 9. launch before the window, payload still lists it -> silent (and no live-unknown event)
        hr9 = _fresh_hr("9")
        early_launch = self._agent_launch_entries("ag-old", idx=1)
        tail9 = [TB._entry("user", "status?", 20), TB._entry("assistant", [{"type": "text", "text": wait_line}], 21)]
        padded9 = early_launch + self._padded_entries(tail9)
        self.assertEqual(self._run_stop(wait_line, entries=padded9, bg=[{"id": "ag-old", "status": "running"}], sid="s9", hr=hr9)[:2], (0, None))
        self.assertEqual(self._s8_events(hr9), [])

        # 10. plain "I'll run X" with a live child -> fires
        hr10 = _fresh_hr("10")
        e10 = self._agent_launch_entries("ag-live") + [TB._entry("assistant", [{"type": "text", "text": plain_line}], 5)]
        rc10, out10, _ = self._run_stop(plain_line, entries=e10, bg=[{"id": "ag-live", "status": "running"}], sid="s10", hr=hr10)
        self.assertEqual((rc10, (out10 or {}).get("decision")), (0, "block"))
        self.assertEqual(self._s8_events(hr10)[0]["outcome"], "announced-step")

    def test_tail_truncated_live_unknown_no_block(self):
        wait_line = "I'm waiting on the worker."
        tail = [TB._entry("user", "go", 10), TB._entry("assistant", [{"type": "text", "text": wait_line}], 11)]
        padded = self._padded_entries(tail)
        for bg in (None, []):
            hr = HookRunner(tempfile.mkdtemp(dir=self.tmp.name))
            rc, out, _ = self._run_stop(wait_line, entries=padded, bg=bg, sid="sess-trunc", hr=hr)
            self.assertEqual((rc, out), (0, None))
            s8 = self._s8_events(hr)
            self.assertEqual(len(s8), 1)
            self.assertEqual((s8[0]["action"], s8[0]["released_by"], s8[0]["block_n"], s8[0]["outcome"]),
                             ("allow", "none", 0, "announced-step-live-unknown"))
            self.assertIn("announced_step", s8[0]["matched_features"])
            self.assertIn("tail_truncated", s8[0]["matched_features"])
            self.assertEqual(s8[0]["key"], hashlib.sha1(wait_line.encode("utf-8")).hexdigest())
            self.assertEqual(hr.state("sess-trunc")["session"]["s8_stop_blocks"], 0)

        # marker_lost also yields live-unknown for a wait-form line when no payload list is given
        an_ml = LIB.analyze_stop(wait_line, tail, "missing-marker", self.hr.root, "sess-ml")
        self.assertIn("marker_lost", an_ml["features"])
        r_ml = LIB.stop_decide(LIB.empty_state(), an_ml, False, False, False)
        self.assertEqual(r_ml["action"], "allow")
        self.assertEqual(r_ml["s8_live_unknown"]["sentence"], wait_line)

        # Plain announce line with tail_truncated STILL blocks
        plain = "Next I will run the lint."
        hr_plain = HookRunner(tempfile.mkdtemp(dir=self.tmp.name))
        rc_p, out_p, _ = self._run_stop(plain, entries=self._padded_entries(tail), bg=[], sid="sess-trunc-plain", hr=hr_plain)
        self.assertEqual((rc_p, (out_p or {}).get("decision")), (0, "block"))
        self.assertEqual(self._s8_events(hr_plain)[0]["outcome"], "announced-step")

    def test_payload_entry_without_status_is_live(self):
        self.assertTrue(LIB.entry_live({"id": "a"}))
        self.assertTrue(LIB.entry_live("x"))
        self.assertTrue(LIB.entry_live({"id": "a", "status": None}))
        self.assertFalse(LIB.entry_live({"id": "a", "status": "completed"}))

        wait_line = "I'm waiting on the child task."
        an = {"violations": [], "blocks": [], "tool_inc": 0, "subret_inc": 0, "prose_n": 0,
              "last_uuid": None, "features": [], "announced": LIB.announced_step(wait_line), "live_transcript": []}
        self.assertEqual(LIB.stop_decide(LIB.empty_state(), an, False, False, [{"id": "a"}])["action"], "allow")
        self.assertEqual(LIB.stop_decide(LIB.empty_state(), an, False, False, ["x"])["action"], "allow")
        self.assertEqual(LIB.stop_decide(LIB.empty_state(), an, False, False, [{"id": "a", "status": "completed"}])["action"], "block")

    def test_payload_live_transcript_empty_is_silent(self):
        wait_line = "Waiting on background task a; I'll review it next."
        rc, out, _ = self._run_stop(wait_line, entries=[], bg=[{"id": "a", "status": "running"}])
        self.assertEqual((rc, out), (0, None))
        self.assertEqual(self._s8_events(), [])

    def test_transcript_live_payload_empty_is_silent(self):
        wait_line = "Waiting on the background command; I'll read the output next."

        # 1. payload [], transcript live -> silent, no S8
        hr1 = HookRunner(tempfile.mkdtemp(dir=self.tmp.name))
        live_entries = self._shell_launch_entries("sh-live") + [TB._entry("assistant", [{"type": "text", "text": wait_line}], 5)]
        self.assertEqual(self._run_stop(wait_line, entries=live_entries, bg=[], sid="s-tl1", hr=hr1)[:2], (0, None))
        self.assertEqual(self._s8_events(hr1), [])

        # 2. payload [], transcript stale (no launch) + tail_truncated -> unknown, no block
        hr2 = HookRunner(tempfile.mkdtemp(dir=self.tmp.name))
        stale_tail = [TB._entry("user", "go", 10), TB._entry("assistant", [{"type": "text", "text": wait_line}], 11)]
        self.assertEqual(self._run_stop(wait_line, entries=self._padded_entries(stale_tail), bg=[], sid="s-tl2", hr=hr2)[:2], (0, None))
        s8_2 = self._s8_events(hr2)
        self.assertEqual(len(s8_2), 1)
        self.assertEqual((s8_2[0]["action"], s8_2[0]["outcome"]), ("allow", "announced-step-live-unknown"))

        # 3. both absent and fresh transcript -> S8 blocks
        hr3 = HookRunner(tempfile.mkdtemp(dir=self.tmp.name))
        rc3, out3, _ = self._run_stop(wait_line, entries=stale_tail, bg=[], sid="s-tl3", hr=hr3)
        self.assertEqual((rc3, (out3 or {}).get("decision")), (0, "block"))
        self.assertEqual(self._s8_events(hr3)[0]["outcome"], "announced-step")


if __name__ == "__main__":
    unittest.main(verbosity=2)
