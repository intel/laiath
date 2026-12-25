#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""B5 pins: Stop-time scan-denies (R1-A-1 of the I-14 RCA), I-08 conduct mirror line, hooks README inventory row. Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_b5_scan_denies_and_texts.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for _p in (TESTS_DIR, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _hookharness import HOOKS_DIR, REPO_ROOT as ROOT  # noqa: E402
from _testkit_option_pipeline import HookRunner  # noqa: E402

SID = "sess-b5-scan"
GAP_SCRIPT = os.path.join(ROOT, ".laiath", "scripts", "gap_record.py")


class StopScansDenies(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = self.tmp.name
        sd = os.path.join(self.base, ".laiath", "scripts")
        os.makedirs(sd)
        with open(GAP_SCRIPT, encoding="utf-8") as f, open(os.path.join(sd, "gap_record.py"), "w", encoding="utf-8") as g:
            g.write(f.read())
        self.task = os.path.join(self.base, ".laiath", "tasks", "t1")
        os.makedirs(self.task)
        with open(os.path.join(self.base, ".laiath", ".current-task"), "w", encoding="utf-8") as f:
            f.write(".laiath/tasks/t1")
        # HOOK-CHANGE-TRIAGE 2026-12-22 verdict: TEST-WRONG (fixture bound only the legacy .current-task while the Stop payload carries a session id; a known session reads only its own .sessions/<sid>.task by design, _task_pointer.py); failure was none; evidence: stop-gate.py set_payload, _task_pointer.read_current_task; action: fixture also binds the session pointer.
        os.makedirs(os.path.join(self.base, ".laiath", ".sessions"))
        with open(os.path.join(self.base, ".laiath", ".sessions", SID + ".task"), "w", encoding="utf-8") as f:
            f.write(".laiath/tasks/t1")
        tel = os.path.join(self.base, ".laiath", "telemetry")
        os.makedirs(tel)
        self.events = os.path.join(tel, "events.ndjson")
        self.hr = HookRunner(self.base)

    def _deny_lines(self, n, hook="claim-step-gate"):
        with open(self.events, "a", encoding="utf-8") as f:
            for _ in range(n):
                f.write(json.dumps({"event_name": "hook.deny", "session_id": SID, "hook": hook, "kind": "block",
                                    "reason": "r"}) + "\n")

    def _stop(self):
        tr = self.hr.transcript([
            {"type": "user", "uuid": "u1", "message": {"role": "user", "content": "go?"}},
            {"type": "assistant", "uuid": "a1", "message": {"role": "assistant", "content": [{"type": "text", "text": "Done."}]}}])
        return self.hr.run({"hook_event_name": "Stop", "session_id": SID, "transcript_path": tr, "stop_hook_active": False,
                            "last_assistant_message": "Done."}, False)

    def _gap(self):
        p = os.path.join(self.task, "harness-gaps.md")
        return open(p, encoding="utf-8").read() if os.path.exists(p) else ""

    def test_three_denies_of_one_hook_write_a_gap_row_at_stop(self):
        self._deny_lines(3)
        rc, out, _e = self._stop()
        self.assertEqual((rc, out), (0, None))
        self.assertIn("telemetry:hook.deny:claim-step-gate:block", self._gap())

    def test_two_denies_write_nothing(self):
        self._deny_lines(2)
        self._stop()
        self.assertNotIn("telemetry:hook.deny:", self._gap())

    def test_second_stop_does_not_duplicate_the_row(self):
        self._deny_lines(3)
        self._stop()
        self._stop()
        self.assertEqual(self._gap().count("telemetry:hook.deny:claim-step-gate:block"), 1)

    def test_broken_gap_script_fails_open(self):
        self._deny_lines(3)
        with open(os.path.join(self.base, ".laiath", "scripts", "gap_record.py"), "w", encoding="utf-8") as f:
            f.write("raise RuntimeError('boom')\n")
        rc, out, _e = self._stop()
        self.assertEqual((rc, out), (0, None))


class TextPins(unittest.TestCase):
    def test_conduct_full_text_mirrors_the_conditional_prompt_rule(self):
        with open(os.path.join(HOOKS_DIR, "_option_pipeline_conduct.json"), encoding="utf-8") as f:
            full = "\n".join(json.load(f)["full"])
        self.assertIn("testing the condition first", full)
        self.assertIn("Questions step 16", full)


if __name__ == "__main__":
    unittest.main()
