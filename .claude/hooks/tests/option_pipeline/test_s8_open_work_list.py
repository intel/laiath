#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Main closed a turn with a bulleted `- **Open work:**` list (six un-started in-scope items) and
`No agent is running now.`, no live id; S8 let it through (the next-work-list check covered only `next work|steps` lines and skipped bullets).
An open/remaining/pending-work label with open items ending the reply is now an announced step.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_s8_open_work_list.py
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

from _testkit_option_pipeline import LIB, TB, HookRunner  # noqa: E402

RAW = (
    "- **Gates:** the gap ledger has 77 rows with 0 unplanned (exit 0).\n"
    "- **Open work:**\n"
    "  - claim c1 still awaits my `claim-decisions` block (contain was chosen);\n"
    "  - the runner packs for the UNVERIFIABLE telemetry rows;\n"
    "  - the claim-audit, validation and gap-ledger row groups;\n"
    "  - the second pass;\n"
    "  - items 57 and 77;\n"
    "  - the duplicate plan rows.\n\n"
    "No agent is running now.")
HELD = [
    RAW,
    "Committed.\n\nOpen work:\n- the second pass\n- items 57 and 77",
    "Remaining:\n- the replay corpus\n- the README row",
    "Pending: the replay corpus and the README row.",
    "Outstanding items: the two cross-session rows.\n\nNothing is running now.",
    "### Open work\n- the second pass",
    "Not fixed:\n- the replay corpus\n- the README row",                              # control: a real not-done list still holds
    "Next I will run the lint.",                                                       # control: a plain announcement still holds
]
FREE = [
    "Open work: none.",
    "- **Open work:**\n  - none\n\nNo agent is running now.",
    "Remaining: nothing.",
    "Open work: done.",
    "Open work: the rows were already closed.",
    "Open work is up to you.",
    "No agent is running now.",                                                       # idle, nothing open
    "Done: the tests pass. No agent is running now.",
    "Open work:\n- audit of c60 (agent ac528a5a9e9345c81 is running)\n- the README row",   # live agent id
    "Open work:\n- the README row\n\nSubtask t377 tracks it.",                          # live subtask label
    "Open work: the README row (task id b7q1 is live).",                                # task id
    "Open work: the d-seat-channel decision, recorded T0.",                            # d- id
    "Open work was listed above and is closed.",                                        # sentence, no colon
    "> Open work:\n> - the README row",                                                 # blockquote
    "The hook says `Open work: the README row` for the old case.",                      # backtick span
    "```\nOpen work:\n- the README row\n```",                                           # fence
    "Open work:\n- the README row\n\nSummary one.\n\nSummary two.\n\nSummary three.",   # list not at the end
    "Remaining risks: the README row.",                                                 # not a work label
    "Completed:\n- the README row\n- the replay corpus",
    "Open issues: 3 closed, 0 open.",                                                   # result-ish counts
    "Open items: see check-findings.md.",                                               # pointer
    "Remaining items: c60, c61 (both audited PASS).",                                   # audited result
    # HOOK-CHANGE-TRIAGE 2026-12-22 verdict: HOOK-WRONG; a `Not fixed` report bullet that says what a command `would fix` is a hypothetical status.
    "**Not fixed**\n\n- **Base-branch warning:** `validation_status.py` prints `BASE-STOP branch-changed` because the task's recorded base is on `main`. "
    "All cases still ran, and `task.py set-base-commit` would fix it.",
]


class OpenWorkListTests(unittest.TestCase):
    def test_open_work_closings_are_announced_steps(self):
        for text in HELD:
            with self.subTest(text=text):
                got = LIB.announced_step(text)
                self.assertIsNotNone(got)
                self.assertFalse(got["waitform"])

    def test_free_forms_are_not_announced_steps(self):
        for text in FREE:
            with self.subTest(text=text):
                self.assertIsNone(LIB.announced_step(text))

    def test_the_raw_closing_blocks_once_at_the_stop_hook(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        hr = HookRunner(tmp.name)
        tr = hr.transcript([TB._entry("user", "proceed", 1), TB._entry("assistant", [{"type": "text", "text": RAW}], 2)])
        payload = {"hook_event_name": "Stop", "session_id": "sess-open-work-list", "transcript_path": tr, "stop_hook_active": False,
                   "last_assistant_message": RAW, "background_tasks": []}
        rc, out, _err = hr.run(payload, headless=False)
        self.assertEqual(rc, 0)
        self.assertEqual((out or {}).get("decision"), "block", out)
        s8 = [e for e in hr.events() if e.get("stage") == "S8"]
        self.assertEqual([e["outcome"] for e in s8], ["announced-step"])


if __name__ == "__main__":
    unittest.main()
