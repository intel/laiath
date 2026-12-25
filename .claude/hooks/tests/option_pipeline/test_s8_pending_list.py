#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Main closed a turn with "The next work is the six new conflicts, the two cross-session rows ..."
(an open to-do list of its own, no tool call, no live id) and S8 let it through. A closing line that opens with
`(The) next work|step|steps|item|items is|are ...`, `Still to do: ...` or `Remaining work|steps: ...` is now an announced
step. Free: empty or negated lists, result-only status, d- ids, live ids, `up to you`, bullets, quotes, fences, blockquotes.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_s8_pending_list.py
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

HELD = [
    "The next work is the six new conflicts, the two cross-session rows, the runner packs for the UNVERIFIABLE telemetry rows, "
    "and the handback monitor on a fresh session.",
    "Gap 79 is recorded.\n\nNext steps are the replay corpus and the README row.",
    "Next items are the claim batch and the commit.",
    "Still to do: the replay corpus, the tests and the README row.",
    "**Still to do:** the replay corpus and the tests.",
    "Remaining work: the two cross-session rows and the monitor.",
    "Remaining steps are the telemetry packs.",
    "The next item is the hook edit.",
]
FREE = [
    "Remaining work: none.",
    "Remaining steps: 0.",
    "The next steps are none; the gap is closed.",
    "Still to do: nothing.",
    "The next step is up to you.",
    "The next work is d-seat-channel, recorded T0.",                       # d- id citation
    "The next work is the audit of c60 (agent ac528a5a9e9345c81 is running).",   # live agent id
    "The next work is the t377 table, which subtask t377 tracks.",         # live subtask label
    "Remaining work: done.",                                               # result only
    "The next work is not started.",                                       # negation
    "- The next work is the replay corpus.",                               # bullet
    "> The next work is the replay corpus.",                               # blockquote
    "The hook text says `The next work is the six new conflicts` for the old case.",   # backtick span
    "The old closing was \"The next work is the six rows.\"",             # quoted
    "```\nThe next work is the six rows.\n```",                            # fence
    "Still to do:",                                                        # empty head, items follow as bullets
    "The result is that the next work item was closed.",                   # mid-sentence mention
    "Done: the tests pass.",
    "Remaining work is nil.",
    "Remaining work is documented in plan.md.",
    "Next steps are listed above.",
    "Remaining work: the two rows were already closed.",
    "The next steps are as follows:",
    "The next item is blocked on the user's password.",
]


class PendingListTests(unittest.TestCase):
    def test_open_todo_closings_are_announced_steps(self):
        for text in HELD:
            with self.subTest(text=text):
                got = LIB.announced_step(text)
                self.assertIsNotNone(got)
                self.assertFalse(got["waitform"])

    def test_free_forms_are_not_announced_steps(self):
        for text in FREE:
            with self.subTest(text=text):
                self.assertIsNone(LIB.announced_step(text))

    def test_wait_form_list_is_exempt_only_while_live_work_exists(self):
        text = "Remaining work: waiting on the reviewers to return."
        got = LIB.announced_step(text)
        self.assertTrue(got and got["waitform"])

    def test_the_raw_closing_blocks_once_at_the_stop_hook(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        hr = HookRunner(tmp.name)
        text = HELD[0]
        tr = hr.transcript([TB._entry("user", "proceed", 1), TB._entry("assistant", [{"type": "text", "text": text}], 2)])
        payload = {"hook_event_name": "Stop", "session_id": "sess-pending-list", "transcript_path": tr, "stop_hook_active": False,
                   "last_assistant_message": text, "background_tasks": []}
        rc, out, _err = hr.run(payload, headless=False)
        self.assertEqual(rc, 0)
        self.assertEqual((out or {}).get("decision"), "block", out)
        s8 = [e for e in hr.events() if e.get("stage") == "S8"]
        self.assertEqual([e["outcome"] for e in s8], ["announced-step"])


if __name__ == "__main__":
    unittest.main()
