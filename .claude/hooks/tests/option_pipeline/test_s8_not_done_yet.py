#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Main ended a turn with a section headed `Not done yet` (own open work: gap rows, a research child, goals, a deferred LOW)
and no live id; S8 let it through because `_OPEN_LABEL_RE` knew `open|remaining|pending|outstanding|unstarted` but not `not done (yet)`,
`to do`, and a bold-only label line (`**Not done yet**`) was read as a sentence, not a heading.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_s8_not_done_yet.py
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

ITEMS = ("- gap rows 42, 43, 46, 47 (parked)\n- older gap rows\n- the research child\n"
         "- goals 4 and 6\n- a deferred LOW\n- user label requests")
HEAD = "Gate-clear report: 9550 is green at HEAD.\n\n"

# HOOK-CHANGE-TRIAGE verdict: ADDED (hook gap, `_OPEN_LABEL_RE` vocabulary and bold-only heading); the held forms below failed before the fix.
HELD = [
    HEAD + "Not done yet:\n" + ITEMS,
    HEAD + "**Not done yet**\n" + ITEMS,
    HEAD + "**Not done yet:**\n" + ITEMS,
    HEAD + "## Not done yet\n" + ITEMS,
    HEAD + "### Not done\n" + ITEMS,
    HEAD + "To do:\n" + ITEMS,
    HEAD + "**To do**\n" + ITEMS,
    HEAD + "Not done yet: the research child and goals 4 and 6.",
    HEAD + "**Not done yet**\n" + ITEMS + "\n\nNo agent is running now.",
]
FREE = [
    HEAD + "Not done yet: none.",
    HEAD + "**Not done yet**\n- nothing",
    HEAD + "Not done yet:\n- the push needs your approval\n- the release is up to you",       # user-only asks
    HEAD + "Not done yet:\n- the label choice is yours",
    HEAD + "Not done yet:\n- audit of claim 60 (agent a0b1c2d3e4f5a6b7c is running)\n- the README row",   # live agent id
    HEAD + "**Not done yet**\n- the README row\n\nSubtask t377 tracks it.",                           # live subtask label
    HEAD + "Not done yet: the README row (task id b7q1 is live).",
    HEAD + "Not done yet was listed above and is closed.",                                            # sentence, no colon
    HEAD + "I have not done yet the part you did not ask for.",                                      # sentence, label not at the line start
    HEAD + "Not done yet:\n" + ITEMS + "\n\nSummary one.\n\nSummary two.\n\nSummary three.",          # list not at the end
    "> Not done yet:\n> " + ITEMS.replace("\n", "\n> "),                                              # blockquote
    HEAD + "```\nNot done yet:\n" + ITEMS + "\n```",                                                 # fence
    HEAD + "**Summary**\n- the tests pass\n- the doc is updated",                                    # bold-only heading that is not an open label
]


class NotDoneYetTests(unittest.TestCase):
    def test_not_done_yet_closings_are_announced_steps(self):
        for text in HELD:
            with self.subTest(text=text):
                got = LIB.announced_step(text)
                # HOOK-CHANGE-TRIAGE 2026-12-09 held forms are announced steps, not wait forms (S8 announced_step); failure was none (new coverage); verdict: ADDED
                self.assertIsNotNone(got)
                self.assertFalse(got["waitform"])

    def test_free_forms_are_not_announced_steps(self):
        for text in FREE:
            with self.subTest(text=text):
                # HOOK-CHANGE-TRIAGE 2026-12-09 free forms stay free (S8 announced_step); failure was none (new coverage); verdict: ADDED
                self.assertIsNone(LIB.announced_step(text))

    def test_the_incident_closing_blocks_once_at_the_stop_hook(self):
        text = HELD[1]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        hr = HookRunner(tmp.name)
        tr = hr.transcript([TB._entry("user", "proceed", 1), TB._entry("assistant", [{"type": "text", "text": text}], 2)])
        payload = {"hook_event_name": "Stop", "session_id": "sess-not-done-yet", "transcript_path": tr, "stop_hook_active": False,
                   "last_assistant_message": text, "background_tasks": []}
        rc, out, _err = hr.run(payload, headless=False)
        # HOOK-CHANGE-TRIAGE 2026-12-09 stop-hook block of the incident closing (S8 announced-step); failure was none (new coverage); verdict: ADDED
        self.assertEqual(rc, 0)
        self.assertEqual((out or {}).get("decision"), "block", out)
        self.assertEqual([e["outcome"] for e in hr.events() if e.get("stage") == "S8"], ["announced-step"])


if __name__ == "__main__":
    unittest.main()
