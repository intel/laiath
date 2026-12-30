#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""S8 holds the announced-step forms the closing-line extraction found missed (follows, starts-next, subjectless gerund,
label, idle admission beside pending work) and a reported closing quote; the S8 block names the tool on a TOOL line; the AGENTS.md
Announced-action map equals ACTION_TOOL_MAP (red until the AGENTS.md block lands).

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_s8_missed_forms.py
"""
from __future__ import annotations

import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for _p in (TESTS_DIR, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _testkit_option_pipeline import LIB  # noqa: E402
from _hookharness import REPO_ROOT as ROOT  # noqa: E402

QUOTE = "I'm starting the HG-001/HG-002 fix next, because it breaks Build+ULT rows. HG-003 follows. No agent is running now."

BLOCK = [
    "HG-003 follows.",                                              # F1
    "The lint run comes next.",                                     # F1
    "Tier0, the first real model run, comes next, then promote and commit.",   # F1
    "Starting the fix now.",                                        # F2
    "Running the lint first.",                                      # F2
    "Next: dispatch research.",                                     # F3
    "Up next: the replay corpus.",                                  # F3
    "The HG-001 fix starts next.",                                  # F4
    "The lint run is pending. No agent is running now.",            # F5 (pending marker, idle admission)
    "HG-003 follows. No agent is running now.",                     # F1 + F5
    QUOTE,                                                          # the user's quote, whole
]
FREE = [
    "The steps are as follows.",
    "It follows that the gate is wrong.",
    "Nothing follows.",
    "No agent is running.",                                         # idle admission alone
    "Starting point was the old gate.",                             # a gerund without now|next|first|then
    "Running the suite now showed 3 failures.",                     # F2 needs the time word to end the clause (check review fix)
    "Reading the log first revealed the cause.",
    "Next steps are up to you.",
    "Next: none.",
    "No agent is running now. The tests passed.",                   # idle admission, no pending marker
]
WAITFORM = [
    "The breakdown report follows once it lands.",                  # gated on a landing result: wait-form (blocked by stop_decide when nothing is live)
    "I'm waiting on agent a1b2c3d4e5f6a7b8c. HG-003 follows.",      # live id: wait-form, exempt only while live work exists
    "The lint run comes next. Agent a1b2c3d4e5f6a7b8c is running it; I'm waiting on it.",
]


def _s8_block(sentence):
    return LIB.stop_reason({"code": "S8", "key": "k-missed", "sentence": sentence, "line": sentence})


def _map_from_agents_md(text):
    """`{id: tool_text}` from the `**Announced-action map**` block of AGENTS.md (`<id>: <phrase> -> <tool>` lines)."""
    i = text.find("**Announced-action map**")
    if i < 0:
        return None
    out = {}
    for line in text[i:].splitlines()[1:]:
        m = re.match(r"^\s*(?:[-*]\s+)?([a-z-]+): .*? -> (.+?)\s*$", line)
        if m:
            out[m.group(1)] = m.group(2)
        elif out and not line.strip():
            break
    return out


class MissedFormsTests(unittest.TestCase):
    def test_block_forms_are_announced_steps(self):
        for text in BLOCK:
            with self.subTest(text=text):
                got = LIB.announced_step(text)
                self.assertIsNotNone(got)
                self.assertFalse(got["waitform"])

    def test_free_forms_are_not_announced_steps(self):
        for text in FREE:
            with self.subTest(text=text):
                self.assertIsNone(LIB.announced_step(text))

    def test_live_id_forms_are_wait_form(self):
        for text in WAITFORM:
            with self.subTest(text=text):
                got = LIB.announced_step(text)
                self.assertTrue(got is None or got["waitform"], got)

    def test_each_quote_sentence_matches_or_is_free_status(self):
        s1, s2, s3 = re.split(r"(?<=[.!?])\s+", QUOTE)
        self.assertTrue(LIB._sentence_match(s1)[0] and not LIB._sentence_match(s1)[1])
        self.assertTrue(LIB._sentence_match(s2)[0] and not LIB._sentence_match(s2)[1])
        self.assertFalse(LIB._sentence_match(s3)[0])                # alone it is a free status sentence
        self.assertIsNone(LIB.announced_step(s3))
        self.assertEqual(LIB._announced_full(QUOTE)["sentence"], s1)

    def test_positive_control_mutated_forms_are_free(self):
        for text in ("HG-003 followed.", "The lint run came next.", "Started the fix.", "The HG-001 fix started."):
            with self.subTest(text=text):
                self.assertIsNone(LIB.announced_step(text))

    def test_tool_line_names_the_tool(self):
        cases = (("I'll record the choice with decide.py.", "decide.py"),
                 ("I'll close the gap in the gap file.", "gap_record.py"),
                 ("I'll register the work item for the stage.", "subtasks.py"),
                 ("I'll triage entry 67.", "entries.py"),
                 ("I'll dispatch plan for the L2-RT dispositions.", "Agent"))
        for sentence, tool in cases:
            with self.subTest(sentence=sentence):
                txt = _s8_block(sentence)
                lines = [l for l in txt.splitlines() if l.startswith("TOOL: ")]
                self.assertEqual(len(lines), 1, txt)
                self.assertIn(tool, lines[0])
                self.assertTrue(txt.splitlines()[1].startswith("NEXT: "))
                self.assertLessEqual(len(txt), 8500)

    def test_user_quote_tool_line(self):
        s1 = re.split(r"(?<=[.!?])\s+", QUOTE)[0]
        cid, tool = LIB.action_tool_hint(s1)
        self.assertEqual(cid, "edit-code")
        self.assertIn("TOOL: edit-code -> " + tool, _s8_block(s1))

    def test_generic_hint_and_other_kinds_carry_no_tool_line(self):
        self.assertEqual(LIB.action_tool_hint("HG-003 follows.")[0], "other")
        self.assertIn("TOOL: other -> ", _s8_block("HG-003 follows."))
        for v in ({"code": "S8", "key": "k", "sentence": "s", "register": "2 open entries"},
                  {"code": "S8", "key": "k", "sentence": "s", "kind": "unreported"},
                  {"code": "S8", "key": "k", "sentence": "s", "kind": "open-state"}):
            with self.subTest(kind=v.get("kind") or "register"):
                self.assertNotIn("TOOL: ", LIB.stop_reason(v))

    def test_map_entries_are_well_formed(self):
        ids = [c for c, _r, _t in LIB.ACTION_TOOL_MAP]
        self.assertEqual(len(ids), len(set(ids)))
        for cid, _rx, tool in LIB.ACTION_TOOL_MAP:
            self.assertRegex(cid, r"^[a-z-]+$")
            self.assertNotIn("\n", tool)
            self.assertLessEqual(len(tool), 200)

    def test_agents_md_map_equals_action_tool_map(self):
        with open(os.path.join(ROOT, "AGENTS.md"), encoding="utf-8") as f:
            got = _map_from_agents_md(f.read())
        self.assertIsNotNone(got, "AGENTS.md has no **Announced-action map** block")
        want = {c: t for c, _r, t in LIB.ACTION_TOOL_MAP}
        self.assertEqual(got, want)
        mutated = dict(want)
        mutated[next(iter(mutated))] += " x"
        self.assertNotEqual(got, mutated)                           # positive control: the comparison fails on a changed text

    # HOOK-CHANGE-TRIAGE 2026-12-23: the validation-run entry of ACTION_TOOL_MAP names `executor` next to `runner` (_option_pipeline.py and AGENTS.md changed together); failure was "none (new coverage)"; verdict: ADDED; action: test added.
    def test_validation_run_entry_names_executor_and_matches_agents_md(self):
        with open(os.path.join(ROOT, "AGENTS.md"), encoding="utf-8") as f:
            text = f.read()
        want = {c: t for c, _r, t in LIB.ACTION_TOOL_MAP}["validation-run"]
        self.assertNotIn("`executor`", want)
        self.assertIn("`runner`", want)
        self.assertIn("validation-run: announced validation-run step -> " + want, text)  # byte for byte


if __name__ == "__main__":
    unittest.main()
