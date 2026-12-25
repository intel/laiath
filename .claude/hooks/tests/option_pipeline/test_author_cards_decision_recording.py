#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Lint-style test: every author agent card tells its agent how its own decisions reach the decision ledger before the final report.

The Stop check of a subagent holds a return that lists decisions the agent made itself without a `decide.py record` for each
(a Bash-less agent is not held; it returns a `decisions` json block and the main agent records it). The cards must say the same
thing, or an agent follows its card and is held: nine cards, one section each.

  - a card whose `tools:` line grants Bash has a section `## Recording your decisions` that names `decide.py record` and says it
    runs before the final report;
  - a card without Bash has the same section, tells the agent to include one fenced `json` block (before any claim-return json block) holding a
    `decisions` array, says the main agent records it, and does not tell the agent to run `decide.py`.

The author cards are the nine agents of `author_agents` in the claim schema, so the list below is checked against it.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_author_cards_decision_recording.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import HOOKS_DIR, LIB, REPO_ROOT  # noqa: E402

AUTHORS = ("plan", "red-team", "check", "debug", "kernel-design-impl", "kernel-perf-optimization", "profiling", "scope", "research")
HEADING = "## Recording your decisions"


def card_text(name):
    with open(os.path.join(REPO_ROOT, ".claude", "agents", name + ".md"), encoding="utf-8") as fh:
        return fh.read()


def section(text):
    """The body of the `## Recording your decisions` section: up to the next level-2 heading or the end of the card."""
    i = text.find("\n" + HEADING + "\n")
    if i < 0:
        return None
    rest = text[i + len(HEADING) + 2:]
    m = re.search(r"^## ", rest, re.M)
    return rest[:m.start()] if m else rest


class AuthorCards(unittest.TestCase):
    def test_the_list_is_the_author_agents_of_the_claim_schema(self):
        with open(os.path.join(HOOKS_DIR, "claim_schema.json"), encoding="utf-8") as fh:
            schema = json.load(fh)
        self.assertEqual(sorted(schema["author_agents"]), sorted(AUTHORS))

    def test_every_author_card_has_the_section_once(self):
        for name in AUTHORS:
            with self.subTest(card=name):
                self.assertEqual(card_text(name).count("\n" + HEADING + "\n"), 1)

    def test_a_card_with_bash_tells_the_agent_to_run_decide_py_record_before_the_final_report(self):
        for name in AUTHORS:
            if not LIB.agent_has_bash(REPO_ROOT, name):
                continue
            with self.subTest(card=name):
                body = section(card_text(name))
                self.assertIsNotNone(body, "no section")
                self.assertIn("decide.py record", body)
                self.assertIn("before your final report", body)

    def test_a_card_without_bash_tells_the_agent_to_return_a_decisions_json_block(self):
        seen = 0
        for name in AUTHORS:
            if LIB.agent_has_bash(REPO_ROOT, name):
                continue
            seen += 1
            with self.subTest(card=name):
                body = section(card_text(name))
                self.assertIsNotNone(body, "no section")
                self.assertIn("```json", body)
                self.assertIn('"decisions"', body)
                self.assertIn("main agent records", body)
                self.assertNotIn("decide.py record", body)
        self.assertGreaterEqual(seen, 1, "the card without Bash was not found")

    def test_the_split_matches_the_card_tools_lines(self):
        for name in ("red-team", "research"):
            self.assertFalse(LIB.agent_has_bash(REPO_ROOT, name), name)
        for name in ("plan", "check", "debug", "kernel-design-impl", "kernel-perf-optimization", "profiling", "scope"):
            self.assertTrue(LIB.agent_has_bash(REPO_ROOT, name), name)


if __name__ == "__main__":
    unittest.main()
