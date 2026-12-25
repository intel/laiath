#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Lint test verifying one owner of the no-pause rule and the waiting-is-a-state sentence.

Run with:
    python3 .claude/hooks/tests/core_gates/test_no_pause_rule_owner.py -v
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_no_pause_rule_owner.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import REPO_ROOT  # noqa: E402


LIVE_RESULT_SENTENCE = (
    "An announced wait names a live result (a running background task id or an agent id ListAgents shows); "
    "a line naming neither is an announced step, wait word or not."
)

WAITING_IS_A_STATE_SENTENCE = (
    "Waiting is a state, not a step: a closing line that says you are waiting on, or will wait for, a result "
    "names a live agent id or background command id that exists now (check ListAgents or the process list first), "
    "whether or not tool calls ran in the turn; with nothing live the line is an announced step, "
    "the Stop hook blocks it (S8), and the next action that needs no wait is taken in the same turn."
)

POLICY_SCOPE_LINE = (
    "Scope: gap-driven stops only (P1..P6). "
    "The no-pause rule for ordinary steps is owned by CLAUDE.md step 19."
)

FOUR_FILES = (
    "CLAUDE.md",
    ".claude/commands/laiath/rules-reminder.md",
    "docs/harness/pause-rule-policy.md",
    ".laiath/workflow.md",
)


def _read(rel: str) -> str:
    with open(os.path.join(REPO_ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _claude_step_19() -> str:
    lines = _read("CLAUDE.md").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("- **Questions to the user"))
    step_lines = []
    in_19 = False
    for line in lines[start + 1 :]:
        if not line.startswith("  "):
            break
        if line.startswith("  19. "):
            in_19 = True
            step_lines.append(line[len("  19. ") :])
        elif in_19 and line.startswith("    "):
            step_lines.append(line.strip())
        elif in_19:
            break
    if not step_lines:
        raise AssertionError("CLAUDE.md Questions step 19 not found")
    return _norm(" ".join(step_lines))


def _rules_reminder_no_pause_section() -> str:
    text = _read(".claude/commands/laiath/rules-reminder.md")
    head = "### No-pause rule (CLAUDE.md step 19)"
    tail = "### Hook denials"
    i = text.index(head) + len(head)
    j = text.index(tail, i)
    return _norm(text[i:j])


def _instruction_markdown_files() -> list[str]:
    rels = ["CLAUDE.md", "AGENTS.md", ".laiath/workflow.md"]
    for sub in (".claude/rules", ".claude/agents", ".claude/commands", "docs/harness"):
        base = os.path.join(REPO_ROOT, sub)
        if not os.path.isdir(base):
            continue
        for root, _dirs, files in os.walk(base):
            for name in sorted(files):
                if name.endswith(".md"):
                    rels.append(os.path.relpath(os.path.join(root, name), REPO_ROOT).replace(os.sep, "/"))
    return sorted(set(rels))


class NoPauseRuleOwnerTests(unittest.TestCase):
    def test_one_owner_paragraph(self) -> None:
        owner = _claude_step_19()
        self.assertIn(LIVE_RESULT_SENTENCE, owner)
        self.assertIn(WAITING_IS_A_STATE_SENTENCE, owner)
        self.assertIn("announced-step", owner)
        self.assertIn("S8", owner)
        self.assertIn("same turn", owner)

        # CLAUDE.md step 5 stays intact.
        claude_norm = _norm(_read("CLAUDE.md"))
        self.assertIn("never pause to ask prose go-ahead on in-scope implementation steps", claude_norm)

        # Only CLAUDE.md step 19 and the rules-reminder card carry the full no-pause owner text.
        allowed = {"CLAUDE.md", ".claude/commands/laiath/rules-reminder.md"}
        hits = {}
        for rel in _instruction_markdown_files():
            text = _norm(_read(rel))
            count = text.count(LIVE_RESULT_SENTENCE)
            if count:
                hits[rel] = count
        self.assertEqual(hits, {rel: 1 for rel in allowed})

    def test_card_paragraph_equals_owner(self) -> None:
        owner = _claude_step_19()
        card = _rules_reminder_no_pause_section()
        self.assertEqual(card, owner)

        # Keep ### Hook denials intact below ### No-pause rule (CLAUDE.md step 19) and before ## C ·.
        reminder = _read(".claude/commands/laiath/rules-reminder.md")
        self.assertLess(reminder.index("## B ·"), reminder.index("### No-pause rule (CLAUDE.md step 19)"))
        self.assertLess(reminder.index("### No-pause rule (CLAUDE.md step 19)"), reminder.index("### Hook denials"))
        self.assertLess(reminder.index("### Hook denials"), reminder.index("## C ·"))

        for rel in FOUR_FILES:
            with self.subTest(file=rel):
                self.assertIn(WAITING_IS_A_STATE_SENTENCE, _norm(_read(rel)))

    def test_policy_scope_line_points_at_owner(self) -> None:
        policy = _norm(_read("docs/harness/pause-rule-policy.md"))
        self.assertIn(POLICY_SCOPE_LINE, policy)
        self.assertIn("any area", policy)

        workflow = _norm(_read(".laiath/workflow.md"))
        self.assertIn("CLAUDE.md", workflow)
        self.assertIn("step 19", workflow)
        self.assertIn("docs/harness/pause-rule-policy.md", workflow)

    def test_no_event_only_wording(self) -> None:
        for rel in FOUR_FILES:
            with self.subTest(file=rel):
                low = _read(rel).lower()
                self.assertNotIn("event only", low)
                self.assertNotIn("event-only", low)


if __name__ == "__main__":
    unittest.main(verbosity=2)
