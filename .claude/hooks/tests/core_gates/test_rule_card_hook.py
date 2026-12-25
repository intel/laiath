#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""rule-card.py: the moment-of-action injections (plan 18.3, A3, A5).

Run: python3 .claude/hooks/tests/run_tests.py --hook rule-card.py
Stdlib only. Positive controls: the `completed` / subagent / neutral payloads must print nothing.
"""
import json
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "rule-card.py")
sys.path.insert(0, HOOKS_DIR)
import _rule_card as RC  # noqa: E402


def run(payload):
    p = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(payload),
                       capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert p.returncode == 0, p.stderr
    if not p.stdout.strip():
        return ""
    return json.loads(p.stdout)["hookSpecificOutput"]["additionalContext"]


def post_agent(status, agent_type="Explore", aid="a1", **extra):
    return {"hook_event_name": "PostToolUse", "session_id": "s", "tool_name": "Agent",
            "tool_input": {"subagent_type": agent_type, "prompt": "hi"},
            "tool_response": {"status": status, "agentId": aid}, **extra}


class CardAtSessionStart(unittest.TestCase):
    def test_compact_source_carries_every_card_line(self):
        out = run({"hook_event_name": "SessionStart", "source": "compact", "session_id": "s"})
        card = RC.card_text()
        self.assertTrue(card)
        for ln in card.split("\n"):
            self.assertIn(ln, out)
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG: card grew to 30 tiered lines (~5300 chars); evidence: plan-lite.md R8
        self.assertLessEqual(len(out), 5600)
        self.assertLessEqual(len(out), 8500)

    def test_subagent_start_and_every_source(self):
        for src in ("startup", "resume", "clear", "compact", "fork"):
            self.assertIn("RC1", run({"hook_event_name": "SessionStart", "source": src}))
        self.assertIn("RC15", run({"hook_event_name": "SubagentStart", "agent_id": "x"}))

    def test_user_prompt_submit_is_silent(self):
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG: was RC1+RC2 repeat on UserPromptSubmit; the card already sits in SessionStart and the repeat is dropped; evidence: rule-card.py _text.
        self.assertEqual(run({"hook_event_name": "UserPromptSubmit", "prompt": "hello"}), "")


class BackgroundLaunch(unittest.TestCase):
    def test_async_launched_gives_rc1_and_live_id(self):
        out = run(post_agent("async_launched"))
        self.assertIn(RC.line("RC1"), out)
        self.assertIn("live id: a1", out)

    def test_completed_gives_no_rc1(self):  # positive control
        self.assertEqual(run(post_agent("completed")), "")


class PipelineChecklist(unittest.TestCase):
    def test_reviewer_completed_gives_six_lines_with_id(self):
        out = run(post_agent("completed", "option-reviewer", "rev-9"))
        lines = [ln for ln in out.split("\n") if ln[:2] in tuple(f"{i}." for i in range(1, 7))]
        self.assertEqual(len(lines), 6)
        self.assertIn("rev-9", out)

    def test_scout_completed_fills_scout_line(self):
        out = run(post_agent("completed", "option-scout", "sc-3"))
        self.assertIn("sc-3", out.split("\n")[3])

    def test_async_launched_variant_has_no_checklist(self):  # positive control
        out = run(post_agent("async_launched", "option-reviewer", "rev-9"))
        self.assertNotIn("scout.agent_id", out)
        self.assertIn(RC.line("RC1"), out)


class Silent(unittest.TestCase):
    def test_subagent_payload_is_silent(self):
        self.assertEqual(run(post_agent("async_launched", agent_id="sub-1")), "")
        self.assertEqual(run(post_agent("completed", "option-reviewer", agent_id="sub-1")), "")

    def test_neutral_agent_and_bash_payloads_are_silent(self):
        neutral = {"hook_event_name": "PostToolUse", "session_id": "silent-pass-test", "tool_name": "Agent",
                   "tool_input": {"subagent_type": "Explore", "prompt": "hi"},
                   "tool_response": {"status": "completed", "agentId": "neutral-agent", "content": "ok"},
                   "tool_output": "ok"}
        self.assertEqual(run(neutral), "")
        bash = {"hook_event_name": "PostToolUse", "session_id": "s", "tool_name": "Bash",
                "tool_input": {"command": "echo ok"}, "tool_response": {"stdout": "ok"}}
        self.assertEqual(run(bash), "")

    def test_garbage_stdin_is_silent(self):
        p = subprocess.run([sys.executable, "-I", "-S", HOOK], input="not json", capture_output=True, text=True)
        self.assertEqual((p.returncode, p.stdout), (0, ""))


if __name__ == "__main__":
    unittest.main()
