#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Subprocess tests for `option-pipeline-dispatch.py` (ticket T-P7-1, rows G41, G43): an option-scout or option-reviewer
dispatch is denied from a subagent, for a scout prompt without a first line `MODE: T1|T2` and for a reviewer prompt
without a `DIRECTION:` line; everything else is allowed silently.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_option_pipeline_dispatch_hook.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import HookRunner  # noqa: E402

HOOK = "option-pipeline-dispatch.py"


def payload(subagent_type, prompt, tool="Agent", **extra):
    p = {"hook_event_name": "PreToolUse", "tool_name": tool, "session_id": "sess-disp",
         "tool_input": {"subagent_type": subagent_type, "prompt": prompt}}
    p.update(extra)
    return p


def open_faults(hr, hook):
    """The open-mode records of `hook` in the fault log of `hr` (the proof the fault happened, now that open mode prints nothing)."""
    try:
        with open(hr.err_log, encoding="utf-8") as fh:
            recs = [json.loads(ln) for ln in fh if ln.strip()]
    except FileNotFoundError:
        return []
    return [r for r in recs if r.get("hook") == hook and r.get("mode") == "open"]


class DispatchHook(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.hr = HookRunner(self.tmp.name, hook=HOOK)

    def deny(self, p, needle):
        rc, out, err = self.hr.run(p, headless=False)
        self.assertEqual(rc, 0, err)
        self.assertIsNotNone(out, "expected a deny")
        h = out["hookSpecificOutput"]
        self.assertEqual((h["hookEventName"], h["permissionDecision"]), ("PreToolUse", "deny"))
        self.assertIn(needle, h["permissionDecisionReason"])

    def allow(self, p, **kw):
        rc, out, err = self.hr.run(p, headless=kw.get("headless", False), extra_env=kw.get("env"))
        self.assertEqual(rc, 0, err)
        self.assertIsNone(out)

    def test_subagent_dispatching_scout_or_reviewer_is_denied(self):
        self.deny(payload("option-scout", "MODE: T1\nq", agent_id="a1"), "parent runs /laiath:option-pipeline")
        self.deny(payload("option-reviewer", "DIRECTION: feasibility\nc", agent_id="a1"), "parent runs")

    def test_scout_needs_mode_first_line(self):
        self.allow(payload("option-scout", "pick one\nMODE: T1"))
        self.allow(payload("option-scout", "SUBTASK: t5\nMODE: T1\nq"))
        self.deny(payload("option-scout", "pick one"), "RULE RC4:")
        self.deny(payload("option-scout", ""), "MODE: T1")
        self.deny(payload("option-scout", "MODE: T3\nq"), "MODE: T1")
        self.allow(payload("option-scout", "\n  MODE: T2\nq"))
        self.allow(payload("option-scout", "MODE: T1\nq", tool="Task"))

    def test_scout_with_both_mode_lines_is_denied_one_line_deny(self):
        rc, out, err = self.hr.run(payload("option-scout", "MODE: T1\nq\nMODE: T2"), headless=False)
        self.assertEqual(rc, 0, err)
        reason = out["hookSpecificOutput"]["permissionDecisionReason"]
        self.assertIn("scout-mode-conflict", reason)
        self.assertIn("NEXT: keep exactly one standalone MODE line (T1 or T2) in the prompt.", reason)
        self.assertIn("RULE RC4: ", reason)
        self.allow(payload("option-scout", "MODE: T1\nq\nMODE: T1"))          # the same mode twice is not a conflict

    def test_rc4_text_and_deny_say_one_mode_line(self):
        rc, out, err = self.hr.run(payload("option-scout", "MODE: T1\nMODE: T2"), headless=False)
        reason = out["hookSpecificOutput"]["permissionDecisionReason"]
        self.assertIn("RULE RC4: An option-scout prompt has one standalone line `MODE: T1` or `MODE: T2`.", reason)
        self.assertIn("keep exactly one standalone MODE line", reason)

    def test_reviewer_needs_a_direction_line(self):
        self.deny(payload("option-reviewer", "review these candidates"), "DIRECTION:")
        for d in ("general", "feasibility", "reversibility-blast", "intent-scope"):
            self.allow(payload("option-reviewer", "candidates\nDIRECTION: " + d + "\nmore"))

    def test_scout_deny_text_has_rule_line_and_next(self):
        rc, out, err = self.hr.run(payload("option-scout", "SUBTASK: t1\nno mode"), headless=False)
        self.assertEqual(rc, 0, err)
        self.assertIsNotNone(out, "expected a deny when no MODE line")
        reason = out["hookSpecificOutput"]["permissionDecisionReason"]
        self.assertIn("RULE RC4: ", reason)
        self.assertIn("NEXT: add one standalone line MODE: T1 (or MODE: T2) to the prompt.", reason)
        self.allow(payload("option-scout", "MODE: T1\nSUBTASK: t1\nq"))

    def test_dispatch_text_names_mode_and_subtask_order(self):
        for i, (kind, prompt, line) in enumerate((("option-scout", "no mode", "MODE"), ("option-scout", "MODE: T1\nMODE: T2", "MODE"),
                                                  ("option-reviewer", "no direction", "DIRECTION"))):
            rc, out, err = self.hr.run(payload(kind, prompt, session_id="sess-order-%d" % i), headless=False)
            # HOOK-CHANGE-TRIAGE dispatch-text-order: the deny text names the MODE or DIRECTION line before SUBTASK;
            # failure was "the order wording was unpinned"; verdict: TEST-WRONG;
            # evidence: the order wording of the deny text had no test.
            self.assertEqual(rc, 0, err)
            reason = out["hookSpecificOutput"]["permissionDecisionReason"]
            self.assertIn("`SUBTASK: t<N>`", reason)
            self.assertIn("after the %s line" % line, reason)
            self.assertLess(reason.index(line), reason.index("SUBTASK: t<N>"))

    def test_reviewer_deny_names_expected_line(self):
        for i, prompt in enumerate(("review these candidates", "DIRECTION: bogus\nc")):
            # one session per prompt: each is a first denial (the repeat delta form of _hook_errors keeps only NEXT/STOP)
            rc, out, err = self.hr.run(payload("option-reviewer", prompt, session_id="sess-disp-%d" % i), headless=False)
            self.assertEqual(rc, 0, err)
            self.assertIsNotNone(out, "expected a deny for %r" % (prompt,))
            reason = out["hookSpecificOutput"]["permissionDecisionReason"]
            self.assertNotIn("no DIRECTION line", reason)
            self.assertIn("RULE RC5: ", reason)
            for expected in ("DIRECTION: general", "DIRECTION: feasibility", "reversibility-blast", "intent-scope"):
                self.assertIn(expected, reason)

    def test_other_dispatches_and_payloads_are_silent(self):
        self.allow(payload("implement", "no mode here", agent_id="a1"))
        self.allow({"tool_name": "Agent", "tool_input": "bad"})
        self.allow(payload("option-scout", "no mode", ), env={"OPTION_PIPELINE_BYPASS": "1"})
        self.allow({"tool_name": "Bash", "tool_input": {"subagent_type": "option-scout"}})

    def test_bad_stdin_fails_open(self):
        rc, out, err = self.hr.run(None, stdin="not json")
        self.assertEqual(rc, 0)
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "TypeError: NoneType is not subscriptable (out["systemMessage"])"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertIsNone(out)
        self.assertEqual(len(open_faults(self.hr, "option-pipeline-dispatch")), 1)


if __name__ == "__main__":
    unittest.main()
