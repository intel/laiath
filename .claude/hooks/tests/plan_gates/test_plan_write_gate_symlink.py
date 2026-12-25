#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
plan-write-gate: a worktree whose `.laiath/tasks` is a symlink to the primary checkout's tasks dir.

A plan agent writing `<worktree>/.laiath/tasks/<t>/plan.md` is allowed (judged lexically, not through
the symlink); a write outside the allowlist, a `..` escape and a path outside the repo stay denied.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file plan_gates/test_plan_write_gate_symlink.py
"""
# HOOK-CHANGE-TRIAGE 2026-12-21: new test file, no older assertion changed; verdict: ADDED;
# evidence: task 12-21-task-isolation-worktree wp/FIX1.md goal 2.
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "plan-write-gate.py")


def _run(root, agent, path):
    payload = {"hook_event_name": "PreToolUse", "tool_name": "Write", "agent_type": agent,
               "tool_input": {"file_path": path, "content": "x"}}
    env = dict(os.environ)
    env["CLAUDE_PROJECT_DIR"] = root
    env["LAIATH_HOOK_ERROR_LOG"] = os.path.join(root, "hook-errors.jsonl")
    p = subprocess.run([sys.executable, HOOK], input=json.dumps(payload), capture_output=True,
                       text=True, env=env, encoding="utf-8", timeout=30)
    # HOOK-CHANGE-TRIAGE 2026-12-21: plan-write-gate allowlist through a symlinked tasks dir; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/plan-write-gate.py; action: coverage added with the commit.
    assert p.returncode == 0, p.stderr
    if not p.stdout.strip():
        return "allow", ""
    out = json.loads(p.stdout)["hookSpecificOutput"]
    return out["permissionDecision"], out["permissionDecisionReason"]


class SymlinkedTasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = os.path.join(REPO_ROOT, ".laiath", "tmp")
        os.makedirs(tmp, exist_ok=True)
        cls.base = tempfile.mkdtemp(prefix="pwg-symlink-", dir=tmp)
        cls.wt = os.path.join(cls.base, "wt")
        cls.prim = os.path.join(cls.base, "primary")
        os.makedirs(os.path.join(cls.prim, ".laiath", "tasks", "t"))
        os.makedirs(os.path.join(cls.wt, ".laiath"))
        os.symlink(os.path.join(cls.prim, ".laiath", "tasks"), os.path.join(cls.wt, ".laiath", "tasks"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.base, ignore_errors=True)

    def test_plan_md_through_symlink_allowed(self):
        # HOOK-CHANGE-TRIAGE 2026-12-21: plan-write-gate allowlist through a symlinked tasks dir; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: .claude/hooks/plan-write-gate.py; action: coverage added with the commit.
        self.assertEqual(_run(self.wt, "plan", os.path.join(self.wt, ".laiath/tasks/t/plan.md"))[0], "allow")
        self.assertEqual(_run(self.wt, "plan", ".laiath/tasks/t/plan.md")[0], "allow")

    def test_non_allowlisted_through_symlink_denied(self):
        # positive control: the allowlist still applies under the symlinked dir
        self.assertEqual(_run(self.wt, "plan", ".laiath/tasks/t/task.json")[0], "deny")

    def test_dotdot_escape_denied(self):
        d, _ = _run(self.wt, "plan", ".laiath/tasks/t/../../../../evil.md")
        self.assertEqual(d, "deny")

    def test_outside_repo_denied(self):
        d, reason = _run(self.wt, "plan", os.path.join(self.prim, "elsewhere.md"))
        self.assertEqual(d, "deny")

    def test_planted_symlink_below_tasks_denied(self):
        # HOOK-CHANGE-TRIAGE 2026-12-21: new assertion, no older one changed; verdict: ADDED;
        # evidence: wp/FIX3.md goal 1. Positive control: the same name under the real tasks dir is allowed.
        outside = os.path.join(self.base, "outside")
        os.makedirs(outside, exist_ok=True)
        os.symlink(outside, os.path.join(self.prim, ".laiath", "tasks", "t", "evil"))
        d, _ = _run(self.wt, "plan", ".laiath/tasks/t/evil/plan.md")
        self.assertEqual(d, "deny")
        self.assertEqual(_run(self.wt, "plan", ".laiath/tasks/t/plan.md")[0], "allow")


if __name__ == "__main__":
    unittest.main()
