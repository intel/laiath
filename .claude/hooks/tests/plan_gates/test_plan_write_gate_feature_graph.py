#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
plan-write-gate: `plan` may write exactly `.laiath/tasks/<task>/feature-graph.json`.

Every other json, a nested path, a suffixed name and every other agent stay denied.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file plan_gates/test_plan_write_gate_feature_graph.py

No external dependencies -- stdlib only.
"""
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

from _hookharness import HOOKS_DIR  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "plan-write-gate.py")
GRAPH = ".laiath/tasks/t/feature-graph.json"


def _make_root():
    root = tempfile.mkdtemp(prefix="pwg-fgraph-")
    task_rel = ".laiath/tasks/t"
    os.makedirs(os.path.join(root, task_rel))
    with open(os.path.join(root, ".laiath", ".current-task"), "w", encoding="utf-8") as f:
        f.write(task_rel + "\n")
    with open(os.path.join(root, task_rel, "task.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": {"task_type": "general"}}, f)
    return root


def _run(root, agent, path, tool="Write", agent_id=None):
    payload = {"hook_event_name": "PreToolUse", "tool_name": tool, "agent_type": agent,
               "tool_input": {"file_path": path, "content": "x"}}
    if agent_id is not None:
        payload["agent_id"] = agent_id
    env = dict(os.environ)
    env["CLAUDE_PROJECT_DIR"] = root
    env["LAIATH_HOOK_ERROR_LOG"] = os.path.join(root, "hook-errors.jsonl")
    p = subprocess.run([sys.executable, HOOK], input=json.dumps(payload), capture_output=True,
                       text=True, env=env, encoding="utf-8")
    assert p.returncode == 0, p.stderr
    if not p.stdout.strip():
        return "allow", ""
    out = json.loads(p.stdout)["hookSpecificOutput"]
    return out["permissionDecision"], out["permissionDecisionReason"]


class FeatureGraphAllowance(unittest.TestCase):
    def setUp(self):
        self.root = _make_root()
        self.addCleanup(shutil.rmtree, self.root, True)

    def test_matrix(self):
        n = [0]

        def run(agent, path, tool="Write"):
            n[0] += 1
            return _run(self.root, agent, path, tool, agent_id=f"a{n[0]}")[0]

        # allowed
        self.assertEqual(run("plan", GRAPH), "allow")
        self.assertEqual(run("plan", GRAPH, "Edit"), "allow")
        # control: ordinary plan doc
        self.assertEqual(run("plan", ".laiath/tasks/t/plan.md"), "allow")
        # denied for plan
        for bad in (".laiath/tasks/t/wp/feature-graph.json",
                    ".laiath/tasks/t/other.json",
                    ".laiath/tasks/t/feature-graph.json.bak"):
            self.assertEqual(run("plan", bad), "deny", bad)
        # denied for other agents on the allowed path
        for agent in ("research", "scope", "red-team"):
            self.assertEqual(run(agent, GRAPH), "deny", agent)

    def test_deny_text_names_feature_graph(self):
        _, why = _run(self.root, "plan", ".laiath/tasks/t/other.json", agent_id="x1")
        self.assertIn("feature-graph.json", why)
        self.assertIn(".md/.yaml/.yml files under .laiath/tasks/", why)


if __name__ == "__main__":
    unittest.main()
