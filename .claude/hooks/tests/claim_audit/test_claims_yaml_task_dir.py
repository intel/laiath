#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`CLAIMS-YAML:` path whose task dir has no `task.json` is refused: unit check plus the dispatch gate.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claims_yaml_task_dir.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_register as CR  # noqa: E402

DISPATCH_HOOK = os.path.join(HOOKS_DIR, "claim-dispatch-gate.py")
BATCH = (
    "claims:\n"
    "  - claim: A premise holds\n    label: lbl-a\n    claim_kind: design_premise\n    criticality: routine\n"
    "    irreversible_downstream: false\n    downstream_agent: implement\n    evidence:\n      - cmd: pytest -q\n"
)


class ClaimsYamlTaskDirTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = os.path.realpath(self._td.name)
        os.makedirs(os.path.join(self.root, ".laiath", "telemetry"))
        self.real = ".laiath/tasks/real-task"
        self.stray = ".laiath/tasks/real-taskother-task"
        for rel, has_json in ((self.real, True), (self.stray, False)):
            os.makedirs(os.path.join(self.root, rel, "claims"))
            with open(os.path.join(self.root, rel, "claims", "main-x.yaml"), "w", encoding="utf-8") as f:
                f.write(BATCH)
            if has_json:
                with open(os.path.join(self.root, rel, "task.json"), "w", encoding="utf-8") as f:
                    f.write("{}")

    def test_unit(self):
        self.assertIsNone(CR.claims_yaml_task_error(f"{self.real}/claims/main-x.yaml", self.root))
        err = CR.claims_yaml_task_error(f"{self.stray}/claims/main-x.yaml", self.root)
        self.assertIn("has no task.json", err)
        self.assertIn("fix: ", err)
        # HOOK-CHANGE-TRIAGE verdict: ADDED. New deny wording: the text names the absolute root the task dir was resolved against.
        self.assertIn(self.root + "/.laiath/tasks/real-taskother-task", err)
        self.assertNotIn("\n", err)
        self.assertIsNone(CR.claims_yaml_task_error("not/a/task/path", self.root))

    def _dispatch(self, rel):
        env = {k: v for k, v in os.environ.items()
               if k not in ("CLAIM_GATE_BYPASS", "CLAIM_GATE_PROVE", "CLAIM_GATE_PROVE_UPDATE", "LAIATH_HOOK_ERROR_LOG",
                            "PYTEST_CURRENT_TEST", "LAIATH_HOOK_TEST_CHECKOUT")}
        env["CLAUDE_PROJECT_DIR"] = self.root
        env["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        pl = {"session_id": "s-t", "tool_use_id": "t1", "tool_name": "Agent", "cwd": self.root,
              "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {rel}"}}
        p = subprocess.run([sys.executable, "-I", "-S", DISPATCH_HOOK], input=json.dumps(pl).encode(),
                           capture_output=True, env=env, timeout=30)
        self.assertEqual(p.returncode, 0, p.stderr.decode())
        return json.loads(p.stdout.decode().strip())["hookSpecificOutput"]

    def test_dispatch_gate(self):
        bad = self._dispatch(f"{self.stray}/claims/main-x.yaml")
        self.assertEqual(bad["permissionDecision"], "deny")
        self.assertIn("claims-yaml-task", bad["permissionDecisionReason"])
        self.assertIn("task.json", bad["permissionDecisionReason"])
        # HOOK-CHANGE-TRIAGE verdict: ADDED. The refusal names the resolved absolute root.
        self.assertIn(self.root + "/.laiath/tasks/", bad["permissionDecisionReason"])
        good = self._dispatch(f"{self.real}/claims/main-x.yaml")
        self.assertNotIn("claims-yaml-task", good.get("permissionDecisionReason", ""))

    def test_all_real_task_dirs_pass(self):
        """0% false positives: every checkout task dir that holds claims/ has a task.json ."""
        repo = os.path.realpath(os.path.join(HOOKS_DIR, "..", ".."))
        tasks = os.path.join(repo, ".laiath", "tasks")
        if not os.path.isdir(tasks):
            self.skipTest("no tasks dir")
        miss = [d for d in os.listdir(tasks) if os.path.isdir(os.path.join(tasks, d, "claims"))
                and not os.path.isfile(os.path.join(tasks, d, "task.json"))]
        self.assertEqual(miss, [])


if __name__ == "__main__":
    unittest.main()
