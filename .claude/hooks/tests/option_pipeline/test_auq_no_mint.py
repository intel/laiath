#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for AUQ provisional pipeline ref minting and resolution (DEF-09)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from _testkit_option_pipeline import HOOKS_DIR, REPO_ROOT, LIB as L, write_runs

AUQ_HOOK = os.path.join(HOOKS_DIR, "option-pipeline-auq.py")


class TestAUQProvisionalRef(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = os.path.join(self.tmp.name, ".laiath", ".option-pipeline")
        os.makedirs(self.root, exist_ok=True)
        self.sid = "8a581054-043f-4576-b8b3-846f7bfd7aab"

    def tearDown(self):
        self.tmp.cleanup()

    def run_auq_hook(self, tool_input):
        payload = {
            "hook_event_name": "PreToolUse",
            "tool_name": "AskUserQuestion",
            "session_id": self.sid,
            "tool_input": tool_input,
            "agent_id": "agent-subtask-test"  # triggers headless/subagent branch
        }
        env = os.environ.copy()
        env["CLAUDE_PROJECT_DIR"] = self.tmp.name
        proc = subprocess.run(
            [sys.executable, "-I", "-S", AUQ_HOOK],
            input=json.dumps(payload),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env
        )
        out = json.loads(proc.stdout) if proc.stdout.strip() else {}
        return proc.returncode, out, proc.stderr

    TOOL_INPUT = {"questions": [{"question": "How should the integrity guard base branch be configured?",
                                 "options": [{"label": "Set base_branch to merge branch (Recommended)", "description": "Update task.json"},
                                             {"label": "Merge harness into main", "description": "Merge into main"}]}]}

    def _record(self, rec_id, chosen="a", verdict="support", evidence=("only 3 callers",)):
        return {"v": 1, "record_id": rec_id, "session_id": self.sid, "tier": "T1",
                "scout": {"candidates": [{"id": "a", "summary": "option a", "reversibility": "R0"},
                                         {"id": "b", "summary": "option b", "reversibility": "R0"}]},
                "reviews": [{"direction": "general", "risk": "low", "evidence_for": list(evidence),
                             "evidence_against": [], "verdict": verdict}],
                "synthesis": {"chosen": chosen, "why_operable_now": "small change now", "overturn_evidence": ["a build fails"],
                              "cheapest_next_check": "run the build"},
                "safe_fallback": "revert the commit"}

    def _write(self, rec):
        d = os.path.join(self.root, "records")
        os.makedirs(d, exist_ok=True)
        rec["scout"]["agent_id"] = "tkscout-" + rec["record_id"]                      # NF-08: the runs the record names
        for i, r in enumerate(rec["reviews"]):
            r["agent_id"] = "tkrev%d-%s" % (i, rec["record_id"])
        with open(os.path.join(d, "nolineage__%s.json" % rec["record_id"]), "w") as fh:
            json.dump(rec, fh)
        write_runs(self.root, rec)

    def test_denial_writes_no_record_and_names_the_tools(self):
        rc, out, err = self.run_auq_hook(self.TOOL_INPUT)
        self.assertEqual(rc, 0)
        hso = out["hookSpecificOutput"]
        self.assertEqual(hso["permissionDecision"], "deny")
        reason = hso["permissionDecisionReason"]
        self.assertNotIn("Provisional", reason)
        self.assertIn("decide.py record --id d-<slug>", reason)
        self.assertIn("option-scout", reason)
        self.assertFalse(os.path.exists(os.path.join(self.root, "records")))

    def test_ref_must_match_chosen(self):
        self._write(self._record("pr-test-one", chosen="a"))
        self.assertTrue(L.resolve_pipeline_ref(self.root, "pr-test-one", self.sid))
        self.assertTrue(L.resolve_pipeline_ref(self.root, "pr-test-one", self.sid, "a"))
        self.assertFalse(L.resolve_pipeline_ref(self.root, "pr-test-one", self.sid, "b"))

    def test_oppose_review_fails(self):
        self._write(self._record("pr-test-two", verdict="oppose"))
        self.assertEqual(L.record_consistency_error(self._record("pr-test-two", verdict="oppose"), "a"), "review-oppose")
        self.assertFalse(L.resolve_pipeline_ref(self.root, "pr-test-two", self.sid, "a"))

    def test_support_without_evidence_fails(self):
        rec = self._record("pr-test-three", evidence=())
        self.assertEqual(L.record_consistency_error(rec, "a"), "support-without-evidence")


if __name__ == "__main__":
    unittest.main()
