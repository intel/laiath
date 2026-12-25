#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
plan-write-gate: per-author claim file prefix, retired top-level layout, D-11 caller, and prefix-free author names.

Run with:
    python3 .claude/hooks/tests/plan_gates/test_claim_prefix_write.py -v
    python3 .claude/hooks/tests/run_tests.py --file plan_gates/test_claim_prefix_write.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, load_hook, run_main  # noqa: E402


class ClaimPrefixWriteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_hook("plan-write-gate.py")
        cls.root = tempfile.mkdtemp(prefix="pwg-prefix-")
        os.makedirs(os.path.join(cls.root, ".laiath", "tasks", "t", "claims"), exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def _call(self, payload: dict) -> tuple[str, str]:
        env = {
            "CLAUDE_PROJECT_DIR": self.root,
            "LAIATH_HOOK_ERROR_LOG": os.path.join(self.root, "hook-errors.jsonl"),
        }
        code, out = run_main(self.mod, payload, env=env)
        self.assertEqual(code, 0)
        if out is None:
            return "allow", ""
        hs = out["hookSpecificOutput"]
        return hs["permissionDecision"], hs["permissionDecisionReason"]

    def _payload(self, agent_type: str | None, path: str, *, agent_id: str | None = "sub-1",
                 transcript_path: str | None = None, tool: str = "Write") -> dict:
        p: dict = {
            "hook_event_name": "PreToolUse",
            "tool_name": tool,
            "tool_input": {"file_path": path, "content": "[]"},
        }
        if agent_type is not None:
            p["agent_type"] = agent_type
        if agent_id is not None:
            p["agent_id"] = agent_id
        if transcript_path is not None:
            p["transcript_path"] = transcript_path
        return p

    def test_claim_prefix_matrix(self):
        agents = ("plan", "research", "red-team", "scope", "profiling", "check", "debug")
        old_top_yaml = ".laiath/tasks/t/" + "claims" + ".yaml"
        old_top_yml = ".laiath/tasks/t/" + "claims" + ".yml"
        for agent in agents:
            other = "red-team" if agent != "red-team" else "plan"
            old_prefixed = ".laiath/tasks/t/" + "claims-" + agent + ".yaml"
            with self.subTest(agent=agent, case="own_allow"):
                dec, why = self._call(self._payload(agent, f".laiath/tasks/t/claims/{agent}-b1.yaml"))
                self.assertEqual(dec, "allow", why)
            with self.subTest(agent=agent, case="own_multiseg_slug_allow"):
                dec, why = self._call(self._payload(agent, f".laiath/tasks/t/claims/{agent}-batch-2.yaml"))
                self.assertEqual(dec, "allow", why)
            with self.subTest(agent=agent, case="foreign_deny"):
                dec, why = self._call(self._payload(agent, f".laiath/tasks/t/claims/{other}-b1.yaml"))
                self.assertEqual(dec, "deny", why)
                self.assertIn("claims-prefix", why)
            for old_label, old_path in (("top_yaml", old_top_yaml), ("top_yml", old_top_yml), ("top_prefixed", old_prefixed)):
                with self.subTest(agent=agent, case=f"old_{old_label}_deny"):
                    dec, why = self._call(self._payload(agent, old_path))
                    self.assertEqual(dec, "deny", why)
                    self.assertIn("claims-file-layout", why)
                    self.assertIn("claims/<agent>-<slug>.yaml", why)
            with self.subTest(agent=agent, case="upper_slug_deny"):
                dec, why = self._call(self._payload(agent, f".laiath/tasks/t/claims/{agent}-UPPER.yaml"))
                self.assertEqual(dec, "deny", why)
                self.assertIn("claims-prefix", why)

        for non_gated in ("implement", "runner"):
            with self.subTest(agent=non_gated, case="old_top_deny"):
                dec, why = self._call(self._payload(non_gated, old_top_yaml))
                self.assertEqual(dec, "deny", why)
                self.assertIn("claims-file-layout", why)

    def test_claim_prefix_write_main_with_agent_flag(self):
        # D-11: agent_type alone (no agent_id and no subagent transcript) is main for the prefix check.
        dec, why = self._call(self._payload("plan", ".laiath/tasks/t/claims/main-b1.yaml", agent_id=None))
        self.assertEqual(dec, "allow", why)
        # With agent_id, it is a plan subagent and cannot write main-prefixed claims.
        dec, why = self._call(self._payload("plan", ".laiath/tasks/t/claims/main-b1.yaml", agent_id="sub-1"))
        self.assertEqual(dec, "deny", why)
        self.assertIn("claims-prefix", why)
        # With a subagent transcript path (no agent_id), it is also a subagent and denied.
        dec, why = self._call(
            self._payload(
                "plan",
                ".laiath/tasks/t/claims/main-b1.yaml",
                agent_id=None,
                transcript_path=".laiath/tmp/sess/subagents/agent-sub1.jsonl",
            )
        )
        self.assertEqual(dec, "deny", why)
        self.assertIn("claims-prefix", why)

    def test_author_names_prefix_free(self):
        schema_path = os.path.join(HOOKS_DIR, "claim_schema.json")
        with open(schema_path, encoding="utf-8") as fh:
            authors = json.load(fh)["author_agents"]
        for a in authors:
            for b in authors:
                if a != b:
                    self.assertFalse(b.startswith(a + "-"), f"{a!r} is a dash-prefix of {b!r}")

    def test_profiling_closed_scope_and_non_claim_denied(self):
        self.assertTrue(self.mod._closed_scope({"agent_type": "profiling"}))
        for bad_path in (
            ".laiath/tasks/t/plan.md",
            "laiath/src/lib.rs",
            ".laiath/tasks/t/claims/profiling-.yaml",
            ".laiath/tasks/t/claims/sub/profiling-b1.yaml",
        ):
            with self.subTest(path=bad_path):
                dec, why = self._call(self._payload("profiling", bad_path))
                self.assertEqual(dec, "deny", why)


if __name__ == "__main__":
    unittest.main(verbosity=2)
