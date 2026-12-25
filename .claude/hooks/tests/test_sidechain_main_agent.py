#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for `_sidechain.is_subagent_payload` and `--agent` main sessions.

Verifies:
1. `_sidechain.is_subagent_payload(payload)` returns True iff `payload` carries a
   non-empty `agent_id` or a subagent transcript path; `agent_type` alone (a main
   session started with `claude --agent <type>`) returns False.
2. `_sidechain.resolve_sidechain` and `_sidechain.is_sidechain` treat `agent_type`
   alone as main (`False`), while still detecting real subagents via `agent_id`
   or `.../subagents/agent-<aid>.jsonl`.
3. Sidechain consumers (`session-start.py`, `inject-workflow-context.py`,
   `inject-guidelines-context.py`, `inject-validation-status.py`,
   `inject-subtasks-ledger.py`, `option-pipeline-conduct.py`) treat a main
   `--agent` session as main and a real subagent payload as sidechain.

Run with:
    python3 .claude/hooks/tests/test_sidechain_main_agent.py -v
    python3 .claude/hooks/tests/run_tests.py --file test_sidechain_main_agent.py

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
TESTS_DIR = HERE
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT, load_hook  # noqa: E402


class SidechainMainAgentTest(unittest.TestCase):
    def _run_hook(self, hook_name: str, payload: dict, project_dir: str) -> subprocess.CompletedProcess:
        dropped = ("CLAUDE_NON_INTERACTIVE", "OPENCODE_NON_INTERACTIVE", "LAIATH_HEADLESS_GOAL", "OPTION_PIPELINE_BYPASS")
        env = {k: v for k, v in os.environ.items() if k not in dropped}
        env["CLAUDE_PROJECT_DIR"] = project_dir
        return subprocess.run(
            [sys.executable, "-I", "-S", os.path.join(HOOKS_DIR, hook_name)],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=20,
        )

    def _setup_project(self, tmp: str) -> tuple[str, str, str]:
        proj = os.path.join(tmp, "proj")
        laiath_dst = os.path.join(proj, ".laiath")
        shutil.copytree(
            os.path.join(REPO_ROOT, ".laiath"),
            laiath_dst,
            ignore=shutil.ignore_patterns(
                "tasks", "__pycache__", "tests", "telemetry", "tmp",
                ".option-pipeline", ".claim-ledger", ".current-task", ".sessions",
            ),
        )
        spec_idx = os.path.join(laiath_dst, "spec", "rust")
        os.makedirs(spec_idx, exist_ok=True)
        with open(os.path.join(spec_idx, "index.md"), "w", encoding="utf-8") as fh:
            fh.write("# Rust Guidelines\n- Follow crate conventions.\n")

        task_dir = os.path.join(laiath_dst, "tasks", "11-16-demo")
        os.makedirs(task_dir, exist_ok=True)
        # HOOK-CHANGE-TRIAGE 2026-12-21 test_sidechain_main_agent.py: payloads carry a session_id, so the pointer is read only from
        # `.laiath/.sessions/<sid>.task` (never the legacy file); verdict: TEST-WRONG
        os.makedirs(os.path.join(laiath_dst, ".sessions"), exist_ok=True)
        with open(os.path.join(laiath_dst, ".sessions", "b0ad94f5-abbe-4227-8b8b-000c46894abf.task"), "w", encoding="utf-8") as fh:
            fh.write(".laiath/tasks/11-16-demo\n")
        with open(os.path.join(task_dir, "validation-status.json"), "w", encoding="utf-8") as fh:
            json.dump({
                "summary": {"gate_ready": False},
                "taxonomy": {"smoke": {"qwen": [{"id": "c-01", "state": "stale", "last_outcome": "FAIL"}]}},
            }, fh)
        with open(os.path.join(task_dir, "subtasks.json"), "w", encoding="utf-8") as fh:
            json.dump({
                "schema": "laiath.subtasks/v1",
                "items": {
                    "t1": {
                        "id": "t1",
                        "title": "Main orchestrator secret subtask row",
                        "status": "in_progress",
                        "owner": "plan",
                        "deps": [],
                        "children": [],
                    },
                },
                "order": ["t1"],
            }, fh)

        main_tp = os.path.join(tmp, "main-session.jsonl")
        with open(main_tp, "w", encoding="utf-8") as fh:
            fh.write("{}\n")

        sub_dir = os.path.join(tmp, "claude-proj", "b0ad94f5", "subagents")
        os.makedirs(sub_dir, exist_ok=True)
        sub_tp = os.path.join(sub_dir, "agent-a59d3336bb3049c9d.jsonl")
        with open(sub_tp, "w", encoding="utf-8") as fh:
            fh.write("{}\n")
        with open(os.path.join(sub_dir, "agent-a59d3336bb3049c9d.meta.json"), "w", encoding="utf-8") as fh:
            json.dump({"agentType": "plan", "isBuiltIn": False}, fh)

        return proj, main_tp, sub_tp

    def test_is_subagent_payload_and_resolve_sidechain(self):
        sc = load_hook("_sidechain.py")

        self.assertFalse(sc.is_subagent_payload(None))
        self.assertFalse(sc.is_subagent_payload({}))
        self.assertFalse(sc.is_subagent_payload({"agent_id": "", "agent_type": "plan"}))
        self.assertFalse(sc.is_subagent_payload({"agent_id": "   ", "agent_type": "plan"}))

        for agent_type in ("plan", "implement", "debug", "research", "scope"):
            p = {"hook_event_name": "SessionStart", "agent_type": agent_type, "transcript_path": ".laiath/tmp/main.jsonl"}
            with self.subTest(agent_type=agent_type):
                self.assertFalse(sc.is_subagent_payload(p))
                self.assertFalse(sc.is_sidechain(p))
                is_sub, aid, atype, tpath = sc.resolve_sidechain(p)
                self.assertFalse(is_sub)
                self.assertIsNone(aid)
                self.assertEqual(atype, agent_type)
                self.assertIsNone(tpath)

        p_aid = {"agent_id": "a123", "agent_type": "plan"}
        self.assertTrue(sc.is_subagent_payload(p_aid))
        self.assertTrue(sc.is_sidechain(p_aid))
        self.assertEqual(sc.resolve_sidechain(p_aid), (True, "a123", "plan", None))

        p_aid_only = {"agent_id": "a999"}
        self.assertTrue(sc.is_subagent_payload(p_aid_only))
        self.assertEqual(sc.resolve_sidechain(p_aid_only), (True, "a999", None, None))

        p_tp = {"transcript_path": ".laiath/tmp/sess/subagents/agent-win_1.jsonl"}
        self.assertTrue(sc.is_subagent_payload(p_tp))
        self.assertTrue(sc.is_sidechain(p_tp))

        p_atp = {"agent_transcript_path": r"C:\tmp\sess\subagents\agent-win_2.jsonl"}
        self.assertTrue(sc.is_subagent_payload(p_atp))
        self.assertTrue(sc.is_sidechain(p_atp))

    def test_sidechain_consumers_treat_main_with_agent_type_as_main(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj, main_tp, sub_tp = self._setup_project(tmp)
            sid = "b0ad94f5-abbe-4227-8b8b-000c46894abf"
            main_agent_payload = {
                "hook_event_name": "SessionStart",
                "source": "compact",
                "session_id": sid,
                "agent_type": "plan",
                "transcript_path": main_tp,
            }
            subagent_payload = {
                "hook_event_name": "SessionStart",
                "source": "compact",
                "session_id": sid,
                "agent_id": "a59d3336bb3049c9d",
                "agent_type": "plan",
                "transcript_path": sub_tp,
            }

            for hook in (
                "session-start.py",
                "inject-workflow-context.py",
                "inject-guidelines-context.py",
                "inject-validation-status.py",
            ):
                with self.subTest(hook=hook):
                    r_main = self._run_hook(hook, main_agent_payload, proj)
                    self.assertEqual(r_main.returncode, 0, f"{hook}: {r_main.stderr}")
                    self.assertTrue(r_main.stdout.strip(), f"{hook} was silent on main --agent session")

                    r_sub = self._run_hook(hook, subagent_payload, proj)
                    self.assertEqual(r_sub.returncode, 0, f"{hook}: {r_sub.stderr}")
                    self.assertEqual(r_sub.stdout.strip(), "", f"{hook} leaked output into subagent: {r_sub.stdout[:160]!r}")

            r_led_main = self._run_hook("inject-subtasks-ledger.py", main_agent_payload, proj)
            self.assertEqual(r_led_main.returncode, 0, r_led_main.stderr)
            ctx_led_main = json.loads(r_led_main.stdout)["hookSpecificOutput"]["additionalContext"]
            self.assertIn("Main orchestrator secret subtask row", ctx_led_main)

            r_led_sub = self._run_hook("inject-subtasks-ledger.py", subagent_payload, proj)
            self.assertEqual(r_led_sub.returncode, 0, r_led_sub.stderr)
            ctx_led_sub = json.loads(r_led_sub.stdout)["hookSpecificOutput"]["additionalContext"]
            self.assertIn("subtasks.py show <parent-id> --tree", ctx_led_sub)
            self.assertNotIn("Main orchestrator secret subtask row", ctx_led_sub)

            r_op_main = self._run_hook("option-pipeline-conduct.py", main_agent_payload, proj)
            self.assertEqual(r_op_main.returncode, 0, r_op_main.stderr)
            ctx_op_main = json.loads(r_op_main.stdout)["hookSpecificOutput"]["additionalContext"]
            self.assertIn("OPTION PIPELINE (interactive, short form)", ctx_op_main)
            self.assertNotIn("OPTION PIPELINE (subagent in an interactive session)", ctx_op_main)

            r_op_sub = self._run_hook("option-pipeline-conduct.py", subagent_payload, proj)
            self.assertEqual(r_op_sub.returncode, 0, r_op_sub.stderr)
            ctx_op_sub = json.loads(r_op_sub.stdout)["hookSpecificOutput"]["additionalContext"]
            self.assertIn("OPTION PIPELINE (subagent in an interactive session)", ctx_op_sub)


if __name__ == "__main__":
    unittest.main(verbosity=2)
