#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for sidechain (subagent) `SessionStart:compact` handling (`S1`).

Verifies:
1. `_sidechain.resolve_sidechain` derives `(True, aid, agent_type, transcript_path)`
   from `.../subagents/agent-<aid>.jsonl` + sibling `agent-<aid>.meta.json` even
   when `agent_id` and `agent_type` are absent from the hook payload.
2. Main-only `SessionStart` hooks (`session-start.py`, `inject-workflow-context.py`,
   `inject-guidelines-context.py`, `inject-validation-status.py`) exit `0` silently
   on sidechain `SessionStart:compact` while still emitting on main `SessionStart:compact`.
3. `inject-subtasks-ledger.py` emits only the 1-line subagent recovery hint
   (omitting main's subtask table) on sidechain `SessionStart:compact`.
4. `option-pipeline-conduct.py` injects `subagent_interactive` / `subagent_scope`
   (never main `short`), writes `key="SessionStart:compact:<aid>"` with `subagent=True`,
   and records `outcome="conduct-reinjected:v<N>"` (`BD-8`) when `<aid>` was already started.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT, load_hook  # noqa: E402


class SidechainCompactTest(unittest.TestCase):
    def _run_hook(self, hook_name: str, payload: dict, project_dir: str) -> subprocess.CompletedProcess:
        env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_NON_INTERACTIVE", "OPENCODE_NON_INTERACTIVE", "LAIATH_HEADLESS_GOAL", "OPTION_PIPELINE_BYPASS")}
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
            ignore=shutil.ignore_patterns("tasks", "__pycache__", "tests", "telemetry", "tmp", ".option-pipeline", ".claim-ledger", ".current-task"),
        )
        spec_idx = os.path.join(laiath_dst, "spec", "rust")
        os.makedirs(spec_idx, exist_ok=True)
        with open(os.path.join(spec_idx, "index.md"), "w", encoding="utf-8") as fh:
            fh.write("# Rust Guidelines\n- Follow crate conventions.\n")

        task_dir = os.path.join(laiath_dst, "tasks", "11-16-demo")
        os.makedirs(task_dir, exist_ok=True)
        with open(os.path.join(laiath_dst, ".current-task"), "w", encoding="utf-8") as fh:
            fh.write(".laiath/tasks/11-16-demo\n")
        # HOOK-CHANGE-TRIAGE 2026-12-21 task-isolation WP1-WP8: pointer is session-scoped when the payload has a session_id; fixture writes the session file too; verdict: TEST-WRONG
        os.makedirs(os.path.join(laiath_dst, ".sessions"), exist_ok=True)
        with open(os.path.join(laiath_dst, ".sessions", "b0ad94f5-abbe-4227-8b8b-000c46894abf.task"), "w", encoding="utf-8") as fh:
            fh.write(".laiath/tasks/11-16-demo\n")
        with open(os.path.join(task_dir, "validation-status.json"), "w", encoding="utf-8") as fh:
            json.dump({"summary": {"gate_ready": False}, "taxonomy": {"smoke": {"qwen": [{"id": "c-01", "state": "stale", "last_outcome": "FAIL"}]}}}, fh)
        with open(os.path.join(task_dir, "subtasks.json"), "w", encoding="utf-8") as fh:
            json.dump({
                "schema": "laiath.subtasks/v1",
                "items": {
                    "t1": {"id": "t1", "title": "Main orchestrator secret subtask row", "status": "in_progress", "owner": "plan", "deps": [], "children": []},
                },
                "order": ["t1"],
            }, fh)

        sub_dir = os.path.join(tmp, "claude-proj", "b0ad94f5-abbe-4227-8b8b-000c46894abf", "subagents")
        os.makedirs(sub_dir, exist_ok=True)
        plan_tp = os.path.join(sub_dir, "agent-a59d3336bb3049c9d.jsonl")
        with open(plan_tp, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"type": "user", "message": {"role": "user", "content": "start"}}) + "\n")
        with open(os.path.join(sub_dir, "agent-a59d3336bb3049c9d.meta.json"), "w", encoding="utf-8") as fh:
            json.dump({"agentType": "plan", "isBuiltIn": False}, fh)

        scope_tp = os.path.join(sub_dir, "agent-a63ade833093eadfb.jsonl")
        with open(scope_tp, "w", encoding="utf-8") as fh:
            fh.write("{}\n")
        with open(os.path.join(sub_dir, "agent-a63ade833093eadfb.meta.json"), "w", encoding="utf-8") as fh:
            json.dump({"agentType": "scope", "isBuiltIn": False}, fh)

        return proj, plan_tp, scope_tp

    def test_resolve_sidechain_derives_aid_and_agent_type(self):
        sc = load_hook("_sidechain.py")
        with tempfile.TemporaryDirectory() as tmp:
            _proj, plan_tp, _scope_tp = self._setup_project(tmp)
            main_p = {"hook_event_name": "SessionStart", "source": "compact", "transcript_path": os.path.join(tmp, "b0ad94f5.jsonl")}
            self.assertEqual(sc.resolve_sidechain(main_p), (False, None, None, None))
            self.assertFalse(sc.is_sidechain(main_p))

            sub_p = {"hook_event_name": "SessionStart", "source": "compact", "transcript_path": plan_tp}
            self.assertEqual(sc.resolve_sidechain(sub_p), (True, "a59d3336bb3049c9d", "plan", plan_tp))
            self.assertTrue(sc.is_sidechain(sub_p))

    def test_main_only_hooks_silent_on_sidechain_and_active_on_main(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj, plan_tp, _scope_tp = self._setup_project(tmp)
            sid = "b0ad94f5-abbe-4227-8b8b-000c46894abf"
            side_payload = {"hook_event_name": "SessionStart", "source": "compact", "session_id": sid, "transcript_path": plan_tp}
            main_payload = {"hook_event_name": "SessionStart", "source": "compact", "session_id": sid, "transcript_path": os.path.join(tmp, f"{sid}.jsonl")}

            for hook in ("session-start.py", "inject-workflow-context.py", "inject-guidelines-context.py", "inject-validation-status.py"):
                r_side = self._run_hook(hook, side_payload, proj)
                self.assertEqual(r_side.returncode, 0, hook + ": " + r_side.stderr)
                self.assertEqual(r_side.stdout.strip(), "", f"{hook} leaked output into sidechain: {r_side.stdout[:160]!r}")

                r_main = self._run_hook(hook, main_payload, proj)
                self.assertEqual(r_main.returncode, 0, hook + ": " + r_main.stderr)
                self.assertTrue(r_main.stdout.strip(), f"{hook} produced empty output on main compact")

            # inject-subtasks-ledger.py emits ONLY the 1-line subagent recovery hint on sidechain compact
            r_led_side = self._run_hook("inject-subtasks-ledger.py", side_payload, proj)
            self.assertEqual(r_led_side.returncode, 0, r_led_side.stderr)
            ctx_side = json.loads(r_led_side.stdout)["hookSpecificOutput"]["additionalContext"]
            self.assertIn("subtasks.py show <parent-id> --tree", ctx_side)
            self.assertNotIn("Main orchestrator secret subtask row", ctx_side)

            r_led_main = self._run_hook("inject-subtasks-ledger.py", main_payload, proj)
            ctx_main = json.loads(r_led_main.stdout)["hookSpecificOutput"]["additionalContext"]
            self.assertIn("Main orchestrator secret subtask row", ctx_main)

    def test_conduct_hook_reinjects_subagent_text_and_preserves_bd8(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj, plan_tp, scope_tp = self._setup_project(tmp)
            sid = "b0ad94f5-abbe-4227-8b8b-000c46894abf"
            aid = "a59d3336bb3049c9d"

            # 1. Initial SubagentStart -> conduct-injected:v24
            r_start = self._run_hook(
                "option-pipeline-conduct.py",
                {"hook_event_name": "SubagentStart", "session_id": sid, "agent_id": aid, "agent_type": "plan", "agent_transcript_path": plan_tp},
                proj,
            )
            self.assertEqual(r_start.returncode, 0, r_start.stderr)

            # 2. Mid-run subagent compaction (no agent_id / agent_type in payload!) -> full subagent text + conduct-reinjected:v24
            r_comp = self._run_hook(
                "option-pipeline-conduct.py",
                {"hook_event_name": "SessionStart", "source": "compact", "session_id": sid, "transcript_path": plan_tp},
                proj,
            )
            self.assertEqual(r_comp.returncode, 0, r_comp.stderr)
            ctx = json.loads(r_comp.stdout)["hookSpecificOutput"]["additionalContext"]
            self.assertIn("OPTION PIPELINE (subagent in an interactive session)", ctx)
            self.assertNotIn("OPTION PIPELINE (interactive, short form)", ctx)

            # 3. Scope subagent compaction -> subagent_scope text
            r_scope = self._run_hook(
                "option-pipeline-conduct.py",
                {"hook_event_name": "SessionStart", "source": "compact", "session_id": sid, "transcript_path": scope_tp},
                proj,
            )
            self.assertEqual(r_scope.returncode, 0, r_scope.stderr)
            scope_ctx = json.loads(r_scope.stdout)["hookSpecificOutput"]["additionalContext"]
            self.assertIn("OPTION PIPELINE (scope agent)", scope_ctx)

            events_file = Path(proj) / ".laiath" / ".option-pipeline" / "events.jsonl"
            rows = [json.loads(ln) for ln in events_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["key"], f"SubagentStart:{aid}")
            self.assertTrue(rows[0]["outcome"].startswith("conduct-injected:v"))
            self.assertEqual(rows[1]["key"], f"SessionStart:compact:{aid}")
            self.assertTrue(rows[1]["subagent"])
            self.assertTrue(rows[1]["outcome"].startswith("conduct-reinjected:v"), rows[1])


if __name__ == "__main__":
    unittest.main()
