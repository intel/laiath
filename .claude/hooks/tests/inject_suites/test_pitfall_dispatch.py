#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# HOOK-CHANGE-TRIAGE 2026-12-28 new test file for the dispatch-time pitfall block; failure was "none (new coverage)"; verdict: ADDED.
"""Dispatch-time `## Pitfalls for this stage` block in inject-subagent-context.py (case V03).

Runs the hook as a subprocess (`-I -S`, no recursion, no waiting) against a temp repo holding a small registry;
the cap tests call the helpers directly. Positive control: the block is absent for a prompt that names no launch.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)
from _hookharness import HOOKS_DIR, load_hook  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "inject-subagent-context.py")
HEAD = "## Pitfalls for this stage"


def _row(rid, agents, prompt_re, text="x"):
    return {
        "id": rid, "stages": ["server-launch"], "prevention": "Prevent " + text, "fix": "Fix " + text,
        "owner_doc": "docs/harness/pitfall-registry.md",
        "trigger": {"tool": "Bash", "command_re": "laiath-api"},
        "dispatch": {"agents": agents, "prompt_re": prompt_re},
    }


class PitfallDispatch(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, True)
        os.makedirs(os.path.join(self.root, ".git"))
        os.makedirs(os.path.join(self.root, "docs", "harness"))
        self.mod = load_hook("inject-subagent-context.py")

    def _registry(self, rows):
        with open(os.path.join(self.root, "docs", "harness", "pitfalls.yaml"), "w", encoding="utf-8") as fh:
            json.dump({"schema": "laiath.pitfalls/v1", "pitfalls": rows}, fh)

    def _dispatch(self, agent, prompt):
        payload = {"tool_name": "Agent", "cwd": self.root, "session_id": "sess",
                   "tool_input": {"subagent_type": agent, "prompt": prompt}}
        env = dict(os.environ)
        env["CLAUDE_PROJECT_DIR"] = self.root
        r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(payload), capture_output=True,
                           text=True, encoding="utf-8", cwd=self.root, timeout=60, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = r.stdout.strip()
        return json.loads(out)["hookSpecificOutput"]["updatedInput"]["prompt"] if out else ""

    def test_debug_and_runner_prompt_naming_launch_get_block(self):
        self._registry([_row("P-A", ["debug", "runner"], r"start (the )?server|laiath-api")])
        for agent in ("debug", "runner"):
            prompt = self._dispatch(agent, "Please start the server and send one probe request")
            self.assertIn(HEAD, prompt, agent)
            block = prompt[prompt.index(HEAD):]
            block = block.split("\n\n")[0]
            self.assertIn("PITFALL P-A", block)
            self.assertLessEqual(len(block), 1200)

    def test_prompt_without_launch_gets_no_block(self):
        self._registry([_row("P-A", ["debug", "runner"], r"start (the )?server|laiath-api")])
        for agent in ("debug", "runner"):
            self.assertNotIn(HEAD, self._dispatch(agent, "Run cargo fmt and report the exit code"), agent)

    def test_other_agent_type_gets_no_block(self):
        self._registry([_row("P-A", ["runner"], r"start (the )?server")])
        self.assertNotIn(HEAD, self._dispatch("debug", "start the server now"))

    def test_at_most_three_rows_and_1200_chars_whole_rows(self):
        rows = [_row("P-R%d" % i, [], "launch", text="y" * 60) for i in range(6)]
        self._registry(rows)
        block = self.mod.pitfall_stage_block(self.root, "runner", "launch it")
        self.assertTrue(block.startswith(HEAD))
        lines = block.split("\n")[1:]
        self.assertEqual(len(lines), 3)
        self.assertLessEqual(len(block), 1200)
        # long rows: only whole rows are kept, never a cut row
        self._registry([_row("P-L%d" % i, [], "launch", text="z" * 160) for i in range(3)])
        block = self.mod.pitfall_stage_block(self.root, "runner", "launch it")
        for ln in block.split("\n")[1:]:
            self.assertTrue(ln.startswith("PITFALL P-L"), ln)
            self.assertIn("Owner: docs/harness/pitfall-registry.md", ln)
        self.assertLessEqual(len(block), 1200)

    def test_near_cap_context_drops_block_whole(self):
        self._registry([_row("P-A", [], "launch")])
        block = self.mod.pitfall_stage_block(self.root, "runner", "launch")
        self.assertTrue(block)
        total = self.mod.TOTAL_INJECT_MAX_CHARS
        self.assertEqual(self.mod.PER_FILE_MAX_CHARS, 12000)
        self.assertEqual(total, 32000)
        ctx_fits = "c" * (total - len(block) - 2)
        self.assertEqual(self.mod._append_pitfall_block(ctx_fits, block), ctx_fits + "\n\n" + block)
        self.assertLessEqual(len(self.mod._append_pitfall_block(ctx_fits, block)), total)
        ctx_full = "c" * (total - len(block) - 1)
        self.assertEqual(self.mod._append_pitfall_block(ctx_full, block), ctx_full)  # dropped whole, no cut

    def test_budget_file_unchanged_by_this_block(self):
        # the block uses the code caps; injection-budget.json totals are a different number and are not read here
        self.assertEqual(self.mod.PITFALL_BLOCK_MAX_CHARS, 1200)
        self.assertEqual(self.mod.PITFALL_BLOCK_MAX_ROWS, 3)

    def test_missing_registry_is_silent(self):
        self.assertEqual(self.mod.pitfall_stage_block(self.root, "runner", "launch"), "")


if __name__ == "__main__":
    unittest.main()
