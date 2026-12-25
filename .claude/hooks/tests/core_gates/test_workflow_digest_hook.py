#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
inject-workflow-digest.py: prints the workflow digest in its own block at every
SessionStart (no task and typed task), nothing for a sidechain payload, a pointer
line when the digest file is missing, and a block within the output budget when
the file is oversize.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_workflow_digest_hook.py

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

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HERE not in sys.path:
    sys.path.insert(0, HERE)
import test_session_start_size as _sss  # noqa: E402  (its project-root builder snapshots the hooks)

MAX_CHARS = 8500
MAX_BYTES = 9500


def _tree(tmp: str, digest: str | None = "live") -> str:
    root = _sss._tree(tmp)
    dst = os.path.join(root, ".laiath", "workflow-digest.md")
    if digest is None:
        os.remove(dst)
    elif digest != "live":
        with open(dst, "w", encoding="utf-8") as fh:
            fh.write(digest)
    return root


def _run(root: str, payload: dict) -> str:
    env = os.environ.copy()
    for k in ("CLAUDE_NON_INTERACTIVE", "OPENCODE_NON_INTERACTIVE"):
        env.pop(k, None)
    env["CLAUDE_PROJECT_DIR"] = root
    r = subprocess.run(
        [sys.executable, "-I", "-S", _sss.hook_path(root, "inject-workflow-digest.py")],
        input=json.dumps(payload), capture_output=True, text=True, encoding="utf-8",
        env=env, cwd=root, timeout=60,
    )
    assert r.returncode == 0, r.stderr
    if not r.stdout.strip():
        return ""
    return json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]


class WorkflowDigestHook(unittest.TestCase):
    def test_prints_the_live_digest_at_no_task_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(tmp)
            out = _run(root, {"source": "startup"})
            with open(os.path.join(root, ".laiath", "workflow-digest.md"), encoding="utf-8") as fh:
                digest = fh.read().strip()
        self.assertTrue(out.startswith("<workflow-digest>"))
        self.assertIn(digest, out)
        self.assertIn("Task isolation", out)
        self.assertLessEqual(len(out), MAX_CHARS)
        self.assertLessEqual(len(out.encode("utf-8")), MAX_BYTES)

    def test_prints_for_clear_and_compact_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(tmp)
            for source in ("clear", "compact"):
                self.assertIn("<workflow-digest>", _run(root, {"source": source}))

    def test_silent_for_sidechain_payloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(tmp)
            self.assertEqual(_run(root, {"source": "compact", "agent_id": "a1", "agent_type": "implement"}), "")
            self.assertEqual(
                _run(root, {"source": "compact", "transcript_path": "/x/subagents/agent-abc123.jsonl"}), "")

    def test_missing_file_gives_a_pointer_line_not_an_empty_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(tmp, digest=None)
            out = _run(root, {"source": "startup"})
        self.assertIn("<workflow-digest>", out)
        self.assertIn("workflow.md", out)
        self.assertIn("context_load.py more", out)

    def test_empty_file_gives_a_pointer_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(tmp, digest="\n")
            out = _run(root, {"source": "startup"})
        self.assertIn("context_load.py more", out)

    def test_oversize_file_is_cut_at_a_line_inside_the_budget(self):
        # Positive control: the cut only happens because the input is over budget.
        big = "\n".join(f"- rule number {i} of the oversize digest -> context_load.py more \"Rule {i}\"" for i in range(400))
        self.assertGreater(len(big), MAX_CHARS)
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(tmp, digest=big)
            out = _run(root, {"source": "startup"})
        self.assertLessEqual(len(out), MAX_CHARS + 100)
        self.assertLessEqual(len(out.encode("utf-8")), MAX_BYTES + 100)
        body = out.split("<workflow-digest>\n", 1)[1].split("\n</workflow-digest>", 1)[0]
        self.assertTrue(body.startswith("- rule number 0 "))
        self.assertTrue(body.rstrip().endswith('"'), "cut mid-line")
        self.assertLess(body.count("\n") + 1, 400)

    def test_non_interactive_env_is_silent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(tmp)
            env = os.environ.copy()
            env["CLAUDE_NON_INTERACTIVE"] = "1"
            env["CLAUDE_PROJECT_DIR"] = root
            r = subprocess.run(
                [sys.executable, "-I", "-S", _sss.hook_path(root, "inject-workflow-digest.py")],
                input="{}", capture_output=True, text=True, env=env, cwd=root, timeout=60)
        self.assertEqual(r.returncode, 0)
        self.assertEqual(r.stdout.strip(), "")


if __name__ == "__main__":
    unittest.main()
