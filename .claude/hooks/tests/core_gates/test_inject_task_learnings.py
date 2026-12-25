#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for `inject-task-learnings.py`: SessionStart startup/resume/compact."""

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

TASK_REL = ".laiath/tasks/demo"
MAX_CHARS, MAX_BYTES = 8500, 9500


def _run(hook: str, payload: dict, proj: str, extra_env: dict | None = None):
    env = {k: v for k, v in os.environ.items() if k != "LAIATH_HEADLESS_GOAL"}
    env["CLAUDE_PROJECT_DIR"] = proj
    env.update(extra_env or {})
    return subprocess.run([sys.executable, "-I", "-S", os.path.join(HOOKS_DIR, hook)],
                          input=json.dumps(payload), capture_output=True, text=True,
                          encoding="utf-8", env=env, timeout=20)


def _project(tmp: str, pointer: bool = True, learnings: str | None = "- [pitfall] x | f | e | open\n"):
    os.makedirs(os.path.join(tmp, ".laiath", "tasks", "demo"))
    if pointer:
        with open(os.path.join(tmp, ".laiath", ".current-task"), "w", encoding="utf-8") as fh:
            fh.write(TASK_REL + "\n")
    if learnings is not None:
        with open(os.path.join(tmp, TASK_REL, "learnings.md"), "w", encoding="utf-8") as fh:
            fh.write(learnings)


class InjectTaskLearningsTest(unittest.TestCase):
    HOOK = "inject-task-learnings.py"

    def test_present_emits_under_cap_for_each_source(self):
        for source in ("startup", "resume", "compact"):
            with tempfile.TemporaryDirectory() as tmp:
                _project(tmp)
                r = _run(self.HOOK, {"source": source}, tmp)
                self.assertEqual(r.returncode, 0, r.stderr)
                out = json.loads(r.stdout)["hookSpecificOutput"]
                self.assertEqual(out["hookEventName"], "SessionStart")
                ctx = out["additionalContext"]
                self.assertIn("[pitfall] x", ctx)
                self.assertIn(TASK_REL + "/learnings.md", ctx)
                self.assertLessEqual(len(ctx), MAX_CHARS)

    def test_absent_file_silent(self):
        for source in ("startup", "resume", "compact"):
            with tempfile.TemporaryDirectory() as tmp:
                _project(tmp, learnings=None)
                r = _run(self.HOOK, {"source": source}, tmp)
                self.assertEqual((r.returncode, r.stdout), (0, ""))

    def test_no_task_silent(self):
        for source in ("startup", "resume", "compact"):
            with tempfile.TemporaryDirectory() as tmp:
                _project(tmp, pointer=False)
                r = _run(self.HOOK, {"source": source}, tmp)
                self.assertEqual((r.returncode, r.stdout), (0, ""))

    def test_oversize_truncated_with_pointer(self):
        body = "".join(f"- [policy] e{i} | finding é {'x' * 60} | ev | open\n" for i in range(400))
        for source in ("startup", "resume", "compact"):
            with tempfile.TemporaryDirectory() as tmp:
                _project(tmp, learnings=body)
                r = _run(self.HOOK, {"source": source}, tmp)
                self.assertEqual(r.returncode, 0, r.stderr)
                ctx = json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]
                self.assertLessEqual(len(ctx), MAX_CHARS)
                self.assertLessEqual(len(ctx.encode("utf-8")), MAX_BYTES)
                self.assertIn("truncated: read `" + TASK_REL + "/learnings.md` in full", ctx)

    def test_multibyte_oversize_respects_byte_cap(self):
        body = "".join("- [fix] " + "é" * 90 + "\n" for _ in range(200))
        with tempfile.TemporaryDirectory() as tmp:
            _project(tmp, learnings=body)
            r = _run(self.HOOK, {"source": "resume"}, tmp)
            ctx = json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]
            self.assertLessEqual(len(ctx.encode("utf-8")), MAX_BYTES)
            self.assertLessEqual(len(ctx), MAX_CHARS)

    def test_read_error_silent(self):
        with tempfile.TemporaryDirectory() as tmp:
            _project(tmp, learnings=None)
            # a directory named learnings.md and an undecodable file both fail open
            os.makedirs(os.path.join(tmp, TASK_REL, "learnings.md"))
            r = _run(self.HOOK, {"source": "resume"}, tmp)
            self.assertEqual((r.returncode, r.stdout), (0, ""))
        with tempfile.TemporaryDirectory() as tmp:
            _project(tmp, learnings=None)
            with open(os.path.join(tmp, TASK_REL, "learnings.md"), "wb") as fh:
                fh.write(b"\xff\xfe\x00bad")
            r = _run(self.HOOK, {"source": "resume"}, tmp)
            self.assertEqual((r.returncode, r.stdout), (0, ""))

    def test_malformed_stdin_does_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            _project(tmp, pointer=False)
            env = dict(os.environ, CLAUDE_PROJECT_DIR=tmp)
            r = subprocess.run([sys.executable, "-I", "-S", os.path.join(HOOKS_DIR, self.HOOK)],
                               input="not json", capture_output=True, text=True, env=env, timeout=20)
            self.assertEqual((r.returncode, r.stdout), (0, ""))

    def test_sidechain_silent(self):
        with tempfile.TemporaryDirectory() as tmp:
            _project(tmp)
            r = _run(self.HOOK, {"source": "compact", "agent_id": "abc123"}, tmp)
            self.assertEqual((r.returncode, r.stdout), (0, ""))

    def test_startup_race_session_start_unlinks_pointer(self):
        """session-start.py (first in the startup block) deletes the pointer on startup,
        so a startup run of this hook after it is silent; headless keeps the pointer."""
        with tempfile.TemporaryDirectory() as tmp:
            _project(tmp)
            _run("session-start.py", {"source": "startup"}, tmp)
            self.assertFalse(os.path.exists(os.path.join(tmp, ".laiath", ".current-task")))
            r = _run(self.HOOK, {"source": "startup"}, tmp)
            self.assertEqual((r.returncode, r.stdout), (0, ""))
        with tempfile.TemporaryDirectory() as tmp:
            _project(tmp)
            _run("session-start.py", {"source": "startup"}, tmp, {"LAIATH_HEADLESS_GOAL": "1"})
            r = _run(self.HOOK, {"source": "startup"}, tmp, {"LAIATH_HEADLESS_GOAL": "1"})
            self.assertIn("[pitfall] x", json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"])


if __name__ == "__main__":
    unittest.main()
