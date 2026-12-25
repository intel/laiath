#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
bg-idle-notice.py: a background shell alive and silent for N minutes gets one advisory line; every other case is silent.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file test_bg_idle_notice.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "bg-idle-notice.py")
SID = "bg-idle-test"
MIN = 60


def _scratch_root():
    d = os.path.join(os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd(), ".laiath", "tmp", "run")
    os.makedirs(d, exist_ok=True)
    return d


class IdleNotice(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp(dir=_scratch_root())
        self.addCleanup(shutil.rmtree, self.base, ignore_errors=True)
        self.runs = os.path.join(self.base, ".laiath", ".option-pipeline", "runs")
        os.makedirs(self.runs)
        self.now = time.time()

    def shell(self, rid="b1abc", age_min=20, out_age_min=20, content="line\n", owner=None):
        out = os.path.join(self.base, rid + ".output")
        with open(out, "w", encoding="utf-8") as f:
            f.write(content)
        t = self.now - out_age_min * MIN
        os.utime(out, (t, t))
        row = {"v": 1, "ts": round(self.now - age_min * MIN, 3), "ev": "launch", "kind": "shell", "id": rid, "owner": owner,
               "out": out, "via": "launch"}
        path = os.path.join(self.runs, SID + (".sub" if owner else "") + ".jsonl")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return out

    def run_hook(self, env_min=None, agent_id=None):
        payload = {"hook_event_name": "PostToolUse", "session_id": SID, "tool_name": "Read", "cwd": self.base}
        if agent_id:
            payload["agent_id"] = agent_id
        env = {**os.environ, "LAIATH_HOOK_ERROR_LOG": os.devnull, "CLAUDE_PROJECT_DIR": self.base}
        if env_min is not None:
            env["LAIATH_BG_IDLE_MIN"] = env_min
        r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(payload).encode(), capture_output=True, timeout=30,
                           env=env)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        out = r.stdout.decode().strip()
        return json.loads(out)["hookSpecificOutput"]["additionalContext"] if out else ""

    def state_path(self):
        return os.path.join(self.runs, SID + ".idle.json")

    def age_state(self, seconds):
        t = time.time() - seconds
        os.utime(self.state_path(), (t, t))

    def test_idle_shell_is_announced(self):
        self.shell(content="hello")
        text = self.run_hook()
        self.assertEqual(len(text.splitlines()), 1)
        for needle in ("b1abc", "alive 20m", "no output for 20m", "size 5 B", "never a blanket kill"):
            self.assertIn(needle, text)
        self.assertLess(len(text), 600)

    def test_recent_output_is_silent(self):
        self.shell(out_age_min=1)
        self.assertEqual(self.run_hook(), "")

    def test_young_shell_is_silent(self):
        self.shell(age_min=5, out_age_min=5)
        self.assertEqual(self.run_hook(), "")

    def test_exited_shell_is_silent(self):
        self.shell(content="done\n[exited with code 0]\n")
        self.assertEqual(self.run_hook(), "")

    def test_no_repeat_until_threshold_passes_again(self):
        self.shell()
        self.assertNotEqual(self.run_hook(), "")
        self.age_state(120)
        self.assertEqual(self.run_hook(), "")           # announced less than N minutes ago
        with open(self.state_path(), encoding="utf-8") as f:
            st = json.load(f)
        st["b1abc"] -= 16 * MIN                          # the earlier notice is now N+ minutes old
        with open(self.state_path(), "w", encoding="utf-8") as f:
            json.dump(st, f)
        self.age_state(120)
        self.assertIn("b1abc", self.run_hook())

    def test_other_owner_is_silent(self):
        self.shell(owner="agent-other")
        self.assertEqual(self.run_hook(), "")
        self.assertEqual(self.run_hook(agent_id="agent-mine"), "")

    def test_kill_switch_and_bad_values(self):
        self.shell()
        self.assertEqual(self.run_hook(env_min="0"), "")
        self.assertEqual(self.run_hook(env_min="abc"), "")
        self.assertFalse(os.path.exists(self.state_path()))

    def test_corrupt_registry_is_silent(self):
        with open(os.path.join(self.runs, SID + ".jsonl"), "w", encoding="utf-8") as f:
            f.write("{not json\n\x00\n")
        self.assertEqual(self.run_hook(), "")

    def test_corrupt_state_is_silent(self):
        self.shell()
        with open(self.state_path(), "w", encoding="utf-8") as f:
            f.write("{broken")
        self.age_state(120)
        self.assertEqual(self.run_hook(), "")

    def test_throttle_within_60_seconds(self):
        self.shell()
        with open(self.state_path(), "w", encoding="utf-8") as f:
            f.write("{}")
        self.assertEqual(self.run_hook(), "")


if __name__ == "__main__":
    unittest.main()
