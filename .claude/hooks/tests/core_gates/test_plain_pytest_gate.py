#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
plain-pytest-gate.py: plain pytest of the hook tests bypasses the per-file runner, so the Bash call is denied with a
ready-to-run run_tests.py replacement; pytest on other trees and run_tests.py itself pass; any doubt passes.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_plain_pytest_gate.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

HOOK_FILE = "plain-pytest-gate.py"
ROOT = os.path.dirname(os.path.dirname(HOOKS_DIR))
RT = ".claude/hooks/tests/run_tests.py"
F = "core_gates/test_bash_background_guard.py"


def _run(command, cwd=ROOT, tool_name="Bash", raw=None):
    payload = {"hook_event_name": "PreToolUse", "session_id": "plain-pytest-test", "tool_name": tool_name,
               "cwd": cwd, "tool_input": {"command": command}}
    r = subprocess.run([sys.executable, "-I", "-S", os.path.join(HOOKS_DIR, HOOK_FILE)],
                       input=(raw if raw is not None else json.dumps(payload)).encode(),
                       capture_output=True, timeout=30,
                       env={**os.environ, "LAIATH_HOOK_ERROR_LOG": os.devnull, "CLAUDE_PROJECT_DIR": ""})
    return r.returncode, r.stdout.decode()


def _next(command, cwd=ROOT):
    """The NEXT line of the denial, or None when the call passes."""
    rc, out = _run(command, cwd)
    if rc != 0 or not out.strip():
        return None
    reason = json.loads(out)["hookSpecificOutput"]["permissionDecisionReason"]
    return next(ln for ln in reason.splitlines() if ln.startswith("NEXT:"))


class Allowed(unittest.TestCase):
    def test_passes(self):
        for cmd in ("pytest laiath/x", "pytest .laiath/scripts/tests", "pytest workloads/a/test_b.py",
                    "python3 -m pytest .laiath/scripts/tests/test_x.py -q",
                    "python3 " + RT + " --pytest", "python3 " + RT + " --file " + F,
                    "echo 'pytest .claude/hooks/tests'", "ls .claude/hooks/tests", "git status"):
            with self.subTest(cmd=cmd):
                self.assertIsNone(_next(cmd))

    def test_bare_pytest_outside_the_hook_tree_passes(self):
        self.assertIsNone(_next("pytest", cwd=os.path.join(ROOT, "laiath")))

    def test_fail_open(self):
        for raw in ("", "not json", json.dumps({"tool_name": "Bash"}), json.dumps({"tool_name": "Read"})):
            with self.subTest(raw=raw):
                rc, out = _run("", raw=raw)
                self.assertEqual(rc, 0)
                self.assertNotIn("permissionDecision", out)      # a bad payload may print the HOOK-ERROR signal, never a deny
        self.assertIsNone(_next("pytest 'unterminated .claude/hooks/tests"))


class DeniedWithExactCommand(unittest.TestCase):
    def test_whole_dir(self):
        self.assertTrue(_next("pytest .claude/hooks/tests").endswith(": python3 " + RT))

    def test_bare_pytest_at_root_and_in_tests_dir(self):
        self.assertTrue(_next("pytest").endswith(": python3 " + RT))
        self.assertTrue(_next("pytest", cwd=os.path.join(HOOKS_DIR, "tests")).endswith(": python3 run_tests.py"))

    def test_one_file(self):
        self.assertTrue(_next("pytest .claude/hooks/tests/" + F).endswith(": python3 %s --file %s" % (RT, F)))

    def test_file_node(self):
        n = _next("python3 -m pytest .claude/hooks/tests/%s::DeniedDetachedJobs::test_x" % F)
        self.assertTrue(n.endswith(": python3 %s --file %s --test DeniedDetachedJobs::test_x" % (RT, F)))

    def test_k_expression(self):
        n = _next("pytest .claude/hooks/tests/%s -k detach" % F)
        self.assertTrue(n.endswith(": python3 %s --file %s --k detach" % (RT, F)))

    def test_folder(self):
        self.assertTrue(_next("pytest .claude/hooks/tests/core_gates").endswith(": python3 %s --file core_gates" % RT))

    def test_mixed_paths_print_two_commands(self):
        n = _next("pytest .claude/hooks/tests/%s laiath/y -x" % F)
        self.assertIn(": python3 %s --file %s ; python3 -m pytest laiath/y -x" % (RT, F), n)

    def test_cd_chain_env_and_venv_python(self):
        n = _next("cd .claude/hooks/tests && FOO=1 .venv/bin/python -m pytest " + F)
        self.assertTrue(n.endswith(": cd .claude/hooks/tests && FOO=1 .venv/bin/python run_tests.py --file " + F))

    def test_dropped_flags_workers_and_timeout(self):
        n = _next("pytest -x -q --tb=short -p no:cacheprovider -n 4 --timeout=30 .claude/hooks/tests/" + F)
        self.assertIn("--file %s -j 4 --timeout 30" % F, n)
        self.assertIn("dropped, run_tests.py has no equivalent: -x, -q, --tb short, -p no:cacheprovider", n)

    def test_unknown_path_says_so_and_prints_list(self):
        n = _next("pytest .claude/hooks/tests/nope.py")
        self.assertIn("--file nope.py", n)
        # the manifest is read from run_tests.py's source; the hook snapshot may not carry that file
        if os.path.exists(os.path.join(ROOT, RT)):
            self.assertIn("nope.py is not in the run_tests.py MANIFEST", n)
            self.assertIn("%s --list --file nope.py" % RT, n)
            self.assertNotIn("MANIFEST", _next("pytest .claude/hooks/tests/" + F))   # positive control: a listed file has no note


if __name__ == "__main__":
    unittest.main()
