#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`decide.py` default root from a linked worktree that holds no harness state resolves to the primary."""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)
from common import paths  # noqa: E402


def _load_decide():
    spec = importlib.util.spec_from_file_location("decide_state_root_under_test", os.path.join(SCRIPTS, "decide.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestStateRoot(unittest.TestCase):
    def setUp(self):
        base = os.path.join(os.path.dirname(os.path.dirname(SCRIPTS)), ".laiath", "tmp", "run")
        os.makedirs(base, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(self.tmp.cleanup)
        self.primary = os.path.join(self.tmp.name, "primary")
        self.wt = os.path.join(self.tmp.name, "wt")
        os.makedirs(os.path.join(self.primary, ".laiath", ".sessions"))
        os.makedirs(os.path.join(self.primary, ".git", "worktrees", "w"))
        os.makedirs(os.path.join(self.wt, ".laiath"))
        with open(os.path.join(self.wt, ".git"), "w", encoding="utf-8") as fh:
            fh.write("gitdir: " + os.path.join(self.primary, ".git", "worktrees", "w") + "\n")

    def test_worktree_resolves_to_primary(self):
        self.assertEqual(os.path.realpath(str(paths.harness_state_root(self.wt))), os.path.realpath(self.primary))

    def test_worktree_with_own_state_keeps_itself(self):  # negative control
        os.makedirs(os.path.join(self.wt, ".laiath", ".entries"))
        self.assertEqual(str(paths.harness_state_root(self.wt)), self.wt)

    def test_worktree_with_only_option_pipeline_resolves_to_primary(self):
        # hooks create `.option-pipeline` in every worktree; it must not count as a session-binding marker
        os.makedirs(os.path.join(self.wt, ".laiath", ".option-pipeline"))
        self.assertEqual(os.path.realpath(str(paths.harness_state_root(self.wt))), os.path.realpath(self.primary))
        d = _load_decide()
        d.PROJECT_ROOT = self.wt
        old = os.environ.pop("CLAUDE_PROJECT_DIR", None)
        try:
            lib = type("L", (), {"pipeline_root": staticmethod(lambda r: os.path.join(r, ".laiath", ".option-pipeline"))})
            got = d.get_root(lib, None)
        finally:
            if old is not None:
                os.environ["CLAUDE_PROJECT_DIR"] = old
        self.assertEqual(os.path.realpath(got), os.path.realpath(os.path.join(self.primary, ".laiath", ".option-pipeline")))

    def test_decide_fallback_ends_in_primary_pipeline(self):
        d = _load_decide()
        d.PROJECT_ROOT = self.wt
        old = os.environ.pop("CLAUDE_PROJECT_DIR", None)
        try:
            lib = type("L", (), {"pipeline_root": staticmethod(lambda r: os.path.join(r, ".laiath", ".option-pipeline"))})
            got = d.get_root(lib, None)
        finally:
            if old is not None:
                os.environ["CLAUDE_PROJECT_DIR"] = old
        self.assertEqual(os.path.realpath(got), os.path.realpath(os.path.join(self.primary, ".laiath", ".option-pipeline")))


if __name__ == "__main__":
    unittest.main()
