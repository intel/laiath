#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
settings.json carries the worktree claudeMdExcludes globs and no worktree-memory-gate hook.

Run with:
    python3 .claude/hooks/tests/core_gates/test_worktree_claudemd_excludes.py -v
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_worktree_claudemd_excludes.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = os.path.join(HERE, "..", "..", "..", "settings.json")

GLOBS = [
    "**/.laiath/tmp/worktrees/**/CLAUDE.md",
    "**/.laiath/tmp/worktrees/**/AGENTS.md",
    "**/.laiath/tmp/worktrees/**/.claude/rules/**",
]


class WorktreeClaudeMdExcludes(unittest.TestCase):
    def setUp(self):
        with open(SETTINGS, encoding="utf-8") as f:
            self.settings = json.load(f)

    def test_excludes_present(self):
        ex = self.settings.get("claudeMdExcludes")
        self.assertIsInstance(ex, list)
        for g in GLOBS:
            self.assertIn(g, ex)

    def test_gate_not_registered(self):
        pre = self.settings.get("hooks", {}).get("PreToolUse", [])
        cmds = [json.dumps(h) for grp in pre for h in grp.get("hooks", [])]
        self.assertTrue(cmds)
        for c in cmds:
            self.assertNotIn("worktree-memory-gate", c)


if __name__ == "__main__":
    unittest.main()
