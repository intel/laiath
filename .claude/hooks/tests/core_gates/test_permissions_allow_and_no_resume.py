#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Tracked permissions.allow (G03) is minimal, and no repo mechanism resumes after a gateway-limit stop (50l).

Run with:
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_permissions_allow_and_no_resume.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import REPO_ROOT  # noqa

# entry -> audit rows that motivate it
ALLOW = {"Bash(python .laiath/scripts/validation_status.py run:*)": "audit WS12-09, WS5-11"}
SHAPE = re.compile(r"^Bash\(python \.laiath/scripts/[a-z_]+\.py [a-z-]+:\*\)$")
BARRED = ("rm", "kill", "curl", "ssh", "git push")


def _settings():
    with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
        return json.load(f)


def _commands(node):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "command" and isinstance(v, str):
                yield v
            if k == "args" and isinstance(v, list):
                for a in v:
                    if isinstance(a, str):
                        yield a
            yield from _commands(v)
    elif isinstance(node, list):
        for v in node:
            yield from _commands(v)


class PermissionsAllow(unittest.TestCase):
    def test_allow_equals_table(self):
        perms = _settings()["permissions"]
        self.assertEqual(set(perms), {"allow"})
        self.assertEqual(perms["allow"], list(ALLOW))

    def test_shape_and_bars(self):
        for e in _settings()["permissions"]["allow"]:
            self.assertRegex(e, SHAPE)
            self.assertNotEqual(e, "Bash(*)")
            for bad in BARRED:
                self.assertIsNone(re.search(r"\b" + re.escape(bad) + r"\b", e), (e, bad))

    def test_positive_control(self):
        self.assertIsNone(SHAPE.match("Bash(*)"))
        self.assertIsNone(SHAPE.match("Bash(rm -rf:*)"))


class NoResume(unittest.TestCase):
    def test_no_stopfailure_or_resume_hook(self):
        hooks = _settings()["hooks"]
        self.assertNotIn("StopFailure", hooks)
        for c in _commands(hooks):
            self.assertNotIn("resume", c.lower(), c)

    def test_doc_sentence_once(self):
        p = os.path.join(REPO_ROOT, ".claude", "rules", "hooks-governance.md")
        with open(p, encoding="utf-8") as f:
            self.assertEqual(f.read().count("gateway-limit"), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
