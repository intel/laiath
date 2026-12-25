#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Whole-class sweeps over `.claude/hooks` and `.laiath/scripts` (S2 review round 1, fix pass 1):

* R1-B-1 class: no regular expression literal backtracks super-linearly on a long hostile line (whitespace runs, newline
  runs, token runs). `_regex_sweep` times every literal in a child process; the planted-pattern test proves the sweep sees
  a quadratic pattern, so "0 slow" is not vacuous.
* R1-B-3 class: no loop over JSONL lines parses with a `json.loads` whose handler leaves out RecursionError.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_sweeps.py -v
"""
from __future__ import annotations

import ast
import glob
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (TESTS_DIR, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402
import _json_lint  # noqa: E402
import _regex_sweep  # noqa: E402

SCRIPTS = os.path.join(REPO_ROOT, ".laiath", "scripts")
DIRS = [HOOKS_DIR, SCRIPTS]
# The sweeps gate the files this feature owns, never other teams' hooks and scripts on the shared tree.
OWNED = {"_handback.py", "_hook_errors.py", "_safe_io.py", "claim_funnel.py", "gen_claim_text.py"}


def owned(name):
    return "claim" in name or name in OWNED


class TestRegexSweep(unittest.TestCase):
    def test_no_regex_literal_backtracks_on_a_hostile_line(self):
        lits, _skipped = _regex_sweep.literals(DIRS, only=owned)
        self.assertGreater(len(lits), 30)        # the sweep really reads the owned files
        slow = _regex_sweep.sweep(lits)
        self.assertEqual(slow, {}, "super-linear regex literals (id: seconds, None = killed)")

    def test_the_sweep_sees_a_planted_quadratic_pattern(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "planted.py"), "w", encoding="utf-8") as f:
                f.write("import re\nBAD = re.compile(r'^\\s*[-*]?\\s*y', re.M)\nOK = re.compile(r'^[^\\S\\n]*y', re.M)\n")
            lits, _ = _regex_sweep.literals([d])
            self.assertEqual(len(lits), 2)
            slow = _regex_sweep.sweep(lits)
            self.assertEqual(len(slow), 1)
            self.assertIn("planted.py", next(iter(slow)))


class TestJsonLines(unittest.TestCase):
    def test_every_jsonl_loop_catches_recursion_error(self):
        self.assertEqual(_json_lint.offenders(DIRS, only=owned), [])

    def test_the_lint_sees_a_planted_reader(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "r.py"), "w", encoding="utf-8") as f:
                f.write("import json\ndef f(lines):\n    for ln in lines:\n        try:\n            json.loads(ln)\n"
                        "        except ValueError:\n            continue\n"
                        "def g(lines):\n    for ln in lines:\n        try:\n            json.loads(ln)\n"
                        "        except (ValueError, RecursionError):\n            continue\n")
            off = _json_lint.offenders([d])
            self.assertEqual(len(off), 1)
            self.assertEqual(off[0][1], 5)


CLAIM_MODULES = ("_claim_record.py", "_claim_render.py", "_claim_ledger.py", "_claim_fold.py", "_claim_gate.py", "_claim_schema.py",
                 "_handback.py", "_safe_io.py")


def unreferenced_private():
    """[(module, name)] of the private (`_name`) functions and methods of the claim modules that no Name or Attribute in the hooks
    or the laiath scripts refers to (R1-C-4: dead code keeps mutants alive and tests nothing)."""
    used = set()
    for d in DIRS:
        for path in glob.glob(os.path.join(d, "*.py")):
            with open(path, encoding="utf-8") as f:
                for n in ast.walk(ast.parse(f.read())):
                    if isinstance(n, ast.Name):
                        used.add(n.id)
                    elif isinstance(n, ast.Attribute):
                        used.add(n.attr)
                    elif isinstance(n, ast.Constant) and isinstance(n.value, str):
                        used.add(n.value)
    out = []
    for mod in CLAIM_MODULES:
        with open(os.path.join(HOOKS_DIR, mod), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("_") and not n.name.startswith("__") \
                    and n.name not in used:
                out.append((mod, n.name))
    return out


class TestDeadCode(unittest.TestCase):
    def test_no_private_function_of_the_claim_modules_is_unreferenced(self):
        self.assertEqual(unreferenced_private(), [])


if __name__ == "__main__":
    unittest.main()
