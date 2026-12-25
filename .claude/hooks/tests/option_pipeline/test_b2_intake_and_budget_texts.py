#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""I-12 (intake failure text names --gguf) and I-11 (decide.py bookkeeping stays callable over the plan read budget).

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_b2_intake_and_budget_texts.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT as ROOT  # noqa: E402  (snapshot of .claude/hooks/)

INTAKE = os.path.join(ROOT, ".laiath", "scripts", "model_intake.py")
BUDGET = os.path.join(HOOKS_DIR, "plan-explore-budget.py")


class IntakeText(unittest.TestCase):
    def test_hf_source_without_converter_names_gguf_and_the_authorization(self):
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run([sys.executable, "-I", INTAKE, "https://huggingface.co/org/model", "--task-dir", d],
                               capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
        self.assertEqual(p.returncode, 3)
        self.assertIn("INTAKE-FAIL", p.stderr)
        self.assertIn("--gguf <local .gguf file>", p.stderr)
        self.assertIn("authorization", p.stderr)


class BudgetExempt(unittest.TestCase):
    def test_decide_record_is_exempt_but_other_decide_commands_are_not(self):
        sys.path.insert(0, HOOKS_DIR)
        import importlib.util
        spec = importlib.util.spec_from_file_location("peb", BUDGET)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        ok = ["python3 .laiath/scripts/decide.py record --id d-x --subject s",
              "python3 .laiath/scripts/decide.py list 2>&1 | head -20"]
        no = ["python3 .laiath/scripts/decide.py nuke", "python3 .laiath/scripts/decide.py record x; cat secrets"]
        for c in ok:
            self.assertTrue(m.EXEMPT_BASH_RE.fullmatch(c), c)
        for c in no:
            self.assertFalse(m.EXEMPT_BASH_RE.fullmatch(c), c)


if __name__ == "__main__":
    unittest.main()
