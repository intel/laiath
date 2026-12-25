#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Subprocess test: the platform profile row of the stage table `.laiath/stage-io.json` as `stage_io.py order --brief`
prints it. The user's platform confirmation step names the question kind (authorization) and the record that must
exist before the question is asked (a `decide.py record` call with the escalation flags).

Run with:
    python3 .claude/hooks/tests/run_tests.py --file laiath_scripts/test_stage_io_confirmation_hint.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402,F401  (snapshot import keeps the manifest reachability rule)

REPO_ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
STAGE_IO = os.path.join(REPO_ROOT, ".laiath", "scripts", "stage_io.py")


class ConfirmationHint(unittest.TestCase):
    def test_the_platform_confirmation_step_names_the_question_kind_and_the_record(self):
        p = subprocess.run([sys.executable, STAGE_IO, "order", "--brief"], capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr)
        s1 = [ln for ln in p.stdout.splitlines() if ln.startswith("S1 ")][0]
        self.assertIn("USER's step", s1)
        self.assertIn("authorization", s1)
        self.assertIn("decide.py record", s1)
        self.assertIn("--escalate", s1)
        self.assertIn("--user-only-reason authorization", s1)


if __name__ == "__main__":
    unittest.main()
