#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`run_tests.py --file <f> --test <Class>::<test>` / `--k <expr>`: one test of one file.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file meta/test_runner_one_test.py

Stdlib only; a temp test file and a fake MANIFEST stand in for a real test file. Each case starts one bounded
child process (the temp file, or one `run_tests.py` invocation that exits at argument parsing).
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import shutil
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
RUNNER = os.path.join(TESTS_DIR, "run_tests.py")

spec = importlib.util.spec_from_file_location("run_tests_one_test_probe", RUNNER)
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)

SAMPLE = '''import unittest


class A(unittest.TestCase):
    def test_one(self):
        print("RAN-ONE")

    def test_two(self):
        print("RAN-TWO")
        with self.subTest(i=1):
            pass


if __name__ == "__main__":
    unittest.main()
'''


class OneTestSelection(unittest.TestCase):

    def _run(self, sel):
        d = rt.laiath_tmp.mkdtemp("onetest-")
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        if True:
            with open(os.path.join(d, "test_sample.py"), "w", encoding="utf-8") as f:
                f.write(SAMPLE)
            with mock.patch.object(rt, "HERE", d), \
                    mock.patch.object(rt, "MANIFEST", {"test_sample.py": {"est_s": 1, "covers": ()}}), \
                    mock.patch.object(rt, "_TEST_SEL", sel):
                return rt.run_one("test_sample.py", 60)

    def test_node_selection_runs_one_test(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: run_tests.py gained --test/--k; failure was "none (new coverage)"; verdict: ADDED; evidence: no old assertion changed; action: test added.
        r = self._run({"nodes": [["A", "test_two"]], "k": None})
        self.assertTrue(r["ok"], r["output"])
        self.assertEqual(r["count"], 1)
        self.assertIn("RAN-TWO", r["output"])
        self.assertNotIn("RAN-ONE", r["output"])
        both = self._run(None)                                # control: no selection runs both tests
        self.assertEqual(both["count"], 2)
        self.assertIn("RAN-ONE", both["output"])
        k = self._run({"nodes": [], "k": "test_one"})
        self.assertTrue(k["ok"], k["output"])
        self.assertNotIn("RAN-TWO", k["output"])

    def test_node_with_a_leading_file_part(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: same change as the mark above (--test/--k); failure was "none (new coverage)"; verdict: ADDED; evidence: no old assertion changed; action: test added.
        self.assertEqual(rt._node_parts("x/test_sample.py::A::test_one"), ["A", "test_one"])
        self.assertEqual(rt._node_parts("A::test_one"), ["A", "test_one"])

    def test_unknown_node_fails(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: same change as the mark above (--test/--k); failure was "none (new coverage)"; verdict: ADDED; evidence: no old assertion changed; action: test added.
        self.assertFalse(self._run({"nodes": [["A", "test_missing"]], "k": None})["ok"])
        self.assertFalse(self._run({"nodes": [], "k": "no_such_test"})["ok"])

    def _cli(self, *argv):
        return subprocess.run([sys.executable, RUNNER, *argv], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=120)

    def test_test_without_one_file_is_refused(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: same change as the mark above (--test/--k); failure was "none (new coverage)"; verdict: ADDED; evidence: no old assertion changed; action: test added.
        p = self._cli("--test", "A::test_one")
        self.assertEqual(p.returncode, 2)
        self.assertIn("exactly one --file", p.stderr)
        p = self._cli("--file", "meta/test_runner_one_test.py", "--file", "meta/test_tmp_root.py", "--test", "A::t")
        self.assertEqual(p.returncode, 2)
        p = self._cli("--file", "meta/test_runner_one_test.py", "--changed", "--test", "A::t")
        self.assertEqual(p.returncode, 2)
        self.assertIn("cannot be combined", p.stderr)


if __name__ == "__main__":
    unittest.main()
