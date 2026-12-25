#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A quiet live shell (no `out`) stays live up to STALE_S; the shadow script follows the module value.

Run with: python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_run_registry_noout.py
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)
from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _run_registry as reg  # noqa: E402

SCRIPT = os.path.join(REPO_ROOT, ".laiath", "scripts", "run_registry_shadow.py")
# HOOK-CHANGE-TRIAGE 2026-12-10 noout tests: new file, DECLARED names the cases; failure was "none (new coverage)"; verdict: ADDED
DECLARED = {"constant", "quiet_shell_stays_live", "sub_owned_adopted_quiet_shell", "shadow_constants"}
SID = "sess-noout"
OWN = "a3333333333333333"
T = 1000


class NoOutTests(unittest.TestCase):
    def setUp(self):
        d = os.path.join(REPO_ROOT, ".laiath", "tmp", "run")
        os.makedirs(d, exist_ok=True)
        self.root = tempfile.mkdtemp(prefix="i28noout-", dir=d)
        self.addCleanup(shutil.rmtree, self.root, True)
        self.addCleanup(setattr, reg, "ADOPT", reg.ADOPT)
        reg.ADOPT = True

    def put(self, rows):
        for r in rows:
            self.assertTrue(reg.append(self.root, SID, dict({"v": 1}, **r)))

    def live(self, now):
        return sorted(reg.main_live(self.root, SID, now=now))

    def test_declared_names(self):
        self.assertEqual({n[len("test_noout_"):] for n in dir(NoOutTests) if n.startswith("test_noout_")}, DECLARED)

    def test_noout_constant(self):
        # HOOK-CHANGE-TRIAGE 2026-12-10 NO_OUT_S equals STALE_S; failure was "none (new coverage)"; verdict: ADDED
        self.assertEqual((reg.NO_OUT_S, reg.STALE_S), (86400, 86400))

    def test_noout_quiet_shell_stays_live(self):
        self.put([{"ts": T, "ev": "launch", "kind": "shell", "id": "bq1", "owner": None}])
        # HOOK-CHANGE-TRIAGE 2026-12-10 quiet shell live past 7200 until STALE_S; failure was "none (new coverage)"; verdict: ADDED
        self.assertEqual(self.live(T + 7201), ["bq1"])
        self.assertEqual(self.live(T + 86399), ["bq1"])
        self.assertEqual(self.live(T + 86400), ["bq1"])
        self.assertEqual(self.live(T + 86401), [])

    def test_noout_sub_owned_adopted_quiet_shell(self):
        self.put([{"ts": T - 20, "ev": "launch", "kind": "agent", "id": OWN, "owner": None},
                  {"ts": T, "ev": "launch", "kind": "shell", "id": "bq2", "owner": OWN},
                  {"ts": T + 10, "ev": "stop", "kind": "agent", "id": OWN, "owner": None}])
        # HOOK-CHANGE-TRIAGE 2026-12-10 adopted quiet shell honours the new bound; failure was "none (new coverage)"; verdict: ADDED
        self.assertEqual(self.live(T + 7201), ["bq2"])
        self.assertEqual(self.live(T + 86400), ["bq2"])
        self.assertEqual(self.live(T + 86401), [])

    def test_noout_shadow_constants(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("run_registry_shadow_noout", SCRIPT)
        M = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(M)
        text = open(SCRIPT, encoding="utf-8").read()
        # HOOK-CHANGE-TRIAGE 2026-12-10 shadow SENS gained 43200 and 86400 and BASE_NO_OUT follows the module; failure was "none (new coverage)"; verdict: ADDED
        self.assertIn(43200, M.SENS)
        self.assertIn(86400, M.SENS)
        self.assertNotIn("BASE_NO_OUT = 7200", text)
        self.assertIn("BASE_NO_OUT = reg.NO_OUT_S", text)


if __name__ == "__main__":
    unittest.main()
