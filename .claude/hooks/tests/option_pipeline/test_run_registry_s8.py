#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""S8: `bound_wait_state` judges a wait-form line against run-registry rows (unbound agents, shells) as well as the ledger.

Pure in-process cases on temp registry files. Run with:
python3 .claude/hooks/tests/run_tests.py --file .claude/hooks/tests/option_pipeline/test_run_registry_s8.py
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)
from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _option_pipeline as OP  # noqa: E402
import _run_registry as RR  # noqa: E402

DECLARED = {"h_unbound_live_agent_live", "h_stopped_agent_dead", "h_shell_live_by_silence", "h_registry_absent_same_as_head"}
SID = "sess-rr-s8"
AG, SH = "a0123456789abcdef", "bx9a1b2c3"


class S8Tests(unittest.TestCase):
    def setUp(self):
        d = os.path.join(REPO_ROOT, ".laiath", "tmp", "run")
        os.makedirs(d, exist_ok=True)
        self.root = tempfile.mkdtemp(prefix="p18s8-", dir=d)
        self.addCleanup(shutil.rmtree, self.root, True)

    def row(self, ev, kind, rid, age=5, **kw):
        r = {"v": 1, "ts": time.time() - age, "ev": ev, "kind": kind, "id": rid, "owner": None}
        r.update(kw)
        self.assertTrue(RR.append(self.root, SID, r))

    def judge(self, line, features=("tail_truncated",), sid=SID):
        an = {"bound": OP.bound_runs(self.root, sid), "live_transcript": [], "dead_transcript": [], "features": list(features)}
        return OP.bound_wait_state(line, an, [], False)

    def test_declared_names(self):
        have = {n[5:] for n in dir(S8Tests) if n.startswith("test_")}
        self.assertEqual(have - {"declared_names"}, DECLARED)

    def test_h_unbound_live_agent_live(self):
        self.row("launch", "agent", AG)
        self.assertEqual(self.judge("Waiting on %s to finish." % AG), "live")

    def test_h_stopped_agent_dead(self):
        self.row("launch", "agent", AG)
        self.row("stop", "agent", AG)
        self.assertEqual(self.judge("Waiting on %s to finish." % AG), "dead")

    def test_h_shell_live_by_silence(self):
        self.row("launch", "shell", SH, age=3600 * 3)
        self.assertEqual(self.judge("Waiting on %s." % SH), "live")
        out = os.path.join(self.root, "sh.output")
        with open(out, "w") as f:
            f.write("x\n[exited with code 0]\n")
        self.row("launch", "shell", "bdone0001", out=out)
        self.assertEqual(self.judge("Waiting on bdone0001."), "dead")

    def test_h_registry_absent_same_as_head(self):
        line = "Waiting on %s to finish." % AG
        self.assertIsNone(self.judge(line))                      # truncated tail, nothing known: fail open
        self.assertIsNone(self.judge(line, sid=None))
        self.assertIsNone(OP.bound_runs(self.root, SID))
        self.assertEqual(self.judge(line, features=()), "dead")  # complete tail, unknown id: HEAD answer


if __name__ == "__main__":
    unittest.main()
