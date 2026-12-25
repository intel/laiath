#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The card says a non-escalation T0 omits --no-pipeline-reason, and decide.py agrees."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DECIDE = REPO_ROOT / ".laiath" / "scripts" / "decide.py"
HOOKS_DIR = REPO_ROOT / ".claude" / "hooks"
CONDUCT = HOOKS_DIR / "_option_pipeline_conduct.json"
SESSION = "sess-decide-nonescalation-t0-test"


class TestNonEscalationT0Card(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / ".option-pipeline"
        self.root.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def t0(self, *extra):
        cmd = [sys.executable, str(DECIDE), "--root", str(self.root), "--hooks-dir", str(HOOKS_DIR), "record",
               "--id", "d-retry-limit-t0", "--subject", "Choice of the retry limit",
               "--alt", "a:small limit:R0", "--alt", "b:large limit:R0", "--chosen", "a", "--tier", "T0",
               "--reason", "smallest change, reverted by one commit", "--revisit-trigger", "a caller fails to build",
               *extra, "--session", SESSION]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return p.returncode, p.stderr

    def test_card_says_non_escalation_t0_omits_the_flag(self):
        text = CONDUCT.read_text(encoding="utf-8")
        self.assertIn("--escalate only; non-escalation T0 omits it", text)
        self.assertNotIn("non-escalation T0 takes --no-pipeline-reason", text)

    def test_non_escalation_t0_with_flag_is_refused_with_action(self):
        rc, err = self.t0("--no-pipeline-reason", "a plain choice needs no pipeline record here")
        self.assertEqual(rc, 1)
        self.assertIn("add --escalate, or drop them", err)
        self.assertFalse((self.root / "ledger.jsonl").exists())

    def test_non_escalation_t0_without_flag_is_recorded(self):
        rc, err = self.t0()
        self.assertEqual(rc, 0, err)
        rows = [json.loads(x) for x in (self.root / "ledger.jsonl").read_text().splitlines() if x.strip()]
        self.assertEqual(rows[-1]["decision"]["id"], "d-retry-limit-t0")


if __name__ == "__main__":
    unittest.main()
