# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the narrowing warning of `decide.py record`: warning only, exit code unchanged."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DECIDE = REPO_ROOT / ".laiath" / "scripts" / "decide.py"
HOOKS_DIR = REPO_ROOT / ".claude" / "hooks"
WARN = "this record narrows scope"


class TestNarrowingWarning(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / ".option-pipeline"
        self.root.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def rec(self, did, subject, reason, alt_b="large limit"):
        cmd = [sys.executable, str(DECIDE), "--root", str(self.root), "--hooks-dir", str(HOOKS_DIR), "record",
               "--id", did, "--subject", subject, "--alt", "a:small limit:R0", "--alt", "b:%s:R0" % alt_b,
               "--chosen", "a", "--tier", "T0", "--reason", reason,
               "--revisit-trigger", "a caller fails to build", "--session", "sess-narrowing-warning-test"]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return p.returncode, p.stderr

    def test_fires_on_narrowing_keyword_without_quote(self):
        rc, err = self.rec("rec-narrow-a", "Defer the retry limit work to later", "smallest change, reverted by one commit")
        self.assertEqual(rc, 0, err)
        self.assertIn(WARN, err)

    def test_fires_on_alt_summary_keyword(self):
        rc, err = self.rec("rec-narrow-b", "Choice of the retry limit", "smallest change, reverted by one commit", alt_b="skip the limit")
        self.assertEqual(rc, 0, err)
        self.assertIn(WARN, err)

    def test_exempt_with_request_quote(self):
        rc, err = self.rec("rec-narrow-c", "Defer the retry limit work to later",
                           'request: "land the retry limit" is split; smallest change')
        self.assertEqual(rc, 0, err)
        self.assertNotIn(WARN, err)

    def test_short_quote_does_not_exempt(self):
        rc, err = self.rec("rec-narrow-d", "Defer the retry limit work to later", 'request: "retry" is split; smallest change')
        self.assertEqual(rc, 0, err)
        self.assertIn(WARN, err)

    def test_plain_record_has_no_warning(self):
        rc, err = self.rec("rec-narrow-e", "Choice of the retry limit", "smallest change, reverted by one commit")
        self.assertEqual(rc, 0, err)
        self.assertNotIn(WARN, err)


if __name__ == "__main__":
    unittest.main()
