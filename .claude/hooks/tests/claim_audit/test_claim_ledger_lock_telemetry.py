#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Lock telemetry of the claim ledger: wait, hold and holder call site, with the wait bound unchanged.
- success: `LAST_LOCK` carries wait_ms, hold_ms and the call site after a lock is released;
- timeout: the `lock_timeout` gap row of `append` and of `transact` carries wait_ms, waiter_site, holder_site, holder_hold_ms;
- positive control: a holder that took the flock without the holder note leaves holder_site empty (the test is not vacuous);
- `lock_wait_s` stays 3 and a timeout still returns None (fail open).

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_ledger_lock_telemetry.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (TESTS_DIR, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)

import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

SESSION = "telemetry-session"


def _gaps(root):
    path = os.path.join(L.ledger_dir(root), "gaps.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


@unittest.skipIf(fcntl is None, "holder note is POSIX only")
class LockTelemetry(unittest.TestCase):
    def setUp(self):
        base = os.path.join(os.getcwd(), ".laiath", "tmp")
        os.makedirs(base, exist_ok=True)
        self._td = tempfile.TemporaryDirectory(dir=base)
        self.root = self._td.name
        os.makedirs(L.ledger_dir(self.root), exist_ok=True)
        self.lock_path = os.path.join(L.ledger_dir(self.root), L._safe(SESSION) + ".lock")

    def tearDown(self):
        self._td.cleanup()

    def test_wait_bound_unchanged(self):
        self.assertEqual(S.const("lock_wait_s"), 3)

    def test_success_fields(self):
        with L._Lock(self.lock_path, 1):
            pass
        for k in ("wait_ms", "hold_ms", "site"):
            self.assertIn(k, L.LAST_LOCK)
        self.assertGreaterEqual(L.LAST_LOCK["hold_ms"], 0)
        self.assertTrue(L.LAST_LOCK["site"])

    def test_timeout_names_holder_append(self):
        with L._Lock(self.lock_path, 1):
            self.assertIsNone(L.append(self.root, SESSION, "declared", wait=0.1))
        g = [r for r in _gaps(self.root) if r["kind"] == "lock_timeout"]
        self.assertEqual(len(g), 1)
        self.assertEqual(g[0]["attempted"], "declared")
        for k in ("wait_ms", "waiter_site", "holder_site", "holder_hold_ms"):
            self.assertIn(k, g[0])
        self.assertIn("test_claim_ledger_lock_telemetry.py", g[0]["holder_site"])
        self.assertGreaterEqual(g[0]["wait_ms"], 100)

    def test_timeout_names_holder_transact(self):
        with L._Lock(self.lock_path, 1):
            self.assertEqual(L.transact(self.root, SESSION, lambda rows, fold: (1, []), wait=0.1), (None, None))
        g = [r for r in _gaps(self.root) if r["kind"] == "lock_timeout"]
        self.assertEqual(len(g), 1)
        self.assertIn("test_claim_ledger_lock_telemetry.py", g[0]["holder_site"])

    def test_positive_control_holder_without_note(self):
        fh = open(self.lock_path, "a+")
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)      # holder that wrote no note
        try:
            self.assertIsNone(L.append(self.root, SESSION, "declared", wait=0.1))
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
            fh.close()
        g = [r for r in _gaps(self.root) if r["kind"] == "lock_timeout"]
        self.assertEqual(len(g), 1)
        self.assertIsNone(g[0]["holder_site"])


if __name__ == "__main__":
    unittest.main()
