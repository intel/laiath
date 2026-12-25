#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""the verdict recorder waits for the ledger lock longer than the shared `lock_wait_s`, so seats that stop together
(each locked transaction takes seconds on a large ledger) do not lose their verdict to a lock timeout.

Run with: python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_verdict_recorder_lock_wait.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)
from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402

spec = importlib.util.spec_from_file_location("claim_verdict_recorder", os.path.join(HOOKS_DIR, "claim-verdict-recorder.py"))
REC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(REC)


class TestVerdictLockWait(unittest.TestCase):
    def test_wait_exceeds_shared_lock_wait_and_fits_the_hook_timeout(self):
        self.assertGreater(REC.VERDICT_LOCK_WAIT_S, S.const("lock_wait_s"))
        with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
            st = json.load(f)
        t = [h["timeout"] for g in st["hooks"]["SubagentStop"] if g.get("matcher") == "claim-reviewer"
             for h in g["hooks"] if "claim-verdict-recorder" in json.dumps(h)]
        self.assertEqual(len(t), 1)
        self.assertLessEqual(REC.VERDICT_LOCK_WAIT_S + 4, t[0])

    def test_main_passes_the_longer_wait_to_transact(self):
        seen = {}

        def fake(root, session, decide, wait=None, now=None, errors=None):
            seen["wait"] = wait
            return None, None

        payload = {"hook_event_name": "SubagentStop", "agent_type": "claim-reviewer", "session_id": "s-lockwait",
                   "agent_id": "a1", "cwd": tempfile.mkdtemp(), "last_assistant_message": ""}
        old_tx, old_stdin = L.transact, sys.stdin
        import io
        try:
            L.transact = fake
            sys.stdin = io.TextIOWrapper(io.BytesIO(json.dumps(payload).encode()))
            REC.main()
        finally:
            L.transact, sys.stdin = old_tx, old_stdin
        self.assertEqual(seen.get("wait"), REC.VERDICT_LOCK_WAIT_S)

    def test_a_lock_held_past_the_shared_wait_still_admits_the_recorder(self):
        root = tempfile.mkdtemp()
        sess = "s-lockwait-real"
        hold = 4.0
        got = threading.Event()

        def holder():
            with L._Lock(os.path.join(L.ledger_dir(root), L._safe(sess) + ".lock"), 1.0):
                got.set()
                time.sleep(hold)

        th = threading.Thread(target=holder)
        th.start()
        got.wait(2)
        try:
            r, w = L.transact(root, sess, lambda rows, fold: ("x", []), wait=S.const("lock_wait_s"))
            self.assertIsNone(w, "the shared wait times out under a 4 s hold")
            r, w = L.transact(root, sess, lambda rows, fold: ("ok", []), wait=REC.VERDICT_LOCK_WAIT_S)
            self.assertEqual(r, "ok")
        finally:
            th.join()


if __name__ == "__main__":
    unittest.main()
