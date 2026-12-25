#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
a reviewer seat that never returns must not leave the round open.

The c80 sequence: a claim is dispatched, a reviewer seat is lost (no verdict, or one CONFIRM only). After T2 the fold fills the missing seats with
NOSEAT (`_expire_step`) and `_eval` sends round 1 to round 2, round 2 to UNRESOLVED. Positive control: before T2 the round is still open.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_quorum_fallback.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import test_claim_fold_states as FS  # noqa: E402

T0, T2, OWNER = FS.T0, FS.T2, FS.OWNER


class TestQuorumFallback(unittest.TestCase):
    def _lost_seat(self, one_confirm):
        led = FS.Led().pending("c80", T0, OWNER, task="t1")
        if one_confirm:
            led.verdicts("c80", T0 + 3, ["CONFIRM"], owner=OWNER)
        return led

    def test_missing_seats_reach_round2_then_unresolved(self):
        for one_confirm in (False, True):
            with self.subTest(one_confirm=one_confirm):
                led = self._lost_seat(one_confirm)
                c = F.fold(led.rows, T0 + 1 + T2 - 5).claims["c80"]          # positive control: T2 not passed, round 1 still open
                self.assertEqual((c.state, c.round), ("PENDING", 1))
                c = F.fold(led.rows, T0 + 1 + T2 + 5).claims["c80"]          # T2 passed: the lost seat is NOSEAT, round 2 opens
                self.assertEqual((c.state, c.round), ("PENDING", 2))
                c = F.fold(led.rows, T0 + 1 + 2 * T2 + 10).claims["c80"]     # round 2 T2 passed with no seat: UNRESOLVED, never open
                self.assertEqual(c.state, "UNRESOLVED")


if __name__ == "__main__":
    unittest.main()
