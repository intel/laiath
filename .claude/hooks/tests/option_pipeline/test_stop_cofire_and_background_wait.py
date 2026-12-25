#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Track F, item FB6: the option-pipeline S3b block and the claim-audit Stop hold can fire on one Stop. The S3b reason says
which route answers both: one claim-decisions block for the claims counts as a recorded decision for S3b.

  CoFire  the S3b reason names the claim-decisions route; a decision row of the claim ledger (what a claim-decisions block
          produces) clears S3b (regression guard of an existing behaviour, W7 F-8).

Run with:
    python3 .claude/hooks/tests/option_pipeline/test_stop_cofire_and_background_wait.py -v
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_stop_cofire_and_background_wait.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import HOOKS_DIR, TB  # noqa: E402
from test_option_pipeline_stop_hook import StopHookBase  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)

CLAIM_ROUTE_SENTENCE = "one claim-decisions block for its claims counts as a recorded decision"


class CoFire(StopHookBase):
    def _claim_decision_rows(self, sid, n=1):
        """Claim-ledger rows written with the ledger's own writer (as the claim main-stop hook records a claim-decisions block);
        the seal key is switched off so the hook subprocess, which has no key, reads the same rows."""
        import _claim_ledger
        with mock.patch.object(_claim_ledger, "_sealer", return_value=None):
            for kind in ["declared"] + ["decision"] * n:
                row = _claim_ledger.append(self.base, sid, kind, claim_id="c1" if kind != "declared" else None,
                                           owner=sid + ":main", data={})
                self.assertIsNotNone(row, kind)

    def test_s3b_reason_names_the_claim_decisions_route(self):
        b = TB.build("I1", "no_block")                          # tool activity and no decision record: S3b (not the incomplete form)
        out = self.assertBlock(self.stop(b), "S3b", ["no decision-json block in this session"])
        self.assertIn(CLAIM_ROUTE_SENTENCE, out["reason"])
        self.assertIn("answering that hold answers this one", out["reason"])

    def test_a_claim_decisions_block_clears_s3b(self):
        b = TB.build("I1", "no_block")
        self._claim_decision_rows(b["payload"]["session_id"])
        self.assertSilent(self.stop(b))
        self.assertEqual(self.events(stage="S3b"), [])
        self.assertIn("claim_decisions:1", self.events(stage="S6")[0]["matched_features"])


if __name__ == "__main__":
    unittest.main()
