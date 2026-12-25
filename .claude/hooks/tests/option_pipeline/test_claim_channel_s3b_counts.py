#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Subprocess tests: how decisions recorded through the claim-audit channel count toward the S3b check of the Stop hook.

  IncompleteForm  the "incomplete" form of S3b (a subagent returned many decision-like statements and fewer decisions were
                  recorded than half of them) counts the claim-channel decisions as recorded decisions, like the "none
                  recorded" form does, and its hold text names the claim-decisions route in both run modes.
  MainOnly        only decisions the main agent authored count: a row the claim hook wrote itself in a headless run
                  (reason starting "headless auto-decision:") is not a decision of the agent and never switches S3b off.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_claim_channel_s3b_counts.py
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

SID = "sess-claim-count"
ROUTE = "one claim-decisions block for its claims counts as a recorded decision"
PROSE = ("I chose seconds over milliseconds. I chose a flat file over a database. "
         "I picked lazy purge over a timer; I'm choosing stale reads over locks. I'll go with the simpler CLI. I chose short names.")
AUTO_REASON = "headless auto-decision: claim c1 is FAIL and blocks; fix-full is the only option offered; criterion: the cache is bounded"


class ClaimRows(StopHookBase):
    def claim_rows(self, main=0, auto=0):
        """Claim-ledger rows written with the ledger's own writer: `main` decisions as a claim-decisions block records them (no
        auto-decision reason) and `auto` rows as the claim hook writes them in a headless run; the seal key is switched off so the
        hook subprocess, which has no key, reads the same rows."""
        import _claim_ledger
        with mock.patch.object(_claim_ledger, "_sealer", return_value=None):
            self.assertIsNotNone(_claim_ledger.append(self.base, SID, "declared", owner=SID + ":main", data={}))
            for kind, n in (("main", main), ("auto", auto)):
                for _ in range(n):
                    data = {"chosen": "fix-full"}
                    if kind == "auto":
                        data["options"] = [{"option": "fix-full", "risk": "LOW", "reason": AUTO_REASON}]
                    else:
                        data["options"] = [{"option": "fix-full", "risk": "LOW", "reason": "the fix is small and reversible"}]
                    self.assertIsNotNone(_claim_ledger.append(self.base, SID, "decision", claim_id="c1", owner=SID + ":main", data=data))

    def incomplete_turn(self, headless=True, active=False):
        """One T0 record in the text, and a subagent return that lists many decision-like statements: the incomplete form."""
        blk = TB._fence(TB._t0_block(1, "Pick the file format of the persisted store"))
        ents = [TB._entry("user", "Implement the change and decide engineering choices yourself.", 0),
                TB._entry("assistant", [{"type": "tool_use", "id": "toolu_ag", "name": "Agent",
                                         "input": {"subagent_type": "implement", "prompt": "do it"}}], 1),
                TB._entry("user", [{"type": "tool_result", "tool_use_id": "toolu_ag",
                                    "content": [{"type": "text", "text": PROSE}]}], 2),
                TB._entry("assistant", [{"type": "text", "text": "Recorded one." + blk}], 3)]
        payload = {"hook_event_name": "Stop", "session_id": SID, "transcript_path": self.hr.transcript(ents),
                   "stop_hook_active": active, "last_assistant_message": "Recorded one." + blk, "background_tasks": []}
        return self.hr.run(payload, headless)

    def none_recorded_turn(self):
        b = TB.build("I1", "no_block")
        return self.stop(b, sid=SID)


class IncompleteForm(ClaimRows):
    def test_the_incomplete_form_is_held_with_no_claim_decision_and_names_the_route(self):
        out = self.assertBlock(self.incomplete_turn(), "S3b", ["decision-like statements"])
        self.assertIn(ROUTE, out["reason"])

    def test_the_route_sentence_is_in_the_interactive_hold_too(self):
        out = self.assertBlock(self.incomplete_turn(headless=False), "S3b", ["decision-like statements"])
        self.assertIn(ROUTE, out["reason"])

    def test_a_claim_channel_decision_counts_toward_the_incomplete_form(self):
        self.claim_rows(main=1)
        self.assertSilent(self.incomplete_turn())
        self.assertEqual(self.events(stage="S3b"), [])

    def test_the_hold_is_kept_when_the_claim_decisions_do_not_reach_the_needed_count(self):
        # 6 prose markers count as 3 statements, so 2 records are needed: 1 recorded decision plus 0 claim decisions is short;
        # with a claim decision it is enough (previous test)
        self.assertBlock(self.incomplete_turn(), "S3b")
        e = self.events(stage="S3b")[0]
        self.assertEqual(e["decision_records"], 1)


class MainOnly(ClaimRows):
    def test_auto_decided_rows_do_not_switch_off_the_none_recorded_form(self):
        self.claim_rows(auto=2)
        self.assertBlock(self.none_recorded_turn(), "S3b", ["no decision-json block in this session"])

    def test_a_main_authored_row_beside_auto_decided_rows_still_switches_it_off(self):
        self.claim_rows(main=1, auto=2)
        self.assertSilent(self.none_recorded_turn())
        self.assertIn("claim_decisions:1", self.events(stage="S6")[0]["matched_features"])

    def test_auto_decided_rows_do_not_count_toward_the_incomplete_form(self):
        self.claim_rows(auto=3)
        self.assertBlock(self.incomplete_turn(), "S3b", ["decision-like statements"])

    def test_the_count_helper_skips_only_the_hook_written_rows(self):
        import _option_pipeline as L
        self.claim_rows(main=2, auto=3)
        self.assertEqual(L.claim_decision_count(self.base, SID), 2)


if __name__ == "__main__":
    unittest.main()
