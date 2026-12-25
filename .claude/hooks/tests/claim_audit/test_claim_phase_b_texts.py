#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Phase B text fixes: `step_null_claims` names no nonexistent slash command and names the exit; `winner_mismatch` states the
eligibility rule. Run with: python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_phase_b_texts.py"""
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

with open(os.path.join(HOOKS_DIR, "claim_schema.json"), encoding="utf-8") as f:
    SCHEMA = json.load(f)


class Texts(unittest.TestCase):
    def test_step_null_claims_names_no_slash_command_and_names_the_exit(self):
        t = " ".join(SCHEMA["deny_text"]["step_null_claims"]) if "deny_text" in SCHEMA else json.dumps(SCHEMA)
        self.assertNotIn("/laiath:claim-audit", json.dumps(SCHEMA))
        self.assertIn("claim-audit-dispatcher", t)

    def test_winner_mismatch_states_the_eligibility_rule(self):
        s = json.dumps(SCHEMA["ladder_text"]["winner_mismatch"])
        for word in ("HIGH", "contain", "defer"):
            self.assertIn(word, s)

    def test_dispatcher_text_names_silent_seat_and_ledger_wins(self):
        """I-01 and I-02 text pins: a silent seat past the round timer is `missing`; the ledger table wins over notification counts."""
        with open(os.path.join(REPO_ROOT, ".claude", "agents", "claim-audit-dispatcher.md"), encoding="utf-8") as f:
            t = " ".join(f.read().split())
        self.assertIn("T2_round_s", t)
        self.assertIn("is `missing`, and the hooks close the round without it", t)
        self.assertIn("the ledger table wins", t)
        self.assertIn("reported by notifications", t)


if __name__ == "__main__":
    unittest.main()
