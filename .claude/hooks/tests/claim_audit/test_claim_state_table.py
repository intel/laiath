#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
What an author or the main thread needs to know about a claim that is not PASS:

  status       `claim_funnel.py status <id>` notes, while a round is open, that an amendment is refused `amend_pending`
  state table  the dispatcher card holds one table: each claim state, what the main thread may do in it, the entry shapes

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_state_table.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_state_table.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import re
import sys
import tempfile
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
from test_claim_author_decision import Led, OWNER  # noqa: E402
from test_claim_step_gate import T0  # noqa: E402

sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
import claim_funnel as CF  # noqa: E402

CARD = os.path.join(REPO_ROOT, ".claude", "agents", "claim-audit-dispatcher.md")


class TestStatusAmendWarning(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))

    def replay(self, led):
        for r in led.rows:
            L.append(self.root, "s1", r["kind"], None if r["kind"] == "declared" else r["claim_id"], r["owner"], r["data"], at=r["at"])

    def test_an_open_round_states_amend_pending_refusal(self):
        led = Led().pending("c1", at=T0)
        led.verdicts("c1", T0 + 3, ["CONFIRM"])
        self.replay(led)
        lines = CF.status(self.root, "c1", "s1", now=T0 + 30)
        warn = [ln for ln in lines if ln.startswith("amend:")]
        self.assertEqual(len(warn), 1, lines)
        self.assertIn("refused amend_pending", warn[0])
        self.assertIn("open round 1", warn[0])
        self.assertIn("1 answer(s)", warn[0])

    def test_a_decided_claim_has_no_open_round_and_no_warning(self):
        led = Led().passed("c1", at=T0)
        self.replay(led)
        lines = CF.status(self.root, "c1", "s1", now=T0 + 30)
        self.assertFalse([ln for ln in lines if ln.startswith("amend:")], lines)


class TestDispatcherCardStateTable(unittest.TestCase):
    STATES = ("REGISTERED", "PENDING", "PASS", "FAIL", "UNRESOLVED", "ORPHANED", "AWAITING_MAIN", "DEFERRED", "CORRECTED", "REFUTED")

    @classmethod
    def setUpClass(cls):
        with open(CARD, encoding="utf-8") as fh:
            cls.text = fh.read()
        m = re.search(r"^## Claim states.*?(?=^## |\Z)", cls.text, re.S | re.M)
        cls.section = m.group(0) if m else ""

    def test_the_card_has_a_claim_states_section(self):
        self.assertTrue(self.section, "no `## Claim states` section")

    def test_each_state_has_one_table_row_with_what_main_may_do(self):
        for st in self.STATES:
            rows = [ln for ln in self.section.splitlines() if ln.startswith(f"| `{st}` |")]
            self.assertEqual(len(rows), 1, (st, self.section))
            self.assertGreaterEqual(len([c for c in rows[0].split("|") if c.strip()]), 3, rows[0])

    def test_the_section_gives_the_entry_shapes_and_the_hold_facts(self):
        for want in ("claim_id", "amendment", "reason", "downstream_agent", "hold_until", "claim_funnel.py status", "claim-decisions",
                     "amend_pending", "withdraw", "supersedes"):
            self.assertIn(want, self.section, want)

    def test_the_section_sits_outside_the_generated_blocks(self):
        at = self.text.index("## Claim states")
        spans = [(m.start(), self.text.index("<!-- claim-schema:end " + m.group(1), m.start()))
                 for m in re.finditer(r"<!-- claim-schema:begin ([\w-]+) -->", self.text)]
        self.assertTrue(spans)
        self.assertFalse([sp for sp in spans if sp[0] < at < sp[1]], spans)


if __name__ == "__main__":
    unittest.main()
