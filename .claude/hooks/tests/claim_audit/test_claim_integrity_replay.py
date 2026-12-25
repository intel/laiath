#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
The S6 `integrity` replay corpus (`s6-*.json`): one entry per outcome-row family the pure decision can express (G01-G10, G12, parts of G04, G05,
G13), every field compared, and an altered expectation is a mismatch (the corpus discriminates). Not expressible in a replay entry, covered by
the decision and hook tests: G11 (lock timeout: a process fact), G13/G14 (process level), `ledger_trust == open` (the replay fold has no ledger
problems) and a kill-switch row already in the ledger (the replay `ks` key is a JSON list).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_integrity_replay.py -v
"""
from __future__ import annotations

import copy
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
import claim_funnel as CF  # noqa: E402

DIR = os.path.join(TESTS_DIR, "fixtures", "claim_audit", "replay")


def entries():
    out = {}
    for n in sorted(os.listdir(DIR)):
        if n.startswith("s6-") and n.endswith(".json"):
            with open(os.path.join(DIR, n), encoding="utf-8") as f:
                out[n[:-5]] = json.load(f)
    return out


class TestCorpus(unittest.TestCase):
    def test_every_entry_replays_clean(self):
        for name, e in entries().items():
            self.assertEqual(CF._replay_one(e), [], name)

    def test_there_is_an_entry_for_every_expressible_row(self):
        have = {n.split("-")[1] for n in entries()}
        for row in ("g01", "g02", "g03", "g04", "g05", "g06", "g07", "g08", "g09", "g10", "g12", "g13"):
            self.assertIn(row, have)
        self.assertGreaterEqual(len(entries()), 60)

    def test_every_entry_names_its_kind_and_a_proved_combination_or_none(self):
        for name, e in entries().items():
            self.assertEqual((e["kind"], e["name"]), ("integrity", name))
            self.assertEqual(e["caller"], "subagent" if "agent_id" in e["payload"] else "main", name)

    def test_the_deny_entries_pin_the_text_the_row_and_the_system_line(self):
        denies = [e for e in entries().values() if e["expect"]["decision"] == "deny"]
        self.assertGreaterEqual(len(denies), 30)
        for e in denies:
            x = e["expect"]
            self.assertTrue(x["text"].startswith("claim-integrity-guard: denied (guard_denied) \u2014 "), e["name"])
            # HOOK-CHANGE-TRIAGE hook-message-contract: _claim_integrity.py guard_denied system is None;
            # failure was "'NoneType' object has no attribute 'startswith'"; verdict: TEST-WRONG;
            # evidence: SID-009 M3; action: test edited.
            self.assertIsNone(x["system"], e["name"])
            self.assertEqual([r[0] for r in x["rows"]], ["guard_denied"], e["name"])

    # HOOK-CHANGE-TRIAGE guard-rule-next: _claim_integrity.py _guard_text prints the rule's own NEXT; failure was "none (new coverage)"; verdict: ADDED; evidence: claim_schema.json guard_rule_next, _claim_integrity.py _guard_text; action: test added.
    def test_every_deny_entry_carries_its_rules_own_next(self):
        # Line 2 of the pinned deny text is "NEXT: " + guard_rule_next[rule], or the generic fix when the rule has no entry.
        import _claim_schema as S  # noqa: E402
        sch = S.schema()
        generic = sch["deny_text"]["guard_denied"][1]
        own_next = sch["guard_rule_next"]
        seen = set()
        for name, e in entries().items():
            if e["expect"]["decision"] != "deny":
                continue
            # HOOK-CHANGE-TRIAGE guard-rule-next: same change as the mark above (per-rule guard NEXT); failure was "none (new coverage)"; verdict: ADDED; evidence: claim_schema.json guard_rule_next; action: test added.
            rule = e["expect"]["rows"][0][3]["rule"]
            seen.add(rule)
            lines = e["expect"]["text"].split("\n")
            self.assertEqual(lines[1], "NEXT: " + own_next.get(rule, generic), name)
        self.assertTrue(seen & set(own_next), "no deny entry exercises a rule with its own NEXT")

    def test_an_altered_expectation_is_a_mismatch(self):
        for name, e in entries().items():
            for field in ("decision", "kind", "text", "system", "rows"):
                bad = copy.deepcopy(e)
                v = bad["expect"].get(field)
                bad["expect"][field] = (None if v is None else "x" if isinstance(v, str) else [["guard_denied", None, None, {}, None]] if v == []
                                        else [])
                if bad["expect"][field] == e["expect"].get(field):
                    continue
                self.assertTrue(CF._replay_one(bad), "%s: %s" % (name, field))

    def test_an_altered_payload_is_caught_where_it_matters(self):
        e = entries()["s6-g03-write-ledger-file"]
        e["payload"]["tool_input"]["file_path"] = "/replay/project/src/a.py"
        self.assertTrue(CF._replay_one(e))


if __name__ == "__main__":
    unittest.main()
