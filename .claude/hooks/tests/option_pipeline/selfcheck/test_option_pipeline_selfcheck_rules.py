# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Rule index (item (c)): every rule of `docs/harness/option-pipeline-v2.md` is named by a test (a mapping or marker, not kill
evidence; the summary separates killed-by-mutation, marker-only and exempt) or exempt with a reason, and the index fails on
a rule with no test, on a marker or map entry that points to a rule or a test that does not exist, and on a registry
anchor that no longer occurs in the design.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
OPDIR = os.path.dirname(HERE)
for _p in (HERE, OPDIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import selfcheck_rules as R  # noqa: E402


class RuleIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules, cls.drift = R.parse_design()
        cls.tests = R.collect_tests()
        cls.rmap = R.load_map()
        cls.table, cls.problems = R.coverage(cls.rules, cls.tests, cls.rmap)

    def test_every_rule_has_a_test_or_a_reasoned_exemption(self):
        self.assertEqual(self.problems, [])
        self.assertEqual(self.drift, [])

    def test_parse_finds_every_rule_family(self):
        kinds = {}
        for r, v in self.rules.items():
            kinds.setdefault(v["kind"], []).append(r)
        self.assertEqual(len(kinds["K"]), 51)
        self.assertEqual(sorted(kinds["release"], key=str), sorted(["R%d" % i for i in range(9)] + ["R2b"]))
        self.assertEqual(len(kinds["table"]), 8)
        self.assertEqual(len(kinds["table56"]), 4)
        self.assertEqual(sorted(kinds["stage"]), ["S1", "S2", "S3", "S3b", "S4", "S5", "S6"])
        self.assertEqual(len(kinds["failure"]), 13)
        self.assertGreaterEqual(len(kinds["constant"]), 16)
        self.assertGreaterEqual(len(kinds["prose"]), 50)

    def test_exemptions_carry_a_reason(self):
        for r, why in self.rmap["exempt"].items():
            self.assertIn(r, self.rules)
            self.assertGreater(len(why.strip()), 15, r)

    def test_exempt_rules_are_not_secretly_covered(self):
        for r in self.rmap["exempt"]:
            self.assertEqual(self.table[r]["tests"], [], "%s is exempt but has tests: drop the exemption" % r)

    def test_the_summary_separates_killed_marker_only_and_exempt_rules(self):
        rules = {k: {"kind": "K", "section": "12", "text": "x"} for k in ("K1", "K2", "K3", "K4")}
        tests = ({"m.C.a": "m.py", "m.C.b": "m.py"}, {"m.C.b": ["K2"]})
        rmap = {"manual": {}, "derived": {"K1": ["m.C.a"]}, "exempt": {"K3": "no executable behaviour at all"}, "tags": {}}
        table, problems = R.coverage(rules, tests, rmap)
        self.assertEqual(R.tally(rules, table), (1, 1, 1, 1))          # K1 killed, K2 marker-only, K3 exempt, K4 uncovered
        self.assertEqual(len([p for p in problems if p.startswith("rule has no test")]), 1)
        killed, marker, exempt, uncovered = R.tally(self.rules, self.table)
        self.assertEqual(killed + marker + exempt + uncovered, len(self.rules))
        self.assertEqual(uncovered, 0)

    def test_a_rule_without_a_test_is_reported(self):
        table, problems = R.coverage(self.rules, ({}, {}), {"manual": {}, "derived": {}, "exempt": {}, "tags": {}})
        self.assertTrue(any(p.startswith("rule has no test: K1 ") for p in problems))
        self.assertEqual(len([p for p in problems if p.startswith("rule has no test")]), len(self.rules))

    def test_a_marker_to_a_missing_rule_is_reported(self):
        tests = ({"m.C.test_x": "m.py"}, {"m.C.test_x": ["K999"]})
        _t, problems = R.coverage({"K1": {"kind": "K", "section": "12", "text": "x"}}, tests,
                                  {"manual": {}, "derived": {}, "exempt": {}, "tags": {}})
        self.assertTrue(any("does not exist: K999" in p for p in problems))

    def test_a_marker_line_ends_at_the_first_word_that_is_not_a_rule_id(self):
        mk = "        # ru" "le: "             # split so this file's own source holds no marker
        src = ("import unittest\n\n\nclass C(unittest.TestCase):\n"
               "    def test_prose(self):\n" + mk + "K35, K41 (design 17 says so; mutants X01 D71)\n        pass\n\n"
               "    def test_word(self):\n" + mk + "K35 design 17 deletes the line\n        pass\n\n"
               "    def test_typo(self):\n" + mk + "K35 K999 then prose\n        pass\n")
        with tempfile.TemporaryDirectory(dir=OPDIR) as d:
            with open(os.path.join(d, "test_x.py"), "w", encoding="utf-8") as fh:
                fh.write(src)
            _ids, marks = R.collect_tests(d)
        self.assertEqual(marks, {"test_x.C.test_prose": ["K35", "K41"], "test_x.C.test_word": ["K35"],
                                 "test_x.C.test_typo": ["K35", "K999"]})      # a mistyped id is still a token, so it is still reported

    def test_a_map_entry_to_a_missing_test_or_rule_is_reported(self):
        rules = {"K1": {"kind": "K", "section": "12", "text": "x"}}
        _t, problems = R.coverage(rules, ({}, {}), {"manual": {"K1": ["m.C.nope"], "K7": ["m.C.x"]}, "derived": {}, "exempt": {}, "tags": {}})
        self.assertTrue(any("test that does not exist: m.C.nope" in p for p in problems))
        self.assertTrue(any("unknown rule: K7" in p for p in problems))

    def test_anchor_drift_is_reported(self):
        with tempfile.TemporaryDirectory(dir=OPDIR) as d:
            doc = os.path.join(d, "design.md")
            with open(doc, "w", encoding="utf-8") as fh:
                fh.write("# empty design\n")
            _rules, drift = R.parse_design(doc)
        self.assertGreaterEqual(len(drift), 50)

    def test_markers_in_this_suite_resolve(self):
        ids, marks = self.tests
        self.assertGreaterEqual(len(marks), 10)
        for t, toks in marks.items():
            self.assertIn(t, ids)
            for tok in toks:
                self.assertIn(R.norm_rule(tok, self.rules), self.rules, (t, tok))

    def test_report_renders_one_row_per_rule(self):
        text = R.report(self.rules, self.table)
        self.assertEqual(len([ln for ln in text.splitlines() if ln.startswith("| ") and ln.count("|") == 7 and "---" not in ln
                              and not ln.startswith("| rule |") and not ln.startswith("| kind |")]), len(self.rules))
        self.assertNotIn("UNCOVERED", text)


if __name__ == "__main__":
    unittest.main()
