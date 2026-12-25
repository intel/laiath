#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
The step gate (`_claim_step.step_decision`) and the pass gate (`_claim_pass_gate.pass_gate_decision`) read a dispatch's claim citation with
the one parser `_claim_cite.cited_ids` (R1-r6-1, CL-9): the same payloads are fed to both gates for a type both guard
(`kernel-design-impl`), and each verdict is compared with the reference model (`claim_reference_model.cited`, `Model.null_check_cited`,
`Model.pass_check_cited`, the oracle). A PASS id in the prompt body cites nothing, a header over `cite_cap` ids is malformed, a first-line
header decides alone, and a brief's `## Claims` cites when there is no header.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_cite_differential.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR, os.path.join(TESTS_DIR, "fixtures", "claim_audit")):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_pass_gate as PG  # noqa: E402
import _claim_schema as S  # noqa: E402
import _claim_step as SG  # noqa: E402
import claim_reference_model as M  # noqa: E402
from test_claim_author_decision import Led  # noqa: E402

T0 = 10_000.0
NOW = T0 + 100
OWNER = "s1:a1"
TYP = "kernel-design-impl"
ENV = {"CLAIM_GATE_PROVE": "main:Agent,subagent:Agent"}
GOOD, OTHER = "c900", "c901"          # GOOD: PASS for TYP; OTHER: PASS for `implement`


def fillers(n):
    return [f"c{i}" for i in range(1, n + 1)]


# (name, prompt, brief `## Claims` text or None, model header (None: no header line; a list of ids), model briefs [(status, ids)])
CASES = (
    ("id-in-prompt-body", f"do the work; {GOOD} passed", None, None, []),
    ("header-over-cap", "claim_ids: " + ",".join([GOOD] + fillers(S.const("cite_cap"))) + "\ndo the work",
     None, [GOOD] + fillers(S.const("cite_cap")), []),
    ("header-standing", f"claim_ids: {GOOD}\ndo the work", None, [GOOD], []),
    ("header-at-cap", "claim_ids: " + ",".join([GOOD] + fillers(S.const("cite_cap") - 1)) + "\ndo the work",
     None, [GOOD] + fillers(S.const("cite_cap") - 1), []),
    ("header-other-type", f"claim_ids: {OTHER}\ndo the work", None, [OTHER], []),
    ("brief-standing", "do wp/WP1.md", f"{GOOD}\n", None, [("positive", [GOOD])]),
    ("brief-over-cap", "do wp/WP1.md", "\n".join([GOOD] + fillers(S.const("cite_cap"))) + "\n",
     None, [("positive", [GOOD] + fillers(S.const("cite_cap")))]),
    ("header-decides-over-negative-brief", f"claim_ids: {GOOD}\ndo wp/WP1.md", "No claim declared: nothing to check\n",
     [GOOD], [("negative", [])]),
    ("header-decides-over-standing-brief", "claim_ids: c999\ndo wp/WP1.md", f"{GOOD}\n", ["c999"], [("positive", [GOOD])]),
    ("body-id-beside-negative-brief", f"do wp/WP1.md; {GOOD}", "No claim declared: nothing to check\n", None, [("negative", [])]),
)


def model():
    m = M.Model()
    m.claims[900] = M.Claim(cid=900, owner=OWNER, critical=False, irrev=False, downstream=TYP, state="PASS")
    m.claims[901] = M.Claim(cid=901, owner=OWNER, critical=False, irrev=False, downstream="implement", state="PASS")
    return m


def as_model_ids(ids):
    return [int(i[1:]) for i in ids]


class TestCiteDifferential(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="cite-diff-")
        os.makedirs(os.path.join(self.root, "wp"))
        led = Led()
        led.passed(GOOD, T0, OWNER, downstream=TYP)
        led.passed(OTHER, T0, OWNER, downstream="implement")
        self.rows = led.rows
        self.fold = F.fold(self.rows, NOW)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def run_case(self, prompt, brief):
        path = os.path.join(self.root, "wp", "WP1.md")
        if os.path.exists(path):
            os.remove(path)
        if brief is not None:
            with open(path, "w", encoding="utf-8") as f:
                f.write("# WP1\n\n## Claims\n" + brief)
        p = {"session_id": "s1", "cwd": self.root, "tool_name": "Agent", "tool_use_id": "tu1",
             "tool_input": {"subagent_type": TYP, "prompt": prompt}}
        step, _ = SG.step_decision(p, self.rows, self.fold, NOW, None, ENV, self.root)
        pas, _ = PG.pass_gate_decision(p, self.rows, self.fold, NOW, root=self.root, env=ENV)
        step_v = "allow" if step["decision"] == "allow" else "deny"
        pass_v = "deny" if pas.get("kind") == "pass_denied" else "allow"      # a supplement_fallback deny is a standing dispatch (the block is the aid)
        return step_v, pass_v

    def test_cap_of_the_model_is_the_schema_cap(self):
        self.assertEqual(M.CITE_CAP, S.const("cite_cap"))

    def test_both_gates_read_the_citation_as_the_model(self):
        for name, prompt, brief, header, briefs in CASES:
            with self.subTest(case=name):
                m = model()
                mh = None if header is None else as_model_ids(header)
                mb = [(st, as_model_ids(ids)) for st, ids in briefs]
                want_step = "allow" if m.null_check_cited(TYP, mh, mb) == "allow" else "deny"
                want_pass = "allow" if m.pass_check_cited(TYP, mh, mb) == "allow" else "deny"
                self.assertEqual(self.run_case(prompt, brief), (want_step, want_pass))

    def test_id_in_body_and_over_cap_header_are_judged_the_same(self):
        """The two cases of the R6 review: before the fix the step gate allowed both while the pass gate denied them."""
        for prompt in (f"do the work; {GOOD} passed",
                       "claim_ids: " + ",".join([GOOD] + fillers(S.const("cite_cap"))) + "\ndo the work"):
            with self.subTest(prompt=prompt[:30]):
                self.assertEqual(self.run_case(prompt, None), ("deny", "deny"))


if __name__ == "__main__":
    unittest.main()
