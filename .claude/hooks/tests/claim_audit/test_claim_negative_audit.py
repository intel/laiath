#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for brief-level claims, explicit negative claims, and grandfathering in _claim_step.py."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)

import _claim_fold as F
import _claim_step as SG
from test_claim_author_decision import Led


class TestClaimNegativeAuditAndGrandfathering(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="claim_negative_test_")
        self.wp_dir = os.path.join(self.tmpdir, "wp")
        os.makedirs(self.wp_dir, exist_ok=True)
        # pseudo project root: _claim_step.cwd_project_root stops at the nearest ancestor holding `.laiath/`; the run root
        # (<checkout>/.laiath/tmp/run) now sits under one, so without its own `.laiath/` this dir would resolve to an ancestor.
        os.makedirs(os.path.join(self.tmpdir, ".laiath"), exist_ok=True)
        self.env = {"CLAIM_ENFORCE_NULL_CHECK": "1", "CLAIM_GATE_PROVE": "main:Agent,subagent:Agent"}

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def write_brief(self, filename: str, content: str) -> str:
        path = os.path.join(self.wp_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return path

    def payload(self, prompt: str, typ: str = "implement") -> dict:
        return {
            "session_id": "test-session",
            "cwd": self.tmpdir,
            "tool_name": "Agent",
            "agent_type": "main",
            "tool_input": {
                "subagent_type": typ,
                "prompt": prompt,
            },
        }

    def test_missing_claims_section_denied(self):
        self.write_brief("01-fix.md", "# Work Package 1\nScope of work without claims section.")
        p = self.payload(f"Execute wp/01-fix.md for task")
        led = Led()
        fold = F.fold(led.rows, 1000.0)
        res, specs = SG.step_decision(p, led.rows, fold, 1000.0, env=self.env)
        self.assertEqual(res.get("decision"), "deny")
        self.assertEqual(res.get("kind"), "step_null_claims")
        self.assertEqual([x[3].get("kind") for x in specs if x[0] == "step_denied"], ["step_null_claims"])      # KIND-1
        self.assertIn("missing or empty ## Claims section", res.get("text", ""))

    def test_empty_claims_section_denied(self):
        self.write_brief("02-fix.md", "# Work Package 2\n## Claims\n\n## Next Steps")
        p = self.payload(f"Execute wp/02-fix.md for task")
        led = Led()
        fold = F.fold(led.rows, 1000.0)
        res, specs = SG.step_decision(p, led.rows, fold, 1000.0, env=self.env)
        self.assertEqual(res.get("decision"), "deny")
        self.assertEqual(res.get("kind"), "step_null_claims")
        self.assertIn("missing or empty ## Claims section", res.get("text", ""))

    def test_negative_claim_denied(self):                                                        # CA-2 (G5, N3, UD-1): a negative text is not an allow, with or without a reason
        for name, text in (("03-fix.md", "# Work Package 3\n## Claims\n- No claim declared"),
                           ("04-fix.md", "# Work Package 4\n## Claims\n- No claim declared: documentation only.")):
            with self.subTest(brief=name):
                self.write_brief(name, text)
                p = self.payload(f"Execute wp/{name} for task")
                led = Led()
                fold = F.fold(led.rows, 1000.0)
                res, specs = SG.step_decision(p, led.rows, fold, 1000.0, env=self.env)
                self.assertEqual(res.get("decision"), "deny")
                self.assertEqual(res.get("kind"), "step_null_claims")
                self.assertIn("registered claim id", res.get("text", ""))

    def test_positive_brief_with_pass_id_allowed(self):
        self.write_brief("05-fix.md", "# WP5\n## Claims\n- c1\n")
        p = self.payload("Execute wp/05-fix.md")
        led = Led()
        led.passed("c1", downstream="implement")                                                 # CA-2 (G6): the PASS claim is for this agent type
        fold = F.fold(led.rows, 1000.0)
        res, _ = SG.step_decision(p, led.rows, fold, 1000.0, env=self.env)
        self.assertEqual(res.get("decision"), "allow")

    def test_positive_brief_with_unconfirmed_id_denied(self):
        self.write_brief("06-fix.md", "# WP6\n## Claims\n- c9\n")
        p = self.payload("Execute wp/06-fix.md")
        led = Led()
        led.passed("c1")
        fold = F.fold(led.rows, 1000.0)
        res, _ = SG.step_decision(p, led.rows, fold, 1000.0, env=self.env)
        self.assertEqual(res.get("decision"), "deny")
        self.assertIn("c9", res.get("text", ""))

    def test_rerun_keyword_alone_denied(self):
        p = self.payload("Build+ULT rerun round 8 for token embd check; lint")
        led = Led()
        led.passed("c1")
        fold = F.fold(led.rows, 1000.0)
        res, _ = SG.step_decision(p, led.rows, fold, 1000.0, env=self.env)
        self.assertEqual(res.get("decision"), "deny")
        self.assertEqual(res.get("kind"), "step_null_claims")

    def test_rerun_citing_pass_claim_allowed(self):
        p = self.payload("claim_ids: c1\nBuild+ULT rerun round 8 for claim c1")         # R1-r6-1: the rerun cites the claim on the first-line header
        led = Led()
        led.passed("c1", downstream="implement")                                                 # CA-2 (G6): the PASS claim is for this agent type
        fold = F.fold(led.rows, 1000.0)
        res, _ = SG.step_decision(p, led.rows, fold, 1000.0, env=self.env)
        self.assertEqual(res.get("decision"), "allow")


if __name__ == "__main__":
    unittest.main()
