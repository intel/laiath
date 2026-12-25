#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""F-10: the step gate takes the claim texts from <task>/claims/plan-*.yaml and requires a PASS ledger claim for each."""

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
import _claim_schema as S
import _claim_step as SG
from test_claim_author_decision import Led


class TestClaimsYamlStep(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="claims_yaml_step_")
        self.task = os.path.join(self.tmp, ".laiath", "tasks", "t1")
        os.makedirs(os.path.join(self.task, "wp"))
        with open(os.path.join(self.task, "wp", "01.md"), "w", encoding="utf-8") as f:
            f.write("# WP\n## Claims\nc1\n")
        self.env = {"CLAIM_ENFORCE_NULL_CHECK": "1", "CLAIM_GATE_PROVE": "main:Agent,subagent:Agent"}

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def yaml(self, *texts, name="plan-01.yaml"):
        claims_dir = os.path.join(self.task, "claims")
        os.makedirs(claims_dir, exist_ok=True)
        with open(os.path.join(claims_dir, name), "w", encoding="utf-8") as f:
            f.write("claims:\n" + "".join(f'  - claim: "{t}"\n    downstream_agent: "implement"\n' for t in texts))

    def run_gate(self, led, typ="implement"):
        p = {"session_id": "s", "cwd": self.tmp, "tool_name": "Agent", "agent_type": "main",
             "tool_input": {"subagent_type": typ, "prompt": "Execute tasks/t1/wp/01.md"}}
        return SG.step_decision(p, led.rows, F.fold(led.rows, 1000.0), 1000.0, env=self.env)[0]

    def test_yaml_claim_without_pass_row_denied(self):
        self.yaml("text of c1", "text of c2")
        led = Led()
        led.registered("c1")
        led.passed("c1", downstream="implement")
        res = self.run_gate(led)
        self.assertEqual(res.get("decision"), "deny")
        self.assertIn("text of c2", res.get("text", ""))

    def test_all_yaml_claims_pass_allows(self):
        self.yaml("text of c1")
        led = Led()
        led.passed("c1", downstream="implement")                                                 # (one `declared` row: the first one sets `downstream`)
        self.assertEqual(self.run_gate(led).get("decision"), "allow")

    def test_absent_yaml_denies_implement_and_keeps_brief_logic_for_kernel(self):
        led = Led()
        led.passed("c1", downstream="implement")                                                 # (one `declared` row: the first one sets `downstream`)
        res = self.run_gate(led)
        self.assertEqual((res.get("decision"), res.get("kind")), ("deny", "step_null_claims"))
        self.assertIn("claim_files_migrate.py", res.get("text", ""))
        k_led = Led()
        k_led.passed("c1", downstream="kernel-design-impl")
        self.assertEqual(self.run_gate(k_led, typ="kernel-design-impl").get("decision"), "allow")

    def _drifted_pass(self, kind):
        """c1 PASS then its evidence file changes (drift, unpinned); c2 is a clean PASS the brief cites (brief c1 would be the cited-claim path)."""
        ev = os.path.join(self.tmp, "mod.py")
        with open(ev, "w", encoding="utf-8") as f:
            f.write("a = 1\n")
        with open(os.path.join(self.task, "wp", "01.md"), "w", encoding="utf-8") as f:
            f.write("# WP\n## Claims\nc2\n")
        led = Led()
        led.passed("c1", downstream="implement", claim_kind=kind, evidence=("mod.py",), evidence_hash=S.evidence_hashes(["mod.py"], self.tmp))
        led.passed("c2", downstream="implement")
        with open(ev, "w", encoding="utf-8") as f:
            f.write("a = 2\n")                                                                   # the WP edits the evidence after the PASS
        return led

    def test_drifted_design_premise_pass_satisfies_null_check(self):
        """A design_premise PASS whose evidence changed (premise delivered) still satisfies its plan-file text."""
        self.yaml("text of c1", "text of c2")
        self.assertEqual(self.run_gate(self._drifted_pass("design_premise")).get("decision"), "allow")

    def test_drifted_other_kind_pass_still_waits(self):
        self.yaml("text of c1", "text of c2")
        res = self.run_gate(self._drifted_pass("other"))
        self.assertEqual((res.get("decision"), res.get("kind")), ("deny", "step_null_claims"))
        self.assertIn("c1 (PASS, evidence drifted", res.get("text", ""))

    # HOOK-CHANGE-TRIAGE: a drifted PASS with downstream none (cited an append-only check-verdicts.jsonl) denied every implement dispatch; no dispatch can cite or pin it, so the null check keeps its PASS requirement but waives the drift wait.
    def _drifted_none(self, state_pass=True):
        ev = os.path.join(self.tmp, "mod.py")
        with open(ev, "w", encoding="utf-8") as f:
            f.write("a = 1\n")
        with open(os.path.join(self.task, "wp", "01.md"), "w", encoding="utf-8") as f:
            f.write("# WP\n## Claims\nc2\n")
        led = Led()
        if state_pass:
            led.passed("c1", downstream="none", claim_kind="other", evidence=("mod.py",), evidence_hash=S.evidence_hashes(["mod.py"], self.tmp))
        else:
            led.pending("c1", downstream="none", claim_kind="other", evidence=("mod.py",), evidence_hash=S.evidence_hashes(["mod.py"], self.tmp))
        led.passed("c2", downstream="implement")
        with open(ev, "w", encoding="utf-8") as f:
            f.write("a = 2\n")
        return led

    # HOOK-CHANGE-TRIAGE hook-message-contract: _claim_step.py skips drift for a PASS with no downstream type (line 776), so the null check no longer waits on it;
    # failure was "step_null_claims deny returned for a drifted downstream-none PASS"; verdict: HOOK-WRONG;
    # evidence: _claim_step.py:776 says a downstream-none PASS is never cited or pinned, so its drift gates nothing; action: new test pins the allow after the hook fix.
    def test_drifted_downstream_none_pass_satisfies_null_check(self):
        self.yaml("text of c1", "text of c2")
        self.assertEqual(self.run_gate(self._drifted_none()).get("decision"), "allow")

    # HOOK-CHANGE-TRIAGE hook-message-contract: the waiver at _claim_step.py:777 is limited to downstream-none claims, so these denies must stay;
    # failure was "a non-PASS none claim or a drifted typed PASS must still deny with step_null_claims"; verdict: HOOK-WRONG;
    # evidence: _claim_step.py:777 keeps the drift gate whenever downstream is not None; action: guard test added to keep the hook from widening.
    def test_drifted_none_claim_not_pass_and_typed_pass_still_deny(self):
        """No-widening guard: a downstream-none claim that is not PASS, and a drifted typed PASS, still deny."""
        self.yaml("text of c1", "text of c2")
        res = self.run_gate(self._drifted_none(state_pass=False))
        self.assertEqual((res.get("decision"), res.get("kind")), ("deny", "step_null_claims"))
        res = self.run_gate(self._drifted_pass("verification_result"))
        self.assertEqual((res.get("decision"), res.get("kind")), ("deny", "step_null_claims"))
        self.assertIn("evidence drifted", res.get("text", ""))


if __name__ == "__main__":
    unittest.main()
