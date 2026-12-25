#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
W7 batch B6 of the registration gate (row R1-w7wa-9), each test of which fails with its fix reverted (`revert-proof.py`):

  R1-w7wa-9 (R1-w7design-12, F-18) a refused `supersedes` names its own cause: the target is not a PASS, is not yours, already has a successor, or names no claim
  entry deny variant: an `entry` refusal whose every entry problem is `downstream_agent unknown` (null, blank, an unknown string) says: use a known agent type or `none`

Run with:
    python3 .claude/hooks/tests/claim_audit/test_w7_b6_gate.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_w7_b6_gate.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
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
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
from test_claim_gate_decision import NOW, OWNER, Led, agent, decide, entry, kinds, skill  # noqa: E402

CAUSES = {
    "supersedes_not_pass": "the supersede target is not a PASS.",
    "supersedes_not_yours": "the supersede target is a PASS of another agent.",
    "supersedes_has_successor": "the supersede target already has a successor.",
    "supersedes": "the supersede target names no claim of this session.",
}


def passed(led, cid="c1", owner=OWNER):
    led.declare(cid, "l" + cid, owner=owner, text="text of " + cid).dispatch(cid)
    for seat in ("s0", "s1", "s2"):
        led.add("verdict", cid, owner=owner, round=1, seat=seat, verdict="CONFIRM", prompt_ok=True, revision=1)
    return led


def sup(target, label="l9", text="the follow-up claim"):
    return entry(label=label, claim=text, supersedes=target, reason_pass_wrong="it was wrong")


class TestSupersedesCauses(unittest.TestCase):
    def assertCause(self, res, key):
        self.assertEqual((res["decision"], res["kind"]), ("deny", "supersedes"), res)
        self.assertIn(CAUSES[key], res["text"])
        for other, sentence in CAUSES.items():
            if other != key:
                self.assertNotIn(sentence, res["text"], other)

    def test_a_target_that_is_not_a_pass(self):
        led = Led().declare().dispatch()                                             # PENDING
        res, specs = decide(skill([sup("c1")]), led)
        self.assertCause(res, "supersedes_not_pass")
        self.assertEqual(kinds(specs), ["reg_denied"])

    def test_a_pass_of_another_agent_for_a_subagent_caller(self):
        led = passed(Led(), owner="s1:a9")
        res, _specs = decide(agent([sup("c1")], agent_id="a1"), led)
        self.assertCause(res, "supersedes_not_yours")

    def test_the_main_thread_may_supersede_a_pass_of_another_agent(self):
        led = passed(Led(), owner="s1:a9")
        res, specs = decide(skill([sup("c1")]), led)
        self.assertEqual((res["kind"], kinds(specs)), ("superseded", ["declared", "pass_superseded"]))

    def test_a_target_that_already_has_a_successor(self):
        led = passed(Led())
        res, specs = decide(skill([sup("c1")]), led)
        self.assertEqual(res["kind"], "superseded", res)
        led.rows = L.pseudo_rows(led.rows, specs, NOW)
        res2, _specs = decide(skill([sup("c1", label="l10", text="a second follow-up")]), led)
        self.assertCause(res2, "supersedes_has_successor")

    def test_a_target_that_names_no_claim_keeps_the_kind_sentence(self):
        res, _specs = decide(skill([sup("c99")]), passed(Led()))
        self.assertCause(res, "supersedes")


class TestSupersedesTextKeys(unittest.TestCase):
    def test_the_variant_keys_are_listed_and_have_a_cause_and_a_fix_sentence(self):
        with open(os.path.join(HOOKS_DIR, "claim_schema.json"), encoding="utf-8") as f:
            sc = json.load(f)
        # HOOK-CHANGE-TRIAGE entry-deny-variant: _claim_schema.py/claim_schema.json gained the entry_downstream_agent deny_text variant; failure was "deny_text_variants == [4 ids]"; verdict: TEST-WRONG; evidence: claim_schema.json deny_text_variants (the list pin must name the new variant, no decision changed); action: test edited.
        self.assertEqual(sc["deny_text_variants"], ["supersedes_not_pass", "supersedes_not_yours", "supersedes_has_successor", "entry_evidence_outside_root", "entry_downstream_agent"])
        for key in sc["deny_text_variants"]:
            with self.subTest(key=key):
                self.assertEqual(len(sc["deny_text"][key]), 2)


class TestEntryDownstreamAgentVariant(unittest.TestCase):
    """Entry deny variant: the `entry` deny NEXT names `downstream_agent` when that is the only entry problem; the kind and `reg_denied_kinds` stay."""

    def lines(self, res):
        ls = res["text"].split("\n")
        return ls[0].split(" \u2014 ", 1)[1], ls[1]

    # HOOK-CHANGE-TRIAGE entry-deny-variant: _claim_schema.py entry refusal names downstream_agent when it is the only entry problem; failure was "none (new coverage)"; verdict: ADDED; evidence: claim_schema.json deny_text.entry_downstream_agent, _claim_schema.py problem_kind; action: test added.
    def test_a_null_downstream_agent_is_worded_by_its_variant(self):             # batch A
        res, specs = decide(skill([entry(downstream_agent=None)]))
        self.assertEqual((res["decision"], res["kind"]), ("deny", "entry"), res)
        cause, fix = S.schema()["deny_text"]["entry_downstream_agent"]
        self.assertEqual(self.lines(res), (cause, "NEXT: " + fix))
        self.assertIn("downstream_agent unknown", res["text"])
        self.assertEqual(kinds(specs), ["reg_denied"])

    # HOOK-CHANGE-TRIAGE entry-deny-variant: same change as the mark above (entry deny variant); failure was "none (new coverage)"; verdict: ADDED; evidence: claim_schema.json deny_text.entry_downstream_agent, _claim_schema.py problem_kind; action: test added.
    def test_another_entry_problem_keeps_the_generic_sentence(self):             # batch B
        res, specs = decide(skill([entry(downstream_agent=None, claim_kind="nonsense", evidence=["/opt/ref/src/file.cpp:1"])]))
        self.assertEqual((res["decision"], res["kind"]), ("deny", "entry"), res)
        cause, fix = S.schema()["deny_text"]["entry"]
        self.assertEqual(self.lines(res), (cause, "NEXT: " + fix))
        self.assertEqual(kinds(specs), ["reg_denied"])

    # HOOK-CHANGE-TRIAGE entry-deny-variant: same change as the mark above (entry deny variant); failure was "none (new coverage)"; verdict: ADDED; evidence: claim_schema.json deny_text.entry_downstream_agent, _claim_schema.py problem_kind; action: test added.
    def test_none_and_a_known_type_are_accepted_and_an_unknown_string_gets_the_variant(self):      # batch C
        for ok in ("none", "check"):
            with self.subTest(downstream_agent=ok):
                self.assertEqual(S.validate_claim(entry(downstream_agent=ok)), [])
                res, specs = decide(skill([entry(downstream_agent=ok)]))
                self.assertEqual((res["kind"], kinds(specs)), ("registered", ["declared"]), res)
        res, specs = decide(skill([entry(downstream_agent="main")]))
        self.assertEqual((res["decision"], res["kind"]), ("deny", "entry"), res)
        cause, fix = S.schema()["deny_text"]["entry_downstream_agent"]
        self.assertEqual(self.lines(res), (cause, "NEXT: " + fix))
        self.assertEqual(kinds(specs), ["reg_denied"])

    # HOOK-CHANGE-TRIAGE entry-deny-variant: same change as the mark above (entry deny variant); failure was "none (new coverage)"; verdict: ADDED; evidence: claim_schema.json deny_text.entry_downstream_agent, _claim_schema.py problem_kind; action: test added.
    def test_no_new_deny_kind(self):
        sc = S.schema()
        self.assertNotIn("entry_downstream_agent", sc["reg_denied_kinds"])
        self.assertEqual(S.problem_kind("downstream_agent unknown: use `none`"), "entry")


if __name__ == "__main__":
    unittest.main()
