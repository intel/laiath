#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Phase A of the run-2 fix plan (round engine and hold), one test per fix:

  CAND-04  the recorder accepts a `read:` or `path:line` cite under `### Evidence examined` as well as under `### Reasoning`
  CAND-02  a fold-opened round 2 charges C4 and restarts T4 only at its first vote launch
  CAND-03  the author hold does not wait on a round with no vote seat: a free block at once, whose text says no reviewer runs
  CAND-13  a reviewer launch whose header names more ids than the prompt has blocks is refused with a text that says so

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_phase_a_round_engine.py -v
"""
from __future__ import annotations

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
import _claim_fold as F  # noqa: E402
import _claim_record as REC  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402
from test_claim_author_decision import OWNER, T0, Led, decide, ret  # noqa: E402

VOTE = dict(revision=1, launcher="claim-audit-dispatcher", vote=True)


def report(evidence, reasoning):
    return (f"### Claim Review Verdict\n\n### Claim ID: c1\n\n### Claim (as received)\nthe cache is bounded\n\n"
            f"### Evidence examined\n{evidence}\n\n### Verdict\nCONFIRM\n\n### Reasoning\n{reasoning}\n")


def verdict_of(text):
    sec = R.parse_reviewer_report(text, ("c1",))[0]
    return REC.verdict_data(sec, 1, 1, "s0", True, "haiku")


class TestCand04CitePlacement(unittest.TestCase):
    def test_a_cite_under_evidence_or_reasoning_counts(self):
        for ev, why in (("- `cache.py:41`: the bound is checked", "the bound holds"),
                        ("- the file", "cache.py:41 shows the bound"),
                        ("- read:cache.py:30-50: the bound", "the bound holds")):
            with self.subTest(evidence=ev):
                d = verdict_of(report(ev, why))
                self.assertEqual(d["verdict"], "CONFIRM")

    def test_no_cite_anywhere_is_insufficient(self):
        d = verdict_of(report("- the cache module", "the bound holds"))
        self.assertEqual((d["verdict"], d.get("unparsed")), ("INSUFFICIENT", True))

    def test_the_reason_stays_the_reasoning_text_only(self):
        d = verdict_of(report("- `cache.py:41`: x", "the bound holds"))
        self.assertEqual(d["reason"], "the bound holds")

    def test_the_prompt_names_the_accepted_places(self):
        with open(os.path.join(HERE, "..", "..", "..", "agents", "claim-reviewer.md"), encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("accepts a cite under Evidence examined or Reasoning", text)


class TestCand02Round2Charge(unittest.TestCase):
    def led_no_quorum(self):
        led = Led().pending("c1")
        led.verdicts("c1", T0 + 2, ["INSUFFICIENT", "INSUFFICIENT", "INSUFFICIENT"])
        return led

    def test_an_empty_round_2_costs_nothing(self):
        f = F.fold(self.led_no_quorum().rows, T0 + 10)
        self.assertEqual((f.claims["c1"].state, f.claims["c1"].round), ("PENDING", 2))
        self.assertEqual(f.rounds_by_owner.get(OWNER), 1)               # the round 1 charge only
        self.assertEqual(f.hold_state(OWNER)["opened"], T0 + 1)

    def test_an_empty_round_2_that_expires_is_never_charged(self):
        f = F.fold(self.led_no_quorum().rows, T0 + 10 + S.const("T2_round_s") + 5)
        self.assertEqual(f.claims["c1"].state, "UNRESOLVED")
        self.assertEqual(f.rounds_by_owner.get(OWNER), 1)

    def test_the_first_vote_launch_pays_once(self):
        led = self.led_no_quorum()
        led.add("reviewer_launched", "c1", T0 + 4, OWNER, round=2, **VOTE)
        led.add("reviewer_launched", "c1", T0 + 4, OWNER, round=2, **VOTE)
        f = F.fold(led.rows, T0 + 10)
        self.assertEqual(f.rounds_by_owner.get(OWNER), 2)

    def test_a_non_vote_launch_pays_nothing(self):
        led = self.led_no_quorum()
        led.add("reviewer_launched", "c1", T0 + 4, OWNER, round=2, revision=1, launcher="main", vote=False)
        f = F.fold(led.rows, T0 + 10)
        self.assertEqual(f.rounds_by_owner.get(OWNER), 1)

    def test_round_1_is_charged_at_dispatch_as_before(self):
        f = F.fold(Led().pending("c1").rows, T0 + 5)
        self.assertEqual(f.rounds_by_owner.get(OWNER), 1)


class TestCand03IdleRoundHold(unittest.TestCase):
    def test_a_round_with_no_vote_seat_is_a_counted_block_at_once(self):
        led = Led().registered("c1").add("dispatched", "c1", T0 + 1, OWNER, round=1)
        res, specs = decide(led, ret(), now=T0 + 60)
        self.assertEqual((res["decision"], res["kind"], res["free"]), ("block", "author-round-idle", False))
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json author-round-idle cause reworded;
        # failure was "'no reviewer is running' not found in 'claim-author-hold: blocked (author-round-"; verdict: TEST-WRONG;
        # evidence: claim_schema.json:67; action: test edited.
        self.assertIn("no reviewer was launched", res["reason"])
        self.assertIn("claim-audit-dispatcher", res["reason"])
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json author-round-idle fix drops the sleep clause (RC12 owns it);
        # failure was "(next assertion after the cause)"; verdict: TEST-WRONG;
        # evidence: RC12, claim_schema.json:67; action: test edited.

    def test_a_round_with_a_vote_seat_still_waits(self):
        led = Led().pending("c1")
        res, _ = decide(led, ret(), now=T0 + 60)
        self.assertEqual(res["decision"], "wait")

    def test_an_empty_round_2_after_no_quorum_is_a_counted_block(self):
        led = Led().pending("c1")
        led.verdicts("c1", T0 + 2, ["INSUFFICIENT", "INSUFFICIENT", "INSUFFICIENT"])
        res, _ = decide(led, ret(), now=T0 + 60)
        self.assertEqual((res["decision"], res["kind"], res["free"]), ("block", "author-round-idle", False))

    def test_the_idle_block_is_counted_against_c1(self):
        led = Led().registered("c1").add("dispatched", "c1", T0 + 1, OWNER, round=1)
        _, specs = decide(led, ret(), now=T0 + 60)
        blk = [s for s in specs if s[0] == "hold_block"][0]
        self.assertEqual((blk[3]["n"], blk[3]["idle"]), (1, True))


class TestCand13HeaderDetail(unittest.TestCase):
    def test_more_ids_than_blocks_is_named(self):
        led = Led()
        for cid in ("c1", "c2", "c3"):
            led.registered(cid)
        f = F.fold(led.rows, T0 + 5)
        one_block = R.reviewer_prompt([f.dossier("c1")], 1)
        prompt = one_block.replace("claim_ids: c1", "claim_ids: c1,c2,c3", 1)
        kind, detail = R.check_launch(prompt, f)
        self.assertEqual(kind, "header")
        self.assertIn("3 claim id(s)", detail)
        self.assertIn("1 claim block(s)", detail)

    def test_a_malformed_header_keeps_the_generic_text(self):
        kind, detail = R.check_launch("not a header", F.fold([], T0))
        self.assertEqual((kind, detail), ("header", "claim_ids/round header or claim block line is malformed"))


if __name__ == "__main__":
    unittest.main()
