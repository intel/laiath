#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
W7 batch B1 of the main Stop (rows R1-w7wa-4 to R1-w7wa-8), one test group per row, each of which fails with its fix reverted (`revert-proof.py`):

  R1-w7wa-4 (R1-w7design-5, F-6)   a step hold with no open decision is told in a note (an allow), once per claim and type; with a decision open it blocks
  R1-w7wa-5 (R1-w7design-10, F-16) an accepted decision (exec) is a message that blocks nothing
  R1-w7wa-6 (R1-w7design-10, F-16) a refusal `already_decided` is not counted as a block
  R1-w7wa-7 (R1-w7design-5, F-6)   the hold texts name both ends of the hold (C3 blocks, T3 seconds)
  R1-w7wa-8 (R1-w7design-4, F-5e)  `hold_expired` of a step hold carries the cause the fold accepts (`c3`)
  R2-w7review2a-4                  a Stop whose refusals are all `already_decided` heads them with `block_text.rejected_told` (nothing to resend), else `rejected`

Run with:
    python3 .claude/hooks/tests/claim_audit/test_w7_b1_stop.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_w7_b1_stop.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import sys
import time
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
import _claim_schema as S  # noqa: E402
from test_claim_author_decision import Led  # noqa: E402
from test_claim_main_stop import (  # noqa: E402
    AUTHOR, C3, MAIN, T0, blocks, carrier, held, kinds, rec, rows_of, run, step_blocks, step_dec, step_led, stop, two_failed)

HOLD_NOTE = "- claim c1 (REGISTERED): dispatch of dstream-a is held; its audit is pending, no decision is asked"


class Base(unittest.TestCase):
    def assertAllowNote(self, res, part):
        self.assertEqual((res["decision"], res.get("kind")), ("allow", None), res)
        self.assertNotIn("reason", res)
        self.assertIn(part, res.get("notes", ""), res)


class TestStepHoldNote(Base):
    """R1-w7wa-4: no decision to take, no block."""

    def test_no_decision_open_gives_an_allow_and_a_note_and_the_hold_stays(self):
        led = step_led()
        res, specs, fold = run(led, now=T0 + 10)
        self.assertAllowNote(res, HOLD_NOTE)
        self.assertEqual(step_blocks(specs), [])
        self.assertEqual(blocks(specs), [])
        self.assertEqual(fold.claims["c1"].step["dstream-a"]["state"], "open")      # the step gate still denies: the hold is not released by the note

    def test_decision_open_still_blocks_and_counts(self):
        res, specs, _f = run(step_dec(), now=T0 + 10)
        self.assertEqual(res["decision"], "block", res)
        self.assertIn("[step_hold]", res["reason"])
        self.assertEqual(step_blocks(specs), [{"target": "dstream-a", "n": 1, "cause": "step_hold", "headless": False}])

    def test_the_note_is_told_once_per_claim_and_type(self):
        led = step_led()
        res, specs, _f = run(led, now=T0 + 10)
        self.assertEqual(len(rows_of(specs, "research_row")), 1)
        res2, specs2, _f = run(led, now=T0 + 11)
        self.assertEqual(res2["decision"], "allow", res2)
        self.assertNotIn(HOLD_NOTE, res2.get("notes", ""))
        self.assertEqual(rows_of(specs2, "research_row"), [])

    def test_a_hold_reopened_by_a_hold_step_decision_is_noted_again(self):
        """R1-w7fixa-6: once per HOLD, not once per claim and type for the whole ledger: the hold a `hold-step` decision reopens has its own note."""
        led = Led().registered("c1", T0, MAIN, downstream="dstream-a", critical=True)
        led.add("hold_opened_step", "c1", T0 + 2, MAIN, type="dstream-a", source="deny")
        res, specs, _f = run(led, now=T0 + 10)
        self.assertAllowNote(res, HOLD_NOTE)                                        # the first hold: the audit is pending
        self.assertEqual(len(rows_of(specs, "research_row")), 1)
        led.add("dispatched", "c1", T0 + 11, MAIN, round=1)
        led.add("reviewer_launched", "c1", T0 + 11, MAIN, round=1, revision=1, launcher="claim-audit-dispatcher", vote=True)
        led.verdicts("c1", T0 + 12, ["REFUTE", "REFUTE"], sev=2, owner=MAIN)
        run(led, now=T0 + 20)                                                       # the claim failed: a decision is open, the hold blocks (no note)
        r = rec("c1", "hold-step", options=[{"option": "hold-step", "risk": "LOW", "income": "FULL", "cost": "S", "reversible": True}],
                downstream_type="dstream-a")
        res, specs, fold = run(led, carrier(r), now=T0 + 601)
        self.assertEqual(fold.claims["c1"].step["dstream-a"]["opened"], T0 + 601)    # a fresh hold
        res, specs, _f = run(led, now=T0 + 610)
        self.assertAllowNote(res, "- claim c1 (AWAITING_MAIN): dispatch of dstream-a is held; its fix is awaited, no decision is asked")
        self.assertEqual(len([r for r in led.rows if r.get("kind") == "research_row" and str((r.get("data") or {}).get("reason", "")).startswith("step hold noted")]), 2)

    def test_a_decided_claim_in_its_fix_wait_gets_the_fix_awaited_note(self):
        led = held(Led().fail("c1", 2, T0, MAIN, critical=True, downstream="dstream-a"))
        run(led, carrier(rec("c1")), now=T0 + 601)
        led.add("hold_opened_step", "c1", T0 + 603, MAIN, type="dstream-a", source="deny")
        res, _specs, _f = run(led, now=T0 + 610)
        self.assertAllowNote(res, "- claim c1 (AWAITING_MAIN): dispatch of dstream-a is held; its fix is awaited, no decision is asked")


class TestExecNote(Base):
    """R1-w7wa-5: an accepted decision tells the main thread what to carry out, and blocks nothing."""

    def test_accepted_decision_is_an_allow_with_an_exec_note(self):
        led = held()
        res, specs, _f = run(led, carrier(rec("c1")), now=T0 + 601)
        self.assertAllowNote(res, "[exec]")
        self.assertEqual(len(rows_of(specs, "exec_block")), 1)
        self.assertEqual(blocks(specs), [])

    def test_a_rejected_record_beside_an_accepted_one_still_blocks_with_both_sections(self):
        led = two_failed()
        run(led)
        bad = rec("c2", "fix-staged", options=[{"option": "fix-full", "risk": "LOW", "income": "FULL", "cost": "S", "reversible": True},
                                               {"option": "fix-staged", "risk": "LOW", "income": "FULL", "cost": "M", "reversible": True}])
        res, _specs, _f = run(led, carrier(rec("c1"), bad), now=T0 + 601)
        self.assertEqual((res["decision"], res.get("kind")), ("block", "rejected"), res)
        self.assertIn("[exec]", res["reason"])


class TestAlreadyDecidedNotCounted(Base):
    """R1-w7wa-6: a repeated decision of a decided claim is refused, but the refusal is no block."""

    def test_second_decision_gives_no_main_block_and_no_rejected_count(self):
        led = held()
        run(led, carrier(rec("c1", "fix-full")), now=T0 + 601)
        res, specs, fold = run(led, carrier(rec("c1", "fix-staged")), now=T0 + 602)
        self.assertEqual([(s[1], s[3]["why"]) for s in rows_of(specs, "ladder_rejected")], [("c1", "already_decided")])
        self.assertEqual(blocks(specs), [])
        self.assertEqual(fold.claims["c1"].rej, 0)
        self.assertEqual(res["decision"], "allow", res)

    def test_the_refusal_is_told_in_the_allow_with_the_rejected_text(self):
        """R1-w7fixa-2: an uncounted refusal is not silent: the allow carries its `[rejected]` line and the text that says it is not counted."""
        led = held()
        run(led, carrier(rec("c1", "fix-full")), now=T0 + 601)
        res, _specs, _f = run(led, carrier(rec("c1", "fix-staged")), now=T0 + 602)
        self.assertEqual(res["decision"], "allow", res)
        notes = res.get("notes", "")
        self.assertIn("[rejected]", notes)
        self.assertIn("already_decided", notes)
        self.assertIn(" ".join(S.schema()["block_text"]["rejected_told"]), notes)

    def test_an_already_decided_only_refusal_says_nothing_is_to_resend(self):
        """R2-w7review2a-4: the head of a Stop whose refusals are all `already_decided` is the `rejected_told` text (told, not counted, the decision stands), never the
        `rejected` text that asks for the whole block again; the text is the same in an allow and in a block of another claim."""
        told = " ".join(S.schema()["block_text"]["rejected_told"])
        resend = "send the whole claim-decisions block again"
        self.assertNotEqual(told, " ".join(S.schema()["block_text"]["rejected"]))
        self.assertIn("nothing to resend", told)
        led = held()
        run(led, carrier(rec("c1", "fix-full")), now=T0 + 601)
        res, _specs, _f = run(led, carrier(rec("c1", "fix-staged")), now=T0 + 602)
        self.assertEqual(res["decision"], "allow", res)
        self.assertIn("[rejected] " + told, res["notes"])
        self.assertNotIn(resend, res["notes"])
        led = two_failed()
        run(led)
        run(led, carrier(rec("c1")), now=T0 + 601)
        res, _specs, _f = run(led, carrier(rec("c1", "fix-staged")), now=T0 + 602)      # c2 still needs its decision: the Stop blocks for it, the refusal is told
        self.assertEqual(res["decision"], "block", res)
        self.assertIn("[rejected] " + told, res["reason"])
        self.assertNotIn(resend, res["reason"])

    def test_a_counted_refusal_beside_an_already_decided_one_keeps_the_rejected_text(self):
        """R2-w7review2a-4: any other refusal in the Stop keeps the `rejected` head (a counted refusal asks for the corrected block)."""
        led = two_failed()
        run(led)
        run(led, carrier(rec("c1")), now=T0 + 601)
        bad = rec("c2", "fix-staged", options=[{"option": "fix-full", "risk": "LOW", "income": "FULL", "cost": "S", "reversible": True},
                                               {"option": "fix-staged", "risk": "LOW", "income": "FULL", "cost": "M", "reversible": True}])
        res, _specs, _f = run(led, carrier(rec("c1", "fix-staged"), bad), now=T0 + 602)
        self.assertEqual((res["decision"], res.get("kind")), ("block", "rejected"), res)
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json text.rejected NEXT now says resend only the refused claims;
        # failure was "[rejected] <cause fix> not found" (the longer fix wrapped the DETAIL line past 400 B); verdict: HOOK-WRONG;
        # evidence: SID-009 M1 single-line DETAIL head, _claim_schema.py HOOK_LINE_MAX_BYTES; action: hook fixed (text shortened to one line), assertion kept.
        self.assertIn("[rejected] " + " ".join(S.schema()["block_text"]["rejected"]), res["reason"])
        self.assertNotIn(" ".join(S.schema()["block_text"]["rejected_told"]), res["reason"])

    def test_a_different_refusal_is_still_counted(self):
        led = Led().passed("c1", T0, MAIN).pending("c2", T0, MAIN)          # a PASS claim takes no decision: refused `not_decidable`
        res, specs, fold = run(led, carrier(rec("c1")), now=T0 + 100)
        self.assertEqual(res["decision"], "block", res)
        self.assertEqual(len(blocks(specs)), 1)
        self.assertEqual(fold.claims["c1"].rej, 1)


class TestHoldTextsNameBothEnds(Base):
    """R1-w7wa-7: the C3 blocks end and the T3 seconds end are both in the texts of the step hold."""

    def texts(self):
        with open(os.path.join(HOOKS_DIR, "claim_schema.json"), encoding="utf-8") as f:       # the raw file: the placeholders, not the rendered numbers
            sc = json.load(f)
        return {"deny step_hold": " ".join(sc["deny_text"]["step_hold"]), "deny step_wait": " ".join(sc["deny_text"]["step_wait"]),
                "block step_hold": " ".join(sc["block_text"]["step_hold"])}

    def test_each_text_names_the_ends_that_apply_to_it(self):
        """R1-w7fixa-4: a hold that takes no decision takes no main block, so only the texts of a counted hold name the C3 blocks; every text names the T3 seconds
        (the step_wait and step_note holds end by seconds only, and an irreversible one never)."""
        for name, txt in self.texts().items():
            with self.subTest(text=name):
                self.assertIn("{const:T3_hold_step_s}", txt)
                if name in ("deny step_hold", "block step_hold"):
                    self.assertIn("{const:C3_main_blocks}", txt)
                    self.assertIn("whichever comes first", txt)
                else:
                    self.assertNotIn("{const:C3_main_blocks}", txt)
                    self.assertNotIn("whichever comes first", txt)

    # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG: the `step_note` block_text key is removed (a note that asks nothing); its pin test is dropped.
    def test_the_block_text_is_rendered_with_both_numbers_and_the_note_text_exists(self):
        res, _specs, _f = run(step_dec(), now=T0 + 10)
        self.assertIn(f"{C3} blocks", res["reason"])
        self.assertIn(f"{S.const('T3_hold_step_s')} seconds", res["reason"])
        self.assertNotIn("step_note", S.schema()["block_text"])

    def test_fa2_hold_lines_print_the_end_time(self):
        """FA2: the step-hold block line and the step-note line print the wall-clock end of the hold (opened + T3, UTC) for a reversible claim,
        and the irreversible suffix for an irreversible one."""
        for name, mk in (("block", step_dec), ("note", step_led)):
            with self.subTest(line=name, claim="reversible"):
                led = mk()
                opened = F.fold(led.rows, T0 + 10).claims["c1"].step["dstream-a"]["opened"]
                end = time.strftime("%H:%M:%S", time.gmtime(opened + S.const("T3_hold_step_s")))
                res, _specs, _f = run(led, now=T0 + 10)
                text = res["reason"] if name == "block" else res["notes"]
                self.assertIn(f"; the hold ends by {end} UTC at the latest", text)
                self.assertNotIn("; irreversible: the dispatch stays denied", text)
            with self.subTest(line=name, claim="irreversible"):
                res, _specs, _f = run(mk(irrev=True), now=T0 + 10)
                text = res["reason"] if name == "block" else res["notes"]
                self.assertIn("; irreversible: the dispatch stays denied until the claim closes", text)
                self.assertNotIn("the hold ends by", text)

    def test_block_text_names_the_irreversible_exception(self):
        """FA8: the step_hold block text names the irreversible exception, as the step_note text does."""
        self.assertIn("an irreversible one stays denied until the claim closes", self.texts()["block step_hold"])
        res, _specs, _f = run(step_dec(), now=T0 + 10)
        self.assertIn("an irreversible one stays denied until the claim closes", res["reason"])


class TestHoldExpiredCause(Base):
    """R1-w7wa-8: the C3 end of a step hold writes `hold_expired` with a cause the fold accepts."""

    def test_c3_end_writes_the_cause_the_fold_reads(self):
        led = step_dec(owner=AUTHOR)
        for i in range(C3):
            run(led, now=T0 + 10 + i)
        res, specs, fold = run(led, now=T0 + 20)
        self.assertEqual(res["decision"], "allow", res)
        self.assertEqual([s[3] for s in rows_of(specs, "hold_expired")], [{"type": "dstream-a", "cause": "c3"}])
        self.assertEqual(fold.claims["c1"].step["dstream-a"]["state"], "released")        # the fold read the row: it did not ignore the cause

    def test_the_t3_end_keeps_its_own_cause(self):
        led = step_led()
        _res, specs = stop(led, now=T0 + 2 + S.const("T3_hold_step_s") + 5)
        self.assertEqual([s[3]["cause"] for s in rows_of(specs, "hold_expired")], ["t3"])


if __name__ == "__main__":
    unittest.main()
