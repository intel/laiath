#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
The S5 extension of the reference model (MODEL_REV 25): a main Stop that takes the records of the decision carrier.
These tests pin the model rules that the production fold and `stop_decision` are compared against
(`test_claim_stop_differential.py`): counted rejections, the rejection budgets, the idempotent re-read, the fresh budget
of a hold-step decision, the headless exec skip, and the W7 rules (a step hold with no decision to take is a note, an exec message
is no block, an already_decided refusal is no block and no budget, the null-check types, the claims/*.yaml scope of a blocker).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_main_stop_model.py -v
"""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(os.path.dirname(HERE), "fixtures", "claim_audit")
if FIXTURES not in sys.path:
    sys.path.insert(0, FIXTURES)
import claim_reference_model as M  # noqa: E402

DAY = 86400


def opt(name, risk="LOW", income="FULL", cost="S", reversible=True):
    return {"option": name, "risk": risk, "income": income, "cost": cost, "reversible": reversible}


def rec(chosen="fix-full", options=None, **kw):
    return {"options": options if options is not None else [opt(chosen)], "chosen": chosen, **kw}


def failed(owner="main", **kw):
    """A FAIL claim of grade 3 (blocking class) owned by `owner`."""
    m = M.Model()
    c = m.declare(0, owner, sev=3, **kw)
    m.dispatch(1, c.cid)
    m.launch(2, c.cid)
    for seat in range(2):
        m.verdict(3 + seat, c.cid, 1, seat, "REFUTE")
    assert c.state == "FAIL"
    return m, c


class TestModelRev(unittest.TestCase):
    def test_model_rev_is_25(self):
        # HOOK-CHANGE-TRIAGE 2026-11-29: claim_reference_model.py MODEL_REV 37 to 38 (the `decided_seq` mirror);
        # failure was "37 != 38" (the rev pin); verdict: TEST-WRONG; evidence: .claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py:129;
        # action: test edited (the pin follows the bumped rev, nothing loosened).
        self.assertEqual(M.MODEL_REV, 38)                  # MODEL_REV 38 (decided_seq; 37: free seated block uncounted; 36: C9/refute/withdraw/materiality/transfer/lineage parity


class TestRejectionsAreCountedBlocks(unittest.TestCase):
    def test_r10_every_ladder_rejection_is_a_counted_block(self):
        m, c = failed()
        bad = rec("contain")                                    # blocking class with a downstream-less claim: needs text
        self.assertTrue(m.main_stop(10, records=[(c.cid, bad)]))
        self.assertEqual(m.stop_info["rejected"], [(c.cid, "containment_required")])
        self.assertEqual(c.mhold["blocks"], 1)                  # the rejection IS the first block (the notice)
        worse = rec("contain", containment="  ")
        self.assertTrue(m.main_stop(11, records=[(c.cid, worse)]))
        self.assertEqual(c.mhold["blocks"], 2)                  # one block per Stop, never two for one rejection
        self.assertEqual(c.rej, 0)                              # a hold carries its own count: the claim budget is untouched

    def test_r10_a_rejection_loop_ends_in_the_fourth_stop_expiry(self):
        m, c = failed()
        for i in range(M.HOLD_BLOCKS):
            self.assertTrue(m.main_stop(10 + i, records=[(c.cid, rec("contain", containment="c" * (i + 1)))]))
        self.assertEqual((c.state, c.mhold["blocks"]), ("AWAITING_MAIN", 3))
        self.assertTrue(m.main_stop(20, records=[(c.cid, rec("contain", containment="again"))]))   # G29: the expiry Stop has no hold block, so the new refused record is one counted block of its own
        self.assertEqual((c.state, c.cause, c.mhold), ("ORPHANED", "no-decision", None))      # expiry
        self.assertEqual(c.rej, 1)

    def test_f16b_an_already_decided_refusal_is_recorded_but_is_no_block_and_spends_no_budget(self):
        m, c = failed()
        self.assertFalse(m.main_stop(10, records=[(c.cid, rec("fix-full"))]))                    # accepted: the exec line is a message (F-16a), no block
        self.assertEqual(c.decided, "fix-full")
        outs = []
        for i in range(M.HOLD_BLOCKS + 2):
            outs.append(m.main_stop(20 + i, records=[(c.cid, rec("fix-staged", options=[opt("fix-staged")], containment=str(i)))]))
        self.assertEqual(outs, [False] * (M.HOLD_BLOCKS + 2))                                  # F-16b: an already_decided refusal is written but is no block, however often it comes
        self.assertEqual(m.stop_info["rejected"], [(c.cid, "already_decided")])                 # still listed in the Stop's info (the ledger row is written)
        self.assertEqual(c.rej, 0)                                                               # and spends no refusal budget

    def test_r10_a_rejection_naming_no_claim_spends_the_session_budget_when_no_hold_is_open(self):
        m = M.Model()
        outs = [m.main_stop(10 + i, records=[(None, {})]) for i in range(M.HOLD_BLOCKS + 1)]
        self.assertEqual(outs, [True] * M.HOLD_BLOCKS + [False])
        self.assertEqual(m.norec, M.HOLD_BLOCKS)
        m2, c = failed()
        self.assertTrue(m2.main_stop(10, records=[(None, {})]))                                # the open hold takes the block
        self.assertEqual((c.mhold["blocks"], m2.norec), (1, 0))
        m3 = M.Model()
        self.assertTrue(m3.main_stop(10, records=[(99, rec())]))                                # unknown claim: counted too
        self.assertEqual(m3.stop_info["rejected"], [(99, "unknown_claim")])

    def test_r13_a_rejected_hold_step_never_clears_the_hold(self):
        m, c = failed(critical=True, downstream="perf-type")
        self.assertTrue(m.main_stop(10))
        wrong = rec("hold-step", options=[opt("hold-step")], downstream_type="Perf-Type")
        self.assertTrue(m.main_stop(12, records=[(c.cid, wrong)]))
        self.assertEqual((c.mhold["blocks"], c.mhold_done, c.step), (2, False, {}))
        m.main_stop(13, records=[(c.cid, rec("hold-step", options=[opt("hold-step")], downstream_type="perf-type"))])
        self.assertEqual((m.stop_info["accepted"], c.mhold_done), ([(c.cid, "hold-step")], True))     # a later valid record still wins

    def test_r24_malformed_variants_each_reject_with_their_why(self):
        cases = [
            ("empty_options", {"options": [], "chosen": "fix-full"}),
            ("option_name", rec("fix-full", options=[opt("bogus")])),
            ("duplicate_option", rec("fix-full", options=[opt("fix-full"), opt("fix-full")])),
            ("enum_value", rec("fix-full", options=[opt("fix-full", risk="LOWISH")])),
            ("enum_value", rec("fix-full", options=[opt("fix-full", income="ALL")])),
            ("enum_value", rec("fix-full", options=[opt("fix-full", cost="XL")])),
            ("reversible_type", rec("fix-full", options=[opt("fix-full", reversible="yes")])),
            ("record_shape", {"options": "x", "chosen": "fix-full"}),
            ("chosen_missing", rec("contain", options=[opt("fix-full")])),
            ("winner_mismatch", rec("fix-staged", options=[opt("fix-full"), opt("fix-staged", income="PARTIAL")])),
            ("hold_step_type", rec("hold-step", options=[opt("hold-step")], downstream_type="other-type")),
            ("med_no_containment", rec("fix-full", options=[opt("fix-full", risk="MED")])),
        ]
        for why, record in cases:
            m, c = failed(downstream="perf-type")
            m.main_stop(10)
            m.main_stop(11, records=[(c.cid, record)])
            self.assertEqual(m.stop_info["rejected"], [(c.cid, why)], (why, record))
            self.assertEqual((c.state, c.mhold_done), ("AWAITING_MAIN", False), why)

    def test_r24_no_eligible_forces_hold_step_for_a_claim_with_a_downstream_only(self):
        m, c = failed(downstream="perf-type")
        high = [opt("fix-full", risk="HIGH")]
        m.main_stop(10)
        m.main_stop(11, records=[(c.cid, rec("fix-full", options=high))])
        self.assertEqual(m.stop_info["rejected"], [(c.cid, "winner_mismatch")])               # the winner is hold-step
        m.main_stop(12, records=[(c.cid, rec("hold-step", options=high, downstream_type="perf-type"))])
        self.assertEqual(m.stop_info["accepted"], [(c.cid, "hold-step")])
        m2, c2 = failed()
        m2.main_stop(10)
        m2.main_stop(11, records=[(c2.cid, rec("fix-full", options=high))])
        self.assertEqual(m2.stop_info["rejected"], [(c2.cid, "no_eligible")])


class TestAcceptance(unittest.TestCase):
    def test_a_valid_record_is_accepted_clears_the_hold_and_the_exec_line_is_a_message_not_a_block(self):
        m, c = failed()
        self.assertTrue(m.main_stop(10))
        self.assertFalse(m.main_stop(11, records=[(c.cid, rec("fix-full"))]))                    # F-16a: nothing else counted, so the Stop allows
        self.assertEqual((c.state, c.cause, c.decided, c.mhold, c.mhold_done), ("AWAITING_MAIN", "decided", "fix-full", None, True))
        self.assertEqual((m.stop_info["exec"], m.stop_info["exec_skipped"]), (1, 0))
        self.assertFalse(m.main_stop(12))                                                        # no second exec message

    def test_headless_skips_the_exec_block(self):
        m, c = failed()
        self.assertFalse(m.main_stop(10, records=[(c.cid, rec("fix-full"))], headless=True))
        self.assertEqual((m.stop_info["exec"], m.stop_info["exec_skipped"]), (0, 1))

    def test_the_same_record_is_skipped_silently_on_a_re_read(self):
        m, c = failed()
        r = rec("fix-full")
        m.main_stop(10, records=[(c.cid, r)])
        m.main_stop(11, records=[(c.cid, dict(r))])
        self.assertEqual((m.stop_info["skipped"], m.stop_info["rejected"], c.rej), (1, [], 0))

    def test_fix_unregistered_clears_the_idempotence_and_accepts_the_same_record_again(self):
        m, c = failed()
        r = rec("fix-full")
        m.main_stop(10, records=[(c.cid, r)])
        m.expire(10 + M.T_IDLE + 1)
        self.assertEqual((c.state, c.cause), ("ORPHANED", "fix-unregistered"))
        self.assertFalse(m.main_stop(m.now + 1, records=[(c.cid, r)]))                           # F-16a: accepted again, the exec line is a message
        self.assertEqual((c.state, c.cause, c.decided), ("AWAITING_MAIN", "decided", "fix-full"))

    def test_an_amendment_clears_rejection_state(self):
        m, c = failed()
        m.main_stop(10, records=[(c.cid, rec("contain"))])
        self.assertEqual(c.mhold["blocks"], 1)
        self.assertEqual(m.amend(11, c.cid, reason="fixed", text="v2"), "ok")
        self.assertEqual((c.mhold, c.mhold_done, c.rej, c.rec_seen), (None, False, 0, set()))

    def test_a_hold_step_decision_opens_a_step_hold_that_takes_no_block_while_its_claim_has_no_decision_to_take(self):
        m, c = failed(critical=True, downstream="perf-type")
        m.main_stop(10); m.main_stop(11); m.main_stop(12)                                        # the main budget is nearly spent
        self.assertEqual(c.mhold["blocks"], 3)
        self.assertFalse(m.main_stop(13, records=[(c.cid, rec("hold-step", options=[opt("hold-step")], downstream_type="perf-type"))]))   # F-16a: the exec line is no block
        self.assertEqual(c.step["perf-type"]["blocks"], 0)                                       # F08: a fresh budget
        self.assertEqual(m.stop_info["accepted"], [(c.cid, "hold-step")])
        self.assertFalse(m.main_stop(14))                                                        # F-6: the claim is decided and waits for its fix: nothing to decide, so a note
        self.assertEqual((c.step["perf-type"]["blocks"], m.stop_info["step_notes"]), (0, [(c.cid, "perf-type")]))
        self.assertFalse(m.main_stop(15))
        self.assertEqual((c.step["perf-type"]["blocks"], m.stop_info["step_notes"]), (0, []))      # once per (claim, type)

    def test_f6_a_step_hold_whose_claim_can_still_take_a_decision_blocks_and_counts(self):
        m, c = failed(critical=True, downstream="perf-type")
        self.assertEqual(m.gate(5, "perf-type"), "deny")                                         # the gate opens the step hold of a blocking claim
        self.assertEqual(c.step["perf-type"]["blocks"], 0)
        self.assertTrue(m.main_stop(10))                                                         # the claim is undecided: the hold blocks for a decision, and counts
        self.assertEqual((c.step["perf-type"]["blocks"], m.stop_info["step_notes"]), (1, []))

    def test_med_winner_with_containment_is_accepted(self):
        m, c = failed()
        m.main_stop(10, records=[(c.cid, rec("fix-full", options=[opt("fix-full", risk="MED")], containment="monitor"))])
        self.assertEqual(m.stop_info["accepted"], [(c.cid, "fix-full")])

    def test_two_records_for_one_claim_the_second_is_already_decided(self):
        m, c = failed()
        m.main_stop(10, records=[(c.cid, rec("fix-full")), (c.cid, rec("fix-staged", options=[opt("fix-staged")]))])
        self.assertEqual((m.stop_info["accepted"], m.stop_info["rejected"]), ([(c.cid, "fix-full")], [(c.cid, "already_decided")]))
        self.assertEqual(c.rej, 0)                                                               # F-16b: the refusal spends no budget

    def test_a_decision_on_a_not_decidable_claim_is_rejected(self):
        m = M.Model()
        c = m.declare(0, "main")
        m.main_stop(1, records=[(c.cid, rec())])
        self.assertEqual(m.stop_info["rejected"], [(c.cid, "not_decidable")])
        self.assertEqual(c.rej, 1)


class TestW7StepGateRules(unittest.TestCase):
    def test_f3_only_the_null_check_types_need_a_claim_of_their_own(self):
        m = M.Model()
        self.assertEqual(M.NULL_CHECK_TYPES, frozenset({"implement", "kernel-design-impl", "kernel-implement"}))
        for typ in sorted(M.NULL_CHECK_TYPES):
            self.assertEqual(m.null_check(typ), "deny-null", typ)
        for typ in ("debug", "check", "research", "perf-type"):
            self.assertEqual(m.null_check(typ), "allow", typ)

    def test_f3_a_listed_standing_pass_of_the_type_satisfies_the_null_check(self):
        m = M.Model()
        c = m.declare(0, "main", sev=1, downstream="implement")
        m.dispatch(1, c.cid)
        m.launch(2, c.cid)
        for seat in range(2):
            m.verdict(3 + seat, c.cid, 1, seat, "CONFIRM")
        self.assertEqual(c.state, "PASS")
        self.assertEqual(m.null_check("implement", [c.cid]), "allow")
        self.assertEqual(m.null_check("implement", []), "deny-null")

    def test_f4_a_blocker_holds_only_when_its_text_is_a_claim_of_the_task(self):
        m, c = failed(downstream="perf-type", text="Claim A")
        self.assertEqual(m.gate(10, "perf-type"), "deny")                                     # no claims/*.yaml: every blocker holds
        self.assertEqual(m.gate(11, "perf-type", task_claims=frozenset({M._norm("Claim  A")})), "deny")   # a claim of the task
        self.assertEqual(m.gate(12, "perf-type", task_claims=frozenset({M._norm("Another claim")})), "allow")   # another task's claim holds nothing

    def test_f4_an_amended_claim_matches_by_its_first_text_and_its_current_text(self):
        """the file keeps the text the claim was written with; the amendment replaced the claim's text, the earlier revision's text still counts."""
        m, c = failed(downstream="perf-type", text="Claim A")
        self.assertEqual(m.amend(5, c.cid, text="Claim B", reason="r"), "ok")
        self.assertEqual(m.claim_texts(c), [M._norm("Claim B"), M._norm("Claim A")])
        self.assertEqual(m.gate(10, "perf-type", task_claims=frozenset({M._norm("Claim A")})), "deny")
        self.assertEqual(m.gate(11, "perf-type", task_claims=frozenset({M._norm("Claim B")})), "deny")
        self.assertEqual(m.gate(12, "perf-type", task_claims=frozenset({M._norm("Claim C")})), "allow")

    def test_f4_a_superseding_claim_matches_by_the_text_of_its_predecessor_chain(self):
        """the file still lists the superseded PASS's text; the claim that corrects it stays a blocker, a chain with none of the file's texts does not."""
        m = M.Model()
        c0 = m.declare(0, "main", sev=1, downstream="perf-type", text="Claim A")
        m.dispatch(1, c0.cid)
        m.launch(2, c0.cid)
        for seat in range(2):
            m.verdict(3 + seat, c0.cid, 1, seat, "CONFIRM")
        self.assertEqual(c0.state, "PASS")
        c1 = m.declare(10, "main", sev=3, supersedes=c0.cid, reason="the pass was wrong", text="Claim B")
        m.dispatch(11, c1.cid)
        m.launch(12, c1.cid)
        for seat in range(2):
            m.verdict(13 + seat, c1.cid, 1, seat, "REFUTE")
        self.assertEqual((c1.state, c1.predecessor), ("FAIL", c0.cid))
        self.assertEqual(m.claim_texts(c1), [M._norm("Claim B"), M._norm("Claim A")])
        self.assertEqual(m.claim_texts(c0), [M._norm("Claim A")])
        self.assertEqual(m.gate(20, "perf-type", task_claims=frozenset({M._norm("Claim A")})), "deny")
        self.assertEqual(m.gate(21, "perf-type", task_claims=frozenset({M._norm("Claim B")})), "deny")
        self.assertEqual(m.gate(22, "perf-type", task_claims=frozenset({M._norm("Claim C")})), "allow")

    def test_f4_the_model_chain_walk_ends_at_a_cycle(self):
        m, c = failed(downstream="perf-type", text="Claim A")
        c.predecessor = c.cid
        self.assertEqual(m.claim_texts(c), [M._norm("Claim A")])


if __name__ == "__main__":
    unittest.main(verbosity=2)
