#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
The fold rules and the lazy rows S5 adds (the pure parts under `stop_decision`): the guards of `discuss` and `hold_expired`, the
decision carrier rows (`decision`, `ladder_rejected`) and their re-read key, the reset of an episode (amendment, T1 exit), the
rejection budgets of `main_block` target `reject`, and `lazy_step_specs` / `write_due_rows` (back-dated, once, for the right causes).
The model differential (`test_claim_stop_differential.py`) covers the traces; these tests pin the single rules by name.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_s5_fold.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_s5_fold.py

No external dependencies -- stdlib only.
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
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
from test_claim_author_decision import Led  # noqa: E402

MAIN = "s1:main"
T0 = 10_000.0
T1 = S.const("T1_idle_s")
T3 = S.const("T3_hold_step_s")
C3 = S.const("C3_main_blocks")
AT = T0 + 600
DEC = {"chosen": "fix-full", "winner": "fix-full", "accepted_risk": False, "forced": False, "containment": "", "revisit": "",
       "downstream_type": None, "options": [], "rec_hash": "a" * 16}


def failed(**kw):
    return Led().fail("c1", 2, T0, MAIN, **kw)


def handed(led, at=AT):
    """c1 handed to main with its hold open (what the first Stop writes)."""
    led.add("handed_to_main", "c1", at, MAIN, cause="main-stop", claims=["c1"])
    led.add("hold_opened_main", "c1", at, MAIN, state="AWAITING_MAIN")
    return led


def block(led, n, at, target="main"):
    return led.add("main_block", "c1", at, MAIN, target=target, n=n, cause="reminder", headless=False)


def fold(led, now=AT + 10):
    return F.fold(led.rows, now).claims["c1"]


class TestMainRows(unittest.TestCase):
    def test_discuss_c3_needs_a_hold_that_used_its_blocks(self):
        led = handed(failed())
        for n in range(1, C3):
            block(led, n, AT + n)
        led.add("discuss", "c1", AT + 5, MAIN, cause="c3")
        c = fold(led)
        self.assertEqual((c.state, c.mhold["blocks"], c.mhold_done), ("AWAITING_MAIN", C3 - 1, False))     # one block short: ignored
        block(led, C3, AT + 6)
        led.add("discuss", "c1", AT + 7, MAIN, cause="c3")
        c = fold(led)
        self.assertEqual((c.state, c.cause, c.mhold, c.mhold_done), ("ORPHANED", "no-decision", None, True))

    def test_discuss_of_another_cause_or_without_a_hold_changes_nothing(self):
        for data in ({"cause": "x"}, {"cause": None}, {}, {"cause": ["c3"]}):
            led = handed(failed())
            for n in range(1, C3 + 1):
                block(led, n, AT + n)
            led.add("discuss", "c1", AT + 9, MAIN, **data)
            self.assertEqual(fold(led).state, "AWAITING_MAIN", data)
        led = failed()
        led.add("discuss", "c1", AT, MAIN, cause="c3")
        self.assertEqual(fold(led).state, "FAIL")
        led = failed()
        led.add("discuss", "ghost", AT, MAIN, cause="c3")
        self.assertEqual(F.fold(led.rows, AT).claims["c1"].state, "FAIL")

    def test_a_block_counts_only_for_its_open_hold(self):
        led = failed()
        block(led, 1, AT)                                                    # no hold yet
        self.assertIsNone(fold(led).mhold)
        handed(led, AT + 1)
        block(led, 1, AT + 2)
        self.assertEqual(fold(led).mhold["blocks"], 1)
        led.add("main_block", "c1", AT + 3, MAIN, target="dstream-a", n=1, cause="step_hold", headless=False)      # no step hold of that type
        self.assertEqual(fold(led).mhold["blocks"], 1)
        led.add("main_block", "ghost", AT + 3, MAIN, target="main", n=1, cause="reminder", headless=False)
        led.add("main_block", "c1", AT + 3, MAIN, target=5, n=1, cause="reminder", headless=False)
        self.assertEqual(fold(led).mhold["blocks"], 1)

    def test_a_block_does_not_restart_t1(self):
        led = handed(failed())
        before = fold(led).last_ts
        block(led, 1, AT + 500)
        self.assertEqual(fold(led, AT + 600).last_ts, before)

    def test_reject_blocks_spend_the_claim_budget_even_after_the_claim_closed(self):
        led = failed()
        for n in (1, 2):
            led.add("main_block", "c1", AT + n, MAIN, target="reject", n=n, cause="rejected", headless=False)
        self.assertEqual(fold(led).rej, 2)
        led.add("decision", "c1", AT + 3, MAIN, **{**DEC, "chosen": "defer"})
        led.add("main_block", "c1", AT + 4, MAIN, target="reject", n=3, cause="rejected", headless=False)
        self.assertEqual(fold(led, AT + 20).rej, 3)                          # the budget lives on after the claim closed (no loop)

    def test_a_reject_block_with_no_claim_spends_the_session_budget(self):
        led = failed()
        for n in (1, 2):
            led.add("main_block", None, AT + n, MAIN, target="reject", n=n, cause="rejected", headless=False)
        self.assertEqual(F.fold(led.rows, AT + 5).norec, 2)

    def test_decision_and_rejection_rows_record_their_hash_only_when_it_is_text(self):
        led = handed(failed())
        led.add("ladder_rejected", "c1", AT + 1, MAIN, why="winner_mismatch", winner="fix-full", state="AWAITING_MAIN", rec_hash="b" * 16)
        led.add("ladder_rejected", "c1", AT + 2, MAIN, why="winner_mismatch", winner="fix-full", state="AWAITING_MAIN", rec_hash=7)
        led.add("ladder_rejected", "c1", AT + 3, MAIN, why="winner_mismatch", winner="fix-full", state="AWAITING_MAIN")
        self.assertEqual(fold(led).rec_seen, {"b" * 16})
        led.add("decision", "c1", AT + 4, MAIN, **DEC)
        self.assertEqual(fold(led).rec_seen, {"a" * 16, "b" * 16})

    def test_only_a_decidable_claim_takes_a_decision_once(self):
        led = handed(failed())
        led.add("decision", "c1", AT + 1, MAIN, **DEC)
        c = fold(led)
        self.assertEqual((c.decided, c.mhold, c.mhold_done, c.state, c.cause), ("fix-full", None, True, "AWAITING_MAIN", "decided"))
        led.add("decision", "c1", AT + 2, MAIN, **{**DEC, "chosen": "fix-staged"})
        self.assertEqual(fold(led).decided, "fix-full")                      # the second one is audit only
        reg = Led().registered("c1", T0, MAIN)
        reg.add("decision", "c1", AT, MAIN, **DEC)
        self.assertEqual((fold(reg).state, fold(reg).decided), ("REGISTERED", ""))


class TestEpochs(unittest.TestCase):
    def test_amendment_resets_the_episode_state(self):
        led = handed(failed())
        led.add("ladder_rejected", "c1", AT + 1, MAIN, why="winner_mismatch", winner="fix-full", state="AWAITING_MAIN", rec_hash="b" * 16)
        led.add("main_block", "c1", AT + 2, MAIN, target="reject", n=1, cause="rejected", headless=False)
        led.add("decision", "c1", AT + 3, MAIN, **DEC)
        c = fold(led)
        self.assertEqual((c.decided, c.rej, len(c.rec_seen)), ("fix-full", 1, 2))
        led.add("amended", "c1", AT + 4, MAIN, text="fixed", reason="r")
        c = fold(led)
        self.assertEqual((c.decided, c.rej, c.rec_seen, c.mhold, c.mhold_done, c.state), ("", 0, set(), None, False, "REGISTERED"))

    def test_t1_exit_of_a_decided_claim_is_fix_unregistered_and_clears_the_decision(self):
        led = handed(failed())
        led.add("decision", "c1", AT + 1, MAIN, **DEC)
        led.add("main_block", "c1", AT + 2, MAIN, target="reject", n=1, cause="rejected", headless=False)
        c = F.fold(led.rows, AT + 1 + T1 + 5).claims["c1"]
        self.assertEqual((c.state, c.cause, c.decided, c.rej, c.rec_seen, c.mhold_done), ("ORPHANED", "fix-unregistered", "", 0, set(), True))
        self.assertIsNone(c.t1_end)                                           # the hold was over: no `discuss` evidence row

    def test_t1_exit_of_an_open_hold_is_no_decision_with_the_deadline_as_evidence(self):
        led = handed(failed())
        c = F.fold(led.rows, AT + T1 + 5).claims["c1"]
        self.assertEqual((c.state, c.cause, c.mhold, c.mhold_done), ("ORPHANED", "no-decision", None, True))
        self.assertEqual(c.t1_end, c.last_ts)


def step_led(irrev=False):
    led = Led().fail("c1", 2, T0, MAIN, critical=True, downstream="dstream-a", irrev=irrev)
    led.add("hold_opened_step", "c1", AT, MAIN, type="dstream-a", source="deny")
    return led


class TestStepHolds(unittest.TestCase):
    def test_hold_expired_needs_c3_blocks_and_the_c3_cause(self):
        led = step_led()
        led.add("hold_expired", "c1", AT + 1, MAIN, type="dstream-a", cause="c3")
        self.assertEqual(fold(led).step["dstream-a"]["state"], "open")          # no block yet
        for n in range(1, C3 + 1):
            led.add("main_block", "c1", AT + 1 + n, MAIN, target="dstream-a", n=n, cause="step_hold", headless=False)
        led.add("hold_expired", "c1", AT + 9, MAIN, type="other", cause="c3")
        led.add("hold_expired", "c1", AT + 9, MAIN, type="dstream-a", cause="t3")
        led.add("hold_expired", "c1", AT + 9, MAIN, type=["dstream-a"], cause="c3")
        self.assertEqual(fold(led).step["dstream-a"]["state"], "open")
        led.add("hold_expired", "c1", AT + 10, MAIN, type="dstream-a", cause="c3")
        h = fold(led).step["dstream-a"]
        self.assertEqual((h["state"], h["cause"]), ("released", "c3"))

    def test_an_irreversible_claim_drops_its_step_and_t3_ends_by_the_deadline(self):
        for irrev, state in ((False, "released"), (True, "dropped")):
            led = step_led(irrev)
            h = F.fold(led.rows, AT + T3 + 5).claims["c1"].step["dstream-a"]
            self.assertEqual((h["state"], h["cause"]), (state, "t3"), irrev)
            self.assertEqual(h["at"], F.fold(led.rows, AT).claims["c1"].step["dstream-a"]["opened"] + T3)

    def test_a_deny_step_hold_opens_once_and_a_decision_one_needs_the_decision(self):
        led = step_led()
        led.add("hold_opened_step", "c1", AT + 1, MAIN, type="dstream-a", source="deny")
        self.assertEqual(fold(led).step["dstream-a"]["opened"], F.fold(led.rows, AT).claims["c1"].step["dstream-a"]["opened"])
        led.add("hold_opened_step", "c1", AT + 2, MAIN, type="dstream-b", source="decision")      # nothing was decided
        led.add("hold_opened_step", "c1", AT + 3, MAIN, type="", source="deny")
        led.add("hold_opened_step", "c1", AT + 3, MAIN, type=7, source="deny")
        led.add("hold_opened_step", "c1", AT + 3, MAIN, type="dstream-c", source="x")
        self.assertEqual(sorted(fold(led).step), ["dstream-a"])

    def test_a_closing_claim_releases_its_step_holds(self):
        led = handed(Led().fail("c1", 2, T0, MAIN))                                # not blocking: defer is a legal decision
        led.add("hold_opened_step", "c1", AT + 1, MAIN, type="dstream-a", source="deny")
        self.assertEqual(fold(led).step["dstream-a"]["state"], "open")
        led.add("decision", "c1", AT + 2, MAIN, **{**DEC, "chosen": "defer"})
        c = fold(led)
        self.assertEqual((c.state, c.cause), ("DEFERRED", "defer"))
        self.assertEqual((c.step["dstream-a"]["state"], c.step["dstream-a"]["cause"]), ("released", "closed"))

    def test_an_amendment_is_no_close(self):
        led = Led().fail("c1", 2, T0, MAIN)
        led.add("hold_opened_step", "c1", AT, MAIN, type="dstream-a", source="deny")
        led.add("amended", "c1", AT + 1, MAIN, text="x", reason="r")
        self.assertEqual(fold(led).step["dstream-a"]["state"], "open")


class TestLazyRows(unittest.TestCase):
    def apply(self, led, specs, now):
        led.rows = L.pseudo_rows(led.rows, specs, now)

    def lazy(self, led, now):
        return L.lazy_step_specs(F.fold(led.rows, now), now, led.rows)

    def steps(self, led, now):
        """The step-hold rows only: a claim idle past T1 also owes its hand-off rows."""
        return [s for s in self.lazy(led, now) if s[0] in ("hold_expired", "gate_released", "step_dropped", "step_released")]

    def test_t3_end_writes_expired_and_released_once_back_dated(self):
        led = step_led()
        now = AT + T3 + 50
        end = F.fold(led.rows, now).claims["c1"].step["dstream-a"]["at"]
        specs = self.steps(led, now)
        self.assertEqual([(s[0], s[3], s[4]) for s in specs], [("hold_expired", {"type": "dstream-a", "cause": "t3"}, end),
                                                              ("gate_released", {"type": "dstream-a"}, end)])
        self.apply(led, self.lazy(led, now), now)
        self.assertEqual(self.lazy(led, now + 5), [])
        self.assertEqual(self.lazy(led, now + 5000), [])

    def test_an_irreversible_claim_writes_step_dropped(self):
        led = step_led(True)
        specs = self.steps(led, AT + T3 + 50)
        self.assertEqual([s[0] for s in specs], ["hold_expired", "step_dropped"])
        self.assertEqual(specs[1][3], {"type": "dstream-a", "cause": "t3"})

    def test_a_close_writes_step_released_once(self):
        led = handed(Led().fail("c1", 2, T0, MAIN))
        led.add("hold_opened_step", "c1", AT + 1, MAIN, type="dstream-a", source="deny")
        self.assertEqual(self.steps(led, AT + 10), [])                           # an open step hold of an open claim writes nothing
        led.add("decision", "c1", AT + 2, MAIN, **{**DEC, "chosen": "defer"})
        specs = self.lazy(led, AT + 20)
        self.assertEqual([(s[0], s[3]) for s in specs], [("step_released", {"type": "dstream-a", "cause": "closed"})])
        self.apply(led, specs, AT + 20)
        self.assertEqual(self.lazy(led, AT + 30), [])

    def test_t1_hand_off_rows(self):
        led = failed()                                                           # a grade 2 FAIL left idle: handed by the timer
        now = T0 + 2 + 2 + T1 + 100
        specs = self.lazy(led, now)
        self.assertEqual([(s[0], s[3]["cause"]) for s in specs], [("handed_to_main", "timer")])
        self.apply(led, specs, now)
        self.assertEqual(self.lazy(led, now + 1), [])
        led1 = Led().fail("c1", 1, T0, MAIN)                                     # grade 1, not blocking: closed by the rule
        specs = self.lazy(led1, now)
        self.assertEqual([(s[0], s[3]) for s in specs], [("closed_hook_rule", {"rule": "t1-idle"})])
        self.apply(led1, specs, now)
        self.assertEqual(self.lazy(led1, now + 1), [])

    def test_t1_end_of_an_open_hold_writes_discuss_once(self):
        led = handed(failed())
        now = AT + T1 + 50
        specs = self.lazy(led, now)
        self.assertEqual([(s[0], s[3], s[4]) for s in specs], [("discuss", {"cause": "t1"}, fold(led, now).last_ts)])
        self.apply(led, specs, now)
        self.assertEqual(self.lazy(led, now + 9), [])

    def test_orphaned_rows_only_for_the_rests_that_have_evidence(self):
        for cause_setup, cause in ((lambda: Led().registered("c1", T0, MAIN), "never-dispatched"),
                                   (lambda: handed(failed()), "no-decision")):
            led = cause_setup()
            now = AT + T1 + 50
            c = F.fold(led.rows, now).claims["c1"]
            self.assertEqual((c.state, c.cause), ("ORPHANED", cause))
            specs = L.write_due_rows(F.fold(led.rows, now), now, led.rows)
            self.assertEqual([(s[0], s[3]) for s in specs], [("orphaned", {"cause": cause})])
            self.assertEqual(specs[0][4], c.last_ts)
            self.apply(led, specs, now)
            self.assertEqual(L.write_due_rows(F.fold(led.rows, now + 1), now + 1, led.rows), [])
        self.assertEqual(L.ORPHAN_CAUSES, ("never-dispatched", "no-decision", "fix-unregistered"))
        self.assertNotIn("ceiling", L.ORPHAN_CAUSES)

    def test_lazy_specs_are_total_over_a_hostile_ledger(self):
        led = step_led()
        led.rows.append({"seq": 99, "at": "x", "kind": "hold_expired", "claim_id": ["c1"], "owner": 5, "data": {"type": {}, "cause": []}})
        led.rows.append({"seq": 100, "at": AT, "kind": "step_released", "claim_id": "c1", "owner": MAIN, "data": None})
        self.assertIsInstance(self.lazy(led, AT + T3 + 50), list)


def _audited(led, now=AT + 20):
    """True when the last row of the ledger had no effect on the fold (it is listed in `fold.audit`: evidence only)."""
    last = led.rows[-1]
    return (last["seq"], last["kind"], last["claim_id"]) in F.fold(led.rows, now).audit


def _blocks(led, cid="c1", target="dstream-a", upto=C3, at=AT + 1):
    for n in range(1, upto + 1):
        led.add("main_block", cid, at + n, MAIN, target=target, n=n, cause="step_hold", headless=False)
    return led


class TestAppliedOrAudited(unittest.TestCase):
    """every S5 row handler says whether the row changed the fold; a refused row is evidence only (`fold.audit`)."""

    def check(self, led, applied, now=AT + 20, msg=""):
        self.assertEqual(_audited(led, now), not applied, msg or led.rows[-1])

    def test_hold_opened_main(self):
        base = lambda: Led().fail("c1", 2, T0, MAIN).add("handed_to_main", "c1", AT, MAIN, cause="main-stop", claims=["c1"])
        self.check(base().add("hold_opened_main", "c1", AT, MAIN, state="AWAITING_MAIN"), True)
        self.check(base().add("hold_opened_main", "zz", AT, MAIN, state="AWAITING_MAIN"), False, msg="unknown claim")
        self.check(handed(failed()).add("hold_opened_main", "c1", AT + 1, MAIN, state="AWAITING_MAIN"), False, msg="hold open")
        done = handed(failed())
        _blocks(done, target="main")
        done.add("discuss", "c1", AT + 8, MAIN, cause="c3").add("hold_opened_main", "c1", AT + 9, MAIN, state="ORPHANED")
        self.check(done, False, msg="the hold of this episode is done")
        decided = handed(failed()).add("decision", "c1", AT + 1, MAIN, **DEC)
        self.check(decided.add("hold_opened_main", "c1", AT + 2, MAIN, state="AWAITING_MAIN"), False, msg="decided")
        passed = Led().passed("c1", T0, MAIN).add("hold_opened_main", "c1", AT, MAIN, state="AWAITING_MAIN")
        self.check(passed, False, msg="a closed claim")
        orphan = lambda **kw: Led().registered("c1", T0, MAIN, **kw).add("ceiling", "c1", AT - 1, MAIN)  # replay-compat: historic ceiling row
        self.check(orphan().add("hold_opened_main", "c1", AT, MAIN, state="ORPHANED"), False, msg="ORPHANED, not blocking")
        self.check(orphan(critical=True).add("hold_opened_main", "c1", AT, MAIN, state="ORPHANED"), True)

    def test_main_block(self):
        self.check(block(handed(failed()), 1, AT + 1), True)
        self.check(Led().fail("c1", 2, T0, MAIN).add("main_block", None, AT, MAIN, target="reject", n=1, cause="rejected", headless=False), True)
        self.check(block(handed(failed()), 1, AT + 1, target="reject"), True)
        self.check(_blocks(step_led(), upto=1), True)
        self.check(block(handed(failed()), 1, AT + 1).add("main_block", "zz", AT + 2, MAIN, target="main", n=1, cause="notice", headless=False), False,
                   msg="unknown claim")
        self.check(handed(failed()).add("main_block", "c1", AT + 1, MAIN, target=5, n=1, cause="notice", headless=False), False, msg="target not text")
        self.check(block(failed(), 1, AT + 1), False, msg="no main hold open")
        self.check(_blocks(step_led(), target="nope", upto=1), False, msg="no such step")
        ended = step_led()
        self.check(_blocks(ended, upto=1, at=AT + T3 + 60), False, now=AT + T3 + 100, msg="the step hold ended")

    def test_decision(self):
        self.check(handed(failed()).add("decision", "c1", AT + 1, MAIN, **DEC), True)
        self.check(handed(failed()).add("decision", "zz", AT + 1, MAIN, **DEC), False, msg="unknown claim")
        self.check(handed(failed()).add("decision", "c1", AT + 1, MAIN, **{**DEC, "chosen": 5}), False, msg="chosen not text")
        self.check(handed(failed()).add("decision", "c1", AT + 1, MAIN, **{**DEC, "chosen": "nope"}), False, msg="chosen not an option")
        self.check(Led().registered("c1", T0, MAIN).add("decision", "c1", AT, MAIN, **DEC), False, msg="not decidable")
        self.check(handed(failed()).add("decision", "c1", AT + 1, MAIN, **DEC).add("decision", "c1", AT + 2, MAIN, **DEC), False, msg="second")
        crit = lambda **kw: handed(Led().fail("c1", 2, T0, MAIN, critical=True, **kw))
        for chosen in ("contain", "defer"):
            full = {**DEC, "chosen": chosen, "containment": "revert it", "revisit": "next sprint"}
            self.check(crit().add("decision", "c1", AT + 1, MAIN, **full), True, msg=chosen)
            self.check(crit(downstream="dstream-a").add("decision", "c1", AT + 1, MAIN, **full), False, msg=chosen + " blocks its target")
            self.check(crit().add("decision", "c1", AT + 1, MAIN, **{**full, "revisit": ""}), False, msg=chosen + " without a revisit")
            self.check(crit().add("decision", "c1", AT + 1, MAIN, **{**full, "containment": ""}), False, msg=chosen + " without a containment")
        hold = lambda dtype: crit(downstream="dstream-a").add("decision", "c1", AT + 1, MAIN, **{**DEC, "chosen": "hold-step", "downstream_type": dtype})
        self.check(hold("dstream-a"), True)
        self.check(hold(None), True, msg="absent type defaults to the claim's downstream (I-03)")
        for bad in ("other", "", 5):
            self.check(hold(bad), False, msg=f"hold-step type {bad!r}")

    def test_ladder_rejected_discuss_and_the_step_rows(self):
        rej = dict(why="winner_mismatch", winner="fix-full", state="AWAITING_MAIN", rec_hash="b" * 16)
        self.check(handed(failed()).add("ladder_rejected", "c1", AT + 1, MAIN, **rej), True)
        self.check(handed(failed()).add("ladder_rejected", "zz", AT + 1, MAIN, **rej), False, msg="unknown claim")
        done = _blocks(handed(failed()), target="main", upto=C3)
        self.check(done.add("discuss", "c1", AT + 8, MAIN, cause="c3"), True)
        self.check(_blocks(handed(failed()), target="main", upto=C3).add("discuss", "c1", AT + 8, MAIN, cause="other"), False, msg="cause other")
        self.check(handed(failed()).add("discuss", "c1", AT + 8, MAIN, cause="c3"), False, msg="no main hold open")
        self.check(handed(failed()).add("discuss", "zz", AT + 8, MAIN, cause="c3"), False, msg="unknown claim")
        self.check(_blocks(handed(failed()), target="main", upto=C3 - 1).add("discuss", "c1", AT + 8, MAIN, cause="c3"), False, msg="blocks short of C3")
        deny = lambda: Led().fail("c1", 2, T0, MAIN, critical=True, downstream="dstream-a")
        self.check(deny().add("hold_opened_step", "c1", AT, MAIN, type="dstream-a", source="deny"), True)
        self.check(deny().add("hold_opened_step", "zz", AT, MAIN, type="dstream-a", source="deny"), False, msg="unknown claim")
        self.check(deny().add("hold_opened_step", "c1", AT, MAIN, type="", source="deny"), False, msg="no type")
        self.check(step_led().add("hold_opened_step", "c1", AT + 1, MAIN, type="dstream-a", source="deny"), False, msg="already open")
        self.check(deny().add("hold_opened_step", "c1", AT, MAIN, type="dstream-a", source="x"), False, msg="no such source")
        held = lambda: handed(Led().fail("c1", 2, T0, MAIN, critical=True, downstream="dstream-a")).add(
            "decision", "c1", AT + 1, MAIN, **{**DEC, "chosen": "hold-step", "downstream_type": "dstream-a"})
        self.check(held().add("hold_opened_step", "c1", AT + 2, MAIN, type="dstream-a", source="decision"), True)
        self.check(held().add("hold_opened_step", "c1", AT + 2, MAIN, type="dstream-b", source="decision"), False, msg="another type than decided")
        self.check(_blocks(step_led()).add("hold_expired", "c1", AT + 9, MAIN, type="dstream-a", cause="c3"), True)
        self.check(_blocks(step_led()).add("hold_expired", "c1", AT + 9, MAIN, type="nope", cause="c3"), False, msg="no such step")
        self.check(step_led().add("hold_expired", "c1", AT + 9, MAIN, type="dstream-a", cause="c3"), False, msg="blocks short of C3")

    def test_handed_to_main_and_closed_hook_rule(self):
        # every refusal branch of the two hand-off rows, and the guard of a hold_expired for a hold that is no longer open
        hand = lambda led, cid="c1": led.add("handed_to_main", cid, AT, MAIN, cause="main-stop", claims=[cid])
        self.check(hand(Led().fail("c1", 2, T0, MAIN)), True, msg="grade 2")
        self.check(hand(Led().fail("c1", 3, T0, MAIN)), True, msg="grade 3")
        self.check(hand(Led().fail("c1", 1, T0, MAIN, critical=True)), True, msg="grade 1 but blocking")
        self.check(hand(Led().unresolved("c1", T0, MAIN)), True, msg="UNRESOLVED")
        self.check(hand(Led().fail("c1", 1, T0, MAIN)), False, msg="grade 1, not blocking")
        self.check(hand(Led().fail("c1", 2, T0, MAIN), "zz"), False, msg="unknown claim")
        self.check(hand(Led().passed("c1", T0, MAIN)), False, msg="a closed claim")
        self.check(hand(Led().fail("c1", 2, T0, "s1:a1")), False, msg="the author hold of the owner is live")
        hook = lambda led, cid="c1": led.add("closed_hook_rule", cid, AT, MAIN, rule="grade1-nonblocking")
        self.check(hook(Led().fail("c1", 1, T0, MAIN)), True, msg="grade 1, not blocking")
        self.check(hook(Led().fail("c1", 2, T0, MAIN)), False, msg="grade 2")
        self.check(hook(Led().fail("c1", 1, T0, MAIN, critical=True)), False, msg="blocking")
        self.check(hook(Led().fail("c1", 1, T0, MAIN), "zz"), False, msg="unknown claim")
        self.check(hook(Led().passed("c1", T0, MAIN)), False, msg="a closed claim")
        self.check(hook(Led().fail("c1", 1, T0, "s1:a1")), False, msg="the author hold of the owner is live")
        ended = _blocks(step_led()).add("hold_expired", "c1", AT + 9, MAIN, type="dstream-a", cause="c3")
        self.check(ended.add("hold_expired", "c1", AT + 10, MAIN, type="dstream-a", cause="c3"), False, msg="the hold already ended")

    def test_a_step_hold_ended_by_c3_writes_no_t3_rows(self):
        led = _blocks(step_led())
        led.add("hold_expired", "c1", AT + 9, MAIN, type="dstream-a", cause="c3")
        for now in (AT + 10, AT + T3 + 100):
            fold = F.fold(led.rows, now)
            self.assertEqual(fold.claims["c1"].step["dstream-a"]["state"], "released")
            self.assertEqual(fold.claims["c1"].step["dstream-a"]["cause"], "c3")
            step_rows = [sp for sp in L.lazy_step_specs(fold, now, led.rows) if sp[0] in ("hold_expired", "step_dropped", "gate_released", "step_released")]
            self.assertEqual(step_rows, [])                                                 # a C3 end is the Stop's row: no T3 or close row follows


if __name__ == "__main__":
    unittest.main()
