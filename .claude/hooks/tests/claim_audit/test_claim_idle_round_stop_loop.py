#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
R3a hot fix: an author whose round 1 ended `no_quorum` and who will not call the dispatcher again was held by a free
`author-round-open` block on every Stop (31 times in 8 minutes) until T4 (1320 s). A block for a round with no vote seat now counts
against the hold, and the stop after `C8_author_hold_ceiling` of them hands the claims to the main thread (`handed_to_main`, cause ceiling; CA-3 replaced the C1 count).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_idle_round_stop_loop.py -v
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
import _claim_author as A  # noqa: E402
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
from test_claim_author_decision import OWNER, T0, Led, decide, ret  # noqa: E402


def stops(led, n, report=None, gap=10):
    """n consecutive Stops of the author; each decision's rows are appended to the ledger. Returns the results."""
    out = []
    for i in range(n):
        now = T0 + 100 + gap * i
        res, specs = decide(led, report if report is not None else ret(), now=now)
        led.rows = L.pseudo_rows(led.rows, specs, now)
        out.append(res)
    return out


def r3a_ledger():
    led = Led().pending("c1")
    led.verdicts("c1", T0 + 2, ["INSUFFICIENT", "INSUFFICIENT", "INSUFFICIENT"])      # round 1 no_quorum, round 2 empty
    return led


class TestIdleRoundStopLoop(unittest.TestCase):
    def test_the_loop_ends_at_the_safety_ceiling(self):
        res = stops(r3a_ledger(), 8)
        ceil = S.const("C8_author_hold_ceiling")
        self.assertEqual([r["decision"] for r in res[:ceil]], ["block"] * ceil)
        self.assertEqual((res[ceil]["decision"], res[ceil].get("cause")), ("handed", "ceiling"))

    def test_empty_stop_with_launched_dispatcher_and_registered_claim_is_not_grammar(self):
        """The author's dispatcher call is made, its claim is REGISTERED (second by-id call not sent) and its stop has no return block:
        the hold names the missing registration call (`author-round-idle`), never `author-grammar`, whose text said the same author must report."""
        led = Led().registered("c1", at=T0).add("child_launched", None, T0 + 1, OWNER, child_type="claim-audit-dispatcher", tool="Agent")
        res = stops(led, 1, report="")[0]
        self.assertEqual((res["decision"], res["kind"]), ("block", "author-round-idle"))
        self.assertIn("second registration call", res["reason"])
        res2 = stops(Led().registered("c1", at=T0).add("child_launched", None, T0 + 1, OWNER, child_type="claim-audit-dispatcher", tool="Agent"), 1,
                     report="done, no block")[0]
        self.assertEqual(res2["kind"], "author-round-idle")

    def test_grammar_text_gives_no_empty_reply_instruction_for_a_finished_round(self):
        """The grammar block is sent only when nothing runs, so it never tells the author to give an empty reply."""
        txt = A.block_text("author-grammar")
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json author-grammar fix is one sentence: json block shape, plus the EMPTY-reply clause;
        # failure was "'once it ended, a block-less reply is this block' not found in 'claim-author-hol"; verdict: TEST-WRONG;
        # evidence: SID-009 M2; claim_schema.json:58 (the EMPTY-reply clause was already conditional before the change); action: test edited.
        self.assertIn("end the report with one fenced json block", txt)
        # HOOK-CHANGE-TRIAGE 2026-11-29 author-grammar: claim_schema.json author-grammar fix drops the EMPTY-reply clause and says nothing runs;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: .laiath/telemetry/events.ndjson claim.hold_block seq 32, 37, 38 (woken authors read the clause and stopped empty again); action: hook fixed.
        self.assertNotIn("EMPTY reply", txt)
        self.assertIn("the hook finds nothing of yours running now", txt)

    def test_empty_stop_on_a_seated_pending_round_is_the_round_hold_never_grammar(self):
        """A seated PENDING round with an empty stop is held by the round hold (wait, then free `author-round-open`); only after the round
        closed is the same empty stop `author-grammar`, and its text then asks for the report instead of an empty reply."""
        led = Led().pending("c1")
        res, _ = decide(led, "", now=T0 + 100)
        self.assertEqual(res["decision"], "wait")
        res, _ = decide(led, "", now=T0 + 100, waited=True) if "waited" in decide.__code__.co_varnames else (None, None)
        if res is not None:
            self.assertEqual(res["kind"], "author-round-open")
        led.verdicts("c1", T0 + 110, ["CONFIRM", "CONFIRM"])
        res, _ = decide(led, "", now=T0 + 120)
        self.assertEqual(res["kind"], "author-grammar")
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json author-grammar wording;
        # failure was "'report with done or blocked' not found in 'claim-author-hold: blocked (author-g"; verdict: TEST-WRONG;
        # evidence: SID-009 M2; claim_schema.json:58; action: test edited.
        self.assertIn("end the report with one fenced json block", res["reason"])
        # HOOK-CHANGE-TRIAGE 2026-11-29 author-grammar: the block that wakes an author at its verdict no longer offers an empty reply;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: .laiath/telemetry/events.ndjson claim.hold_block seq 32 (0.17 s after closed_quorum, text offered the empty reply); action: hook fixed.
        self.assertNotIn("EMPTY reply", res["reason"])

    def test_the_grammar_block_is_never_sent_while_something_of_the_author_runs(self):
        """The grammar text says nothing runs, so it must only be reachable when no seated round, live dispatcher or live child holds the author:
        the same empty stop is a wait / free `author-round-open` while the round runs, and `author-background-live` while a child runs."""
        # HOOK-CHANGE-TRIAGE 2026-11-29 author-grammar: new test pins the premise of the author-grammar text;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: .claude/hooks/_claim_author.py:782-815; action: hook fixed.
        led = Led().pending("c1")
        res, _ = decide(led, "", now=T0 + 100)
        self.assertEqual(res["decision"], "wait")
        res, _ = decide(led, "", now=T0 + 100, waited=True)
        self.assertEqual((res["decision"], res["kind"], res["free"]), ("block", "author-round-open", True))
        self.assertNotIn("author-grammar", res["reason"])
        self.assertIn("EMPTY", A.block_text("author-background-live"))
        led.verdicts("c1", T0 + 110, ["CONFIRM", "CONFIRM"])
        res, _ = decide(led, "", now=T0 + 120)
        # HOOK-CHANGE-TRIAGE 2026-11-29 author-grammar-after-verdicts: the author stop after the round verdicts arrive now yields the author-grammar kind;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: .claude/hooks/_claim_author.py author-grammar kind; action: test added.
        self.assertEqual(res["kind"], "author-grammar")

    def test_the_idle_blocks_are_counted_and_say_so(self):
        res = stops(r3a_ledger(), 1)[0]
        self.assertEqual((res["kind"], res["free"]), ("author-round-idle", False))
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json author-round-idle cause reworded;
        # failure was "'no reviewer is running' not found in 'claim-author-hold: blocked (author-round-"; verdict: TEST-WRONG;
        # evidence: claim_schema.json:67; action: test edited.
        self.assertIn("no reviewer was launched", res["reason"])
        self.assertNotIn("This block does not count", res["reason"])

    def test_extra2_the_idle_block_does_not_claim_a_wait(self):
        """extra-2 (R1-xcheckS-17): the idle branch blocks without waiting, so its text never says the hook waited."""
        res = stops(r3a_ledger(), 1)[0]
        self.assertNotIn("waited", res["reason"])
        self.assertNotIn("waited", A.block_text("author-round-idle"))

    def test_bd4_an_idle_round_with_a_running_child_waits_instead_of_a_counted_block(self):
        """BD-4: a round with no seat while a background child of the author still runs (the dispatcher may still launch the seats) is not
        idle yet: the hook waits (H-15) and blocks freely at the end of the wait, never a counted block."""
        led = r3a_ledger()
        res, _ = decide(led, ret(), now=T0 + 100, background=True)
        self.assertEqual(res["decision"], "wait")
        res, specs = decide(led, ret(), now=T0 + 100, background=True, waited=True)
        self.assertEqual((res["decision"], res["kind"], res["free"]), ("block", "author-round-open", True))

    def test_nf03_after_a_delivered_handback_an_idle_round_goes_to_main_at_once(self):
        """NF-03 (R1-xcheckS-4): a SubagentHandback is one-shot; once it was delivered, the idle hold releases at once to main (cause
        `idle-after-report`) instead of spending the ceiling on blocks the author cannot answer."""
        led = r3a_ledger()
        fold = F.fold(led.rows, T0 + 100)
        view = {"agent_type": "debug", "agent_id": "a1", "session_id": "s1", "report": ret(), "fs": None, "background": False,
                "waited": False, "reconcile_now": True, "root": "/nonexistent", "subagents_dir": None, "handback_delivered": True}
        res, specs = A.author_decision(view, led.rows, fold, T0 + 100)
        self.assertEqual((res["decision"], res.get("cause")), ("handed", "idle-after-report"))
        self.assertNotIn("hold_block", [s[0] for s in specs])
        f2 = F.fold(L.pseudo_rows(led.rows, specs, T0 + 100), T0 + 100)
        self.assertFalse(f2.hold_state(OWNER)["live"])
        self.assertEqual(f2.claims["c1"].state, "AWAITING_MAIN")

    def test_r2_sfixclaim_1_registered_claims_after_a_seatless_dispatch_go_to_main_once_the_handback_is_delivered(self):
        """R1-srev-1: with the lazy round open, a by-id call whose dispatcher launches no reviewer leaves the claims REGISTERED (no round).
        After a delivered SubagentHandback the stop hands them to main at once (cause `idle-after-report`, ORPHANED never-dispatched, which
        main can re-audit) and writes no counted block; without the handback, or with a child of the author still running, the block stays."""
        led = Led().registered("c1").registered("c2", text="text of c2, another claim")
        led.add("hook_gap", None, T0 + 1, None, kind="combo_unproved", combo="subagent:Agent", slice="S1")
        led.add("child_launched", None, T0 + 1, OWNER, tool="Agent", child_type="claim-audit-dispatcher", tool_use_id="t1")
        now = T0 + 100
        fold = F.fold(led.rows, now)

        def view(**kw):
            v = {"agent_type": "debug", "agent_id": "a1", "session_id": "s1", "report": ret(("c1", "c2")), "fs": None, "background": False,
                 "waited": False, "reconcile_now": True, "root": "/nonexistent", "subagents_dir": None, "handback_delivered": True}
            v.update(kw)
            return v
        res, specs = A.author_decision(view(), led.rows, fold, now)
        self.assertEqual((res["decision"], res.get("cause")), ("handed", "idle-after-report"))
        self.assertNotIn("hold_block", [s[0] for s in specs])
        f2 = F.fold(L.pseudo_rows(led.rows, specs, now), now)
        self.assertFalse(f2.hold_state(OWNER)["live"])
        for cid in ("c1", "c2"):
            c = f2.claims[cid]
            self.assertEqual((c.state, c.cause), ("ORPHANED", "never-dispatched"))
            self.assertTrue(F.Fold.reaudit_open(c))
        for kw in ({"handback_delivered": False}, {"background": True}):
            res, specs = A.author_decision(view(**kw), led.rows, fold, now)
            self.assertEqual((res["decision"], res.get("kind")), ("block", "author-outstanding-claims"), kw)

    def test_the_hold_is_released_after_the_hand_off(self):
        led = r3a_ledger()
        stops(led, S.const("C8_author_hold_ceiling") + 1)
        h = F.fold(led.rows, T0 + 1000).hold_state(OWNER)
        self.assertFalse(h["live"])
        res, _ = decide(led, ret(), now=T0 + 1000)
        self.assertEqual(res["decision"], "allow")

    def test_a_round_with_a_seat_keeps_its_free_block(self):
        led = Led().pending("c1")
        res, specs = decide(led, ret(), now=T0 + 60, waited=True)
        self.assertEqual((res["decision"], res["kind"], res["free"]), ("block", "author-round-open", True))
        blk = [s for s in specs if s[0] == "hold_block"][0]
        self.assertNotIn("idle", blk[3])


class TestIdleRoundHandOffReachesMain(unittest.TestCase):
    """DEF-R4-1 (E/102 H2): the c1 hand-off listed c1, c2, c3 but left the PENDING claims of the idle round 2 PENDING, so main's Stop saw no hold."""

    def test_pending_claims_of_an_idle_round_go_to_awaiting_main(self):
        led = r3a_ledger()
        stops(led, S.const("C8_author_hold_ceiling") + 1)
        c = F.fold(led.rows, T0 + 400).claims["c1"]
        self.assertEqual((c.state, c.cause), ("AWAITING_MAIN", "handed"))

    def test_main_stop_then_holds_the_claim(self):
        from test_claim_main_stop import stop as main_stop
        led = r3a_ledger()
        stops(led, S.const("C8_author_hold_ceiling") + 1)
        res, specs = main_stop(led, now=T0 + 400)
        self.assertEqual(res["decision"], "block", res)
        self.assertIn("hold_opened_main", [x[0] for x in specs])


class TestRegisteredWindowIsNeverGrammar(unittest.TestCase):
    """Replay of a recorded debug-author stop: the claim was REGISTERED, its own dispatcher launched, and the stop
    payload listed a background entry that no audit id matched (`background` true, no non-audit child anchored). The stops reached `author-grammar`
    (counted, text asks for a report) instead of the dispatcher wait or the round-idle block."""

    @staticmethod
    def led():
        return Led().registered("c1", at=T0).add("child_launched", None, T0 + 1, OWNER, child_type="claim-audit-dispatcher", tool="Agent")

    def test_empty_stop_with_an_unrecognized_background_entry_names_the_registration_call(self):
        for waited in (False, True):
            res, _ = decide(self.led(), "", now=T0 + 100, background=True, waited=waited)
            self.assertEqual((res["decision"], res["kind"]), ("block", "author-round-idle"), res)

    def test_a_live_own_dispatcher_waits_whatever_the_background_flag(self):
        view_live = lambda cid: (True, [])
        for bg in (False, True):
            led = self.led()
            fold = F.fold(led.rows, T0 + 100)
            view = {"agent_type": "debug", "agent_id": A.__dict__.get("AGENT", None) or OWNER.split(":")[1], "session_id": OWNER.split(":")[0],
                    "report": "", "background": bg, "waited": False, "reconcile_now": True, "root": "/nonexistent", "subagents_dir": None,
                    "handback_delivered": False, "dispatcher_live": view_live}
            res, _ = A.author_decision(view, led.rows, fold, T0 + 100, None, None)
            self.assertEqual(res["decision"], "wait", (bg, res))
            view["waited"] = True
            res, _ = A.author_decision(view, led.rows, F.fold(led.rows, T0 + 100), T0 + 100, None, None)
            self.assertEqual((res["decision"], res["kind"], res["free"]), ("block", "author-round-open", True), (bg, res))

    def test_a_finished_unresolved_round_still_needs_the_report(self):
        """Nothing runs for an UNRESOLVED claim (no dispatcher, no return block): the block is the counted outstanding-claims block whose text names
        the claim, its state and the two actions (amend once and resend, or hand back), never the grammar text that says the hook waits."""
        res, _ = decide(Led().unresolved("c1"), "", now=T0 + 100)
        self.assertEqual((res["decision"], res["kind"], res["free"]), ("block", "author-outstanding-claims", False))
        # HOOK-CHANGE-TRIAGE hook-message-contract: verdict: TEST-WRONG. The NEXT now reads "amend once with block-form ..." (wording pin updated).
        for needle in ("c1", "UNRESOLVED", "amend once with block-form", "hand back"):
            self.assertIn(needle, res["reason"])
        self.assertNotIn("the hook waits", res["reason"])

    def test_a_stale_live_dispatcher_does_not_hold_an_unresolved_claim(self):
        """Round 2 ended without quorum; a dispatcher that still looks live (T6 idle bound) must not make the stop wait or send round-open text."""
        led = Led().unresolved("c1")
        for waited in (False, True):
            view = {"agent_type": "debug", "agent_id": OWNER.split(":")[1], "session_id": OWNER.split(":")[0], "report": "", "background": False,
                    "waited": waited, "reconcile_now": True, "root": "/nonexistent", "subagents_dir": None, "handback_delivered": False,
                    "dispatcher_live": lambda cid: (True, [])}
            res, _ = A.author_decision(view, led.rows, F.fold(led.rows, T0 + 100), T0 + 100, None, None)
            # HOOK-CHANGE-TRIAGE hook-message-contract: an UNRESOLVED claim is decided, so a dispatcher that still looks live no longer turns the stop into a wait or a round-open text;
            # failure was "none: new test of the UNRESOLVED branch; a wait or author-round-open here would mean a stale dispatcher holds a decided claim"; verdict: HOOK-WRONG (assertion kept as the contract: the counted outstanding-claims block);
            # evidence: _claim_author.py:774-777 (open_c excludes UNRESOLVED claims, so a live-looking dispatcher is not counted for them); action: none, test added.
            self.assertEqual((res["decision"], res.get("kind"), res.get("free")), ("block", "author-outstanding-claims", False), (waited, res))

    def test_an_amended_unresolved_claim_never_gets_the_round_ended_text(self):
        """An UNRESOLVED claim whose amendment the fold accepted is REGISTERED/PENDING; the stop never cites 'round 2 ended' (unresolved text) while its dispatcher or seats run."""
        for stage in (0, 1, 2):
            led = Led().unresolved("c1")
            led.add("amended", "c1", T0 + 50, reason="r", text="t2")
            if stage >= 1:
                led.add("dispatched", "c1", T0 + 55, round=1)
            if stage >= 2:
                led.add("reviewer_launched", "c1", T0 + 56, round=1, revision=2, launcher="claim-audit-dispatcher", vote=True)
            for live in (False, True):
                for waited in (False, True):
                    view = {"agent_type": "debug", "agent_id": OWNER.split(":")[1], "session_id": OWNER.split(":")[0], "report": "", "background": False,
                            "waited": waited, "reconcile_now": True, "root": "/nonexistent", "subagents_dir": None, "handback_delivered": False,
                            "dispatcher_live": lambda cid, live=live: (live, [])}
                    res, _ = A.author_decision(view, led.rows, F.fold(led.rows, T0 + 100), T0 + 100, None, None)
                    # HOOK-CHANGE-TRIAGE hook-message-contract: after an accepted amendment the claim is REGISTERED or PENDING again, so the unresolved wording 'round 2 ended' must never reach the author;
                    # failure was "none: new test of the amended-claim path; the unresolved text on a reopened claim would contradict the running round"; verdict: HOOK-WRONG (assertions kept as the contract: no unresolved text while a dispatcher or seat runs);
                    # evidence: _claim_author.py:774-777 (open_c is built from the fold state, so an amended claim that is REGISTERED or PENDING is judged as open, not as UNRESOLVED) and claim_schema.json:64 (wait text for an open round); action: none, test added.
                    self.assertNotIn("round 2 ended", res.get("reason", ""), (stage, live, waited, res))
                    if stage == 2 or live:
                        self.assertIn(res["decision"], ("wait", "block"))
                        self.assertNotEqual(res.get("kind"), "author-outstanding-claims", (stage, live, waited, res))


if __name__ == "__main__":
    unittest.main()
