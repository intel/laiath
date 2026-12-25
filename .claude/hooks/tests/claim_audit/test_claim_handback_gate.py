#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Decision tests of `_claim_author.handback_decision`: the pure decision behind the `claim-handback-gate` SubagentHandback hook.
Ledgers are built row by row with the `Led` builder of `test_claim_author_decision.py`.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_handback_gate.py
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
from test_claim_author_decision import Led, OTHER, OWNER, SESSION, AGENT, T0, ret, dall  # noqa: E402

NOW = T0 + 600


def payload(message=None, **kw):
    p = {"agent_id": AGENT, "agent_type": "debug", "session_id": SESSION, "tool_input": {"message": message or ret()}}
    p.update(kw)
    return p


def run(led, pl=None, rows=None, ks=None, now=NOW):
    rows = led.rows if rows is None else rows
    return A.handback_decision(payload() if pl is None else pl, rows, F.fold(rows, now), now, ks)


def denied_row(led, ids, owner=OWNER):
    return led.add("handback_denied", None, T0 + 100, owner, ids=list(ids))


def seatless(led, cid, at=T0, owner=OWNER):
    led.registered(cid, at, owner)
    return led.add("dispatched", cid, at + 1, owner, round=1)


class TestDeny(unittest.TestCase):
    def check_deny(self, led, cid):
        res, specs = run(led)
        self.assertEqual((res["decision"], res["kind"], res["ids"]), ("deny", "handback_open", [cid]), res)
        self.assertTrue(res["text"].startswith("claim-handback-gate: denied (handback_open) "), res["text"])
        self.assertIn(cid, res["text"].split("\n")[0])
        self.assertEqual([s for s in specs if s[0] == "handback_denied"], [("handback_denied", None, OWNER, {"ids": [cid]}, NOW)])

    def test_deny_registered(self):
        self.check_deny(Led().registered("c1"), "c1")

    def test_deny_pending(self):
        self.check_deny(Led().pending("c1"), "c1")

    def test_deny_unresolved(self):
        led = Led().unresolved("c1")
        self.assertEqual(F.fold(led.rows, NOW).claims["c1"].state, "UNRESOLVED")
        self.check_deny(led, "c1")


class TestAllowStates(unittest.TestCase):
    def test_allow_states_closed_or_absent(self):
        # HOOK-CHANGE-TRIAGE: was allow for the zero-claim ledger; verdict: TEST-WRONG, evidence: _claim_author.py _handback_decision (a caller that owns no claim is denied, why no-claim).
        cases = {"pass": Led().passed("c1")}
        for name, led in cases.items():
            with self.subTest(name):
                res, specs = run(led)
                self.assertEqual(res["decision"], "allow", res)
                self.assertEqual([s for s in specs if s[0] == "handback_denied"], [])

    def test_no_claim_ledger_is_the_d1_deny(self):
        res, _ = run(Led())
        self.assertEqual((res["decision"], res["kind"], res["why"]), ("deny", "handback_open", "no-claim"), res)

    def test_allow_states_other_owner_open_claim(self):
        # no-claim branch: the caller owns no claim at all, so the hand-back is denied (no-claim), whoever else holds open claims
        # HOOK-CHANGE-TRIAGE hook-message-contract: the hand-back gate now denies a caller that owns no claim even when another owner has an open claim;
        # failure was "('deny', 'handback_open', 'no-claim') != ('allow', 'nothing-open')" at this assertion; verdict: TEST-WRONG (the old allow encoded the pre-rewrite rule that a missing claim passes);
        # evidence: _claim_author.py:560-562 (no-claim deny for a caller with zero claims, text from handback_fix.none) and the author rule in CLAUDE.md that every author registers a claim; action: test edited.
        res, _ = run(Led().pending("c1", owner=OTHER))
        self.assertEqual((res["decision"], res["kind"], res["why"]), ("deny", "handback_open", "no-claim"))

    def test_allow_states_awaiting_orphaned_corrected_are_not_open(self):
        led = Led().fail("c1")
        for st in ("AWAITING_MAIN", "ORPHANED", "CORRECTED", "PASS", "FAIL"):
            c = F.fold(led.rows, NOW).claims["c1"]
            self.assertNotIn(c.state if st == "FAIL" else st, A.OPEN_HANDBACK_STATES)
        self.assertEqual(A.OPEN_HANDBACK_STATES, ("REGISTERED", "PENDING", "UNRESOLVED"))


class TestNoClaimD1(unittest.TestCase):
    """No-claim branch: an author hand-back with zero claims of its owner is denied, counted against C10, then the cap allows with a hook_gap."""

    def test_denied_then_cap_allows(self):
        led = Led()
        res, specs = run(led)
        # HOOK-CHANGE-TRIAGE hook-message-contract: new test for the zero-claim hand-back deny (verdict line names the cause, NEXT is the schema's no-claim fix, one handback_denied row);
        # failure was "none: new test; before the rewrite this hand-back was allowed with why nothing-open"; verdict: HOOK-WRONG (kept as the contract: an author with no claim cannot hand back);
        # evidence: _claim_author.py:494 (NO_CLAIM_CAUSE) and :560-562, claim_schema.json:144 handback_fix; action: none, test added.
        self.assertEqual((res["decision"], res["kind"], res["ids"], res["why"]), ("deny", "handback_open", [], "no-claim"), res)
        self.assertIn("you registered no claim", res["text"])
        self.assertIn(S.schema()["handback_fix"]["none"], res["text"])
        self.assertEqual([s[0] for s in specs if s[0] == "handback_denied"], ["handback_denied"])
        for _ in range(S.const("C10_handback_denies")):
            led.add("handback_denied", None, T0 + 100, OWNER, ids=[])
        res, specs = run(led)
        # HOOK-CHANGE-TRIAGE hook-message-contract: the new no-claim deny is bounded by C10_handback_denies, after which the gate allows and writes a hook_gap row;
        # failure was "none: new test; without the cap the gate would deny the same hand-back forever"; verdict: HOOK-WRONG (kept as the contract: a capped deny ends in allow plus a gap row);
        # evidence: _claim_author.py:557-558 (hook_gap what=deny_cap, allow why=ceiling); action: none, test added.
        self.assertEqual((res["decision"], res["why"]), ("allow", "ceiling"), res)
        self.assertTrue(any(s[0] == "hook_gap" and s[3].get("what") == "deny_cap" for s in specs))


class TestFailClaim(unittest.TestCase):
    """A FAIL claim the author can still close is open for the hand-back until its findings are disposed of."""

    def test_fail_undisposed_denied(self):
        for sev in (1, 2):
            with self.subTest(sev=sev):
                led = Led().fail("c1", sev=sev)
                res, specs = run(led)
                self.assertEqual((res["decision"], res["kind"], res["ids"]), ("deny", "handback_open", ["c1"]), res)
                self.assertIn("c1 FAIL", res["text"])
                self.assertEqual([s[0] for s in specs if s[0] == "handback_denied"], ["handback_denied"])

    def test_fail_disposed_in_message_allowed(self):
        led = Led().fail("c1")
        res, _ = run(led, payload(ret(disp=dall(led, "c1"))))
        self.assertEqual((res["decision"], res["why"]), ("allow", "nothing-open"))

    def test_fail_block_without_dispositions_denied(self):
        led = Led().fail("c1")
        res, _ = run(led, payload(ret(disp=[])))
        self.assertEqual(res["decision"], "deny")

    def test_fail_grade3_not_closable_allowed(self):
        res, _ = run(Led().fail("c1", sev=3))
        self.assertEqual((res["decision"], res["why"]), ("allow", "nothing-open"))

    def test_fail_other_owner_allowed(self):
        res, _ = run(Led().fail("c1", owner=OTHER))
        # HOOK-CHANGE-TRIAGE hook-message-contract: another owner's FAIL claim does not make the caller's hand-back allowed any more, the caller owns no claim;
        # failure was "('deny', 'no-claim') != ('allow', 'nothing-open')"; verdict: TEST-WRONG (the old allow assumed a caller without claims may hand back);
        # evidence: _claim_author.py:560-562 (no-claim deny when the caller's own claim list is empty); action: test edited.
        self.assertEqual((res["decision"], res["why"]), ("deny", "no-claim"))       # no-claim branch: the caller owns no claim

    def test_fail_closed_or_handed_states_allowed(self):
        led = Led().fail("c1")
        led.add("hold_opened_author", None, T0 + 400, OWNER, claims=["c1"])
        led.add("handed_to_main", None, T0 + 401, OWNER, cause="ceiling", claims=["c1"])
        self.assertEqual(F.fold(led.rows, NOW).claims["c1"].state, "AWAITING_MAIN")
        res, _ = run(led)
        self.assertEqual((res["decision"], res["why"]), ("allow", "nothing-open"))


class TestWaiting(unittest.TestCase):
    def test_waiting_without_child_denied(self):
        res, _ = run(Led().pending("c1"), payload(ret(state="waiting")))
        self.assertEqual(res["decision"], "deny")

    def test_waiting_with_non_audit_child_allowed(self):
        led = Led().pending("c1").add("child_launched", None, T0 + 5, OWNER, tool="Agent", child_type="debug", tool_use_id="t1")
        res, _ = run(led, payload(ret(state="waiting")))
        self.assertEqual((res["decision"], res["why"]), ("allow", "waiting-with-child"))

    def test_waiting_done_message_with_child_still_denied(self):
        led = Led().pending("c1").add("child_launched", None, T0 + 5, OWNER, tool="Agent", child_type="debug", tool_use_id="t1")
        res, _ = run(led, payload(ret(state="done")))
        self.assertEqual(res["decision"], "deny")

    def test_waiting_audit_child_is_no_exemption(self):
        led = Led().pending("c1").add("child_launched", None, T0 + 5, OWNER, tool="Agent", child_type="claim-audit-dispatcher", tool_use_id="t1")
        res, _ = run(led, payload(ret(state="waiting")))
        self.assertEqual(res["decision"], "deny")


class TestCallerKillswitchChain(unittest.TestCase):
    def test_caller_kinds_allowed(self):
        led = Led().pending("c1")
        cases = [payload(agent_id="", agent_type="debug"), payload(agent_type="claim-reviewer"), payload(agent_type="claim-audit-dispatcher"),
                 payload(agent_type="runner"), payload(agent_type="main"), "not a dict", None, payload(session_id=5)]
        for pl in cases:
            with self.subTest(str(pl)[:60]):
                res, _ = A.handback_decision(pl, led.rows, F.fold(led.rows, NOW), NOW)
                self.assertEqual(res["decision"], "allow", res)

    def test_caller_non_finite_now_allowed(self):
        led = Led().pending("c1")
        res, _ = A.handback_decision(payload(), led.rows, F.fold(led.rows, NOW), float("nan"))
        self.assertEqual(res["decision"], "allow")

    def test_killswitch_allows(self):
        led = Led().pending("c1")
        res, _ = run(led, ks=(True, "env", []))
        self.assertEqual((res["decision"], res["why"]), ("allow", "flag-off"))

    def test_chain_break_allows_both_verdicts(self):
        led = Led().pending("c1")
        orig = L.chain_break_gate
        try:
            for verdict in ("allow", "deny"):
                L.chain_break_gate = lambda *a, _v=verdict, **k: (_v, [])
                res, _ = run(led)
                self.assertEqual((res["decision"], res["why"]), ("allow", "chain-break"))
        finally:
            L.chain_break_gate = orig

    def test_caller_malformed_ledger_never_raises(self):
        # HOOK-CHANGE-TRIAGE: was allow; verdict: TEST-WRONG, evidence: _claim_author.py _handback_decision: junk rows leave the caller with no claim, so the answer is the no-claim deny (intent kept: no raise).
        res, _ = A.handback_decision(payload(), [{"junk": 1}, "x", None], F.fold([], NOW), NOW)
        self.assertEqual((res["decision"], res["why"]), ("deny", "no-claim"), res)


class TestCeiling(unittest.TestCase):
    def test_ceiling_at_cap_allows_with_gap(self):
        led = Led().registered("c1")
        for _ in range(S.const("C10_handback_denies")):
            denied_row(led, ["c1"])
        res, specs = run(led)
        self.assertEqual((res["decision"], res["why"]), ("allow", "ceiling"))
        gaps = [s for s in specs if s[0] == "hook_gap"]
        self.assertEqual([g[3]["kind"] for g in gaps], ["handback_gate_ceiling"])
        self.assertNotIn("handback_denied", [s[0] for s in specs])

    def test_ceiling_one_fewer_denies(self):
        led = Led().registered("c1")
        for _ in range(S.const("C10_handback_denies") - 1):
            denied_row(led, ["c1"])
        self.assertEqual(run(led)[0]["decision"], "deny")

    def test_ceiling_unresolved_only_cap_is_one(self):
        led = Led().unresolved("c1")
        self.assertEqual(run(led)[0]["decision"], "deny")
        denied_row(led, ["c1"])
        self.assertEqual(run(led)[0]["why"], "ceiling")

    def test_ceiling_other_owner_rows_do_not_count(self):
        led = Led().registered("c1")
        for _ in range(5):
            denied_row(led, ["c1"], owner=OTHER)
        self.assertEqual(run(led)[0]["decision"], "deny")

    def test_ceiling_shrinking_set_keeps_count_after_pass(self):
        led = Led().registered("c1").registered("c2", at=T0 + 20)
        denied_row(led, ["c1", "c2"])
        denied_row(led, ["c1", "c2"])
        led.add("dispatched", "c1", T0 + 1, round=1)
        led.add("reviewer_launched", "c1", T0 + 1, round=1, revision=1, launcher="claim-audit-dispatcher", vote=True)
        led.verdicts("c1", T0 + 30, ["CONFIRM", "CONFIRM"])          # c1 PASS; c2 still open and in both rows
        f = F.fold(led.rows, NOW)
        self.assertEqual((f.claims["c1"].state, f.claims["c2"].state), ("PASS", "REGISTERED"))
        res, _ = run(led)
        self.assertEqual((res["decision"], res["why"]), ("allow", "ceiling"))

    def test_ceiling_disjoint_set_starts_afresh(self):
        led = Led().passed("c1")
        denied_row(led, ["c1"])
        denied_row(led, ["c1"])
        led.pending("c3", at=T0 + 40)
        res, _ = run(led)
        self.assertEqual((res["decision"], res["ids"]), ("deny", ["c3"]))


class TestPendingBound(unittest.TestCase):
    """A PENDING claim with a seated round is held until verdict or the C8 valve; never released by C10."""

    def gaps(self, specs):
        return [g[3].get("what") for g in specs if g[0] == "hook_gap"]

    def test_pending_seated_denied_past_c10_without_release(self):
        led = Led().pending("c1")
        for _ in range(S.const("C10_handback_denies") + 1):
            denied_row(led, ["c1"])
        res, specs = run(led)
        self.assertEqual(res["decision"], "deny", res)
        self.assertEqual(self.gaps(specs), [])

    def test_pending_valve_ignores_denies_before_the_round_opened(self):
        led = Led()
        for _ in range(S.const("C8_author_hold_ceiling")):
            denied_row(led, ["c1"])                                     # at T0 + 100, before the round below opens
        led.pending("c1", at=T0 + 200)
        self.assertEqual(F.fold(led.rows, NOW).claims["c1"].state, "PENDING")
        res, specs = run(led)
        # HOOK-CHANGE-TRIAGE hook-message-contract: the C8 valve counts only the `handback_denied` rows after the open time of the current round;
        # failure was "('allow', 'ceiling') != ('deny', 'handback_open')": denies of an earlier round on the same id spent the valve of a fresh round; verdict: ADDED;
        # evidence: _claim_author.py _handback_decision (`valve_count`); action: new test; positive control below: the same number of denies after the open time still releases at C8.
        self.assertEqual(res["decision"], "deny", res)
        self.assertEqual(self.gaps(specs), [])
        for _ in range(S.const("C8_author_hold_ceiling")):
            led.add("handback_denied", None, T0 + 300, OWNER, ids=["c1"])
        res, specs = run(led)
        self.assertEqual((res["decision"], res["why"]), ("allow", "ceiling"))
        self.assertEqual(self.gaps(specs), ["valve"])

    def test_pending_valve_at_c8_denies(self):
        led = Led().pending("c1")
        for _ in range(S.const("C8_author_hold_ceiling") - 1):
            denied_row(led, ["c1"])
        self.assertEqual(run(led)[0]["decision"], "deny")
        denied_row(led, ["c1"])
        res, specs = run(led)
        self.assertEqual((res["decision"], res["why"]), ("allow", "ceiling"))
        self.assertEqual(self.gaps(specs), ["valve"])

    def test_pending_verdict_pass_allows(self):
        led = Led().passed("c1")
        self.assertEqual(run(led)[0]["decision"], "allow")

    def test_registered_released_after_c10_and_unresolved_after_one(self):
        led = Led().registered("c1")
        for _ in range(S.const("C10_handback_denies")):
            denied_row(led, ["c1"])
        res, specs = run(led)
        self.assertEqual((res["why"], self.gaps(specs)), ("ceiling", ["deny_cap"]))
        led = Led().unresolved("c1")
        denied_row(led, ["c1"])
        self.assertEqual(run(led)[0]["why"], "ceiling")

    def test_mixed_pending_and_registered_rest_cap_spent_still_denies_until_the_valve(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: TEST-WRONG, the T4 half of this test pinned the dead `what=t4` arm of the hand-back gate (T4 1320 s lies past the fold's T2 round end 600 s, so a PENDING round never reaches it), which was removed;
        # failure was "('allow', 'ceiling') expected after T4 lowered below T2" no longer reachable by design; verdict: TEST-WRONG (the removed arm's pin only, the cap-spent deny assertions stay and the valve half is added as a positive control);
        # evidence: _claim_author.py _handback_decision (only `deny_cap` and `valve` remain); action: dead-arm assertions dropped, valve release added.
        led = Led().pending("c1").registered("c2", at=T0 + 20)
        for _ in range(S.const("C10_handback_denies") + 1):
            denied_row(led, ["c1", "c2"])
        res, specs = run(led)
        self.assertEqual(res["decision"], "deny", res)
        self.assertEqual(self.gaps(specs), [])
        # HOOK-CHANGE-TRIAGE hook-message-contract: the valve release of the mixed case replaces the dropped T4 release; failure was "none: new check"; verdict: ADDED; evidence: _claim_author.py _handback_decision (`valve_count`); action: assertions added.
        for _ in range(S.const("C8_author_hold_ceiling")):
            denied_row(led, ["c1", "c2"])
        res, specs = run(led)
        self.assertEqual((res["decision"], res["why"]), ("allow", "ceiling"))
        self.assertEqual(self.gaps(specs), ["valve"])


class TestText(unittest.TestCase):
    def text_of(self, led):
        res, _ = run(led)
        self.assertEqual(res["decision"], "deny")
        return res["text"]

    def test_state_text_registered_asks_for_dispatch(self):
        t = self.text_of(Led().registered("c1"))
        self.assertIn("NEXT: Run claim-audit-dispatcher (CLAIMS-YAML:)", t)
        self.assertNotIn("no tool call", t)

    def test_state_text_pending_seated_ends_turn(self):
        t = self.text_of(Led().pending("c1"))
        self.assertIn("NEXT: End the turn with no tool call; the hook wakes you at the verdict.", t)

    def test_state_text_pending_without_seat_asks_for_dispatch(self):
        t = self.text_of(seatless(Led(), "c1"))
        self.assertIn("Run claim-audit-dispatcher", t)
        self.assertNotIn("no tool call", t)

    def test_state_text_unresolved_asks_for_amend(self):
        t = self.text_of(Led().unresolved("c1"))
        # HOOK-CHANGE-TRIAGE: was "Amend it or dispatch it anew"; verdict: TEST-WRONG, evidence: claim_schema.json handback_fix.unresolved now names the real route (amend the same claim file once and send CLAIMS-YAML:, or hand back and report it UNRESOLVED), as `.claude/agents/plan.md` author-return text says; action: pin updated, still exact.
        self.assertIn("Amend the same claim file once and send CLAIMS-YAML:", t)
        self.assertIn("hand back and report it UNRESOLVED", t)
        self.assertNotIn("no tool call", t)

    def test_text_contract_shape(self):
        t = self.text_of(Led().pending("c1").pending("c2", at=T0 + 20))
        lines = t.split("\n")
        self.assertTrue(lines[0].startswith("claim-handback-gate: denied (handback_open) "))
        self.assertTrue(lines[1].startswith("NEXT: "))
        self.assertEqual(len(lines), 2, t)                                  # no generic STOP line for the hand-back kinds
        self.assertFalse(any(x.startswith("STOP: ") for x in lines))
        self.assertIn("c1", lines[0])
        self.assertIn("c2", lines[0])
        self.assertNotIn("status waiting", t)
        self.assertNotIn("state waiting", t)

    def test_kinds_every_hook_row_kind_has_an_owner_entry(self):
        sch = S.schema()
        self.assertIn("handback_denied", sch["event_data"])
        self.assertEqual(sch["events"]["handback_denied"], "claim-handback-gate:S3")
        missing = [k for k in sch["event_data"] if k not in sch["events"]]
        self.assertEqual(missing, [k for k in missing if k not in ("handback_denied",)])
        self.assertIn("handback_denied", sch["events"])
        self.assertIn("handback_open", sch["handback_deny_kinds"])
        self.assertIn("handback_gate_ceiling", sch["hook_gap_kinds"])
        self.assertIn("claim-handback-gate", sch["constants"]["hook_timeouts_s"])
        self.assertIn("C10_handback_denies", sch["constants"])

    def test_child_dispatcher_under_author_session_allowed(self):
        led = Led().pending("c1")
        res, _ = run(led, payload(agent_id="a-disp", agent_type="claim-audit-dispatcher"))
        self.assertEqual(res["decision"], "allow")


class TestLiveDispatcher(unittest.TestCase):
    """A live dispatcher of an open claim denies the hand-back, uncounted against C10; a dead,
    unreadable or T6-expired one falls through to the old bounds."""

    @staticmethod
    def pred(now=NOW, at="1970-01-01T02:46:40Z", mtime=None, **kw):
        import _subagent_live as SL
        item = {"tool_use_id": "tu1", "at": at, "dispatcher_agent_id": "ag1", "caller": AGENT}
        mt = (lambda p: now - 5) if mtime is None else mtime
        return lambda cid: SL.dispatcher_live(cid, now, items=[item], sdir="/x", mtime=mt, delivered=lambda p: False, caller_entries=[], **kw)

    def go(self, led, dl, now=NOW):
        rows = led.rows
        return A.handback_decision(payload(), rows, F.fold(rows, now), now, None, dl)

    def test_live_dispatcher_denies_without_counting(self):
        for name, led in (("registered", Led().registered("c1")), ("pending", Led().pending("c1"))):
            with self.subTest(name):
                # past the C10 cap: without a live dispatcher the registered claim would be released
                for _ in range(S.const("C10_handback_denies")):
                    denied_row(led, ["c1"])
                res, specs = self.go(led, self.pred())
                self.assertEqual((res["decision"], res["kind"], res["why"]), ("deny", "handback_open", "dispatcher-live"), res)
                self.assertNotIn("handback_denied", [x[0] for x in specs])        # not counted against C10
                self.assertNotIn("hook_gap", [x[0] for x in specs])
                self.assertIn("with no tool call", res["text"])
                self.assertTrue(res["text"].startswith("claim-handback-gate: denied (handback_open) "), res["text"])

    def test_dead_unreadable_and_t6_expired_fall_through(self):
        def boom(cid):
            raise RuntimeError("x")
        led = Led().registered("c1")
        for _ in range(S.const("C10_handback_denies")):
            denied_row(led, ["c1"])
        import _subagent_live as SL
        dead = self.pred(mtime=lambda p: NOW - SL.const_e72("T6_idle_s") - 1)
        expired = self.pred(now=10_000.0 + SL.const_e72("T6_dispatcher_wall_s") + 1, mtime=lambda p: 10_000.0 + SL.const_e72("T6_dispatcher_wall_s"))
        for name, dl in (("dead", dead), ("unreadable", boom), ("none", None), ("t6-expired", expired), ("not-callable", "x")):
            with self.subTest(name):
                res, _ = self.go(led, dl)
                self.assertEqual((res["decision"], res["why"]), ("allow", "ceiling"), (name, res))

    def test_dead_dispatcher_first_deny_still_counts(self):
        res, specs = self.go(Led().registered("c1"), lambda c: (False, []))
        self.assertEqual(res["decision"], "deny")
        self.assertEqual([x for x in specs if x[0] == "handback_denied"], [("handback_denied", None, OWNER, {"ids": ["c1"]}, NOW)])

    def test_shell_builds_a_total_predicate(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("claim_handback_gate_live_dispatcher", os.path.join(HOOKS_DIR, "claim-handback-gate.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        pred = mod._dlive({"agent_id": "a1", "agent_type": "debug", "session_id": "s"}, "/nonexistent", NOW)
        self.assertTrue(pred is None or pred("c1") == (False, []))
        self.assertIsNone(mod._dlive("not a dict", None, "bad"))


if __name__ == "__main__":
    unittest.main()
