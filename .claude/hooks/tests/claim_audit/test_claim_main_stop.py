#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Outcome table of `claim-main-stop` (S5 plan section 3): one test per row, named `test_s5_<ID>_<slug>`, A01 to G02, run on
`_claim_stop.stop_decision` over ledgers built row by row (the same decide function the hook shell hands to
`_claim_ledger.transact` and `claim_funnel.py replay` calls). Each test asserts the decision, the block kind, the rows written (kind and
fields) and, where the row changes state, the fold of the ledger after the rows. The hook-level rows of the table (A01 spool, A06 lock
timeout, A07 kill, A10 exception, C12 two blockers, G02 silence) are in `test_claim_main_stop_hook.py`.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_main_stop.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_main_stop.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
SCRIPTS_DIR = os.path.join(REPO_ROOT, ".laiath", "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
import claim_funnel as CF  # noqa: E402
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
import _claim_step as STEP  # noqa: E402
import _claim_stop as ST  # noqa: E402
from test_claim_author_decision import Led  # noqa: E402

SESSION = "s1"
MAIN = "s1:main"
AUTHOR = "s1:a1"
T0 = 10_000.0
C3 = 3
OK = ("fix-full", "LOW", "FULL", "S", True)


def opt(name="fix-full", risk="LOW", income="FULL", cost="S", reversible=True):
    return {"option": name, "risk": risk, "income": income, "cost": cost, "reversible": reversible}


def rec(cid, chosen="fix-full", options=None, **kw):
    return {"claim_id": cid, "options": options if options is not None else [opt(chosen if chosen != "hold-step" else "fix-full")],
            "chosen": chosen, **kw}


def carrier(*records):
    return "done\n```claim-decisions\n" + json.dumps({"claim_followups": list(records)}) + "\n```\n"


def stop(led, text="no block here", now=T0 + 600, extra=None, env=None, ks=None, carrier_=ST.UNSET, reconcile=None, sub=None):
    fold = F.fold(led.rows, now)
    payload = {"session_id": SESSION, "last_assistant_message": text, **(extra or {})}
    return ST.stop_decision(payload, led.rows, fold, now, ks=ks if ks is not None else (False, "", []), env=env if env is not None else {},
                            carrier=carrier_, reconcile=reconcile, subagents_dir=sub, root="/nonexistent")


def apply(led, specs, now=T0 + 600):
    led.rows = L.pseudo_rows(led.rows, specs, now)
    return F.fold(led.rows, now)


def run(led, text="no block here", now=T0 + 600, **kw):
    """One Stop whose rows are appended to the ledger: `(result, specs, fold after)`."""
    res, specs = stop(led, text, now, **kw)
    return res, specs, apply(led, specs, now)


def kinds(specs):
    return [s[0] for s in specs]


def rows_of(specs, kind):
    return [s for s in specs if s[0] == kind]


def blocks(specs):
    return [s[3] for s in specs if s[0] == "main_block"]


def failed(cid="c1", sev=2, owner=MAIN, **kw):
    return Led().fail(cid, sev, T0, owner, **kw)


def two_failed():
    return Led().fail("c1", 2, T0, MAIN).fail("c2", 2, T0, MAIN)


class Base(unittest.TestCase):
    def assertBlock(self, res, kind):
        self.assertEqual((res["decision"], res.get("kind")), ("block", kind), res)

    def assertAllow(self, res):
        self.assertEqual(res["decision"], "allow", res)
        self.assertNotIn("reason", res)

    def assertExecNote(self, res):
        """W7 F-16: an accepted decision is told in a message that blocks nothing: an allow whose `notes` carry the `[exec]` section."""
        self.assertEqual((res["decision"], res.get("kind")), ("allow", None), res)
        self.assertNotIn("reason", res)
        self.assertIn("[exec]", res.get("notes", ""), res)


# ---- A. entry, fail-open, headless --------------------------------------------------------------------------------------------
class TestEntry(Base):
    def test_s5_A01_session_id_unreadable(self):
        led = failed()
        for sid in (None, "", "   ", 5, ["s1"], {"a": 1}):
            fold = F.fold(led.rows, T0 + 600)
            res, specs = ST.stop_decision({"session_id": sid, "last_assistant_message": "x"}, led.rows, fold, T0 + 600, ks=(False, "", []),
                                          env={})
            self.assertEqual((res["decision"], specs), ("none", []), sid)
        res, specs = ST.stop_decision({"last_assistant_message": "x"}, led.rows, F.fold(led.rows, T0), T0, ks=(True, "env", [("flag_off", {}, "k")]),
                                      env={})
        self.assertEqual((res["decision"], specs), ("none", []))           # even an honoured switch writes no flag_off without a session

    def test_s5_A02_subagent_stop_is_ignored(self):
        led = failed()
        for aid in ("a1", "agent-x", 5, ["x"], True):
            res, specs = stop(led, extra={"agent_id": aid})
            self.assertEqual((res["decision"], specs), ("none", []), aid)
        res, _ = stop(led, extra={"agent_id": ""})
        self.assertBlock(res, "notice")                                    # a blank agent_id is main
        res, _ = stop(led, extra={"agent_id": "  "})
        self.assertBlock(res, "notice")

    def test_s5_A03_kill_switch_honoured(self):
        led = failed()
        with tempfile.TemporaryDirectory() as root:
            ks = L.kill_switch_eval(root, "S5", T0 + 600, env={"CLAIM_GATE_BYPASS": f"S5:{T0 + 900}"})
            self.assertTrue(ks[0])
            res, specs = stop(led, ks=ks)
            self.assertEqual(res["decision"], "flag_off")
            self.assertEqual(kinds(specs), ["flag_off"])
            led.rows = L.pseudo_rows(led.rows, specs, T0 + 600)
            res, specs = stop(led, ks=ks)
            self.assertEqual(specs, [])                                    # once per (session, slice, value)
            ks = L.kill_switch_eval(root, "S5", T0 + 600, env={"CLAIM_GATE_BYPASS": f"*:{T0 + 900}"})
            self.assertEqual(stop(led, ks=ks)[0]["decision"], "flag_off")
            ks = L.kill_switch_eval(root, "S5", T0 + 600, env={"CLAIM_GATE_BYPASS": f"S1:{T0 + 900}"})
            self.assertFalse(ks[0])                                        # the switch of another slice is not S5's

    def test_s5_A04_kill_switch_invalid_recorded_once(self):
        led = failed()
        with tempfile.TemporaryDirectory() as root:
            ks = L.kill_switch_eval(root, "S5", T0 + 600, env={"CLAIM_GATE_BYPASS": "S5:never"})
            self.assertFalse(ks[0])
            res, specs = stop(led, ks=ks)
            self.assertBlock(res, "notice")
            self.assertEqual(kinds(specs).count("bypass"), 1)
            self.assertEqual(rows_of(specs, "bypass")[0][3]["kind"], "flag-invalid")
            apply(led, specs)
            res, specs = stop(led, ks=ks)
            self.assertNotIn("bypass", kinds(specs))

    def test_s5_A05_kill_switch_expired_silent(self):
        led = failed()
        with tempfile.TemporaryDirectory() as root:
            ks = L.kill_switch_eval(root, "S5", T0 + 600, env={"CLAIM_GATE_BYPASS": f"S5:{T0}"})
            self.assertEqual((ks[0], ks[2]), (False, []))
            res, specs = stop(led, ks=ks)
            self.assertBlock(res, "notice")
            self.assertNotIn("bypass", kinds(specs))
            self.assertNotIn("flag_off", kinds(specs))

    def test_s5_A08_chain_break_allows(self):
        led = failed()
        fold = F.fold(led.rows, T0 + 600)
        fold.ledger_problems = ["chain_break:seq3"]
        res, specs = ST.stop_decision({"session_id": SESSION, "last_assistant_message": "x"}, led.rows, fold, T0 + 600, ks=(False, "", []), env={},
                                      root=None)                         # no root: the bounded count reads the rows only, no counter file
        self.assertEqual(res["decision"], "fail_open")                       # CA-4 (G32): bounded and recorded, one gap row
        self.assertEqual([(s[0], s[3]) for s in specs], [("hook_gap", {"kind": "chain_break_failopen", "what": "stop", "n": 1, "slice": "S5"})])
        fold.ledger_problems = ["unknown_version:seq3"]                      # any other problem is only recorded
        res, _ = ST.stop_decision({"session_id": SESSION, "last_assistant_message": "x"}, led.rows, fold, T0 + 600, ks=(False, "", []), env={},
                                  root=None)
        self.assertEqual(res["decision"], "block")

    def test_s5_A09_nothing_pending_writes_nothing(self):
        for led in (Led(), Led().passed("c1", T0, MAIN)):
            res, specs = stop(led)
            self.assertAllow(res)
            self.assertEqual(specs, [])
        led = failed()                                                       # an exhausted claim is nothing pending either
        for _ in range(C3 + 1):
            apply(led, stop(led)[1])
        res, specs = stop(led)
        self.assertEqual([s for s in specs if s[0] in ("main_block", "hold_opened_main", "discuss")], [])

    def test_s5_A11_stop_hook_active_never_decides(self):
        outs = []
        for flag in (False, True, None, "yes"):
            led = failed()
            res, specs = stop(led, extra={"stop_hook_active": flag, "prompt_id": "p-%s" % flag})
            outs.append((res["decision"], res.get("kind"), specs))
        self.assertEqual(outs[0], outs[1])
        self.assertEqual(outs[0], outs[2])
        self.assertEqual(outs[0], outs[3])

    def test_s5_A12_headless_decisions_match_interactive(self):
        res_i, sp_i = stop(failed())
        res_h, sp_h = stop(failed(), env={"LAIATH_HEADLESS_GOAL": "1"})
        self.assertEqual((res_i["decision"], res_i["kind"]), (res_h["decision"], res_h["kind"]))
        self.assertEqual([s[:3] for s in sp_i], [s[:3] for s in sp_h])
        self.assertEqual([b["headless"] for b in blocks(sp_i)], [False])
        self.assertEqual([b["headless"] for b in blocks(sp_h)], [True])
        led = failed()
        apply(led, stop(led)[1])
        res, specs = stop(led, carrier(rec("c1")), env={"LAIATH_HEADLESS_GOAL": "1"})
        self.assertAllow(res)
        self.assertEqual(kinds(specs), ["decision", "exec_skipped"])
        self.assertEqual(rows_of(specs, "exec_skipped")[0][3], {"chosen": "fix-full", "headless": True})
        res_x, _sp_x = stop(led, carrier(rec("c1")), env={"LAIATH_HEADLESS_GOAL": "0"})
        self.assertExecNote(res_x)                                          # interactive: the decision is told (W7 F-16: no longer a block)

    def test_s5_A13_reconcile_repairs_before_decision(self):
        led = Led().pending("c1", T0, MAIN)                                    # a launch with no verdict: the stub repairs two answers
        calls = []

        def reconcile(root, session, fold, now, rows, sub):
            calls.append(sub)
            return [("verdict", "c1", MAIN, {"round": 1, "revision": 1, "seat": f"s{i}", "verdict": "REFUTE", "prompt_ok": True,
                                             "finding": {"scope": "core", "impact": "part", "cost": "S"}}, T0 + 100) for i in (0, 1)]
        res, specs = stop(led, reconcile=reconcile, sub="/x/subagents")
        self.assertEqual(calls, ["/x/subagents"])
        self.assertEqual(kinds(specs)[:2], ["verdict", "verdict"])
        self.assertBlock(res, "notice")                                       # decided on the repaired fold
        self.assertEqual(stop(led, reconcile=reconcile, sub=None)[0]["decision"], "allow")


# ---- B. hand-off to main -----------------------------------------------------------------------------------------------------
class TestHandOff(Base):
    def test_s5_B01_fail_grade1_nonblocking_hook_rule(self):
        led = failed(sev=1)
        res, specs, fold = run(led)
        self.assertAllow(res)
        self.assertEqual([(s[0], s[3]) for s in specs], [("closed_hook_rule", {"rule": "grade1-nonblocking"})])
        self.assertEqual((fold.claims["c1"].state, fold.claims["c1"].cause), ("DEFERRED", "hook-rule"))

    def test_s5_B02_fail_grade_2_3_handed_to_main(self):
        for sev in (2, 3):
            led = failed(sev=sev)
            res, specs, fold = run(led)
            self.assertEqual(rows_of(specs, "handed_to_main")[0][3]["cause"], "main-stop")
            self.assertBlock(res, "notice")                                    # falls to C01 in the same Stop
            self.assertEqual(fold.claims["c1"].state, "AWAITING_MAIN")

    def test_s5_B03_fail_grade1_blocking_goes_to_main(self):
        led = failed(sev=1, critical=True)
        res, specs, fold = run(led)
        self.assertEqual(rows_of(specs, "handed_to_main")[0][3]["cause"], "main-stop")
        self.assertNotIn("closed_hook_rule", kinds(specs))
        self.assertBlock(res, "notice")

    def test_s5_B04_unresolved_handed_to_main(self):
        led = Led().unresolved("c1", T0, MAIN)
        res, specs, fold = run(led, now=T0 + 700)
        self.assertEqual(fold.claims["c1"].state, "AWAITING_MAIN")
        self.assertEqual(rows_of(specs, "handed_to_main")[0][3]["cause"], "main-stop")
        self.assertBlock(res, "notice")

    def test_s5_B05_live_owner_hold_defers_the_hand_off(self):
        led = failed(owner=AUTHOR)
        res, specs, fold = run(led)
        self.assertAllow(res)
        self.assertEqual(specs, [])
        self.assertEqual(fold.claims["c1"].state, "FAIL")

    def test_s5_B06_t1_hand_off_is_back_dated(self):
        led = failed()
        last = F.fold(led.rows, T0 + 600).claims["c1"].last_ts
        res, specs = stop(led, now=last + 1800 + 10)
        h = rows_of(specs, "handed_to_main")[0]
        self.assertEqual((h[3]["cause"], h[4]), ("timer", last + 1800))
        led = failed(sev=1)
        last = F.fold(led.rows, T0 + 600).claims["c1"].last_ts
        res, specs = stop(led, now=last + 1800 + 10)
        h = rows_of(specs, "closed_hook_rule")[0]
        self.assertEqual((h[3]["rule"], h[4]), ("t1-idle", last + 1800))
        self.assertEqual(stop(led, now=last + 1800 + 10)[1], specs)            # idempotent until written
        led2 = Led()
        led2.rows = L.pseudo_rows(led.rows, specs, last + 1810)
        self.assertEqual(rows_of(stop(led2, now=last + 1900)[1], "closed_hook_rule"), [])


# HOOK-CHANGE-TRIAGE 2026-11-28: _claim_stop.py the hand-off notice carries one cause word (no_seat, insufficient or refuted);
# failure was "none (new coverage)"; verdict: ADDED; evidence: .claude/hooks/_claim_stop.py _handoff_cause;
# action: test added (positive control: each state names its own word and no other).
class TestHandOffCause(Base):
    WORDS = ("no_seat", "insufficient", "refuted")

    # HOOK-CHANGE-TRIAGE 2026-11-28: _claim_stop.py the hand-off notice carries one cause word (helper for the cause tests); verdict: ADDED;
    # failure was "none (new coverage)"; evidence: _claim_stop.py _handoff_cause; action: test added.
    def _notice(self, led):
        led.add("handed_to_main", None, T0 + 40, AUTHOR, cause="ceiling", claims=["c1"])
        res, _specs, _fold = run(led, now=T0 + 50)
        self.assertBlock(res, "notice")
        line = [x for x in res["reason"].splitlines() if x.removeprefix("DETAIL: ").startswith("- claim c1")]
        self.assertEqual(len(line), 1, res["reason"])
        return line[0]

    # HOOK-CHANGE-TRIAGE 2026-11-28: _claim_stop.py the hand-off notice carries one cause word (the word check: its own word and no other); verdict: ADDED;
    # failure was "none (new coverage)"; evidence: _claim_stop.py _handoff_cause; action: test added.
    def _assert_word(self, line, word):
        self.assertIn(f"route R1, re-audit owner: main; cause {word}", line)
        for other in self.WORDS:
            if other != word:
                self.assertNotIn(f"cause {other}", line)

    def test_cause_refuted(self):
        self._assert_word(self._notice(Led().fail("c1", sev=2, at=T0, owner=AUTHOR)), "refuted")

    def test_cause_insufficient(self):
        self._assert_word(self._notice(Led().unresolved("c1", T0, AUTHOR)), "insufficient")

    def test_cause_no_seat(self):
        led = Led().registered("c1", T0, AUTHOR, critical=True)
        led.add("hold_opened_author", None, T0 + 1, AUTHOR, claims=["c1"])
        self._assert_word(self._notice(led), "no_seat")

    # HOOK-CHANGE-TRIAGE 2026-11-28: _claim_stop.py the main-owned main-stop hand-off names its cause; verdict: ADDED;
    # failure was "none (new coverage)"; evidence: _claim_stop.py _handoff_note; action: test added.
    def test_main_owned_main_stop_hand_off_names_cause(self):
        res, _specs, _fold = run(failed(sev=2))
        self.assertIn("route R6, re-audit owner: main; cause refuted", res["reason"])


# ---- C. the main-decision hold -----------------------------------------------------------------------------------------------
class TestHold(Base):
    def test_s5_C01_notice_is_block_one(self):
        led = failed()
        res, specs, fold = run(led)
        self.assertBlock(res, "notice")
        # HOOK-CHANGE-TRIAGE hook-message-contract: _claim_stop.py block system is None;
        # failure was "'NoneType' object has no attribute 'startswith'"; verdict: TEST-WRONG;
        # evidence: SID-009 M3; action: test edited.
        self.assertIsNone(res.get("system"))
        self.assertIn("c1", res["reason"])
        self.assertIn("claim-decisions", res["reason"])
        self.assertEqual([s[0] for s in specs if s[0] in ("hold_opened_main", "ladder_requested", "main_block")],
                         ["hold_opened_main", "ladder_requested", "main_block"])
        self.assertEqual(rows_of(specs, "hold_opened_main")[0][3], {"state": "AWAITING_MAIN"})
        self.assertEqual(blocks(specs), [{"target": "main", "n": 1, "cause": "notice", "headless": False}])
        self.assertEqual(fold.claims["c1"].mhold["blocks"], 1)

    def test_s5_C02_several_claims_one_block_cut_is_not_counted(self):
        led = Led()
        for i in range(1, 8):
            led.fail(f"c{i}", 2, T0, MAIN)
        res, specs, fold = run(led)
        self.assertBlock(res, "notice")
        n_max = S.const("ladder_notice_claims_max")
        self.assertEqual(n_max, 5)
        shown = [f"c{i}" for i in range(1, 8) if f"- claim c{i} " in res["reason"]]
        self.assertEqual(shown, [f"c{i}" for i in range(1, n_max + 1)])
        self.assertIn("2 more claim(s)", res["reason"])
        delivered = {s[1] for s in specs if s[0] in ("hold_opened_main", "ladder_requested", "main_block")}
        self.assertEqual(delivered, set(shown))                                # a cut claim has no delivery row and spends nothing
        for cid in ("c6", "c7"):
            self.assertIsNone(fold.claims[cid].mhold)
            self.assertEqual(fold.claims[cid].state, "AWAITING_MAIN")          # the hand-off row stays
        res2, specs2, fold2 = run(led, now=T0 + 601)
        self.assertEqual({b for b in (s[1] for s in specs2 if s[0] == "hold_opened_main")}, {"c6", "c7"})
        # the cap of five claims is one cap of the block: the two new notices come first, three reminders follow, two wait
        self.assertEqual({fold2.claims[f"c{i}"].mhold["blocks"] for i in range(1, 4)}, {2})
        self.assertEqual({fold2.claims[f"c{i}"].mhold["blocks"] for i in (4, 5)}, {1})
        self.assertLessEqual(len(res["reason"]), S.const("stop_reason_max_chars"))

    def test_s5_C02_a_long_label_cut_by_characters(self):
        led = Led()
        for i in range(1, 5):
            led.fail(f"c{i}", 2, T0, MAIN, label="x" * 400)
        old = S.schema()["constants"]["stop_reason_max_chars"]
        S.schema()["constants"]["stop_reason_max_chars"] = 3000
        try:
            res, specs, fold = run(led)
        finally:
            S.schema()["constants"]["stop_reason_max_chars"] = old
        self.assertLessEqual(len(res["reason"]), 3000)
        delivered = {s[1] for s in specs if s[0] == "main_block"}
        self.assertTrue(delivered and len(delivered) < 4, delivered)
        self.assertEqual(delivered, {cid for cid, c in fold.claims.items() if c.mhold})

    def test_s5_C03_blocking_orphan_noticed_once(self):
        led = Led().registered("c1", T0, MAIN, critical=True)
        res, specs, fold = run(led, now=T0 + 1900)
        self.assertEqual((fold.claims["c1"].state, fold.claims["c1"].cause), ("ORPHANED", "never-dispatched"))
        self.assertBlock(res, "notice")
        self.assertEqual(rows_of(specs, "hold_opened_main")[0][3], {"state": "ORPHANED"})

    def test_s5_C04_nonblocking_orphan_not_noticed(self):
        led = Led().registered("c1", T0, MAIN)
        res, specs, fold = run(led, now=T0 + 1900)
        self.assertAllow(res)
        self.assertEqual(fold.claims["c1"].state, "ORPHANED")
        self.assertEqual({s[0] for s in specs}, {"orphaned"})

    def test_s5_C05_decided_orphan_not_noticed_again(self):
        led = failed()
        apply(led, stop(led)[1])
        res, specs, fold = run(led, carrier(rec("c1")))
        self.assertEqual(fold.claims["c1"].decided, "fix-full")
        late = fold.claims["c1"].last_ts + 1800 + 5
        res, specs, fold = run(led, now=late)
        self.assertEqual((fold.claims["c1"].state, fold.claims["c1"].cause), ("ORPHANED", "fix-unregistered"))
        self.assertAllow(res)
        self.assertEqual([s for s in specs if s[0] in ("hold_opened_main", "main_block", "ladder_requested")], [])
        self.assertTrue(fold.claims["c1"].mhold_done)

    def test_s5_C06_not_decidable_gets_no_notice(self):
        for led in (Led().registered("c1", T0, MAIN), Led().pending("c1", T0, MAIN)):
            res, specs = stop(led, now=T0 + 100)
            self.assertAllow(res)
            self.assertEqual(specs, [])

    def test_s5_C07_reminder_blocks_two_and_three(self):
        led = failed()
        run(led)
        for n in (2, 3):
            res, specs, fold = run(led, now=T0 + 600 + n)
            self.assertBlock(res, "reminder")
            self.assertEqual(blocks(specs), [{"target": "main", "n": n, "cause": "reminder", "headless": False}])
            self.assertNotIn("ladder_requested", kinds(specs))
            self.assertNotIn("hold_opened_main", kinds(specs))
            self.assertEqual(fold.claims["c1"].mhold["blocks"], n)

    def test_s5_C08_fourth_stop_expires_the_hold(self):
        led = failed()
        for i in range(C3):
            run(led, now=T0 + 600 + i)
        res, specs, fold = run(led, now=T0 + 700)
        self.assertAllow(res)
        self.assertEqual([(s[0], s[3]) for s in specs if s[0] in ("discuss", "orphaned")],
                         [("discuss", {"cause": "c3"}), ("orphaned", {"cause": "no-decision"})])
        c = fold.claims["c1"]
        self.assertEqual((c.state, c.cause, c.mhold, c.mhold_done), ("ORPHANED", "no-decision", None, True))
        self.assertEqual(rows_of(specs, "orphaned")[0][4], T0 + 700)

    def test_s5_C09_t1_ends_the_hold(self):
        led = failed()
        run(led)
        last = F.fold(led.rows, T0 + 600).claims["c1"].last_ts
        res, specs, fold = run(led, now=last + 1800 + 20)
        self.assertAllow(res)
        d = rows_of(specs, "discuss")[0]
        self.assertEqual((d[3]["cause"], d[4]), ("t1", last + 1800))
        self.assertEqual((fold.claims["c1"].state, fold.claims["c1"].cause), ("ORPHANED", "no-decision"))
        self.assertEqual(rows_of(stop(led, now=last + 1900)[1], "discuss"), [])      # written once

    def test_s5_C10_exhausted_claim_not_renoticed(self):
        led = failed()
        for i in range(C3 + 1):
            run(led, now=T0 + 600 + i)
        for i in range(3):
            res, specs, _f = run(led, now=T0 + 700 + i)
            self.assertAllow(res)
            self.assertEqual([s for s in specs if s[0] in ("hold_opened_main", "main_block", "ladder_requested", "discuss")], [])

    def test_s5_C11_co_located_blocker_cannot_burn_c3(self):
        led = failed()
        run(led)                                                           # block 1
        for i in range(5):                                                 # a Stop that S5 allows counts nothing: here, no pending claim
            res, specs = stop(Led().passed("c9", T0, MAIN), now=T0 + 600 + i)
            self.assertEqual((res["decision"], specs), ("allow", []))
        self.assertEqual(F.fold(led.rows, T0 + 700).claims["c1"].mhold["blocks"], 1)

    def test_s5_C12_two_blockers_one_stop(self):
        led = failed()
        res, specs, fold = run(led, extra={"stop_hook_active": True, "hook_event_name": "Stop"})
        self.assertBlock(res, "notice")
        self.assertEqual(len(blocks(specs)), 1)                            # S5's own block is written whatever else blocks the Stop
        self.assertEqual(fold.claims["c1"].mhold["blocks"], 1)

    def test_s5_C13_retry_counts_one_block_each(self):
        led = failed()
        run(led, extra={"stop_hook_active": False})
        for n, flag in ((2, True), (3, True)):
            res, specs, fold = run(led, extra={"stop_hook_active": flag}, now=T0 + 600 + n)
            self.assertEqual(blocks(specs)[0]["n"], n)
        self.assertEqual(run(led, extra={"stop_hook_active": True}, now=T0 + 700)[0]["decision"], "allow")

    def test_s5_C14_main_block_never_restarts_t1(self):
        led = failed()
        _r, _s, fold = run(led)                                            # the hand-off row moves last_ts once, a block never does
        before = fold.claims["c1"].last_ts
        for i in range(2):
            _r, _s, fold = run(led, now=T0 + 600 + 100 * i)
            self.assertEqual(fold.claims["c1"].last_ts, before)
        self.assertEqual(fold.claims["c1"].mhold["blocks"], 3)

    def test_s5_C15_amendment_starts_a_new_episode(self):
        led = failed()
        run(led)
        led.add("amended", "c1", T0 + 650, MAIN, text="the fixed text", reason="fixed the cause")
        fold = F.fold(led.rows, T0 + 660)
        c = fold.claims["c1"]
        self.assertEqual((c.state, c.mhold, c.decided, c.mhold_done, c.rej), ("REGISTERED", None, "", False, 0))
        res, specs = stop(led, now=T0 + 660)
        self.assertAllow(res)                                                 # REGISTERED: nothing to notice yet
        self.assertEqual(specs, [])
        led.add("dispatched", "c1", T0 + 670, MAIN, round=1)
        for i, seat in enumerate(("s0", "s1")):
            led.add("verdict", "c1", T0 + 680 + i, MAIN, round=1, revision=2, seat=seat, verdict="REFUTE", prompt_ok=True,
                    finding={"scope": "core", "impact": "part", "cost": "S"})
        res, specs, fold = run(led, now=T0 + 700)
        self.assertBlock(res, "notice")
        self.assertEqual(blocks(specs)[0]["n"], 1)                            # a new epoch: block one again


# ---- D. decisions ------------------------------------------------------------------------------------------------------------
def held(led=None, **kw):
    """A ledger whose claim c1 (FAIL, grade 2, main's) has its main hold open (block 1 delivered)."""
    led = led if led is not None else Led().fail("c1", 2, T0, MAIN, **kw)
    run(led)
    return led


def down(**kw):
    return Led().fail("c1", 2, T0, MAIN, critical=True, downstream="dstream-a", **kw)


def why_of(specs):
    return [(s[1], s[3]["why"]) for s in specs if s[0] == "ladder_rejected"]


class TestCarrier(Base):
    def test_s5_D01_no_carrier_is_a_reminder(self):
        led = held()
        res, specs, fold = run(led, "I did something else.", now=T0 + 601)
        self.assertBlock(res, "reminder")
        self.assertEqual(blocks(specs), [{"target": "main", "n": 2, "cause": "reminder", "headless": False}])
        self.assertEqual(kinds(specs), ["main_block"])

    def test_s5_D02_carrier_field_unreadable_falls_back(self):
        led = held()
        res, specs, _f = run(led, carrier_=None, now=T0 + 601)
        self.assertBlock(res, "reminder")
        self.assertTrue(res["carrier_unreadable"])
        self.assertEqual(kinds(specs), ["main_block"])
        res, _specs = stop(Led().passed("c1", T0, MAIN), carrier_=None)
        self.assertFalse(res["carrier_unreadable"])                          # nothing waits for a decision: not a gap
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.jsonl")
            lines = [{"type": "user", "message": {"role": "user", "content": "q"}},
                     {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "first"}]}},
                     {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": carrier(rec("c1"))}]}},
                     {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use", "name": "Bash", "input": {}}]}}]
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(json.dumps(x) for x in lines) + "\nnot json\n")
            for msg in ("", "   ", None, 5, ["x"]):
                got = ST.carrier_text({"last_assistant_message": msg, "transcript_path": path})
                self.assertEqual(got, carrier(rec("c1")), msg)
            self.assertEqual(ST.carrier_text({"last_assistant_message": "direct", "transcript_path": path}), "direct")
            self.assertEqual(ST.carrier_text({"last_assistant_message": "direct", "agent_transcript_path": path}), "direct")
            res, specs, _f = run(led, ST.carrier_text({"last_assistant_message": "", "transcript_path": path}), now=T0 + 602)
            self.assertExecNote(res)                                    # the transcript fallback carried the decision
            self.assertIsNone(ST.carrier_text({"last_assistant_message": "", "transcript_path": os.path.join(d, "missing")}))
            self.assertIsNone(ST.carrier_text({"last_assistant_message": "", "transcript_path": d}))
            fifo = os.path.join(d, "fifo")
            os.mkfifo(fifo)
            self.assertIsNone(ST.carrier_text({"last_assistant_message": "", "transcript_path": fifo}))
            for bad in (None, 5, [], "x"):
                self.assertIsNone(ST.carrier_text(bad))
                self.assertIsNone(ST.carrier_text({"last_assistant_message": "", "transcript_path": bad}))

    def test_s5_D03_unparseable_carrier_counts_once_per_hold(self):
        led = two_failed()
        run(led)
        for text in ("x\n```claim-decisions\n{not json\n```\n", "```claim-decisions\n[1,2]\n```", "```claim-decisions\n{\"claim_followups\": 3}\n```",
                     "```claim-decisions\n{\"claim_followups\": []}"):
            lc = Led()
            lc.rows = list(led.rows)
            res, specs, fold = run(lc, text, now=T0 + 601)
            self.assertBlock(res, "rejected")
            self.assertEqual(why_of(specs), [(None, "record_shape")], text)
            self.assertEqual(blocks(specs), [{"target": "main", "n": 2, "cause": "rejected", "headless": False}] * 2)
            self.assertEqual({s[1] for s in specs if s[0] == "main_block"}, {"c1", "c2"})
            self.assertEqual(fold.norec, 0)
        res, specs, fold = run(Led().passed("c9", T0, MAIN).pending("c8", T0, MAIN), "```claim-decisions\n{bad\n```")
        self.assertEqual(kinds(specs), ["ladder_rejected", "main_block"])      # no hold covers it: the session budget
        self.assertEqual((specs[1][1], specs[1][3]["target"]), (None, "reject"))
        self.assertEqual(fold.norec, 1)

    def test_s5_D04_fix_decision_accepted(self):
        for chosen in ("fix-full", "fix-staged"):
            led = held()
            res, specs, fold = run(led, carrier(rec("c1", chosen)), now=T0 + 601)
            self.assertExecNote(res)
            d = rows_of(specs, "decision")[0][3]
            self.assertEqual((d["chosen"], d["winner"], d["accepted_risk"], d["forced"], d["downstream_type"]), (chosen, chosen, False, False, None))
            self.assertEqual(len(d["rec_hash"]), 16)
            self.assertEqual(kinds(specs), ["decision", "exec_block"])
            c = fold.claims["c1"]
            self.assertEqual((c.state, c.cause, c.decided, c.mhold, c.mhold_done), ("AWAITING_MAIN", "decided", chosen, None, True))
            self.assertEqual(blocks(specs), [])                              # the hold that accepted a decision is not charged

    def test_s5_D05_contain_defer_accepted_when_allowed(self):
        for chosen in ("contain", "defer"):
            led = held()
            res, specs, fold = run(led, carrier(rec("c1", chosen, options=[opt(chosen)])), now=T0 + 601)
            self.assertExecNote(res)
            self.assertEqual((fold.claims["c1"].state, fold.claims["c1"].cause), ("DEFERRED", chosen))
        led = held(critical=True)                                           # blocking class: containment and revisit given
        r = rec("c1", "contain", options=[opt("contain")], containment="behind a flag", revisit="next release")
        res, specs, fold = run(led, carrier(r), now=T0 + 601)
        d = rows_of(specs, "decision")[0][3]
        self.assertEqual((d["containment"], d["revisit"]), ("behind a flag", "next release"))
        self.assertEqual(fold.claims["c1"].state, "DEFERRED")
        led = held(critical=True, downstream="dstream-a")                  # rev_exhausted lifts the exclusion
        led.add("rev_exhausted", "c1", T0 + 700, MAIN, revision=1)
        r = rec("c1", "defer", options=[opt("defer")], containment="x", revisit="y")
        res, specs, fold = run(led, carrier(r), now=T0 + 701)
        self.assertEqual(fold.claims["c1"].cause, "defer")

    def test_s5_D06_hold_step_accepted_opens_fresh_budget(self):
        led = held(led=down())
        r = rec("c1", "hold-step", options=[opt("hold-step")], downstream_type="dstream-a")
        res, specs, fold = run(led, carrier(r), now=T0 + 601)
        self.assertExecNote(res)
        self.assertEqual(kinds(specs), ["decision", "hold_opened_step", "research_row", "exec_block"])
        self.assertEqual(rows_of(specs, "hold_opened_step")[0][3], {"type": "dstream-a", "source": "decision"})
        self.assertEqual(rows_of(specs, "research_row")[0][3]["type"], "dstream-a")
        c = fold.claims["c1"]
        self.assertEqual((c.decided, c.dtype, c.step["dstream-a"]["state"], c.step["dstream-a"]["blocks"]), ("hold-step", "dstream-a", "open", 0))
        self.assertEqual(rows_of(specs, "decision")[0][3]["forced"], False)

    def test_s5_D07_med_winner_is_accepted_risk(self):
        led = held()
        r = rec("c1", "fix-full", options=[opt("fix-full", risk="MED")], containment="monitored")
        res, specs, _f = run(led, carrier(r), now=T0 + 601)
        d = rows_of(specs, "decision")[0][3]
        self.assertEqual((d["accepted_risk"], d["containment"]), (True, "monitored"))
        self.assertExecNote(res)

    def test_s5_D08_med_without_containment_rejected(self):
        for cont in (None, "", "  "):
            led = held()
            kw = {} if cont is None else {"containment": cont}
            res, specs, fold = run(led, carrier(rec("c1", "fix-full", options=[opt("fix-full", risk="MED")], **kw)), now=T0 + 601)
            self.assertEqual(why_of(specs), [("c1", "med_no_containment")])
            self.assertBlock(res, "rejected")
            self.assertEqual(blocks(specs), [{"target": "main", "n": 2, "cause": "rejected", "headless": False}])
            self.assertEqual(fold.claims["c1"].mhold["blocks"], 2)           # a refusal clears nothing and counts as the block
            self.assertEqual(fold.claims["c1"].decided, "")

    def test_s5_D09_no_eligible_forces_hold_step(self):
        led = held(led=down())
        r = rec("c1", "hold-step", options=[opt("fix-full", risk="HIGH")], downstream_type="dstream-a")
        res, specs, fold = run(led, carrier(r), now=T0 + 601)
        d = rows_of(specs, "decision")[0][3]
        self.assertEqual((d["chosen"], d["winner"], d["forced"]), ("hold-step", "hold-step", True))
        self.assertIn("hold_opened_step", kinds(specs))

    def test_s5_D10_no_eligible_other_choice_rejected(self):
        led = held(led=down())
        res, specs, _f = run(led, carrier(rec("c1", "fix-full", options=[opt("fix-full", risk="HIGH")])), now=T0 + 601)
        self.assertEqual(why_of(specs), [("c1", "winner_mismatch")])
        self.assertEqual(rows_of(specs, "ladder_rejected")[0][3]["winner"], "hold-step")
        self.assertIn("The computed winner is hold-step.", res["reason"])

    def test_s5_D11_no_eligible_without_downstream_rejected(self):
        led = held()
        res, specs, _f = run(led, carrier(rec("c1", "fix-full", options=[opt("fix-full", risk="HIGH")])), now=T0 + 601)
        self.assertEqual(why_of(specs), [("c1", "no_eligible")])
        res, specs, _f = run(held(), carrier(rec("c1", "hold-step", options=[opt("fix-full", risk="HIGH")], downstream_type="x")), now=T0 + 601)
        self.assertEqual(why_of(specs), [("c1", "no_eligible")])

    def test_s5_D12_chosen_differs_from_winner_rejected(self):
        led = held()
        r = rec("c1", "fix-staged", options=[opt("fix-full"), opt("fix-staged", cost="M")])
        res, specs, _f = run(led, carrier(r), now=T0 + 601)
        self.assertEqual(why_of(specs), [("c1", "winner_mismatch")])
        self.assertEqual(rows_of(specs, "ladder_rejected")[0][3]["winner"], "fix-full")
        for options, chosen, win in (([opt("fix-full", income="PARTIAL"), opt("fix-staged")], "fix-full", "fix-staged"),
                                     ([opt("fix-full", risk="MED"), opt("fix-staged")], "fix-full", "fix-staged"),
                                     ([opt("fix-staged"), opt("fix-full")], "fix-staged", "fix-full")):      # a tie breaks by name
            res, specs, _f = run(held(), carrier(rec("c1", chosen, options=options, containment="c")), now=T0 + 601)
            self.assertEqual(why_of(specs), [("c1", "winner_mismatch")], options)
            self.assertEqual(rows_of(specs, "ladder_rejected")[0][3]["winner"], win)

    def test_s5_D13_empty_options_rejected(self):
        res, specs, _f = run(held(), carrier(rec("c1", "fix-full", options=[])), now=T0 + 601)
        self.assertEqual(why_of(specs), [("c1", "empty_options")])

    def test_s5_D14_duplicate_option_rejected(self):
        res, specs, _f = run(held(), carrier(rec("c1", "fix-full", options=[opt("fix-full"), opt("fix-full", cost="M")])), now=T0 + 601)
        self.assertEqual(why_of(specs), [("c1", "duplicate_option")])

    def test_s5_D15_unknown_option_name_rejected(self):
        for name in ("fix", "FIX-FULL", "", None, 7):
            res, specs, _f = run(held(), carrier(rec("c1", "fix-full", options=[{**opt(), "option": name}])), now=T0 + 601)
            self.assertEqual(why_of(specs), [("c1", "option_name")], name)

    def test_s5_D16_enum_value_rejected(self):
        for field, val in (("risk", "low"), ("income", "ALL"), ("cost", "XL"), ("risk", None), ("cost", 3)):
            res, specs, _f = run(held(), carrier(rec("c1", "fix-full", options=[{**opt(), field: val}])), now=T0 + 601)
            self.assertEqual(why_of(specs), [("c1", "enum_value")], (field, val))

    def test_s5_D17_reversible_not_bool_rejected(self):
        for val in ("true", 1, 0, None, [], "yes"):
            o = {**opt(), "reversible": val}
            res, specs, _f = run(held(), carrier(rec("c1", "fix-full", options=[o])), now=T0 + 601)
            self.assertEqual(why_of(specs), [("c1", "reversible_type")], val)
        o = dict(opt())
        del o["reversible"]
        res, specs, _f = run(held(), carrier(rec("c1", "fix-full", options=[o])), now=T0 + 601)
        self.assertEqual(why_of(specs), [("c1", "reversible_type")])

    def test_s5_D18_chosen_not_in_options_rejected(self):
        for chosen in ("defer", "nope", None, 3, ""):
            res, specs, _f = run(held(), carrier(rec("c1", chosen, options=[opt("fix-full")])), now=T0 + 601)
            self.assertEqual(why_of(specs), [("c1", "chosen_missing")], chosen)

    def test_s5_D19_hold_step_wrong_type_rejected(self):
        for dtype in ("dstream-b", "", 4, "DSTREAM-A", " dstream-a"):
            r = rec("c1", "hold-step", options=[opt("hold-step")], downstream_type=dtype)
            res, specs, _f = run(held(led=down()), carrier(r), now=T0 + 601)
            self.assertEqual(why_of(specs), [("c1", "hold_step_type")], dtype)

    def test_s5_D19b_hold_step_absent_type_defaults_to_the_claims_downstream(self):
        r = rec("c1", "hold-step", options=[opt("hold-step")])                      # no downstream_type (I-03)
        res, specs, _f = run(held(led=down()), carrier(r), now=T0 + 601)
        self.assertEqual(why_of(specs), [])

    def test_s5_D20_blocking_contain_without_text_rejected(self):
        for cont, rev in ((None, "next"), ("flag", None), ("", "next"), ("flag", "  "), ("  ", "  ")):
            kw = {k: v for k, v in (("containment", cont), ("revisit", rev)) if v is not None}
            res, specs, _f = run(held(critical=True), carrier(rec("c1", "contain", options=[opt("contain")], **kw)), now=T0 + 601)
            self.assertEqual(why_of(specs), [("c1", "containment_required")], (cont, rev))

    def test_s5_D21_contain_defer_excluded_when_blocks_target(self):
        for chosen in ("contain", "defer"):
            r = rec("c1", chosen, options=[opt(chosen), opt("fix-staged", risk="MED", income="PARTIAL", cost="M")], containment="c", revisit="r")
            res, specs, _f = run(held(led=down()), carrier(r), now=T0 + 601)
            self.assertEqual(why_of(specs), [("c1", "winner_mismatch")], chosen)
            self.assertEqual(rows_of(specs, "ladder_rejected")[0][3]["winner"], "fix-staged")

    def test_s5_D22_irreversible_forced_high(self):
        led = held(irrev=True)
        options = [opt("fix-full", reversible=False), opt("fix-staged", income="PARTIAL")]
        res, specs, _f = run(led, carrier(rec("c1", "fix-full", options=options)), now=T0 + 601)
        self.assertEqual(why_of(specs), [("c1", "winner_mismatch")])
        self.assertEqual(rows_of(specs, "ladder_rejected")[0][3]["winner"], "fix-staged")
        res, specs, fold = run(led, carrier(rec("c1", "fix-staged", options=options)), now=T0 + 602)
        self.assertEqual(fold.claims["c1"].decided, "fix-staged")
        res, specs, _f = run(held(), carrier(rec("c1", "fix-full", options=[opt("fix-full", reversible=False)])), now=T0 + 601)
        self.assertEqual(kinds(specs), ["decision", "exec_block"])           # the same option of a reversible claim wins

    def test_s5_D23_decision_on_non_decidable_rejected(self):
        for led, state in ((Led().registered("c1", T0, MAIN), "REGISTERED"), (Led().pending("c1", T0, MAIN), "PENDING"),
                           (Led().passed("c1", T0, MAIN).pending("c2", T0, MAIN), "PASS")):
            res, specs, fold = run(led, carrier(rec("c1")), now=T0 + 100)
            self.assertEqual(why_of(specs), [("c1", "not_decidable")], state)
            self.assertEqual(rows_of(specs, "ladder_rejected")[0][3]["state"], state)
            self.assertIn(f"The claim is {state}.", res["reason"])
            self.assertEqual(blocks(specs), [{"target": "reject", "n": 1, "cause": "rejected", "headless": False}])
            self.assertEqual(fold.claims["c1"].rej, 1)

    def test_s5_D24_second_decision_rejected_until_fix_unregistered(self):
        led = held()
        run(led, carrier(rec("c1", "fix-full")), now=T0 + 601)
        res, specs, fold = run(led, carrier(rec("c1", "fix-staged")), now=T0 + 602)
        self.assertEqual(why_of(specs), [("c1", "already_decided")])
        self.assertEqual(rows_of(specs, "ladder_rejected")[0][3]["state"], "AWAITING_MAIN")
        self.assertEqual(fold.claims["c1"].decided, "fix-full")

    def test_s5_D25_unknown_claim_rejected(self):
        led = Led().passed("c9", T0, MAIN).pending("c8", T0, MAIN)         # something is pending: the carrier is read (A09)
        res, specs, fold = run(led, carrier(rec("c99")))
        self.assertEqual(why_of(specs), [(None, "unknown_claim")])
        self.assertIn("c99", res["reason"])
        self.assertEqual(blocks(specs), [{"target": "reject", "n": 1, "cause": "rejected", "headless": False}])
        self.assertIsNone(specs[-1][1])
        self.assertEqual(fold.norec, 1)
        long_id = "c" + "9" * 300
        res, specs = stop(Led().passed("c9", T0, MAIN).pending("c8", T0, MAIN), carrier(rec(long_id)))
        self.assertEqual(why_of(specs), [(None, "record_shape")])           # over-long, NUL or blank ids name no claim
        res, specs = stop(Led().passed("c9", T0, MAIN).pending("c8", T0, MAIN), carrier(rec("c1\u0000")))
        self.assertEqual(why_of(specs), [(None, "record_shape")])

    def test_s5_D26_orphaned_accepts_a_decision(self):
        led = failed()
        for i in range(C3 + 1):
            run(led, now=T0 + 600 + i)
        self.assertEqual(F.fold(led.rows, T0 + 700).claims["c1"].state, "ORPHANED")
        res, specs, fold = run(led, carrier(rec("c1")), now=T0 + 701)
        self.assertExecNote(res)
        self.assertEqual((fold.claims["c1"].state, fold.claims["c1"].decided), ("AWAITING_MAIN", "fix-full"))

    def test_s5_D27_fix_unregistered_accepts_new_decision(self):
        led = held()
        r = rec("c1", "fix-full")
        run(led, carrier(r), now=T0 + 601)
        late = F.fold(led.rows, T0 + 601).claims["c1"].last_ts + 1800 + 5
        res, specs, fold = run(led, carrier(r), now=late)                     # the SAME record is read again after the exit
        c = fold.claims["c1"]
        self.assertExecNote(res)
        self.assertEqual((c.state, c.cause, c.decided), ("AWAITING_MAIN", "decided", "fix-full"))
        self.assertEqual(kinds(specs).count("decision"), 1)

    def test_s5_D28_main_decides_any_owners_claim(self):
        led = Led().fail("c1", 2, T0, AUTHOR)
        res, specs, fold = run(led, carrier(rec("c1")))
        self.assertExecNote(res)
        self.assertEqual(fold.claims["c1"].decided, "fix-full")

    def test_s5_D29_reread_carrier_is_idempotent(self):
        led = held()
        text = carrier(rec("c1", "fix-staged", options=[opt("fix-full"), opt("fix-staged", cost="M")]))
        res, specs, fold = run(led, text, now=T0 + 601)
        self.assertEqual(why_of(specs), [("c1", "winner_mismatch")])
        res2, specs2, fold2 = run(led, text, now=T0 + 602)
        self.assertEqual(why_of(specs2), [])                                  # read for its claim already: skipped silently
        self.assertEqual(res2["skipped"], 1)
        self.assertEqual(blocks(specs2)[0]["cause"], "reminder")
        ok = carrier(rec("c1"))
        run(led, ok, now=T0 + 603)
        self.assertEqual(stop(led, ok, now=T0 + 604)[0]["skipped"], 1)

    def test_s5_D30_duplicate_record_in_one_carrier(self):
        led = held()
        res, specs, fold = run(led, carrier(rec("c1", "fix-full"), rec("c1", "fix-staged")), now=T0 + 601)
        self.assertEqual(kinds(specs).count("decision"), 1)
        self.assertEqual(why_of(specs), [("c1", "already_decided")])
        led = held()
        res, specs, fold = run(led, carrier(rec("c1"), rec("c1")), now=T0 + 601)
        self.assertEqual((kinds(specs).count("decision"), res["skipped"]), (1, 1))

    def test_s5_D31_several_records_one_block(self):
        led = two_failed()
        run(led)
        res, specs, fold = run(led, carrier(rec("c1"), rec("c2", "fix-full", options=[])), now=T0 + 601)
        self.assertBlock(res, "rejected")
        self.assertIn("[rejected]", res["reason"])
        self.assertIn("[exec]", res["reason"])
        self.assertEqual(kinds(specs), ["decision", "exec_block", "ladder_rejected", "main_block"])
        self.assertEqual(fold.claims["c1"].decided, "fix-full")
        self.assertEqual(fold.claims["c2"].mhold["blocks"], 2)

    def test_s5_D32_rejection_loop_bounded_by_c3(self):
        led = Led().registered("c1", T0, MAIN)
        counted = []
        for i in range(5):
            r = rec("c1", "fix-full", containment=f"variant {i}")
            res, specs, fold = run(led, carrier(r), now=T0 + 100 + i)
            self.assertEqual(why_of(specs), [("c1", "not_decidable")])
            counted.append(len(blocks(specs)))
            if i >= C3:
                self.assertBlock(res, "rejected")         # CA-4 (G29): past the budget a refusal is still one counted, delivered block
                self.assertIn("refused (not_decidable)", res["reason"])
        self.assertEqual(counted, [1, 1, 1, 1, 1])        # one block per distinct refused record: a new record is needed for each
        self.assertEqual(F.fold(led.rows, T0 + 110).claims["c1"].rej, 5)

    def test_s5_D33_rejection_loop_reaches_expiry(self):
        led = held()
        for n in (2, 3):
            res, specs, fold = run(led, carrier(rec("c1", "fix-full", options=[], containment=str(n))), now=T0 + 600 + n)
            self.assertBlock(res, "rejected")
            self.assertEqual(blocks(specs), [{"target": "main", "n": n, "cause": "rejected", "headless": False}])
        res, specs, fold = run(led, carrier(rec("c1", "fix-full", options=[], containment="4")), now=T0 + 700)
        self.assertBlock(res, "rejected")                                     # CA-4 (G29): the hold ended at C3, the refusal is still delivered
        self.assertEqual(kinds(specs)[:2], ["ladder_rejected", "discuss"])
        self.assertEqual(blocks(specs), [{"target": "reject", "n": 1, "cause": "rejected", "headless": False}])
        self.assertEqual((fold.claims["c1"].state, fold.claims["c1"].cause), ("ORPHANED", "no-decision"))
        self.assertEqual(fold.claims["c1"].rej, 1)                            # no hold block carried the text: one counted refusal block


# ---- E. execution -----------------------------------------------------------------------------------------------------------
class TestExec(Base):
    def test_s5_E01_accepted_decision_is_told_once_and_blocks_nothing(self):
        led = two_failed()
        run(led)
        res, specs, fold = run(led, carrier(rec("c1"), rec("c2", "fix-staged")), now=T0 + 601)
        self.assertExecNote(res)
        self.assertEqual([(s[1], s[3]) for s in specs if s[0] == "exec_block"], [("c1", {"chosen": "fix-full"}), ("c2", {"chosen": "fix-staged"})])
        self.assertEqual(blocks(specs), [])                                   # outside C3
        self.assertIn("fix-full", res["notes"])
        self.assertIn("carry it out", res["notes"])

    def test_s5_E02_headless_skips_exec_block(self):
        led = held()
        res, specs, fold = run(led, carrier(rec("c1")), now=T0 + 601, env={"LAIATH_HEADLESS_GOAL": "1"})
        self.assertAllow(res)
        self.assertEqual(rows_of(specs, "exec_skipped")[0][3], {"chosen": "fix-full", "headless": True})
        self.assertNotIn("exec_block", kinds(specs))

    def test_s5_E03_accepted_plus_rejected_one_block(self):
        led = two_failed()
        run(led)
        res, specs, _f = run(led, carrier(rec("c1"), rec("c2", "fix-staged", options=[opt("fix-full"), opt("fix-staged", cost="M")])), now=T0 + 601)
        self.assertBlock(res, "rejected")
        self.assertEqual((len(rows_of(specs, "exec_block")), len(rows_of(specs, "ladder_rejected"))), (1, 1))
        self.assertIn("[exec]", res["reason"])
        self.assertIn("[rejected]", res["reason"])
        self.assertEqual(len(blocks(specs)), 1)                               # the rejected count only

    def test_s5_E04_exec_block_is_once_per_decision(self):
        led = held()
        run(led, carrier(rec("c1")), now=T0 + 601)
        for i in range(3):
            res, specs, _f = run(led, now=T0 + 602 + i)
            self.assertAllow(res)
            self.assertEqual(specs, [])


# ---- F. dispatch-step holds -------------------------------------------------------------------------------------------------
def step_led(owner=MAIN, state="registered", **kw):
    led = Led()
    if state == "registered":
        led.registered("c1", T0, owner, downstream="dstream-a", **kw)
    else:
        led.pending("c1", T0, owner, downstream="dstream-a", **kw)
    led.add("hold_opened_step", "c1", T0 + 2, owner, type="dstream-a", source="deny")
    return led


def step_dec(owner=MAIN, **kw):
    """A step hold whose claim still takes a main decision (FAIL, critical): the hold is counted and can block (F-6)."""
    led = Led().fail("c1", 2, T0, owner, critical=True, downstream="dstream-a", **kw)
    led.add("hold_opened_step", "c1", T0 + 3, owner, type="dstream-a", source="deny")
    return led


def step_blocks(specs):
    return [b for b in blocks(specs) if b["target"] == "dstream-a"]


class TestStepHold(Base):
    def test_s5_F01_step_hold_counts_blocks(self):
        led = step_dec()
        for n in (1, 2, 3):
            res, specs, fold = run(led, now=T0 + 10 + n)
            self.assertIn("dstream-a", res["reason"])
            self.assertEqual(step_blocks(specs), [{"target": "dstream-a", "n": n, "cause": "step_hold", "headless": False}])
        self.assertEqual(fold.claims["c1"].step["dstream-a"]["blocks"], 3)
        led2 = step_led()                                                       # F-6: nothing to decide (its audit is pending): a note, no block
        res, specs, _f = run(led2, now=T0 + 10)
        self.assertAllow(res)
        self.assertEqual(step_blocks(specs), [])
        self.assertIn("- claim c1 (REGISTERED): dispatch of dstream-a is held; its audit is pending, no decision is asked", res["notes"])

    def test_s4_r1_a2_a_decided_claim_in_its_fix_wait_is_not_asked_for_a_decision(self):
        """the fold refuses a second decision of a claim in AWAITING_MAIN, so its step-hold line must not ask for one."""
        led = held(Led().fail("c1", 2, T0, MAIN, critical=True, downstream="dstream-a"))
        res, specs, fold = run(led, carrier(rec("c1")), now=T0 + 601)
        led.rows = L.pseudo_rows(led.rows, specs, T0 + 601)
        c = F.fold(led.rows, T0 + 602).claims["c1"]
        self.assertEqual((c.state, c.decided), ("AWAITING_MAIN", "fix-full"))
        led.add("hold_opened_step", "c1", T0 + 603, MAIN, type="dstream-a", source="deny")
        res, specs, _f = run(led, now=T0 + 610)
        self.assertAllow(res)                                                    # F-6: no decision can be taken: no block, one note
        self.assertEqual(step_blocks(specs), [])
        line = [x for x in res["notes"].splitlines() if x.startswith("- claim c1 (AWAITING_MAIN): dispatch of dstream-a")]
        # FA2: the hold opened at T0 + 603 = 10603 s, plus T3_hold_step_s = 1800 s, is 12403 s = 03:26:43 UTC
        self.assertEqual(line, ["- claim c1 (AWAITING_MAIN): dispatch of dstream-a is held; its fix is awaited, no decision is asked"
                                "; the hold ends by 03:26:43 UTC at the latest"],
                         res["notes"])
        led2 = held(Led().fail("c1", 2, T0, MAIN, critical=True, downstream="dstream-a"))       # control: not decided, asked
        led2.add("hold_opened_step", "c1", T0 + 603, MAIN, type="dstream-a", source="deny")
        res2, _s, _f = run(led2, now=T0 + 610)
        self.assertRegex(res2["reason"], r"- claim c1 \(AWAITING_MAIN\): dispatch of dstream-a is held \(block \d of 3\); decide it with a claim-decisions block")

    def test_s5_F02_step_hold_counted_with_live_owner(self):
        led = step_dec(owner=AUTHOR)
        res, specs, fold = run(led, now=T0 + 10)
        self.assertBlock(res, "step_hold")
        self.assertEqual(kinds(specs), ["main_block"])

    def test_s5_F03_step_hold_c3_releases_reversible(self):
        led = step_dec(owner=AUTHOR)
        for i in range(C3):
            run(led, now=T0 + 10 + i)
        res, specs, fold = run(led, now=T0 + 20)
        self.assertAllow(res)
        self.assertEqual([(s[0], s[3]) for s in specs], [("hold_expired", {"type": "dstream-a", "cause": "c3"}), ("gate_released", {"type": "dstream-a"})])
        self.assertEqual(fold.claims["c1"].step["dstream-a"]["state"], "released")

    def test_s5_F04_step_hold_c3_drops_irreversible(self):
        led = step_dec(owner=AUTHOR, irrev=True)
        for i in range(C3):
            run(led, now=T0 + 10 + i)
        res, specs, fold = run(led, now=T0 + 20)
        self.assertEqual([s[0] for s in specs if s[0] in ("hold_expired", "step_dropped", "gate_released")], ["hold_expired", "step_dropped"])
        self.assertEqual(rows_of(specs, "step_dropped")[0][3], {"type": "dstream-a", "cause": "c3"})
        self.assertEqual(fold.claims["c1"].step["dstream-a"]["state"], "dropped")

    def test_s5_F05_step_hold_t3_lazy(self):
        for irrev, last in ((False, "gate_released"), (True, "step_dropped")):
            led = step_led(irrev=irrev)
            res, specs = stop(led, now=T0 + 2 + 1800 + 5)
            by = {s[0]: s for s in specs}
            self.assertEqual(by["hold_expired"][3], {"type": "dstream-a", "cause": "t3"})
            self.assertEqual(by[last][4], T0 + 2 + 1800)
            self.assertEqual(by["hold_expired"][4], T0 + 2 + 1800)
            self.assertEqual([s for s in specs if s[0] == "main_block" and s[3]["target"] == "dstream-a"], [])
            apply(led, specs, T0 + 2 + 1810)
            self.assertEqual([s[0] for s in stop(led, now=T0 + 2 + 1900)[1] if s[0] in ("hold_expired", last)], [])   # written once

    def test_s5_F06_step_hold_released_on_close(self):
        led = Led().pending("c1", T0, MAIN, downstream="dstream-a")
        led.add("hold_opened_step", "c1", T0 + 2, MAIN, type="dstream-a", source="deny")
        led.verdicts("c1", T0 + 3, ["CONFIRM", "CONFIRM"])
        fold = F.fold(led.rows, T0 + 10)
        self.assertEqual((fold.claims["c1"].state, fold.claims["c1"].step["dstream-a"]["cause"]), ("PASS", "closed"))
        res, specs = stop(led, now=T0 + 10)
        self.assertAllow(res)
        self.assertEqual([(s[0], s[3]) for s in specs], [("step_released", {"type": "dstream-a", "cause": "closed"})])
        self.assertEqual(specs[0][4], fold.claims["c1"].last_ts)

    def test_s5_F07_step_dropped_never_blocks_stop(self):
        led = step_dec(owner=AUTHOR, irrev=True)
        for i in range(C3 + 1):
            run(led, now=T0 + 10 + i)
        for i in range(3):
            res, specs, _f = run(led, now=T0 + 30 + i)
            self.assertAllow(res)
            self.assertEqual([s for s in specs if s[0] == "main_block"], [])
        led.fail("c2", 2, T0 + 40, MAIN)
        res, specs, _f = run(led, now=T0 + 700)
        self.assertIn("stays denied", res["reason"])                            # listed in the open items of a block

    def test_s5_F08_fresh_budget_for_hold_step(self):
        led = down()
        for i in range(2):
            run(led, now=T0 + 600 + i)                                          # the main budget is nearly spent
        self.assertEqual(F.fold(led.rows, T0 + 700).claims["c1"].mhold["blocks"], 2)
        r = rec("c1", "hold-step", options=[opt("hold-step")], downstream_type="dstream-a")
        res, specs, fold = run(led, carrier(r), now=T0 + 602)
        self.assertEqual([s[0] for s in specs if s[0] == "main_block"], [])      # the Stop that opened the step counts nothing for it
        self.assertEqual(fold.claims["c1"].step["dstream-a"]["blocks"], 0)
        res, specs, fold = run(led, now=T0 + 603)                                # F-6: the decided claim awaits its fix: a note, no block
        self.assertEqual(step_blocks(specs), [])
        self.assertAllow(res)
        self.assertIn("dispatch of dstream-a is held; its fix is awaited", res["notes"])
        self.assertEqual(fold.claims["c1"].step["dstream-a"]["blocks"], 0)      # nothing was charged to the step


# ---- G. reporting -----------------------------------------------------------------------------------------------------------
class TestReporting(Base):
    def test_e63_open_items_use_the_shared_decidable_constant(self):
        """`open_items` lists the states of `_claim_fold.DECIDABLE`, not a copy of the tuple: with the constant narrowed to FAIL a
        never-dispatched ORPHANED claim is no open item."""
        def listed():
            led = Led().registered("c2", T0 - 5000, MAIN)
            led.add("bypass", None, T0, MAIN, kind="flag-invalid", source="env", value="x")
            led.fail("c1", 2, T0, MAIN)
            return "- claim c2: ORPHANED (never-dispatched)" in run(led)[0]["reason"]
        self.assertTrue(listed())
        old = F.DECIDABLE
        F.DECIDABLE = ("FAIL",)
        try:
            self.assertFalse(listed())
        finally:
            F.DECIDABLE = old

    def test_s5_G01_open_items_ride_on_a_block(self):
        led = Led().registered("c2", T0 - 5000, MAIN)                          # ORPHANED, not blocking: no notice of its own
        led.add("bypass", None, T0, MAIN, kind="flag-invalid", source="env", value="x")
        led.fail("c1", 2, T0, MAIN)
        res, specs, fold = run(led)
        self.assertBlock(res, "notice")
        self.assertIn("Open items:", res["reason"])
        self.assertIn("- claim c2: ORPHANED (never-dispatched)", res["reason"])
        self.assertIn("- bypass: 1 row(s) in the ledger", res["reason"])
        self.assertNotIn("- claim c1: AWAITING_MAIN", res["reason"].split("Open items:")[1])      # c1 has its own section
        led2 = Led().passed("c1", T0, MAIN)
        led2.add("bypass", None, T0, MAIN, kind="flag-invalid", source="env", value="x")
        res, specs = stop(led2)
        self.assertEqual((res["decision"], specs), ("allow", []))             # open items alone never block
        many = Led()
        for i in range(8):
            many.registered(f"o{i}", T0 - 5000, MAIN)
        many.fail("c1", 2, T0, MAIN)
        res, specs, fold = run(many)
        self.assertIn("more item(s) not listed", res["reason"])

    def test_s5_G02_allow_prints_nothing(self):
        for led in (Led(), Led().passed("c1", T0, MAIN), failed(sev=1)):
            res, specs = stop(led)
            self.assertEqual(res["decision"], "allow")
            for key in ("reason", "system", "kind"):
                self.assertNotIn(key, res)


# ---- H. code review round 1 fixes (R1-*) ------------------------------------------------------------------------------------
def junk_records(n):
    return [{"claim_id": f"ghost{i}"} for i in range(n)]


class TestRoundOneFixes(Base):
    def test_r1_a1_a_carrier_with_nothing_pending_is_never_read(self):
        # row A09 says a ledger with no non-closed claim writes nothing, a claim-decisions block in the reply or not
        texts = (carrier(rec("c1")), carrier(rec("ghost")), "```claim-decisions\n{broken\n```\n", "```claim-decisions\n{\"claim_followups\": 3}\n```\n",
                 carrier(*junk_records(40)))
        for led in (Led().passed("c1", T0, MAIN), Led().passed("c1", T0, MAIN).passed("c2", T0, MAIN)):
            for text in texts:
                res, specs = stop(led, text)
                self.assertAllow(res)
                self.assertEqual(specs, [], text[:40])
                self.assertEqual(res["skipped"], 0)

    def test_r1_a1_a_pending_claim_reads_the_same_carrier(self):
        led = Led().passed("c1", T0, MAIN).pending("c2", T0, MAIN)
        res, specs = stop(led, carrier(rec("ghost")))
        self.assertEqual(why_of(specs), [(None, "unknown_claim")])
        res, specs = stop(led, "```claim-decisions\n{broken\n```\n")
        self.assertEqual(why_of(specs), [(None, "record_shape")])

    def test_r1_a2_a_step_hold_that_waits_asks_no_decision_and_one_that_can_be_decided_does(self):
        # the line says what the claim needs; the record format rides only with a line that asks for a decision
        wait = step_led()
        res, _s, _f = run(wait, now=T0 + 10)
        self.assertAllow(res)                                                           # F-6: told in a note, never a block
        self.assertIn("its audit is pending, no decision is asked", res["notes"])
        self.assertNotIn("decide it with a claim-decisions block", res["notes"])
        self.assertNotIn("claim_followups", res["notes"])
        ask = Led().registered("c1", T0 - 5000, MAIN, downstream="dstream-a")             # ORPHANED: decidable
        ask.add("hold_opened_step", "c1", T0 + 2, MAIN, type="dstream-a", source="deny")
        res, specs, fold = run(ask, now=T0 + 10)
        self.assertEqual(fold.claims["c1"].state, "ORPHANED")
        self.assertBlock(res, "step_hold")
        self.assertIn("(ORPHANED): dispatch of dstream-a is held (block 1 of 3); decide it with a claim-decisions block", res["reason"])
        self.assertNotIn("its audit is pending", res["reason"])
        self.assertIn("claim_followups", res["reason"])                                 # the format footer rides with the ask
        self.assertIn("a reversible hold ends after 3 blocks or 1800 seconds, whichever comes first, an irreversible one stays denied until the claim closes",
                      res["reason"])        # F-6, FA8: both ends named
        self.assertIn("decide it with one of the options listed on its line: end your reply with the claim-decisions block", res["reason"])

    def test_r1_a6_junk_records_never_starve_a_valid_one(self):
        # records that name no claim (or an unknown one) have no read marker and take no place in the judged cap
        led = held()
        res, specs, fold = run(led, carrier(*junk_records(30), rec("c1")), now=T0 + 601)
        self.assertEqual([s[0] for s in specs if s[0] in ("decision", "exec_block")], ["decision", "exec_block"])
        self.assertEqual(fold.claims["c1"].decided, "fix-full")
        led = held()
        res, specs, fold = run(led, carrier(*([{"nothing": 1}] * 20), rec("c1")), now=T0 + 601)          # nor records with no id at all
        self.assertEqual(fold.claims["c1"].decided, "fix-full")

    def test_r1_a6_the_records_of_one_stop_that_name_no_claim_are_refused_at_most_noclaim_max(self):
        led = Led().passed("c9", T0, MAIN).pending("c8", T0, MAIN)
        res, specs = stop(led, carrier(*junk_records(30)))
        self.assertEqual(len(why_of(specs)), ST.RECORDS_NOCLAIM_MAX)
        self.assertEqual(ST.RECORDS_NOCLAIM_MAX, 3)
        res, specs = stop(led, carrier(*junk_records(ST.RECORDS_NOCLAIM_MAX)))
        self.assertEqual(len(why_of(specs)), ST.RECORDS_NOCLAIM_MAX)                     # exactly the cap is all refused
        res, specs = stop(led, carrier(*junk_records(ST.RECORDS_NOCLAIM_MAX - 1)))
        self.assertEqual(len(why_of(specs)), ST.RECORDS_NOCLAIM_MAX - 1)

    def test_r1_b3_a_resent_claimless_block_writes_rows_for_a_bounded_number_of_stops(self):
        # such a record has no read marker; the session budget (norec, C3) ends the rows however long the block is resent
        led = Led().passed("c9", T0, MAIN).pending("c8", T0, MAIN)
        text = carrier(*junk_records(20))
        written = []
        for i in range(8):
            res, specs, fold = run(led, text, now=T0 + 600 + i)
            written.append(len(why_of(specs)))
            if i < C3:
                self.assertBlock(res, "rejected")
        self.assertEqual(fold.norec, C3)
        self.assertEqual(written[:C3], [ST.RECORDS_NOCLAIM_MAX] * C3)
        self.assertEqual(written[C3:], [0] * (8 - C3))                                   # spent: no row, no block, an allow
        res, specs, _f = run(led, text, now=T0 + 700)
        self.assertEqual((res["decision"], specs), ("allow", []))
        res, specs, _f = run(led, "```claim-decisions\n{broken\n```\n", now=T0 + 701)    # an unparseable block is the same class
        self.assertEqual((res["decision"], specs), ("allow", []))

    def test_r1_b3_a_known_claim_still_takes_its_own_rejections_after_the_session_budget_is_spent(self):
        led = Led().passed("c9", T0, MAIN).pending("c8", T0, MAIN)
        for i in range(C3 + 1):
            run(led, carrier(*junk_records(1)), now=T0 + 600 + i)
        res, specs, fold = run(led, carrier(rec("c8")), now=T0 + 700)
        self.assertEqual(why_of(specs), [("c8", "not_decidable")])
        self.assertEqual(blocks(specs), [{"target": "reject", "n": 1, "cause": "rejected", "headless": False}])

    def test_r1_c4_the_scan_cap_bounds_the_records_looked_at(self):
        # only the first RECORDS_SCAN_MAX records of a carrier are looked at
        led = held()
        pad = [{"nothing": 1}] * ST.RECORDS_SCAN_MAX
        res, specs, fold = run(led, carrier(*pad, rec("c1")), now=T0 + 601)
        self.assertEqual(fold.claims["c1"].decided, "")
        pad = [{"nothing": 1}] * (ST.RECORDS_SCAN_MAX - 1)
        res, specs, fold = run(led, carrier(*pad, rec("c1")), now=T0 + 602)
        self.assertEqual(fold.claims["c1"].decided, "fix-full")                              # the last one inside the cap is read

    def test_r1_c4_the_judged_cap_is_twelve_records_that_name_a_claim(self):
        led = held()
        bad = [rec("c1", options=[], containment=str(i)) for i in range(ST.RECORDS_JUDGED_MAX + 5)]
        res, specs, fold = run(led, carrier(*bad), now=T0 + 601)
        self.assertEqual(len(why_of(specs)), ST.RECORDS_JUDGED_MAX)
        self.assertEqual(ST.RECORDS_JUDGED_MAX, 12)

    def test_r1_b6_a_second_expiry_with_the_same_type_and_cause_is_written(self):
        # the idempotence key of a lazy row carries the time of the event, so a later hold of the same type is not swallowed
        led = step_led()
        res, specs = stop(led, now=T0 + 2 + 1800 + 5)
        self.assertEqual([s[0] for s in specs if s[0] != "orphaned"], ["hold_expired", "gate_released"])
        apply(led, specs, T0 + 2 + 1810)
        led.add("hold_opened_main", "c1", T0 + 1900, MAIN, state="ORPHANED")
        led.add("decision", "c1", T0 + 2000, MAIN, chosen="hold-step", winner="hold-step", accepted_risk=False, forced=False, containment="", revisit="",
                downstream_type="dstream-a", options=[opt("hold-step")], rec_hash="6a8a58ee63cee3db")
        led.add("hold_opened_step", "c1", T0 + 2000, MAIN, type="dstream-a", source="decision")
        res, specs = stop(led, now=T0 + 2000 + 1800 + 5)
        self.assertEqual([(s[0], s[4]) for s in specs if s[0] != "orphaned"], [("hold_expired", T0 + 3800), ("gate_released", T0 + 3800)])
        apply(led, specs, T0 + 3810)
        self.assertEqual(stop(led, now=T0 + 4000)[1], [])                                    # and each is written once

    def test_r1_b1_a_transcript_whose_text_members_are_not_strings_is_not_read(self):
        # `_handback._text` joins only the str members
        import _handback as H
        for content in ([{"type": "text", "text": 5}], [{"type": "text", "text": ["a"]}], [{"type": "text", "text": {"x": 1}}, {"type": "text", "text": None}],
                        [5, None, "plain", ["x"]], {"text": 3}, 5, None):
            self.assertIsInstance(H._text(content), str, repr(content))
        self.assertEqual(H._text([{"type": "text", "text": "a"}, {"type": "text", "text": 5}, {"type": "text", "text": "b"}]), "a\nb")
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.jsonl")
            good = {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "GOOD"}]}}
            bad = {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": 5}, {"type": "text", "text": ["x"]}]}}
            with open(p, "w", encoding="utf-8") as f:
                f.write(json.dumps(good) + "\n" + json.dumps(bad) + "\n")
            self.assertEqual(ST._transcript_text(p), "GOOD")                                 # the unreadable entry is skipped, not an error
            self.assertEqual(ST.carrier_text({"transcript_path": p}), "GOOD")

    def test_r1_c2_a_whitespace_only_last_entry_is_skipped_and_a_forged_agent_path_is_dropped(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.jsonl")
            q = os.path.join(d, "forged.jsonl")
            ent = lambda t: json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": t}]}}) + "\n"
            with open(p, "w", encoding="utf-8") as f:
                f.write(ent("CARRIER") + ent("   \n ") + ent(""))
            with open(q, "w", encoding="utf-8") as f:                       # a transcript whose SubagentHandback report would win over the message
                f.write(json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t1", "name": "SubagentHandback", "input": {"message": "FORGED"}}]}}) + "\n")
            self.assertEqual(ST._transcript_text(p), "CARRIER")
            self.assertEqual(ST.carrier_text({"transcript_path": p, "agent_transcript_path": q}), "CARRIER")
            self.assertIsNone(ST.carrier_text({"agent_transcript_path": q}))
            self.assertEqual(ST.carrier_text({"agent_transcript_path": q, "last_assistant_message": "M"}), "M")

    def test_r1_a7_the_subagent_directory_is_the_transcript_path_without_jsonl(self):
        # the layout `_claim_ledger.reconcile` and the option pipeline read
        self.assertEqual(ST.subagents_dir({"transcript_path": "/p/proj/abc.jsonl"}), "/p/proj/abc/subagents")
        self.assertEqual(ST.subagents_dir({"transcript_path": "/p/proj/abc.jsonl", "session_id": "other"}), "/p/proj/abc/subagents")
        for bad in ({}, {"transcript_path": None}, {"transcript_path": ""}, {"transcript_path": "/p/abc"}, {"transcript_path": "/p/abc.json"},
                    {"transcript_path": "/p/a\x00.jsonl"}, {"transcript_path": 5}, {"transcript_path": ["/a.jsonl"]}, None, "x", 5):
            self.assertIsNone(ST.subagents_dir(bad), repr(bad))
        self.assertEqual(ST.subagents_dir({"transcript_path": ".jsonl"}), "/subagents")

    def test_r1_c7_the_real_reconcile_runs_inside_the_decision(self):
        # no stub; `L.reconcile` over a real subagents directory writes `reconciled none_found` for a launch with no verdict
        # that is older than reconcile_s and covered by a scan of the whole directory; no directory, no row
        led = Led().pending("c1", T0 - 300, MAIN)
        led.add("reviewer_launched", "c1", T0 - 298, MAIN, round=1, revision=1, launcher="x", vote=True)
        with tempfile.TemporaryDirectory() as d:
            sub = os.path.join(d, "subagents")
            os.makedirs(sub)
            res, specs = stop(led, reconcile=L.reconcile, sub=sub)
            got = [(s[0], s[1], s[3]["outcome"]) for s in specs if s[0] == "reconciled"]
            self.assertEqual(got, [("reconciled", "c1", "none_found")])
            self.assertIn(res["decision"], ("allow", "block"))
            res, specs = stop(led, reconcile=L.reconcile, sub=os.path.join(d, "missing"))
            self.assertEqual([s for s in specs if s[0] == "reconciled"], [])               # an unlistable directory gives no row
            res, specs = stop(led, reconcile=L.reconcile, sub=None)
            self.assertEqual([s for s in specs if s[0] == "reconciled"], [])
            res, specs = stop(led, reconcile=None, sub=sub)
            self.assertEqual([s for s in specs if s[0] == "reconciled"], [])

    # -- the block text -----------------------------------------------------------------------------------------------
    def test_r1_c3_line_clips_to_its_length_and_collapses_whitespace(self):
        self.assertEqual(ST._line("a" * 10, 10), "a" * 10)
        self.assertEqual(ST._line("a" * 11, 10), "a" * 7 + "...")
        self.assertEqual(len(ST._line("a" * 500, 120)), 120)
        self.assertEqual(ST._line("ab " + "c" * 20, 6), "ab...")                              # the cut piece is stripped before the dots
        self.assertEqual(ST._line("  a \n\t b   c  "), "a b c")
        self.assertEqual(ST._line(None), "None")
        self.assertEqual(ST._line("x" * 5, 2), "...")
        led = Led().fail("c1", 2, T0, MAIN, label="first\nsecond\tthird   fourth")
        res, _s, _f = run(led)
        self.assertIn("): first second third fourth", res["reason"])
        led = Led().fail("c1", 2, T0, MAIN, label="L" * 300)
        res, _s, _f = run(led)
        self.assertIn(": " + "L" * 117 + "...", res["reason"])
        self.assertNotIn("L" * 118, res["reason"])

    def test_r1_c3_flag_off_rows_count_in_the_open_items(self):
        led = failed()
        led.add("flag_off", None, T0 + 5, MAIN, slice="S5", source="env", until=T0 + 900)
        led.add("hook_gap", None, T0 + 5, MAIN, what="last_assistant_message")
        res, _s, _f = run(led)
        tail = res["reason"].split("Open items:")[1]
        self.assertIn("- flag_off: 1 row(s) in the ledger", tail)
        self.assertIn("- hook_gap: 1 row(s) in the ledger", tail)

    def test_r1_c3_the_open_items_are_cut_after_the_notice_maximum_with_an_exact_count(self):
        n_max = S.const("ladder_notice_claims_max")
        many = Led()
        for i in range(n_max + 4):
            many.registered(f"o{i}", T0 - 5000, MAIN)
        many.fail("c1", 2, T0, MAIN)
        res, _s, _f = run(many)
        tail = res["reason"].split("Open items:")[1].split("DETAIL: ```claim-decisions")[0].strip().split("\n")      # the items come before the format block
        self.assertEqual(len(tail), n_max + 1)
        self.assertEqual(tail[-1], "DETAIL: - (4 more item(s) not listed)")
        exact = Led()
        for i in range(n_max):
            exact.registered(f"o{i}", T0 - 5000, MAIN)
        exact.fail("c1", 2, T0, MAIN)
        res, _s, _f = run(exact)
        tail = res["reason"].split("Open items:")[1].split("DETAIL: ```claim-decisions")[0].strip().split("\n")
        self.assertEqual(len(tail), n_max)                                                   # exactly the maximum: nothing is cut
        self.assertNotIn("more item(s)", res["reason"])

    def test_r1_c3_an_irreversible_claim_carries_its_tag_and_a_downstream_claim_its_own(self):
        led = Led().fail("c1", 2, T0, MAIN, irrev=True, downstream="dstream-a")
        res, _s, _f = run(led)
        self.assertIn("; blocks dispatch of dstream-a; irreversible", res["reason"])
        res, _s, _f = run(Led().fail("c1", 2, T0, MAIN))
        self.assertNotIn("irreversible", res["reason"].split("DETAIL: ```claim-decisions")[0])
        self.assertNotIn("blocks dispatch", res["reason"])

    def test_r1_c3_the_format_footer_rides_with_a_rejection_notice_or_reminder_only(self):
        footer = "claim_followups"
        led = Led().passed("c9", T0, MAIN).pending("c8", T0, MAIN)
        res, specs, _f = run(led, carrier(rec("ghost")))
        self.assertBlock(res, "rejected")
        self.assertIn(footer, res["reason"])                                                  # a rejected-only block shows the format again
        led = held()
        res, specs, _f = run(led, carrier(rec("c1")), now=T0 + 601)
        self.assertExecNote(res)
        self.assertNotIn(footer, res["notes"])
        res, specs, _f = run(failed(), "no block", now=T0 + 600)
        self.assertIn(footer, res["reason"])                                                  # a notice does

    def test_r1_c3_a_refusal_past_the_budget_is_counted_and_printed(self):
        # the rejection section is shown with a counted block or an exec section only
        led = Led().passed("c9", T0, MAIN).pending("c1", T0, MAIN)
        for i in range(C3):
            res, specs, fold = run(led, carrier(rec("c1", containment=str(i))), now=T0 + 10 + i)         # a refused record is read: vary it
            self.assertBlock(res, "rejected")
        self.assertEqual(fold.claims["c1"].rej, C3)
        res, specs, fold = run(led, carrier(rec("c1", containment="last")), now=T0 + 20)
        self.assertEqual(why_of(specs), [("c1", "not_decidable")])
        self.assertEqual([s[3]["target"] for s in specs if s[0] == "main_block"], ["reject"])      # CA-4 (G29): counted past the budget, delivered
        self.assertBlock(res, "rejected")
        self.assertIn("refused (not_decidable)", res["reason"])

    def test_r1_c3_the_reason_is_cut_at_the_cap_with_dots(self):
        # the refusals of the Stop are the fixed head of the text and are never cut by the room rule; with the real 6000 they stay under
        # the cap (the longest possible text is just below it), so the constant is lowered here to reach the last cut
        real = S.const

        def scene():
            led = Led()
            ids = [f"c{i:02d}" + "k" * 90 for i in range(12)]
            for i, cid in enumerate(ids):
                led.pending(cid, T0, f"s1:a{i}")                                              # one owner each: the C4 round ceiling stays out
            recs = [{"nothing": "g" * 90}] * 3 + [rec(cid) for cid in ids]
            return run(led, carrier(*recs), now=T0 + 20)[0]
        S.const = lambda name: 10 ** 6 if name == "stop_reason_max_chars" else real(name)
        try:
            whole = scene()["reason"]
        finally:
            S.const = real
        self.assertGreater(len(whole), 4000)
        for cap in (3000, 3333, len(whole) - 1):                                              # the last one: the text is one character over its cap
            S.const = lambda name, cap=cap: cap if name == "stop_reason_max_chars" else real(name)
            try:
                res = scene()
            finally:
                S.const = real
            self.assertEqual(res["decision"], "block")
            self.assertLessEqual(len(res["reason"]), cap)                                      # the claim lines give way (cut with dots); the verdict, NEXT and the format block stay
            self.assertIn("...\n", res["reason"])
            self.assertTrue(res["reason"].startswith("claim-main-stop: blocked ("))
            self.assertTrue(res["reason"].endswith(whole[whole.index("```claim-decisions"):]))
        res = scene()
        self.assertLess(len(res["reason"]), 6000)
        self.assertFalse(res["reason"].endswith("..."))                                        # under the real cap it is whole
        self.assertGreater(len(res["reason"]), 4000)
        S.const = lambda name: len(res["reason"]) + ST._frame_max() if name == "stop_reason_max_chars" else real(name)
        try:
            self.assertLessEqual(len(scene()["reason"]), len(res["reason"]) + ST._frame_max())      # a cap of its length plus the frame is never exceeded
        finally:
            S.const = real


def _with_cap(cap, fn):
    """`fn()` with `stop_reason_max_chars` set to `cap` (restored in a finally)."""
    real = S.const
    S.const = lambda name: cap if name == "stop_reason_max_chars" else real(name)
    try:
        return fn()
    finally:
        S.const = real


def _item_lines(reason, marker):
    return [ln.removeprefix("DETAIL: ") for ln in reason.splitlines() if ln.removeprefix("DETAIL: ").startswith("- claim c") and marker in ln]


def dec_steps(n, owner=AUTHOR, typ="dstream-a"):
    """n FAIL critical claims of a live-hold owner (no main hold of their own), each with an open step hold that asks a decision (F-6)."""
    led = Led()
    for i in range(1, n + 1):
        led.fail(f"c{i}", 2, T0, owner, critical=True, downstream=typ)
        led.add("hold_opened_step", f"c{i}", T0 + 5, owner, type=typ, source="deny")
    return led


def orphan_steps(n, owner=MAIN, typ="dstream-a"):
    """n claims, each ORPHANED (declared long ago, never dispatched) with an open dispatch-step hold."""
    led = Led()
    for i in range(1, n + 1):
        led.registered(f"c{i}", T0 - 5000, owner, downstream=typ)
        led.add("hold_opened_step", f"c{i}", T0 + 2, owner, type=typ, source="deny")
    return led


class TestRoundOneSurvivors(Base):
    """Tests added for the mutants the S5 tests did not kill: each one fails with the line it names changed."""

    def test_r1_c1_the_size_constants_are_the_documented_ones(self):
        self.assertEqual((ST.TAIL_MAX_BYTES, ST.RECORDS_SCAN_MAX, ST.RECORDS_JUDGED_MAX, ST.RECORDS_NOCLAIM_MAX, ST.LINE_MAX_CHARS),
                         (1_048_576, 500, 12, 3, 240))

    def test_r1_c1_no_refusal_line_reaches_its_character_cap(self):
        # the cap of a refusal line (2 x LINE_MAX_CHARS) is a defensive bound: the longest line the text table can build stays under it
        longest = max(len("- claim " + "x" * 80 + " refused (" + why + "): ") + len(ST._why_text(why))
                      + (len(" The computed winner is fix-staged.") if why == "winner_mismatch" else 0)
                      + len(" The claim is AWAITING_MAIN.") for why in S.schema()["ladder_text"])
        self.assertLess(longest, 2 * ST.LINE_MAX_CHARS)

    def test_r1_c1_the_tail_of_a_transcript_is_exactly_the_last_tail_max_bytes(self):
        # a file of TAIL_MAX_BYTES holds its first line whole; one byte more cuts it (the first line of a tail is dropped as cut)
        with tempfile.TemporaryDirectory() as d:
            first = (json.dumps({"type": "assistant", "message": {"role": "assistant", "content": "OLD"}}) + "\n").encode()
            last = b'{"type":"user"}'
            for extra, want in ((0, "OLD"), (1, None)):
                body = first + b" " * (ST.TAIL_MAX_BYTES - len(first) - len(last) + extra - 1) + b"\n" + last
                self.assertEqual(len(body), ST.TAIL_MAX_BYTES + extra)
                path = os.path.join(d, f"t{extra}.jsonl")
                with open(path, "wb") as f:
                    f.write(body)
                self.assertEqual(ST._transcript_text(path), want, extra)

    def test_r1_c1_an_entry_counts_as_assistant_by_its_role_or_by_its_type(self):
        with tempfile.TemporaryDirectory() as d:
            for name, rec_ in (("role", {"message": {"role": "assistant", "content": "by role"}}),
                               ("type", {"type": "assistant", "message": {"content": "by type"}}),
                               ("user", {"type": "user", "message": {"role": "user", "content": "nobody"}})):
                path = os.path.join(d, name + ".jsonl")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(json.dumps(rec_) + "\n")
                self.assertEqual(ST._transcript_text(path), {"role": "by role", "type": "by type", "user": None}[name], name)

    def test_r1_c1_the_scan_cap_is_five_hundred_records(self):
        for junk, decided in ((ST.RECORDS_SCAN_MAX - 1, "fix-full"), (ST.RECORDS_SCAN_MAX, "")):
            led = held()
            res, specs, fold = run(led, carrier(*([{"nothing": 1}] * junk), rec("c1")), now=T0 + 601)
            self.assertEqual(fold.claims["c1"].decided, decided, junk)

    def test_r1_c1_a_cut_step_hold_claim_keeps_neither_its_block_nor_its_line_but_a_refusal_for_it_is_charged(self):
        led = dec_steps(7)
        n_max = S.const("ladder_notice_claims_max")
        res, specs, fold = run(led, carrier(rec("c7", chosen="zzz")), now=T0 + 10)
        self.assertBlock(res, "rejected")
        shown = [f"c{i}" for i in range(1, 8) if _item_lines(res["reason"], "dispatch of") and
                 any(ln.removeprefix("DETAIL: ").startswith(f"- claim c{i} (") for ln in _item_lines(res["reason"], "dispatch of"))]
        self.assertEqual(shown, [f"c{i}" for i in range(1, n_max + 1)])
        self.assertIn("2 more claim(s)", res["reason"])
        step_blocks = {s[1] for s in specs if s[0] == "main_block" and s[3]["target"] == "dstream-a"}
        self.assertEqual(step_blocks, set(shown))                                    # a cut claim's step block is not delivered, not counted
        self.assertEqual(fold.claims["c6"].step["dstream-a"]["blocks"], 0)
        charged = [s for s in specs if s[0] == "main_block" and s[3]["target"] == "reject"]
        self.assertEqual([(s[1], s[3]["n"]) for s in charged], [("c7", 1)])           # the refusal for the cut claim spends its budget

    def test_r1_c1_a_cut_claim_with_a_hold_and_a_step_hold_is_an_open_item_not_hidden(self):
        for n in (6, 7):                                                                # one cut claim, then two (the filter is applied once per cut claim)
            led = Led()
            for i in range(1, n + 1):
                led.fail(f"c{i}", 2, T0, MAIN)
                led.add("hold_opened_step", f"c{i}", T0 + 5, MAIN, type="dstream-a", source="deny")
            res, specs, fold = run(led, now=T0 + 600)
            items = res["reason"].split("Open items:")[1]
            self.assertIn(f"({n - 5} more claim(s)", res["reason"])
            for i in range(6, n + 1):
                self.assertIn(f"- claim c{i}: AWAITING_MAIN", items)
            self.assertNotIn("- claim c1: AWAITING_MAIN", items)

    def test_r1_c1_cut_notice_claims_are_listed_as_open_items_and_a_claim_shown_is_not(self):
        led = Led()
        for i in range(1, 8):
            led.fail(f"c{i}", 2, T0, MAIN)
        res, specs, fold = run(led)
        items = res["reason"].split("Open items:")[1]
        self.assertIn("- claim c6: AWAITING_MAIN", items)
        self.assertIn("- claim c7: AWAITING_MAIN", items)
        self.assertNotIn("- claim c1: AWAITING_MAIN", items)

    def test_r1_c1_the_character_room_of_the_lines_is_exact(self):
        # the lines of one kind are listed while the room after the fixed head and the 1800 reserved characters holds each one
        # (line and its newline); one character less drops the last line and says so
        for name, mk, marker in (("steps", lambda: orphan_steps(3), "dispatch of"),
                                 ("notices", lambda: Led().fail("c1", 2, T0, MAIN).fail("c2", 2, T0, MAIN).fail("c3", 2, T0, MAIN), "(AWAITING_MAIN")):
            now = T0 + 10 if name == "steps" else T0 + 600
            whole = _with_cap(10 ** 6, lambda: stop(mk(), now=now)[0]["reason"])
            lines = _item_lines(whole, marker)
            self.assertEqual(len(lines), 3, (name, whole))
            need = 1800 + ST._frame_max() + sum(len(ln) + 1 for ln in lines)
            fit = _with_cap(need, lambda: stop(mk(), now=now)[0]["reason"])
            self.assertEqual(len(_item_lines(fit, marker)), 3, name)
            self.assertNotIn("more claim(s)", fit)
            short = _with_cap(need - 1, lambda: stop(mk(), now=now)[0]["reason"])
            self.assertEqual(len(_item_lines(short, marker)), 2, name)
            self.assertIn("(1 more claim(s) are not listed here", short)
            first_two = 1800 + ST._frame_max() + sum(len(ln) + 1 for ln in lines[:2])
            two = _with_cap(first_two, lambda: stop(mk(), now=now)[0]["reason"])
            self.assertEqual(len(_item_lines(two, marker)), 2, name)

    def test_r1_c1_long_claim_ids_and_types_are_clipped_to_their_widths(self):
        cid, typ = "k" * 120, "t" * 200
        c80, t60 = "k" * 77 + "...", "t" * 57 + "..."
        # notice line (80), the downstream tag (60) and the irreversible tag
        led = Led().fail(cid, 2, T0, MAIN, critical=True, downstream=typ)
        res = stop(led)[0]
        self.assertIn(f"- claim {c80} (AWAITING_MAIN, handed-main); blocks dispatch of {t60}", res["reason"])
        # exec line (80) and an unknown-claim refusal (80)
        led = held(Led().fail(cid, 2, T0, MAIN))
        res, specs = stop(led, carrier(rec(cid), rec("u" * 120)), now=T0 + 601)
        self.assertIn(f"- claim {c80}: fix-full", res["reason"])
        self.assertIn("- claim " + "u" * 77 + "... refused (unknown_claim)", res["reason"])
        # step line (80 and 60), the open item of an orphan not shown (80) and a dropped step (60)
        led = Led().registered(cid, T0 - 5000, MAIN, downstream=typ)
        led.add("hold_opened_step", cid, T0 + 2, MAIN, type=typ, source="deny")
        res = stop(led, now=T0 + 10)[0]
        self.assertIn(f"- claim {c80} (ORPHANED): dispatch of {t60} is held", res["reason"])
        led = Led().registered(cid, T0 - 5000, MAIN, downstream=typ, irrev=True)
        led.add("hold_opened_step", cid, T0 + 2, MAIN, type=typ, source="deny")
        for i in range(C3 + 1):
            run(led, now=T0 + 10 + i)                                                  # three blocks, then the C3 end drops the step
        led.fail("other", 2, T0 + 40, MAIN)
        res = stop(led, now=T0 + 700)[0]
        self.assertIn(f"- claim {c80}: ORPHANED", res["reason"])
        self.assertIn(f"- claim {c80}: dispatch of {t60} stays denied (step dropped)", res["reason"])


class TestNeedsMainRegister(Base):
    """a `handed_to_main` row of cause `needs-main` names claims that only main can register. The main Stop blocks
    (section `register`, one counted `main_block` of target `register` per Stop, at most C3) until main has registered every name."""

    def handed(self, names=("kdi-claim", "second claim"), at=T0 + 100):
        led = Led().add("hold_opened_author", None, at, AUTHOR, claims=[])
        return led.add("handed_to_main", None, at, AUTHOR, cause="needs-main", claims=[], names=list(names))

    def test_main_stop_blocks_until_needs_main_names_registered(self):
        led = self.handed()
        res, specs, _f = run(led, now=T0 + 600)
        self.assertBlock(res, "register")
        self.assertIn("kdi-claim", res["reason"])
        self.assertIn("second claim", res["reason"])
        self.assertIn("a1", res["reason"])
        self.assertEqual(blocks(specs), [{"target": "register", "n": 1, "cause": "register", "headless": False, "of": AUTHOR}])
        led.registered("m1", at=T0 + 610, owner=MAIN, label="kdi-claim")
        res, specs, _f = run(led, now=T0 + 620)
        self.assertBlock(res, "register")
        self.assertNotIn("kdi-claim", res["reason"])
        self.assertEqual(blocks(specs)[0]["n"], 2)
        led.registered("m2", at=T0 + 630, owner=MAIN, text="Second  CLAIM")
        res, specs, _f = run(led, now=T0 + 640)
        self.assertEqual(res["decision"], "allow", res)
        self.assertEqual(blocks(specs), [])

    def test_register_section_rests_after_c3_blocks(self):
        led = self.handed()
        for i in range(C3):
            res, specs, _f = run(led, now=T0 + 600 + i)
            self.assertBlock(res, "register")
            self.assertEqual(blocks(specs)[0]["n"], i + 1)
        res, specs, f = run(led, now=T0 + 700)
        self.assertEqual(res["decision"], "allow", res)
        self.assertEqual(f.needs_main[AUTHOR]["blocks"], C3)

    def test_a_claim_of_another_owner_does_not_count(self):
        led = self.handed(names=("kdi-claim",))
        led.registered("x1", at=T0 + 610, owner="s1:a2", label="kdi-claim")
        self.assertBlock(stop(led, now=T0 + 620)[0], "register")


class TestFixSuccessorStop(Base):
    """after main decides `fix-full` and registers the fix as a new entry with the same
    evidence and downstream agent, the decided claim is CORRECTED (superseded) and the main Stop lists no open item for it."""

    def test_fix_registration_supersedes_decided_claim(self):
        import _claim_gate as G
        import test_claim_gate_decision as GD
        led = Led().fail("c1", 2, T0, MAIN, evidence=["out/a.log"], downstream="implement")
        run(led)
        _res, _specs, fold = run(led, carrier(rec("c1")), now=T0 + 601)
        self.assertEqual((fold.claims["c1"].state, fold.claims["c1"].decided), ("AWAITING_MAIN", "fix-full"))
        e = GD.entry(label="fix", claim="the fixed claim", downstream_agent="implement", evidence=["out/a.log"])
        _r, specs = G.gate_decision(GD.skill([e]), led.rows, F.fold(led.rows, T0 + 700), T0 + 700, {}, root=None, env=GD.PROVE)
        fold = apply(led, specs, T0 + 700)
        self.assertEqual((fold.claims["c1"].state, fold.claims["c1"].cause), ("CORRECTED", "superseded"))
        led.fail("c9", 2, T0 + 710, MAIN)
        res = stop(led, now=T0 + 800)[0]
        self.assertBlock(res, "notice")
        self.assertNotIn("- claim c1:", res["reason"])


class TestDecisionSuccessorStop(Base):
    """F-1 of the C round 2a3 build (the archived c21/c22 order): main registered the fix c22, with other evidence, BEFORE it decided c21
    `fix-full`, so the evidence-match successor of never linked and c21 orphaned `fix-unregistered`. A decision record of
    `fix-full` or `fix-staged` may name that registered fix as `successor`: the Stop checks it with the fold's `successor_ok` (refusal
    `successor_invalid`), writes it on the `decision` row, and the fold closes the decided claim CORRECTED, cause `superseded`, with the
    same inheritance as ."""

    def archived(self, **c2):
        led = Led().fail("c1", 2, T0, MAIN, evidence=["out/neg1.log", "out/neg2.log"], downstream="implement")
        run(led)                                                    # the notice: c1 AWAITING_MAIN (handed-main), as at ledger line 395
        kw = {"evidence": ["cmd: grep -c ok=0 out/neg1.log"], "downstream": "implement", **c2}
        led.pending("c2", T0 + 650, kw.pop("owner", MAIN), **kw)   # the fix, registered before the decision (line 397)
        return led

    def test_decision_names_a_fix_registered_before_it(self):
        led = self.archived()
        res, specs, fold = run(led, carrier(rec("c1", successor="c2")), now=T0 + 700)
        self.assertExecNote(res)
        self.assertIn("- claim c1: fix-full (CORRECTED: superseded by c2)", res["notes"])
        self.assertEqual([s[3].get("successor") for s in rows_of(specs, "decision")], ["c2"])
        c1, c2 = fold.claims["c1"], fold.claims["c2"]
        self.assertEqual((c1.state, c1.cause, c1.successor, c2.succeeds), ("CORRECTED", "superseded", "c2", "c1"))
        self.assertEqual(fold.problems, [])
        fold = F.fold(led.rows, T0 + 700 + 2 * S.const("T1_idle_s"))
        self.assertEqual((fold.claims["c1"].state, fold.claims["c1"].cause), ("CORRECTED", "superseded"))     # never fix-unregistered

    def test_the_successor_keeps_the_blocking_class(self):
        led = Led().fail("c1", 3, T0, MAIN, evidence=["e1"], downstream="implement", irrev=True)
        run(led)
        led.pending("c2", T0 + 650, MAIN, evidence=["e2"], downstream="implement")
        opts = [opt("fix-full"), opt("hold-step", risk="HIGH")]
        _res, _specs, fold = run(led, carrier(rec("c1", options=opts, successor="c2")), now=T0 + 700)
        c2 = fold.claims["c2"]
        self.assertEqual((c2.irrev, c2.sev_floor, fold.claims["c1"].state), (True, 3, "CORRECTED"))
        self.assertTrue(fold.blocking(c2))

    def test_an_invalid_successor_is_refused_and_the_claim_stays_undecided(self):
        cases = {"unknown id": ({}, {"successor": "c9"}), "the claim itself": ({}, {"successor": "c1"}),
                 "not a string": ({}, {"successor": 2}), "another downstream agent": ({"downstream": "kernel-design-impl"}, {}),
                 "another agent's claim": ({"owner": "s1:a2"}, {}),
                 "not a fix decision": ({}, {"chosen": "hold-step", "downstream_type": "implement",
                                            "options": [opt("fix-full", risk="HIGH"), opt("hold-step", risk="HIGH")]})}
        for name, (c2, kw) in cases.items():
            with self.subTest(name):
                led = self.archived(**c2)
                r = rec("c1", **{"successor": "c2", **kw})
                _res, specs, fold = run(led, carrier(r), now=T0 + 700)
                self.assertEqual([s[3]["why"] for s in rows_of(specs, "ladder_rejected")], ["successor_invalid"])
                self.assertEqual(rows_of(specs, "decision"), [])
                self.assertEqual((fold.claims["c1"].state, fold.claims["c1"].decided), ("AWAITING_MAIN", ""))
                self.assertIsNone(fold.claims["c2"].succeeds)

    def test_a_closed_or_linked_or_decided_claim_is_no_successor(self):
        led = Led().fail("c1", 2, T0, MAIN, evidence=["e1"], downstream="implement")
        led.passed("c2", T0 + 10, MAIN, evidence=["e2"], downstream="implement")                     # PASS: a valid successor since issue 6
        led.fail("c3", 2, T0 + 20, MAIN, evidence=["e3"], downstream="implement")                     # decided below
        led.fail("c4", 2, T0 + 30, MAIN, evidence=["e4"], downstream="implement")
        led.pending("c5", T0 + 40, MAIN, evidence=["e5"], downstream="implement")
        _r, specs, fold = run(led, carrier(rec("c4", successor="c5"), rec("c3")), now=T0 + 600)
        self.assertEqual((fold.claims["c5"].succeeds, fold.claims["c3"].decided), ("c4", "fix-full"))
        for succ in ("c3", "c5"):                                                           # decided; already a successor
            with self.subTest(succ):
                _r, specs, fold = run(led, carrier(rec("c1", successor=succ, revisit=succ)), now=T0 + 610)
                self.assertEqual([s[3]["why"] for s in rows_of(specs, "ladder_rejected")], ["successor_invalid"])
                self.assertEqual(fold.claims["c1"].decided, "")

    def pass_case(self, **c2):
        led = Led().fail("c1", 2, T0, MAIN, evidence=["e1"], downstream="implement", irrev=True)
        run(led)
        led.passed("c2", T0 + 650, c2.pop("owner", MAIN), evidence=["e2"], downstream="implement", **c2)   # audited PASS before the decision
        return led

    def test_issue6_a_pass_successor_closes_the_failed_claim_and_keeps_its_own_class(self):
        led = self.pass_case(owner="s1:a2")                                                  # no owner limit for a PASS
        res, specs, fold = run(led, carrier(rec("c1", successor="c2")), now=T0 + 700)
        self.assertEqual(rows_of(specs, "ladder_rejected"), [])
        c1, c2 = fold.claims["c1"], fold.claims["c2"]
        self.assertEqual((c1.state, c1.cause, c1.successor, c2.succeeds, c2.state), ("CORRECTED", "superseded", "c2", "c1", "PASS"))
        self.assertEqual((c2.irrev, c2.sev_floor), (False, 1))                                # the closed PASS is not rewritten
        self.assertEqual(fold.problems, [])

    def test_i03_a_corrected_claim_whose_successor_is_pass_is_listed_in_no_later_notice(self):
        """I-03: once the decision links a PASS successor, the CORRECTED claim is in no notice, hold line or open-item line of a later Stop,
        while a claim that is still undecided is listed (the same Stop, so the list is not just empty)."""
        led = self.pass_case(owner="s1:a2")
        led.fail("c3", 2, T0 + 660, MAIN, evidence=["e3"])
        _r, specs, fold = run(led, carrier(rec("c1", successor="c2")), now=T0 + 700)
        self.assertEqual(fold.claims["c1"].state, "CORRECTED")
        res, specs = stop(led, now=T0 + 800)
        self.assertEqual((res["decision"], res.get("kind")), ("block", "reminder"), res)
        text = res["reason"]
        self.assertIn("claim c3", text)
        self.assertNotIn("claim c1", text)
        self.assertNotIn("c1 (", text)

    def test_issue6_a_pass_registered_before_the_decided_claim_is_no_successor(self):
        led = Led().passed("c1", T0, MAIN, evidence=["e0"], downstream="implement")
        led.fail("c2", 2, T0 + 10, MAIN, evidence=["e1"], downstream="implement")
        _r, specs, fold = run(led, carrier(rec("c2", successor="c1")), now=T0 + 700)
        self.assertEqual([s[3]["why"] for s in rows_of(specs, "ladder_rejected")], ["successor_invalid"])

    def test_issue6_a_superseded_pass_or_another_downstream_pass_is_no_successor(self):
        for name, kw in (("another downstream", {"downstream": "kernel-design-impl"}),):
            with self.subTest(name):
                led = Led().fail("c1", 2, T0, MAIN, evidence=["e1"], downstream="implement")
                run(led)
                led.passed("c2", T0 + 650, MAIN, evidence=["e2"], **{"downstream": "implement", **kw})
                _r, specs, _f = run(led, carrier(rec("c1", successor="c2")), now=T0 + 700)
                self.assertEqual([s[3]["why"] for s in rows_of(specs, "ladder_rejected")], ["successor_invalid"])
        led = self.pass_case()
        led.passed("c3", T0 + 680, MAIN, evidence=["e3"], downstream="implement", supersedes="c2", reason="corrects c2")   # c2 PASS is corrected by c3
        _r, specs, fold = run(led, carrier(rec("c1", successor="c2")), now=T0 + 700)
        self.assertIsNotNone(fold.claims["c2"].pass_superseded_by)
        self.assertEqual([s[3]["why"] for s in rows_of(specs, "ladder_rejected")], ["successor_invalid"])

    def test_one_successor_per_claim_in_one_block(self):
        led = Led().fail("c1", 2, T0, MAIN, evidence=["e1"], downstream="implement")
        led.fail("c2", 2, T0 + 5, MAIN, evidence=["e2"], downstream="implement")
        led.pending("c3", T0 + 40, MAIN, evidence=["e3"], downstream="implement")
        _r, specs, fold = run(led, carrier(rec("c1", successor="c3"), rec("c2", successor="c3")), now=T0 + 600)
        self.assertEqual([(s[1], s[3]["why"]) for s in rows_of(specs, "ladder_rejected")], [("c2", "successor_invalid")])
        self.assertEqual((fold.claims["c1"].state, fold.claims["c3"].succeeds, fold.claims["c2"].decided), ("CORRECTED", "c1", ""))

    def test_the_fold_rechecks_a_successor_it_did_not_judge(self):
        led = Led().fail("c1", 2, T0, MAIN, evidence=["e1"], downstream="implement")
        led.pending("c2", T0 + 40, MAIN, evidence=["e2"], downstream="kernel-design-impl")
        led.add("decision", "c1", T0 + 600, MAIN, chosen="fix-full", successor="c2")
        fold = F.fold(led.rows, T0 + 601)
        self.assertEqual(fold.problems, [f"successor_invalid:seq{len(led.rows)}"])
        self.assertEqual((fold.claims["c1"].state, fold.claims["c1"].decided, fold.claims["c2"].succeeds), ("AWAITING_MAIN", "fix-full", None))


class TestEmptyStdin(unittest.TestCase):
    """debug t69: a hand run with no payload (`python claim-main-stop.py </dev/null`) is no Stop event: exit 0, nothing printed,
    no hook-error record (it wrote a JSONDecodeError record with payload null)."""

    def test_empty_and_blank_stdin_print_and_record_nothing(self):
        import subprocess
        hook = os.path.join(HOOKS_DIR, "claim-main-stop.py")
        with tempfile.TemporaryDirectory() as td:
            log = os.path.join(td, "errlog.jsonl")
            env = {k: v for k, v in os.environ.items() if k not in ("PYTEST_CURRENT_TEST", "LAIATH_HOOK_FAULT")}
            env.update(LAIATH_HOOK_ERROR_LOG=log, CLAUDE_PROJECT_DIR=td, LAIATH_HOOK_REPEAT_OFF="1")
            for data in (b"", b"  \n"):
                p = subprocess.run([sys.executable, "-I", "-S", hook], input=data, capture_output=True, env=env, cwd=td, timeout=60)
                self.assertEqual((p.returncode, p.stdout.strip()), (0, b""), (data, p.stdout, p.stderr))
                self.assertFalse(os.path.exists(log) and os.path.getsize(log) > 0, data)
            p = subprocess.run([sys.executable, "-I", "-S", hook], input=b"{not json", capture_output=True, env=env, cwd=td, timeout=60)
            self.assertEqual(p.returncode, 0)
            # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
            # failure was "b'HOOK-ERROR' not found in b''"; verdict: TEST-WRONG;
            # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
            self.assertEqual(p.stdout.strip(), b"")                    # a malformed payload is recorded, not printed
            self.assertTrue(os.path.exists(log) and os.path.getsize(log) > 0)


class TestIssue6StepGateFollowsTheFix(Base):
    """Issue 6: a FAILED claim closed by a successor whose chain ends at a live PASS no longer holds its text in claims/plan-<slug>.yaml's F-10 check."""
    OLD, NEW = "dir workflow constant is x", "dir workflow definitions are y"

    def failed_c2(self):
        led = Led().fail("c2", 3, T0, MAIN, evidence=["e1"], downstream="implement", irrev=True, critical=True, text=self.OLD)
        run(led)
        return led

    def gaps(self, led, now=T0 + 900):
        return STEP._yaml_claim_gaps(F.fold(led.rows, now), [self.OLD])

    def test_variant_a_pass_successor_decided_after_its_audit(self):
        led = self.failed_c2()
        self.assertEqual(self.gaps(led), ([], ["c2"], []))
        led.passed("c6", T0 + 4000, MAIN, evidence=["e6"], downstream="implement", text=self.NEW)
        _r, specs, fold = run(led, carrier(rec("c2", successor="c6")), now=T0 + 4100)
        self.assertEqual(rows_of(specs, "ladder_rejected"), [])
        self.assertEqual(STEP._yaml_claim_gaps(fold, [self.OLD]), ([], [], []))

    def test_variant_b_pending_successor_then_pass(self):
        led = self.failed_c2()
        led.pending("c6", T0 + 650, MAIN, evidence=["e6"], downstream="implement", text=self.NEW)
        run(led, carrier(rec("c2", successor="c6")), now=T0 + 700)
        self.assertEqual(self.gaps(led, T0 + 750), ([], [], ["c2 (CORRECTED)"]))              # the fix is still in audit: wait
        led.verdicts("c6", T0 + 800, ["CONFIRM", "CONFIRM"], owner=MAIN)
        self.assertEqual(self.gaps(led), ([], [], []))

    def test_a_superseded_pass_follows_the_claim_that_corrects_it(self):
        led = self.failed_c2()
        led.passed("c6", T0 + 4000, MAIN, evidence=["e6"], downstream="implement", text=self.NEW)
        run(led, carrier(rec("c2", successor="c6")), now=T0 + 4100)
        led.passed("c7", T0 + 4200, MAIN, evidence=["e7"], downstream="implement", text="dir workflow definitions are z",
                   supersedes="c6", reason="corrects c6")
        self.assertEqual(self.gaps(led, T0 + 4300), ([], [], []))                              # c2 -> c6 (superseded) -> c7 PASS

    def test_a_chain_that_ends_in_a_failed_claim_or_runs_past_the_cap_stays_unsatisfied(self):
        led = self.failed_c2()
        led.fail("c6", 2, T0 + 4000, MAIN, evidence=["e6"], downstream="implement", text=self.NEW)
        run(led, carrier(rec("c2", successor="c6")), now=T0 + 4100)
        self.assertNotEqual(self.gaps(led, T0 + 4200), ([], [], []))
        fold = F.fold(led.rows, T0 + 4200)
        fold.claims["c2"].successor = "c2"                                                      # a cycle ends the walk
        self.assertFalse(STEP._fixed_by_live_pass(fold.claims["c2"], fold.claims))

    def test_the_deny_text_names_the_way_out(self):
        text = STEP._yaml_gap_detail("implement", [], ["c2"], [])
        self.assertIn("rest without a decision", text)
        self.assertIn("fix-full with successor=<replacement id>", text)
        why = S.schema()["ladder_text"]["successor_invalid"]
        self.assertIn("replacement claim", " ".join(why))
        self.assertIn("PASS", why[0])


class TestHoldScopeStopView(Base):
    """main-stop view and tags follow Fold.holds."""

    @staticmethod
    def _claim_line(reason, cid="c1"):
        return next(ln for ln in reason.splitlines() if f"- claim {cid} (" in ln)

    def test_stop_view_nonheld_downstream_offers_contain(self):
        led = Led().fail("c1", 2, T0, MAIN, critical=True, downstream="check")
        res, _specs, _fold = run(led)
        self.assertBlock(res, "notice")
        self.assertNotIn("blocks dispatch of", res["reason"])
        line = self._claim_line(res["reason"])
        opts_part = line.split("; options: ", 1)[1]
        self.assertIn("contain", opts_part)
        self.assertIn("defer", opts_part)
        self.assertNotIn("hold-step", opts_part)

        # The Stop view admits contain and defer, and rejects hold-step.
        led_contain = Led().fail("c1", 2, T0, MAIN, critical=True, downstream="check")
        run(led_contain)
        res_c, specs_c, fold_c = run(
            led_contain,
            carrier(rec("c1", "contain", options=[opt("contain")], containment="isolated", revisit="next")),
            now=T0 + 601,
        )
        self.assertExecNote(res_c)
        self.assertEqual((fold_c.claims["c1"].state, fold_c.claims["c1"].cause), ("DEFERRED", "contain"))
        self.assertEqual(why_of(specs_c), [])

        led_defer = Led().fail("c1", 2, T0, MAIN, critical=True, downstream="check")
        run(led_defer)
        res_d, specs_d, fold_d = run(
            led_defer,
            carrier(rec("c1", "defer", options=[opt("defer")], containment="isolated", revisit="next")),
            now=T0 + 601,
        )
        self.assertExecNote(res_d)
        self.assertEqual((fold_d.claims["c1"].state, fold_d.claims["c1"].cause), ("DEFERRED", "defer"))
        self.assertEqual(why_of(specs_d), [])

        led_hold = Led().fail("c1", 2, T0, MAIN, critical=True, downstream="check")
        run(led_hold)
        _res_h, specs_h, _fold_h = run(
            led_hold,
            carrier(rec("c1", "hold-step", options=[opt("hold-step")], downstream_type="check")),
            now=T0 + 601,
        )
        self.assertEqual(why_of(specs_h), [("c1", "hold_step_type")])

    def test_stop_view_implement_downstream_unchanged(self):
        led = Led().fail("c1", 2, T0, MAIN, critical=True, downstream="implement")
        res, _specs, _fold = run(led)
        self.assertBlock(res, "notice")
        line = self._claim_line(res["reason"])
        self.assertIn("; blocks dispatch of implement", line)
        opts_part = line.split("; options: ", 1)[1]
        self.assertIn("hold-step", opts_part)
        self.assertNotIn("contain", opts_part)
        self.assertNotIn("defer", opts_part)

        # The Stop view withholds contain/defer (winner_mismatch) and offers hold-step.
        led_contain = Led().fail("c1", 2, T0, MAIN, critical=True, downstream="implement")
        run(led_contain)
        _res_c, specs_c, _fold_c = run(
            led_contain,
            carrier(rec("c1", "contain", options=[opt("contain"), opt("fix-staged", risk="MED", income="PARTIAL", cost="M")],
                        containment="c", revisit="r")),
            now=T0 + 601,
        )
        self.assertEqual(why_of(specs_c), [("c1", "winner_mismatch")])
        self.assertEqual(rows_of(specs_c, "ladder_rejected")[0][3]["winner"], "fix-staged")

        led_defer = Led().fail("c1", 2, T0, MAIN, critical=True, downstream="implement")
        run(led_defer)
        _res_d, specs_d, _fold_d = run(
            led_defer,
            carrier(rec("c1", "defer", options=[opt("defer"), opt("fix-staged", risk="MED", income="PARTIAL", cost="M")],
                        containment="c", revisit="r")),
            now=T0 + 601,
        )
        self.assertEqual(why_of(specs_d), [("c1", "winner_mismatch")])

        led_hold = Led().fail("c1", 2, T0, MAIN, critical=True, downstream="implement")
        run(led_hold)
        res_h, specs_h, fold_h = run(
            led_hold,
            carrier(rec("c1", "hold-step", options=[opt("hold-step")], downstream_type="implement")),
            now=T0 + 601,
        )
        self.assertExecNote(res_h)
        self.assertEqual((fold_h.claims["c1"].decided, fold_h.claims["c1"].dtype), ("hold-step", "implement"))
        self.assertEqual(why_of(specs_h), [])


class TestHG187RefusedInline(Base):
    """A refused claim id, its reason and the undecided ids reach main inline (payload lines), never only in the DETAIL file."""

    @staticmethod
    def inline(reason):
        return [ln for ln in reason.splitlines() if not ln.startswith(("DETAIL:", "NEXT:", "STOP:")) and "claim-main-stop:" not in ln]

    @staticmethod
    def many(n):
        led = Led()
        for i in range(1, n + 1):
            led.fail(f"c{i}", 2, T0, MAIN)
        return led

    def test_refusal_mixed_names_only_the_refused_claim(self):
        led = held(self.many(3))
        ok = rec("c1", "fix-full")
        bad = rec("c2", "fix-full", options=[opt("fix-full", risk="MED")])
        res, specs, _f = run(led, carrier(ok, bad), now=T0 + 601)
        self.assertBlock(res, "rejected")
        lines = self.inline(res["reason"])
        # HOOK-CHANGE-TRIAGE hook-message-contract: the rejected block now names the refused claim id and its reason in payload lines and lists only the claims still undecided;
        # failure was "none: new test; before the change the refusal sat only in the DETAIL file, so no payload line began with '<id> refused'"; verdict: HOOK-WRONG (assertions kept as the contract: a refusal reaches main inline);
        # evidence: _claim_stop.py:779 (inline refused line) and :783 (one 'still undecided:' line, built from the claims not yet decided); action: none, test added.
        self.assertTrue(any(ln.startswith("c2 refused (med_no_containment):") for ln in lines), lines)
        self.assertFalse(any(ln.startswith("c1 refused") for ln in lines), lines)       # the accepted claim is not named as refused
        und = [ln for ln in lines if ln.startswith("still undecided:")]
        self.assertEqual(len(und), 1, lines)
        self.assertIn("c3", und[0])
        self.assertNotIn("c1", und[0])                                                   # the accepted claim is decided

    def test_refusal_already_decided_is_told_not_resent(self):
        led = held()
        run(led, carrier(rec("c1", "fix-full")), now=T0 + 601)
        res, specs, _f = run(led, carrier(rec("c1", "fix-staged")), now=T0 + 602)
        self.assertEqual(why_of(specs), [("c1", "already_decided")])
        self.assertEqual(blocks(specs), [])                                              # not counted
        text = res.get("reason", "") + res.get("notes", "")
        self.assertIn("nothing to resend", text)
        # HOOK-CHANGE-TRIAGE hook-message-contract: _claim_stop.py build puts refused ids inline as payload;
        # failure was "'c1 refused' unexpectedly found in text"; verdict: TEST-WRONG;
        # evidence: the match was the pre-existing DETAIL/notes line "- claim c1 refused (already_decided)" (_claim_stop.py:397), not a payload line; action: test edited to scan payload lines.
        payload = self.inline(text)
        self.assertFalse(any(ln.startswith("c1 refused") for ln in payload), payload)
        self.assertNotIn("still undecided:", "\n".join(payload))

    def test_refusal_cap_gives_cap_lines_and_overflow_marker(self):
        n_max = S.const("ladder_notice_claims_max")
        n = n_max + 2
        led = held(self.many(n))
        recs = [rec(f"c{i}", "fix-full", options=[opt("fix-full", risk="MED")]) for i in range(1, n + 1)]
        res, specs, _f = run(led, carrier(*recs), now=T0 + 601)
        lines = self.inline(res["reason"])
        self.assertEqual(len([ln for ln in lines if " refused (med_no_containment):" in ln]), n_max, lines)
        self.assertIn("(+2 more in DETAIL)", lines)

    def test_refusal_no_refusal_is_silent(self):
        led = held(self.many(2))
        res, specs, _f = run(led, carrier(rec("c1", "fix-full")), now=T0 + 601)
        # HOOK-CHANGE-TRIAGE hook-message-contract: _claim_stop.py build puts refused ids inline as payload;
        # failure was "('block', 'exec') != ('allow', None)" (assertExecNote); verdict: TEST-WRONG;
        # evidence: c2 stays undecided, so exec+reminder blocks (the pre-existing reminder kind), the exec text is not a refusal; action: test edited to assert the block and no refusal payload.
        self.assertBlock(res, "exec")
        payload = self.inline(res["reason"])
        self.assertFalse(any(" refused (" in ln for ln in payload), payload)
        self.assertFalse(any(ln.startswith("still undecided:") for ln in payload), payload)
        res2, _s, _f2 = run(held(failed()), "no block here", now=T0 + 601)               # a plain reminder: no refusal payload
        self.assertNotIn(" refused (", res2.get("reason", ""))

    def test_refusal_inline_lines_are_payload_and_message_fits(self):
        led = held(self.many(2))
        res, specs, _f = run(led, carrier(rec("c1", "fix-full", options=[opt("fix-full", risk="MED")])), now=T0 + 601)
        lines = res["reason"].splitlines()
        refused = [ln for ln in lines if "refused (med_no_containment)" in ln and ln.startswith("c1 ")]
        self.assertEqual(len(refused), 1, lines)
        self.assertFalse(refused[0].startswith("DETAIL:"))
        self.assertTrue(any(ln.startswith("DETAIL: ") and "claim-decisions" in ln for ln in lines))     # the format block stays DETAIL
        # HOOK-CHANGE-TRIAGE hook-message-contract: _claim_stop.py build puts refused ids inline as payload;
        # failure was "2917 not less than or equal to 1300" (fit_message left the DETAIL lines inline); verdict: TEST-WRONG;
        # evidence: _hookharness.py:256 sets LAIATH_HOOK_DETAIL_INLINE=1 for every hook test, fit_message returns the text whole (_claim_schema.py:1257); action: test edited to unset it around the call.
        with tempfile.TemporaryDirectory() as root, mock.patch.dict(os.environ):
            os.environ.pop("LAIATH_HOOK_DETAIL_INLINE", None)
            fitted = S.fit_message(res["reason"], "claim-main-stop", "rejected", root=root)
        self.assertLessEqual(len(fitted.encode("utf-8")), S.HOOK_FIRST_MAX_BYTES, fitted)
        self.assertIn(refused[0], fitted.splitlines())


class TestBlockLineOneNamesTheLeadKind(Base):
    """Line 1 of a block names the one lead kind, never a join of every section kind, so one cause keeps one id (the repeat shaping keys on it)."""

    REPLAY = os.path.join(TESTS_DIR, "fixtures", "claim_audit", "replay")

    @staticmethod
    def id_of(reason):
        """The text in the parentheses of line 1."""
        head = reason.splitlines()[0]
        return head[head.index("(") + 1:head.index(")")]

    # HOOK-CHANGE-TRIAGE 2026-11-30 replay helper of the lead-kind tests: _claim_stop.py line 1 of a main stop block names the one lead kind instead of the joined kinds;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: the helper asserts the replay entry decides without problems;
    # action: tests added, no earlier assertion changed.
    def replay(self, name):
        with open(os.path.join(self.REPLAY, name + ".json"), encoding="utf-8") as fh:
            entry = json.load(fh)
        problems, result, _got = CF._decide(entry)
        self.assertEqual(problems, [])
        return entry["expect"], result

    # HOOK-CHANGE-TRIAGE 2026-11-30 block line 1 names the lead kind only: _claim_stop.py line 1 of a main stop block names the one lead kind instead of the joined kinds;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins the reminder lead and the refusal lead with every section kept;
    # action: tests added, no earlier assertion changed.
    def test_block_line_one_names_the_lead_kind_only(self):
        expect, res = self.replay("stop-rejected-already-decided")                     # a told refusal and a reminder: the reminder leads
        self.assertEqual((res["decision"], res["kind"]), (expect["decision"], expect["kind"]))
        self.assertTrue(res["reason"].startswith("claim-main-stop: blocked (reminder) \u2014 "), res["reason"].splitlines()[0])
        self.assertNotIn("+", self.id_of(res["reason"]))
        for section in ("[rejected]", "[reminder]"):                                    # every section is still there
            self.assertIn("DETAIL: " + section, res["reason"])
        led = held(two_failed())                                                        # a counted refusal and a reminder: the refusal leads
        res, _specs, _f = run(led, carrier(rec("c1", "fix-full", options=[opt("fix-full", risk="MED")])), now=T0 + 601)
        self.assertBlock(res, "rejected")
        self.assertEqual(self.id_of(res["reason"]), "rejected")
        for section in ("[rejected]", "[reminder]"):
            self.assertIn("DETAIL: " + section, res["reason"])

    # HOOK-CHANGE-TRIAGE 2026-11-30 told refusal does not lead: _claim_stop.py line 1 of a main stop block names the one lead kind instead of the joined kinds;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins the notice lead when one refusal is only told;
    # action: tests added, no earlier assertion changed.
    def test_a_told_refusal_does_not_lead_a_block_that_has_another_kind(self):
        led = held(two_failed())
        run(led, carrier(rec("c1", "fix-full")), now=T0 + 601)
        led.fail("c3", 2, T0 + 603, MAIN)
        res, specs, _f = run(led, carrier(rec("c1", "fix-staged")), now=T0 + 610)       # c1 is already decided: told, not counted; c3 is new
        self.assertEqual(why_of(specs), [("c1", "already_decided")])
        self.assertBlock(res, "rejected")                                               # the block kind is unchanged
        self.assertEqual(self.id_of(res["reason"]), "notice")
        for section in ("[rejected]", "[notice]"):
            self.assertIn("DETAIL: " + section, res["reason"])

    # HOOK-CHANGE-TRIAGE 2026-11-30 counted refusal leads: _claim_stop.py line 1 of a main stop block names the one lead kind instead of the joined kinds;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins the refusal line 1 against the contract message;
    # action: tests added, no earlier assertion changed.
    def test_a_counted_refusal_leads_with_the_refusal_cause_line_not_the_told_one(self):
        led = held()
        res, _specs, _f = run(led, carrier(rec("c9", "fix-full")), now=T0 + 601)        # a record naming no claim of the ledger
        self.assertBlock(res, "rejected")
        self.assertEqual(res["reason"].splitlines()[0], S.contract_message("claim-main-stop", "blocked", "rejected", *ST._block_pair("rejected")).splitlines()[0])

    # HOOK-CHANGE-TRIAGE 2026-11-30 told refusal alone is an allow: _claim_stop.py line 1 of a main stop block names the one lead kind instead of the joined kinds;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins the allow with the note and no block;
    # action: tests added, no earlier assertion changed.
    def test_a_told_refusal_with_nothing_counted_is_an_allow_that_carries_it(self):
        led = held()
        run(led, carrier(rec("c1", "fix-full")), now=T0 + 601)
        res, specs, _f = run(led, carrier(rec("c1", "fix-staged")), now=T0 + 602)
        self.assertAllow(res)                                                           # no block exists whose line 1 could name the told refusal
        self.assertIn("[rejected]", res.get("notes", ""))
        self.assertEqual(blocks(specs), [])

    # HOOK-CHANGE-TRIAGE 2026-11-30 single-kind blocks keep line 1: _claim_stop.py line 1 of a main stop block names the one lead kind instead of the joined kinds;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins four single-kind blocks against the old one-kind line;
    # action: tests added, no earlier assertion changed.
    def test_single_kind_blocks_keep_their_line_one_byte_for_byte(self):
        def notice():
            return run(Led().fail("c1", 2, T0, MAIN))[0]

        def reminder():
            return run(held(), now=T0 + 601)[0]

        def step_hold():
            return run(step_dec(owner=AUTHOR), now=T0 + 10)[0]

        def handback_noted():
            return TestHandbackLiveDispatcher.go(TestHandbackLiveDispatcher.led2(), set())[0]

        for kind, build in (("notice", notice), ("reminder", reminder), ("step_hold", step_hold), ("handback_noted", handback_noted)):
            with self.subTest(kind=kind):
                res = build()
                self.assertBlock(res, kind)
                old = S.contract_message("claim-main-stop", "blocked", kind, *ST._block_pair(kind)).splitlines()[0]   # the line as the join of one kind built it
                self.assertEqual(res["reason"].splitlines()[0], old)

    # HOOK-CHANGE-TRIAGE 2026-11-30 replayed stop blocks: _claim_stop.py line 1 of a main stop block names the one lead kind instead of the joined kinds;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins each replayed block against its recorded decision, kind and old line;
    # action: tests added, no earlier assertion changed.
    def test_replayed_stop_blocks_keep_decision_and_kind_and_name_a_kind_of_the_old_line(self):
        names = sorted(n[:-5] for n in os.listdir(self.REPLAY) if n.startswith("stop-") and n.endswith(".json"))
        checked = 0
        for name in names:
            expect, res = self.replay(name)
            if expect.get("decision") != "block" or not str(expect.get("reason", "")).startswith("claim-main-stop: blocked ("):
                continue
            with self.subTest(name=name):
                checked += 1
                # HOOK-CHANGE-TRIAGE 2026-11-30 replayed block compares to its old line: _claim_stop.py line 1 of a main stop block names the one lead kind instead of the joined kinds;
                # failure was "none (new coverage)"; verdict: ADDED; evidence: the assertions below pin the new id against the old joined id;
                # action: tests added, no earlier assertion changed.
                self.assertEqual((res["decision"], res.get("kind")), (expect["decision"], expect.get("kind")))
                old_id, new_id = self.id_of(expect["reason"]), self.id_of(res["reason"])
                self.assertNotIn("+", new_id)
                self.assertIn(new_id, old_id.split("+"))                                # one of the section kinds of the old id; the same line when the old id had one kind
                if "+" not in old_id:
                    self.assertEqual(res["reason"].splitlines()[0], expect["reason"].splitlines()[0])
        self.assertGreater(checked, 20)


class TestHandbackLiveDispatcher(Base):
    """An owner with a live dispatcher on one end-state claim is announced for the others only."""

    @staticmethod
    def led2():
        led = Led().registered("c1", at=T0, owner=AUTHOR).registered("c2", at=T0, owner=AUTHOR)
        led.add("hold_opened_author", None, T0 + 1, AUTHOR, claims=["c1", "c2"])
        led.add("handed_to_main", None, T0 + 5, AUTHOR, cause="ceiling", claims=["c1", "c2"])
        return led

    @staticmethod
    def go(led, live_ids, now=T0 + 600):
        fold = F.fold(led.rows, now)
        payload = {"session_id": SESSION, "last_assistant_message": "no block here"}
        pred = lambda cid: (cid in live_ids, [])  # noqa: E731
        res, specs = ST.stop_decision(payload, led.rows, fold, now, ks=(False, "", []), env={}, carrier=ST.UNSET, root="/nonexistent",
                                      dispatcher_pred=pred)
        return res, specs

    def test_mixed_live_and_dead_announces_only_the_dead_claim(self):
        res, specs = self.go(self.led2(), {"c1"})
        # HOOK-CHANGE-TRIAGE 2026-11-29: _claim_stop.py handback_fallback skips the live-dispatcher claims of a mixed owner;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: .claude/hooks/_claim_stop.py handback_fallback live_ids; action: test added.
        self.assertBlock(res, "handback_noted")
        self.assertIn("c2", res["reason"])
        self.assertNotIn("c1", res["reason"])
        self.assertTrue(rows_of(specs, "handback_noted"))

    def test_all_live_owner_is_skipped_control(self):
        res, specs = self.go(self.led2(), {"c1", "c2"})
        # HOOK-CHANGE-TRIAGE 2026-11-29: _claim_stop.py handback_fallback all-live shape kept;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: .claude/hooks/_claim_stop.py handback_fallback live_ids; action: test added.
        self.assertAllow(res)
        self.assertEqual(rows_of(specs, "handback_noted"), [])

    def test_none_live_announces_both_control(self):
        res, specs = self.go(self.led2(), set())
        # HOOK-CHANGE-TRIAGE 2026-11-29: _claim_stop.py handback_fallback none-live shape kept;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: .claude/hooks/_claim_stop.py handback_fallback live_ids; action: test added.
        self.assertBlock(res, "handback_noted")
        self.assertIn("c1", res["reason"])
        self.assertIn("c2", res["reason"])


if __name__ == "__main__":
    unittest.main()
