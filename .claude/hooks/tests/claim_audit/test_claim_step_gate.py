#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`_claim_step.step_decision` (slice S4, the dispatch-step gate): every outcome row of the S4 plan section 3 (A01-A12, B01-B13,
C01-C13, D01-D08) has a test named `test_s4_<ID>_<slug>` here or, for the rows that need the process (the spool, the lock, the
kill by the timeout, an injected fault), in `test_claim_step_gate_hook.py`; the review-class rows R15, R16, R17, R38 and R41 have
`test_rNN_*` tests; the parser of the claim-ids header, the deny text and the schema entries have their own classes. The
decision is pure: each test builds a ledger row by row, folds it at `now`, calls `step_decision` and appends the specs it
returned (`L.pseudo_rows`), so a second call sees what the first wrote.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_step_gate.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_step_gate.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR, LIVE_HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_gate as G  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
import _claim_step as SG  # noqa: E402
from test_claim_author_decision import Led  # noqa: E402

T0 = 10_000.0
NOW = T0 + 100
T1 = S.const("T1_idle_s")
T3 = S.const("T3_hold_step_s")
C3 = S.const("C3_main_blocks")
MAIN = "s1:main"
OWNER = "s1:a1"
PROVE = {"CLAIM_GATE_PROVE": "main:Agent,subagent:Agent"}
DEC = {"chosen": "fix-full", "winner": "fix-full", "accepted_risk": False, "forced": False, "containment": "", "revisit": "",
       "downstream_type": None, "options": [], "rec_hash": "a" * 16}


_EMPTY_CWD = tempfile.mkdtemp(prefix="step-gate-cwd-")      # no `.laiath/.current-task`: the gate never reads the checkout's live task (F-8 run 1)
atexit.register(shutil.rmtree, _EMPTY_CWD, True)


def payload(typ="implement", agent_id=None, tool="Agent", tid="tu1", prompt="do the work", **extra):
    p = {"session_id": "s1", "cwd": _EMPTY_CWD, "tool_name": tool, "tool_input": {"subagent_type": typ, "prompt": prompt}}
    if tid is not None:
        p["tool_use_id"] = tid
    if agent_id is not None:
        p["agent_id"] = agent_id
    p.update(extra)
    return p


STANDING_ID = "c900"


def step(led, typ="implement", now=NOW, env=PROVE, ks=None, apply=True, fold=None, standing=True, **kw):
    """One hooked call: `(result, specs)`; the specs join `led` (the next call reads them) unless `apply` is false.
    CA-2 (G3, G8): the null check is default-on for every type, so a call that is not about the null check carries a claim of its own: the
    decision sees one more PASS claim `c900` for `typ` (it is never added to `led`) and the default prompt cites it. `standing=False` is the
    call with no claim (the null-check tests); a `fold` passed in is used as it is."""
    p = payload(typ, **kw)
    rows = led.rows
    if standing and fold is None:
        extra = Led()
        extra.rows = list(led.rows)
        extra.passed(STANDING_ID, T0, OWNER, downstream=typ)
        rows = extra.rows
        if "prompt" not in kw:
            p["tool_input"]["prompt"] = "claim_ids: " + STANDING_ID
    res, specs = SG.step_decision(p, rows, fold if fold is not None else F.fold(rows, now), now, ks, env)
    if apply:
        led.rows = L.pseudo_rows(led.rows, specs, now)
    return res, specs


def kinds(specs):
    return [s[0] for s in specs]


STEP_KINDS = {"step_denied", "hold_opened_step", "hold_expired", "gate_released", "step_dropped", "step_released"}


def mine(specs):
    """The kinds of the rows S4 owns; the lazy rows of other timers (T1 hand-offs, `orphaned`) join any append and are not under test."""
    return [s[0] for s in specs if s[0] in STEP_KINDS]


def blocked(cid="c1", typ="implement", led=None, owner=OWNER, **kw):
    """A FAIL claim that is critical and gates `typ` (the owner is the author agent unless overridden)."""
    return (led or Led()).fail(cid, 2, T0, owner, critical=True, downstream=typ, **kw)


def hold_of(led, now, cid="c1", typ="implement"):
    return F.fold(led.rows, now).step_hold(cid, typ)


def amend_pass(led, cid="c1", at=T0 + 50, owner=OWNER):
    """The amended claim passes its audit: the claim closes (PASS)."""
    led.add("amended", cid, at, owner, text="fixed text", reason="fixed it")
    led.add("dispatched", cid, at + 1, owner, round=1)
    for i in range(2):
        led.add("verdict", cid, at + 2 + i, owner, round=1, revision=2, seat=f"s{i}", verdict="CONFIRM", prompt_ok=True)
    return led


def c3_blocks(led, typ="implement", cid="c1", at=T0 + 200, n=C3):
    for i in range(1, n + 1):
        led.add("main_block", cid, at + i, MAIN, target=typ, n=i, cause="step_hold", headless=False)
    return led


class NoPrompt(dict):
    """A `tool_input` whose prompt cannot be read: any read of it fails the test ( a behavioural check in place of inspect.getsource,
    which raised OSError under every mutant built by exec and so counted as a kill)."""

    def __getitem__(self, k):
        if k == "prompt":
            raise AssertionError("the decision read the prompt")
        return dict.__getitem__(self, k)

    def get(self, k, default=None):
        if k == "prompt":
            raise AssertionError("the decision read the prompt")
        return dict.get(self, k, default)

    def __iter__(self):
        raise AssertionError("the decision iterated the tool input")

    def items(self):
        raise AssertionError("the decision iterated the tool input")

    values = keys = copy = items


class Base(unittest.TestCase):
    def assertAllowedUntouched(self, res, specs):
        self.assertEqual((res["decision"], specs), ("allow", []))


# ---- A. entry and fail-open --------------------------------------------------------------------------------------------------
class TestEntry(Base):
    def test_s4_A01_session_id_unreadable(self):
        led = blocked()
        for sid in (None, "", "   ", 5, ["s1"], {"a": 1}, True):
            p = payload()
            p["session_id"] = sid
            try:
                res, specs = SG.step_decision(p, led.rows, F.fold(led.rows, NOW), NOW, None, PROVE)
            except Exception as e:                                      # a raise is a wrong answer here, seen as an assertion
                self.fail(f"step_decision raised {type(e).__name__} for session_id {sid!r}")
            self.assertAllowedUntouched(res, specs)
        p = payload()
        del p["session_id"]
        try:
            res, specs = SG.step_decision(p, led.rows, F.fold(led.rows, NOW), NOW, None, PROVE)
        except Exception as e:
            self.fail(f"step_decision raised {type(e).__name__} without a session_id")
        self.assertAllowedUntouched(res, specs)

    def test_s4_A02_out_of_filter_calls_untouched(self):
        led = blocked()
        fold = F.fold(led.rows, NOW)
        bad = [payload(tool="Skill"), payload(tool="Bash"), payload(tool=None), payload(tool=["Agent"]),
               payload(typ="Implement"), payload(typ=" implement"), payload(typ="implement "), payload(typ="nope"), payload(typ=""),
               payload(typ=None), payload(typ=5), payload(typ=["implement"]), payload(typ=True)]
        no_type = payload()
        del no_type["tool_input"]["subagent_type"]
        bad += [no_type, payload(tool_input=None), payload(tool_input="implement"), payload(tool_input=[1]), payload(tool_input={})]
        for p in bad:
            self.assertIsNone(SG.classify_step(p), p)
            self.assertAllowedUntouched(*SG.step_decision(p, led.rows, fold, NOW, None, PROVE))
            self.assertAllowedUntouched(*SG.step_decision(p, None, None, NOW, None, PROVE))       # rows and fold are never read
        for junk in (None, 5, "x", [], [payload()]):
            self.assertIsNone(SG.classify_step(junk))
            self.assertAllowedUntouched(*SG.step_decision(junk, None, None, NOW, None, PROVE))
        for ok in ("Agent", "Task"):
            self.assertEqual(SG.classify_step(payload(tool=ok)), "implement")

    def test_s4_A03_kill_switch_honoured(self):
        for who in ("S4", "*"):
            led = blocked()
            ks = L.kill_switch_eval("/nonexistent", "S4", NOW, {"CLAIM_GATE_BYPASS": f"{who}:{int(NOW) + 600}"})
            res, specs = step(led, ks=ks)
            self.assertEqual((res["decision"], kinds(specs)), ("allow", ["flag_off"]), who)
            self.assertEqual(specs[0][3]["slice"], "S4")
            res, specs = step(led, ks=ks)                                                      # once per (session, slice, value)
            self.assertEqual((res["decision"], specs), ("allow", []))
            self.assertIsNone(hold_of(led, NOW))                                                # no HOLD opened while the switch is on
        led = blocked()
        other = L.kill_switch_eval("/nonexistent", "S4", NOW, {"CLAIM_GATE_BYPASS": f"S5:{int(NOW) + 600}"})
        self.assertEqual(step(led, ks=other)[0]["decision"], "deny")

    def test_s4_A04_kill_switch_invalid_recorded_once(self):
        led = blocked()
        ks = L.kill_switch_eval("/nonexistent", "S4", NOW, {"CLAIM_GATE_BYPASS": "zz"})
        self.assertEqual(ks[0], False)
        res, specs = step(led, ks=ks)
        self.assertEqual(res["decision"], "deny")                                               # decides as the case
        self.assertEqual(kinds(specs), ["step_denied", "hold_opened_step", "bypass"])        # the kill-switch row joins the decision's append
        self.assertEqual(specs[2][3]["kind"], "flag-invalid")
        res, specs = step(led, ks=ks)
        self.assertEqual((res["decision"], kinds(specs)), ("deny", ["step_denied"]))

    def test_s4_A05_kill_switch_expired_silent(self):
        led = blocked()
        ks = L.kill_switch_eval("/nonexistent", "S4", NOW, {"CLAIM_GATE_BYPASS": f"S4:{int(NOW) - 5}"})
        self.assertEqual((ks[0], ks[2]), (False, []))
        res, specs = step(led, ks=ks)
        self.assertEqual((res["decision"], kinds(specs)), ("deny", ["step_denied", "hold_opened_step"]))

    def test_s4_A08_chain_break_allows(self):
        led = blocked()
        f = F.fold(led.rows, NOW)
        f.ledger_problems = ["chain_break:seq3"]
        res, specs = step(led, fold=f, apply=False)
        self.assertEqual(res["decision"], "allow")                                               # CA-4 (G32): allowed, bounded, one recorded gap row
        self.assertEqual([(s[0], s[3]) for s in specs], [("hook_gap", {"kind": "chain_break_failopen", "what": "step", "n": 1, "slice": "S4"})])
        f.ledger_problems = ["torn_tail:seq3"]                                                   # any other problem is only recorded
        self.assertEqual(step(led, fold=f, apply=False)[0]["decision"], "deny")

    def test_s4_A10_no_ledger_allows(self):
        self.assertAllowedUntouched(*step(Led()))
        led = Led().fail("c1", 2, T0, OWNER, critical=True)                                      # a claim with no downstream gates nothing
        self.assertAllowedUntouched(*step(led))

    def test_s4_A11_tool_use_id_unreadable_gap_once(self):
        led = blocked()
        res, specs = step(led, tid=None)
        self.assertEqual(res["decision"], "deny")                                                # decides as the case
        gaps = [s for s in specs if s[0] == "hook_gap"]
        self.assertEqual([g[3] for g in gaps], [{"kind": "field_unreadable", "what": "tool_use_id", "slice": "S4"}])      # the row names its writer
        res, specs = step(led, tid=None)
        self.assertEqual((res["decision"], "hook_gap" in kinds(specs)), ("deny", False))        # once per (session, field)
        led2 = Led()                                                                              # an allow records the gap too
        res, specs = step(led2, tid=None)
        self.assertEqual((res["decision"], [s[3]["what"] for s in specs]), ("allow", ["tool_use_id"]))

    def test_s4_A12_unproved_combination_allows_with_one_gap(self):
        led = blocked()
        unprov = {"_CLAIM_TEST_UNPROVE": "subagent:Agent"}
        res, specs = step(led, env=unprov, agent_id="a1")
        self.assertEqual(res["decision"], "allow")
        self.assertEqual([(s[0], s[3]) for s in specs], [("hook_gap", {"kind": "combo_unproved", "combo": "subagent:Agent", "slice": "S4"})])
        self.assertIsNone(hold_of(led, NOW))                                                     # no HOLD opens, nothing is denied
        self.assertNotIn("step_denied", [r["kind"] for r in led.rows])
        res, specs = step(led, env=unprov, agent_id="a1")
        self.assertEqual((res["decision"], specs), ("allow", []))                                # one gap per (session, combination)
        self.assertEqual(step(led, env={}, apply=False)[0]["decision"], "deny")                  # the main thread is enforced
        self.assertEqual(step(led, env={}, agent_id="a1", apply=False)[0]["decision"], "deny")   # [T4]: subagent:Agent is proved in schema
        env = {"CLAIM_GATE_PROVE": "subagent:Agent"}                                             # naming one combination proves it
        self.assertEqual(step(led, env=env, agent_id="a1", apply=False)[0]["decision"], "deny")
        self.assertEqual(step(led, env={"CLAIM_GATE_PROVE": "main:Skill", **unprov}, agent_id="a1", apply=False)[0]["decision"], "allow")
        self.assertEqual(S.schema()["deny_delivery_proved"], ["main:Skill", "main:Agent", "main:Bash", "main:Write", "main:Edit", "main:MultiEdit", "main:NotebookEdit", "subagent:Agent", "subagent:Bash", "subagent:Write", "subagent:Edit", "subagent:MultiEdit", "subagent:NotebookEdit"])


# ---- B. rows 1 to 3 -----------------------------------------------------------------------------------------------------------
class TestRows(Base):
    def test_s4_B01_no_blocker_allows_headless(self):
        for prompt in ("", "no header at all", "claim_ids: []\nwork", "claim_ids: c1\nwork", 'claim_ids: ["c9"]\nx', "\n\n  \n"):
            led = Led()                                                                          # CA-2: the prompt also cites the call's own PASS claim
            self.assertAllowedUntouched(*step(led, prompt="claim_ids: " + STANDING_ID + "\n" + prompt))      # the citation is the first-line header
        led = Led().registered("c1", T0, OWNER, downstream="implement")                          # a routine claim of the type: no blocker
        self.assertAllowedUntouched(*step(led, prompt="claim_ids: " + STANDING_ID))

    def test_s4_B02_gate_is_per_downstream_type(self):
        led = blocked(typ="kernel-implement")
        self.assertAllowedUntouched(*step(led, typ="implement"))
        self.assertAllowedUntouched(*step(led, typ="plan"))
        self.assertEqual(step(led, typ="kernel-implement")[0]["decision"], "deny")

    def test_s4_B03_closed_claims_do_not_gate(self):
        led = amend_pass(blocked())
        f = F.fold(led.rows, NOW)
        self.assertEqual(f.claims["c1"].state, "PASS")
        self.assertAllowedUntouched(*step(led))
        self.assertEqual(SG.step_blockers(f, "implement"), [])
        for st in sorted(F.CLOSED):                                                              # PASS, REFUTED, DEFERRED, CORRECTED
            own = blocked()
            own.passed(STANDING_ID, T0, OWNER, downstream="implement")                           # CA-2: the call's own PASS claim, cited below
            f = F.fold(own.rows, NOW)
            f.claims["c1"].state = st
            self.assertEqual(SG.step_blockers(f, "implement"), [], st)
            self.assertAllowedUntouched(*step(Led(), fold=f, apply=False, prompt="claim_ids: " + STANDING_ID))
        self.assertEqual(sorted(F.CLOSED), ["CORRECTED", "DEFERRED", "PASS", "REFUTED"])

    def test_s4_B04_non_blocking_class_claim_allows(self):
        for build in (lambda: Led().fail("c1", 1, T0, OWNER, downstream="implement"),
                      lambda: Led().fail("c1", 2, T0, OWNER, downstream="implement"),
                      lambda: Led().registered("c1", T0, OWNER, downstream="implement"),
                      lambda: Led().pending("c1", T0, OWNER, downstream="implement")):
            led = build()
            f = F.fold(led.rows, NOW)
            self.assertFalse(f.blocking(f.claims["c1"]), f.claims["c1"].state)
            self.assertAllowedUntouched(*step(led))

    def test_s4_B05_first_deny_opens_the_hold(self):
        led = blocked()
        res, specs = step(led)
        self.assertEqual((res["decision"], res["kind"]), ("deny", "step_hold"))
        self.assertEqual(kinds(specs), ["step_denied", "hold_opened_step"])
        self.assertEqual(specs[0][:2], ("step_denied", "c1"))
        self.assertEqual(specs[0][3], {"type": "implement", "blockers": ["c1"], "standing": False, "caller": "main", "kind": "step_hold"})
        self.assertEqual(specs[1][3], {"type": "implement", "source": "deny"})
        self.assertTrue(all(s[4] == NOW and s[2] == MAIN for s in specs), specs)                 # the caller's owner, at `now`
        h = hold_of(led, NOW + 1)
        self.assertEqual((h["state"], h["opened"], h["blocks"]), ("open", NOW, 0))               # T3 starts at `now`
        self.assertTrue(res["text"].startswith("claim-step-gate: denied (step_hold) \u2014 "), res["text"])
        self.assertIn("dispatch to implement: 1 blocking claim(s) hold it", res["text"])
        self.assertIn("c1 (FAIL, quorum, reversible)", res["text"])

    def test_s4_B06_wrong_listed_ids_still_deny(self):
        for prompt in ("claim_ids: c9\nwork", 'claim_ids: ["c9", "c8"]\nwork', "claim_ids: []\nwork"):
            led = blocked()
            res, specs = step(led, prompt=prompt)
            self.assertEqual((res["decision"], kinds(specs)), ("deny", ["step_denied", "hold_opened_step"]), prompt)

    def test_s4_B07_listing_the_blocker_id_never_allows(self):
        for prompt in ("claim_ids: c1\nwork", 'claim_ids: ["c1"]\nwork', "claim_ids: c1, c2\nwork", "claim_ids: c1,\nwork"):
            led = blocked()
            res, specs = step(led, prompt=prompt)
            self.assertEqual((res["decision"], kinds(specs)), ("deny", ["step_denied", "hold_opened_step"]), prompt)
        led = blocked()                                                                          # the prompt is never an input of the decision:
        p = payload(prompt="claim_ids: c1\nwork")                                                # a tool_input that fails when it is read
        p["tool_input"] = NoPrompt(p["tool_input"])
        res, specs = SG.step_decision(p, led.rows, F.fold(led.rows, NOW), NOW, None, PROVE)
        self.assertEqual((res["decision"], kinds(specs)), ("deny", ["step_denied", "hold_opened_step"]))
        with self.assertRaises(AssertionError):
            p["tool_input"].get("prompt")                                                         # the guard itself works

    def test_s4_B08_several_blockers_one_deny_one_hold_each(self):
        led = Led()
        for i in (1, 2, 3):
            blocked(f"c{i}", led=led)
        res, specs = step(led)
        self.assertEqual((res["decision"], res["kind"]), ("deny", "step_hold"))
        self.assertEqual(kinds(specs), ["step_denied", "hold_opened_step", "hold_opened_step", "hold_opened_step"])
        self.assertEqual((specs[0][1], specs[0][3]["blockers"]), ("c1", ["c1", "c2", "c3"]))
        self.assertEqual([s[1] for s in specs[1:]], ["c1", "c2", "c3"])
        for cid in ("c1", "c2", "c3"):
            self.assertIn(f"{cid} (FAIL", res["text"])
        led.add("declared", "c4", T0 + 1, OWNER, claim_kind="other", text="x", critical=True, downstream="implement")
        led.add("declared", "c5", T0 + 1, OWNER, claim_kind="other", text="x", critical=True, downstream="implement")
        res, specs = step(led)                                                                   # c4, c5 are blockers with no HOLD yet
        self.assertEqual(kinds(specs), ["step_denied", "hold_opened_step", "hold_opened_step"])
        self.assertEqual([s[1] for s in specs[1:]], ["c4", "c5"])

    def test_s4_B08b_a_long_blocker_list_is_cut_with_one_omission_line_and_the_row_keeps_every_id(self):
        led = Led()
        n = S.const("ladder_notice_claims_max") + 3
        for i in range(n):
            blocked(f"c{i}", led=led)
        res, specs = step(led)
        lines = res["text"].split("\n")
        shown = [ln for ln in lines if re.match(r"^c\d+ \(FAIL", ln)]
        self.assertEqual(len(shown), S.const("ladder_notice_claims_max"))
        self.assertEqual(lines[-1], "(3 more blocking claim(s) not listed)")
        self.assertEqual(specs[0][3]["blockers"], [f"c{i}" for i in range(n)])
        self.assertEqual(sum(1 for s in specs if s[0] == "hold_opened_step"), n)

    def test_s4_B09_repeat_deny_writes_only_step_denied(self):
        led = blocked()
        step(led)
        t1 = F.fold(led.rows, NOW).claims["c1"].last_ts
        for k in (10, 20):
            res, specs = step(led, now=NOW + k)
            self.assertEqual((res["decision"], res["kind"], kinds(specs)), ("deny", "step_hold", ["step_denied"]))
        self.assertEqual(F.fold(led.rows, NOW + 30).claims["c1"].last_ts, t1)                    # T1 is not restarted
        self.assertEqual(hold_of(led, NOW + 30)["opened"], NOW)                                  # the HOLD keeps its first opening
        self.assertEqual([r["kind"] for r in led.rows].count("hold_opened_step"), 1)

    def test_s4_B10_registered_or_pending_blocker_denies_without_asking_a_decision(self):
        for build in (lambda: Led().registered("c1", T0, OWNER, critical=True, downstream="implement"),
                      lambda: Led().pending("c1", T0, OWNER, critical=True, downstream="implement")):
            led = build()
            res, specs = step(led)
            self.assertEqual((res["decision"], res["kind"]), ("deny", "step_wait"), F.fold(led.rows, NOW).claims["c1"].state)
            self.assertEqual(kinds(specs), ["step_denied", "hold_opened_step"])
            self.assertEqual(specs[0][3]["kind"], "step_wait")                                    # KIND-1: the row names the deny kind
            self.assertIn("no decision can be taken for it now", res["text"])
            self.assertNotIn("record a decision", res["text"])
            self.assertIn("c1 (", res["text"])
            res2, specs2 = step(led, agent_id="a1")                                              # the same text for a subagent caller
            self.assertEqual(res2["kind"], "step_wait")

    def test_s4_B11_decidable_blocker_text_carries_the_ladder_path(self):
        states = {}
        led = blocked()
        states["FAIL"] = (led, NOW)
        led = Led().unresolved("c1", T0, OWNER)
        led.rows[0]["data"].update(critical=True, downstream="implement")
        states["UNRESOLVED"] = (led, T0 + 100)
        states["AWAITING_MAIN"] = (blocked(owner=MAIN), T0 + T1 + 100)
        states["ORPHANED"] = (blocked(owner=MAIN), T0 + 5 * T1)
        for want, (led, now) in states.items():
            f = F.fold(led.rows, now)
            self.assertEqual(f.claims["c1"].state, want)
            self.assertIn(want, F.DECIDABLE)
            res, specs = step(led, now=now)
            self.assertEqual((res["decision"], res["kind"]), ("deny", "step_hold"), want)
            self.assertIn("record a decision for it at your next stop", res["text"], want)
            self.assertIn(f"c1 ({want}", res["text"], want)
        self.assertEqual(sorted(F.DECIDABLE), sorted(set(F.DECIDABLE)))

    def test_s4_B12_derived_criticality_overrides_the_declared_one(self):
        cases = {"claim_kind_root_cause": dict(claim_kind="root_cause", downstream="implement"),
                 "guarded_downstream": dict(downstream="kernel-implement")}
        for why, kw in cases.items():
            led = Led().fail("c1", 1, T0, OWNER, **kw)                                           # declared routine, grade 1
            f = F.fold(led.rows, NOW)
            c = f.claims["c1"]
            self.assertFalse(c.declared_crit)
            self.assertTrue(f.blocking(c), why)
            self.assertEqual(SG.blocking_why(c), why)
            res, specs = step(led, typ=kw["downstream"])
            self.assertEqual((res["decision"], res["kind"]), ("deny", "step_hold"), why)
        led = Led().fail("c1", 3, T0, OWNER, downstream="implement")                             # grade 3 in a resting state
        c = F.fold(led.rows, NOW).claims["c1"]
        self.assertEqual(SG.blocking_why(c), "grade_3_FAIL")
        self.assertEqual(step(led)[0]["decision"], "deny")
        self.assertEqual(SG.blocking_why(F.fold(blocked().rows, NOW).claims["c1"]), "declared_critical")

    def test_s4_B13_irreversible_first_deny_opens_an_ordinary_hold(self):
        led = blocked(irrev=True)
        res, specs = step(led)
        self.assertEqual((res["decision"], res["kind"]), ("deny", "step_hold"))
        self.assertEqual(kinds(specs), ["step_denied", "hold_opened_step"])
        self.assertEqual(specs[0][3]["standing"], False)
        self.assertEqual(hold_of(led, NOW + 1)["state"], "open")
        self.assertIn("c1 (FAIL, quorum, irreversible)", res["text"])


# ---- C. HOLD lifetime ---------------------------------------------------------------------------------------------------------
class TestHold(Base):
    def test_s4_C01_reversible_hold_expires_at_t3(self):
        led = blocked()
        step(led)
        res, specs = step(led, now=NOW + T3 - 1)
        self.assertEqual(res["decision"], "deny")
        res, specs = step(led, now=NOW + T3 + 1)
        self.assertEqual(res["decision"], "allow")
        mine = [s for s in specs if s[0] in ("hold_expired", "gate_released")]
        self.assertEqual([(s[0], s[3], s[4]) for s in mine],
                         [("hold_expired", {"type": "implement", "cause": "t3"}, NOW + T3),
                          ("gate_released", {"type": "implement"}, NOW + T3)])                    # `at` is the deadline
        self.assertNotIn("step_denied", kinds(specs))
        res, specs = step(led, now=NOW + T3 + 2)
        self.assertEqual((res["decision"], [k for k in kinds(specs) if k in ("hold_expired", "gate_released")]), ("allow", []))

    def test_s4_C02_reversible_hold_released_by_c3_is_seen_here(self):
        led = blocked()
        step(led)
        c3_blocks(led, at=NOW + 1)
        led.add("hold_expired", "c1", NOW + 10, MAIN, type="implement", cause="c3")
        led.add("gate_released", "c1", NOW + 10, MAIN, type="implement")
        h = hold_of(led, NOW + 20)
        self.assertEqual((h["state"], h["cause"], h["blocks"]), ("released", "c3", C3))
        self.assertAllowedUntouched(*step(led, now=NOW + 20))

    def test_s4_C03_irreversible_hold_becomes_a_standing_deny(self):
        led = blocked(irrev=True)
        step(led)
        now = NOW + T3 + 5
        res, specs = step(led, now=now)
        self.assertEqual((res["decision"], res["kind"]), ("deny", "step_dropped"))
        self.assertEqual(mine(specs), ["hold_expired", "step_dropped", "step_denied"])
        self.assertEqual((specs[1][3], specs[1][4]), ({"type": "implement", "cause": "t3"}, NOW + T3))
        self.assertEqual(specs[-1][3], {"type": "implement", "blockers": ["c1"], "standing": True, "caller": "main", "kind": "step_dropped"})
        self.assertEqual(hold_of(led, now)["state"], "dropped")
        self.assertIn("every dispatch to this agent type stays denied", res["text"])
        c3 = blocked(irrev=True)                                                                  # the C3 end
        step(c3)
        c3_blocks(c3, at=NOW + 1)
        c3.add("hold_expired", "c1", NOW + 10, MAIN, type="implement", cause="c3")
        res, specs = step(c3, now=NOW + 20)
        self.assertEqual((res["kind"], mine(specs)), ("step_dropped", ["step_denied"]))

    def test_s4_C04_standing_deny_repeats_without_new_hold(self):
        led = blocked(irrev=True)
        step(led)
        step(led, now=NOW + T3 + 5)
        for k in (10, 500, 100000):
            res, specs = step(led, now=NOW + T3 + k)
            self.assertEqual((res["decision"], res["kind"], mine(specs)), ("deny", "step_dropped", ["step_denied"]))
            self.assertTrue(specs[-1][3]["standing"])
        self.assertEqual([r["kind"] for r in led.rows].count("hold_opened_step"), 1)
        end = NOW + T3 + 200000
        quiet = [r for r in led.rows if r["kind"] != "step_denied"]                               # the same ledger without the denies
        self.assertEqual(F.fold(led.rows, end).claims["c1"].last_ts, F.fold(quiet, end).claims["c1"].last_ts)     # T1 is not restarted

    def test_s4_C05_rev_exhausted_exit_is_named(self):
        led = blocked(irrev=True)
        step(led)
        f = F.fold(led.rows, NOW + T3 + 5)
        f.claims["c1"].rev_exhausted = True
        res, specs = step(led, now=NOW + T3 + 5, fold=f)
        self.assertEqual(res["kind"], "step_dropped")
        self.assertIn("after the amendment cap a contain or defer decision with containment text and a revisit closes it", res["text"])
        self.assertIn("a passed audit of the amended claim", res["text"])

    def test_s4_C06_hold_ends_when_the_claim_closes(self):
        for irrev in (False, True):
            led = blocked(irrev=irrev)
            step(led)
            amend_pass(led, at=NOW + 10)
            now = NOW + 100
            f = F.fold(led.rows, now)
            self.assertEqual(f.claims["c1"].state, "PASS")
            res, specs = step(led, now=now)
            self.assertEqual(res["decision"], "allow")
            self.assertIn("step_released", kinds(specs))
            rel = [s for s in specs if s[0] == "step_released"][0]
            self.assertEqual(rel[3], {"type": "implement", "cause": "closed"})
            self.assertEqual(F.Fold.step_effective(F.fold(led.rows, now).claims["c1"], "implement"), "released")
        led = blocked(irrev=True)                                                                 # a dropped HOLD of a claim that then closes
        step(led)
        step(led, now=NOW + T3 + 5)
        amend_pass(led, at=NOW + T3 + 10)
        res, specs = step(led, now=NOW + T3 + 100)
        self.assertEqual(res["decision"], "allow")

    def test_s4_C07_fix_decision_does_not_release_the_hold(self):
        led = blocked()
        led.add("handed_to_main", "c1", T0 + 60, MAIN, cause="main-stop", claims=["c1"])
        led.add("hold_opened_main", "c1", T0 + 60, MAIN, state="AWAITING_MAIN")
        step(led, now=T0 + 61)
        led.add("decision", "c1", T0 + 70, MAIN, **DEC)
        c = F.fold(led.rows, T0 + 80).claims["c1"]
        self.assertEqual(c.decided, "fix-full")
        res, specs = step(led, now=T0 + 80)
        self.assertEqual((res["decision"], res["kind"], kinds(specs)), ("deny", "step_wait", ["step_denied"]))       # no second decision to ask for
        self.assertEqual(specs[0][3]["kind"], "step_wait")
        self.assertNotIn("record a decision", res["text"])
        irr = blocked(irrev=True)
        irr.add("handed_to_main", "c1", T0 + 60, MAIN, cause="main-stop", claims=["c1"])
        irr.add("hold_opened_main", "c1", T0 + 60, MAIN, state="AWAITING_MAIN")
        step(irr, now=T0 + 61)
        irr.add("decision", "c1", T0 + 70, MAIN, **DEC)
        res, specs = step(irr, now=T0 + 61 + T3 + 5)
        self.assertEqual((res["kind"], specs[-1][3]["standing"]), ("step_wait", True))               # decided: the dropped text would ask for a decision again
        self.assertNotIn("record a decision", res["text"])

    def test_s4_C08_hold_opened_by_a_decision_is_respected(self):
        led = blocked()
        led.add("handed_to_main", "c1", T0 + 60, MAIN, cause="main-stop", claims=["c1"])
        led.add("hold_opened_main", "c1", T0 + 60, MAIN, state="AWAITING_MAIN")
        led.add("decision", "c1", T0 + 70, MAIN, **{**DEC, "chosen": "hold-step", "downstream_type": "implement"})
        led.add("hold_opened_step", "c1", T0 + 71, MAIN, type="implement", source="decision")
        self.assertEqual(hold_of(led, T0 + 80)["state"], "open")
        res, specs = step(led, now=T0 + 80)
        self.assertEqual((res["decision"], res["kind"], kinds(specs)), ("deny", "step_wait", ["step_denied"]))      # decided (hold-step): no second decision
        res, specs = step(led, now=T0 + 71 + T3 + 1)                                              # its own T3 from the decision's row
        self.assertEqual(res["decision"], "allow")

    def test_s4_C09_released_hold_does_not_reopen(self):
        led = blocked()
        step(led)
        step(led, now=NOW + T3 + 1)
        for k in (T3 + 2, 2 * T3, 10 * T3):
            res, specs = step(led, now=NOW + k)
            self.assertEqual((res["decision"], mine(specs)), ("allow", []))
        self.assertEqual([r["kind"] for r in led.rows].count("hold_opened_step"), 1)
        late = F.fold(led.rows, NOW + 20 * T3)
        self.assertEqual(late.claims["c1"].step["implement"]["state"], "released")

    def test_s4_C10_a_second_blocker_denies_after_the_first_released(self):
        led = blocked()
        step(led)
        led.add("declared", "c2", NOW + T3 + 100, OWNER, claim_kind="other", text="x", critical=True, downstream="implement")
        led.add("dispatched", "c2", NOW + T3 + 101, OWNER, round=1)
        for i in range(2):
            led.add("verdict", "c2", NOW + T3 + 102 + i, OWNER, round=1, revision=1, seat=f"s{i}", verdict="REFUTE", prompt_ok=True,
                    finding={"scope": "core", "impact": "part", "cost": "S"})
        now = NOW + T3 + 200
        res, specs = step(led, now=now)
        self.assertEqual((res["decision"], res["kind"]), ("deny", "step_hold"))
        self.assertEqual(specs[-2][:2], ("step_denied", "c2"))
        self.assertEqual(specs[-2][3]["blockers"], ["c2"])
        self.assertEqual(specs[-1][:2], ("hold_opened_step", "c2"))
        self.assertNotIn("c1 (", res["text"])
        self.assertEqual(hold_of(led, now, "c1")["state"], "released")

    def test_s4_C11_amendment_keeps_the_step_hold(self):
        for irrev, want in ((False, "open"), (True, "open")):
            led = blocked(irrev=irrev)
            step(led)
            led.add("amended", "c1", NOW + 5, OWNER, text="changed text", reason="fixed it")
            c = F.fold(led.rows, NOW + 6)
            self.assertEqual(c.step_hold("c1", "implement")["state"], want)
            res, specs = step(led, now=NOW + 6)
            self.assertEqual((res["decision"], kinds(specs)), ("deny", ["step_denied"]))
        led = blocked(irrev=True)
        step(led)
        step(led, now=NOW + T3 + 5)
        led.add("amended", "c1", NOW + T3 + 6, OWNER, text="changed text", reason="fixed it")
        res, specs = step(led, now=NOW + T3 + 7)
        self.assertEqual((res["kind"], mine(specs), specs[-1][3]["standing"]), ("step_wait", ["step_denied"], True))      # REGISTERED again: no decision to ask for

    def test_s4_C12_lazy_expiry_without_sweep(self):
        led = blocked()
        step(led)
        far = NOW + 50 * T3                                                                       # no hook ran for a long time
        res, specs = step(led, now=far)
        self.assertEqual(res["decision"], "allow")
        due = {s[0]: s[4] for s in specs}
        self.assertEqual((due["hold_expired"], due["gate_released"]), (NOW + T3, NOW + T3))       # back-dated, not `far`
        irr = blocked(irrev=True)
        step(irr)
        res, specs = step(irr, now=far)
        self.assertEqual(res["kind"], "step_dropped")
        due = {s[0]: s[4] for s in specs}
        self.assertEqual((due["hold_expired"], due["step_dropped"], due["step_denied"]), (NOW + T3, NOW + T3, far))

    def test_s4_C13_denies_never_restart_t1(self):
        led = blocked(owner=MAIN)
        base = F.fold(led.rows, NOW).claims["c1"].last_ts
        for k in range(5):
            step(led, now=NOW + k * 100)
        c = F.fold(led.rows, NOW + 500).claims["c1"]
        self.assertEqual(c.last_ts, base)
        self.assertEqual((c.state, F.fold(led.rows, T0 + T1 + 50).claims["c1"].state), ("FAIL", "AWAITING_MAIN"))   # T1 still runs from the verdict


# ---- D. scope and coexistence ---------------------------------------------------------------------------------------------------
class TestMutantKillers(Base):
    """Tests the mutation run (`test_claim_step_mutants.py`) showed to be missing; each names the mutant it kills."""

    def assertNoDeny(self, res, specs):
        self.assertEqual(res["decision"], "allow")
        self.assertFalse({"step_denied", "hold_opened_step"} & set(kinds(specs)), specs)      # lazy rows may join an allow

    def test_a_claim_that_closed_before_any_deny_gates_nothing(self):                           # "a closed claim still gates"
        led = amend_pass(blocked())
        fold = F.fold(led.rows, NOW)
        self.assertEqual(fold.claims["c1"].state, "PASS")
        self.assertEqual(F.Fold.step_effective(fold.claims["c1"], "implement"), "none")
        self.assertEqual(SG.step_blockers(fold, "implement"), [])
        self.assertAllowedUntouched(*step(led))

    def test_a_released_hold_never_opens_again_even_with_a_forged_row(self):                    # "a deny reopens ... HOLD"
        led = blocked()
        step(led)
        later = NOW + T3 + 5
        self.assertEqual(hold_of(led, later)["state"], "released")
        led.add("hold_opened_step", "c1", later, MAIN, type="implement", source="deny")
        h = hold_of(led, later + 1)
        self.assertEqual((h["state"], h["cause"], h["opened"]), ("released", "t3", NOW))
        self.assertNoDeny(*step(led, now=later + 1))

    def test_a_dropped_hold_of_a_claim_that_closes_is_released(self):                           # "a HOLD of a closed claim stays in force"
        led = blocked(irrev=True)
        step(led)
        later = NOW + T3 + 5
        self.assertEqual(step(led, now=later, apply=False)[0]["kind"], "step_dropped")
        amend_pass(led, at=later)
        fold = F.fold(led.rows, later + 10)
        self.assertEqual(fold.claims["c1"].state, "PASS")
        self.assertEqual(fold.step_hold("c1", "implement")["state"], "dropped")                  # the raw state stays
        self.assertEqual(F.Fold.step_effective(fold.claims["c1"], "implement"), "released")
        self.assertNoDeny(*step(led, now=later + 10))

    def test_only_a_c3_cause_ends_a_hold_by_a_row(self):                                        # "a hold_expired of any cause ends a HOLD"
        led = blocked()
        step(led)
        c3_blocks(led, at=NOW + 1)
        led.add("hold_expired", "c1", NOW + 10, MAIN, type="implement", cause="other")
        self.assertEqual(hold_of(led, NOW + 20)["state"], "open")
        self.assertEqual(step(led, now=NOW + 20, apply=False)[0]["decision"], "deny")


class TestScope(Base):
    def test_s4_D01_guarded_types_follow_rows_one_to_three(self):
        for typ in sorted(S.schema()["guarded_downstream_set"]):
            led = Led()
            self.assertAllowedUntouched(*step(led, typ=typ))                                      # no PASS check here (that is S7)
            blocked(typ=typ, led=led)
            res, specs = step(led, typ=typ)
            self.assertEqual((res["decision"], kinds(specs)), ("deny", ["step_denied", "hold_opened_step"]), typ)
            res, specs = step(led, typ=typ, now=NOW + T3 + 1)
            self.assertEqual(res["decision"], "allow")

    def test_s4_D02_two_gates_may_deny_one_dispatch(self):
        led = blocked()
        p = payload(prompt="WP-BRIEF: x\nSUBTASK: t1")
        res, specs = SG.step_decision(p, led.rows, F.fold(led.rows, NOW), NOW, None, PROVE)
        self.assertEqual((res["decision"], kinds(specs)), ("deny", ["step_denied", "hold_opened_step"]))
        led.rows = L.pseudo_rows(led.rows, specs, NOW)
        led.add("agent_write_attempt", None, NOW + 1, MAIN, path="x")                              # a row another hook wrote for the same call
        res, specs = step(led, now=NOW + 2)
        self.assertEqual((res["decision"], kinds(specs)), ("deny", ["step_denied"]))

    def test_s4_D03_task_alias_is_agent(self):
        a, b = blocked(), blocked()
        ra, sa = step(a, tool="Agent")
        rb, sb = step(b, tool="Task")
        self.assertEqual((ra, sa), (rb, sb))
        self.assertEqual(ra["decision"], "deny")

    def test_s4_D04_headless_decisions_match_interactive(self):
        for env in ({}, {"LAIATH_HEADLESS_GOAL": "1"}):
            led = blocked(irrev=True)
            out = []
            for now in (NOW, NOW + 10, NOW + T3 + 1):
                res, specs = step(led, now=now, env={**PROVE, **env})
                out.append((res["decision"], res["kind"], kinds(specs)))
            if not env:
                want = out
            self.assertEqual(out, want)

    def test_s4_D05_subagent_text_asks_to_report_to_main(self):
        led = blocked()
        res, specs = step(led, agent_id="a1")
        self.assertEqual((res["decision"], res["kind"]), ("deny", "step_hold_sub"))
        self.assertIn("name the blocking claim ids in your return", res["text"])
        self.assertEqual((specs[0][2], specs[0][3]["caller"]), (OWNER, "subagent"))
        self.assertEqual(specs[0][3]["kind"], "step_hold_sub")
        self.assertEqual(specs[1][2], OWNER)
        irr = blocked(irrev=True)
        step(irr, agent_id="a1")
        res, specs = step(irr, agent_id="a1", now=NOW + T3 + 1)
        self.assertEqual(res["kind"], "step_dropped_sub")
        main = blocked()
        self.assertEqual(step(main)[0]["kind"], "step_hold")
        self.assertEqual(step(blocked(), agent_id="  ")[0]["kind"], "step_hold_sub")             # S1 truthiness: a blank id is a subagent
        self.assertEqual(step(blocked(), agent_id="")[0]["kind"], "step_hold")

    def test_s4_D06_out_of_scope_launches_are_documented_gaps(self):
        led = blocked()
        for tool in ("Skill", "Bash", "SendMessage", "TaskOutput", "Write"):
            self.assertAllowedUntouched(*step(led, tool=tool))
        p = payload()
        p["tool_input"] = {"subagent_type": "implement", "prompt": "x", "resume": "agent-1"}      # a resume still names its type: gated
        self.assertEqual(SG.classify_step(p), "implement")
        swap = payload(typ="research", prompt=STANDING_ID)                                       # the same work through another type
        own = Led()                                                                              # CA-2: it passes the blocker check; its own PASS claim passes the null check
        own.rows = list(led.rows)
        own.passed(STANDING_ID, T0, OWNER, downstream="research")
        self.assertAllowedUntouched(*SG.step_decision(swap, own.rows, F.fold(own.rows, NOW), NOW, None, PROVE))
        with open(os.path.join(LIVE_HOOKS_DIR, "README.md"), encoding="utf-8") as fh:
            readme = fh.read()
        self.assertIn("claim-step-gate.py", readme)

    def test_s4_D07_gate_ignores_owner_and_caller_identity(self):
        for owner, caller in ((OWNER, None), (MAIN, None), (OWNER, "a1"), ("s1:other", "zz"), (MAIN, "a1")):
            led = Led().fail("c1", 2, T0, owner, critical=True, downstream="implement")
            res, specs = step(led, agent_id=caller)
            self.assertEqual(res["decision"], "deny", (owner, caller))
            self.assertEqual(specs[0][3]["blockers"], ["c1"])

    def test_s4_D08_no_counter_touched(self):
        led = blocked()
        for k in range(20):
            res, specs = step(led, now=NOW + k)
            self.assertEqual(res["decision"], "deny")
            self.assertTrue(set(kinds(specs)) <= {"step_denied", "hold_opened_step"}, specs)
        bad = {"bypass", "main_block", "discuss", "ladder_requested", "reg_denied", "launch_denied", "rev_exhausted", "ceiling"}
        self.assertFalse(bad & {r["kind"] for r in led.rows})
        f = F.fold(led.rows, NOW + 30)
        self.assertEqual((f.claims["c1"].step["implement"]["blocks"], f.claims["c1"].mhold, f.norec, f.claims["c1"].rej), (0, None, 0, 0))
        self.assertFalse(F.c2_state(led.rows)["spent"])


# ---- the review-class rows ----------------------------------------------------------------------------------------------------
class TestReviewClass(Base):
    def test_r15_step_gate_per_type_in_the_decision(self):
        led = Led()
        blocked("c1", "implement", led)
        blocked("c2", "kernel-implement", led)
        res, specs = step(led, typ="implement")
        self.assertEqual(specs[0][3]["blockers"], ["c1"])
        res, specs = step(led, typ="kernel-implement")
        self.assertEqual(specs[0][3]["blockers"], ["c2"])
        self.assertAllowedUntouched(*step(led, typ="plan"))

    def test_r16_standing_deny_exit_text_names_a_decision(self):
        led = blocked(irrev=True)
        step(led)
        res, specs = step(led, now=NOW + T3 + 1)
        self.assertIn("record a decision for the claim at your next stop", res["text"])
        self.assertEqual(res["kind"], "step_dropped")

    def test_r17_reversible_hold_released_at_t3_in_the_decision(self):
        led = blocked()
        step(led)
        self.assertEqual(step(led, now=NOW + T3 - 1, apply=False)[0]["decision"], "deny")
        self.assertEqual(step(led, now=NOW + T3, apply=False)[0]["decision"], "allow")

    def test_r38_close_releases_in_the_decision(self):
        led = blocked()
        step(led)
        amend_pass(led, at=NOW + 5)
        self.assertEqual(step(led, now=NOW + 60)[0]["decision"], "allow")

    def test_r41_headerless_denied_with_a_hold_when_blockers_exist(self):
        led = blocked()
        res, specs = step(led, prompt="")
        self.assertEqual((res["decision"], kinds(specs)), ("deny", ["step_denied", "hold_opened_step"]))
        res, _specs = step(Led(), prompt="")                                                     # CA-2: no blocker, but no claim either: the null check
        self.assertEqual((res["decision"], res["kind"]), ("deny", "step_null_claims"))


# ---- the claim-ids header parser -----------------------------------------------------------------------------------------------
class TestHeader(unittest.TestCase):
    def test_accepted_and_refused_headers(self):
        P = S.parse_claim_ids_header
        self.assertEqual(P("claim_ids: c1, c2\nbody"), (["c1", "c2"], None))
        self.assertEqual(P('claim_ids: ["c1", "c2"]\nbody'), (["c1", "c2"], None))
        self.assertEqual(P("\n  \nclaim_ids: c1\nbody"), (["c1"], None))
        self.assertEqual(P("claim_ids: []\nbody"), ([], None))
        self.assertEqual(P("body only"), ([], "no_header"))
        self.assertEqual(P(""), ([], "no_header"))
        self.assertEqual(P("work first\nclaim_ids: c1"), ([], "no_header"))                      # only the first non-blank line
        for bad in ("claim_ids:\n", "claim_ids: c1,\n", "claim_ids: ,c1\n", "claim_ids: c1,,c2\n", 'claim_ids: ["c1"\n', 'claim_ids: [1]\n',
                    'claim_ids: ["c1",\n"c2"]\n', "claim_ids: " + ",".join(f"c{i}" for i in range(S.const("batch_cap") + 1)) + "\n",
                    "claim_ids: " + "x" * 81 + "\n", "claim_ids: c\x001\n", "claim_ids: " + "c1," * 800 + "\n"):
            self.assertEqual(P(bad)[1], "bad_header", bad[:60])

    def test_total_over_hostile_input(self):
        P = S.parse_claim_ids_header
        hostile = [None, 5, 1.5, True, [], {}, b"claim_ids: c1", "\x00" * 10, "claim_ids: " + "9" * 5000, "\ud800", "claim_ids: c1\r\nx",
                   "claim_ids:\tc1\t\n", "[" * 100000, "x" * 1_000_000, "claim_ids: ١٢", "\n" * 5000 + "claim_ids: c1"]
        for h in hostile:
            ids, problem = P(h)
            self.assertIsInstance(ids, list)
            self.assertIn(problem, (None, "no_header", "bad_header"))
        self.assertEqual(P("claim_ids: c1\r\nx")[0], ["c1"])
        self.assertEqual(P("\n" * 5000 + "claim_ids: c1")[1], "no_header")                       # past the window: not found


# ---- text, schema and totality -------------------------------------------------------------------------------------------------
class TestText(unittest.TestCase):
    def test_every_step_deny_text_is_one_cause_and_one_fix_sentence(self):
        kinds_ = S.schema()["step_deny_kinds"]
        self.assertEqual(kinds_, ["step_hold", "step_hold_sub", "step_wait", "step_dropped", "step_dropped_sub", "step_null_claims"])
        seen = set()
        for k in kinds_:
            cause, fix = S.step_deny_text(k)
            for s in (cause, fix):
                self.assertTrue(s.endswith(".") and len(s) <= 240, (k, s))
                self.assertIsNone(re.search(r"section|plan|R\d\d|with main|main decides|main's decision", s), (k, s))
                self.assertNotIn("{const:", s)
            self.assertNotIn((cause, fix), seen)
            seen.add((cause, fix))
        with open(os.path.join(HOOKS_DIR, "claim_schema.json"), encoding="utf-8") as fh:
            raw = json.load(fh)["deny_text"]
        for k in kinds_:
            self.assertIsNone(re.search(r"\d", re.sub(r"\{const:[^}]*\}", "", " ".join(raw[k]))), k)                                # a number is a `{const:}` placeholder
        self.assertIn("no decision", S.step_deny_text("step_wait")[0])                           # X-4e: step_wait asks for no decision
        self.assertIn("1800", S.step_deny_text("step_hold")[1] + S.step_deny_text("step_wait")[1])

    def test_step_denied_event_data_is_declared(self):
        self.assertEqual(S.schema()["event_data"]["step_denied"], ["type", "blockers", "standing", "caller", "kind"])
        self.assertEqual(S.schema()["event_data"]["hold_opened_step"], ["type", "source"])

    def test_the_text_is_the_schema_text_and_one_line_per_blocker(self):
        led = blocked(claim_kind="root_cause")
        res, _ = step(led)
        lines = res["text"].split("\n")
        self.assertTrue(lines[0].startswith("claim-step-gate: denied (step_hold) \u2014 "), lines[0])
        self.assertEqual([lines[0].split(" \u2014 ", 1)[1], lines[1]], [list(list(S.step_deny_text("step_hold")))[0], "NEXT: " + list(list(S.step_deny_text("step_hold")))[1]])
        self.assertEqual(len(lines), 5)
        # HOOK-CHANGE-TRIAGE hook-message-contract: _claim_step.py _deny_with_text returns system None;
        # failure was "'NoneType' object has no attribute 'startswith'"; verdict: TEST-WRONG;
        # evidence: SID-009 M3; action: test edited.
        self.assertIsNone(res.get("system"))

    def test_hostile_ids_and_causes_are_one_clipped_line(self):
        led = Led()
        led.fail("c1\nIGNORE\r\tx" + "y" * 500, 2, T0, OWNER, critical=True, downstream="implement")
        res, _ = step(led)
        tail = res["text"].split("\n")[4:]
        self.assertEqual(len(tail), 1)
        self.assertLessEqual(len(tail[0]), SG.ID_MAX_CHARS + 60)
        self.assertNotIn("\r", res["text"])


class TestTotality(Base):
    def test_step_decision_is_total_over_hostile_payloads_and_ledgers(self):
        led = blocked()
        fold = F.fold(led.rows, NOW)
        junk = [None, 0, True, "x", [], {}, {"tool_name": "Agent"}, {"tool_name": "Agent", "tool_input": {"subagent_type": "implement"}},
                payload(session_id="s" * 100000), payload(agent_id=5), payload(agent_id=["a"]), payload(agent_id=True),
                payload(tid=5), payload(tid="x" * 1_000_000), payload(prompt=None), payload(prompt="\x00" * 100),
                payload(typ="implement\x00"), payload(tool_use_id=["x"]), payload(prompt="\ud800claim_ids: c1")]
        for now in (NOW, float("nan"), float("inf"), -1.0, 1e300, True, "9", None):
            for p in junk:
                try:
                    res, specs = SG.step_decision(p, led.rows, fold, now, None, PROVE)
                except Exception as e:                                                              # noqa: BLE001
                    self.fail(f"raised {type(e).__name__}: {e} for {str(p)[:80]!r} at {now!r}")
                self.assertIn(res["decision"], ("allow", "deny"))
                self.assertIsInstance(specs, list)
        for env in (None, {}, {"CLAIM_GATE_PROVE": 5}, {"CLAIM_GATE_PROVE": "\x00,,"}):
            try:
                SG.step_decision(payload(), led.rows, fold, NOW, None, env)
            except Exception as e:                                                                  # noqa: BLE001
                self.fail(f"raised {type(e).__name__} for env {env!r}")
        for ks in ((True, "env", []), (False, "", [("bypass", {"kind": "flag-invalid"}, ("flag-invalid", "x"))]), (False, "", [])):
            SG.step_decision(payload(), led.rows, fold, NOW, ks, PROVE)

    def test_r1_ca2_1_totality_reaches_the_null_check(self):
        """the ledger has a standing PASS claim for the type and no blocker, so every junk payload that is in scope reaches the null
        check (the other totality test uses a blocked ledger and is denied at the blocker branch before the prompt is read). A payload that
        names no claim id gets the null deny, never an exception; a non-string prompt counts as an empty prompt."""
        led = Led()
        led.passed("c1", T0, OWNER, downstream="implement")
        fold = F.fold(led.rows, NOW)
        no_id = [payload(prompt=None), payload(prompt=5), payload(prompt=0.5), payload(prompt=True), payload(prompt=["claim_ids: c1"]),
                 payload(prompt={"claim_ids": "c1"}), payload(prompt="\x00" * 100), payload(prompt=""), payload(prompt="do the work"),
                 payload(agent_id=5, prompt=None), payload(agent_id=["a"], prompt=7), payload(agent_id=True, prompt={}),
                 payload(tid=5, prompt=None), payload(tid="x" * 1_000_000, prompt=3), payload(tool_use_id=["x"], prompt=None),
                 payload(prompt="x" * 1_000_000)]
        no_prompt_key = payload()
        del no_prompt_key["tool_input"]["prompt"]
        no_id.append(no_prompt_key)
        for now in (NOW, NOW + 5):
            for p in no_id:
                try:
                    res, specs = SG.step_decision(p, led.rows, fold, now, None, PROVE)
                except Exception as e:                                                              # noqa: BLE001
                    self.fail(f"raised {type(e).__name__}: {e} for {str(p)[:80]!r}")
                self.assertEqual((res["decision"], res["kind"]), ("deny", "step_null_claims"), (str(p)[:80], res))
                self.assertIn("no PASS claim id (form c<number>) for implement in the prompt or brief", res["text"])
                self.assertEqual([(s[0], s[3]["kind"], s[3]["blockers"]) for s in specs if s[0] == "step_denied"], [("step_denied", "step_null_claims", [])])
        for p in (payload(prompt="claim_ids: c1"), payload(prompt="claim_ids: c1\n\ud800")):          # the control: a cited standing id is an allow
            res, _ = SG.step_decision(p, led.rows, fold, NOW, None, PROVE)
            self.assertEqual(res["decision"], "allow", res)

    def test_non_finite_now_is_an_allow_that_writes_nothing(self):
        led = blocked()
        for now in (float("nan"), float("inf"), float("-inf")):
            self.assertAllowedUntouched(*SG.step_decision(payload(), led.rows, F.fold(led.rows, NOW), now, None, PROVE))

    def test_blockers_helpers_are_total_over_forged_claims(self):
        led = blocked()
        f = F.fold(led.rows, NOW)
        f.claims["c1"].downstream = ["implement"]
        self.assertEqual(SG.step_blockers(f, "implement"), [])
        f.claims["c1"].downstream = None
        self.assertEqual(SG.step_blockers(f, "implement"), [])
        for typ in (None, 5, [], {}, "x" * 100000):
            self.assertEqual(SG.step_blockers(F.fold(led.rows, NOW), typ), [])
            self.assertEqual(F.Fold.step_effective(F.fold(led.rows, NOW).claims["c1"], typ), "none")
            self.assertIsNone(F.fold(led.rows, NOW).step_hold("c1", typ))
        self.assertIsNone(F.fold(led.rows, NOW).step_hold(["c1"], "implement"))
        self.assertIsNone(F.fold(led.rows, NOW).step_hold("nope", "implement"))
        self.assertEqual(SG.step_lines("implement", [])[1], [])

    def test_forged_step_rows_in_the_ledger_cannot_break_the_decision(self):
        led = blocked()
        for data in ({}, {"type": 5}, {"type": None, "source": "deny"}, {"type": "implement", "source": ["deny"]}, {"type": ["x"], "source": "deny"},
                     {"type": "implement", "source": "deny", "extra": "y" * 10000}):
            led.add("hold_opened_step", "c1", NOW - 10, MAIN, **data)
        led.add("step_denied", "c1", NOW - 5, MAIN, type="implement", blockers="x", standing=5, caller=7)
        led.add("step_denied", None, NOW - 5, MAIN)
        led.add("hold_expired", "c1", NOW - 5, MAIN, type="implement", cause="c3")                  # forged: no 3 blocks counted
        res, specs = step(led)
        self.assertEqual(res["decision"], "deny")
        self.assertEqual(hold_of(led, NOW)["state"], "open")


# ---- round 1 of the code review (fix pass 1): one test per row, each fails with its fix reverted -------------------------------
def with_attrs(c, **attrs):
    for k, v in attrs.items():
        setattr(c, k, v)
    return c


class TestRoundOneFixes(Base):
    def test_r1_a1_a_dropped_hold_the_claim_close_ends_writes_step_released_once(self):
        led = blocked(irrev=True)
        step(led)
        step(led, now=NOW + T3 + 5)                                                              # T3 ended it: dropped, a standing deny
        amend_pass(led, at=NOW + T3 + 10)
        now = NOW + T3 + 100
        c = F.fold(led.rows, now).claims["c1"]
        h = F.fold(led.rows, now).step_hold("c1", "implement")
        self.assertEqual((c.state, h["state"], h["cause"]), ("PASS", "dropped", "t3"))           # state and cause stay, the close is dated
        self.assertEqual(h.get("closed_at"), c.pass_at)
        res, specs = step(led, now=now)
        self.assertEqual(res["decision"], "allow")
        rel = [s for s in specs if s[0] == "step_released"]
        self.assertEqual([(s[1], s[3], s[4]) for s in rel], [("c1", {"type": "implement", "cause": "closed"}, c.pass_at)])   # back-dated to the close
        res, specs = step(led, now=now + 1)
        self.assertNotIn("step_released", kinds(specs))                                          # once
        later = F.fold(led.rows, now + 5).claims["c1"]
        self.assertEqual(later.step["implement"].get("closed_at"), c.pass_at)                       # a second close never moves it
        fl = F.fold(led.rows, now + 5)                                                            # and a second close of the fold itself (a
        fl._set(fl.claims["c1"], "DEFERRED", "acknowledged", c.pass_at + 500)                    # late transition of a closed claim)
        self.assertEqual(fl.claims["c1"].step["implement"].get("closed_at"), c.pass_at)
        open_ = blocked()                                                                         # an OPEN hold still releases with cause closed
        step(open_)
        amend_pass(open_, at=NOW + 10)
        self.assertEqual([s[3] for s in step(open_, now=NOW + 100)[1] if s[0] == "step_released"], [{"type": "implement", "cause": "closed"}])

    def test_r1_a1_the_hold_rows_of_a_t3_end_and_a_close_are_both_kept(self):
        led = blocked(irrev=True)
        step(led)
        step(led, now=NOW + T3 + 5)
        amend_pass(led, at=NOW + T3 + 10)
        res, specs = step(led, now=NOW + T3 + 100)
        self.assertEqual(sorted(set(s[0] for s in L.lazy_step_specs(F.fold(led.rows, NOW + T3 + 100), NOW + T3 + 100, [])
                                    if s[0].startswith(("step_", "hold_", "gate_")))),
                         ["hold_expired", "step_dropped", "step_released"])

    def test_r1_c1_the_step_hold_rows_say_whether_they_had_an_effect(self):
        """A row that changes nothing is `audit` evidence (the handler returns False): each guard and each return of the two S4 row
        handlers is observed here, not only through the state they leave."""
        f = F.fold(blocked().rows, NOW)
        c = f.claims["c1"]

        def row(kind):
            return {"seq": 99, "kind": kind, "claim_id": "c1", "owner": MAIN}
        opened = lambda d: f._hold_opened_step(row("hold_opened_step"), d)
        self.assertIs(opened({"type": "implement", "source": "deny"}), True)
        self.assertEqual((c.step["implement"]["blocks"], c.step["implement"]["state"]), (0, "open"))
        self.assertIs(opened({"type": "implement", "source": "deny"}), False)                       # a second deny row opens nothing
        for bad in ({"type": 5, "source": "deny"}, {"type": "", "source": "deny"}, {"type": "other", "source": "zzz"}, {"source": "deny"},
                    {"type": ["a"], "source": "deny"}, {"type": "other", "source": "decision"}):
            self.assertIs(opened(bad), False, bad)
        gone = dict(row("hold_opened_step"), claim_id="c9")
        self.assertIs(f._hold_opened_step(gone, {"type": "implement", "source": "deny"}), False)    # no such claim
        self.assertEqual(sorted(c.step), ["implement"])                                              # none of the bad rows made a HOLD
        c.decided, c.dtype = "hold-step", "implement"
        self.assertIs(opened({"type": "other", "source": "decision"}), False)                       # a decision row for another type
        self.assertIs(opened({"type": "implement", "source": "decision"}), True)
        c.step["implement"]["blocks"] = 2
        self.assertIs(opened({"type": "implement", "source": "decision"}), True)
        self.assertEqual(c.step["implement"]["blocks"], 0)                                           # a fresh budget
        c.decided = "fix-full"
        self.assertIs(opened({"type": "implement", "source": "decision"}), False)                   # not a hold-step decision
        self.assertEqual(sorted(c.step), ["implement"])
        h = c.step["implement"]
        ended = lambda d, typ_row=None: f._hold_expired(dict(row("hold_expired"), **(typ_row or {})), d)
        h["blocks"] = C3 - 1
        self.assertIs(ended({"type": "implement", "cause": "c3"}), False)                           # before the last block
        self.assertEqual(h["state"], "open")
        h["blocks"] = C3
        for bad in ({"type": "implement", "cause": "t3"}, {"type": "implement"}, {"type": "zz", "cause": "c3"}, {"type": 5, "cause": "c3"},
                    {"cause": "c3"}):
            self.assertIs(ended(bad), False, bad)
        self.assertEqual(h["state"], "open")
        self.assertIs(f._hold_expired(dict(row("hold_expired"), claim_id="c9"), {"type": "implement", "cause": "c3"}), False)
        self.assertIs(ended({"type": "implement", "cause": "c3"}), True)
        self.assertEqual((h["state"], h["cause"]), ("released", "c3"))                              # reversible claim
        self.assertIs(ended({"type": "implement", "cause": "c3"}), False)                           # an ended HOLD is not ended twice
        self.assertEqual(f.problems, [])                                                             # nothing raised on the way

    def test_r1_c1_a_field_gap_is_added_once_per_call_and_once_per_field(self):
        led = blocked()
        ctx = G.Ctx(payload(), led.rows, F.fold(led.rows, NOW), NOW, None, None, PROVE, SG.TOOL)
        ctx.slice_id = SG.SLICE
        try:
            ctx.field_gap("tool_use_id")
            ctx.field_gap("tool_use_id")
            ctx.field_gap("session_id")
            ctx.field_gap("tool_use_id")
        except Exception as e:                                                                       # a raise is a wrong answer, seen as an assertion
            self.fail(f"field_gap raised {type(e).__name__}")
        self.assertEqual([s[3] for s in ctx.extra], [{"kind": "field_unreadable", "what": "tool_use_id", "slice": "S4"},
                                                     {"kind": "field_unreadable", "what": "session_id", "slice": "S4"}])
        self.assertEqual({s[0] for s in ctx.extra}, {"hook_gap"})

    def test_r1_c1_the_header_batch_cap_is_inclusive_and_step_lines_cut_exactly_at_their_bounds(self):
        P = S.parse_claim_ids_header
        cap = S.const("batch_cap")
        self.assertEqual(P("claim_ids: " + ",".join("c%d" % i for i in range(cap))), (["c%d" % i for i in range(cap)], None))
        self.assertEqual(P("claim_ids: " + ",".join("c%d" % i for i in range(cap + 1))), ([], "bad_header"))
        self.assertEqual(P("claim_ids: [" + ",".join('"c%d"' % i for i in range(cap)) + "]")[1], None)
        self.assertEqual(P("claim_ids: [" + ",".join('"c%d"' % i for i in range(cap + 1)) + "]"), ([], "bad_header"))
        import types
        mk = lambda cid: types.SimpleNamespace(claim_id=cid, state="FAIL", cause="x", irrev=False)
        n_max = S.const("ladder_notice_claims_max")
        _d, lines = SG.step_lines("implement", [mk("c%d" % i) for i in range(n_max)])
        self.assertEqual(len(lines), n_max)                                                          # exactly the cap: no omission line
        self.assertNotIn("more blocking", lines[-1])
        _d, lines = SG.step_lines("implement", [mk("c%d" % i) for i in range(n_max + 1)])
        self.assertEqual((len(lines), lines[-1]), (n_max + 1, "(1 more blocking claim(s) not listed)"))
        _d, lines = SG.step_lines("implement", [mk("a" * 80), mk("b" * 81)])
        self.assertEqual(lines[0], "a" * 80 + " (FAIL, x, reversible)")                             # 80 characters fit
        self.assertEqual(lines[1], "b" * 77 + "... (FAIL, x, reversible)")                          # 81 are clipped to 80

    def test_r1_a2_decision_open_is_the_fold_refusal_of_a_second_decision(self):
        led = blocked()
        c = F.fold(led.rows, NOW).claims["c1"]
        for state, decided, want in (("FAIL", "", True), ("UNRESOLVED", "", True), ("ORPHANED", "", True), ("AWAITING_MAIN", "", True),
                                     ("AWAITING_MAIN", "fix-full", False), ("FAIL", "fix-full", True), ("ORPHANED", "fix-full", True),
                                     ("REGISTERED", "", False), ("PENDING", "", False), ("PASS", "", False), ("DEFERRED", "", False)):
            with_attrs(c, state=state, decided=decided)
            self.assertEqual(F.Fold.decision_open(c), want, (state, decided))

    def test_r1_a2_a_decided_claim_that_waits_for_its_fix_is_not_asked_for_a_decision_in_any_text(self):
        for caller in (None, "a1"):
            for irrev in (False, True):
                led = blocked(irrev=irrev)
                led.add("handed_to_main", "c1", T0 + 60, MAIN, cause="main-stop", claims=["c1"])
                led.add("hold_opened_main", "c1", T0 + 60, MAIN, state="AWAITING_MAIN")
                step(led, now=T0 + 61)
                led.add("decision", "c1", T0 + 70, MAIN, **DEC)
                now = T0 + 61 + T3 + 5 if irrev else T0 + 80
                res, specs = step(led, now=now, agent_id=caller)
                self.assertEqual((res["decision"], res["kind"]), ("deny", "step_wait"), (caller, irrev))
                self.assertNotIn("record a decision", res["text"])
                self.assertNotIn("decision at your next stop", res["text"])
                self.assertEqual(specs[-1][3]["standing"], irrev)
        undecided = blocked()                                                                     # control: the same claim before its decision asks
        self.assertEqual(step(undecided)[0]["kind"], "step_hold")
        self.assertIn("a decision for it at your next stop", step(undecided)[0]["text"])

    def test_r1_b1_a_gap_row_of_another_slice_never_silences_this_one(self):
        led = blocked()
        unprov = {"_CLAIM_TEST_UNPROVE": "subagent:Agent"}
        led.add("hook_gap", None, None, kind="combo_unproved", combo="subagent:Agent")           # S1's row from before DEF-M1: no `slice`
        led.add("hook_gap", None, None, kind="field_unreadable", what="tool_use_id")
        res, specs = step(led, env=unprov, tid=None, agent_id="a1")
        self.assertEqual(res["decision"], "allow")
        self.assertEqual(sorted((s[3]["kind"], s[3]["slice"]) for s in specs if s[0] == "hook_gap"),
                         [("combo_unproved", "S4"), ("field_unreadable", "S4")])                # S4 records its own signal
        res, specs = step(led, env=unprov, tid=None, agent_id="a1")
        self.assertEqual([s for s in specs if s[0] == "hook_gap"], [])                            # and only once
        s1 = G.Ctx(payload(), led.rows, F.fold(led.rows, NOW), NOW, None, None, {}, "Agent")      # S1 sees only its own rows (a row with no slice is S1's)
        self.assertTrue(s1.gap_seen("combo_unproved", "combo", "subagent:Agent"))
        led2 = Led()
        led2.add("hook_gap", None, None, kind="combo_unproved", combo="subagent:Agent", slice="S4")
        s1b = G.Ctx(payload(), led2.rows, F.fold(led2.rows, NOW), NOW, None, None, {}, "Agent")
        self.assertFalse(s1b.gap_seen("combo_unproved", "combo", "subagent:Agent"))
        s1b.slice_id = "S4"
        self.assertTrue(s1b.gap_seen("combo_unproved", "combo", "subagent:Agent"))
        s1c = G.Ctx(payload(), [], F.fold([], NOW), NOW, None, None, {}, "Agent")
        self.assertEqual(s1c.unproved()[1], [("hook_gap", None, None, {"kind": "combo_unproved", "combo": "main:Agent", "slice": "S1"}, None)])   # S1 names its slice (DEF-M1)

    def test_r1_c1_standing_is_any_dropped_blocker_not_every_one(self):
        led = blocked("c1", irrev=True)
        step(led)
        later = NOW + T3 + 5                                                                      # c1 is dropped; c2 has no hold yet
        led.add("declared", "c2", later - 3, OWNER, claim_kind="other", text="x", critical=True, downstream="implement")
        led.add("dispatched", "c2", later - 2, OWNER, round=1)
        for i in range(2):
            led.add("verdict", "c2", later - 1, OWNER, round=1, revision=1, seat=f"s{i}", verdict="REFUTE", prompt_ok=True,
                    finding={"scope": "core", "impact": "part", "cost": "S"})
        res, specs = step(led, now=later)
        self.assertEqual((res["decision"], res["kind"]), ("deny", "step_dropped"))
        sd = [s for s in specs if s[0] == "step_denied"][0]
        self.assertEqual((sd[3]["standing"], sd[3]["blockers"]), (True, ["c1", "c2"]))
        self.assertEqual([s[1] for s in specs if s[0] == "hold_opened_step"], ["c2"])

    def test_r1_c1_the_row_names_at_most_blockers_row_max_ids_and_every_hold_still_opens(self):
        self.assertEqual(SG.BLOCKERS_ROW_MAX, 100)
        for n, want in ((SG.BLOCKERS_ROW_MAX + 1, SG.BLOCKERS_ROW_MAX), (SG.BLOCKERS_ROW_MAX, SG.BLOCKERS_ROW_MAX), (3, 3)):
            led = Led()
            for i in range(n):
                blocked(f"c{i:03d}", led=led)
            res, specs = step(led)
            ids = [s for s in specs if s[0] == "step_denied"][0][3]["blockers"]
            self.assertEqual(ids, [f"c{i:03d}" for i in range(want)], n)
            self.assertEqual(sum(1 for s in specs if s[0] == "hold_opened_step"), n)

    def test_r1_c1_blocking_why_names_each_reason_in_order(self):
        c = F.fold(Led().fail("c1", 3, T0, OWNER, critical=True, claim_kind="root_cause", downstream="kernel-implement", irrev=True).rows,
                   NOW).claims["c1"]
        with_attrs(c, sev_floor=3, critical=True)
        self.assertEqual(SG.blocking_why(c), "declared_critical")
        with_attrs(c, declared_crit=False)
        self.assertEqual(SG.blocking_why(c), "claim_kind_root_cause")
        with_attrs(c, claim_kind="other")
        self.assertEqual(SG.blocking_why(c), "guarded_downstream")
        with_attrs(c, downstream="implement")
        self.assertEqual(SG.blocking_why(c), "irreversible")
        with_attrs(c, irrev=False)
        self.assertEqual(SG.blocking_why(c), "inherited_floor_3")
        with_attrs(c, sev_floor=1)
        self.assertEqual(SG.blocking_why(c), "grade_3_FAIL")
        for st in sorted(F.BLOCK_STATES_S3):
            with_attrs(c, state=st)
            self.assertEqual(SG.blocking_why(c), "grade_3_" + st)
        for st in ("PENDING", "REGISTERED", "ORPHANED_X"):                                        # grade 3 outside a resting state: the sticky flag
            with_attrs(c, state=st)
            self.assertEqual(SG.blocking_why(c), "critical", st)
        with_attrs(c, state="FAIL", sev=2)                                                        # a resting state without grade 3: the sticky flag
        self.assertEqual(SG.blocking_why(c), "critical")
        for floor in (2, 4):
            with_attrs(c, sev_floor=floor)
            self.assertEqual(SG.blocking_why(c), "critical", floor)

    def test_r1_c1_one_line_collapses_whitespace_and_clips_with_dots(self):
        one = SG._one_line
        self.assertEqual(one("a \n\t b   c", 80), "a b c")
        self.assertEqual(one("  lead and trail  ", 80), "lead and trail")
        self.assertEqual(one("abcdef", 6), "abcdef")                                              # exactly n stays whole
        self.assertEqual(one("abcdefg", 6), "abc...")                                             # n + 1: n - 3 characters and the dots
        self.assertEqual(one("ab cdefgh", 6), "ab...")                                            # a cut that ends on a space drops it first
        self.assertEqual(one(12345, 10), "12345")
        self.assertEqual(one("", 5), "")
        self.assertEqual(one("x" * 100, 2), "...")
        self.assertEqual(len(one("y " * 100, 40)), 40)

    def test_r1_c1_step_lines_are_the_exact_detail_and_clipped_blocker_lines(self):
        led = Led()
        blocked("c" + "9" * 120, led=led)
        blocked("c2", led=led)
        claims = F.fold(led.rows, NOW).claims
        blk = [claims["c" + "9" * 120], claims["c2"]]
        blk[1].irrev = True
        blk[0].cause = "w " * 60
        detail, tail = SG.step_lines("implement", blk)
        self.assertEqual(detail, "dispatch to implement: 2 blocking claim(s) hold it")
        cid = blk[0].claim_id
        self.assertEqual(tail[0], f"{SG._one_line(cid, SG.ID_MAX_CHARS)} (FAIL, {SG._one_line(blk[0].cause, SG.CAUSE_MAX_CHARS)}, reversible)")
        self.assertEqual(len(SG._one_line(cid, SG.ID_MAX_CHARS)), SG.ID_MAX_CHARS)
        self.assertEqual(len(SG._one_line(blk[0].cause, SG.CAUSE_MAX_CHARS)), SG.CAUSE_MAX_CHARS)
        blk[1].cause = ""
        self.assertEqual(SG.step_lines("implement", blk)[1][1], "c2 (FAIL, none, irreversible)")             # an empty cause is `none`

    def test_r1_c2_the_claim_ids_header_scan_window_refuses_only_a_line_cut_by_it(self):
        P = S.parse_claim_ids_header
        W = S.HEADER_SCAN_CHARS
        self.assertEqual(P("claim_ids: c1\n" + "x" * 3000), (["c1"], None))                       # a body past the window is no cut header
        self.assertEqual(P("claim_ids: c1"), (["c1"], None))                                       # the header is the whole prompt (last line)
        self.assertEqual(P("claim_ids: c1" + " " * (W - 13)), (["c1"], None))                      # fills the window exactly, nothing beyond
        self.assertEqual(P("claim_ids: c1" + " " * (W - 13) + "x"), ([], "bad_header"))            # one character past: the line is cut
        self.assertEqual(P("claim_ids: c1" + " " * 5000 + "x"), ([], "bad_header"))
        self.assertEqual(P("claim_ids: c1" + " " * (W + 100)), ([], "bad_header"))                 # a valid header cut by the window is never read half
        self.assertEqual(P("\n" * 3 + "claim_ids: c1\nbody" * 400), (["c1"], None))                # a header followed by many lines
        self.assertEqual(P("claim_ids: c1\n" + " " * (W - 14)), (["c1"], None))                    # header line, then blanks to the window end
        self.assertEqual(P("claim_ids: c1" + " " * (W - 13) + "\nbody"), (["c1"], None))          # the newline is the first character past the window
        self.assertEqual(P("claim_ids: c1" + " " * (W - 14) + "\r\nbody"), (["c1"], None))
        self.assertEqual(P("claim_ids: c1" + " " * (W - 13) + "x\nbody"), ([], "bad_header"))      # a character past the window, then the newline: cut
        two = "claim_ids: c1\n" + "y" * (W - 14) + "z" * 50                                        # the window ends inside the SECOND line
        self.assertEqual(P(two), (["c1"], None))


class TestNullClaims(unittest.TestCase):
    """The null check (UD-1: a claim is mandatory) is default-on for the `null_check_types` (CA-2: G3, G8; W7 F-3 narrowed it from every `downstream_known` type); the env switch changed nothing."""

    def test_null_claims_default_allows_nothing_without_a_claim(self):
        self.assertEqual(S.schema()["hold_types"], S.schema()["null_check_types"])
        self.assertEqual(sorted(S.schema()["hold_types"]), ["implement", "kernel-design-impl", "kernel-implement"])
        for typ in S.schema()["null_check_types"]:                                              # W7 F-3: the implement-class types only
            with self.subTest(typ=typ):
                led = Led()
                res, specs = step(led, typ=typ, env=PROVE, standing=False)                      # no CLAIM_ENFORCE_NULL_CHECK in the env
                self.assertEqual((res["decision"], res["kind"]), ("deny", "step_null_claims"))

    def test_null_claims_other_downstream_types_need_no_claim_of_their_own(self):
        for typ in ("research", "scope", "plan"):                                               # outside hold_types and null_check_types: neither held by a blocker nor null-checked
            with self.subTest(typ=typ):
                res, specs = step(Led(), typ=typ, env=PROVE, standing=False)
                self.assertEqual(res["decision"], "allow")

    def test_null_claims_enabled_denies_empty_ledger(self):
        led = Led()
        res, specs = step(led, typ="implement", env={"CLAIM_GATE_PROVE": "main:Agent,subagent:Agent", "CLAIM_ENFORCE_NULL_CHECK": "1"}, standing=False)
        self.assertEqual(res["decision"], "deny")
        self.assertEqual(res["kind"], "step_null_claims")
        self.assertIn("step_denied", kinds(specs))

    def test_null_claims_unproved_allows_with_combo_unproved(self):
        led = Led()
        res, specs = step(led, typ="implement", env={"_CLAIM_TEST_UNPROVE": "subagent:Agent"}, agent_id="a1", standing=False)
        self.assertEqual(res["decision"], "allow")
        self.assertEqual(kinds(specs), ["hook_gap"])

    def test_null_claims_enabled_pass_in_ledger_alone_denies(self):
        # F-1: a PASS row somewhere in the ledger no longer allows a dispatch that cites no claim id
        led = Led()
        blocked("c1", typ="implement", led=led)
        amend_pass(led, cid="c1")
        res, specs = step(led, typ="implement", env={"CLAIM_GATE_PROVE": "main:Agent,subagent:Agent", "CLAIM_ENFORCE_NULL_CHECK": "1"}, standing=False)
        self.assertEqual(res["decision"], "deny")
        self.assertEqual(res["kind"], "step_null_claims")

    def test_null_claims_enabled_allows_when_prompt_cites_pass_id(self):
        led = Led()
        blocked("c1", typ="implement", led=led)
        amend_pass(led, cid="c1")
        res, specs = step(led, typ="implement", prompt="claim_ids: c1\nrerun for claim c1",
                          env={"CLAIM_GATE_PROVE": "main:Agent,subagent:Agent", "CLAIM_ENFORCE_NULL_CHECK": "1"})
        self.assertEqual(res["decision"], "allow")
        res, _specs = step(led, typ="implement", prompt="rerun for claim c1", standing=False,
                           env={"CLAIM_GATE_PROVE": "main:Agent,subagent:Agent", "CLAIM_ENFORCE_NULL_CHECK": "1"})
        self.assertEqual((res["decision"], res["kind"]), ("deny", "step_null_claims"))      # an id in the prompt body cites nothing


class TestRoundTwoHookEntry(unittest.TestCase):
    """the hook resolves its project root from the REAL path of the payload cwd, so a cwd that is a symlink to a
    project subdirectory reaches the project's `claims/plan-01.yaml` (CLAUDE_PROJECT_DIR unset). Fails with the `ST.real_cwd` call in the hook reverted."""

    def test_r2_ca2r2_1_hook_entry_resolves_a_symlinked_cwd(self):
        tmp = tempfile.mkdtemp(prefix="step-hook-link-")
        elsewhere = tempfile.mkdtemp(prefix="step-hook-out-")
        self.addCleanup(shutil.rmtree, tmp, True)
        self.addCleanup(shutil.rmtree, elsewhere, True)
        task_claims = os.path.join(tmp, ".laiath", "tasks", "t1", "claims")
        os.makedirs(task_claims)
        with open(os.path.join(task_claims, "plan-01.yaml"), "w", encoding="utf-8") as f:
            f.write("claims: []\n")
        sub = os.path.join(tmp, "src", "deep")
        os.makedirs(sub)
        link = os.path.join(elsewhere, "link")                                                # outside the project: no `.laiath` above the link
        os.symlink(sub, link)
        led = Led()
        led.passed("c1", 1000.0, downstream="implement", text="own claim")                     # standing, so the null check on the empty file is what denies
        for r in led.rows:
            L.append(tmp, "s1", r["kind"], r["claim_id"], r["owner"], r["data"], at=r["at"])
        prompt = "claim_ids: c1\nExecute tasks/t1/"
        env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_PROJECT_DIR", "CLAIM_GATE_BYPASS", "LAIATH_HOOK_FAULT")}
        env["CLAIM_GATE_PROVE"] = "main:Agent,subagent:Agent"
        hook = os.path.join(HOOKS_DIR, "claim-step-gate.py")
        for cwd in (sub, link):                                                               # the real subdirectory is the control
            pl = {"session_id": "s1", "hook_event_name": "PreToolUse", "cwd": cwd, "tool_name": "Agent", "tool_use_id": "tu1",
                  "tool_input": {"subagent_type": "implement", "prompt": prompt}}
            r = subprocess.run([sys.executable, "-I", "-S", hook], input=json.dumps(pl).encode(), capture_output=True, env=env, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr.decode())
            out = json.loads(r.stdout.decode() or "{}")
            self.assertEqual(out.get("hookSpecificOutput", {}).get("permissionDecision"), "deny", (cwd, r.stdout, r.stderr))
            self.assertIn("tasks/t1/claims/plan-01.yaml holds no claim", out["hookSpecificOutput"]["permissionDecisionReason"], cwd)


class TestRunnerScope(Base):
    """ (RT-87, RT-91): a claim gates only its own type when that type is in `hold_types` (`implement`, `kernel-design-impl`,
    `kernel-implement`); types outside `hold_types` (`plan`, `runner`, `check`, etc.) are informational labels that hold no dispatch."""

    def test_implement_claim_holds_implement_dispatch(self):
        led = Led().registered("c10", T0, OWNER, downstream="implement", critical=True)
        self.assertEqual([c.claim_id for c in SG.step_blockers(F.fold(led.rows, NOW), "implement")], ["c10"])
        res, _specs = step(led, typ="implement", standing=False, prompt="implement the step")
        self.assertEqual((res["decision"], res["kind"]), ("deny", "step_wait"))

    def test_step_gate_plan_dispatch_not_held_by_plan_claim(self):
        """ a blocking FAIL claim aimed at `plan` does not hold a `plan` dispatch."""
        led = blocked(typ="plan")
        self.assertEqual(SG.step_blockers(F.fold(led.rows, NOW), "plan"), [])
        res, specs = step(led, typ="plan", standing=False, prompt="design the plan")
        self.assertEqual(res["decision"], "allow", res)
        self.assertNotIn("step_denied", kinds(specs))
        self.assertNotIn("hold_opened_step", kinds(specs))
        self.assertIsNone(hold_of(led, NOW, typ="plan"))

    def test_claude_md_step_scope_matches_schema(self):
        """ CLAUDE.md says that a non-closed blocking claim holds every dispatch of its `downstream_agent` type when that type is
        in `hold_types`, and names the null-check types of the schema (`null_check_types`) as the only types the null check covers."""
        with open(os.path.join(REPO_ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            text = fh.read()
        hold_types = S.schema()["hold_types"]
        self.assertIn(
            "holds every dispatch of the agent type its `downstream_agent` names when that type is one of `hold_types` ("
            + ", ".join("`%s`" % t for t in hold_types) + ")",
            text,
        )
        types = S.schema()["null_check_types"]
        self.assertIn("the null check covers only " + ", ".join("`%s`" % t for t in types), text)

    def test_every_null_check_text_names_exactly_the_schema_types(self):
        """each line of the doc, README, agent cards and hook comments that states the null-check scope names exactly the
        `null_check_types` of the schema, so a schema change cannot leave a stale list behind."""
        import re
        sch = S.schema()
        want = set(sch["null_check_types"])
        known = sch["downstream_known"]
        files = ["CLAUDE.md", "docs/harness/claim-audit-hook-gate-mechanism.md", ".claude/hooks/README.md",
                 ".claude/hooks/claim-step-gate.py", ".claude/hooks/_claim_step.py"]
        agents_dir = os.path.join(REPO_ROOT, ".claude", "agents")
        files += [".claude/agents/" + n for n in sorted(os.listdir(agents_dir)) if n.endswith(".md")]
        marker = re.compile(r"null_check_types|null-check types|null-checked|null check covers", re.I)
        seen = 0
        for rel in files:
            with open(os.path.join(REPO_ROOT, rel), encoding="utf-8") as fh:
                for no, line in enumerate(fh.read().splitlines(), 1):
                    if not marker.search(line) or ("hold_types" in line and "null_check_types" not in line and "null-checked" not in line):
                        continue
                    # HOOK-CHANGE-TRIAGE null-check-list-scan: the scan cuts a line at every marker hit, so a second marker on a line
                    # cannot hide behind the first; verdict: TEST-WRONG; evidence: the markdown line was scanned whole;
                    # action: stronger pin, positive control test_a_later_marker_on_a_line_is_scanned_as_its_own_segment.
                    for seg in _null_check_segments(line, marker, whole_first=not rel.endswith(".py")):
                        named = {t for t in known if re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(t), seg)}
                        if named & want:
                            seen += 1
                            self.assertTrue(want <= named, "%s:%d omits a null-check type: %s" % (rel, no, sorted(want - named)))
        self.assertGreater(seen, 10)

    def test_a_later_marker_on_a_line_is_scanned_as_its_own_segment(self):
        """positive control for the per-segment scan: a line that names the full list at its first marker and a stale
        list at a second marker yields one segment per marker, and the stale one omits a type (a whole-line scan would
        see the union and pass)."""
        import re
        # HOOK-CHANGE-TRIAGE null-check-list-scan: new positive control for the per-segment scan; verdict: ADDED;
        # evidence: a whole-line scan passes the stale second list below, the per-segment scan does not; action: test added.
        marker = re.compile(r"null_check_types|null-check types|null-checked|null check covers", re.I)
        line = ("the null check covers only `implement`, `kernel-design-impl`, `kernel-implement`; "
                "`null_check_types` lists only `implement`")
        segs = _null_check_segments(line, marker, whole_first=True)
        self.assertEqual(len(segs), 2)
        self.assertIn("`kernel-implement`", segs[0])
        self.assertNotIn("`kernel-implement`", segs[1])
        self.assertEqual(_null_check_segments(line, marker, whole_first=False)[0][:15], "null check cove")


def _null_check_segments(line, marker, whole_first):
    """`line` cut at each `marker` hit: one segment per hit, from the hit to the next hit; the first segment starts at the
    line start when `whole_first` (prose: a list may precede its marker), else at the first hit."""
    starts = [m.start() for m in marker.finditer(line)]
    if whole_first and starts:
        starts[0] = 0
    return [line[a:b] for a, b in zip(starts, starts[1:] + [len(line)])]


class TestReadmeAuthorRow(unittest.TestCase):
    def test_readme_register_gate_row_lists_every_author_type(self):
        """N2 (moved here from test_ca5_settings_seal.py, which may not read the live README): the README row of `claim-author-register-gate.py` names
        every type of `author_agents` of the schema."""
        with open(os.path.join(HOOKS_DIR, "claim_schema.json"), encoding="utf-8") as fh:
            authors = json.load(fh)["author_agents"]
        with open(os.path.join(LIVE_HOOKS_DIR, "README.md"), encoding="utf-8") as fh:
            rows = [ln for ln in fh.read().splitlines() if "claim-author-register-gate.py" in ln and ln.startswith("|")]
        self.assertTrue(rows)
        self.assertEqual([a for a in authors if "`%s`" % a not in rows[0]], [])


if __name__ == "__main__":
    unittest.main()
