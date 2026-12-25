#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# HOOK-CHANGE-TRIAGE hook-message-contract: _claim_author.py handback_decision and author_decision, plus subagent-live-gate.py, changed their hand-back and stop texts in this range;
# failure was "no test ran the whole hand-back chain and the stop chain together, so two hooks could each deny the same call";  verdict: BOTH;
# evidence: SID-009 M5/M6 (one sentence, one owner) and the no-claim, live-child and deny-cap branches in _claim_author.py _handback_decision/_decide; this new file counts deny texts per row; action: hooks changed and test added.
"""Cross-hook gate order of one hand-back and one stop (one test per row, named by behaviour).

The hand-back chain is the `PreToolUse` `SubagentHandback` hook list read from `.claude/settings.json` (never hardcoded): the topology gate and
the live gate run as subprocesses (`python -I -S`, one call each); the claim hand-back gate runs in-process on `_claim_author.handback_decision`
for an author type (the real hook is that decision plus a ledger lock) and as the real subprocess for a non-author type (its exemption is
before the ledger). The stop chain is the `SubagentStop` list: `subagent-live-hold.py` as a subprocess, the author hold as
`_claim_author.author_decision`. Each row asserts the combined outcome: how many deny texts reach the author (the chain is first-deny-wins and
the number of hooks that deny is counted too), and whether the stop is silent or one counted block with a short text.

Run with: python3 .claude/hooks/tests/run_tests.py --file test_stop_handback_gate_order.py
"""
from __future__ import annotations

import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "claim_audit")):
    if p not in sys.path:
        sys.path.insert(0, p)
from _hookharness import HOOKS_DIR  # noqa

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_author as A  # noqa
import _claim_schema as S  # noqa
from test_claim_author_decision import Led, OWNER, T0, ret, decide, dall  # noqa
from test_claim_handback_gate import payload as claim_payload, run as run_claim_handback  # noqa

SETTINGS = os.path.join(os.path.dirname(HOOKS_DIR), "settings.json")
SID = "sess-order"
LAUNCH_AGE_S = 5
SPAWN_BOUND = 8        # at most this many hook subprocesses per row (one per hook of the list, no loop of re-invocations)
STOP_SHORT = 800       # an M1 stop text (cause + NEXT + STOP) stays under this many characters


def iso(age_s):
    return (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=age_s)).isoformat()


def launch_rec(tid):
    return {"type": "user", "timestamp": iso(LAUNCH_AGE_S), "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "tu-" + tid,
         "content": "Command running in background with ID: %s. Output is being written to: .laiath/tmp/none-%s.out" % (tid, tid)}]}}


def notif_rec(tid):
    return {"type": "user", "timestamp": iso(0), "message": {"role": "user", "content": [
        {"type": "text", "text": "<task-notification><task-id>%s</task-id><status>completed</status></task-notification>" % tid}]}}


def _settings():
    with open(SETTINGS, encoding="utf-8") as f:
        return json.load(f)


def hook_list(event, tool=None):
    """The hook file names of `event` (for PreToolUse: of the groups whose matcher names `tool`), in settings order."""
    groups = _settings()["hooks"][event]
    names = []
    for g in groups:
        m = g.get("matcher", "")
        if tool is not None and tool not in re.split(r"\|", m):
            continue
        names += [os.path.basename(h["args"][-1]) for h in g["hooks"]]
    return names


def stop_hook_list(agent_type):
    names = []
    for g in _settings()["hooks"]["SubagentStop"]:
        if re.fullmatch(g.get("matcher", ".*"), agent_type):
            names += [os.path.basename(h["args"][-1]) for h in g["hooks"]]
    return names


class Order(unittest.TestCase):
    """A1 (depth 1, parent main) of the type `atype`; its own transcript holds the launch records."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        self.tp = os.path.join(self.root, "proj", SID + ".jsonl")
        self.sub = os.path.join(self.root, "proj", SID, "subagents")
        os.makedirs(self.sub)
        open(self.tp, "w").close()
        self.errlog = os.path.join(self.root, "hook-errors.jsonl")
        self.spawned = 0

    def agent(self, atype, recs=()):
        with open(os.path.join(self.sub, "agent-A1.meta.json"), "w") as f:
            json.dump({"agentType": atype, "spawnDepth": 1}, f)
        self.at = os.path.join(self.sub, "agent-A1.jsonl")
        with open(self.at, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        self.atype = atype

    def call(self, hook, payload):
        self.spawned += 1
        # HOOK-CHANGE-TRIAGE hook-message-contract: call() runs each registered hook once as a `python -I -S` subprocess with a scratch project dir and error log;
        # failure was "no helper bounded how many hook processes one row spawns or checked exit code 0 with empty stdout meaning allow";  verdict: TEST-WRONG;
        # evidence: this is test scaffolding of the new file only; SID-009 M4 says a passing hook prints nothing, which handback() relies on to read an empty stdout as no deny; action: test added.
        self.assertLessEqual(self.spawned, SPAWN_BOUND * 4, "spawn bound")
        env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_PROJECT_DIR", "LAIATH_HOOK_FAULT", "LAIATH_HOOK_TEST_CHECKOUT")}
        env["CLAUDE_PROJECT_DIR"] = self.root
        env["LAIATH_HOOK_ERROR_LOG"] = self.errlog
        r = subprocess.run([sys.executable, "-I", "-S", os.path.join(HOOKS_DIR, hook)], input=json.dumps(payload).encode(),
                           capture_output=True, env=env, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        out = r.stdout.decode().strip()
        return (json.loads(out) if out else None), r.stderr.decode()

    def pre_payload(self, message="done"):
        return {"session_id": SID, "cwd": self.root, "hook_event_name": "PreToolUse", "tool_name": "SubagentHandback",
                "transcript_path": self.tp, "agent_id": "A1", "agent_type": self.atype, "tool_input": {"message": message}}

    def handback(self, led=None, message=None):
        """Run the SubagentHandback hook list in settings order; returns the deny texts of every hook (all hooks run, first deny wins)."""
        names = hook_list("PreToolUse", "SubagentHandback")
        # HOOK-CHANGE-TRIAGE hook-message-contract: the SubagentHandback hook list is read from .claude/settings.json and pinned in order, not hardcoded in the rows;
        # failure was "a reordered or added hand-back hook would change which deny text reaches the author without any row noticing";  verdict: TEST-WRONG;
        # evidence: first-deny-wins order is topology gate, live gate, claim gate in .claude/settings.json PreToolUse SubagentHandback, which this equality reads; action: test added.
        self.assertEqual(names, ["agent-message-topology-gate.py", "subagent-live-gate.py", "claim-handback-gate.py"], names)
        denies = []
        for n in names:
            if n == "claim-handback-gate.py" and self.atype in S.schema()["author_agents"]:
                res, _ = run_claim_handback(led if led is not None else Led(), claim_payload(message or ret(), agent_type=self.atype))
                if res["decision"] == "deny":
                    denies.append((n, res["text"], res))
                continue
            out, _ = self.call(n, self.pre_payload(message or ret()))
            if out and out.get("hookSpecificOutput", {}).get("permissionDecision") == "deny":
                denies.append((n, out["hookSpecificOutput"]["permissionDecisionReason"], out))
        return denies

    def live_stop_silent(self):
        """`subagent-live-hold.py` (the `.*` SubagentStop hook): stdout and stderr both empty."""
        self.assertIn("subagent-live-hold.py", stop_hook_list(self.atype))
        out, err = self.call("subagent-live-hold.py", {"session_id": SID, "cwd": self.root, "hook_event_name": "SubagentStop",
                                                       "agent_id": "A1", "agent_type": self.atype, "agent_transcript_path": self.at})
        self.assertIsNone(out)
        self.assertEqual(err.strip(), "")

    def assertShortBlock(self, res, kind):
        self.assertEqual((res["decision"], res["kind"]), ("block", kind), res)
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG: author_decision returns the block text under "reason" (the hand-back gate uses "text"); hook unchanged.
        self.assertEqual(res["reason"].count("NEXT:"), 1, res["reason"])
        self.assertLess(len(res["reason"]), STOP_SHORT, res["reason"])

    # author, live shell -----------------------------------------------------------------------------------------------------------------
    def test_t1_live_child_one_deny_text_and_silent_stop(self):
        """Author, live shell: the stop is silent; the hand-back gets ONE deny, from the live gate, though the claim gate allows a `waiting` return."""
        self.agent("debug", [launch_rec("bsh1")])
        led = Led().pending("c1").add("child_launched", None, T0 + 5, OWNER, tool="Agent", child_type="implement", tool_use_id="t1")
        denies = self.handback(led, ret(state="waiting", artifact=""))
        self.assertEqual([d[0] for d in denies], ["subagent-live-gate.py"], denies)
        # HOOK-CHANGE-TRIAGE hook-message-contract: subagent-live-gate.py upward_background_live cause is now "Hand-back refused: background task {ids} still runs." and emit_deny dropped its DETAIL line;
        # failure was "the old cause text carried a '({left}s hold left)' tail and the deny held a DETAIL line next to NEXT";  verdict: BOTH;
        # evidence: subagent-live-gate.py _text and emit_deny (git diff origin/main); SID-009 M1 allows one NEXT, and the count("NEXT:") == 1 assertion pins that; action: hook changed and test added.
        self.assertIn("Hand-back refused: background task bsh1 still runs.", denies[0][1])
        self.assertEqual(denies[0][1].count("NEXT:"), 1)
        # stop: the author hold allows a waiting return while the payload lists background work
        led2 = Led().fail("c1")
        res, _ = decide(led2, ret(disp=dall(led2, "c1"), state="waiting", artifact=""), background=True)
        self.assertEqual((res["decision"], res["why"]), ("allow", "waiting"), res)
        # non-author with the same live shell: silent stop, one deny
        self.agent("implement", [launch_rec("bsh1")])
        # HOOK-CHANGE-TRIAGE hook-message-contract: the stop of a non-author with a live shell stays silent, and its hand-back gets one deny from the live gate only;
        # failure was "no row showed the author hold allows a waiting return while background work is listed, which keeps the stop silent";  verdict: TEST-WRONG;
        # evidence: _claim_author.py decide allows state waiting with background work, and subagent-live-hold.py prints nothing (SID-009 M4); the positive control that follows shows a notification ends the hold; action: test added.
        self.live_stop_silent()
        self.assertEqual([d[0] for d in self.handback()], ["subagent-live-gate.py"])
        # positive control: the notification ends the live state, the live gate passes
        self.agent("implement", [launch_rec("bsh1"), notif_rec("bsh1")])
        self.assertEqual(self.handback(), [])

    # non-author, nothing live -----------------------------------------------------------------------------------------------------------------
    def test_t2_non_author_nothing_live_no_deny(self):
        """A non-author type with nothing live: no hook of the hand-back list denies and the stop is silent."""
        # HOOK-CHANGE-TRIAGE hook-message-contract: a non-author type with nothing live gets no deny from any hook of the hand-back list and a silent stop;
        # failure was "no row covered the clean path for runner, so a new deny on it would pass unnoticed";  verdict: TEST-WRONG;
        # evidence: claim_schema.json author_agents does not list runner (asserted on the first line) and SID-009 M4 requires silence when there is nothing to report; action: test added.
        self.assertNotIn("runner", S.schema()["author_agents"])
        self.agent("runner")
        self.assertEqual(self.handback(), [])
        self.live_stop_silent()

    # HOOK-CHANGE-TRIAGE 2026-12-23: executor is a judgment-free execution agent like runner: never a claim author, but a known downstream type; failure was "none (new coverage)"; verdict: ADDED; evidence: claim_schema.json author_agents and downstream_known; action: test added.
    def test_t2_executor_is_not_an_author_agent(self):
        sch = S.schema()
        self.assertNotIn("executor", sch["author_agents"])
        self.assertIn("executor", sch["downstream_known"])
        self.assertIn("runner", sch["downstream_known"])
        self.agent("executor")
        self.assertEqual(self.handback(), [])
        self.live_stop_silent()

    # no claim -----------------------------------------------------------------------------------------------------------------
    def test_t3_author_without_claim_one_short_text_each(self):
        """No claim: ONE hand-back deny (claim gate, `no-claim`, not `nothing-open`) and one counted short stop block naming the registration."""
        self.agent("debug")
        denies = self.handback(Led())
        self.assertEqual([d[0] for d in denies], ["claim-handback-gate.py"], denies)
        # HOOK-CHANGE-TRIAGE hook-message-contract: _claim_author.py _handback_decision gained a no-claim branch: an author with no claim is denied handback_open (why no-claim) with NO_CLAIM_CAUSE and counted toward C10;
        # failure was "the old hand-back gate allowed a zero-claim author through and only the stop blocked it";  verdict: BOTH;
        # evidence: _handback_decision `if not mine:` branch in _claim_author.py, and the stop side author-no-claim with one NEXT (SID-009 M1) asserted below; action: hook changed and test added.
        self.assertEqual(denies[0][2]["why"], "no-claim")
        self.assertEqual(denies[0][1].count("NEXT:"), 1)
        res, specs = decide(Led(), ret(), handback=False)
        self.assertShortBlock(res, "author-no-claim")
        self.assertIn("register a claim", res["reason"])
        self.assertIn("hold_block", [s[0] for s in specs])        # counted toward C8
        # positive control: a passed claim removes both
        self.assertEqual(self.handback(Led().passed("c1")), [])
        self.assertEqual(decide(Led().passed("c1"), ret())[0]["decision"], "allow")

    def test_t3b_zero_claim_live_work_one_text(self):
        """T3b: zero claim + waiting return: a launched child is allowed silently by the claim gate (one-text rule); nothing live keeps the no-claim deny."""
        self.agent("debug")
        led = Led().add("child_launched", None, T0 + 5, OWNER, tool="Agent", child_type="implement", tool_use_id="t1")
        # HOOK-CHANGE-TRIAGE hook-message-contract: the same `if not mine:` branch allows a zero-claim waiting return silently when a non-audit child was launched, and still denies it when nothing is live;
        # failure was "a zero-claim waiting return with a live child got two deny texts, the claim gate's and the live gate's";  verdict: BOTH;
        # evidence: _handback_decision returns allow with why waiting-with-child when non_audit_child holds; the last assertion records the known gap that a live shell is invisible to the claim gate; action: hook changed and test added.
        self.assertEqual(self.handback(led, ret(state="waiting", artifact="")), [])
        # positive control: nothing live, same waiting return: the no-claim deny stays
        denies = self.handback(Led(), ret(state="waiting", artifact=""))
        self.assertEqual([(d[0], d[2]["why"]) for d in denies], [("claim-handback-gate.py", "no-claim")], denies)
        # documented gap: a live shell is invisible to the claim gate (no transcript read), so the chain still shows two denies
        self.agent("debug", [launch_rec("bsh1")])
        denies = self.handback(Led(), ret(state="waiting", artifact=""))
        self.assertEqual([d[0] for d in denies], ["subagent-live-gate.py", "claim-handback-gate.py"], denies)

    # no claim, deny cap spent -----------------------------------------------------------------------------------------------------------------
    def test_t4_cap_then_plain_stop(self):
        """No claim, the C10 deny cap spent: the hand-back is allowed with a `deny_cap` hook_gap and the next stop is plain (no counted block)."""
        self.agent("debug")
        led = Led()
        # HOOK-CHANGE-TRIAGE hook-message-contract: when the C10 deny cap is spent, _handback_decision allows the hand-back with a deny_cap hook_gap, and _decide returns allow instead of a counted block on the next stop;
        # failure was "after the cap let the hand-back through, the stop still blocked and counted toward C8";  verdict: BOTH;
        # evidence: _claim_author.py _handback_decision (count >= C10_handback_denies) and _decide (_handback_cap_allowed, then _no_claim plain); the hold_block absence assertion pins the plain stop; action: hook changed and test added.
        self.assertEqual(len(self.handback(led)), 1)
        for i in range(S.const("C10_handback_denies")):
            led.add("handback_denied", None, T0 + 100 + i, OWNER, ids=[])
        res, specs = run_claim_handback(led)
        self.assertEqual((res["decision"], res["why"]), ("allow", "ceiling"), res)
        self.assertTrue(any(s[0] == "hook_gap" and s[3].get("what") == "deny_cap" for s in specs))
        self.assertEqual(self.handback(led), [])
        res, specs = decide(Led(), ret(), handback=True)
        self.assertEqual(res["decision"], "allow", res)
        self.assertNotIn("hold_block", [s[0] for s in specs])

    # own round open -----------------------------------------------------------------------------------------------------------------
    def test_t5_open_round_deny_and_free_block(self):
        """Own round open: hand-back denied `handback_open`; the stop is a free (not counted) block until the verdict."""
        self.agent("debug")
        led = Led().pending("c1")
        denies = self.handback(led)
        self.assertEqual([d[0] for d in denies], ["claim-handback-gate.py"])
        # HOOK-CHANGE-TRIAGE hook-message-contract: an author whose own audit round is open is denied the hand-back (handback_open) and its stop is the free author-round-open block with one NEXT;
        # failure was "no cross-hook row showed these two texts reach the author once each with the stop uncounted";  verdict: TEST-WRONG;
        # evidence: _claim_author.py _decide author-round-open uses free=True (not counted toward C8) and SID-009 M1 allows one NEXT, which the count assertion checks; action: test added.
        self.assertEqual(denies[0][2]["kind"], "handback_open")
        res, _ = decide(led, ret(), now=T0 + 150, waited=True, handback=False)
        self.assertEqual((res["decision"], res["kind"]), ("block", "author-round-open"), res)
        self.assertEqual(res["reason"].count("NEXT:"), 1)

    # failed and unresolved claims -----------------------------------------------------------------------------------------------------------------
    def test_t6_not_pass_below_ceiling_short_block(self):
        """A failed claim below the ceiling: one short counted stop block; an unresolved claim: ONE hand-back deny `handback_open`."""
        self.agent("debug")
        # HOOK-CHANGE-TRIAGE hook-message-contract: _decide excludes UNRESOLVED claims from open_c (a decided claim is no open round) and block_text takes an unresolved flag for the outstanding-claims text;
        # failure was "an UNRESOLVED claim kept the author in the open-round wait with no action named";  verdict: BOTH;
        # evidence: _claim_author.py _decide (`c.state != "UNRESOLVED"`) and block_text(unresolved=...) with author-amend-cap-line; the handback_open assertion with one NEXT covers the hand-back side; action: hook changed and test added.
        res, specs = decide(Led().fail("c1"), ret())
        self.assertShortBlock(res, "author-outstanding-claims")
        self.assertIn("hold_block", [s[0] for s in specs])
        denies = self.handback(Led().unresolved("c1"))
        self.assertEqual([d[0] for d in denies], ["claim-handback-gate.py"], denies)
        self.assertEqual(denies[0][2]["kind"], "handback_open")
        self.assertEqual(denies[0][1].count("NEXT:"), 1)

    # open claim, cap spent, hand-back delivered -----------------------------------------------------------------------------------------------------------------
    def test_t7_ceiling_release_is_silent_and_allowed(self):
        """C10 cap spent on an open claim, hand-back delivered: the hand-back is allowed and the stop hands the claim to main without a block."""
        self.agent("debug")
        led = Led().registered("c1").add("hold_opened_author", None, T0 + 2, OWNER, claims=["c1"])
        for i in range(S.const("C10_handback_denies")):
            led.add("handback_denied", None, T0 + 100 + i, OWNER, ids=["c1"])
        # HOOK-CHANGE-TRIAGE hook-message-contract: with the C10 cap spent on an open claim and the hand-back delivered, _decide hands the claim to main via author_released_unverified instead of blocking;
        # failure was "the stop after a cap-released hand-back blocked the author again with a counted hold_block";  verdict: BOTH;
        # evidence: _claim_author.py _decide `handback_delivered and _handback_cap_allowed` returns _handed(... "ceiling"); the hold_block absence assertion pins no counted block; action: hook changed and test added.
        self.assertEqual(self.handback(led), [])
        res, specs = decide(led, ret(), handback=True)
        self.assertEqual(res["decision"], "handed", res)
        self.assertNotIn("hold_block", [s[0] for s in specs])

    # all claims PASS -----------------------------------------------------------------------------------------------------------------
    def test_t8_all_pass_no_deny_no_block(self):
        """All claims PASS with a valid return block: no deny in the chain and an allowed stop."""
        self.agent("debug")
        led = Led().passed("c1")
        # HOOK-CHANGE-TRIAGE hook-message-contract: the all-PASS positive control of the chain, run after the no-claim, live-child and deny-cap branches were added;
        # failure was "none; a changed branch could have started denying a clean author, and no row would have shown it";  verdict: TEST-WRONG;
        # evidence: _claim_author.py _handback_decision falls through to allow when every claim of the owner is PASS, and _decide returns allow without a hold_block row; action: test added.
        self.assertEqual(self.handback(led), [])
        res, specs = decide(led, ret())
        self.assertEqual(res["decision"], "allow", res)
        self.assertNotIn("hold_block", [s[0] for s in specs])

    # live child -----------------------------------------------------------------------------------------------------------------
    def test_t9_waiting_with_child_sequence_one_text_then_claim_gate(self):
        """With a live child the claim gate stays silent and the live gate owns the one text; once the child is gone the same
        `waiting` hand-back is denied by the claim gate alone (still one text). The hand-back gate is stateless; the Stop hold anchors on its row store."""
        led = Led().pending("c1").add("child_launched", None, T0 + 5, OWNER, tool="Agent", child_type="debug", tool_use_id="t1")
        self.agent("debug", [launch_rec("bsh1")])
        # HOOK-CHANGE-TRIAGE hook-message-contract: with a live child the claim gate stays silent and the live gate owns the single text; once the child is gone the claim gate alone denies the same waiting hand-back;
        # failure was "both gates denied the same waiting hand-back, so the author read two texts";  verdict: BOTH;
        # evidence: the live-child comment in _claim_author.py _handback_decision (this gate stays silent so the author reads ONE text) and subagent-live-gate.py emit_deny; SID-009 M5 (no duplicated sentence); action: hook changed and test added.
        self.assertEqual([d[0] for d in self.handback(led, ret(state="waiting"))], ["subagent-live-gate.py"])
        self.agent("debug", [launch_rec("bsh1"), notif_rec("bsh1")])
        self.assertEqual([d[0] for d in self.handback(Led().pending("c1"), ret(state="waiting"))], ["claim-handback-gate.py"])

    # a type with no gate ------------------------------------------------------------------------------------------------
    def test_documented_gap_type_without_gate_passes(self):
        """Documented gap, not fixed here: a type that is neither an author type nor has a type gate passes the whole chain."""
        for t in ("runner", "executor"):
            # HOOK-CHANGE-TRIAGE hook-message-contract: records the documented gap that a type neither in author_agents nor with a type gate passes the whole hand-back chain;
            # failure was "none; the pass is the gap's current behaviour, written down so a fix flips this row on purpose";  verdict: TEST-WRONG;
            # evidence: the test docstring names this as a documented gap not fixed here, and claim_schema.json author_agents (asserted first) does not list runner; action: test added.
            self.assertNotIn(t, S.schema()["author_agents"], t)
            self.agent(t)
            self.assertEqual(self.handback(), [], t)
            self.live_stop_silent()


if __name__ == "__main__":
    unittest.main()
