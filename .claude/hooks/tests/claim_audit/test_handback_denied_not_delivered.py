#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
a SubagentHandback call whose paired tool_result is an `is_error` deny of `claim-handback-gate` is not a delivered
handback (`_handback._scan_turns`), so `claim-author-hold` (`handback_delivered`) does not hand claims to main on it.
The deny text is built from the real producers: `_claim_author.handback_decision` (first deny) and `_hook_errors.repeat_form`
(the `denied again` form). Wrappers W1..W5 are subTests of the scan and decision tests; the parity test is the positive control
(a call that was not denied stays delivered).

Live-gate deny text: the deny of `subagent-live-gate` (`handback_spent`, `upward_background_live`, and the `denied again (` repeat form) is
rendered by the real `emit_deny` and is read exactly as the `claim-handback-gate` deny is read: `_HANDBACK_DENY_RE` matches line 1, so
`_scan_turns` drops the denied `SubagentHandback` call. The one class of result that changes versus HEAD (before the live-gate deny change the live-gate line 1
was `Hand-back refused: ...`, which the regex did not match): the `_handback` readers `scan`, `report_text` and `final_report` for a
transcript whose `SubagentHandback` was denied by `subagent-live-gate` (the denied call leaves the delivered calls, so the report falls
back to the last assistant text, and `final_report` at a first stop returns `("", True)`). `delivery` does not change: it reads `is_error`
only (`_handback.delivery`), so `claim-author-hold` (`handback_delivered`) and the live gate's own `decide` are unchanged; `author_decision`
can change only through its `report` input (`report_text`), which is why every reader of the three functions is proved here (parity with the
sibling gate at the API, and a closed reader list), not assumed.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_handback_denied_not_delivered.py
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR, load_hook  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_author as A  # noqa: E402
import _claim_fold as F  # noqa: E402
import _handback  # noqa: E402
import _hook_errors  # noqa: E402
from test_claim_author_decision import Led, OWNER, SESSION, AGENT, T0, FILES, ret  # noqa: E402

NOW = T0 + 600
REPORT = "final report"


def _payload():
    return {"agent_id": AGENT, "agent_type": "debug", "session_id": SESSION, "tool_input": {"message": ret()}}


def _first_deny_text():
    res, _ = A.handback_decision(_payload(), Led().registered("c1").rows, F.fold(Led().registered("c1").rows, NOW), NOW)
    assert res["decision"] == "deny", res
    return res["text"]


def _deny_texts():
    """(first form, repeat form) of the real deny text; the repeat form comes from `repeat_form` called twice for one lineage."""
    root = tempfile.mkdtemp(prefix="u73d-")
    try:
        os.makedirs(os.path.join(root, ".laiath"))
        env = {"CLAUDE_PROJECT_DIR": root}
        with mock.patch.dict(os.environ, env):
            os.environ.pop("LAIATH_HOOK_REPEAT_OFF", None)
            pl = _payload()
            text = _first_deny_text()
            first = _hook_errors.repeat_form("claim-handback-gate", pl, text)
            again = _hook_errors.repeat_form("claim-handback-gate", pl, text)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return first, again


FIRST, AGAIN = _deny_texts()


def _live_texts():
    """The real `subagent-live-gate.emit_deny` reasons: (handback_spent first form, upward_background_live first form, its repeat form)."""
    g = load_hook("subagent-live-gate.py")
    pl = _payload()
    root = tempfile.mkdtemp(prefix="u73e-")

    def emit(kind, what, nxt):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            g.emit_deny(kind, what, nxt, pl)
        return json.loads(buf.getvalue())["hookSpecificOutput"]["permissionDecisionReason"]

    try:
        os.makedirs(os.path.join(root, ".laiath"))
        with mock.patch.dict(os.environ, {"CLAUDE_PROJECT_DIR": root}):
            os.environ.pop("LAIATH_HOOK_REPEAT_OFF", None)
            spent = emit("handback_spent", *g._text("handback_spent"))
            up = emit("upward_background_live", *g._text("upward_background_live", ids="b1", left=30))
            again = emit("upward_background_live", *g._text("upward_background_live", ids="b1", left=30))
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return spent, up, again


LIVE_SPENT, LIVE_UP, LIVE_AGAIN = _live_texts()
LIVE = {"spent": LIVE_SPENT, "up": LIVE_UP, "again": LIVE_AGAIN}
SIBLING = {"spent": FIRST, "up": FIRST, "again": AGAIN}      # the claim-handback-gate form of the same repeat state
W1_PREFIX = "PreToolUse:SubagentHandback hook error: "


def _wrap(name, text):
    if name == "W1":
        return W1_PREFIX + text
    if name == "W2":
        return text
    if name == "W3":
        return "Error: " + text
    if name == "W4":
        return W1_PREFIX + text
    if name == "W5":
        return [{"type": "text", "text": W1_PREFIX + text}]
    raise AssertionError(name)


WRAPPERS = ("W1", "W2", "W3", "W4", "W5")


def use(uid, msg_id, message="the report"):
    return {"type": "assistant", "message": {"id": msg_id, "stop_reason": "tool_use",
            "content": [{"type": "tool_use", "id": uid, "name": "SubagentHandback", "input": {"message": message}}]}}


def result(uid, content, is_error=True):
    blk = {"type": "tool_result", "content": content, "is_error": is_error}
    if uid is not None:
        blk["tool_use_id"] = uid
    return {"type": "user", "message": {"content": [blk]}}


def end_turn(msg_id="m-end", text="done"):
    return {"type": "assistant", "message": {"id": msg_id, "stop_reason": "end_turn", "content": [{"type": "text", "text": text}]}}


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="u73d-t-")
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.n = 0

    def tpath(self, recs):
        self.n += 1
        path = os.path.join(self.dir, "t%d.jsonl" % self.n)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(json.dumps(r) for r in recs) + "\n")
        return path

    def turns(self, recs):
        return _handback._scan_turns(self.tpath(recs))


class TestFixtures(Base):
    def test_texts_are_real(self):
        self.assertIn("claim-handback-gate: denied (handback_open)", FIRST.split("\n")[0])
        self.assertIn("claim-handback-gate: denied again (", AGAIN.split("\n")[0])
        self.assertNotEqual(FIRST, AGAIN)

    # HOOK-CHANGE-TRIAGE live-gate-deny-contract: subagent-live-gate.py deny line 1 is the M1 verdict line (live-gate deny text), so _handback drops the denied hand-back call; failure was "none (new coverage)"; verdict: ADDED; evidence: subagent-live-gate.py emit_deny (S.contract_message, line 1 matches _handback._HANDBACK_DENY_RE); _handback.py readers; action: test added.
    def test_live_gate_texts_are_real(self):
        self.assertTrue(LIVE_SPENT.split("\n")[0].startswith("subagent-live-gate: denied (handback_spent) \u2014 "), LIVE_SPENT)
        self.assertTrue(LIVE_UP.split("\n")[0].startswith("subagent-live-gate: denied (upward_background_live) \u2014 "), LIVE_UP)
        self.assertTrue(LIVE_AGAIN.split("\n")[0].startswith("subagent-live-gate: denied again ("), LIVE_AGAIN)
        self.assertNotEqual(LIVE_UP, LIVE_AGAIN)
        for t in LIVE.values():
            self.assertTrue(_handback._HANDBACK_DENY_RE.search(t.split("\n")[0]), t)


class TestScan(Base):
    def test_scan_denied_then_end_turn(self):
        for w in WRAPPERS:
            text = AGAIN if w == "W4" else FIRST
            with self.subTest(wrapper=w):
                recs = [use("u1", "m1"), result("u1", _wrap(w, text)), end_turn()]
                handback, _sib, _pre, post, _deny = self.turns(recs)
                self.assertIsNone(handback)
                self.assertIsNone(post)
                self.assertIsNone(_handback.scan(self.tpath(recs))[0])

    def test_scan_first_deny_then_repeat_deny(self):
        for w in ("W1", "W2", "W3", "W5"):
            with self.subTest(wrapper=w):
                recs = [use("u1", "m1"), result("u1", _wrap(w, FIRST)),
                        use("u2", "m2"), result("u2", _wrap(w, AGAIN)), end_turn()]
                self.assertIsNone(_handback.scan(self.tpath(recs))[0])


class TestDecision(Base):
    def view(self, tpath, led):
        delivered = _handback.scan(tpath)[0] is not None
        return {"agent_type": "debug", "agent_id": AGENT, "session_id": SESSION, "report": REPORT, "fs": FILES,
                "background": False, "waited": False, "reconcile_now": True, "root": "/nonexistent", "subagents_dir": None,
                "handback_delivered": delivered}

    def decide(self, led, recs):
        view = self.view(self.tpath(recs), led)
        return A.author_decision(view, led.rows, F.fold(led.rows, NOW), NOW, None, None)[0]

    def test_decision_denied_handback_is_not_idle_after_report(self):
        pending = Led().pending("c1")
        registered = Led().registered("c1")
        unresolved = Led().unresolved("c1")
        recs = [use("u1", "m1"), result("u1", _wrap("W1", FIRST)), end_turn()]
        for name, led in (("pending-seated", pending), ("registered", registered), ("unresolved", unresolved)):
            with self.subTest(state=name):
                res = self.decide(led, recs)
                self.assertNotEqual(res.get("decision"), "handed", res)
                self.assertNotEqual(res.get("cause"), "idle-after-report", res)
        self.assertEqual(self.decide(pending, recs).get("decision"), "wait")
        for led in (registered, unresolved):
            self.assertEqual(self.decide(led, recs).get("decision"), "block")

    def test_decision_positive_control_delivered_is_handed(self):
        recs = [use("u1", "m1"), result("u1", "ok", is_error=False), end_turn()]
        for led in (Led().registered("c1"), Led().unresolved("c1")):
            res = self.decide(led, recs)
            self.assertEqual((res.get("decision"), res.get("cause")), ("handed", "idle-after-report"), res)


class TestParity(Base):
    def delivered(self, recs):
        return self.turns(recs)[0]

    def test_parity_stays_delivered(self):
        deny = _wrap("W1", FIRST)
        cases = {
            "success": [use("u1", "m1"), result("u1", "ok", is_error=False), end_turn()],
            "hook-error": [use("u1", "m1"), result("u1", "HOOK-ERROR claim-handback-gate: denied to be safe"), end_turn()],
            "no-tool-use-id": [use("u1", "m1"), result(None, deny), end_turn()],
            "other-id": [use("u1", "m1"), result("u9", deny), end_turn()],
            "other-hook": [use("u1", "m1"), result("u1", W1_PREFIX.replace("SubagentHandback", "Agent")
                                                   + "claim-dispatch-gate: denied (round) — x"), end_turn()],
            "gate-on-line-2": [use("u1", "m1"), result("u1", "PreToolUse hook error:\n" + FIRST), end_turn()],
            "success-with-gate-text": [use("u1", "m1"), result("u1", deny, is_error=False), end_turn()],
        }
        for name, recs in cases.items():
            with self.subTest(case=name):
                self.assertEqual(self.delivered(recs), "the report")

    def test_parity_denied_then_second_accepted(self):
        recs = [use("u1", "m1", "first"), result("u1", _wrap("W1", FIRST)), use("u2", "m2", "second"),
                result("u2", "ok", is_error=False), end_turn()]
        self.assertEqual(self.delivered(recs), "second")

    def test_parity_accepted_then_two_denied(self):
        recs = [use("u1", "m1", "kept"), result("u1", "ok", is_error=False),
                use("u2", "m2", "d1"), result("u2", _wrap("W1", FIRST)),
                use("u3", "m3", "d2"), result("u3", _wrap("W1", AGAIN)), end_turn()]
        self.assertEqual(self.delivered(recs), "kept")

    def test_parity_parallel_order(self):
        recs = [use("uA", "m1", "kept"), result("uA", "ok", is_error=False),
                use("uB", "m2", "b"), use("uC", "m3", "c"),
                result("uB", _wrap("W1", FIRST)), result("uC", _wrap("W1", AGAIN)), end_turn()]
        self.assertEqual(self.delivered(recs), "kept")


class TestLiveGate(Base):
    """Live-gate deny text: the three real live-gate texts, for wrappers W1..W5."""

    # HOOK-CHANGE-TRIAGE live-gate-deny-contract: same change as the mark above (live-gate deny read like the claim-handback-gate deny); failure was "none (new coverage)"; verdict: ADDED; evidence: subagent-live-gate.py emit_deny (S.contract_message, line 1 matches _handback._HANDBACK_DENY_RE); _handback.py readers; action: test added.
    def test_scan_live_gate_denied_is_not_delivered(self):
        for key, text in LIVE.items():
            for w in WRAPPERS:
                with self.subTest(text=key, wrapper=w):
                    recs = [use("u1", "m1"), result("u1", _wrap(w, text)), end_turn()]
                    handback, _sib, _pre, post, _deny = self.turns(recs)
                    self.assertIsNone(handback)
                    self.assertIsNone(post)
                    self.assertIsNone(_handback.scan(self.tpath(recs))[0])
                    self.assertEqual(_handback.delivery(self.tpath(recs), strict=False)["state"], "none")

    # HOOK-CHANGE-TRIAGE live-gate-deny-contract: same change as the mark above (live-gate deny read like the claim-handback-gate deny); failure was "none (new coverage)"; verdict: ADDED; evidence: subagent-live-gate.py emit_deny (S.contract_message, line 1 matches _handback._HANDBACK_DENY_RE); _handback.py readers; action: test added.
    def test_live_gate_spent_deny_keeps_the_earlier_delivered_call(self):
        # the real handback_spent state: one delivered hand-back, then a second call the live gate denied
        for key in ("spent", "again"):
            for w in WRAPPERS:
                with self.subTest(text=key, wrapper=w):
                    # the closing text is shorter than "kept": `report_text` prefers a post-handback end_turn text only when it is at least as long
                    # as the handback (or carries the fenced json block), so a 4-char "done" would tie with "kept" and win; "ok" does not.
                    recs = [use("u1", "m1", "kept"), result("u1", "ok", is_error=False),
                            use("u2", "m2", "again"), result("u2", _wrap(w, LIVE[key])), end_turn(text="ok")]
                    tp = self.tpath(recs)
                    self.assertEqual(_handback.scan(tp)[0], "kept")
                    self.assertEqual(_handback.report_text({"agent_transcript_path": tp, "last_assistant_message": "x"}), "kept")
                    d = _handback.delivery(tp)
                    self.assertEqual((d["state"], d["msg"]), ("delivered", "kept"))

    # HOOK-CHANGE-TRIAGE live-gate-deny-contract: same change as the mark above (live-gate deny read like the claim-handback-gate deny); failure was "none (new coverage)"; verdict: ADDED; evidence: subagent-live-gate.py emit_deny (S.contract_message, line 1 matches _handback._HANDBACK_DENY_RE); _handback.py readers; action: test added.
    def test_live_gate_upward_deny_then_second_accepted(self):
        for w in WRAPPERS:
            with self.subTest(wrapper=w):
                recs = [use("u1", "m1", "first"), result("u1", _wrap(w, LIVE_UP)), use("u2", "m2", "second"),
                        result("u2", "ok", is_error=False), end_turn()]
                self.assertEqual(_handback.scan(self.tpath(recs))[0], "second")

    # HOOK-CHANGE-TRIAGE live-gate-deny-contract: same change as the mark above (live-gate deny read like the claim-handback-gate deny); failure was "none (new coverage)"; verdict: ADDED; evidence: subagent-live-gate.py emit_deny (S.contract_message, line 1 matches _handback._HANDBACK_DENY_RE); _handback.py readers; action: test added.
    def test_live_gate_decision_equals_the_sibling_gate_form(self):
        pending, registered, unresolved = Led().pending("c1"), Led().registered("c1"), Led().unresolved("c1")
        states = (("pending-seated", pending), ("registered", registered), ("unresolved", unresolved))
        for key, text in LIVE.items():
            for w in WRAPPERS:
                recs = [use("u1", "m1"), result("u1", _wrap(w, text)), end_turn()]
                sib = [use("u1", "m1"), result("u1", _wrap(w, SIBLING[key])), end_turn()]
                for name, led in states:
                    with self.subTest(text=key, wrapper=w, state=name):
                        # HOOK-CHANGE-TRIAGE live-gate-deny-contract: same change as the mark above (live-gate deny read like the claim-handback-gate deny); failure was "none (new coverage)"; verdict: ADDED; evidence: subagent-live-gate.py emit_deny; _handback.py readers; action: test added.
                        res, ref = self.decide(led, recs), self.decide(led, sib)
                        self.assertEqual((res.get("decision"), res.get("cause")), (ref.get("decision"), ref.get("cause")), (res, ref))
                        self.assertNotEqual(res.get("decision"), "handed", res)
                        self.assertNotEqual(res.get("cause"), "idle-after-report", res)
                        self.assertEqual(res.get("decision"), "wait" if name == "pending-seated" else "block", res)

    def decide(self, led, recs):
        """The author decision for a transcript, the view built as `claim-author-hold` builds it: `report` from `report_text`, delivery from `delivery`."""
        tp = self.tpath(recs)
        view = {"agent_type": "debug", "agent_id": AGENT, "session_id": SESSION, "fs": FILES,
                "report": _handback.report_text({"agent_transcript_path": tp, "last_assistant_message": REPORT}),
                "background": False, "waited": False, "reconcile_now": True, "root": "/nonexistent", "subagents_dir": None,
                "handback_delivered": _handback.delivery(tp, strict=False)["state"] == "delivered"}
        return A.author_decision(view, led.rows, F.fold(led.rows, NOW), NOW, None, None)[0]

    # HOOK-CHANGE-TRIAGE live-gate-deny-contract: same change as the mark above (live-gate deny read like the claim-handback-gate deny); failure was "none (new coverage)"; verdict: ADDED; evidence: subagent-live-gate.py emit_deny (S.contract_message, line 1 matches _handback._HANDBACK_DENY_RE); _handback.py readers; action: test added.
    def test_live_gate_positive_controls_stay_delivered(self):
        for key, text in LIVE.items():
            deny = _wrap("W1", text)
            cases = {
                "success-with-gate-text": [use("u1", "m1"), result("u1", deny, is_error=False), end_turn()],
                "other-id": [use("u1", "m1"), result("u9", deny), end_turn()],
                "no-tool-use-id": [use("u1", "m1"), result(None, deny), end_turn()],
                "gate-on-line-2": [use("u1", "m1"), result("u1", "PreToolUse hook error:\n" + text), end_turn()],
            }
            for name, recs in cases.items():
                with self.subTest(text=key, case=name):
                    self.assertEqual(self.turns(recs)[0], "the report")

    # HOOK-CHANGE-TRIAGE live-gate-deny-contract: same change as the mark above (live-gate deny read like the claim-handback-gate deny); failure was "none (new coverage)"; verdict: ADDED; evidence: subagent-live-gate.py emit_deny (S.contract_message, line 1 matches _handback._HANDBACK_DENY_RE); _handback.py readers; action: test added.
    def test_mutated_line_one_is_delivered(self):
        # non-vacuous control: the drop depends on line 1 of the real text, so a mutated verdict word keeps the call delivered
        for key, text in LIVE.items():
            mutated = text.replace("subagent-live-gate: denied", "subagent-live-gate: refused", 1)
            self.assertNotEqual(mutated, text)
            with self.subTest(text=key):
                recs = [use("u1", "m1"), result("u1", _wrap("W1", mutated)), end_turn()]
                self.assertEqual(self.turns(recs)[0], "the report")


def _observe(tpath):
    """Every `_handback` reader result for one transcript: scan, report_text, final_report at a first and at a second stop, delivery."""
    pl = {"agent_transcript_path": tpath, "last_assistant_message": REPORT}
    return {
        "scan": _handback.scan(tpath),
        "report_text": _handback.report_text(pl),
        "final_first": _handback.final_report(dict(pl)),
        "final_second": _handback.final_report({**pl, "stop_hook_active": True}),
        "delivery": _handback.delivery(tpath, strict=False),
        "delivery_strict": _handback.delivery(tpath),
    }


SCENARIOS = {
    "denied-only": lambda a, b: [use("u1", "m1"), result("u1", a), end_turn()],
    "spent": lambda a, b: [use("u1", "m1", "kept"), result("u1", "ok", is_error=False), use("u2", "m2", "again"), result("u2", a), end_turn()],
    "retry": lambda a, b: [use("u1", "m1", "first"), result("u1", a), use("u2", "m2", "second"), result("u2", "ok", is_error=False), end_turn()],
    "two-denied": lambda a, b: [use("u1", "m1"), result("u1", a), use("u2", "m2"), result("u2", b), end_turn()],
    "post-end-turn": lambda a, b: [use("u1", "m1", "kept"), result("u1", "ok", is_error=False), end_turn("m-e1", "resumed text"),
                                   use("u2", "m2", "again"), result("u2", a), end_turn("m-e2", "final prose")],
}


class TestReaderParity(Base):
    """Every reader of `scan`/`report_text`/`final_report` (claim-author-hold, implement-tests-gate, debug-capture-gate, ralph-loop,
    claim-verdict-recorder, subtask-autoclose, _claim_stop, stop-gate, audit-loop-enforcer) calls the three functions below, so a
    live-gate-denied transcript is proved to read like the claim-handback-gate-denied one at the API."""

    # HOOK-CHANGE-TRIAGE live-gate-deny-contract: same change as the mark above (live-gate deny read like the claim-handback-gate deny); failure was "none (new coverage)"; verdict: ADDED; evidence: subagent-live-gate.py emit_deny (S.contract_message, line 1 matches _handback._HANDBACK_DENY_RE); _handback.py readers; action: test added.
    def test_live_gate_transcript_reads_like_the_sibling_gate_transcript(self):
        pairs = (("spent", "spent"), ("up", "up"), ("again", "again"))
        for key, _ in pairs:
            for w in WRAPPERS:
                for sname, mk in SCENARIOS.items():
                    with self.subTest(text=key, wrapper=w, scenario=sname):
                        t2_live, t2_sib = _wrap(w, LIVE_AGAIN), _wrap(w, AGAIN)
                        live = _observe(self.tpath(mk(_wrap(w, LIVE[key]), t2_live)))
                        sib = _observe(self.tpath(mk(_wrap(w, SIBLING[key]), t2_sib)))
                        self.assertEqual(live, sib)

    # HOOK-CHANGE-TRIAGE live-gate-deny-contract: same change as the mark above (live-gate deny read like the claim-handback-gate deny); failure was "none (new coverage)"; verdict: ADDED; evidence: subagent-live-gate.py emit_deny (S.contract_message, line 1 matches _handback._HANDBACK_DENY_RE); _handback.py readers; action: test added.
    def test_denied_only_falls_back_to_the_last_assistant_text(self):
        for key, text in LIVE.items():
            with self.subTest(text=key):
                obs = _observe(self.tpath([use("u1", "m1"), result("u1", _wrap("W1", text)), end_turn()]))
                self.assertEqual(obs["scan"][0], None)
                self.assertEqual(obs["report_text"], REPORT)
                self.assertEqual(obs["final_first"], ("", True))
                self.assertEqual(obs["final_second"], (REPORT, False))
                self.assertEqual(obs["delivery"]["state"], "none")
                self.assertEqual(obs["delivery_strict"]["state"], "none")

    # HOOK-CHANGE-TRIAGE live-gate-deny-contract: same change as the mark above (live-gate deny read like the claim-handback-gate deny); failure was "none (new coverage)"; verdict: ADDED; evidence: subagent-live-gate.py emit_deny (S.contract_message, line 1 matches _handback._HANDBACK_DENY_RE); _handback.py readers; action: test added.
    def test_live_gate_does_not_change_delivery(self):
        # delivery reads is_error only: any error text gives the same state as the live-gate text
        recs = lambda t: [use("u1", "m1", "kept"), result("u1", "ok", is_error=False), use("u2", "m2"), result("u2", t), end_turn()]
        base = _handback.delivery(self.tpath(recs("some other error")))
        for key, text in LIVE.items():
            with self.subTest(text=key):
                self.assertEqual(_handback.delivery(self.tpath(recs(_wrap("W1", text)))), base)


# the hook files that call `scan`, `report_text` or `final_report` of `_handback`: file -> functions called (the closed reader list)
EXPECTED_READERS = {
    "_claim_stop.py": {"report_text"},
    "audit-loop-enforcer.py": {"report_text"},
    "claim-author-hold.py": {"report_text"},
    "claim-verdict-recorder.py": {"final_report"},
    "debug-capture-gate.py": {"report_text"},
    "debug-graph-autoflip.py": {"report_text"},      # reads the runner report through report_text (denied handbacks are not delivered); debug-graph-autoflip.py:105
    "implement-tests-gate.py": {"report_text"},
    # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
    "stop-gate.py": {"report_text"},
    "ralph-loop.py": {"report_text"},
    # HOOK-CHANGE-TRIAGE 2026-12-24: reader list was stale; failure was a missing `subagent-loaded-audit.py` entry; verdict: TEST-WRONG; evidence: .claude/hooks/subagent-loaded-audit.py:187 reads the final report through _handback.report_text (so a denied hand-back is not read as delivered); action: entry added, no assertion changed.
    "subagent-loaded-audit.py": {"report_text"},
    "subtask-autoclose.py": {"scan", "report_text"},
}
READER_FUNCS = {"scan", "report_text", "final_report"}
READER_ALIASES = {"_handback", "H"}


def _readers_in(source):
    """The `_handback.<fn>(...)` calls (fn in `READER_FUNCS`) of one module source, by AST: comments and docstrings never count."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        f = node.func if isinstance(node, ast.Call) else None
        if isinstance(f, ast.Attribute) and f.attr in READER_FUNCS and isinstance(f.value, ast.Name) and f.value.id in READER_ALIASES:
            found.add(f.attr)
    return found


class TestReaderList(unittest.TestCase):
    # HOOK-CHANGE-TRIAGE live-gate-deny-contract: same change as the mark above (live-gate deny read like the claim-handback-gate deny); failure was "none (new coverage)"; verdict: ADDED; evidence: subagent-live-gate.py emit_deny (S.contract_message, line 1 matches _handback._HANDBACK_DENY_RE); _handback.py readers; action: test added.
    def test_reader_list_is_closed(self):
        got = {}
        for name in sorted(os.listdir(HOOKS_DIR)):
            if not name.endswith(".py"):
                continue
            with open(os.path.join(HOOKS_DIR, name), encoding="utf-8") as fh:
                funcs = _readers_in(fh.read())
            if funcs:
                got[name] = funcs
        self.assertEqual(got, EXPECTED_READERS, "a new or removed reader of the _handback readers: prove it against the live-gate deny text, then list it")

    # HOOK-CHANGE-TRIAGE live-gate-deny-contract: same change as the mark above (live-gate deny read like the claim-handback-gate deny); failure was "none (new coverage)"; verdict: ADDED; evidence: subagent-live-gate.py emit_deny (S.contract_message, line 1 matches _handback._HANDBACK_DENY_RE); _handback.py readers; action: test added.
    def test_scanner_detects_a_new_reader(self):
        # non-vacuous control: a mutated source with one more reader is found, a mention in a comment or docstring is not
        self.assertEqual(_readers_in("import _handback\nx = _handback.scan(p)\n"), {"scan"})
        self.assertEqual(_readers_in("import _handback as H\ny = H.final_report(p)\n"), {"final_report"})
        self.assertEqual(_readers_in('"""_handback.scan(p)"""\n# _handback.report_text(p)\n'), set())


if __name__ == "__main__":
    unittest.main()
