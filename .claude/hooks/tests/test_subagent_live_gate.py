#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""U-C3 upward hold (`subagent-live-gate.py`, `_subagent_live.py`): an upward message is held while the sender has a live non-audit
background child, a second hand-back is denied, downward and main pass, audit children are ignored, the wall bound releases.

Every case feeds the real PreToolUse stdin JSON to the hook as a subprocess (`python -I -S`).
Run with: python3 .claude/hooks/tests/run_tests.py --hook subagent-live-gate.py
"""
from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from _hookharness import HOOKS_DIR  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "subagent-live-gate.py")
if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _subagent_live as L  # noqa: E402

SID = "sess-live"


def iso(age_s):
    t = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=age_s)
    return t.isoformat()


def launch_rec(tid, kind="shell", age=5):
    txt = ("Command running in background with ID: %s" % tid) if kind == "shell" else \
          ("Async agent launched successfully.\nagentId: %s" % tid)
    return {"type": "user", "timestamp": iso(age), "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "tu-" + tid, "content": txt}]}}


def notif_rec(tid):
    return {"type": "user", "timestamp": iso(0), "message": {"role": "user", "content": [
        {"type": "text", "text": "<task-notification><task-id>%s</task-id><status>completed</status></task-notification>" % tid}]}}


def handback_rec(msg="report"):
    return {"type": "assistant", "message": {"id": "m1", "role": "assistant", "content": [
        {"type": "tool_use", "id": "hb1", "name": "SubagentHandback", "input": {"message": msg}}]}}


class Base(unittest.TestCase):
    """A1 (depth 1, parent main, type debug) -> C2 (depth 2, parent A1); B1 depth 1 sibling."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        self.tp = os.path.join(self.root, "proj", SID + ".jsonl")
        self.sub = os.path.join(self.root, "proj", SID, "subagents")
        os.makedirs(self.sub)
        open(self.tp, "w").close()
        self.errlog = os.path.join(self.root, "hook-errors.jsonl")
        self.meta("A1", "debug", 1)
        self.meta("B1", "plan", 1)
        self.meta("C2", "implement", 2, "A1")

    def meta(self, aid, typ, depth, parent=None):
        m = {"agentType": typ, "spawnDepth": depth}
        if parent:
            m["parentAgentId"] = parent
        with open(os.path.join(self.sub, "agent-%s.meta.json" % aid), "w") as f:
            json.dump(m, f)

    def transcript(self, aid, recs):
        p = os.path.join(self.sub, "agent-%s.jsonl" % aid)
        with open(p, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        return p

    def payload(self, tool, caller=None, ctype=None, **ti):
        p = {"session_id": SID, "cwd": self.root, "hook_event_name": "PreToolUse", "tool_name": tool,
             "transcript_path": self.tp, "tool_input": ti}
        if caller:
            p["agent_id"], p["agent_type"] = caller, ctype
        return p

    def run_hook(self, payload=None, raw=None, repeat=False):
        env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_PROJECT_DIR", "LAIATH_HOOK_FAULT", "LAIATH_HOOK_TEST_CHECKOUT")}
        env["CLAUDE_PROJECT_DIR"] = self.root
        if repeat:                                    # run_tests.py sets LAIATH_HOOK_REPEAT_OFF=1 for every test file (first-denial text); the delta form needs it off
            env["LAIATH_HOOK_REPEAT_OFF"] = "0"
        env["LAIATH_HOOK_ERROR_LOG"] = self.errlog
        data = raw if raw is not None else json.dumps(payload).encode()
        r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=data, capture_output=True, env=env, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        out = r.stdout.decode().strip()
        return json.loads(out).get("hookSpecificOutput", {}).get("permissionDecisionReason") if out else None

    def up(self, tool="SubagentHandback", caller="A1", ctype="debug", repeat=False):
        ti = {"message": "done"}
        if tool == "SendMessage":
            ti["to"] = "main"
        return self.run_hook(self.payload(tool, caller, ctype, **ti), repeat=repeat)


# HOOK-CHANGE-TRIAGE hook-message-contract: subagent-live-gate.py emit_deny dropped the DETAIL line
# that repeated the reason id; failure was "'handback_spent / upward_background_live' not found in <deny text>"; verdict: TEST-WRONG
# (pinned the reason-id token; the cause sentence still names the state and the NEXT line is kept); evidence:
# SID-009 M2, subagent-live-gate.py:86-98; action: test edited to the cause sentence.

SPENT = "Your hand-back was already delivered"
# HOOK-CHANGE-TRIAGE hook-message-contract: the cause line is now "Hand-back refused: background task {ids} still runs." (no hold-left
# count); verdict: TEST-WRONG; evidence: SID-009 M1, claim_schema.json deny_text.upward_background_live.
UPWARD = "Hand-back refused: background task"


class TestLiveHold(Base):
    def test_u1_live_shell_denies_upward_and_notification_releases(self):
        self.transcript("A1", [launch_rec("bsh1")])
        # HOOK-CHANGE-TRIAGE hook-message-contract: subagent-live-gate.py upward_background_live text became "Hand-back refused: background task {ids} still runs." with the NEXT "end your turn with an EMPTY reply and wait";
        # failure was "'upward_background_live' not found" (the reason id left the text with the DETAIL line); verdict: TEST-WRONG (the id token was never a contract; the cause and NEXT lines are);
        # evidence: SID-009 M1, subagent-live-gate.py upward_background_live text; action: assertions moved to the cause sentence, the one-word wording is asserted gone.
        # HOOK-CHANGE-TRIAGE hook-message-contract: emit_deny prints the helper text, so the second deny of the same lineage and reason id
        # (this loop's SendMessage iteration) is the repeat delta form with a lowercased cause; verdict: TEST-WRONG. Old pin: `self.assertIn(UPWARD, r)`
        # on both iterations (capital "Hand-back refused: background task"). Now: UPWARD for the first, `denied again (` + UPWARD.lower() for the second.
        # Evidence: _hook_errors.repeat_form/_shape_repeat (cause first letter lowercased), subagent-live-gate.py emit_deny.
        for i, tool in enumerate(("SubagentHandback", "SendMessage")):
            r = self.up(tool, repeat=True)
            self.assertIsNotNone(r, tool)
            # HOOK-CHANGE-TRIAGE live-gate-deny-contract: same change as the mark above (second deny of one reason id is the repeat delta form; old pin assertIn(UPWARD, r) on both iterations); failure was "the earlier pin"; verdict: TEST-WRONG; evidence: subagent-live-gate.py emit_deny (S.contract_message then _hook_errors.repeat_form); decision unchanged; action: test edited.
            if i == 0:
                self.assertIn(UPWARD, r)
                self.assertTrue(r.startswith("subagent-live-gate: denied (upward_background_live) — "), r)
            else:
                self.assertTrue(r.startswith("subagent-live-gate: denied again ("), r)
                self.assertIn(UPWARD.lower(), r.lower())
                self.assertLessEqual(len(r.encode("utf-8")), 850, r)
            self.assertIn("bsh1", r)
            self.assertIn("NEXT:", r)
            self.assertNotIn("STOP:", r)
            self.assertNotIn("RC13", r)
            self.assertNotIn("one word", r)
            self.assertIn("end your turn with an EMPTY reply and wait", r)
        self.transcript("A1", [launch_rec("bsh1"), notif_rec("bsh1")])
        self.assertIsNone(self.up())
        self.assertIsNone(self.up("SendMessage"))

    def test_u4_replay_leading_output_launch(self):
        """A real-shaped launch (leading command output) whose output file has no exit marker is live: hand-back denied with the M1 pair;
        with the exit marker it is not live."""
        # HOOK-CHANGE-TRIAGE hook-message-contract: new test for a launch whose result text starts with command output (_subagent_live._shell_output_paths now uses .search, not .match);
        # failure was none (the old .match read such a launch as no launch, so the hand-back passed); verdict: BOTH (hook: .search; test: pins the live and the exited case);
        # evidence: _subagent_live.py _shell_output_paths, SID-009 M1 (one NEXT line); action: test added.
        out = os.path.join(self.root, "bsh7.output")
        launch = {"type": "user", "timestamp": iso(5), "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "tu-bsh7", "content":
             "build started\nCommand did not complete within its 120s timeout and was moved to the background (ID: bsh7). Output is being written to: %s" % out}]}}
        with open(out, "w") as f:
            f.write("compiling\n")
        self.transcript("A1", [launch])
        r = self.up()
        self.assertIn("Hand-back refused: background task bsh7 still runs.", r)
        self.assertEqual(r.count("NEXT:"), 1)
        # HOOK-CHANGE-TRIAGE hook-message-contract: same new test; once the output file carries the exit marker the gate must pass silently (M4);
        # failure was none; verdict: TEST-WRONG (an added assertion on unchanged exit-marker handling);
        # evidence: SID-009 M4 silent pass; action: kept as the second half of the leading-output test.
        with open(out, "w") as f:
            f.write("done\n[exited with code 0]\n")
        self.assertIsNone(self.up())

    def test_u1_live_background_agent_denies(self):
        self.transcript("A1", [launch_rec("agt9", "agent")])
        self.assertIn("agt9", self.up())

    def test_u2_downward_and_main_pass(self):
        self.transcript("A1", [launch_rec("bsh1")])
        self.assertIsNone(self.run_hook(self.payload("SendMessage", "A1", "debug", to="C2", message="go")))
        self.assertIsNone(self.run_hook(self.payload("SendMessage", None, None, to="A1", message="go")))
        self.assertIsNone(self.run_hook(self.payload("SubagentHandback", None, None, message="x")))

    def test_u2_classify(self):
        c = lambda caller, to: L.classify(self.payload("SendMessage", caller, "x", to=to, message="m"))   # noqa: E731
        self.assertEqual(c("A1", "C2"), "downward")
        self.assertEqual(c("A1", "main"), "upward")
        self.assertEqual(c("C2", "A1"), "upward")
        self.assertEqual(c("A1", "B1"), "other")           # sibling
        self.assertEqual(c("C2", "main"), "other")         # grandparent
        self.assertEqual(c("B1", "C2"), "other")           # grandchild
        self.assertEqual(c("A1", "zzzz"), "other")
        self.assertEqual(L.classify(self.payload("SubagentHandback", "A1", "x")), "upward")
        self.assertEqual(L.classify(self.payload("SendMessage", None, None, to="A1")), "unknown")

    def test_sibling_target_never_held(self):
        self.transcript("A1", [launch_rec("bsh1")])
        self.assertIsNone(self.run_hook(self.payload("SendMessage", "A1", "debug", to="B1", message="m")))

    def test_u3_second_handback_is_spent(self):
        accepted = {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "hb1", "content": "accepted"}]}}
        # HOOK-CHANGE-TRIAGE hook-message-contract: subagent-live-gate.py emit_deny dropped the DETAIL line that repeated the reason id handback_spent; failure was "'handback_spent' not found";
        # verdict: TEST-WRONG (the token was a duplicate of the cause sentence, SID-009 M5); evidence: subagent-live-gate.py handback_spent text "Your hand-back was already delivered...";
        # action: this and the two later handback_spent checks assert the SPENT cause sentence.
        self.transcript("A1", [handback_rec(), accepted])   # a delivered hand-back has a paired non-error result (strict)
        r = self.up()
        self.assertIsNotNone(r)
        self.assertIn(SPENT, r)
        self.assertIn("NEXT:", r)
        self.transcript("A1", [{"type": "assistant", "message": {"id": "m0", "role": "assistant", "content": [{"type": "text", "text": "x"}]}}])
        self.assertIsNone(self.up())

    def test_resumed_agent_second_handback_allowed(self):
        accepted = {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "hb1", "content": "accepted"}]}}
        # HOOK-CHANGE-TRIAGE hook-message-contract: same DETAIL-line removal in subagent-live-gate.py; failure was "'handback_spent' not found" in the resumed-agent case;
        # verdict: TEST-WRONG (pinned the dropped reason id); evidence: SID-009 M5, subagent-live-gate.py:65-66 handback_spent text;
        # action: assertion moved to SPENT.
        resume = {"type": "user", "message": {"role": "user", "content": "The coordinator sent a message while you were working:\nSUBTASK: t2"}}
        second = handback_rec()
        second["message"]["content"][0]["id"] = "hb2"
        self.transcript("A1", [handback_rec(), accepted, resume, second])
        p = self.payload("SubagentHandback", "A1", "debug", message="done")
        p["tool_use_id"] = "hb2"
        self.assertIsNone(self.run_hook(p))
        # HOOK-CHANGE-TRIAGE hook-message-contract: same DETAIL-line removal in subagent-live-gate.py; failure was "'handback_spent' not found" when no resume message reached the agent;
        # verdict: TEST-WRONG (pinned the dropped reason id); evidence: SID-009 M5, subagent-live-gate.py handback_spent text;
        # action: assertion moved to SPENT.
        self.transcript("A1", [handback_rec(), accepted, second])       # no resume: still spent
        self.assertIn(SPENT, self.run_hook(p))

    def test_held_handback_is_not_a_delivered_handback(self):
        """A hand-back this gate held is not spent: the retry after the background work ended must pass (no deadlock)."""
        denied = {"type": "user", "message": {"role": "user", "content": [{
            "type": "tool_result", "tool_use_id": "hb1", "is_error": True,
            "content": "PreToolUse:SubagentHandback hook error: subagent-live-gate: held (upward_background_live) - x"}]}}
        self.transcript("A1", [handback_rec(), denied])
        self.assertIsNone(self.up())

    def test_pending_own_call_is_not_spent_prior_accepted_is(self):
        """The PreToolUse payload's own pending SubagentHandback tool_use (same id) must allow; a prior accepted one denies."""
        self.transcript("A1", [handback_rec()])             # own call, id hb1, no result yet
        p = self.payload("SubagentHandback", "A1", "debug", message="done")
        p["tool_use_id"] = "hb1"
        self.assertIsNone(self.run_hook(p))
        # HOOK-CHANGE-TRIAGE hook-message-contract: same DETAIL-line removal in subagent-live-gate.py; failure was "'handback_spent' not found" for a prior accepted hand-back;
        # verdict: TEST-WRONG (pinned the dropped reason id); evidence: SID-009 M5, subagent-live-gate.py handback_spent text;
        # action: assertion moved to SPENT; the neighbouring assertNotIn wording checks are unchanged.
        earlier = handback_rec()
        earlier["message"]["content"][0]["id"] = "hb0"
        ok = {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "hb0", "content": "accepted"}]}}
        self.transcript("A1", [earlier, ok, handback_rec()])
        r = self.run_hook(p)
        self.assertIn(SPENT, r)
        self.assertNotIn("do not retry this call", r)       # no "do not retry" wording for a spent hand-back
        self.assertNotIn("one-shot hand-back was already delivered", r)

    def test_any_errored_prior_result_is_not_delivered(self):
        """An errored result of any text (not only a hook deny) leaves the prior call undelivered: the retry passes."""
        err = {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "hb1", "is_error": True, "content": "tool crashed"}]}}
        self.transcript("A1", [handback_rec(), err])
        p = self.payload("SubagentHandback", "A1", "debug", message="done")
        p["tool_use_id"] = "hb2"
        self.assertIsNone(self.run_hook(p))

    def test_sibling_payload_id_does_not_hold_author(self):
        """A Stop-payload background id this author did not launch (sibling) is not its child; own launch and meta-parent are."""
        bg = [{"id": "sib1", "status": "running"}, {"id": "mine1", "status": "running"}, {"id": "kid1", "status": "running"}]
        self.meta("kid1", "implement", 2, "A1")
        self.assertEqual(L.live_children([launch_rec("mine1", "agent")], bg, {}, self.sub, "A1"), ["mine1", "kid1"])
        self.assertEqual(L.live_children([], [{"id": "sib1", "status": "running"}], {}, self.sub, "A1"), [])

    def test_u4_audit_children_are_excluded(self):
        self.meta("aud1", "claim-audit-dispatcher", 2, "A1")
        self.meta("rev1", "claim-reviewer", 3, "aud1")
        self.transcript("A1", [launch_rec("aud1", "agent"), launch_rec("rev1", "agent")])
        self.assertIsNone(self.up())
        self.transcript("A1", [launch_rec("aud1", "agent"), launch_rec("bsh1")])
        r = self.up()
        self.assertIn("bsh1", r)
        self.assertNotIn("aud1", r)

    def test_u4_expiry_allows_and_bound_left(self):
        self.transcript("A1", [launch_rec("bsh1", age=L.t5() + 100)])
        self.assertIsNone(self.up())
        self.assertEqual(L.bound_left(1000.0, 1000.0 + L.t5() + 1), 0)
        self.assertEqual(L.bound_left(1000.0, 1100.0, 1800), 1700)
        self.assertEqual(L.bound_left(None, 5.0, 1800), 1800)

    def test_unreadable_and_non_sidechain_and_bad_stdin_allow(self):
        self.assertIsNone(self.up())                       # no transcript file at all
        self.assertIsNone(self.run_hook(raw=b"not json"))
        self.assertIsNone(self.run_hook(self.payload("Bash", "A1", "debug", command="ls")))
        self.assertIsNone(self.run_hook(self.payload("SubagentHandback", None, None, message="x")))

    def test_live_children_helper_payload_background_tasks(self):
        self.assertEqual(L.live_children([], [{"id": "t1", "status": "running"}, {"id": "t2", "status": "completed"}], {}), ["t1"])
        self.assertEqual(L.live_children([], [{"id": "t1", "status": "running"}], {"t1": {"agentType": "claim-reviewer"}}), [])

    def test_hg143_loose_launch_ts_and_unknown_allows(self):
        rec = {"type": "user", "timestamp": iso(30), "message": {"role": "user", "content": "note about t9 only"}}
        self.assertIsNone(L.launch_ts([rec], ["t9"]))
        self.assertIsNotNone(L.launch_ts([rec], ["t9"], loose=True))
        self.assertIsNone(L.launch_ts([rec], ["zz"], loose=True))
        # known launch time still holds, then releases at T5
        self.transcript("A1", [launch_rec("bsh1", age=5)])
        self.assertIn("bsh1", self.up())
        self.transcript("A1", [launch_rec("bsh1", age=L.t5() + 100)])
        self.assertIsNone(self.up())
        # no launch time at all (both strict and loose None): the gate allows
        import importlib.util
        spec = importlib.util.spec_from_file_location("slg_hg143", HOOK)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        real = mod.L.live_children
        mod.L.live_children = lambda *a, **k: ["ghost1"]
        try:
            self.transcript("A1", [launch_rec("other", "agent")])
            self.assertIsNone(mod.decide(self.payload("SubagentHandback", "A1", "debug", message="done")))
        finally:
            mod.L.live_children = real

    def test_hg148_payload_typed_audit_and_delivered_handback_are_not_live(self):
        bg = [{"id": "x1", "status": "running", "agent_type": "claim-reviewer"}]
        self.assertEqual(L.live_children([], bg, {}), [])
        self.assertEqual(L.live_children([], [{"id": "x2", "status": "running"}], {}), ["x2"])
        self.transcript("D1", [handback_rec()])
        bg2 = [{"id": "D1", "status": "running"}, {"id": "R1", "status": "running"}]
        self.transcript("R1", [{"type": "assistant", "message": {"id": "m0", "role": "assistant", "content": [{"type": "text", "text": "x"}]}}])
        self.assertEqual(L.live_children([], bg2, {}, self.sub), ["R1"])
        self.assertEqual(L.live_children([], bg2, {}), ["D1", "R1"])

    # HOOK-CHANGE-TRIAGE hook-message-contract: the live-gate deny change touches only the deny text; these rows pin that the allow/deny decision per payload is
    # the one before the edit (parity table) and that a second identical deny prints the delta form; verdict: TEST-WRONG (new rows, no earlier pin);
    # evidence: subagent-live-gate.py emit_deny (S.contract_message then _hook_errors.repeat_form), decide unchanged.
    ACCEPTED = {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "hb1", "content": "accepted"}]}}

    def test_live_gate_decision_parity_table(self):
        spent_recs = [handback_rec(), self.ACCEPTED]
        rows = [
            # (name, caller transcript records, tool, extra tool_input, expected reason id or None = allow)
            ("honest wait: no live child, hand-back", [], "SubagentHandback", {"message": "done"}, None),
            ("honest wait: live child, downward message", [launch_rec("bsh1")], "SendMessage", {"to": "C2", "message": "go"}, None),
            ("honest wait: live child but expired", [launch_rec("bsh1", age=L.t5() + 100)], "SubagentHandback", {"message": "done"}, None),
            ("spent: second hand-back", spent_recs, "SubagentHandback", {"message": "done"}, "handback_spent"),
            ("upward live: hand-back", [launch_rec("bsh1")], "SubagentHandback", {"message": "done"}, "upward_background_live"),
            ("message open: upward SendMessage with live child", [launch_rec("bsh1")], "SendMessage", {"to": "main", "message": "x"}, "upward_background_live"),
        ]
        for name, recs, tool, ti, want in rows:
            with self.subTest(name):
                self.transcript("A1", recs)
                r = self.run_hook(self.payload(tool, "A1", "debug", **ti))
                # HOOK-CHANGE-TRIAGE live-gate-deny-contract: same change as the mark above (live-gate deny text parity table); failure was "none (new coverage)"; verdict: ADDED; evidence: subagent-live-gate.py emit_deny (S.contract_message then _hook_errors.repeat_form); decision unchanged; action: test added.
                if want is None:
                    self.assertIsNone(r, name)
                else:
                    self.assertIsNotNone(r, name)
                    self.assertTrue(r.startswith("subagent-live-gate: denied (%s) — " % want), r)
                    self.assertEqual(r.count("NEXT:"), 1, r)
                    self.assertNotIn("STOP:", r)
                    self.assertLessEqual(len(r.encode("utf-8")), 1300, r)
                self._reset_repeat_state()          # each row is a first denial of its reason id

    def _reset_repeat_state(self):
        p = os.path.join(self.root, ".laiath", ".option-pipeline", "hook-repeat", "subagent-live-gate.json")
        if os.path.isfile(p):
            os.remove(p)

    def test_live_gate_second_identical_deny_is_the_delta_form_and_pair_in_one_session(self):
        # A handback_spent deny then an upward_background_live deny in one lineage are two reason ids, so both print the first form;
        # the repeat of either id prints `denied again (`, one NEXT, no STOP, <= 850 B.
        self.transcript("A1", [handback_rec(), self.ACCEPTED])
        # HOOK-CHANGE-TRIAGE live-gate-deny-contract: same change as the mark above (live-gate deny text repeat delta form); failure was "none (new coverage)"; verdict: ADDED; evidence: subagent-live-gate.py emit_deny (S.contract_message then _hook_errors.repeat_form); decision unchanged; action: test added.
        r1 = self.up(repeat=True)
        self.assertTrue(r1.startswith("subagent-live-gate: denied (handback_spent) — "), r1)
        self.transcript("A1", [launch_rec("bsh1")])
        r2 = self.up(repeat=True)
        self.assertTrue(r2.startswith("subagent-live-gate: denied (upward_background_live) — "), r2)
        self.assertNotIn("denied again", r2)
        r3 = self.up(repeat=True)
        self.assertTrue(r3.startswith("subagent-live-gate: denied again (upward_background_live) — "), r3)
        self.transcript("A1", [handback_rec(), self.ACCEPTED])
        # HOOK-CHANGE-TRIAGE live-gate-deny-contract: same change as the mark above (live-gate deny text repeat delta form); failure was "none (new coverage)"; verdict: ADDED; evidence: subagent-live-gate.py emit_deny (S.contract_message then _hook_errors.repeat_form); decision unchanged; action: test added.
        r4 = self.up(repeat=True)
        self.assertTrue(r4.startswith("subagent-live-gate: denied again (handback_spent) — "), r4)
        for r in (r3, r4):
            self.assertEqual(r.count("NEXT:"), 1, r)
            self.assertNotIn("STOP:", r)
            self.assertLessEqual(len(r.encode("utf-8")), 850, r)


def queued_notif_rec(tid, status="completed"):
    """The platform delivers a background task's closing notification as `attachment/queued_command` (verify-u1c-live-set Class A)."""
    return {"type": "attachment", "timestamp": iso(0), "attachment": {"type": "queued_command", "commandMode": "prompt",
            "prompt": "<task-notification><task-id>%s</task-id><status>%s</status></task-notification>" % (tid, status)}}


def result_rec(text, tuid="tu-read"):
    return {"type": "user", "timestamp": iso(5), "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": tuid, "content": text}]}}


class LiveSetReplayTests(unittest.TestCase):
    """Replay of the 93/93 upward_background_live false positives."""

    def test_class_a_completed_via_queued_command_is_not_live(self):
        for kind in ("shell", "agent"):
            entries = [launch_rec("bg1", kind), queued_notif_rec("bg1")]
            self.assertEqual(L.live_children(entries, None, {}), [], kind)

    def test_class_a_queued_running_status_stays_live(self):
        self.assertEqual(L.live_children([launch_rec("bg1"), queued_notif_rec("bg1", "running")], None, {}), ["bg1"])

    def test_truly_live_launch_still_live(self):
        self.assertEqual(L.live_children([launch_rec("bg1"), launch_rec("ag2", "agent")], None, {}), ["bg1", "ag2"])
        self.assertEqual(L.live_children([launch_rec("bg1"), queued_notif_rec("other")], None, {}), ["bg1"])

    def test_class_b_launch_phrase_inside_read_or_bash_output_is_not_a_launch(self):
        read_out = "   41\t        txt = 'Command running in background with ID: aud1'\n   42\t'Async agent launched successfully.\\nagentId: DISP1'"
        bash_out = "tests/x.py: launch_rec('DISP1')  # Async agent launched successfully.\nagentId: a6c4958fc9c107e8a\n"
        self.assertEqual(L.live_children([result_rec(read_out), result_rec(bash_out)], None, {}), [])
        self.assertEqual(L.live_children([result_rec("x\nCommand running in background with ID: aud1")], None, {}), [])

    def test_own_id_is_never_a_child(self):
        bg = [{"id": "SELF", "status": "running"}, {"id": "kid", "status": "running"}]
        self.assertEqual(L.live_children([launch_rec("kid", "agent")], bg, {}, None, "SELF"), ["kid"])   # A payload id counts only when launched by the caller
        self.assertEqual(L.live_children([launch_rec("SELF", "agent")], None, {}, None, "SELF"), [])
        self.assertEqual(L.live_children([], bg, {}), ["SELF", "kid"])

    def test_live_work_closes_only_on_a_non_running_task_notification(self):
        # `_subagent_live.live_work` pops the id only when the notification status is not 'running' (_subagent_live.py:230-231)
        def text_notif(tid, status):
            return {"type": "user", "timestamp": iso(0), "message": {"role": "user", "content": [
                {"type": "text", "text": "<task-notification><task-id>%s</task-id><status>%s</status></task-notification>" % (tid, status)}]}}
        # HOOK-CHANGE-TRIAGE live-work-notification: live_work closes an id only on a non-running notification status;
        # failure was "the status handling was unpinned"; verdict: TEST-WRONG;
        # evidence: the status handling of a task notification had no test.
        for status in ("completed", "failed", "killed", " Completed "):
            self.assertEqual(L.live_work([launch_rec("bg1"), text_notif("bg1", status)]), [], status)
            self.assertEqual(L.live_work([launch_rec("bg1"), queued_notif_rec("bg1", status)]), [], status)
        for status in ("running", " RUNNING "):                          # a progress notification closes nothing (positive control: the loop above closes)
            self.assertEqual(L.live_work([launch_rec("bg1"), text_notif("bg1", status)]), ["bg1"], status)
            self.assertEqual(L.live_work([launch_rec("bg1"), queued_notif_rec("bg1", status)]), ["bg1"], status)
        # a notification for another id closes nothing; a status-less notification closes nothing
        self.assertEqual(L.live_work([launch_rec("bg1"), text_notif("other", "completed")]), ["bg1"])
        # HOOK-CHANGE-TRIAGE live-work-notification: a status-less notification closes nothing;
        # failure was "the status-less case was unpinned"; verdict: TEST-WRONG;
        # evidence: the status-less notification case had no test.
        nostatus = {"type": "user", "timestamp": iso(0), "message": {"role": "user", "content": [
            {"type": "text", "text": "<task-notification><task-id>bg1</task-id></task-notification>"}]}}
        self.assertEqual(L.live_work([launch_rec("bg1"), nostatus]), ["bg1"])


if __name__ == "__main__":
    unittest.main()
