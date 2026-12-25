#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""RC16 / a subagent sends a message or hands back ONLY to its own dispatcher (`agent-message-topology-gate.py`).

Every case feeds the real PreToolUse stdin JSON to the hook as a subprocess (`python -I -S`). The dispatcher (parent) of a caller is read
from `<session transcript minus .jsonl>/subagents/agent-<id>.meta.json` (`parentAgentId`, `spawnDepth`), the only place the platform
records it (the PreToolUse payload carries `agent_id`, `agent_type`, `transcript_path` and no parent field).

Run with: python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_agent_message_topology.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)
from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "agent-message-topology-gate.py")
SEAT_HOOK = os.path.join(HOOKS_DIR, "claim-seat-isolation.py")
SID = "sess-topology"


class Topo(unittest.TestCase):
    """A session tree: A1 (depth 1, parent main) -> D2 (depth 2, parent A1) -> R3 (depth 3, parent D2); B1 is a second depth-1 agent."""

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
        self.meta("D2", "claim-audit-dispatcher", 2, "A1")
        self.meta("R3", "claim-reviewer", 3, "D2")

    def meta(self, aid, typ, depth, parent=None):
        m = {"agentType": typ, "spawnDepth": depth}
        if parent:
            m["parentAgentId"] = parent
        with open(os.path.join(self.sub, "agent-%s.meta.json" % aid), "w") as f:
            json.dump(m, f)

    def payload(self, tool, caller=None, ctype=None, **ti):
        p = {"session_id": SID, "cwd": self.root, "hook_event_name": "PreToolUse", "tool_name": tool, "transcript_path": self.tp,
             "tool_input": ti}
        if caller:
            p["agent_id"], p["agent_type"] = caller, ctype
        return p

    def run_hook(self, payload=None, raw=None, hook=HOOK):
        env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_PROJECT_DIR", "LAIATH_HOOK_FAULT", "LAIATH_HOOK_TEST_CHECKOUT")}
        env["CLAUDE_PROJECT_DIR"] = self.root
        env["LAIATH_HOOK_ERROR_LOG"] = self.errlog
        data = raw if raw is not None else json.dumps(payload).encode()
        r = subprocess.run([sys.executable, "-I", "-S", hook], input=data, capture_output=True, env=env, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        out = r.stdout.decode().strip()
        if out:
            # HOOK-CHANGE-TRIAGE hook-message-contract: agent-message-topology-gate.py dropped the user-only systemMessage companion on a deny;
            # failure was "'RULE RC16:' not found in 'agent-message-topology-gate: denied (...)"; verdict: TEST-WRONG (new assertion: no systemMessage);
            # evidence: SID-009 M3; action: test edited.
            self.assertNotIn("systemMessage", json.loads(out))
        return json.loads(out).get("hookSpecificOutput", {}).get("permissionDecisionReason") if out else None

    def send(self, to, caller=None, ctype=None):
        return self.run_hook(self.payload("SendMessage", caller, ctype, to=to, message="hi"))

    def allow(self, to, caller=None, ctype=None):
        self.assertIsNone(self.send(to, caller, ctype), (to, caller))

    def deny(self, to, caller=None, ctype=None):
        r = self.send(to, caller, ctype)
        self.assertIsNotNone(r, (to, caller))
        self.assertIn("agent-message-topology-gate: denied", r)
        # HOOK-CHANGE-TRIAGE hook-message-contract: agent-message-topology-gate.py no longer prints the rule-card RC16 sentence (M5/M6: the deny text states the rule and a NEXT);
        # failure was "'RULE RC16:' not found in 'agent-message-topology-gate: denied (not_in_chain) ..."; verdict: TEST-WRONG (RULE line is optional in M1);
        # evidence: SID-009 M1/M6; action: test edited, M1 shape (reason id, NEXT, STOP) asserted instead.
        self.assertRegex(r, r"denied \(\w+\) ")
        self.assertIn("NEXT:", r)
        self.assertIn("STOP:", r)
        return r


class TestHonest(Topo):
    def test_depth1_author_to_main_allowed(self):
        for name in ("main", "Main", "team-lead", "user"):
            self.allow(name, "A1", "debug")

    def test_depth2_dispatcher_to_its_author_allowed_by_id_and_prefixed_id(self):
        self.allow("A1", "D2", "claim-audit-dispatcher")
        self.allow("agent-A1", "D2", "claim-audit-dispatcher")

    def test_main_to_its_children_allowed(self):
        self.allow("A1")
        self.allow("agent-B1")
        self.allow("main")

    def test_main_to_unresolvable_id_allowed_the_gate_cannot_prove_a_skip(self):
        self.allow("aunknownid1234567")

    def test_handback_without_recipient_allowed_at_every_depth(self):
        for aid, t in (("A1", "debug"), ("D2", "claim-audit-dispatcher"), ("R3", "claim-reviewer")):
            self.assertIsNone(self.run_hook(self.payload("SubagentHandback", aid, t, message="report")))

    def test_handback_with_recipient_equal_to_the_dispatcher_allowed(self):
        self.assertIsNone(self.run_hook(self.payload("SubagentHandback", "D2", "claim-audit-dispatcher", message="r", to="A1")))
        self.assertIsNone(self.run_hook(self.payload("SubagentHandback", "A1", "debug", message="r", to="main")))

    def test_main_handback_call_allowed(self):
        self.assertIsNone(self.run_hook(self.payload("SubagentHandback", message="x")))

    def test_other_tools_are_silent(self):
        self.assertIsNone(self.run_hook(self.payload("Bash", "A1", "debug", command="echo ok")))


class TestViolations(Topo):
    def test_depth1_author_to_sibling_denied(self):
        self.deny("B1", "A1", "debug")

    def test_depth1_author_to_its_own_child_allowed_downward(self):
        self.allow("D2", "A1", "debug")
        self.allow("agent-D2", "A1", "debug")

    def test_every_author_type_implement_runner_may_message_own_child_not_sibling(self):
        for i, typ in enumerate(("red-team", "check", "kernel-design-impl", "plan", "debug", "kernel-perf-optimization", "profiling",
                                 "scope", "research", "implement", "runner")):
            cid, kid = "P%d" % i, "K%d" % i
            self.meta(cid, typ, 1)
            self.meta(kid, "runner", 2, cid)
            self.allow(kid, cid, typ)
            self.allow("main", cid, typ)
            self.deny("B1", cid, typ)
            self.deny("D2", cid, typ)       # a child of another depth-1 agent
            self.deny("agent-R3", cid, typ)  # a grandchild of A1, unrelated to cid

    def test_depth2_dispatcher_to_main_skips_its_author_denied(self):
        r = self.deny("main", "D2", "claim-audit-dispatcher")
        self.assertIn("A1", r)            # the deny names the allowed target (its own dispatcher)

    def test_depth2_dispatcher_to_other_depth1_agent_denied(self):
        self.deny("B1", "D2", "claim-audit-dispatcher")

    def test_grandchild_of_sender_denied(self):
        self.deny("R3", "A1", "debug")

    def test_depth2_to_parent_allowed_upward_and_child_downward(self):
        self.allow("A1", "D2", "claim-audit-dispatcher")
        self.allow("R3", "D2", "claim-audit-dispatcher")

    def test_depth3_to_grandparent_denied(self):
        self.deny("A1", "R3", "claim-reviewer")

    def test_depth3_to_main_denied(self):
        self.deny("main", "R3", "claim-reviewer")

    def test_unknown_target_meta_denied_for_a_subagent(self):
        self.deny("aunknownid1234567", "A1", "debug")

    def test_subagent_broadcast_or_type_name_or_missing_target_denied(self):
        for to in ("*", "debug", "claim-reviewer", "laiath:plan"):
            self.deny(to, "A1", "debug")
        r = self.run_hook(self.payload("SendMessage", "A1", "debug", message="hi"))
        self.assertIsNotNone(r)

    def test_main_to_a_grandchild_skips_a_level_denied(self):
        self.deny("D2")
        self.deny("agent-R3")

    def test_handback_with_a_recipient_that_is_not_the_dispatcher_denied(self):
        for aid, t, to in (("D2", "claim-audit-dispatcher", "main"), ("A1", "debug", "B1"), ("R3", "claim-reviewer", "A1")):  # not chain members
            r = self.run_hook(self.payload("SubagentHandback", aid, t, message="r", to=to))
            self.assertIsNotNone(r, (aid, to))
            # HOOK-CHANGE-TRIAGE hook-message-contract: same RULE-line removal as Topo.deny; verdict: TEST-WRONG; evidence: SID-009 M1; action: test edited.
            self.assertIn("NEXT:", r)

    def test_seat_isolation_still_denies_a_seat_send_to_its_own_dispatcher(self):
        # the topology gate allows seat -> dispatcher (that is the dispatcher relation); the seat hook denies every seat send, as before
        self.assertIsNone(self.send("D2", "R3", "claim-reviewer"))
        r = self.run_hook(self.payload("SendMessage", "R3", "claim-reviewer", to="D2", message="x"), hook=SEAT_HOOK)
        self.assertIsNotNone(r)
        self.assertIn("seat_send", r)


class TestUnknownParent(Topo):
    def test_caller_without_meta_fails_closed_for_every_target(self):
        for to in ("main", "A1", "B1"):
            r = self.deny(to, "Zghost", "debug")
            self.assertIn("dispatcher", r)

    def test_caller_meta_with_depth_gt1_and_no_parent_is_unknown_and_denied(self):
        self.meta("Q2", "debug", 2)
        self.deny("main", "Q2", "debug")

    def test_no_transcript_path_fails_closed_for_a_subagent_and_open_for_main(self):
        p = self.payload("SendMessage", "A1", "debug", to="main", message="hi")
        del p["transcript_path"]
        r = self.run_hook(p)
        self.assertIsNotNone(r)
        pm = self.payload("SendMessage", to="A1", message="hi")
        del pm["transcript_path"]
        self.assertIsNone(self.run_hook(pm))

    def test_malformed_or_empty_stdin_fails_open_with_a_hook_error_record(self):
        self.assertIsNone(self.run_hook(raw=b"{not json"))
        self.assertIsNone(self.run_hook(raw=b""))


class TestRegistration(unittest.TestCase):
    def test_settings_entry_is_exec_form_for_both_tools(self):
        with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
            s = json.load(f)
        hits = [h for g in s["hooks"]["PreToolUse"] for h in g["hooks"]
                if any(str(a).endswith("agent-message-topology-gate.py") for a in h.get("args", []))]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["command"], "python")
        self.assertEqual(hits[0]["args"][:2], ["-I", "-S"])
        groups = [g for g in s["hooks"]["PreToolUse"] if hits[0] in g["hooks"]]
        self.assertEqual(len(groups), 1)
        self.assertEqual(sorted(groups[0]["matcher"].split("|")), ["SendMessage", "SubagentHandback"])

    def test_rc16_card_line_names_the_hook_and_agents_md_carries_it(self):
        with open(os.path.join(HOOKS_DIR, "_rule_card.json"), encoding="utf-8") as f:
            card = json.load(f)
        ln = next(x for x in card["lines"] if x["id"] == "RC16")
        self.assertEqual(ln["enforcer"], ".claude/hooks/agent-message-topology-gate.py")
        self.assertTrue(os.path.isfile(os.path.join(REPO_ROOT, ln["enforcer"])))
        with open(os.path.join(REPO_ROOT, "AGENTS.md"), encoding="utf-8") as f:
            self.assertIn("RC16 [sub] [agent-message-topology-gate] " + ln["text"], f.read())

    def test_claude_md_hierarchy_bullet_states_the_rule(self):
        with open(os.path.join(REPO_ROOT, "CLAUDE.md"), encoding="utf-8") as f:
            t = f.read()
        self.assertIn("Messages follow the dispatch chain", t)
        self.assertIn("held", t)
        self.assertIn("no background work live", t)
        self.assertIn("agent-message-topology-gate", t)


if __name__ == "__main__":
    unittest.main()
