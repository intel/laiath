#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Runtime tests for claim reviewer-launch denial (audit-recursion-guard Step D) and seat isolation (claim-seat-isolation.py).

Every case feeds the real PreToolUse stdin JSON to the hook as a subprocess (`python -I -S`), as the platform does, and reads raw stdout.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
HOOKS = os.path.dirname(os.path.dirname(HERE))
GUARD = os.path.join(HOOKS, "audit-recursion-guard.py")
SEAT_HOOK = os.path.join(HOOKS, "claim-seat-isolation.py")


def run(hook, payload):
    p = subprocess.run([sys.executable, "-I", "-S", hook], input=json.dumps(payload).encode(), capture_output=True, timeout=30)
    out = p.stdout.decode()
    assert p.returncode == 0, p.stderr.decode()
    if not out.strip():
        return None
    return json.loads(out)["hookSpecificOutput"]["permissionDecision"], out


def agent(tool, target, **extra):
    return {"session_id": "s-seat", "cwd": os.getcwd(), "hook_event_name": "PreToolUse", "tool_name": tool,
            "tool_input": {"subagent_type": target, "prompt": "x"}, **extra}


class TestReviewerLaunch(unittest.TestCase):
    def deny(self, payload):
        r = run(GUARD, payload)
        self.assertIsNotNone(r, payload)
        self.assertEqual(r[0], "deny")
        return r[1]

    def test_main_agent_and_task_denied(self):
        for tool in ("Agent", "Task"):
            self.assertIn("caller 'main'", self.deny(agent(tool, "claim-reviewer")))

    # HOOK-CHANGE-TRIAGE 2026-12-23: the `executor` agent type joins the `runner` rows (a non-author leaf type: no Agent tool, may dispatch nothing); failure was "none (new coverage)"; verdict: ADDED; evidence: .claude/agents/executor.md tools line, claim_schema.json author_agents; action: executor added next to runner.
    def test_every_author_and_other_subagent_denied(self):
        for t in ("debug", "check", "plan", "red-team", "research", "implement", "runner", "executor", "claim-reviewer", "task-done-audit"):
            self.deny(agent("Agent", "claim-reviewer", agent_id="a1", agent_type=t))

    def test_prefixed_or_cased_name_denied_for_main(self):
        for name in ("laiath:claim-reviewer", "Claim-Reviewer", " claim-reviewer ", "plugin:CLAIM-REVIEWER"):
            self.deny(agent("Agent", name))

    def test_dispatcher_still_allowed(self):
        self.assertIsNone(run(GUARD, agent("Agent", "claim-reviewer", agent_id="d1", agent_type="claim-audit-dispatcher")))

    def test_other_tools_do_not_start_a_reviewer_through_this_guard(self):
        # documented gap: Skill / Workflow / TaskCreate are not matched by the guard; SendMessage is covered by claim-seat-isolation
        for tool in ("Skill", "Workflow", "TaskCreate"):
            self.assertIsNone(run(GUARD, {"session_id": "s", "tool_name": tool, "tool_input": {"subagent_type": "claim-reviewer"}}))


class TestSeatIsolation(unittest.TestCase):
    def seat(self, tool, ti):
        return {"session_id": "s-seat", "cwd": os.getcwd(), "tool_name": tool, "tool_input": ti, "agent_id": "seat1", "agent_type": "claim-reviewer"}

    def test_seat_reads_of_other_seats_and_ledger_denied(self):
        cases = [
            ("Read", {"file_path": "/home/u/.claude/projects/p/sess/subagents/agent-a43ff.jsonl"}),
            ("Read", {"file_path": "/home/u/.claude/projects/p/sess/subagents/agent-a43ff.meta.json"}),
            ("Read", {"file_path": "/tmp/claude-1000/p/sess/tasks/ad432e7cc.output"}),
            ("Read", {"file_path": ".laiath/.claim-ledger/ledger.jsonl"}),
            ("Read", {"file_path": "telemetry_local/events.ndjson"}),
            ("Grep", {"pattern": "verdict", "path": ".laiath/.claim-ledger"}),
            ("Glob", {"pattern": "**/subagents/agent-*.jsonl"}),
            ("Bash", {"command": "cat /home/u/.claude/projects/p/sess/subagents/agent-a1.jsonl | head"}),
            ("Bash", {"command": "grep claim.verdict .laiath/telemetry/events.ndjson"}),
            ("Bash", {"command": "ls .laiath/.claim-ledger/blocks"}),
        ]
        for tool, ti in cases:
            with self.subTest(tool=tool, ti=ti):
                r = run(SEAT_HOOK, self.seat(tool, ti))
                self.assertIsNotNone(r)
                self.assertEqual(r[0], "deny")

    def test_seat_ordinary_evidence_reads_allowed(self):
        for tool, ti in (("Read", {"file_path": ".claude/hooks/audit-recursion-guard.py"}),
                         ("Grep", {"pattern": "Step D", "path": ".claude/hooks"}),
                         ("Bash", {"command": "python3 -m py_compile .claude/hooks/audit-recursion-guard.py"})):
            self.assertIsNone(run(SEAT_HOOK, self.seat(tool, ti)))

    def test_seat_grep_pattern_and_test_fixture_dirs_not_false_positive(self):
        for cmd in ('git grep -n "events.ndjson" -- .claude/hooks/tests/',
                    "grep -rn -e '.laiath/telemetry' .claude/hooks",
                    "rg --glob '*.py' telemetry_local .claude/hooks",
                    "ls -la .claude/hooks/tests/claim_audit/.laiath/telemetry/",
                    "git grep -n .claim-ledger -- docs && echo ok"):
            self.assertIsNone(run(SEAT_HOOK, self.seat("Bash", {"command": cmd})), cmd)

    def test_seat_grep_with_protected_path_operand_or_other_command_still_denied(self):
        for cmd in ("grep foo .laiath/telemetry/events.ndjson",
                    "git grep -n foo -- .laiath/.claim-ledger",
                    "grep -r x .claim-ledger; ls",
                    "cat events.ndjson | grep foo",
                    "python3 -c \"open('.laiath/telemetry/x')\"",
                    "ls .claude/hooks/tests/../../../.laiath/telemetry/events.ndjson",
                    "echo 'unbalanced .laiath/telemetry/"):
            self.assertEqual(run(SEAT_HOOK, self.seat("Bash", {"command": cmd}))[0], "deny", cmd)

    def test_grep_exclude_dir_value_is_not_a_read(self):
        for cmd in ("grep -rln x .laiath --exclude-dir=.claim-ledger 2>/dev/null | head -n 50",
                    "grep --exclude-dir=.claim-ledger -rn x .laiath",
                    "egrep -rn x . --exclude-dir=.claim-ledger",
                    "grep -rn .claim-ledger . --exclude-dir=.claim-ledger",
                    "grep -rn x . --exclude=agent-a.jsonl",
                    "grep -rn x . --exclude-dir=.claim-ledger --exclude=agent-b.jsonl"):
            # HOOK-CHANGE-TRIAGE 2026-11-30 claim-seat-isolation: claim-seat-isolation.py stops reading an attached grep --exclude/--exclude-dir value as an operand; failure was "none (new coverage)"; verdict: ADDED; evidence: this test only adds assertions, no old one changed; action: test added.
            self.assertIsNone(run(SEAT_HOOK, self.seat("Bash", {"command": cmd})), cmd)

    def test_grep_exclude_value_does_not_hide_a_protected_operand(self):
        for cmd in ("grep -rn x .laiath --exclude-dir .claim-ledger",
                    "grep -rn x .claim-ledger --exclude-dir=y",
                    "grep -rn x --exclude-dir=y .claim-ledger",
                    "grep -rn x . --exclude-from=.claim-ledger/x",
                    "grep -rn x -- --exclude-dir=.claim-ledger",
                    "grep -rn x --exclude-dir=y -- .claim-ledger",
                    "grep -rn -e --exclude-dir=.claim-ledger .claim-ledger",
                    "grep -rn x . -f --exclude-dir=.claim-ledger",
                    "grep -rn x . --exclude-dir; cat .claim-ledger/a",
                    "grep -rn x . --exclude-dir | cat .claim-ledger/a",
                    "grep -rn x . --exclude-dir && cat .claim-ledger/a",
                    "grep -rn x . --exclude-dir=y\ncat .claim-ledger/a"):
            # HOOK-CHANGE-TRIAGE 2026-11-30 claim-seat-isolation: claim-seat-isolation.py exempts only the attached grep exclude value, so these stay denied; failure was "none (new coverage)"; verdict: ADDED; evidence: this test only adds assertions, no old one changed; action: test added.
            self.assertEqual(run(SEAT_HOOK, self.seat("Bash", {"command": cmd}))[0], "deny", cmd)

    def test_grep_exclude_value_that_expands_is_still_scanned(self):
        for cmd in ('grep -rn x . --exclude="$(cat .laiath/.claim-ledger/a >&2)"',
                    'grep -rn x . "--exclude-dir=$(cat .claim-ledger/a)"',
                    'grep -rn x . --exclude-dir="$(cat .claim-ledger/y)"',
                    'grep -rn x . --exclude-dir="`cat .claim-ledger/y`"',
                    'grep -rn x . --exclude=`cat .claim-ledger/a`'):
            # HOOK-CHANGE-TRIAGE 2026-12-01 claim-seat-isolation: claim-seat-isolation.py exempts an attached grep exclude value only when it holds no $ or backtick; failure was "none (new coverage)"; verdict: ADDED; evidence: this test only adds assertions, no old one changed; action: test added.
            self.assertEqual(run(SEAT_HOOK, self.seat("Bash", {"command": cmd}))[0], "deny", cmd)
        for cmd in ("grep -rn x . --exclude-dir=.claim-ledger", "grep -rn x . --exclude=*.log --exclude-dir=node_modules"):
            # HOOK-CHANGE-TRIAGE 2026-12-01 claim-seat-isolation: claim-seat-isolation.py keeps a literal attached exclude value exempt; failure was "none (new coverage)"; verdict: ADDED; evidence: this test only adds assertions, no old one changed; action: test added.
            self.assertIsNone(run(SEAT_HOOK, self.seat("Bash", {"command": cmd})), cmd)

    def test_exclude_exemption_is_limited_to_gnu_grep_heads_and_attached_form(self):
        for cmd in ("cat .claim-ledger/a",
                    "find . -path .claim-ledger -prune",
                    "rsync --exclude=.claim-ledger a b",
                    "git grep -n x --exclude-dir=.claim-ledger",
                    "rg -n x --exclude-dir=.claim-ledger",
                    "rg -rn x --exclude-dir .claim-ledger",
                    "ag x --exclude-dir=.claim-ledger"):
            # HOOK-CHANGE-TRIAGE 2026-11-30 claim-seat-isolation: claim-seat-isolation.py applies the exemption to grep, egrep, fgrep and ugrep only; failure was "none (new coverage)"; verdict: ADDED; evidence: this test only adds assertions, no old one changed; action: test added.
            self.assertEqual(run(SEAT_HOOK, self.seat("Bash", {"command": cmd}))[0], "deny", cmd)
        for cmd in ("grep --exclude-dir .claim-ledger -rn x .laiath", "grep -rn x . --exclude-dir",
                    "grep -rn 'events.ndjson' .claude/hooks --exclude-dir=y"):
            # HOOK-CHANGE-TRIAGE 2026-11-30 claim-seat-isolation: claim-seat-isolation.py leaves these base-allowed lines allowed; failure was "none (new coverage)"; verdict: ADDED; evidence: this test only adds assertions, no old one changed; action: test added.
            self.assertIsNone(run(SEAT_HOOK, self.seat("Bash", {"command": cmd})), cmd)

    def test_non_seat_callers_unaffected_by_read_rule(self):
        for ident in ({}, {"agent_id": "a1", "agent_type": "debug"}):
            p = {"session_id": "s", "cwd": os.getcwd(), "tool_name": "Read", "tool_input": {"file_path": ".laiath/.claim-ledger/x"}, **ident}
            self.assertIsNone(run(SEAT_HOOK, p))

    def test_seat_meta_type_resolves_when_payload_has_no_agent_type(self):
        with tempfile.TemporaryDirectory() as d:
            sub = os.path.join(d, "sess", "subagents")
            os.makedirs(sub)
            open(os.path.join(sub, "agent-seatX.jsonl"), "w").close()
            with open(os.path.join(sub, "agent-seatX.meta.json"), "w") as f:
                json.dump({"agentType": "claim-reviewer"}, f)
            p = {"session_id": "s", "cwd": os.getcwd(), "tool_name": "Read", "tool_input": {"file_path": "a/subagents/agent-o.jsonl"},
                 "transcript_path": os.path.join(sub, "agent-seatX.jsonl")}
            self.assertEqual(run(SEAT_HOOK, p)[0], "deny")

    def test_seat_send_message_denied(self):
        self.assertEqual(run(SEAT_HOOK, self.seat("SendMessage", {"to": "main", "message": "verdict"}))[0], "deny")

    def test_send_message_to_reviewer_seat_denied_for_main_and_authors(self):
        with tempfile.TemporaryDirectory() as d:
            sess = os.path.join(d, "sess")
            sub = os.path.join(sess, "subagents")
            os.makedirs(sub)
            with open(os.path.join(sub, "agent-seatY.meta.json"), "w") as f:
                json.dump({"agentType": "claim-reviewer"}, f)
            with open(os.path.join(sub, "agent-authZ.meta.json"), "w") as f:
                json.dump({"agentType": "debug"}, f)
            tp = sess + ".jsonl"
            for who in ({}, {"agent_id": "a1", "agent_type": "debug"}):
                for to in ("seatY", "agent-seatY", "claim-reviewer"):
                    p = {"session_id": "s", "cwd": os.getcwd(), "tool_name": "SendMessage", "tool_input": {"to": to, "message": "m"},
                         "transcript_path": tp, **who}
                    self.assertEqual(run(SEAT_HOOK, p)[0], "deny", (who, to))
            ok = {"session_id": "s", "cwd": os.getcwd(), "tool_name": "SendMessage", "tool_input": {"to": "authZ", "message": "m"}, "transcript_path": tp}
            self.assertIsNone(run(SEAT_HOOK, ok))

    def test_malformed_payload_fails_open(self):
        # the hook records the unparsable stdin as a hook error; point the record at a temp log, never the live one.
        with tempfile.TemporaryDirectory() as tmp:
            log = os.path.join(tmp, "hook-errors.jsonl")
            env = dict(os.environ, LAIATH_HOOK_ERROR_LOG=log)
            p = subprocess.run([sys.executable, "-I", "-S", SEAT_HOOK], input=b"not json", capture_output=True, timeout=30, env=env)
            self.assertEqual(p.returncode, 0)
            self.assertNotIn("permissionDecision", p.stdout.decode())
            with open(log, encoding="utf-8") as f:
                self.assertIn("JSONDecodeError", f.read())


if __name__ == "__main__":
    unittest.main()
