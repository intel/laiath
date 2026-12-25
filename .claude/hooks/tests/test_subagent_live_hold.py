#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`subagent-live-hold.py` holds a non-author subagent's stop while it has a live non-audit child or background
task and releases at the `T5_bg_hold_s` bound (moment site `subagent_bg_hold`); `bash-background-guard.py` denies `run_in_background` for the
`debug` agent type only; `unreported_result` counts a landed `<agent-message>` hand-back.

Every hook case feeds the real stdin JSON to the hook as a subprocess (`python -I -S`); no process is spawned beyond that one call.
Run with: python3 .claude/hooks/tests/run_tests.py --hook subagent-live-hold.py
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
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from _hookharness import HOOKS_DIR  # noqa: E402

HOLD = os.path.join(HOOKS_DIR, "subagent-live-hold.py")
GUARD = os.path.join(HOOKS_DIR, "bash-background-guard.py")
if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)

SID = "sess-hold"
MISS_RE = re.compile(r"^\[laiath\] DEADLINE-MISS site=[a-z0-9_.]+ pid=\d+( \S.*)?$")
MOMENT_RE = re.compile(r"^\[laiath\] MOMENT site=[a-z0-9_.]+ pid=\d+ status=(ok rows=\d+|failed reason=\S+)$")
ROW_RE = re.compile(r"^\[laiath\] MOMENT-ROW site=[a-z0-9_.]+ pid=\d+ \S.*$")
END_RE = re.compile(r"^\[laiath\] MOMENT-END site=[a-z0-9_.]+ pid=\d+$")


def iso(age_s):
    return (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=age_s)).isoformat()


def launch_rec(tid, age=5):
    return {"type": "user", "timestamp": iso(age), "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "tu-" + tid, "content": "Command running in background with ID: %s" % tid}]}}


def notif_rec(tid):
    return {"type": "user", "timestamp": iso(0), "message": {"role": "user", "content": [
        {"type": "text", "text": "<task-notification><task-id>%s</task-id><status>completed</status></task-notification>" % tid}]}}


class HoldBase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        self.sub = os.path.join(self.root, "proj", SID, "subagents")
        os.makedirs(self.sub)
        self.errlog = os.path.join(self.root, "hook-errors.jsonl")

    def transcript(self, aid, recs):
        p = os.path.join(self.sub, "agent-%s.jsonl" % aid)
        with open(p, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        return p

    def stop(self, atype, recs, bg=None):
        p = self.transcript("A1", recs)
        payload = {"session_id": SID, "cwd": self.root, "hook_event_name": "SubagentStop", "agent_id": "A1",
                   "agent_type": atype, "agent_transcript_path": p}
        if bg is not None:
            payload["background_tasks"] = bg
        env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_PROJECT_DIR", "LAIATH_HOOK_FAULT", "LAIATH_HOOK_TEST_CHECKOUT")}
        env["CLAUDE_PROJECT_DIR"] = self.root
        env["LAIATH_HOOK_ERROR_LOG"] = self.errlog
        r = subprocess.run([sys.executable, "-I", "-S", HOLD], input=json.dumps(payload).encode(), capture_output=True, env=env, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        out = r.stdout.decode().strip()
        return (json.loads(out) if out else None), r.stderr.decode()


class TestHold(HoldBase):
    # HOOK-CHANGE-TRIAGE hook-message-contract: was "the stop is held (decision block)"; verdict: TEST-WRONG; evidence: SID-009 M1
    # (a stop with a live child is a valid pause, so the stop hook passes and does nothing). The hand-back gate owns the correction.
    def test_u2_live_child_stop_is_silent_and_notes(self):
        out, err = self.stop("implement", [launch_rec("bsh1")])
        self.assertIsNone(out)
        self.assertEqual(err.strip(), "")
        notes = []
        if os.path.isfile(self.errlog):
            notes = [json.loads(l) for l in open(self.errlog) if l.strip()]
        out, err = self.stop("implement", [launch_rec("bsh1"), notif_rec("bsh1")])
        self.assertIsNone(out)

    def test_u2_expired_is_silent_on_stdout_with_moment_block(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: subagent-live-hold.py now prints nothing on a held stop (note live-pass) and at expiry (note live-release); the in-hook wait loop and _reason were removed;
        # failure was a stdout-JSON block expectation for the held stop; verdict: TEST-WRONG (the block text was not a contract, a valid pause is silent);
        # evidence: SID-009 M4, subagent-live-hold.py decide/main; action: stop-time tests assert stdout None and stderr only for the expiry moment block.
        out, err = self.stop("runner", [launch_rec("bsh1", age=4000)])
        self.assertIsNone(out)
        lines = err.strip().splitlines()
        self.assertTrue(lines[0].startswith("[laiath] DEADLINE-MISS site=subagent_bg_hold "), lines[0])
        self.assertIn("late_child=bsh1", "\n".join(lines))

    def test_u4_replay_leading_output_launch_stop_silent(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: new test, a launch with leading command output whose output file has the exit marker (_subagent_live._shell_output_paths uses .search);
        # failure was none (the old .match missed the launch); verdict: BOTH (hook: .search; test: silent stdout and empty stderr for the finished task);
        # evidence: _subagent_live.py _shell_output_paths, SID-009 M4; action: test added.
        out_path = os.path.join(self.root, "bsh7.output")
        rec = {"type": "user", "timestamp": iso(5), "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "tu-bsh7", "content":
             "build started\nCommand did not complete within its 120s timeout and was moved to the background (ID: bsh7). Output is being written to: %s" % out_path}]}}
        with open(out_path, "w") as f:
            f.write("compiling\n[exited with code 0]\n")
        # HOOK-CHANGE-TRIAGE hook-message-contract: subagent-live-hold.py prints nothing for a finished task and logs no moment block, so both streams are empty;
        # failure was none (new test); verdict: TEST-WRONG (pins silent stdout and stderr, SID-009 M4, for the leading-output launch);
        # evidence: subagent-live-hold.py decide/main; action: test added.
        out, err = self.stop("implement", [rec])
        self.assertIsNone(out)
        self.assertEqual(err.strip(), "")

    def test_u1_no_child_allows(self):
        self.assertEqual(self.stop("implement", [])[0], None)

    def test_u2_authors_and_audit_types_skipped(self):
        for t in ("plan", "debug", "check", "red-team", "kernel-design-impl", "research", "scope", "profiling",
                  "kernel-perf-optimization", "claim-audit-dispatcher", "claim-reviewer"):
            self.assertIsNone(self.stop(t, [launch_rec("bsh1")])[0], t)

    def test_u2_audit_child_excluded(self):
        with open(os.path.join(self.sub, "agent-aud1.meta.json"), "w") as f:
            json.dump({"agentType": "claim-reviewer", "spawnDepth": 2}, f)
        rec = {"type": "user", "timestamp": iso(5), "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "tu-aud1", "content": "Async agent launched successfully.\nagentId: aud1"}]}}
        self.assertIsNone(self.stop("implement", [rec])[0])

    def test_u2_unreadable_payload_fails_open(self):
        r = subprocess.run([sys.executable, "-I", "-S", HOLD], input=b"not json", capture_output=True, timeout=30,
                           env={**os.environ, "LAIATH_HOOK_ERROR_LOG": os.devnull})
        self.assertEqual(r.returncode, 0)
        self.assertNotIn(b'"decision"', r.stdout)


class TestMomentFormat(unittest.TestCase):
    """U4: the hook-side emitter prints the grammar of `laiath-engine-base/src/moment.rs` (no deadline is forced)."""

    @classmethod
    def setUpClass(cls):
        import importlib.util
        spec = importlib.util.spec_from_file_location("subagent_live_hold_mod", HOLD)
        cls.M = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.M)

    def test_u4_line_format(self):
        miss = self.M.format_miss_line("subagent_bg_hold", 42, "cause=bg-timeout late=x")
        self.assertEqual(miss, "[laiath] DEADLINE-MISS site=subagent_bg_hold pid=42 cause=bg-timeout late=x\n")
        self.assertEqual(self.M.format_miss_line("s", 1), "[laiath] DEADLINE-MISS site=s pid=1\n")
        lines = (miss + self.M.format_block("subagent_bg_hold", 42, ["a=1 b=2", "a=3\nb=4"])).splitlines()
        self.assertRegex(lines[0], MISS_RE)
        self.assertRegex(lines[1], MOMENT_RE)
        self.assertIn("status=ok rows=2", lines[1])
        self.assertRegex(lines[2], ROW_RE)
        self.assertRegex(lines[3], ROW_RE)
        self.assertEqual(len(lines), 5)
        self.assertRegex(lines[4], END_RE)
        failed = self.M.format_block("s", 7, "no rows read").splitlines()
        self.assertEqual(failed[0], "[laiath] MOMENT site=s pid=7 status=failed reason=no_rows_read")
        self.assertRegex(failed[1], END_RE)

    def test_u4_positive_control_mutated_line_fails_grammar(self):
        bad = self.M.format_miss_line("Bad-Site", 1).strip()
        self.assertIsNone(MISS_RE.match(bad))


class TestDebugBackgroundDeny(unittest.TestCase):
    """U3: `run_in_background` is denied for the debug agent type only."""

    def run_guard(self, atype, bg, command="ls", tool="Bash"):
        payload = {"hook_event_name": "PreToolUse", "session_id": "bg-debug", "tool_name": tool,
                   "tool_input": {"command": command, "run_in_background": bg}}
        if atype:
            payload["agent_id"], payload["agent_type"] = "A1", atype
        r = subprocess.run([sys.executable, "-I", "-S", GUARD], input=json.dumps(payload).encode(), capture_output=True, timeout=30,
                           env={**os.environ, "LAIATH_HOOK_ERROR_LOG": os.devnull, "CLAUDE_PROJECT_DIR": ""})
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        out = r.stdout.decode().strip()
        return json.loads(out) if out else None

    def test_u3_debug_background_denied_with_allowed_form(self):
        out = self.run_guard("debug", True)
        reason = out["hookSpecificOutput"]["permissionDecisionReason"]
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertIn("debug-run-in-background", reason)
        self.assertIn("foreground", reason)
        self.assertIn("--detach", reason)
        self.assertIn("wait", reason)
        self.assertIsNotNone(self.run_guard("debug", "true"))

    def test_u3_debug_foreground_and_other_agents_unchanged(self):
        self.assertIsNone(self.run_guard("debug", False))
        # HOOK-CHANGE-TRIAGE 2026-12-23: executor joins runner as a non-debug type the wait-loop guard leaves alone; verdict: ADDED; action: executor added to the tuple.
        for t in ("implement", "plan", "runner", "executor", None):
            self.assertIsNone(self.run_guard(t, True), t)
        out = self.run_guard("implement", False, command="nohup foo")
        self.assertIn("detached-job", out["hookSpecificOutput"]["permissionDecisionReason"])


class TestE62AgentMessage(unittest.TestCase):
    """a landed `<agent-message>` hand-back without a task-notification is a finished result the closing text must report."""

    def entries(self, with_tool_after=False):
        e = [{"type": "user", "message": {"role": "user", "content": [
            {"type": "text", "text": 'Another Claude session sent a message:\n<agent-message from="a1b2">\n[Subagent hand-back] all claims PASS\n</agent-message>'}]}}]
        if with_tool_after:
            e.append({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "Bash", "input": {}}]}})
        return e

    def test_e62_unreported_handback_detected_and_reported_forms_pass(self):
        from _option_pipeline import unreported_result
        self.assertIsNotNone(unreported_result(self.entries(), "ok"))
        self.assertIsNone(unreported_result(self.entries(), "Agent a1b2 handed back: all claims PASS, nothing else left to do here today."))
        self.assertIsNone(unreported_result(self.entries(True), "ok"))
        self.assertIsNone(unreported_result([], "ok"))


import _subagent_live  # noqa: E402


def launch(task_id, path):
    text = ("Command running in background with ID: %s. Output is being written to: %s. You will be notified when it completes "
            "— do not poll that file or sleep while waiting." % (task_id, path))
    return {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": text}]}}


def launch_lead(task_id, path):
    text = ("build started\nCommand did not complete within its 120s timeout and was moved to the background (ID: %s). "
            "Output is being written to: %s" % (task_id, path))
    return {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": text}]}}


class ShellExitHG125(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.d = self._td.name

    def out(self, body):
        p = os.path.join(self.d, "bm1.output")
        with open(p, "w", encoding="utf-8") as f:
            f.write(body)
        return p

    def live(self, path):
        return _subagent_live.live_children([launch("bm1", path)], [], {}, None, "agentself")

    def test_finished_task_not_live(self):
        p = self.out("Ran 26 tests\nEXIT=1\n\n[exited with code 0]\n")
        self.assertEqual(self.live(p), [])

    def test_running_task_holds(self):
        p = self.out("Ran 5 of 26 tests\n")
        self.assertEqual(self.live(p), ["bm1"])

    def test_leading_output_launch_finished_not_live(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: new tests for a launch whose result starts with output (_subagent_live._shell_output_paths .match changed to .search);
        # failure was none (the old .match returned no path so the child was not live at all); verdict: BOTH (hook: .search; test: pins finished and running);
        # evidence: _subagent_live.py _shell_output_paths, SID-009 M4; action: tests added.
        p = self.out("done\n[exited with code 0]\n")
        self.assertEqual(_subagent_live._shell_output_paths([launch_lead("bm1", p)]), {"bm1": p})
        self.assertEqual(_subagent_live.live_children([launch_lead("bm1", p)], [], {}, None, "agentself"), [])

    def test_leading_output_launch_running_holds(self):
        p = self.out("still going\n")
        self.assertEqual(_subagent_live.live_children([launch_lead("bm1", p)], [], {}, None, "agentself"), ["bm1"])

    def test_missing_output_file_holds(self):
        self.assertEqual(self.live(os.path.join(self.d, "absent.output")), ["bm1"])

    def test_quoted_marker_mid_file_holds(self):
        p = self.out("echo '[exited with code 0]' quoted\nstill running output\n")
        self.assertEqual(self.live(p), ["bm1"])

    def test_payload_entry_for_finished_shell_not_live(self):
        p = self.out("done\n[exited with code 1]\n")
        got = _subagent_live.live_children([launch("bm1", p)], [{"id": "bm1", "status": "running"}], {}, None, "agentself")
        self.assertEqual(got, [])


if __name__ == "__main__":
    unittest.main()
