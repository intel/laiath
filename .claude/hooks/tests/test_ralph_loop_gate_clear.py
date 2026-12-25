#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""ralph-loop: every check agent may stop only once it recorded a verdict in its run."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
HOOK = os.path.join(HERE, "..", "ralph-loop.py")
REPO = Path(HERE).resolve().parents[2]
sys.path.insert(0, str(REPO / ".laiath" / "scripts"))
import check_verdict  # noqa: E402

T0 = datetime(2026, 10, 15, 12, 0, 0, tzinfo=timezone.utc)


def iso(d):
    return d.isoformat().replace("+00:00", "Z")


class T(unittest.TestCase):
    def run_hook(self, prompt="CHECK-MODE: review abc1234", message="done", record_at=1,
                 transcript=True, verify=None, handback=None, record_dir="t",
                 event="SubagentStop", agent_type="check", stop_hook_active=False,
                 git=True, current_task=True, state=None):
        """record_at: seconds after agent start (None = no record)."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            if git:
                (root / ".git").mkdir()
            td = root / ".laiath" / "tasks" / "t"
            td.mkdir(parents=True)
            if current_task:
                (root / ".laiath" / ".current-task").write_text(".laiath/tasks/t")
            if state is not None:
                (root / ".laiath" / ".ralph-state.json").write_text(json.dumps(state))
            if verify:
                (root / ".laiath" / "worktree.yaml").write_text("verify:\n  - " + verify + "\n")
            if record_at is not None:
                rec = {"ts": iso(T0 + timedelta(seconds=record_at)), "mode": "review",
                       "sha": "abc1234", "verdict": "not_clear", "reason": "x" * 20}
                rd = root / ".laiath" / "tasks" / record_dir
                rd.mkdir(parents=True, exist_ok=True)
                (rd / check_verdict.FILE).write_text(json.dumps(rec) + "\n")
            payload = {"hook_event_name": event, "agent_type": agent_type,
                       "agent_id": "a1", "cwd": str(root), "last_assistant_message": message}
            if stop_hook_active:
                payload["stop_hook_active"] = True
            if transcript:
                tp = root / "agent.jsonl"
                lines = [{"type": "user", "timestamp": iso(T0), "message": {"content": prompt}}]
                if handback is not None:
                    lines.append({"timestamp": iso(T0 + timedelta(seconds=2)), "message": {"content": [
                        {"type": "tool_use", "name": "SubagentHandback", "input": {"message": handback}}]}})
                tp.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
                payload["agent_transcript_path"] = str(tp)
            r = subprocess.run([sys.executable, HOOK], input=json.dumps(payload),
                               capture_output=True, text=True, encoding="utf-8")
            return r.stdout

    def blocked(self, out):
        return '"block"' in out

    def test_no_record_blocks(self):
        out = self.run_hook(record_at=None)
        self.assertTrue(self.blocked(out))
        parsed = json.loads(out)
        reason = parsed["reason"]  # full recovery text lives in `reason`
        self.assertNotIn(check_verdict.RECORD_HINT, parsed["systemMessage"])  # notice carries no recovery
        self.assertLess(len(parsed["systemMessage"]), 200)
        self.assertIn("RECORD_HINT in .laiath/scripts/check_verdict.py", reason)
        self.assertIn("fix-loop-cap", reason)
        self.assertIn("record escalate", check_verdict.RECORD_HINT.replace("and record escalate", "record escalate"))
        self.assertIn(".laiath/tasks/t", reason)
        self.assertIn("abc1234", reason)

    def test_recorded_verdict_emits_no_context(self):
        out = self.run_hook(record_at=1)
        self.assertNotIn("additionalContext", out)
        self.assertEqual(out.strip(), "")

    def test_allow_exits_silent(self):
        # every allow exit of ralph-loop.py main except max-iterations prints no hookSpecificOutput:
        # non-SubagentStop event, non-check agent, no repo root, no current task,
        # stop_hook_active with the blocked fingerprint, recorded verdict (with/without verify)
        fp = "a1:" + hashlib.sha256(b"done").hexdigest()
        cases = (
            {"event": "Stop"},
            {"agent_type": "implement"},
            {"git": False},
            {"current_task": False},
            {"stop_hook_active": True, "record_at": None,
             "state": {"task": ".laiath/tasks/t", "iteration": 1, "last_blocked_fingerprint": fp}},
            {"record_at": 1},
            {"record_at": 1, "verify": "exit 0"},
        )
        for kw in cases:
            with self.subTest(kw=kw):
                out = self.run_hook(**kw)
                self.assertNotIn("hookSpecificOutput", out)
                self.assertFalse(self.blocked(out))

    def test_record_allows_any_verdict(self):
        self.assertFalse(self.blocked(self.run_hook(record_at=1)))

    def test_record_in_other_task_blocks(self):
        out = self.run_hook(record_at=1, record_dir="other")
        self.assertTrue(self.blocked(out))
        reason = json.loads(out)["reason"]
        self.assertIn(".laiath/tasks/t", reason)
        self.assertNotIn(".laiath/tasks/other", reason)

    def test_record_before_agent_start_blocks(self):
        self.assertTrue(self.blocked(self.run_hook(record_at=-60)))

    def test_quoted_gate_review_clear_without_record_blocks(self):
        msg = 'Earlier verdict was "GATE-REVIEW-CLEAR abc1234"; this one is NOT clear.'
        self.assertTrue(self.blocked(self.run_hook(record_at=None, message=msg, handback=msg)))

    def test_check_without_transcript_not_allowed_on_prose(self):
        self.assertTrue(self.blocked(self.run_hook(
            transcript=False, message="GATE-REVIEW-CLEAR abc1234", record_at=1)))

    def test_check_mode_misformatted_hb34_blocks(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: failure was the HB34 test going red when the skip keyed on CHECK_MODE_RE alone; verdict: HOOK-WRONG (test kept); evidence: HB34 guard = a mistyped CHECK-MODE line is still a review dispatch; action: skip narrowed to a prompt with no check-mode token (ralph-loop.py _CHECK_MODE_TOKEN_RE).
        # HB34 guard kept: a mistyped CHECK-MODE line still demands a verdict (0% false-negative)
        for p in ("check-mode review abc1234", "Check Mode: gate abc1234", "CHECK_MODE review abc1234"):
            self.assertTrue(self.blocked(self.run_hook(prompt=p, record_at=None)), p)

    def test_no_check_mode_prompt_no_record_not_blocked(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: replaces test_non_check_mode_check_needs_record; failure was "blocked, expected allow" for a prompt with no check-mode token; verdict: TEST-WRONG (hook kept); evidence: a verification-only dispatch (also a [finish] check) has no mode or sha to record and the verify commands still run; action: test edited.
        out = self.run_hook(prompt="verify the build", record_at=None)
        self.assertFalse(self.blocked(out))
        self.assertEqual(out.strip(), "")
        self.assertFalse(self.blocked(self.run_hook(prompt="verify the build", record_at=1)))

    def test_no_check_mode_prompt_still_runs_verify_commands(self):
        self.assertTrue(self.blocked(self.run_hook(prompt="verify the build", record_at=None, verify="exit 1")))
        self.assertFalse(self.blocked(self.run_hook(prompt="verify the build", record_at=None, verify="exit 0")))

    def test_check_mode_prompt_no_record_blocks(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: ralph-loop.py main() skips the verdict demand only for a non-empty prompt without a check-mode token; the three blocking cases below pin the remainder;
        # failure was "no test kept a CHECK-MODE prompt, an empty prompt and a missing transcript blocked after the skip was added";  verdict: HOOK-WRONG;
        # evidence: the main() condition in ralph-loop.py (record is None and not (prompt and not _CHECK_MODE_TOKEN_RE.search(prompt))) leaves these three fail-closed; action: hook narrowed earlier, assertions kept.
        self.assertTrue(self.blocked(self.run_hook(prompt="CHECK-MODE: review abc1234", record_at=None)))

    def test_empty_prompt_no_record_blocks(self):
        self.assertTrue(self.blocked(self.run_hook(prompt="", record_at=None)))
        self.assertTrue(self.blocked(self.run_hook(transcript=False, record_at=None)))

    def test_pr_review_mode_hint_names_mode_and_sha(self):
        sha = "abcdef1234567"
        for mode in ("pr-review", "review", "gate"):
            with self.subTest(mode=mode):
                out = self.run_hook(prompt=f"CHECK-MODE: {mode} {sha}", record_at=None)
                reason = json.loads(out)["reason"]
                self.assertIn(f"--mode {mode} --sha {sha}", reason)
                self.assertIn(f"mode {mode}; sha {sha})", reason)

    def test_verify_commands_do_not_bypass_record(self):
        self.assertTrue(self.blocked(self.run_hook(record_at=None, verify="exit 0")))
        self.assertFalse(self.blocked(self.run_hook(record_at=1, verify="exit 0")))
        self.assertTrue(self.blocked(self.run_hook(record_at=1, verify="exit 1")))


if __name__ == "__main__":
    unittest.main()
