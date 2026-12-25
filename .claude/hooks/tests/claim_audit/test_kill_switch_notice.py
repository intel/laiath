#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
kill-switch-notice.py as the harness runs it (`python -I -S`, SessionStart and UserPromptSubmit, exit 0):
one `enabled again` notice per session when a bypassed slice ends (flag line removed or expired; silent while the claim-audit mode is off),
one warning per session when a flag line expires more than `kill_switch_max_ahead_s` ahead. Every test uses a temp project root; the live
`.laiath/.claim-gates-off` and the live hook-error log are never touched.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_kill_switch_notice.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_schema as S  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "kill-switch-notice.py")
CAP = S.const("kill_switch_max_ahead_s")


class TestGateNotice(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))
        self.flag = os.path.join(self.root, ".laiath", ".claim-gates-off")

    def write_flag(self, *lines):
        with open(self.flag, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def fire(self, event="UserPromptSubmit", session="s1", mode=""):
        env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_PROJECT_DIR", "LAIATH_HOOK_FAULT", "CLAIM_GATE_BYPASS")}
        env["LAIATH_CLAIM_AUDIT"] = mode                # blank falls through to no mode file: off; a test names `full` when it needs the mode on
        env["CLAUDE_PROJECT_DIR"] = self.root
        env["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.log")
        payload = {"hook_event_name": event, "session_id": session, "cwd": self.root, "prompt": "hi"}
        r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(payload).encode(), capture_output=True, env=env, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = r.stdout.decode().strip()
        return json.loads(out) if out else None

    def ctx(self, out):
        return out["hookSpecificOutput"]["additionalContext"]

    def test_silent_without_flag(self):
        self.assertIsNone(self.fire())
        led = os.path.join(self.root, ".laiath", ".claim-ledger")
        rows = []
        for name in os.listdir(led):
            if name.endswith(".jsonl"):
                with open(os.path.join(led, name), encoding="utf-8") as fh:
                    rows += [json.loads(ln) for ln in fh if ln.strip()]
        self.assertEqual([r["kind"] for r in rows], ["audit_mode"])

    def test_silent_while_bypass_active(self):
        self.write_flag("S3:%d" % (time.time() + 600))
        self.assertIsNone(self.fire("SessionStart"))
        self.assertIsNone(self.fire())

    # TEST-WRONG: the notice when a gate is switched back on is restored; the silence test pinned its absence for every mode.
    # HOOK-CHANGE-TRIAGE hook-message-contract: kill-switch-notice.py emits an `enabled again` notice while the claim-audit mode is not off;
    # failure was "no notice when a removed or expired flag re-enables a slice" (user demand B3); verdict: TEST-WRONG;
    # evidence: the silence assertions below now run with the mode off, where the hook stays quiet; action: mode named, full-mode test added.
    def test_removed_or_expired_flag_is_silent_when_mode_off(self):
        self.write_flag("S3:%d" % (time.time() + 600))
        self.assertIsNone(self.fire("SessionStart"))
        os.remove(self.flag)
        self.assertIsNone(self.fire())
        self.write_flag("S4:%d" % (time.time() + 600))
        self.fire("SessionStart")
        self.write_flag("S4:%d" % (time.time() - 5))
        self.assertIsNone(self.fire())

    # HOOK-CHANGE-TRIAGE hook-message-contract: new coverage of the enabled-again notice; failure was "none: new coverage"; verdict: ADDED;
    # evidence: with mode full a removed or an expired line of a slice honoured earlier gives one notice naming the slice, once per session; action: test added.
    def test_removed_or_expired_flag_announces_enabled_again_once_when_mode_full(self):
        self.write_flag("S3:%d" % (time.time() + 600))
        self.assertIsNone(self.fire("SessionStart", mode="full"))        # honoured, nothing to say yet
        os.remove(self.flag)
        ctx = self.ctx(self.fire(mode="full"))
        self.assertIn("claim gate slice S3 is enabled again", ctx)
        self.assertIsNone(self.fire(mode="full"))                        # once per session
        # HOOK-CHANGE-TRIAGE hook-message-contract: same new coverage as the mark above, the checks below belong to that new test; failure was "none: new coverage"; verdict: ADDED;
        # evidence: every line below is part of the added test, no old check changed or removed; action: comment added.
        self.write_flag("*:%d" % (time.time() + 600))
        self.fire(mode="full")
        self.write_flag("*:%d" % (time.time() - 5))                      # expired, not removed
        self.assertIn("all claim gates (`*`) is enabled again", self.ctx(self.fire(mode="full")))
        self.write_flag("S5:%d" % (time.time() + 600))                   # a switch that never fired in this session: nothing to announce
        self.assertIsNone(self.fire(session="other", mode="full"))

    def test_e26_over_cap_line_warns_once_with_file_line_cap(self):
        far = int(time.time() + CAP + 3600)
        self.write_flag("S3:%d" % (time.time() + 600), "S4:%d" % far)
        out = self.fire("SessionStart")
        self.assertIsNotNone(out)
        ctx = self.ctx(out)
        self.assertIn(".laiath/.claim-gates-off", ctx)
        self.assertIn("line 2", ctx)
        self.assertIn("S4:%d" % far, ctx)
        self.assertIn("kill_switch_max_ahead_s=%d" % CAP, ctx)
        # HOOK-CHANGE-TRIAGE hook-message-contract: the over-cap warning now travels as additionalContext only (kill-switch-notice.py:5, :123);
        # failure was "WARNING expected in out[systemMessage]"; verdict: TEST-WRONG;
        # evidence: kill-switch-notice.py:123 emits only hookSpecificOutput.additionalContext, and systemMessage reaches no model; action: assertion moved to ctx.
        self.assertNotIn("systemMessage", out)
        self.assertIn("WARNING", ctx)
        self.assertEqual(out["hookSpecificOutput"]["hookEventName"], "SessionStart")
        self.assertIsNone(self.fire())

    # HOOK-CHANGE-TRIAGE hook-message-contract: the enabled-again notice and its other-session test were removed with the hook text (kill-switch-notice.py:5);
    # failure was "per-session isolation no longer covered once the notice test was removed"; verdict: TEST-WRONG;
    # evidence: the over-cap WARNING at kill-switch-notice.py:64 is still once per session, so isolation is pinned on it; action: test rewritten onto the warning.
    def test_other_session_has_own_overcap_notice(self):
        # Replaces the session-isolation part of the removed test of the other-session notice.
        far = int(time.time() + CAP + 3600)
        self.write_flag("S4:%d" % far)
        self.assertIn("WARNING", self.ctx(self.fire("SessionStart", session="a")))
        self.assertIn("WARNING", self.ctx(self.fire("SessionStart", session="b")))
        self.assertIsNone(self.fire(session="a"))

    def test_bound_line_invalid_sid_gives_no_notice_valid_bound_line_does(self):
        far = int(time.time() + CAP + 3600)
        self.write_flag("S4:%d:a.b" % far)                # sid with a char outside [A-Za-z0-9_-]: the reader treats the line invalid
        self.assertIsNone(self.fire("SessionStart", session="a.b"))
        self.write_flag("S4:%d:s1" % far)                  # 3-field bound line for this session: over-horizon notice
        self.assertIn("WARNING", self.ctx(self.fire("SessionStart", session="s1")))

    def test_e26_exactly_at_cap_and_malformed_lines_are_silent(self):
        self.write_flag("S3:%d" % (time.time() + CAP - 60), "garbage", "S9:%d" % (time.time() + CAP + 9999), ":5", "S3:inf")
        self.assertIsNone(self.fire("SessionStart"))

    def _padded(self, *tail, pad=32):
        self.write_flag(*(["garbage"] * pad + list(tail)))

    def test_overcap_line_33_future_expiry_warns_once(self):
        val = "S3:%d" % (time.time() + 600)
        self._padded(val)
        out = self.fire("SessionStart")
        self.assertIsNotNone(out)
        ctx = self.ctx(out)
        self.assertIn("line 33", ctx)
        self.assertIn(val, ctx)
        self.assertIn("32-line limit", ctx)
        self.assertIn("ignored", ctx)
        self.assertIn("stays enabled", ctx)
        # HOOK-CHANGE-TRIAGE hook-message-contract: the past-the-line-limit warning (kill-switch-notice.py:71) is also additionalContext only;
        # failure was "WARNING expected in out[systemMessage]"; verdict: TEST-WRONG;
        # evidence: kill-switch-notice.py:71 and :123 put the line in additionalContext and no systemMessage copy exists; action: assertion moved to ctx.
        self.assertNotIn("systemMessage", out)
        self.assertIn("WARNING", ctx)
        self.assertIsNone(self.fire())                      # once per session

    def test_overcap_blank_garbage_expired_silent(self):
        self._padded("", "garbage", "S3:%d" % (time.time() - 5), "S3:inf")
        self.assertIsNone(self.fire("SessionStart"))

    def test_future_line_exactly_32_is_read_not_skipped(self):
        self._padded("S3:%d" % (time.time() + 600), pad=31)   # well formed future line at line 32: inside the cap
        self.assertIsNone(self.fire("SessionStart"))

    def test_exactly_32_lines_silent(self):
        self._padded(pad=32)
        self.assertIsNone(self.fire("SessionStart"))

    def test_overcap_line_beyond_horizon_warns_once_only(self):
        self._padded("S4:%d" % int(time.time() + CAP + 3600))
        ctx = self.ctx(self.fire("SessionStart"))
        self.assertEqual(ctx.count("WARNING"), 1)
        self.assertIn("32-line limit", ctx)
        self.assertNotIn("kill_switch_max_ahead_s", ctx)
        self.assertIsNone(self.fire())

    def test_bad_payload_and_other_event_silent(self):
        self.write_flag("S3:%d" % (time.time() + CAP + 9999))
        self.assertIsNone(self.fire("PreToolUse"))
        r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=b"not json", capture_output=True, timeout=30)
        self.assertEqual((r.returncode, r.stdout), (0, b""))


if __name__ == "__main__":
    unittest.main()
