#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for claim-concurrency-guard.py (PreToolUse:Agent|Task): a launch of a non-audit type is denied when the caller's live
children plus the new one plus the audit reserve (1 dispatcher + `seat_cap` 3 seats = 4) exceed the subagent cap (env LAIATH_SUBAGENT_CAP,
default 20); the dispatcher and reviewer launches always pass; claim-audit mode off allows; an unreadable transcript fails open.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_concurrency_guard.py
"""
from __future__ import annotations

import contextlib
import datetime
import io
import json
import os
import shutil
import sys
import tempfile
import time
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
import _claim_schema as S  # noqa: E402

guard = load_hook("claim-concurrency-guard.py")

FULL = {"LAIATH_CLAIM_AUDIT": "full", "LAIATH_SUBAGENT_CAP": "20"}


def run_hook(payload, env):
    """Drive `guard.main()` with the payload on a stdin that has a `.buffer` (the hook reads `sys.stdin.buffer`, as every claim hook does).
    Returns `(exit_code, decision_or_None, raw_stdout, decide_calls, errors)`; `decide_calls` counts the hook reaching `decide`; `errors` lists
    `(exception type name, mode)` of every `hook_error` call: the open-mode fail-open path prints nothing (`_hook_errors.hook_error` writes a record
    only), so a call to it is the one observable signal that the hook failed open."""
    errors = []
    real_hook_error = guard.hook_error

    def spy_hook_error(hook, exc, payload_, mode):
        errors.append((type(exc).__name__, mode))
        return real_hook_error(hook, exc, payload_, mode)

    stdin = io.TextIOWrapper(io.BytesIO(json.dumps(payload).encode("utf-8")), encoding="utf-8")
    out, err = io.StringIO(), io.StringIO()
    code, old = 0, sys.stdin
    sys.stdin = stdin
    try:
        with mock.patch.dict(os.environ, env), mock.patch.object(guard, "decide", wraps=guard.decide) as dec, \
                mock.patch.object(guard, "hook_error", spy_hook_error), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                guard.main()
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else 0
    finally:
        sys.stdin = old
    raw = out.getvalue().strip()
    return code, (json.loads(raw) if raw else None), raw + err.getvalue(), dec.call_count, errors


def launch_rec(tid):
    ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
    return {"type": "user", "timestamp": ts, "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "tu-" + tid,
         "content": "Async agent launched successfully.\nagentId: %s" % tid}]}}


class GuardCases(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="claim-concurrency-")
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.tp = os.path.join(self.tmp, "sess.jsonl")

    def write(self, path, n, prefix="kid"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for i in range(n):
                f.write(json.dumps(launch_rec("%s%d" % (prefix, i))) + "\n")

    def payload(self, target, tool="Agent", **extra):
        p = {"session_id": "s-conc", "cwd": self.tmp, "transcript_path": self.tp, "tool_name": tool,
             "tool_input": {"subagent_type": target, "prompt": "x"}}
        p.update(extra)
        return p

    # HOOK-CHANGE-TRIAGE 2026-11-29 concurrency-guard: claim-concurrency-guard.py unchanged; the test looked for HOOK-ERROR text on the open fail-open path, which prints nothing;
    # failure was "'HOOK-ERROR' in raw False != True (raw empty)"; verdict: TEST-WRONG; evidence: .claude/hooks/_hook_errors.py:579-582 (open mode prints nothing);
    # action: test edited (the case asserts the spied hook_error call (OSError, open) and an empty stdout; the other cases assert no hook_error call).
    # HOOK-CHANGE-TRIAGE 2026-11-29 concurrency-guard: claim-concurrency-guard.py unchanged; the test drove main() with a stdin that has no `.buffer`, so main took the fail-open path;
    # failure was "assertTrue(self.denied(out)) False (6 of 12 cases)"; verdict: TEST-WRONG;
    # evidence: .claude/hooks/_claim_stdin.py:25-27 (read_payload reads sys.stdin.buffer); action: test edited (run_hook feeds a buffered stdin; a case that reaches no decide or prints HOOK-ERROR fails).
    def call(self, target, env=None, expect_hook_error=False, **kw):
        code, out, raw, reached, errors = run_hook(self.payload(target, **kw), env or FULL)
        self.assertEqual(code, 0)
        self.assertNotIn("HOOK-ERROR", raw)
        if expect_hook_error:
            self.assertEqual(errors, [("FileNotFoundError", "open")], errors)    # the fail-open path really ran, and it allows silently
            self.assertEqual(raw, "")
        else:
            self.assertEqual(errors, [], "the hook took the fail-open path: %s" % errors)    # a fail-open path never passes for an allow or a deny
            self.assertEqual(reached, 1, "the hook never reached decide: " + raw)
        return out

    def denied(self, out):
        return bool(out) and out.get("hookSpecificOutput", {}).get("permissionDecision") == "deny"

    # HOOK-CHANGE-TRIAGE 2026-11-29 concurrency-guard: claim-concurrency-guard.py added; failure was "none (new coverage)";
    # verdict: ADDED; evidence: docs/harness/claim-audit-hook-gate-mechanism.md:187 (reserve = dispatcher + seat_cap); action: test added.
    def test_reserve_is_dispatcher_plus_schema_seat_cap(self):
        self.assertEqual(guard.audit_reserve(), 1 + S.const("seat_cap"))
        self.assertEqual(guard.audit_reserve(), 4)

    # HOOK-CHANGE-TRIAGE 2026-11-29 concurrency-guard: claim-concurrency-guard.py: 16 live children deny a research launch and the text names live, reserve, cap;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: docs/harness/claim-audit-hook-gate-mechanism.md:187 (reserve = dispatcher + seat_cap); action: test added.
    def test_16_live_children_deny_a_research_launch(self):
        self.write(self.tp, 16)
        out = self.call("research")
        self.assertTrue(self.denied(out), out)
        text = out["hookSpecificOutput"]["permissionDecisionReason"]
        for word in ("live=16", "reserve=4", "cap=20", "LAIATH_SUBAGENT_CAP"):
            self.assertIn(word, text)
        self.assertIn("NEXT:", text)

    # HOOK-CHANGE-TRIAGE 2026-11-29 concurrency-guard-kill-switch: claim-concurrency-guard.py decide honours the S1 kill switch;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: .claude/hooks/claim-dispatch-gate.py:316 (S1 kill_switch_eval), .claude/hooks/claim_promotion.json (S1 lists the guard); action: test added.
    def test_s1_kill_switch_releases_the_guard(self):
        self.write(self.tp, 16)
        self.assertTrue(self.denied(self.call("research")))      # positive control: no switch, the same payload denies
        on = dict(FULL, CLAIM_GATE_BYPASS="S1:%d" % (int(time.time()) + 600))
        self.assertIsNone(self.call("research", env=on))
        other = dict(FULL, CLAIM_GATE_BYPASS="S2:%d" % (int(time.time()) + 600))
        self.assertTrue(self.denied(self.call("research", env=other)))   # a different slice does not release S1

    def test_15_live_children_allow(self):
        self.write(self.tp, 15)                      # boundary control: one child fewer than the deny case above
        self.assertIsNone(self.call("research"))

    # HOOK-CHANGE-TRIAGE 2026-11-29 concurrency-guard: claim-concurrency-guard.py: boundary, Task alias and dispatcher/reviewer launch cases;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: docs/harness/claim-audit-hook-gate-mechanism.md:187 (reserve = dispatcher + seat_cap); action: test added.
    def test_task_tool_alias_is_guarded_too(self):
        self.write(self.tp, 16)
        self.assertTrue(self.denied(self.call("research", tool="Task")))

    def test_dispatcher_and_reviewer_launch_pass_at_the_cap(self):
        self.write(self.tp, 20)
        self.assertTrue(self.denied(self.call("research")))      # control: the same transcript denies a non-audit type
        self.assertIsNone(self.call("claim-audit-dispatcher"))
        self.assertIsNone(self.call("claim-reviewer"))

    # HOOK-CHANGE-TRIAGE 2026-11-29 concurrency-guard: claim-concurrency-guard.py: mode off and LAIATH_SUBAGENT_CAP cases;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: docs/harness/claim-audit-hook-gate-mechanism.md:187 (reserve = dispatcher + seat_cap); action: test added.
    def test_mode_off_allows_at_40(self):
        self.write(self.tp, 40)
        self.assertIsNone(self.call("research", env={"LAIATH_CLAIM_AUDIT": "off", "LAIATH_SUBAGENT_CAP": "20"}))
        self.assertTrue(self.denied(self.call("research")))      # control: mode full denies the same transcript

    def test_cap_env_moves_the_bound(self):
        self.write(self.tp, 16)
        env30 = {"LAIATH_CLAIM_AUDIT": "full", "LAIATH_SUBAGENT_CAP": "30"}
        self.assertIsNone(self.call("research", env=env30))
        self.write(self.tp, 26)
        self.assertTrue(self.denied(self.call("research", env=env30)))

    # HOOK-CHANGE-TRIAGE 2026-11-29 concurrency-guard: claim-concurrency-guard.py: malformed cap falls back to 20 (cap_value);
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: docs/harness/claim-audit-hook-gate-mechanism.md:187 (reserve = dispatcher + seat_cap); action: test added.
    def test_malformed_cap_uses_20(self):
        for bad in ("many", "", "0", "-5"):
            with self.subTest(bad=bad):
                self.assertEqual(guard.cap_value({"LAIATH_SUBAGENT_CAP": bad}), 20)
        self.assertEqual(guard.cap_value({}), 20)
        self.assertEqual(guard.cap_value({"LAIATH_SUBAGENT_CAP": "30"}), 30)

    def test_subagent_caller_counts_its_own_transcript(self):
        sdir = os.path.join(self.tmp, "sess", "subagents")
        self.write(os.path.join(sdir, "agent-SELF.jsonl"), 16)
        self.write(self.tp, 0)
        out = self.call("research", agent_id="SELF", agent_type="plan")
        self.assertTrue(self.denied(out), out)

    # HOOK-CHANGE-TRIAGE 2026-11-29 concurrency-guard: claim-concurrency-guard.py: unreadable transcript fails open; subagent caller counts its own transcript;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: docs/harness/claim-audit-hook-gate-mechanism.md:187 (reserve = dispatcher + seat_cap); action: test added.
    def test_unreadable_transcript_fails_open(self):
        out = self.call("research", expect_hook_error=True, transcript_path=os.path.join(self.tmp, "missing.jsonl"))
        self.assertFalse(self.denied(out), out)

    def test_no_transcript_named_allows_silently(self):
        p = self.payload("research")
        del p["transcript_path"]
        code, out, raw, reached, errors = run_hook(p, FULL)
        self.assertEqual((code, out, raw, reached, errors), (0, None, "", 1, []))

    # HOOK-CHANGE-TRIAGE 2026-11-29 concurrency-guard: claim-concurrency-guard.py: other tools and a payload with no transcript are ignored silently;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: docs/harness/claim-audit-hook-gate-mechanism.md:187 (reserve = dispatcher + seat_cap); action: test added.
    def test_other_tool_is_ignored(self):
        self.write(self.tp, 40)
        code, out, raw, reached, errors = run_hook(self.payload("research", tool="Bash"), FULL)
        self.assertEqual((code, out, raw, reached, errors), (0, None, "", 1, []))


if __name__ == "__main__":
    unittest.main()
