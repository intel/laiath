#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# claim-author-hold.py loads claim-author-register-gate.py by path at run time, so this test reaches it too.
"""
The bounded stdin read of the claim-audit hooks (`_claim_stdin.read_payload`, S4 fix pass 1, R1-C-6): a payload of exactly
`STDIN_MAX_BYTES` is read, one byte more is refused with `ValueError`, and every one of the six claim hooks, run as the harness runs it
(`python -I -S`), answers a 50 MB payload with exit 0, a visible `HOOK-ERROR` system message, no deny and no ledger file (fail open).
The step hook also still denies a held dispatch whose payload is exactly at the cap.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_stdin_cap.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_stdin_cap.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (TESTS_DIR, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_stdin as SI  # noqa: E402
import test_claim_step_gate_hook as H  # noqa: E402

HOOKS = ("claim-write-observer.py", "claim-step-gate.py", "claim-main-stop.py", "claim-dispatch-gate.py", "claim-author-hold.py",
         "claim-verdict-recorder.py", "claim-pass-gate.py")
STEP_HOOK = "claim-step-gate.py"
BIG = 50 * 1024 * 1024


def padded(base, size):
    """`base` (a dict with a `pad` field) as JSON of exactly `size` bytes."""
    base = dict(base, pad="")
    head = len(json.dumps(base).encode())
    base["pad"] = "x" * (size - head)
    raw = json.dumps(base).encode()
    assert len(raw) == size, (len(raw), size)
    return raw


ROOT_SPY = ("import sys, os, json, runpy\n"
            "hooks, name, out = sys.argv[1:4]\n"
            "sys.path.insert(0, hooks)\n"
            "import _claim_ledger as L\n"
            "calls, orig = [], L.project_root\n"
            "def spy(start=None):\n    calls.append(start)\n    return orig(start)\n"
            "L.project_root = spy\n"
            "try:\n    runpy.run_path(os.path.join(hooks, name), run_name='__main__')\n"
            "except SystemExit:\n    pass\n"
            "finally:\n    open(out, 'w').write(json.dumps(calls))\n")      # runs a hook with the root lookup recorded: the call it received


class TestReadPayload(unittest.TestCase):
    def test_the_cap_is_a_documented_eight_mebibytes(self):
        self.assertEqual(SI.STDIN_MAX_BYTES, 8 * 1024 * 1024)

    def test_a_payload_of_exactly_the_cap_is_read_and_one_byte_more_is_refused(self):
        at = padded({"a": 1}, SI.STDIN_MAX_BYTES)
        self.assertEqual(SI.read_payload(io.BytesIO(at))["a"], 1)
        over = padded({"a": 1}, SI.STDIN_MAX_BYTES + 1)
        with self.assertRaises(ValueError) as cm:
            SI.read_payload(io.BytesIO(over))
        self.assertIn("over 8388608 bytes", str(cm.exception))

    def test_the_read_never_asks_the_stream_for_more_than_the_cap_plus_one(self):
        asked = []

        class Spy(io.BytesIO):
            def read(self, n=-1):
                asked.append(n)
                return super().read(n)

        SI.read_payload(Spy(b'{"a": 1}'))
        self.assertEqual(asked, [SI.STDIN_MAX_BYTES + 1])

    def test_invalid_utf8_is_replaced_and_not_json_raises(self):
        self.assertEqual(SI.read_payload(io.BytesIO(b'{"a": "\xff\xfe"}'))["a"], "��")
        with self.assertRaises(ValueError):
            SI.read_payload(io.BytesIO(b"not json"))


class TestEveryHook(H.HookCase):
    def fault_recs(self, hook, frag):
        """The open-mode records of `hook` in the fault log under the test root (the proof the cap fault happened, now that open mode prints nothing)."""
        with open(os.path.join(self.root, "hook-errors.jsonl"), encoding="utf-8") as fh:
            recs = [json.loads(ln) for ln in fh if ln.strip()]
        return [r for r in recs if r["hook"] == hook and r["mode"] == "open" and frag in r["msg"]]

    def run_raw(self, name, data):
        r = subprocess.run([sys.executable, "-I", "-S", os.path.join(HOOKS_DIR, name)], input=data, capture_output=True,
                           env=self.env(), timeout=60)
        self.assertEqual(r.returncode, 0, (name, r.stderr.decode()[:300]))
        return r.stdout.decode()

    def test_a_50_mb_payload_fails_open_with_a_visible_error_in_every_claim_hook(self):
        raw = padded({"session_id": "s1", "hook_event_name": "PreToolUse", "tool_name": "Agent"}, BIG)
        for name in HOOKS:
            out = self.run_raw(name, raw)
            # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
            # failure was "'' is not true : claim-write-observer.py"; verdict: TEST-WRONG;
            # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
            self.assertEqual(out, "", name)
            self.assertEqual(len(self.fault_recs(name[:-3], "over 8388608 bytes")), 1, name)      # PayloadTooLarge is in the log, not printed
            self.assertFalse(os.path.exists(os.path.join(self.root, ".laiath", ".claim-ledger")), name)

    def test_the_step_hook_still_denies_a_held_dispatch_at_exactly_the_cap_and_refuses_one_byte_more(self):
        self.blocker()
        at = padded(self.payload(), SI.STDIN_MAX_BYTES)
        self.deny_of(self.run_raw(STEP_HOOK, at))
        self.assertIn("step_denied", self.kinds())
        before = len(self.rows())
        over = padded(self.payload(), SI.STDIN_MAX_BYTES + 1)
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "JSONDecodeError (json.loads of empty output)"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(self.run_raw(STEP_HOOK, over), "")
        self.assertEqual(len(self.fault_recs(STEP_HOOK[:-3], "over 8388608 bytes")), 1)
        self.assertEqual(len(self.rows()), before)                           # a refused payload writes nothing

    def test_a_non_string_cwd_is_no_start_and_no_hook_errors_in_every_claim_hook(self):
        """R1-B-3: a payload `cwd` that is a number, list, dict or bool made `os.path.abspath` raise inside `project_root` in
        every hook that resolves its root from the payload (CLAUDE_PROJECT_DIR unset); it must fall back to the process cwd."""
        for bad in (5, [self.root], {"a": 1}, True, 1.5, ""):
            for name in HOOKS:
                payload = self.reaching_payload(name, bad)
                env = self.env()
                env.pop("CLAUDE_PROJECT_DIR")
                spy = os.path.join(self.root, "root-calls.json")
                r = subprocess.run([sys.executable, "-I", "-S", "-c", ROOT_SPY, HOOKS_DIR, name, spy], input=json.dumps(payload).encode(),
                                   capture_output=True, env=env, timeout=60, cwd=self.root)
                self.assertEqual(r.returncode, 0, (name, bad, r.stderr.decode()[:300]))
                self.assertNotIn("HOOK-ERROR", r.stdout.decode(), (name, bad))
                self.assertFalse(os.path.exists(os.path.join(self.root, "hook-errors.jsonl")), (name, bad))
                with open(spy) as f:                                              # R4-J-1: the payload must REACH the root lookup, or the check above proves nothing
                    self.assertEqual(json.load(f), [bad], (name, bad))
                os.remove(spy)

    def reaching_payload(self, name, bad):
        """A payload that passes the scope check of hook `name` and so reaches `L.project_root(payload["cwd"])` (R4-J-1: an unguarded `implement` dispatch returned early in the pass gate,
        the dispatch gate and the verdict recorder, which read their root after the scope check)."""
        if name == "claim-main-stop.py":
            return {"session_id": "s1", "hook_event_name": "Stop", "cwd": bad, "last_assistant_message": "done"}
        if name in ("claim-verdict-recorder.py", "claim-author-hold.py"):
            return {"session_id": "s1", "hook_event_name": "SubagentStop", "cwd": bad, "agent_type": "claim-reviewer" if name == "claim-verdict-recorder.py" else "plan",
                    "agent_id": "a1", "last_assistant_message": "done"}
        typ = {"claim-pass-gate.py": "kernel-implement", "claim-dispatch-gate.py": "claim-reviewer"}.get(name, "implement")
        return {"session_id": "s1", "hook_event_name": "PreToolUse", "tool_name": "Agent", "tool_use_id": "tu1",
                "tool_input": {"subagent_type": typ, "prompt": "do the work"}, "cwd": bad}


class TestProjectRoot(unittest.TestCase):
    def test_a_non_string_start_is_the_process_cwd_search(self):
        import tempfile
        import _claim_ledger as L
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, ".laiath"))
            old, env = os.getcwd(), os.environ.pop("CLAUDE_PROJECT_DIR", None)
            try:
                os.chdir(td)
                want = os.path.realpath(td)
                for bad in (5, [td], {"a": 1}, True, None, "", 1.5, b"x"):
                    self.assertEqual(os.path.realpath(L.project_root(bad)), want, repr(bad))
                self.assertEqual(os.path.realpath(L.project_root(os.path.join(td, "sub"))), want)    # a string start still walks up
            finally:
                os.chdir(old)
                if env is not None:
                    os.environ["CLAUDE_PROJECT_DIR"] = env

    def test_with_no_state_directory_above_the_start_is_the_start_itself_and_a_non_string_is_the_process_cwd(self):
        import tempfile
        import _claim_ledger as L
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as cwd:
            walk, found = td, False
            while True:
                found = found or os.path.isdir(os.path.join(walk, ".laiath"))
                if os.path.dirname(walk) == walk:
                    break
                walk = os.path.dirname(walk)
            if found:
                self.skipTest("the temporary directory sits below a .laiath directory")
            old, env = os.getcwd(), os.environ.pop("CLAUDE_PROJECT_DIR", None)
            try:
                os.chdir(cwd)
                sub = os.path.join(td, "x")
                self.assertEqual(L.project_root(sub), os.path.abspath(sub))
                self.assertEqual(os.path.realpath(L.project_root(5)), os.path.realpath(cwd))
                self.assertEqual(os.path.realpath(L.project_root(None)), os.path.realpath(cwd))
            finally:
                os.chdir(old)
                if env is not None:
                    os.environ["CLAUDE_PROJECT_DIR"] = env


if __name__ == "__main__":
    unittest.main()
