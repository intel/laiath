#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
The `hook.deny` telemetry line of the five tool-call deny hooks of the claim audit and the option pipeline
(`claim-step-gate.py`, `claim-pass-gate.py`, `claim-integrity-guard.py`, `claim-dispatch-gate.py`, `option-pipeline-auq.py`):
each hook, run as the harness runs it (`python -I -S`, PreToolUse payload on stdin, exit 0) on a payload it denies, writes exactly
one `hook.deny` line through `_hook_errors.record_deny` with its own name, kind `deny` and the first characters of the reason it
prints; an allow writes no line. `CLAUDE_PROJECT_DIR` is a scratch project holding `.laiath/telemetry`, and
`LAIATH_HOOK_ERROR_LOG` and `PYTEST_CURRENT_TEST` are unset, so the helper writes there.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_record_deny_calls.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_record_deny_calls.py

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

from _hookharness import HOOKS_DIR, seal_key_env  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_ledger as L  # noqa: E402
import _hook_errors as HE  # noqa: E402
import _option_pipeline as OP  # noqa: E402

OWNER = "s1:a1"
PROVE_AGENT = "main:Agent,subagent:Agent"
PROVE_WRITE = ",".join(c + ":" + t for c in ("main", "subagent") for t in ("Write", "Edit", "MultiEdit", "NotebookEdit", "Bash", "SendMessage"))
DROPPED_ENV = ("CLAIM_GATE_BYPASS", "CLAIM_GATE_PROVE", "CLAIM_GATE_PROVE_UPDATE", "CLAUDE_PROJECT_DIR", "LAIATH_HOOK_FAULT",
               "LAIATH_HEADLESS_GOAL", "LAIATH_HOOK_ERROR_LOG", "PYTEST_CURRENT_TEST", "OPTION_PIPELINE_BYPASS", "HOME")


class RecordDenyCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        base = os.path.realpath(self._td.name)
        self.root = os.path.join(base, "proj")
        self.home = os.path.join(base, "home")
        os.makedirs(os.path.join(self.root, ".laiath", "telemetry"))
        os.makedirs(self.home)
        self.t0 = time.time() - 100

    def env(self, extra=None):
        e = {k: v for k, v in os.environ.items() if k not in DROPPED_ENV}
        e["CLAUDE_PROJECT_DIR"] = self.root
        e["HOME"] = self.home
        e.update(seal_key_env(self.home))
        e.update(extra or {})
        return e

    def run_hook(self, hook, payload, extra=None):
        r = subprocess.run([sys.executable, "-I", "-S", os.path.join(HOOKS_DIR, hook)], input=json.dumps(payload).encode(),
                           capture_output=True, env=self.env(extra), timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        return r.stdout.decode()

    def deny_lines(self):
        path = os.path.join(self.root, ".laiath", "telemetry", "events.ndjson")
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as f:
            return [x for x in (json.loads(s) for s in f if s.strip()) if x.get("event_name") == "hook.deny"]

    def assert_one_deny_line(self, hook, out, payload):
        hso = json.loads(out)["hookSpecificOutput"]
        self.assertEqual(hso["permissionDecision"], "deny", out)
        lines = self.deny_lines()
        self.assertEqual(len(lines), 1, lines)
        line = lines[0]
        self.assertEqual((line["hook"], line["kind"]), (hook, "deny"))
        self.assertEqual(line["reason"], hso["permissionDecisionReason"][:HE.DENY_REASON_MAX])
        self.assertEqual((line["session_id"], line["tool_name"]), (payload["session_id"], payload["tool_name"]))

    def assert_allow_without_line(self, out):
        self.assertNotIn('"deny"', out)
        self.assertEqual(self.deny_lines(), [])

    def add(self, kind, cid, at, data):
        L.append(self.root, "s1", kind, cid, OWNER, data, at=at)

    def claim(self, cid, typ, verdict="CONFIRM", **kw):
        """A claim audited for downstream type `typ` (two `verdict` seats)."""
        self.add("declared", cid, self.t0, {"text": "the cache is bounded", "evidence": ["cmd:pytest -q"], "claim_kind": "other",
                                            "label": cid, "downstream": typ, **kw})
        self.add("dispatched", cid, self.t0 + 1, {"round": 1})
        for i in range(2):
            v = {"round": 1, "revision": 1, "seat": f"s{i}", "verdict": verdict, "prompt_ok": True}
            if verdict == "REFUTE":
                v["finding"] = {"scope": "core", "impact": "part", "cost": "S"}
            self.add("verdict", cid, self.t0 + 2 + i, v)

    def agent(self, typ, prompt):
        return {"session_id": "s1", "hook_event_name": "PreToolUse", "cwd": self.root, "tool_name": "Agent", "tool_use_id": "tu1",
                "tool_input": {"subagent_type": typ, "prompt": prompt}}


class TestClaimStepGate(RecordDenyCase):
    HOOK = "claim-step-gate.py"

    def test_a_deny_writes_one_hook_deny_line(self):
        pl = self.agent("kernel-implement", "do the work")                   # no claim in the session: the null check denies
        self.assert_one_deny_line("claim-step-gate", self.run_hook(self.HOOK, pl, {"CLAIM_GATE_PROVE": PROVE_AGENT}), pl)

    def test_an_allow_writes_no_line(self):
        self.claim("c900", "implement")                                       # a standing PASS cited in the prompt
        out = self.run_hook(self.HOOK, self.agent("implement", "claim_ids: c900\ndo the work"), {"CLAIM_GATE_PROVE": PROVE_AGENT})
        self.assertEqual(out, "")
        self.assert_allow_without_line(out)


class TestClaimPassGate(RecordDenyCase):
    HOOK = "claim-pass-gate.py"

    def test_a_deny_writes_one_hook_deny_line(self):
        self.claim("c1", "kernel-implement")                                  # a PASS of the other guarded type: no standing
        pl = self.agent("kernel-design-impl", "claim_ids: c1\nimplement the design")
        self.assert_one_deny_line("claim-pass-gate", self.run_hook(self.HOOK, pl, {"CLAIM_GATE_PROVE": PROVE_AGENT}), pl)

    def test_an_allow_writes_no_line(self):
        self.claim("c1", "kernel-design-impl")                                # a current PASS: the block is delivered by updatedInput
        pl = self.agent("kernel-design-impl", "claim_ids: c1\nimplement the design")
        pl["tool_input"].update({"description": "d", "run_in_background": True})
        out = self.run_hook(self.HOOK, pl, {"CLAIM_GATE_PROVE": PROVE_AGENT, "CLAIM_GATE_PROVE_UPDATE": "main:Agent"})
        self.assertEqual(json.loads(out)["hookSpecificOutput"]["permissionDecision"], "allow")
        self.assert_allow_without_line(out)


class TestClaimIntegrityGuard(RecordDenyCase):
    HOOK = "claim-integrity-guard.py"

    def write(self, path):
        return {"session_id": "s1", "hook_event_name": "PreToolUse", "cwd": self.root, "tool_name": "Write", "tool_use_id": "tu1",
                "tool_input": {"file_path": path}}

    def test_a_deny_writes_one_hook_deny_line(self):
        pl = self.write(os.path.join(self.root, ".laiath", ".claim-gates-off"))
        self.assert_one_deny_line("claim-integrity-guard", self.run_hook(self.HOOK, pl, {"CLAIM_GATE_PROVE": PROVE_WRITE}), pl)

    def test_an_allow_writes_no_line(self):
        out = self.run_hook(self.HOOK, self.write(os.path.join(self.root, "src", "a.py")), {"CLAIM_GATE_PROVE": PROVE_WRITE})
        self.assertEqual(out, "")
        self.assert_allow_without_line(out)


class TestClaimDispatchGate(RecordDenyCase):
    HOOK = "claim-dispatch-gate.py"

    @staticmethod
    def skill(args):
        return {"session_id": "s1", "tool_use_id": "t1", "tool_name": "Skill", "tool_input": {"skill": "claim-audit", "args": args}}

    def test_a_deny_writes_one_hook_deny_line(self):
        pl = self.skill("no array")                                           # a refused registration
        self.assert_one_deny_line("claim-dispatch-gate", self.run_hook(self.HOOK, pl), pl)

    def test_a_step_one_registration_reply_writes_no_hook_deny_line(self):
        """I-04 (R1-A-4): the "registered (step 1 of 2; this is not an error)" reply is a deny on the wire only; it leaves no `hook.deny` line."""
        entry = {"label": "l1", "claim": "the cache is bounded", "claim_kind": "other", "criticality": "routine",
                 "irreversible_downstream": False, "downstream_agent": "none", "evidence": ["cmd:pytest -q"]}
        pl = self.skill(json.dumps([entry]))
        out = json.loads(self.run_hook(self.HOOK, pl))
        reason = out["hookSpecificOutput"]["permissionDecisionReason"]
        self.assertIn("(registered)", reason)
        self.assertIn("step 1 of 2", reason)
        self.assertEqual(self.deny_lines(), [])

    def test_an_allow_writes_no_line(self):
        for pl in ({"session_id": "s1", "tool_name": "Bash", "tool_input": {"command": "ls"}},
                   {"session_id": "s1", "tool_name": "Agent", "tool_input": {"subagent_type": "research"}}):
            out = self.run_hook(self.HOOK, pl)
            self.assertEqual(out, "")
        self.assert_allow_without_line(out)


class TestOptionPipelineAuq(RecordDenyCase):
    HOOK = "option-pipeline-auq.py"

    @staticmethod
    def ask(text, labels=("A", "B")):
        return {"hook_event_name": "PreToolUse", "tool_name": "AskUserQuestion", "session_id": "sess-auq",
                "tool_input": {"questions": [{"header": "Ask", "question": text, "multiSelect": False,
                                              "options": [{"label": lb, "description": lb} for lb in labels]}]}}

    def test_a_deny_writes_one_hook_deny_line(self):
        pl = self.ask("Which colour should the button be?")                   # interactive main, no escalation record: denied
        self.assert_one_deny_line("option-pipeline-auq", self.run_hook(self.HOOK, pl), pl)

    def test_an_allow_writes_no_line(self):
        dec = {"v": 1, "id": "d-need-token", "subject": "release token needed from the user", "chosen": "ask", "escalated_to_user": True,
               "escalation_evidence": "the value exists only on the user's machine and no agent can read or derive it",
               "no_pipeline_reason": "a user-only value has no options to compare", "user_only_reason": "credential",
               "access_probe": {"kind": "git", "target": "https://example.invalid/release", "exit": 128, "at": time.time()}}   # C10
        OP.append_ledger(os.path.join(self.root, ".laiath", ".option-pipeline"), "sess-auq", None, dec)
        out = self.run_hook(self.HOOK, self.ask("I need the release token from the user (d-need-token). Which one?",
                                                labels=("Paste the release token", "Skip")))      # C9: the supply shape
        self.assert_allow_without_line(out)


if __name__ == "__main__":
    unittest.main()
