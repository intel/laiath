#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for audit-recursion-guard.py (PreToolUse:Agent)."""

from __future__ import annotations

import ast
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR, load_hook  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)

import _claim_schema  # noqa: E402

guard = load_hook("audit-recursion-guard.py")

# HOOK-CHANGE-TRIAGE hook-message-contract: audit-recursion-guard.py split the hierarchy text into the head line and `NEXT:` (SID-009 M1);
# failure was "'an author agent may launch only claim-audit-dispatcher; option-scout ... main-only (option-pipeline.md:17); other subagents dispatch nothing; ...' not found";
# verdict: TEST-WRONG; evidence: SID-009 M1, audit-recursion-guard.py:126-130; action: test edited (same two facts, now asserted as head part + NEXT part).
# HOOK-CHANGE-TRIAGE hook-message-contract: was head "...only claim-audit-dispatcher; option-scout and option-reviewer are main-only (...)" + NEXT "other subagents dispatch nothing; ...";
# the what and NEXT now state different halves (no repeated clause); verdict: TEST-WRONG (text restructured on purpose); evidence: audit-recursion-guard.py:125-130.
STEP_E_HEAD = "an author agent may launch only claim-audit-dispatcher"
STEP_E_NEXT = "NEXT: option-scout and option-reviewer are main-only (option-pipeline.md:17); return open work and options to main"


class TestClaimRecursionGuard(unittest.TestCase):

    def payload(
        self,
        caller: str | None,
        target: str | None,
        tool_name: str = "Agent",
        agent_id: str | None = None,
        transcript_path: str | None = None,
    ) -> dict:
        ti: dict = {"prompt": "test payload"}
        if target is not None:
            ti["subagent_type"] = target
        p: dict = {
            "session_id": "test-session",
            "tool_name": tool_name,
            "tool_input": ti,
        }
        if caller is not None:
            p["agent_type"] = caller
        if agent_id is not None:
            p["agent_id"] = agent_id
        if transcript_path is not None:
            p["transcript_path"] = transcript_path
        return p

    def test_authors_can_dispatch_dispatcher(self):
        authors = _claim_schema.schema()["author_agents"]
        for caller in authors:
            with self.subTest(caller=caller, via="agent_id"):
                res = guard.decide(self.payload(caller, "claim-audit-dispatcher", agent_id="sub-1"))
                self.assertEqual(res.get("decision"), "allow", f"Failed for author: {caller}")
            with self.subTest(caller=caller, via="transcript"):
                res = guard.decide(
                    self.payload(caller, "claim-audit-dispatcher", transcript_path=".laiath/tmp/proj/subagents/agent-sub1.jsonl")
                )
                self.assertEqual(res.get("decision"), "allow", f"Failed for author transcript: {caller}")
        for main_caller in (None, "", "main"):
            res = guard.decide(self.payload(main_caller, "claim-audit-dispatcher"))
            self.assertEqual(res.get("decision"), "allow", main_caller)
        # Unknown subagent (agent_id present, no agent_type) may launch nothing.
        res_unknown = guard.decide(self.payload(None, "claim-audit-dispatcher", agent_id="sub-1"))
        self.assertEqual(res_unknown.get("decision"), "deny")
        self.assertEqual(res_unknown.get("kind"), "hierarchy_violation")

    def test_main_can_dispatch_workflow_and_option_and_dispatcher_agents_only_not_claim_reviewer(self):
        for caller in (None, "", "main"):
            for target in ("plan", "debug", "check", "red-team", "kernel-design-impl",
                           "kernel-perf-optimization", "profiling", "implement",
                           "kernel-implement", "research", "runner", "executor", "scope",
                           "option-scout", "option-reviewer", "task-done-audit",
                           "claim-audit-dispatcher"):
                res = guard.decide(self.payload(caller, target))
                self.assertEqual(res.get("decision"), "allow", (caller, target))
            deny_rev = guard.decide(self.payload(caller, "claim-reviewer"))
            self.assertEqual(deny_rev.get("decision"), "deny", caller)
            self.assertEqual(deny_rev.get("kind"), "hierarchy_violation", caller)
            self.assertIn("claim-audit-dispatcher", deny_rev.get("text", ""))

    def test_a_caller_cannot_dispatch_the_dispatcher(self):
        for caller in ("claim-audit-dispatcher", "claim-reviewer", "task-done-audit"):
            for target in ("claim-audit-dispatcher", "task-done-audit"):
                with self.subTest(caller=caller, target=target):
                    res = guard.decide(self.payload(caller, target))
                    self.assertEqual(res.get("decision"), "deny")
                    self.assertEqual(res.get("kind"), "recursion_forbidden")

    def test_dispatcher_can_dispatch_reviewer(self):
        res = guard.decide(self.payload("claim-audit-dispatcher", "claim-reviewer"))
        self.assertEqual(res.get("decision"), "allow")

    def test_dispatcher_cannot_dispatch_arbitrary_or_empty_agent(self):
        for target in ("implement", "runner", "executor", "debug", "plan", "", None):
            res = guard.decide(self.payload("claim-audit-dispatcher", target))
            self.assertEqual(res.get("decision"), "deny", f"Should deny target: {target}")
            self.assertEqual(res.get("kind"), "hierarchy_violation")

    def test_reviewer_cannot_dispatch_any_agent(self):
        for target in ("runner", "executor", "claim-reviewer", "debug", "", None):
            res = guard.decide(self.payload("claim-reviewer", target))
            self.assertEqual(res.get("decision"), "deny", f"Should deny reviewer target: {target}")
            self.assertEqual(res.get("kind"), "hierarchy_violation")

    # HOOK-CHANGE-TRIAGE 2026-12-23: the `executor` agent type joins the `runner` rows (a non-author leaf type: no Agent tool, may dispatch nothing); failure was "none (new coverage)"; verdict: ADDED; evidence: .claude/agents/executor.md tools line, claim_schema.json author_agents; action: executor added next to runner.
    def test_executors_cannot_dispatch_dispatcher(self):
        for caller in ("implement", "runner", "executor", "kernel-implement", "option-scout", "option-reviewer", None, ""):
            for target in ("claim-audit-dispatcher", "implement", "runner", "executor", "option-scout",
                           "option-reviewer", "fork", "claim-reviewer", "", None):
                with self.subTest(caller=caller, target=target):
                    res = guard.decide(self.payload(caller, target, agent_id="sub-1"))
                    self.assertEqual(res.get("decision"), "deny", (caller, target))
                    self.assertEqual(res.get("kind"), "hierarchy_violation", (caller, target))
                    if target != "claim-reviewer":
                        # HOOK-CHANGE-TRIAGE hook-message-contract: the non-author-caller loop checked the old single-sentence hierarchy text;
                        # failure was "'an author agent may launch only claim-audit-dispatcher; option-scout ...' not found in text";
                        # verdict: TEST-WRONG; evidence: SID-009 M1 (what in the head line, advice after NEXT:), audit-recursion-guard.py:125-130; action: test edited.
                        self.assertIn(STEP_E_HEAD, res.get("text", ""))
                        self.assertIn(STEP_E_NEXT, res.get("text", ""))
        # task-done-audit subagent cannot dispatch anything either.
        for target in ("implement", "runner", "executor", "option-scout", "fork", "", None):
            res = guard.decide(self.payload("task-done-audit", target, agent_id="sub-1"))
            self.assertEqual(res.get("decision"), "deny", target)
            self.assertEqual(res.get("kind"), "hierarchy_violation", target)

    def test_author_cannot_dispatch_option_agents(self):
        authors = _claim_schema.schema()["author_agents"]
        for caller in authors:
            for target in ("option-scout", "option-reviewer", "implement", "runner", "executor", "fork", "claim-reviewer", "", None):
                with self.subTest(caller=caller, target=target):
                    res = guard.decide(self.payload(caller, target, agent_id="sub-1"))
                    self.assertEqual(res.get("decision"), "deny", (caller, target))
                    self.assertEqual(res.get("kind"), "hierarchy_violation", (caller, target))
                    if target != "claim-reviewer":
                        # HOOK-CHANGE-TRIAGE hook-message-contract: the author-caller loop pinned the same merged hierarchy sentence as one phrase;
                        # failure was "STEP_E_PHRASE not found in the deny text" for every author agent;
                        # verdict: TEST-WRONG; evidence: SID-009 M1, audit-recursion-guard.py:125-130 (head names the rule, NEXT names the main-only agents); action: test edited.
                        self.assertIn(STEP_E_HEAD, res.get("text", ""))
                        self.assertIn(STEP_E_NEXT, res.get("text", ""))

    def test_main_with_agent_flag_is_main(self):
        for caller in ("plan", "debug", "implement", "research", "scope"):
            for target in ("claim-audit-dispatcher", "option-scout", "option-reviewer",
                           "implement", "runner", "executor", "research", "task-done-audit"):
                with self.subTest(caller=caller, target=target):
                    res = guard.decide(
                        self.payload(caller, target, transcript_path=".laiath/tmp/claude-proj/main-session.jsonl")
                    )
                    self.assertEqual(res.get("decision"), "allow", (caller, target))
            deny_rev = guard.decide(self.payload(caller, "claim-reviewer"))
            self.assertEqual(deny_rev.get("decision"), "deny", caller)
            self.assertEqual(deny_rev.get("kind"), "hierarchy_violation", caller)

    def test_guard_fails_closed_for_subagent(self):
        def run_with_bytes(raw: bytes, fault: str | None = None, raise_decide: bool = False) -> tuple[int, dict | None]:
            with tempfile.TemporaryDirectory() as tmp:
                err_log = os.path.join(tmp, "hook-errors.jsonl")
                env_patch = {"LAIATH_HOOK_ERROR_LOG": err_log, "CLAUDE_PROJECT_DIR": tmp}
                if fault:
                    env_patch["LAIATH_HOOK_FAULT"] = fault
                else:
                    env_patch["LAIATH_HOOK_FAULT"] = ""
                stdout = io.StringIO()
                old_stdin = sys.stdin
                sys.stdin = io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8")
                code = 0
                try:
                    with mock.patch.dict(os.environ, env_patch), redirect_stdout(stdout):
                        if raise_decide:
                            with mock.patch.object(guard, "decide", side_effect=RuntimeError("boom")):
                                try:
                                    guard.main()
                                except SystemExit as e:
                                    code = e.code if isinstance(e.code, int) else 0
                        else:
                            try:
                                guard.main()
                            except SystemExit as e:
                                code = e.code if isinstance(e.code, int) else 0
                finally:
                    sys.stdin = old_stdin
                out = stdout.getvalue().strip()
                return code, (json.loads(out) if out else None)

        sub_raw = json.dumps(self.payload("plan", "claim-audit-dispatcher", agent_id="sub-1")).encode("utf-8")
        for kw in ({"fault": "audit-recursion-guard"}, {"raise_decide": True}):
            code, out = run_with_bytes(sub_raw, **kw)
            self.assertEqual(code, 0)
            self.assertIsNotNone(out)
            hso = out["hookSpecificOutput"]
            self.assertEqual(hso["hookEventName"], "PreToolUse")
            self.assertEqual(hso["permissionDecision"], "deny")
            self.assertIn("HOOK-ERROR", hso["permissionDecisionReason"])
            self.assertIn("HOOK-ERROR", out["systemMessage"])

        main_raw = json.dumps(self.payload("plan", "option-scout")).encode("utf-8")
        for kw in ({"fault": "audit-recursion-guard"}, {"raise_decide": True}):
            code, out = run_with_bytes(main_raw, **kw)
            self.assertEqual(code, 0)
            # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
            # failure was "unexpectedly None"; verdict: TEST-WRONG;
            # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
            self.assertIsNone(out)

        code, out = run_with_bytes(b"{not-json")
        self.assertEqual(code, 0)
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "unexpectedly None"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertIsNone(out)

    def test_fail_closed_for_transcript_path_without_agent_id(self):
        # path 2: a subagent transcript path with no agent_id still fails closed on a decide raise.
        self.assertTrue(guard._is_subagent_fail_closed(
            {"transcript_path": ".laiath/tmp/proj/subagents/agent-sub1.jsonl"}))
        self.assertFalse(guard._is_subagent_fail_closed({"transcript_path": ".laiath/tmp/proj/main-session.jsonl"}))
        raw = json.dumps(self.payload(
            "plan", "claim-audit-dispatcher", transcript_path=".laiath/tmp/proj/subagents/agent-sub1.jsonl")).encode("utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            env_patch = {"LAIATH_HOOK_ERROR_LOG": os.path.join(tmp, "e.jsonl"), "CLAUDE_PROJECT_DIR": tmp,
                         "LAIATH_HOOK_FAULT": ""}
            stdout = io.StringIO()
            old_stdin = sys.stdin
            sys.stdin = io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8")
            try:
                with mock.patch.dict(os.environ, env_patch), redirect_stdout(stdout), \
                        mock.patch.object(guard, "decide", side_effect=RuntimeError("boom")):
                    try:
                        guard.main()
                    except SystemExit:
                        pass
            finally:
                sys.stdin = old_stdin
        out = json.loads(stdout.getvalue().strip())
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny")

    def test_helper_import_failure_stays_open_for_subagent(self):
        # path 3: with the helpers unimportable the hook prints HOOK-ERROR helper-import and exits 0, no deny.
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            lone = os.path.join(tmp, "audit-recursion-guard.py")
            with open(os.path.join(HOOKS_DIR, "audit-recursion-guard.py"), "rb") as src, open(lone, "wb") as dst:
                dst.write(src.read())
            raw = json.dumps(self.payload("plan", "claim-audit-dispatcher", agent_id="sub-1"))
            proc = subprocess.run([sys.executable, "-I", lone], input=raw, capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0)
        out = json.loads(proc.stdout.strip())
        self.assertIn("HOOK-ERROR audit-recursion-guard helper-import", out["systemMessage"])
        self.assertNotIn("hookSpecificOutput", out)

    def test_author_set_from_schema(self):
        src_path = os.path.join(HOOKS_DIR, "audit-recursion-guard.py")
        with open(src_path, encoding="utf-8") as fh:
            src = fh.read()
        tree = ast.parse(src)
        string_constants = {
            n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
        }
        authors = set(_claim_schema.schema()["author_agents"])
        self.assertEqual(string_constants & authors, set(), "Hardcoded author names found in audit-recursion-guard.py")
        self.assertIn("author_agents", string_constants)

        with mock.patch.object(
            guard._S, "schema", return_value={**_claim_schema.schema(), "author_agents": ["custom-author-x"]}
        ):
            self.assertEqual(
                guard.decide(self.payload("custom-author-x", "claim-audit-dispatcher", agent_id="s1")).get("decision"),
                "allow",
            )
            self.assertEqual(
                guard.decide(self.payload("plan", "claim-audit-dispatcher", agent_id="s1")).get("decision"),
                "deny",
            )

    def test_docstring_names_option_agents_main_only(self):
        doc = guard.__doc__ or ""
        self.assertIn("option-scout", doc)
        self.assertIn("option-reviewer", doc)
        self.assertIn("main-only", doc)
        self.assertIn("option-pipeline.md:17", doc)

    def test_emit_deny_reason_tailored_and_no_system_message(self):
        for p in (
            self.payload(None, "claim-reviewer"),
            self.payload("claim-reviewer", "claim-audit-dispatcher"),
            self.payload("plan", "option-scout", agent_id="a1"),
        ):
            res = guard.decide(p)
            self.assertEqual(res.get("decision"), "deny")
            buf = io.StringIO()
            with redirect_stdout(buf):
                guard.emit_deny(res["text"], res["kind"], p)
            out = json.loads(buf.getvalue())
            # HOOK-CHANGE-TRIAGE hook-message-contract: audit-recursion-guard.py emit_deny dropped the user-only systemMessage copy (_system_note);
            # failure was "KeyError: 'systemMessage'"; verdict: TEST-WRONG; evidence: SID-009 M3, audit-recursion-guard.py:42-51; action: test edited
            # (the deny reason carries the tailored text, no systemMessage on a deny without a fault note).
            self.assertEqual(sorted(out), ["hookSpecificOutput"])
            msg = out["hookSpecificOutput"]["permissionDecisionReason"]
            self.assertIn("\nNEXT: ", msg)
            if p.get("agent_id"):
                self.assertIn("option-scout", msg)
                self.assertIn("option-reviewer", msg)
                self.assertIn("main-only", msg)

        # agent_type alone (main --agent plan) uses main's system note, not subagent's.
        main_p = self.payload("plan", "claim-reviewer")
        res_m = guard.decide(main_p)
        buf = io.StringIO()
        with redirect_stdout(buf):
            guard.emit_deny(res_m["text"], res_m["kind"], main_p)
        out_m = json.loads(buf.getvalue())
        # HOOK-CHANGE-TRIAGE hook-message-contract: the main-agent claim-reviewer deny no longer prints a user-only systemMessage;
        # failure was "KeyError: 'systemMessage'" on the old 'direct claim-reviewer dispatch denied' note;
        # verdict: TEST-WRONG; evidence: SID-009 M3, audit-recursion-guard.py:42-51 (emit_deny writes only hookSpecificOutput); action: test edited.
        self.assertNotIn("systemMessage", out_m)
        self.assertIn("claim-reviewer", out_m["hookSpecificOutput"]["permissionDecisionReason"])

    def test_non_agent_tools_pass_through(self):
        p = {
            "session_id": "test-session",
            "tool_name": "Bash",
            "tool_input": {"command": "cargo test"},
            "agent_type": "claim-reviewer",
        }
        res = guard.decide(p)
        self.assertEqual(res.get("decision"), "allow")


if __name__ == "__main__":
    unittest.main(verbosity=2)
