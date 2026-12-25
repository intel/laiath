#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Regression coverage for `stop-gate.py` SubagentStop fallback/tool-only handling (`RC-M3`), `_option_pipeline.py` N17 `.venv` phrasing (`RC-M6`), and `option-pipeline-auq.py` multi-question `[question i/N (d-id)]` deny tagging (`RC-M6`).

Run with:
    python3 .claude/hooks/tests/option_pipeline/test_stop_flush_and_auq_venv_index.py -v
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_stop_flush_and_auq_venv_index.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import LIB, HookRunner, write_transcript  # noqa: E402

EVIDENCE = "the user must approve installing host packages into the shared environment"


class TestSubagentStopFallbackAndToolOnly(unittest.TestCase):
    def test_subagent_stop_resolves_fallback_transcript_when_agent_transcript_path_omitted(self):
        with tempfile.TemporaryDirectory() as base:
            # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
            hr = HookRunner(base, hook="stop-gate.py")
            sid = "sess-sub-fallback"
            parent_tp = os.path.join(base, sid + ".jsonl")
            write_transcript(parent_tp, [{"type": "user", "message": {"role": "user", "content": "go"}}])
            sub_dir = os.path.join(base, sid, "subagents")
            os.makedirs(sub_dir, exist_ok=True)
            sub_tp = os.path.join(sub_dir, "agent-scout99.jsonl")
            write_transcript(sub_tp, [
                {"type": "user", "message": {"role": "user", "content": "scout options"}},
                {"type": "assistant", "message": {"role": "assistant", "content": [{
                    "type": "tool_use", "id": "hb-1", "name": "SubagentHandback",
                    "input": {"message": "Candidate A and Candidate B compared cleanly."},
                }]}},
            ])
            rc, out, _ = hr.run({
                "hook_event_name": "SubagentStop",
                "session_id": sid,
                "agent_type": "option-scout",
                "agent_id": "scout99",
                "transcript_path": parent_tp,
                "last_assistant_message": "",
            }, headless=False)
            self.assertEqual(rc, 0)
            self.assertIsNone(out)
            runs = LIB.read_jsonl(os.path.join(hr.root, "runs.jsonl"))
            self.assertEqual(len(runs), 1)
            self.assertTrue(runs[0].get("return_sha256"), f"expected non-empty return_sha256, got {runs[0]}")

    def test_tool_only_non_pipeline_subagent_stop_logs_no_subagent_stop_no_message_error(self):
        with tempfile.TemporaryDirectory() as base:
            # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
            hr = HookRunner(base, hook="stop-gate.py")
            sid = "sess-sub-toolonly"
            sub_tp = hr.transcript([
                {"type": "user", "message": {"role": "user", "content": "run check"}},
                {"type": "assistant", "message": {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "tu-1", "name": "Bash", "input": {"command": "true"}},
                ]}},
            ])
            rc, out, _ = hr.run({
                "hook_event_name": "SubagentStop",
                "session_id": sid,
                "agent_type": "runner",
                "agent_id": "run77",
                "agent_transcript_path": sub_tp,
                "last_assistant_message": "",
            }, headless=False)
            self.assertEqual(rc, 0)
            self.assertIsNone(out)
            outcomes = [e.get("outcome") for e in hr.events()]
            self.assertNotIn("error:subagent-stop-no-message", outcomes)

    def test_delayed_fallback_creation_and_bd5c_decision_handoff_on_fallback_transcript(self):
        import threading
        import time

        with tempfile.TemporaryDirectory() as base:
            # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
            hr = HookRunner(base, hook="stop-gate.py")
            sid = "sess-sub-delayed"
            parent_tp = os.path.join(base, sid + ".jsonl")
            write_transcript(parent_tp, [{"type": "user", "message": {"role": "user", "content": "go"}}])
            sub_dir = os.path.join(base, sid, "subagents")
            sub_tp = os.path.join(sub_dir, "agent-plan88.jsonl")

            def _delayed_write():
                time.sleep(0.02)
                os.makedirs(sub_dir, exist_ok=True)
                write_transcript(sub_tp, [
                    {"type": "user", "message": {"role": "user", "content": "plan"}},
                    {"type": "assistant", "message": {"role": "assistant", "content": [{
                        "type": "tool_use", "id": "hb-d1", "name": "SubagentHandback",
                        "input": {"message": "## Decisions I made myself\n- d-unrec-fallback: picked layout A.\n"},
                    }]}},
                ])

            writer = threading.Thread(target=_delayed_write)
            writer.start()
            try:
                rc, out, _ = hr.run({
                    "hook_event_name": "SubagentStop",
                    "session_id": sid,
                    "agent_type": "plan",
                    "agent_id": "plan88",
                    "transcript_path": parent_tp,
                    "last_assistant_message": "",
                }, headless=False)
            finally:
                writer.join(timeout=2.0)
            self.assertEqual(rc, 0)
            # BD-5c: SubagentHandback already delivered on fallback transcript -> hand to main, never block
            self.assertIsNone(out, f"expected BD-5c hand-to-main allow, got {out}")
            outcomes = [e.get("outcome") for e in hr.events()]
            self.assertIn("subagent-decisions:handed-to-main", outcomes)
            self.assertNotIn("error:subagent-stop-no-message", outcomes)

    def test_earlier_tool_call_followed_by_unflushed_stop_still_records_subagent_stop_no_message(self):
        with tempfile.TemporaryDirectory() as base:
            # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
            hr = HookRunner(base, hook="stop-gate.py")
            sid = "sess-sub-unflushed"
            sub_tp = hr.transcript([
                {"type": "user", "message": {"role": "user", "content": "plan"}},
                {"type": "assistant", "message": {"id": "m-early", "role": "assistant", "content": [
                    {"type": "tool_use", "id": "tu-1", "name": "Read", "input": {"file_path": "CLAUDE.md"}},
                ]}},
                {"type": "user", "message": {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu-1", "content": "ok"},
                ]}},
            ])
            rc, out, _ = hr.run({
                "hook_event_name": "SubagentStop",
                "session_id": sid,
                "agent_type": "plan",
                "agent_id": "plan90",
                "agent_transcript_path": sub_tp,
                "last_assistant_message": "",
            }, headless=False)
            self.assertEqual(rc, 0)
            self.assertIsNone(out)
            outcomes = [e.get("outcome") for e in hr.events()]
            self.assertIn("error:subagent-stop-no-message", outcomes)


class TestN17VenvAndMultiQuestionAuqDenyIndex(unittest.TestCase):
    def test_n17_matches_dotenv_and_multi_package_install_without_admitting_eng_choice(self):
        q_multi = "May I install torch (CPU), transformers, safetensors, gguf and bfcl_eval into .venv?"
        self.assertTrue(LIB.c6_authorization_ok(q_multi, q_multi))
        q_venv = "May I run pip install gguf in a venv?"
        self.assertTrue(LIB.c6_authorization_ok(q_venv, q_venv))
        q_eng = "May I pick the serialization package format for the internal cache?"
        self.assertFalse(LIB.c6_authorization_ok(q_eng, q_eng))

    def test_auq_admits_dotenv_authorization_and_tags_failing_index_on_multi_question_deny(self):
        with tempfile.TemporaryDirectory() as base:
            hr = HookRunner(base, hook="option-pipeline-auq.py")
            sid = "sess-auq-venv"
            subj1 = "May I install torch (CPU), transformers, safetensors, gguf and bfcl_eval into .venv"
            LIB.append_ledger(hr.root, sid, None, {
                "v": 1, "id": "d-venv-install", "subject": subj1, "chosen": "ask",
                "escalated_to_user": True, "user_only_reason": "authorization",
                "escalation_evidence": EVIDENCE,
                "no_pipeline_reason": "host environment package installation requires user authorization",
            })
            q_valid = {
                "header": "Venv",
                "question": subj1 + " (d-venv-install)?",
                "multiSelect": False,
                "options": [
                    {"label": "Yes, install into .venv", "description": "Install packages"},
                    {"label": "No, skip install", "description": "Keep .venv unchanged"},
                ],
            }
            # 1) Single valid N17 .venv question -> silent allow (out is None)
            rc1, out1, _ = hr.run({
                "hook_event_name": "PreToolUse",
                "tool_name": "AskUserQuestion",
                "session_id": sid,
                "tool_input": {"questions": [q_valid]},
            }, headless=False)
            self.assertEqual(rc1, 0)
            # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG. An interactive allow now prints one provenance line
            # (`Allowed question: <d- id>, kind, scout agent, reviewer agents`) as additionalContext; it is still an allow.
            self.assertEqual(out1["hookSpecificOutput"]["permissionDecision"], "allow", f"expected allow on N17 .venv authorization, got {out1}")
            self.assertIn("d-venv-install", out1["hookSpecificOutput"]["additionalContext"])

            # 2) Multi-question call where question 1 passes (fresh d-id) and question 2 cites unrecorded d-missing-id ->
            #    deny message tags `[question 2/2 (d-missing-id)]` on line 1!
            sid2 = "sess-auq-multi-deny"
            LIB.append_ledger(hr.root, sid2, None, {
                "v": 1, "id": "d-venv-ok", "subject": subj1, "chosen": "ask",
                "escalated_to_user": True, "user_only_reason": "authorization",
                "escalation_evidence": EVIDENCE,
                "no_pipeline_reason": "host environment package installation requires user authorization",
            })
            q_ok2 = dict(q_valid, question=subj1 + " (d-venv-ok)?")
            q_bad2 = {
                "header": "Roadmap",
                "question": "Confirm the proposed stage roadmap (d-missing-id)?",
                "multiSelect": False,
                "options": [
                    {"label": "Confirm", "description": "Accept roadmap"},
                    {"label": "Revise", "description": "Change stages"},
                ],
            }
            rc2, out2, _ = hr.run({
                "hook_event_name": "PreToolUse",
                "tool_name": "AskUserQuestion",
                "session_id": sid2,
                "tool_input": {"questions": [q_ok2, q_bad2]},
            }, headless=False)
            self.assertEqual(rc2, 0)
            self.assertEqual(out2["hookSpecificOutput"]["permissionDecision"], "deny")
            reason = out2["hookSpecificOutput"]["permissionDecisionReason"]
            self.assertIn("[question 2/2 (d-missing-id)]", reason.splitlines()[0])

    def test_superseded_escalation_rejected_by_escalation_valid_excluded_from_v4_cli_t0_and_c6_names_supersedes(self):
        from unittest import mock

        subj = "May I install torch into .venv"
        q = {"text": subj + " (d-sup-1)?", "labels": ["Yes, allow", "Skip"], "cls": None}
        for field in ("superseded_by", "resolved_by"):
            row = {
                "session_id": "s-sup",
                "decision": {
                    "id": "d-sup-1", "subject": subj, "chosen": "ask-user",
                    "escalated_to_user": True, "user_only_reason": "authorization",
                    "escalation_evidence": EVIDENCE,
                    "no_pipeline_reason": "approval has no option set to compare",
                    field: "d-sup-2",
                },
            }
            self.assertEqual(LIB.escalation_valid(row, q, {}, None, "s-sup"), "out-of-scope")

        with mock.patch.dict(os.environ, {"LAIATH_HOOK_DETAIL_INLINE": "1"}, clear=False):
            first = LIB.auq_scope_reason("engineering-authorization")
            again = LIB.auq_scope_reason("engineering-authorization", [1, "engineering-authorization"])
            self.assertIn("--supersedes <old d-id>", first)
            self.assertLessEqual(len(first.encode("utf-8")), LIB.SCOPE_FIRST_MAX_BYTES)
            self.assertLessEqual(len(again.encode("utf-8")), LIB.SCOPE_REPEAT_MAX_BYTES)

        # V4 cli_t0: a T0 decision superseded later in the same turn does not trigger Stop check V4 across >1 directory
        with tempfile.TemporaryDirectory() as base:
            # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
            hr = HookRunner(base, hook="stop-gate.py")
            sid = "sess-v4-sup"
            d_old = {
                "v": 1, "id": "d-old-t0", "subject": "Initial T0 choice before widening",
                "alternatives": [{"id": "a", "summary": "opt a", "reversibility": "R0"},
                                 {"id": "b", "summary": "opt b", "reversibility": "R0"}],
                "chosen": "a", "tier": {"level": "T0", "blast": "B1", "reversibility": "R0"},
                "reason": "initial", "revisit_trigger": "more dirs touched",
            }
            LIB.append_ledger(hr.root, sid, None, d_old, rev=1)
            LIB.append_ledger(hr.root, sid, None, dict(d_old, superseded_by="d-new-t1"), rev=2)
            tp = hr.transcript([
                {"type": "user", "message": {"role": "user", "content": "implement across two dirs"}},
                {"type": "assistant", "message": {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "w1", "name": "Write", "input": {"file_path": "dir_a/x.py", "content": "x=1\n"}},
                    {"type": "tool_use", "id": "w2", "name": "Write", "input": {"file_path": "dir_b/y.py", "content": "y=2\n"}},
                    {"type": "text", "text": "Completed both modules."},
                ]}},
            ])
            rc, out, _ = hr.run({
                "hook_event_name": "Stop",
                "session_id": sid,
                "transcript_path": tp,
                "stop_hook_active": False,
                "last_assistant_message": "Completed both modules.",
            }, headless=True)
            self.assertEqual(rc, 0)
            self.assertIsNone(out, f"superseded T0 must not trigger Stop check V4, got {out}")

        repo_root = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
        for rel, needle in (
            (".claude/agents/option-scout.md", "ask-"),
            (".claude/agents/runner.md", "uname -s"),
            (".claude/agents/implement.md", "SubagentHandback"),
            ("CLAUDE.md", "--supersedes"),
        ):
            with open(os.path.join(repo_root, rel), encoding="utf-8") as fh:
                self.assertIn(needle, fh.read(), rel)


if __name__ == "__main__":
    unittest.main(verbosity=2)
