#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Regression coverage for subagent handback extraction, reviewer verdict formatting tolerance, and step-1 register hold logging.

Covers:
  - `RC-M1`: `_handback.scan` stays a 2-tuple `(handback, deny)` while `_handback.report_text` returns newer post-handback `end_turn` text after a one-shot `SubagentHandback` block.
  - `RC-M2`: `_handback.final_report` and `_claim_record.transcript_report` combine same-turn sibling assistant `text` when `SubagentHandback` holds only a summary, and `_claim_render.parse_reviewer_report` parses `####` and bold `**Verdict**`/`**Reasoning**`/`**Finding**` headings.
  - `RC-M4`: `claim-author-register-gate.py` `verdict == "register"` (`claims-registered` step-1 reply) emits `{"decision": "block"}` without calling `record_deny`, while `verdict == "block"` (`author-no-claim`) records `hook.deny`.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_handback_verdict_and_register_hold.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_handback_verdict_and_register_hold.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT, load_hook  # noqa: E402


def _run_hook(mod, payload: dict):
    raw = json.dumps(payload).encode("utf-8")
    stdin = io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8")
    stdout, stderr = io.StringIO(), io.StringIO()
    code = 0
    old_stdin = sys.stdin
    sys.stdin = stdin
    try:
        with redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                mod.main()
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else 0
    finally:
        sys.stdin = old_stdin
    out = stdout.getvalue().strip()
    return code, (json.loads(out) if out else None)

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_ledger as L  # noqa: E402
import _claim_record as REC  # noqa: E402
import _claim_render as REN  # noqa: E402
import _handback as HB  # noqa: E402


def _write_jsonl(path: str, rows: list[dict]) -> str:
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return path


class TestHandbackExtraction(unittest.TestCase):
    def test_scan_stays_two_tuple_and_report_text_uses_post_handback_end_turn(self):
        with tempfile.TemporaryDirectory() as td:
            tp = _write_jsonl(os.path.join(td, "agent.jsonl"), [
                {"type": "user", "message": {"role": "user", "content": "write plan"}},
                {"type": "assistant", "message": {
                    "role": "assistant",
                    "stop_reason": "tool_use",
                    "content": [{
                        "type": "tool_use", "id": "hb-1", "name": "SubagentHandback",
                        "input": {"message": '{"claims": ["c-stale"]}'},
                    }],
                }},
                {"type": "user", "message": {"role": "user", "content": "SubagentStop hook blocked: register claims"}},
                {"type": "assistant", "message": {
                    "role": "assistant",
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": '{"claims": ["c1", "c2"]}'}],
                }},
            ])
            res = HB.scan(tp)
            self.assertEqual(res, ('{"claims": ["c-stale"]}', False))
            self.assertEqual(
                HB.report_text({"agent_transcript_path": tp, "last_assistant_message": ""}),
                '{"claims": ["c1", "c2"]}',
            )

    def test_final_report_and_transcript_report_combine_sibling_text_when_handback_is_summary(self):
        with tempfile.TemporaryDirectory() as td:
            claim_sec = (
                "### Claim ID: c3\n"
                "### Verdict\nCONFIRM\n"
                "### Reasoning\nVerified in `laiath/src/lib.rs:42`.\n"
            )
            # 1) Split JSONL lines sharing message.id: text line BEFORE SubagentHandback line (archived a0109127 pattern)
            tp_pre = _write_jsonl(os.path.join(td, "reviewer_pre.jsonl"), [
                {"type": "user", "message": {"role": "user", "content": "audit c3"}},
                {"type": "assistant", "message": {
                    "id": "msg-split-pre",
                    "role": "assistant",
                    "stop_reason": None,
                    "content": [{"type": "text", "text": claim_sec}],
                }},
                {"type": "assistant", "message": {
                    "id": "msg-split-pre",
                    "role": "assistant",
                    "stop_reason": "tool_use",
                    "content": [{
                        "type": "tool_use", "id": "hb-2", "name": "SubagentHandback",
                        "input": {"message": "Completed review of all assigned claims."},
                    }],
                }},
            ])
            rep, pending = HB.final_report({"agent_transcript_path": tp_pre, "last_assistant_message": ""})
            self.assertFalse(pending)
            self.assertIn("### Claim ID: c3", rep)
            self.assertIn("Completed review of all assigned claims.", rep)
            self.assertIn("### Claim ID: c3", REC.transcript_report(tp_pre))

            # 2) Split JSONL lines sharing message.id: SubagentHandback line BEFORE trailing text line with end_turn
            tp_post = _write_jsonl(os.path.join(td, "reviewer_post.jsonl"), [
                {"type": "user", "message": {"role": "user", "content": "audit c3"}},
                {"type": "assistant", "message": {
                    "id": "msg-split-post",
                    "role": "assistant",
                    "stop_reason": "tool_use",
                    "content": [{
                        "type": "tool_use", "id": "hb-3", "name": "SubagentHandback",
                        "input": {"message": "Completed review of all assigned claims."},
                    }],
                }},
                {"type": "assistant", "message": {
                    "id": "msg-split-post",
                    "role": "assistant",
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": claim_sec}],
                }},
            ])
            rep2, pending2 = HB.final_report({"agent_transcript_path": tp_post, "last_assistant_message": ""})
            self.assertFalse(pending2)
            self.assertIn("### Claim ID: c3", rep2)
            self.assertIn("Completed review of all assigned claims.", rep2)
            self.assertIn("### Claim ID: c3", REC.transcript_report(tp_post))
            # Same-message.id trailing text must NOT clobber report_text as if it were a post-block turn
            self.assertEqual(
                HB.report_text({"agent_transcript_path": tp_post, "last_assistant_message": ""}),
                "Completed review of all assigned claims.",
            )

    def test_trailing_api_request_blob_does_not_clobber_sibling_text_or_post_end_turn(self):
        with tempfile.TemporaryDirectory() as td:
            claim_sec = (
                "### Claim ID: c3\n"
                "### Verdict\nCONFIRM\n"
                "### Reasoning\nVerified in `laiath/src/lib.rs:42`.\n"
            )
            tp_blob = _write_jsonl(os.path.join(td, "reviewer_blob.jsonl"), [
                {"type": "assistant", "message": {
                    "id": "m1", "role": "assistant",
                    "content": [{"type": "text", "text": claim_sec}],
                }},
                {"type": "assistant", "message": {
                    "id": "m1", "role": "assistant",
                    "content": [{"type": "tool_use", "name": "SubagentHandback", "input": {"message": "Summary only"}}],
                }},
                {"type": "api-request-blob", "message": {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "name": "SubagentHandback", "input": {"message": "Summary only"}}],
                }},
            ])
            rep, pending = HB.final_report({"agent_transcript_path": tp_blob, "last_assistant_message": ""})
            self.assertFalse(pending)
            self.assertIn("### Claim ID: c3", rep)
            self.assertIn("### Claim ID: c3", REC.transcript_report(tp_blob))

            tp_post_blob = _write_jsonl(os.path.join(td, "author_blob.jsonl"), [
                {"type": "assistant", "message": {
                    "id": "m2", "role": "assistant",
                    "content": [{"type": "tool_use", "name": "SubagentHandback", "input": {"message": "stale c_old"}}],
                }},
                {"type": "assistant", "message": {
                    "id": "m3", "role": "assistant", "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "updated c1 full report"}],
                }},
                {"type": "api-request-blob", "message": {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "name": "SubagentHandback", "input": {"message": "stale c_old"}}],
                }},
            ])
            self.assertEqual(
                HB.report_text({"agent_transcript_path": tp_post_blob, "last_assistant_message": ""}),
                "updated c1 full report",
            )


    def test_pre_enforce_end_turn_combined_when_handback_is_summary(self):
        with tempfile.TemporaryDirectory() as td:
            claim_sec = (
                "### Claim Review Verdict\n\n"
                "### Claim ID: c45\n"
                "### Verdict\nCONFIRM\n"
                "### Reasoning\nVerified in `laiath/src/table.rs:19`.\n"
            )
            tp = _write_jsonl(os.path.join(td, "agent-a056ba4e.jsonl"), [
                {"type": "api-request-shape", "shape": {"tools": [{"name": "Read"}, {"name": "SubagentHandback"}]}},
                {"type": "assistant", "message": {
                    "id": "msg-turn1", "role": "assistant", "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": claim_sec}],
                }},
                {"type": "user", "message": {"role": "user", "content": "[handback-send-enforce] call SubagentHandback"}},
                {"type": "assistant", "message": {
                    "id": "msg-turn2", "role": "assistant", "stop_reason": "tool_use",
                    "content": [{
                        "type": "tool_use", "id": "hb-sum", "name": "SubagentHandback",
                        "input": {"message": "## Claim Review Summary\n\n**Claim c45: CONFIRM**"},
                    }],
                }},
            ])
            rep, pending = HB.final_report({"agent_transcript_path": tp, "last_assistant_message": "", "stop_hook_active": True})
            self.assertFalse(pending)
            self.assertIn("### Claim ID: c45", rep)
            self.assertIn("**Claim c45: CONFIRM**", rep)
            t_rep = REC.transcript_report(tp)
            self.assertIsNotNone(t_rep)
            self.assertIn("### Claim ID: c45", t_rep)

    def test_stop2_flush_race_polls_and_falls_back_to_pre_enforce_text(self):
        with tempfile.TemporaryDirectory() as td:
            claim_sec = (
                "### Claim ID: c16\n"
                "### Verdict\nCONFIRM\n"
                "### Reasoning\nVerified in `laiath/src/base.rs:10`.\n"
            )
            tp_unflushed = _write_jsonl(os.path.join(td, "agent-a96aa06e.jsonl"), [
                {"type": "api-request-shape", "shape": {"tools": [{"name": "Read"}, {"name": "SubagentHandback"}]}},
                {"type": "assistant", "message": {
                    "id": "msg-t1", "role": "assistant", "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": claim_sec}],
                }},
                {"type": "user", "message": {"role": "user", "content": "[handback-send-enforce]"}},
            ])
            with mock.patch("time.sleep", return_value=None) as sleep_mock:
                rep, pending = HB.final_report({
                    "agent_transcript_path": tp_unflushed,
                    "last_assistant_message": "",
                    "stop_hook_active": True,
                })
                self.assertGreaterEqual(sleep_mock.call_count, 1)
                self.assertFalse(pending)
                self.assertIn("### Claim ID: c16", rep)

            # Simulate SubagentHandback flushing on retry #2 during the Stop-2 poll
            tp_delayed = _write_jsonl(os.path.join(td, "agent-delayed.jsonl"), [
                {"type": "api-request-shape", "shape": {"tools": [{"name": "Read"}, {"name": "SubagentHandback"}]}},
                {"type": "assistant", "message": {
                    "id": "msg-t1", "role": "assistant", "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": claim_sec}],
                }},
            ])
            flushed_row = json.dumps({
                "type": "assistant",
                "message": {
                    "id": "msg-t2", "role": "assistant", "stop_reason": "tool_use",
                    "content": [{
                        "type": "tool_use", "id": "hb-late", "name": "SubagentHandback",
                        "input": {"message": "### Claim ID: c16\n### Verdict\nREFUTE\n### Reasoning\nLate flush.\n"},
                    }],
                },
            }) + "\n"

            def _append_on_sleep(_dt):
                with open(tp_delayed, "a", encoding="utf-8") as fh:
                    fh.write(flushed_row)

            with mock.patch("time.sleep", side_effect=_append_on_sleep):
                rep2, pending2 = HB.final_report({
                    "agent_transcript_path": tp_delayed,
                    "last_assistant_message": "",
                    "stop_hook_active": True,
                })
                self.assertFalse(pending2)
                self.assertIn("REFUTE", rep2)


class TestClaimVerdictSectionTolerance(unittest.TestCase):
    def test_bold_and_h4_headings_parse_in_parse_reviewer_report(self):
        report = (
            "#### Claim ID: c6\n"
            "**Evidence Examined:**\n"
            "- `laiath/src/kernel.rs:88`\n"
            "**Verdict**\n"
            "CONFIRM\n"
            "**Reasoning:**\n"
            "`laiath/src/kernel.rs:88` checks stride alignment before launch.\n"
        )
        parsed = REN.parse_reviewer_report(report, wanted=("c6",))
        self.assertEqual(len(parsed), 1)
        cid, verdict, finding, ok, reason = parsed[0]
        self.assertEqual(cid, "c6")
        self.assertTrue(ok)
        self.assertEqual(verdict, "CONFIRM")
        self.assertIsNone(finding)
        self.assertIn("laiath/src/kernel.rs:88", reason)

    def test_inline_bold_headings_and_bold_finding_keys_parse_in_linear_time(self):
        import time as _time
        report = (
            "### Claim ID: c9\n"
            "**Evidence examined:** `laiath/src/a.rs:10`\n"
            "**Verdict:** CONFIRM\n"
            "**Reasoning:** Confirmed at `laiath/src/a.rs:10`. Note that **Verdict** is final.\n\n"
            "### Claim ID: c37\n"
            "**Evidence examined**: `laiath/src/b.rs:20`\n"
            "**Verdict**: REFUTE\n"
            "**Reasoning**: Contradicted by `laiath/src/b.rs:20`.\n"
            "**Finding**:\n"
            "- **scope:** core\n"
            "- **impact**: part\n"
            "- **cost:** S\n"
            "- **detail**: `laiath/src/b.rs:20` uses unsigned stride.\n"
        )
        t0 = _time.monotonic()
        # Include pathological blank-padded lines to verify linear O(n) matching
        padded = report + "\n" + (" " * 1950 + "**Verdict:**\n")
        parsed = REN.parse_reviewer_report(padded, wanted=("c9", "c37"))
        elapsed = _time.monotonic() - t0
        self.assertLess(elapsed, 0.2)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0][0], "c9")
        self.assertEqual(parsed[0][1], "CONFIRM")
        self.assertIn("Confirmed at `laiath/src/a.rs:10`.", parsed[0][4])
        self.assertEqual(parsed[1][0], "c37")
        self.assertEqual(parsed[1][1], "REFUTE")
        self.assertEqual(parsed[1][2], {
            "scope": "core",
            "impact": "part",
            "cost": "S",
            "detail": "`laiath/src/b.rs:20` uses unsigned stride.",
        })

    def test_claim_reviewer_card_forbids_confirm_on_unexamined_evidence(self):
        with open(os.path.join(REPO_ROOT, ".claude/agents/claim-reviewer.md"), encoding="utf-8") as fh:
            card = fh.read()
        self.assertIn("not directly", card)
        self.assertIn("INSUFFICIENT", card)


class TestRegisterGateHoldDoesNotLogHookDeny(unittest.TestCase):
    def test_register_verdict_emits_block_without_error_log_while_author_no_claim_logs_deny(self):
        mod = load_hook("claim-author-register-gate.py")
        with tempfile.TemporaryDirectory() as root:
            task_rel = ".laiath/tasks/11-16-demo"
            claims_dir = os.path.join(root, task_rel, "claims")
            os.makedirs(claims_dir, exist_ok=True)
            open(os.path.join(root, task_rel, "task.json"), "w", encoding="utf-8").close()  # a real task dir holds task.json
            claims_rel = f"{task_rel}/claims/plan-demo.yaml"
            claims_path = os.path.join(root, claims_rel)
            valid_yaml = (
                "claims:\n"
                "  - claim: store bounds check prevents overflow on index 0 when buffer is empty\n"
                "    label: store-bounds\n"
                "    claim_kind: design_premise\n"
                "    criticality: routine\n"
                "    irreversible_downstream: false\n"
                "    downstream_agent: implement\n"
                "    evidence:\n"
                "      - store.py:12\n"
            )
            with open(os.path.join(root, "store.py"), "w", encoding="utf-8") as fh:
                fh.write("# store\n" * 20)
            with open(claims_path, "w", encoding="utf-8") as fh:
                fh.write(valid_yaml)
            events_ndjson = os.path.join(root, ".laiath", "telemetry", "events.ndjson")

            # Session 1: unintercepted dispatcher call (`hook_gap combo_unproved` + `child_launched`) + claim file write
            sid1 = "sess-reg-ok"
            L.append(root, sid1, "hook_gap", owner=f"{sid1}:plan-a1",
                     data={"kind": "combo_unproved", "combo": "subagent:Agent"}, at=10)
            L.append(root, sid1, "child_launched", owner=f"{sid1}:plan-a1",
                     data={"child": "disp-1", "child_type": "claim-audit-dispatcher"}, at=11)
            tp1 = _write_jsonl(os.path.join(root, "agent-plan-a1.jsonl"), [
                {"type": "user", "message": {"role": "user", "content": "write plan"}},
                {"type": "assistant", "message": {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "w1", "name": "Write",
                     "input": {"file_path": claims_rel, "content": valid_yaml}},
                ]}},
            ])
            env = {"CLAUDE_PROJECT_DIR": root}
            with mock.patch.dict(os.environ, env, clear=False):
                os.environ.pop("LAIATH_HOOK_ERROR_LOG", None)
                rc1, parsed1 = _run_hook(mod, {
                    "hook_event_name": "SubagentStop",
                    "session_id": sid1,
                    "agent_id": "plan-a1",
                    "agent_type": "plan",
                    "cwd": root,
                    "agent_transcript_path": tp1,
                })
                self.assertEqual(rc1, 0)
                self.assertIsNotNone(parsed1)
                self.assertEqual(parsed1["decision"], "block")
                self.assertIn("claims-registered", parsed1["reason"])
                deny_lines_1 = []
                if os.path.exists(events_ndjson):
                    with open(events_ndjson, encoding="utf-8") as fh:
                        deny_lines_1 = [json.loads(l) for l in fh if '"hook.deny"' in l]
                self.assertEqual(len(deny_lines_1), 1, "F11: verdict=='register' logs hook.deny (block)")
                self.assertEqual((deny_lines_1[0]["hook"], deny_lines_1[0]["kind"]), ("claim-author-register-gate", "block"))
                self.assertFalse(os.path.exists(os.path.join(root, ".laiath", "hook-errors.jsonl")))

                # Session 2: author stops with zero claims -> verdict == 'block' MUST log hook.deny
                sid2 = "sess-reg-block"
                tp2 = _write_jsonl(os.path.join(root, "agent-plan-a2.jsonl"), [
                    {"type": "user", "message": {"role": "user", "content": "write plan"}},
                    {"type": "assistant", "message": {"role": "assistant", "content": [
                        {"type": "text", "text": "done without claims"},
                    ]}},
                ])
                rc2, parsed2 = _run_hook(mod, {
                    "hook_event_name": "SubagentStop",
                    "session_id": sid2,
                    "agent_id": "plan-a2",
                    "agent_type": "plan",
                    "cwd": root,
                    "agent_transcript_path": tp2,
                })
                self.assertEqual(rc2, 0)
                self.assertIsNotNone(parsed2)
                self.assertEqual(parsed2["decision"], "block")
                self.assertTrue(os.path.exists(events_ndjson), "verdict=='block' must log hook.deny")
                with open(events_ndjson, encoding="utf-8") as fh:
                    deny_lines_2 = [l for l in fh if '"hook.deny"' in l]
                self.assertEqual(len(deny_lines_2), 2)

    def test_claim_doc_cards_align_on_handback_and_task_root_claims_yaml(self):
        for rel, needle in (
            (".claude/agents/claim-reviewer.md", "SubagentHandback"),
            (".claude/agents/claim-audit-dispatcher.md", "repo-relative forward-slash paths"),
            ("docs/harness/claim-entry-example.md", "Partial objects carrying only changed fields are rejected"),
        ):
            with open(os.path.join(REPO_ROOT, rel), encoding="utf-8") as fh:
                self.assertIn(needle, fh.read())

    def test_written_claims_paths_discovers_claims_subdir_files_and_ignores_non_yaml_or_top_level(self):
        mod = load_hook("claim-author-register-gate.py")
        t_lines = [
            json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [
                {"type": "tool_use", "name": "Write", "input": {"file_path": ".laiath/tasks/t1/claims/kernel-design-impl-wp1.yaml", "content": "claims:\n"}},
                {"type": "tool_use", "name": "Edit", "input": {"file_path": ".laiath/tasks/t1/claims/kernel-design-impl-wp2.yaml"}},
                {"type": "tool_use", "name": "Write", "input": {"file_path": ".laiath/tasks/t1/claims/notes.json", "content": "{}"}},
                {"type": "tool_use", "name": "Write", "input": {"file_path": ".laiath/tasks/t1/other-file.yaml", "content": "claims:\n"}},
                {"type": "tool_use", "name": "Bash", "input": {"command": "cat <<'EOF' > .laiath/tasks/t1/claims/profiling-wp1.yaml\nclaims:\nEOF"}},
            ]}}),
        ]
        got = mod._written_claims_paths("\n".join(t_lines))
        self.assertEqual(got, [
            ".laiath/tasks/t1/claims/kernel-design-impl-wp1.yaml",
            ".laiath/tasks/t1/claims/kernel-design-impl-wp2.yaml",
            ".laiath/tasks/t1/claims/profiling-wp1.yaml",
        ])

    def test_register_gate_discovers_subdir_claim_file_stamps_claim_id_with_no_id_map(self):
        mod = load_hook("claim-author-register-gate.py")
        with tempfile.TemporaryDirectory() as root:
            task_rel = ".laiath/tasks/11-18-subdir"
            claims_dir = os.path.join(root, task_rel, "claims")
            os.makedirs(claims_dir, exist_ok=True)
            open(os.path.join(root, task_rel, "task.json"), "w", encoding="utf-8").close()  # a real task dir holds task.json
            with open(os.path.join(root, "store.py"), "w", encoding="utf-8") as fh:
                fh.write("# store\n" * 20)
            # Pre-existing per-batch file from another author must be preserved (never clobbered)
            prior_yaml = (
                "claims:\n"
                "  - claim: prior claim\n"
                "    label: prior-author-label\n"
                "    claim_id: c1\n"
                "    claim_kind: design_premise\n"
                "    criticality: routine\n"
                "    irreversible_downstream: false\n"
                "    downstream_agent: implement\n"
                "    evidence:\n"
                "      - store.py:1\n"
            )
            prior_path = os.path.join(claims_dir, "plan-prior.yaml")
            with open(prior_path, "w", encoding="utf-8") as fh:
                fh.write(prior_yaml)
            sid = "sess-subdir"
            L.append(root, sid, "declared", "c1", f"{sid}:plan-0", {
                "label": "prior-author-label", "text": "prior claim", "claim_kind": "design_premise",
                "critical": False, "irrev": False, "downstream": "implement",
                "evidence": ["store.py:1"], "evidence_hash": {"store.py:1": "a" * 64},
            }, at=10.0)
            L.append(root, sid, "hook_gap", owner=f"{sid}:chk-1",
                     data={"kind": "combo_unproved", "combo": "subagent:Agent"}, at=11.0)
            L.append(root, sid, "child_launched", owner=f"{sid}:chk-1",
                     data={"child": "disp-1", "child_type": "claim-audit-dispatcher"}, at=12.0)

            sub_yaml_rel = f"{task_rel}/claims/check-wp1.yaml"
            sub_yaml_abs = os.path.join(root, sub_yaml_rel)
            yaml_body = (
                "claims:\n"
                "  - claim: store bounds check prevents overflow on index 0\n"
                "    label: kdi-bounds\n"
                "    claim_kind: design_premise\n"
                "    criticality: routine\n"
                "    irreversible_downstream: false\n"
                "    downstream_agent: implement\n"
                "    evidence:\n"
                "      - store.py:2\n"
            )
            with open(sub_yaml_abs, "w", encoding="utf-8") as fh:
                fh.write(yaml_body)
            tp = _write_jsonl(os.path.join(root, "agent-chk-1.jsonl"), [
                {"type": "assistant", "message": {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "w1", "name": "Write",
                     "input": {"file_path": sub_yaml_rel, "content": yaml_body}},
                ]}},
            ])
            with mock.patch.dict(os.environ, {"CLAUDE_PROJECT_DIR": root}, clear=False):
                rc, parsed = _run_hook(mod, {
                    "hook_event_name": "SubagentStop",
                    "session_id": sid,
                    "agent_id": "chk-1",
                    "agent_type": "check",
                    "cwd": root,
                    "agent_transcript_path": tp,
                })
                self.assertEqual(rc, 0)
                self.assertEqual(parsed["decision"], "block")
                self.assertIn("claims-registered", parsed["reason"])
                with open(sub_yaml_abs, encoding="utf-8") as fh:
                    self.assertIn("claim_id: c2", fh.read())
                with open(prior_path, encoding="utf-8") as fh:
                    self.assertEqual(fh.read(), prior_yaml)
                declared = [(r["claim_id"], r["owner"], r["data"]["label"]) for r in L.read_rows(root, sid)[0] if r.get("kind") == "declared"]
                self.assertEqual(declared, [("c1", f"{sid}:plan-0", "prior-author-label"), ("c2", f"{sid}:chk-1", "kdi-bounds")])
                self.assertEqual([f for f in os.listdir(os.path.join(root, task_rel)) if f.endswith(".json") and f != "task.json"], [])
                # Re-running on already-stamped YAML skips matching ledger entry cleanly
                rc2, parsed2 = _run_hook(mod, {
                    "hook_event_name": "SubagentStop",
                    "session_id": sid,
                    "agent_id": "chk-1",
                    "agent_type": "check",
                    "cwd": root,
                    "agent_transcript_path": tp,
                })
                self.assertEqual(rc2, 0)
                self.assertIsNone(parsed2)

    def test_all_author_cards_carry_closed_enums_supersedes_and_isolated_claim_file_rules(self):
        author_cards = (
            "plan.md", "red-team.md", "check.md", "debug.md",
            "kernel-design-impl.md", "kernel-perf-optimization.md", "profiling.md",
            "scope.md", "research.md",
        )
        for name in author_cards:
            with open(os.path.join(REPO_ROOT, ".claude", "agents", name), encoding="utf-8") as fh:
                txt = fh.read()
            for tok in ("root_cause", "design_premise", "verification_result", "critical", "routine", "supersedes"):
                self.assertIn(tok, txt, (name, tok))
        for name in ("red-team.md", "check.md", "debug.md", "kernel-design-impl.md", "kernel-perf-optimization.md", "profiling.md", "scope.md", "research.md"):
            with open(os.path.join(REPO_ROOT, ".claude", "agents", name), encoding="utf-8") as fh:
                txt = fh.read()
            self.assertRegex(txt, r"\.laiath/tasks/<task>/claims/[a-z-]+-<slug>\.yaml", name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
