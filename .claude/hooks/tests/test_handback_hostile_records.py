#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
_handback.scan / report_text over a transcript with hostile records: one odd record (nested deeper than the JSON
parser allows, a `message` or `input` that is not an object, content that is not a list, a FIFO in place of the file) is
skipped, never an error of the whole transcript, so the SubagentHandback that follows it is still found, for EVERY caller
of the module (audit-loop-enforcer, subtask-autoclose by subprocess; implement-tests-gate, ralph-loop and the claim recorder
by the one call they make, checked on their source).

Run with:
    python3 .claude/hooks/tests/test_handback_hostile_records.py -v
    python3 .claude/hooks/tests/run_tests.py --file test_handback_hostile_records.py
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from _hookharness import HOOKS_DIR as HOOKS, REPO_ROOT  # noqa: E402
if HOOKS not in sys.path:
    sys.path.insert(0, HOOKS)
import _handback  # noqa: E402

REPORT = "# Report\n\n**Verdict:** FAIL\n"
HAND = {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "SubagentHandback", "input": {"message": REPORT}}]}}
HOSTILE = ["[" * 200000, '{"type":"assistant","message":5}', '{"type":"assistant","message":"text"}',
           '{"type":"assistant","message":{"content":[{"type":"tool_use","name":"SubagentHandback","input":5}]}}',
           '{"type":"assistant","message":{"content":[{"type":"tool_use","name":"SubagentHandback","input":["x"]}]}}',
           '{"type":"assistant","message":{"content":"a string"}}', '{"type":"assistant","message":{"content":[5,null,"x",[1]]}}',
           '[1,2]', 'null', '"x"', "not json", '\xff\x00']


def write(path, extra_after=(), hand=True):
    with open(path, "w", encoding="utf-8", errors="replace") as f:
        f.write(json.dumps({"type": "user", "message": {"content": "p"}}) + "\n")
        for line in HOSTILE:
            f.write(line + "\n")
        if hand:
            f.write(json.dumps(HAND) + "\n")
        for line in extra_after:
            f.write(line + "\n")


class TestShared(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.path = os.path.join(self._td.name, "t.jsonl")

    def test_a_hostile_record_never_hides_the_report_that_follows_it(self):
        write(self.path)
        self.assertEqual(_handback.scan(self.path), (REPORT, False))
        self.assertEqual(_handback.report_text({"agent_transcript_path": self.path, "last_assistant_message": "payload"}), REPORT)

    def test_a_real_headless_subagent_transcript_was_not_offered_the_tool(self):
        """fixtures/headless_reviewer_transcript.jsonl: the head (up to its api-request-shape) and the final end_turn record of
        a real `claude -p` claim-reviewer transcript, redacted."""
        fx = os.path.join(HERE, "fixtures", "headless_reviewer_transcript.jsonl")
        self.assertIs(_handback.offered(fx), False)
        self.assertEqual(_handback.last_text(fx), "<redacted final report>")

    def test_each_hostile_record_alone(self):
        for line in HOSTILE:
            with open(self.path, "w", encoding="utf-8", errors="replace") as f:
                f.write(line + "\n" + json.dumps(HAND) + "\n")
            self.assertEqual(_handback.scan(self.path)[0], REPORT, line[:40])

    def test_a_deny_result_after_hostile_records_is_found(self):
        deny = {"type": "user", "message": {"content": [{"type": "tool_result", "is_error": True,
                                                         "content": "HOOK-ERROR g NameError: x denied to be safe. Recovery: y"}]}}
        write(self.path, [json.dumps(deny)], hand=False)
        self.assertEqual(_handback.scan(self.path), (None, True))

    def test_no_handback_falls_back_to_the_payload_text_and_a_fifo_is_refused_at_once(self):
        write(self.path, hand=False)
        self.assertEqual(_handback.report_text({"agent_transcript_path": self.path, "last_assistant_message": "payload"}), "payload")
        fifo = os.path.join(self._td.name, "fifo")
        os.mkfifo(fifo)
        with self.assertRaises(OSError):
            _handback.scan(fifo)
        self.assertEqual(_handback.report_text({"agent_transcript_path": fifo, "last_assistant_message": "payload"}), "payload")

    def test_r2_b3_the_read_is_bounded_and_never_blocks_on_a_path_swapped_for_a_fifo(self):
        """`scan` did `check_regular` (no bound) and then a plain blocking `open` of the path: a path swapped for a
        FIFO between the two blocked until the harness killed the hook, a file past the bound was read whole, and a huge single
        line raised MemoryError that `report_text` (OSError only) did not catch. The read is now one non-blocking, fstat-checked,
        bounded `_safe_io.read_tail` that every caller shares (a transcript of any size is read from its tail, )."""
        write(self.path)
        self.assertEqual(_handback.scan(self.path), (REPORT, False))
        size = os.path.getsize(self.path)
        old, _handback.TRANSCRIPT_MAX_BYTES = _handback.TRANSCRIPT_MAX_BYTES, size - 1
        try:
            # one byte over the window: the tail is read ( a refusal made every caller fall back to the payload text), and the
            # report is the last record, so it is found; the cut first line is never parsed
            self.assertEqual(_handback.scan(self.path), (REPORT, False))
            self.assertEqual(_handback.report_text({"agent_transcript_path": self.path, "last_assistant_message": "payload"}), REPORT)
            _handback.TRANSCRIPT_MAX_BYTES = size
            self.assertEqual(_handback.scan(self.path), (REPORT, False))        # exactly the window: read whole
        finally:
            _handback.TRANSCRIPT_MAX_BYTES = old
        self.assertEqual(_handback.report_text({"agent_transcript_path": "a\0b", "last_assistant_message": "payload"}), "payload")
        fifo = os.path.join(self._td.name, "fifo")
        os.mkfifo(fifo)
        code = ("import sys; sys.path.insert(0, %r); import _handback as H\n"
                "H.IO.check_regular = lambda *a, **k: None          # the path became a FIFO after the pre-check\n"
                "try:\n    H.scan(%r)\nexcept OSError:\n    print('refused')\n") % (HOOKS, fifo)
        r = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True, timeout=20)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "refused"), r.stderr)

    def test_trivial_post_handback_reply_keeps_report(self):
        long_report = (
            "# Report\n\nDetailed verification across modules.\n"
            "```json\n"
            '{"claims": ["c1"], "claim-dispositions": [], "status": {"state": "done", "artifact": "a.md"}}\n'
            "```\n"
        )
        hb_rec = {"type": "assistant", "message": {
            "id": "m1", "stop_reason": "tool_use",
            "content": [{"type": "tool_use", "name": "SubagentHandback", "input": {"message": long_report}}],
        }}
        trivial_rec = {"type": "assistant", "message": {
            "id": "m2", "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "Done."}],
        }}
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(json.dumps(hb_rec) + "\n" + json.dumps(trivial_rec) + "\n")
        self.assertEqual(
            _handback.report_text({"agent_transcript_path": self.path, "last_assistant_message": "Done."}),
            long_report,
        )

        # A shorter reply with a non-json fenced block also keeps the handback report.
        non_json_fence = {"type": "assistant", "message": {
            "id": "m3", "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "```bash\necho ok\n```"}],
        }}
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(json.dumps(hb_rec) + "\n" + json.dumps(non_json_fence) + "\n")
        self.assertEqual(
            _handback.report_text({"agent_transcript_path": self.path, "last_assistant_message": ""}),
            long_report,
        )

        # A shorter post-handback reply that holds the final fenced json block IS preferred.
        json_reply = '```json\n{"claims": ["c2"]}\n```'
        json_rec = {"type": "assistant", "message": {
            "id": "m4", "stop_reason": "end_turn",
            "content": [{"type": "text", "text": json_reply}],
        }}
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(json.dumps(hb_rec) + "\n" + json.dumps(json_rec) + "\n")
        self.assertEqual(
            _handback.report_text({"agent_transcript_path": self.path, "last_assistant_message": ""}),
            json_reply,
        )

        # A post-handback reply at least as long as the handback IS preferred even without a fenced json block.
        longer_reply = "x" * len(long_report)
        longer_rec = {"type": "assistant", "message": {
            "id": "m5", "stop_reason": "end_turn",
            "content": [{"type": "text", "text": longer_reply}],
        }}
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(json.dumps(hb_rec) + "\n" + json.dumps(longer_rec) + "\n")
        self.assertEqual(
            _handback.report_text({"agent_transcript_path": self.path, "last_assistant_message": ""}),
            longer_reply,
        )

    def test_combine_handback_no_duplicate_claim_blocks(self):
        sibling = "### Claim ID: c1\n### Verdict\nCONFIRM\n\nCLAIM-BLOCKS: .laiath/.claim-ledger/blocks/s1"
        handback = "Summary only.\n\nCLAIM-BLOCKS: .laiath/.claim-ledger/blocks/s1"
        combined = _handback._combine_handback(handback, sibling, "")
        self.assertIn("### Claim ID: c1", combined)
        self.assertIn("Summary only.", combined)
        cb_lines = [ln for ln in combined.splitlines() if ln.startswith("CLAIM-BLOCKS:")]
        self.assertEqual(len(cb_lines), 1, combined)

        pre_enforce = "### Claim ID: c2\n### Verdict\nCONFIRM\n\nCLAIM-BLOCKS: .laiath/.claim-ledger/blocks/s1"
        handback2 = "Summary 2.\n\nCLAIM-BLOCKS: .laiath/.claim-ledger/blocks/s2"
        combined2 = _handback._combine_handback(handback2, "", pre_enforce)
        self.assertIn("### Claim ID: c2", combined2)
        self.assertIn("Summary 2.", combined2)
        cb_lines2 = [ln for ln in combined2.splitlines() if ln.startswith("CLAIM-BLOCKS:")]
        self.assertEqual(cb_lines2, ["CLAIM-BLOCKS: .laiath/.claim-ledger/blocks/s2"], combined2)

        # Through final_report on a split sibling+handback transcript:
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"type": "assistant", "message": {"id": "ms", "content": [{"type": "text", "text": sibling}]}}) + "\n")
            f.write(json.dumps({"type": "assistant", "message": {"id": "ms", "content": [{"type": "tool_use", "name": "SubagentHandback", "input": {"message": handback}}]}}) + "\n")
        rep, pending = _handback.final_report({"agent_transcript_path": self.path, "last_assistant_message": ""})
        self.assertFalse(pending)
        self.assertEqual(sum(1 for ln in rep.splitlines() if ln.startswith("CLAIM-BLOCKS:")), 1, rep)


class TestCallers(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name

    def test_audit_loop_enforcer_still_reads_the_report_past_a_hostile_record(self):
        os.mkdir(os.path.join(self.root, ".git"))
        os.mkdir(os.path.join(self.root, ".laiath"))
        with open(os.path.join(self.root, ".laiath", ".current-task"), "w") as f:
            f.write(".laiath/tasks/dummy")
        tp = os.path.join(self.root, "tr.jsonl")
        write(tp)
        payload = {"hook_event_name": "SubagentStop", "agent_type": "task-done-audit", "last_assistant_message": "",
                   "cwd": self.root, "agent_transcript_path": tp}
        env = {k: v for k, v in os.environ.items() if k != "SKIP_AUDIT_LOOP"}
        r = subprocess.run([sys.executable, os.path.join(HOOKS, "audit-loop-enforcer.py")], input=json.dumps(payload),
                           capture_output=True, text=True, encoding="utf-8", env=env, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ITERATE", r.stdout)

    def test_the_other_callers_read_a_transcript_only_through_the_shared_module(self):
        """implement-tests-gate, ralph-loop and the claim recorder have no private reader of the SubagentHandback record: the
        one call each makes is `_handback.report_text` (the claim recorder: `_handback.final_report`, which reads through the same
        `scan`, ), so the hostile-record tests above cover them."""
        for name in ("implement-tests-gate.py", "ralph-loop.py", "claim-verdict-recorder.py", "audit-loop-enforcer.py",
                     "subtask-autoclose.py"):
            with open(os.path.join(HOOKS, name), encoding="utf-8") as f:
                src = f.read()
            self.assertNotIn("SubagentHandback", src.replace('"SubagentHandback"', "", 0).split("_handback")[0] + "", name)
            calls = {n.func.attr for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                     and isinstance(n.func.value, ast.Name) and n.func.value.id == "_handback"}
            self.assertTrue(calls and calls <= {"report_text", "final_report", "scan"}, (name, calls))
            literals = [n.value for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Constant) and n.value == "SubagentHandback"]
            self.assertEqual(literals, [], name)


if __name__ == "__main__":
    unittest.main()
