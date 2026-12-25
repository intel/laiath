#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`_handback.delivery`: one delivered-state function. Corpus replay (a1c30e-shaped transcripts, hand-written), strict vs Stop-side
reading, errored results, and parity of the Stop-side callers (`_subagent_live._handback_delivered`, `stop-gate._handback_delivered`)
with `delivery(strict=False)` over each corpus record (strict flag aside: the PreToolUse gate reads strict=True, where an unpaired
other call is `inflight`, not delivered).
Run with: python3 .claude/hooks/tests/run_tests.py --file test_handback_delivery.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _handback  # noqa: E402
import _subagent_live  # noqa: E402


def call(cid, msg="report"):
    return {"type": "assistant", "message": {"id": "m-" + cid, "role": "assistant", "content": [
        {"type": "tool_use", "id": cid, "name": "SubagentHandback", "input": {"message": msg}}]}}


def result(cid, err=False, text="accepted"):
    b = {"type": "tool_result", "tool_use_id": cid, "content": text}
    if err:
        b["is_error"] = True
    return {"type": "user", "message": {"role": "user", "content": [b]}}


def load_ops():
    # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
    spec = importlib.util.spec_from_file_location("ops_handback", os.path.join(HOOKS_DIR, "stop-gate.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# name -> (records, strict state with skip_id=None, strict=False state)
CORPUS = {
    "empty": ([], "none", "none"),
    "pending_only": ([call("hb1")], "inflight", "delivered"),               # a1c30e: tool_use with no result flushed yet
    "accepted": ([call("hb1"), result("hb1")], "delivered", "delivered"),
    "deny_error": ([call("hb1"), result("hb1", True, "claim-handback-gate: denied (x) y")], "none", "none"),
    "other_error": ([call("hb1"), result("hb1", True, "tool crashed")], "none", "none"),
    "accepted_then_pending": ([call("hb0"), result("hb0"), call("hb1")], "delivered", "delivered"),
    "errored_then_pending": ([call("hb0"), result("hb0", True, "boom"), call("hb1")], "inflight", "delivered"),
}


class T(unittest.TestCase):
    def write(self, recs, truncate_tail=False):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        p = os.path.join(td.name, "agent-x.jsonl")
        with open(p, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
            if truncate_tail:
                f.write('{"type": "user", "message": {"role": "us')       # a half-flushed last record
        return p

    def test_corpus_states(self):
        for name, (recs, strict, loose) in CORPUS.items():
            p = self.write(recs)
            self.assertEqual(_handback.delivery(p, strict=True)["state"], strict, name)
            self.assertEqual(_handback.delivery(p, strict=False)["state"], loose, name)

    def test_a1c30e_truncated_and_pending_own_call_allows(self):
        p = self.write([call("hb1")], truncate_tail=True)
        self.assertEqual(_handback.delivery(p, "hb1", strict=True)["state"], "inflight")     # own pending call: not delivered
        self.assertEqual(_handback.delivery(p, strict=True)["state"], "inflight")            # unflushed result (R-a): fail-open direction
        self.assertEqual(_handback.delivery(p, strict=False)["state"], "delivered")          # Stop side counts it

    def test_prior_accepted_with_own_pending_is_delivered(self):
        p = self.write([call("hb0"), result("hb0"), call("hb1")])
        d = _handback.delivery(p, "hb1", strict=True)
        self.assertEqual((d["state"], d["id"], d["msg"]), ("delivered", "hb0", "report"))

    def test_scan_wrapper_unchanged(self):
        p = self.write([call("hb1", "m1"), result("hb1", True, "claim-handback-gate: denied (x) y")])
        self.assertEqual(_handback.scan(p), (None, False))
        p = self.write([call("hb1", "m1")])
        self.assertEqual(_handback.scan(p)[0], "m1")

    def test_stop_side_callers_agree_over_corpus(self):
        ops = load_ops()
        for name, (recs, _strict, loose) in CORPUS.items():
            p = self.write(recs)
            want = loose == "delivered"
            self.assertEqual(_subagent_live._handback_delivered(p), want, name)
            self.assertEqual(ops._handback_delivered(p), want, name)

    def test_positive_control_mutated_corpus_differs(self):
        """Non-vacuous: dropping the error flag of `other_error` flips the verdict, so the corpus can fail."""
        recs = [call("hb1"), result("hb1", False, "tool crashed")]
        self.assertEqual(_handback.delivery(self.write(recs), strict=True)["state"], "delivered")
        self.assertNotEqual(CORPUS["other_error"][1], "delivered")

    def test_resume_resets_delivery(self):
        """Hand-back, resume message, second hand-back is allowed; without a resume the second is still spent."""
        resume = {"type": "user", "message": {"role": "user", "content": "The coordinator sent a message while you were working:\nSUBTASK: t2 more work"}}
        nudge = {"type": "user", "message": {"role": "user", "content": "[handback-send-enforce] Your report has not been delivered."}}
        hook = {"type": "user", "message": {"role": "user", "content": "Stop hook feedback:\nclaim-author-hold: blocked"}}
        base = [call("hb1"), result("hb1")]
        self.assertEqual(_handback.delivery(self.write(base + [call("hb2")]), "hb2", strict=True)["state"], "delivered")      # no resume: spent
        self.assertEqual(_handback.delivery(self.write(base + [nudge, hook, call("hb2")]), "hb2", strict=True)["state"], "delivered")  # hook feedback is no resume
        recs = base + [resume, call("hb2")]
        self.assertEqual(_handback.delivery(self.write(recs), "hb2", strict=True)["state"], "inflight")                       # resumed: allowed
        self.assertEqual(_handback.delivery(self.write(recs + [result("hb2")]), strict=True)["state"], "delivered")           # then spent again
        self.assertEqual(_handback.delivery(self.write(base + [resume]), strict=True)["state"], "none")
        blocks = {"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": "Another Claude session sent a message while you were working: x"}]}}
        self.assertEqual(_handback.delivery(self.write(base + [blocks, call("hb2")]), "hb2", strict=True)["state"], "inflight")

    def test_unreadable_raises_oserror(self):
        with self.assertRaises(OSError):
            _handback.delivery("/nonexistent/agent-x.jsonl")


if __name__ == "__main__":
    unittest.main()
