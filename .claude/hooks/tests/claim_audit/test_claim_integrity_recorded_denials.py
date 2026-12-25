#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Regression from the recorded calls the integrity guard once denied although none of them writes a protected name (ordinary analysis commands:
a listing of the ledger directory, python read from a heredoc, mkdir and cat under a scratch directory, a sed on a pipe). The guard decision must
allow every one of them, and three explicit writes to the ledger directory must stay denied (positive control: the check is not an allow-all).

Corpus: `tests/fixtures/claim_audit/guard_replay/recorded-denied-calls.json` (24 recorded calls: 23 Bash commands and one Read whose file text quotes the
error; Read is outside the tools this guard decides). The raw run logs were not kept beside the corpus: the corpus is the command text as
recorded.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_integrity_recorded_denials.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_integrity as I  # noqa: E402

CORPUS = os.path.join(TESTS_DIR, "fixtures", "claim_audit", "guard_replay", "recorded-denied-calls.json")


def load():
    with open(CORPUS, encoding="utf-8") as f:
        return json.load(f)


class RecordedDenials(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))

    def verdict(self, call):
        payload = {"session_id": "replay", "cwd": self.root, "tool_name": call["tool"], "tool_input": call["input"], "hook_event_name": "PreToolUse"}
        if I.classify(payload) is None:
            return {"kind": "out-of-scope"}
        return I.static_verdict(payload, self.root, {}, None)

    def test_the_corpus_holds_the_24_recorded_calls(self):
        calls = load()["denied_calls"]
        self.assertEqual(len(calls), 24)
        self.assertEqual(sorted({c["tool"] for c in calls}), ["Bash", "Read"])
        self.assertEqual(sum(c["tool"] == "Bash" for c in calls), 23)

    def test_every_recorded_denied_call_is_allowed_now(self):
        for i, call in enumerate(load()["denied_calls"]):
            kind = self.verdict(call)["kind"]
            self.assertIn(kind, ("none", "out-of-scope"), f"call {i} is still denied or recorded as a hit: {call['input']}")

    def test_the_three_control_writes_stay_denied(self):
        for call in load()["control_writes"]:
            self.assertEqual(self.verdict(call)["kind"], "marker", call["input"])

    def test_a_read_of_the_same_protected_path_is_allowed(self):
        for cmd in ("ls .laiath/.claim-ledger", "cat .laiath/.claim-ledger/abc.jsonl", "grep -c x .laiath/.claim-ledger/abc.jsonl"):
            self.assertEqual(self.verdict({"tool": "Bash", "input": {"command": cmd}})["kind"], "none", cmd)


if __name__ == "__main__":
    unittest.main()
