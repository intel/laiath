#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Subprocess tests: two aids of the decision command `.laiath/scripts/decide.py`.

  ReadHint     the first `record` of a session that carries no `--read` says which value the receipt needs (`--read v<N>`, N the
               number on the conduct-version line) and tells the caller to read the conduct text and the stage file first; the
               record is still written, a later record of the session and a record that carries `--read` print no hint.
  ListColumns  `list` shows, besides id, tier, chosen option and subject, whether the decision was escalated to the user, its
               pipeline record id and its lineage id; the subject is cut at 40 characters unless `--long` is given.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_decide_cli_hints.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import HOOKS_DIR, REPO_ROOT  # noqa: E402

DECIDE_CLI = os.path.join(REPO_ROOT, ".laiath", "scripts", "decide.py")


class CliBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = os.path.join(self.tmp.name, ".option-pipeline")
        os.makedirs(self.root, exist_ok=True)
        self.sid = "sess-decide-hints"

    def run_cli(self, *args):
        cmd = [sys.executable, DECIDE_CLI, "--root", self.root, "--hooks-dir", HOOKS_DIR] + list(args)
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60)
        return p.returncode, p.stdout, p.stderr

    def conduct_version(self):
        with open(os.path.join(HOOKS_DIR, "_option_pipeline_conduct.json"), encoding="utf-8") as fh:
            return json.load(fh)["conduct_version"]


class ReadHint(CliBase):
    def record(self, did, *extra):
        return self.run_cli("record", "--id", did, "--subject", "Testing the read hint for %s" % did,
                            "--alt", "a:Option A:R0", "--alt", "b:Option B:R0", "--chosen", "a", "--tier", "T0",
                            "--reason", "Just a test", "--revisit-trigger", "a caller outside the module fails to build",
                            "--session", self.sid, *extra)

    def ledger_ids(self):
        path = os.path.join(self.root, "ledger.jsonl")
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as fh:
            return [json.loads(x)["decision"]["id"] for x in fh if x.strip()]

    def test_the_first_record_without_read_prints_the_required_value_and_says_to_read_the_conduct_text(self):
        rc, _out, err = self.record("d-hint-one")
        self.assertEqual(rc, 0, err)
        self.assertIn("--read v%d" % self.conduct_version(), err)
        self.assertIn("Read the conduct text", err)
        self.assertIn("stage file", err)

    def test_the_record_is_still_written_when_the_hint_is_printed(self):
        self.record("d-hint-one")
        self.assertEqual(self.ledger_ids(), ["d-hint-one"])

    def test_a_second_record_of_the_session_prints_no_hint(self):
        self.record("d-hint-one")
        rc, _out, err = self.record("d-hint-two")
        self.assertEqual(rc, 0, err)
        self.assertNotIn("--read v", err)

    def test_a_record_that_carries_read_prints_no_hint(self):
        rc, _out, err = self.record("d-hint-one", "--read", "v%d" % self.conduct_version())
        self.assertEqual(rc, 0, err)
        self.assertNotIn("Read the conduct text", err)

    def test_another_session_gets_its_own_hint(self):
        self.record("d-hint-one")
        self.sid = "sess-decide-hints-b"
        rc, _out, err = self.record("d-hint-two")
        self.assertEqual(rc, 0, err)
        self.assertIn("--read v%d" % self.conduct_version(), err)


class ListColumns(CliBase):
    LONG = "Which retry limit the cache fill uses when the upstream store is slow"

    def write_rows(self):
        rows = [
            {"v": 1, "lineage": "ld-aaaa1111", "decision": {"id": "d-plain", "subject": self.LONG, "chosen": "a",
                                                           "tier": {"level": "T0"}}},
            {"v": 1, "lineage": "lq-bbbb2222", "decision": {"id": "d-asked", "subject": "Which token to use", "chosen": "ask-user",
                                                           "tier": {"level": "T1"}, "escalated_to_user": True,
                                                           "pipeline_ref": "pr-cache-7", "lineage_id": "lq-bbbb2222"}},
        ]
        with open(os.path.join(self.root, "ledger.jsonl"), "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

    def line(self, out, did):
        return [x for x in out.splitlines() if x.startswith(did)][0]

    def test_the_header_names_the_new_columns(self):
        self.write_rows()
        rc, out, err = self.run_cli("list")
        self.assertEqual(rc, 0, err)
        header = out.splitlines()[0]
        for col in ("ESC", "PIPELINE", "LINEAGE"):
            self.assertIn(col, header)

    def test_an_escalated_decision_shows_yes_its_pipeline_ref_and_lineage(self):
        self.write_rows()
        _rc, out, _err = self.run_cli("list")
        ln = self.line(out, "d-asked")
        self.assertIn("yes", ln)
        self.assertIn("pr-cache-7", ln)
        self.assertIn("lq-bbbb2222", ln)

    def test_a_plain_decision_shows_no_pipeline_ref_and_the_lineage_of_its_row(self):
        self.write_rows()
        _rc, out, _err = self.run_cli("list")
        ln = self.line(out, "d-plain")
        self.assertNotIn("yes", ln)
        self.assertNotIn("pr-", ln)
        self.assertIn("ld-aaaa1111", ln)

    def test_the_subject_is_cut_without_long_and_whole_with_it(self):
        self.write_rows()
        _rc, short, _err = self.run_cli("list")
        self.assertNotIn(self.LONG, short)
        rc, full, err = self.run_cli("list", "--long")
        self.assertEqual(rc, 0, err)
        self.assertIn(self.LONG, full)

    def test_the_old_columns_are_kept(self):
        self.write_rows()
        _rc, out, _err = self.run_cli("list")
        header = out.splitlines()[0]
        for col in ("ID", "TIER", "CHOSEN", "SUBJECT"):
            self.assertIn(col, header)
        self.assertIn("ask-user", self.line(out, "d-asked"))


class RecordHelpHints(CliBase):
    def test_no_pipeline_reason_help_states_escalate_only(self):
        rc, out, err = self.run_cli("record", "--help")
        self.assertEqual(rc, 0, err)
        flat = " ".join(out.split())
        self.assertIn("--no-pipeline-reason", flat)
        self.assertIn("--escalate only", flat)
        self.assertIn("non-escalation T0 omits pipeline flags", flat)
        self.assertIn("T1/T2 requires --pipeline-ref", flat)


if __name__ == "__main__":
    unittest.main()
