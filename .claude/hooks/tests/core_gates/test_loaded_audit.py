#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for subagent-loaded-audit.py: warn-only audit of the `Loaded:` line against the required reads.

    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_loaded_audit.py

Each warning case has a positive control: the same dispatch with a report that satisfies the audit stays silent.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from _hookharness import HOOKS_DIR  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "subagent-loaded-audit.py")
NORM = "docs/architecture/rule-a.md"
GUIDE = "docs/guides/how-to.md"
INDEX = (f"- path: {NORM}\n  class: normative\n  agent: [implement]\n\n"
         f"- path: {GUIDE}\n  class: guide\n")
PROMPT = ("Do the work.\n\n## Required reads (advisory)\n"
          f"- {NORM} | normative | 100 | read | 2026-01-01\n"
          f"- {GUIDE} | ranked | 100 | read | -\n")


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        os.makedirs(os.path.join(self.root, "docs"))
        os.makedirs(os.path.join(self.root, "telemetry_local"))
        with open(os.path.join(self.root, "docs", "_doc-index.yaml"), "w", encoding="utf-8") as f:
            f.write(INDEX)

    def tearDown(self):
        self.tmp.cleanup()

    def stop(self, prompt, report, reads=(NORM, GUIDE), transcript=True):
        """Run the hook; `reads` are paths the transcript holds a Read tool call on (default: both docs)."""
        tp = os.path.join(self.root, "tr.jsonl")
        with open(tp, "w", encoding="utf-8") as f:
            f.write(json.dumps({"type": "user", "message": {"content": prompt}}) + "\n")
            for i, path in enumerate(reads):
                f.write(json.dumps({"type": "assistant", "message": {"content": [
                    {"type": "tool_use", "id": f"t{i}", "name": "Read",
                     "input": {"file_path": os.path.join(self.root, path)}}]}}) + "\n")
        payload = {"agent_type": "implement", "agent_id": "a1", "agent_transcript_path": tp if transcript else None,
                   "last_assistant_message": report}
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.root)
        r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(payload), text=True,
                           capture_output=True, env=env, timeout=30)
        self.assertEqual(r.returncode, 0)
        return r

    def rows(self):
        path = os.path.join(self.root, "telemetry_local", "events.ndjson")
        if not os.path.isfile(path):
            return []
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]


class TestAudit(Base):
    def test_clean_report_is_silent(self):
        r = self.stop(PROMPT, f"Done.\nLoaded: {NORM}, {GUIDE}\n")
        self.assertEqual(r.stdout.strip(), "")
        self.assertEqual(self.rows(), [])

    def test_missing_loaded_warns_with_row(self):
        r = self.stop(PROMPT, "Done. Nothing else.")
        self.assertIn("no `Loaded:` line", json.loads(r.stdout)["systemMessage"])
        row = self.rows()[0]
        # HOOK-CHANGE-TRIAGE 2026-12-22 verdict: HOOK-WRONG; evidence: a report with no `Loaded:` line produced about 40 WARN rows in one session; it is an INFO row now, WARN is for a named normative doc that was not loaded.
        self.assertEqual((row["event_name"], row["level"], row["action"]), ("doc.load", "INFO", "warn"))
        self.assertTrue(row["missing_loaded"])
        self.assertNotIn("decision", json.loads(r.stdout))

    def test_missing_loaded_control_with_line_is_silent(self):
        self.assertEqual(self.stop(PROMPT, f"Done.\nLoaded: {NORM} and {GUIDE}").stdout.strip(), "")

    # HOOK-CHANGE-TRIAGE 2026-12-22 verdict: HOOK-WRONG; evidence: the audit matched only the free-text `Loaded:` line, so a doc with a real Read but no naming was a false WARN; reads=() / reads=(NORM,) below make the tool-call evidence explicit.
    def test_normative_not_named_warns_guide_not_named_does_not(self):
        r = self.stop(PROMPT, f"Done.\nLoaded: {GUIDE}\n", reads=())
        self.assertIn(NORM, json.loads(r.stdout)["systemMessage"])
        self.assertEqual(self.rows()[0]["missed_normative"], [NORM])
        self.assertEqual(self.rows()[0]["level"], "WARN")   # a missed normative doc is the WARN row
        # control: naming only the normative read (guide omitted) passes
        self.assertEqual(self.stop(PROMPT, f"Done.\nLoaded: {NORM}\n", reads=(NORM,)).stdout.strip(), "")

    def test_read_without_loaded_naming_is_not_a_warning(self):
        # positive control of the false-WARN fix: a real Read counts although `Loaded:` does not name it
        self.assertEqual(self.stop(PROMPT, f"Done.\nLoaded: {GUIDE}\n", reads=(NORM,)).stdout.strip(), "")
        self.assertEqual(self.rows(), [])

    def test_loaded_without_read_is_claimed_only_info(self):
        r = self.stop(PROMPT, f"Done.\nLoaded: {NORM}, {GUIDE}\n", reads=(GUIDE,))
        self.assertEqual(r.stdout.strip(), "")   # INFO row, no notice
        row = self.rows()[0]
        self.assertEqual((row["level"], row["claimed_only"], row["missed_normative"]), ("INFO", [NORM], []))

    def test_neither_read_nor_named_still_warns(self):
        r = self.stop(PROMPT, f"Done.\nLoaded: {GUIDE}\n", reads=(GUIDE,))
        self.assertIn(NORM, json.loads(r.stdout)["systemMessage"])
        row = self.rows()[0]
        self.assertEqual((row["level"], row["missed_normative"], row["claimed_only"]), ("WARN", [NORM], []))

    def test_no_transcript_path_fails_open(self):
        self.assertEqual(self.stop(PROMPT, f"Done.\nLoaded: {NORM}", transcript=False).stdout.strip(), "")
        self.assertEqual(self.rows(), [])

    def test_harness_gap_line_is_surfaced_without_a_row(self):
        r = self.stop(PROMPT, f"Done.\nLoaded: {NORM}\nHARNESS-GAP: the brief names a missing script\n")
        msg = json.loads(r.stdout)["systemMessage"]
        self.assertIn("HARNESS-GAP: the brief names a missing script", msg)
        self.assertIn("gap_record.py add", msg)
        self.assertEqual(self.rows(), [])

    def test_no_required_reads_is_silent_even_without_loaded(self):
        self.assertEqual(self.stop("Do the work.", "Done.").stdout.strip(), "")

    def test_row_regex_matches_resolver_rows_only(self):
        sys.path.insert(0, HOOKS_DIR)
        import importlib.util
        spec = importlib.util.spec_from_file_location("sla", HOOK)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        pos = f"- {NORM} | normative | 100 | read | 2026-01-01\n- {GUIDE} | ranked | 5 | inline | -\n- docs/x | dir | directory | read | -\n"
        self.assertEqual([m.group(1) for m in mod.ROW_RE.finditer(pos)], [NORM, GUIDE, "docs/x"])
        # control: a bullet with enough pipes but not the row layout must not match
        neg = "- note | a | b | c | d\n- x | why | notanumber | read | -\n"
        self.assertEqual(list(mod.ROW_RE.finditer(neg)), [])
        self.assertEqual(self.stop("Do.\n" + neg, "Done.").stdout.strip(), "")

    def test_never_blocks(self):
        for report in ("no loaded", f"Loaded: {GUIDE}", "HARNESS-GAP: x"):
            out = self.stop(PROMPT, report).stdout.strip()
            if out:
                self.assertNotIn("decision", json.loads(out))

    def test_constant_is_warn(self):
        with open(HOOK, encoding="utf-8") as f:
            self.assertIn('NORMATIVE_MISS_ACTION = "warn"', f.read())


if __name__ == "__main__":
    unittest.main()
