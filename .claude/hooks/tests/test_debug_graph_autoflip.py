#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for debug-graph-autoflip.py (HG-018).

    python -m pytest .claude/hooks/tests/test_debug_graph_autoflip.py -v
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
HOOK = os.path.join(HERE, "..", "debug-graph-autoflip.py")
GRAPH_REL = ".laiath/tasks/t/debug-graph.json"


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        os.makedirs(os.path.join(self.root, ".laiath", "tasks", "t", "runs"))
        self.gpath = os.path.join(self.root, GRAPH_REL)

    def tearDown(self):
        self.tmp.cleanup()

    def graph(self, entry):
        e = {"id": "exp-1", "status": "running", "command": "x"}
        e.update(entry)
        with open(self.gpath, "w", encoding="utf-8") as f:
            json.dump({"experiments": [e]}, f, indent=2)

    def entry(self):
        with open(self.gpath, encoding="utf-8") as f:
            return json.load(f)["experiments"][0]

    def raw(self):
        with open(self.gpath, encoding="utf-8") as f:
            return f.read()

    def stop(self, prompt, report, agent="runner"):
        tp = os.path.join(self.root, "tr.jsonl")
        with open(tp, "w", encoding="utf-8") as f:
            f.write(json.dumps({"type": "user", "message": {"content": prompt}}) + "\n")
        payload = {"agent_type": agent, "agent_id": "a1", "agent_transcript_path": tp,
                   "last_assistant_message": report}
        os.makedirs(os.path.join(self.root, "telemetry_local"), exist_ok=True)
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.root)
        r = subprocess.run([sys.executable, HOOK], input=json.dumps(payload), text=True,
                           capture_output=True, env=env)
        self.assertEqual(r.returncode, 0)
        self.assertEqual(r.stdout.strip(), "")
        return r

    def mklog(self, rel):
        p = os.path.join(self.root, rel)
        with open(p, "w", encoding="utf-8") as f:
            f.write("raw\n")
        return rel


PROMPT = f"Run experiment exp-1 in {GRAPH_REL}\nSUBTASK: t3\n"


class TestFlip(Base):
    def test_existing_log_flips_done(self):
        self.graph({})
        log = self.mklog(".laiath/tasks/t/exp-exp-1.log")
        self.stop(PROMPT, f"Raw Output: {log} exit 0")
        e = self.entry()
        self.assertEqual(e["status"], "done")
        self.assertEqual(e["raw_data_path"], log)
        self.assertEqual(e["command"], "x")

    def test_no_existing_log_flips_failed(self):
        self.graph({})
        self.stop(PROMPT, "Stopped: ambiguous target. wrote .laiath/tasks/t/exp-exp-1.log (not created)")
        e = self.entry()
        self.assertEqual(e["status"], "failed")
        self.assertTrue(e["failure_reason"].startswith("auto: runner returned no existing log; report: "))
        self.assertNotIn("raw_data_path", e)

    def test_prompt_without_ref_unchanged(self):
        self.graph({})
        before = self.raw()
        log = self.mklog(".laiath/tasks/t/exp-exp-1.log")
        self.stop(f"Run the thing in {GRAPH_REL}", f"log {log}")
        self.assertEqual(self.raw(), before)

    def test_done_or_concluded_unchanged(self):
        log = self.mklog(".laiath/tasks/t/exp-exp-1.log")
        for entry in ({"status": "done", "raw_data_path": "keep.log"},
                      {"status": "running", "conclusion": "CONFIRMED"}):
            self.graph(entry)
            before = self.raw()
            self.stop(PROMPT, f"log {log}")
            self.assertEqual(self.raw(), before)

    def test_non_runner_unchanged(self):
        self.graph({})
        before = self.raw()
        log = self.mklog(".laiath/tasks/t/exp-exp-1.log")
        self.stop(PROMPT, f"log {log}", agent="research")
        self.assertEqual(self.raw(), before)

    def test_hang_case_runs_path(self):
        self.graph({})
        log = self.mklog(".laiath/tasks/t/runs/exp-hang-20261203T010203.log")
        self.stop(PROMPT, f"CAPTURE {log}\nEXEC-DONE")
        e = self.entry()
        self.assertEqual(e["status"], "done")
        self.assertEqual(e["raw_data_path"], log)

    # HOOK-CHANGE-TRIAGE 2026-12-23: debug-graph-autoflip.py now acts for agent type `executor` as for `runner`; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff; executor twins of the runner cases; action: tests added.
    def test_executor_existing_log_flips_done(self):
        self.graph({})
        log = self.mklog(".laiath/tasks/t/exp-exp-1.log")
        self.stop(PROMPT, f"Raw Output: {log} exit 0", agent="executor")
        e = self.entry()
        self.assertEqual(e["status"], "done")
        self.assertEqual(e["raw_data_path"], log)

    def test_executor_no_existing_log_flips_failed(self):
        self.graph({})
        self.stop(PROMPT, "Stopped: ambiguous target. wrote .laiath/tasks/t/exp-exp-1.log (not created)", agent="executor")
        e = self.entry()
        self.assertEqual(e["status"], "failed")
        self.assertTrue(e["failure_reason"].startswith("auto: executor returned no existing log; report: "))
        self.assertNotIn("raw_data_path", e)

    def test_executor_hang_case_runs_path(self):
        self.graph({})
        log = self.mklog(".laiath/tasks/t/runs/exp-hang-20261203T010203.log")
        self.stop(PROMPT, f"CAPTURE {log}\nEXEC-DONE", agent="executor")
        self.assertEqual(self.entry()["status"], "done")


if __name__ == "__main__":
    unittest.main()
