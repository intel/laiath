#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A shell launch row takes its `out` path from the launch content in the transcript; a finished shell is then closed.

Run with: python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_run_registry_outpath.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)
from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _run_registry as reg  # noqa: E402

_spec = importlib.util.spec_from_file_location("run_registry_record_outpath", os.path.join(HOOKS_DIR, "run-registry-record.py"))
REC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(REC)

# HOOK-CHANGE-TRIAGE 2026-12-10 outpath tests: new file, DECLARED names the cases; failure was "none (new coverage)"; verdict: ADDED
DECLARED = {"launch_out_from_transcript", "moved_out_from_transcript", "no_transcript_unchanged", "finished_shell_closed", "quoted_path_rejected",
            "glob_exited_closes", "glob_no_file_live", "glob_running_live", "glob_error_live", "glob_other_id_isolated",
            "glob_called_once", "glob_past_no_out_dropped"}
SID = "sess-outpath"
T = 1000


class OutPathTests(unittest.TestCase):
    def setUp(self):
        d = os.path.join(REPO_ROOT, ".laiath", "tmp", "run")
        os.makedirs(d, exist_ok=True)
        self.root = tempfile.mkdtemp(prefix="i28outpath-", dir=d)
        self.addCleanup(shutil.rmtree, self.root, True)

    def transcript(self, name, text):
        p = os.path.join(self.root, name)
        with open(p, "w", encoding="utf-8") as f:
            f.write(json.dumps({"message": {"content": [{"type": "tool_result", "content": text}]}}) + "\n")
        return p

    def payload(self, **kw):
        p = {"hook_event_name": "PostToolUse", "tool_name": "Bash", "session_id": SID,
             "tool_input": {"command": "sleep 5", "run_in_background": True},
             "tool_response": {"stdout": "", "backgroundTaskId": "bq9"}}
        p.update(kw)
        return p

    def launch(self, p):
        rs = [r for r in REC.rows_of(p) if r.get("ev") == "launch" and r.get("kind") == "shell"]
        self.assertEqual(len(rs), 1)
        return rs[0]

    def test_declared_names(self):
        self.assertEqual({n[len("test_outpath_"):] for n in dir(OutPathTests) if n.startswith("test_outpath_")}, DECLARED)

    def test_outpath_launch_out_from_transcript(self):
        P = os.path.join(self.root, "bq9.output")
        t = self.transcript("t.jsonl", "Command running in background with ID: bq9. Output is being written to: %s. You will be notified" % P)
        # HOOK-CHANGE-TRIAGE 2026-12-10 launch row carries out from the transcript; failure was "none (new coverage)"; verdict: ADDED
        self.assertEqual(self.launch(self.payload(transcript_path=t)).get("out"), P)

    def test_outpath_moved_out_from_transcript(self):
        P = os.path.join(self.root, "bq9m.output")
        t = self.transcript("tm.jsonl", "Command was moved to the background (ID: bq9). Output is being written to: %s. You will be notified" % P)
        p = self.payload(agent_transcript_path=t, tool_input={"command": "sleep 5"})
        # HOOK-CHANGE-TRIAGE 2026-12-10 moved wording read via agent_transcript_path; failure was via=="moved" expected: via comes only from
        # toolUseResult texts (run-registry-record.py:73,86; `via` is unchanged), and here stdout is empty so via stays "launch"; verdict: TEST-WRONG
        r = self.launch(p)
        self.assertEqual((r.get("out"), r.get("via")), (P, "launch"))

    def test_outpath_no_transcript_unchanged(self):
        # HOOK-CHANGE-TRIAGE 2026-12-10 no transcript means no out, as before; failure was "none (new coverage)"; verdict: ADDED
        self.assertNotIn("out", self.launch(self.payload()))
        self.assertNotIn("out", self.launch(self.payload(transcript_path=os.path.join(self.root, "missing.jsonl"))))

    def test_outpath_finished_shell_closed(self):
        Pd, Pr = os.path.join(self.root, "done.output"), os.path.join(self.root, "run.output")
        with open(Pd, "w", encoding="utf-8") as f:
            f.write("hello\n[exited with code 0]\n")
        with open(Pr, "w", encoding="utf-8") as f:
            f.write("still going\n")
        for rid, P in (("bq9", Pd), ("bq8", Pr)):
            t = self.transcript("t-%s.jsonl" % rid, "Command running in background with ID: %s. Output is being written to: %s. You will be notified" % (rid, P))
            p = self.payload(transcript_path=t, tool_response={"stdout": "", "backgroundTaskId": rid})
            row = self.launch(p)
            row["ts"] = T
            self.assertTrue(reg.append(self.root, SID, row))
        # HOOK-CHANGE-TRIAGE 2026-12-10 finished shell excluded, running shell kept; failure was "none (new coverage)"; verdict: ADDED
        self.assertEqual(sorted(reg.main_live(self.root, SID, now=T + 10)), ["bq8"])

    def glob_setup(self, files):
        """Build `<root>/g/p/s/tasks/<id>.output` files, point TASK_OUT_GLOB at them; return the count wrapper's call list."""
        for tid, text in files.items():
            d = os.path.join(self.root, "g", "p", "s", "tasks")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, tid + ".output"), "w", encoding="utf-8") as f:
                f.write(text)
        old_glob, old_fn = reg.TASK_OUT_GLOB, reg.glob.glob
        calls = []

        def counting(pat, *a, **k):
            calls.append(pat)
            return old_fn(pat, *a, **k)
        reg.TASK_OUT_GLOB = os.path.join(self.root, "g", "*", "*", "tasks", "*.output")
        reg.glob.glob = counting

        def restore():
            reg.TASK_OUT_GLOB = old_glob
            reg.glob.glob = old_fn
        self.addCleanup(restore)
        return calls

    def noout(self, rid, ts=T):
        row = {"v": 1, "ts": ts, "ev": "launch", "kind": "shell", "id": rid, "via": "launch"}
        self.assertTrue(reg.append(self.root, SID, row))

    def test_outpath_glob_exited_closes(self):
        self.glob_setup({"gx1": "hi\n[exited with code 0]\n"})
        self.noout("gx1")
        # HOOK-CHANGE-TRIAGE 2026-12-10 exited task file closes a no-out shell; failure was "none (new coverage)"; verdict: ADDED
        self.assertEqual(reg.main_live(self.root, SID, now=T + 10), {})

    def test_outpath_glob_no_file_live(self):
        self.glob_setup({})
        self.noout("gx2")
        # HOOK-CHANGE-TRIAGE 2026-12-10 no task file keeps the row live; failure was "none (new coverage)"; verdict: ADDED
        self.assertEqual(sorted(reg.main_live(self.root, SID, now=T + 10)), ["gx2"])

    def test_outpath_glob_running_live(self):
        self.glob_setup({"gx3": "still going\n"})
        self.noout("gx3")
        # HOOK-CHANGE-TRIAGE 2026-12-10 running task file keeps the row live; failure was "none (new coverage)"; verdict: ADDED
        self.assertEqual(sorted(reg.main_live(self.root, SID, now=T + 10)), ["gx3"])

    def test_outpath_glob_error_live(self):
        self.glob_setup({"gx4": "x\n[exited with code 0]\n"})

        def boom(*a, **k):
            raise OSError("boom")
        reg.glob.glob = boom
        self.noout("gx4")
        # HOOK-CHANGE-TRIAGE 2026-12-10 glob failure fails open to live; failure was "none (new coverage)"; verdict: ADDED
        self.assertEqual(sorted(reg.main_live(self.root, SID, now=T + 10)), ["gx4"])

    def test_outpath_glob_other_id_isolated(self):
        self.glob_setup({"other": "x\n[exited with code 0]\n"})
        self.noout("gx5")
        # HOOK-CHANGE-TRIAGE 2026-12-10 an exited file of another id does not close this row; failure was "none (new coverage)"; verdict: ADDED
        self.assertEqual(sorted(reg.main_live(self.root, SID, now=T + 10)), ["gx5"])

    def test_outpath_glob_called_once(self):
        calls = self.glob_setup({})
        self.noout("gx6")
        self.noout("gx7")
        reg.main_live(self.root, SID, now=T + 10)
        # HOOK-CHANGE-TRIAGE 2026-12-10 one glob per _live pass; failure was "none (new coverage)"; verdict: ADDED
        self.assertEqual(len(calls), 1)

    def test_outpath_glob_past_no_out_dropped(self):
        self.glob_setup({})
        self.noout("gx8")
        # HOOK-CHANGE-TRIAGE 2026-12-10 a no-file row past NO_OUT_S is still dropped; failure was "none (new coverage)"; verdict: ADDED
        self.assertEqual(reg.main_live(self.root, SID, now=T + reg.NO_OUT_S + 10), {})

    def test_outpath_quoted_path_rejected(self):
        P = os.path.join(self.root, "it's.output")
        t = self.transcript("tq.jsonl", "Command running in background with ID: bq9. Output is being written to: %s. You will be notified" % P)
        # HOOK-CHANGE-TRIAGE 2026-12-10 a path with a quote is not recorded; failure was "none (new coverage)"; verdict: ADDED
        self.assertNotIn("out", self.launch(self.payload(transcript_path=t)))


if __name__ == "__main__":
    unittest.main()
