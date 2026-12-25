#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Subprocess tests: the Stop hook applies the V4 file-count rule to a decision recorded with `.laiath/scripts/decide.py`.

A decision recorded through the command line never appears as a decision block in the transcript, so only the name-based check
of the command ran on it (the files its chosen alternative names). A T0 decision that names one file while the turn edits files in
several top-level directories passed unchecked. The Stop hook now takes every T0 decision the command recorded since the last Stop
and applies the same T0 rule (at most 5 files in one top-level directory) to the files the turn touched.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_cli_decision_v4.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import HOOKS_DIR, LIB, REPO_ROOT, TB, HookRunner, write_transcript  # noqa: E402

DECIDE_CLI = os.path.join(REPO_ROOT, ".laiath", "scripts", "decide.py")
SID = "sess-cli-v4"


class CliDecisionV4(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = self.tmp.name
        self.hr = HookRunner(self.base)

    def cli_record(self, did, tier="T0", alt_file=None, *extra):
        # R1-rework-16: decide.py (DR-F20) owns the files a chosen alternative names, so the Stop re-check is for a record that
        # names no file; `alt_file` gives a record that names one
        change = "change:edit %s only:R0" % alt_file if alt_file else "change:edit the layout of the cache folder:R0"
        cmd = [sys.executable, DECIDE_CLI, "--root", self.hr.root, "--hooks-dir", HOOKS_DIR, "record",
               "--id", did, "--subject", "which layout the cache folder takes for %s" % did,
               "--alt", "keep:keep the current layout:R0", "--alt", change,
               "--chosen", "change", "--tier", tier, "--reason", "one file, git-revertable",
               "--revisit-trigger", "a caller outside the folder fails to build", "--session", SID] + list(extra)
        if tier != "T0":
            cmd += ["--blast", "B2"]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return p.returncode, p.stdout, p.stderr

    def turn(self, files, text="Done.", start=0):
        tr = [TB._entry("user", "Change the cache layout and decide any engineering choices yourself.", start)]
        for k, f in enumerate(files):
            tr.append(TB._entry("assistant", [{"type": "tool_use", "id": "tu%d" % (start + k), "name": "Edit",
                                               "input": {"file_path": f}}], start + 1 + 2 * k))
            tr.append(TB._entry("user", [{"type": "tool_result", "tool_use_id": "tu%d" % (start + k), "content": "ok"}],
                                start + 2 + 2 * k))
        tr.append(TB._entry("assistant", [{"type": "text", "text": text}], start + 1 + 2 * len(files)))
        return tr

    def stop(self, entries, active=False, headless=True):
        payload = {"hook_event_name": "Stop", "session_id": SID, "stop_hook_active": active,
                   "transcript_path": self.hr.transcript(entries), "last_assistant_message": "Done."}
        return self.hr.run(payload, headless)

    MANY = ["a/%d.txt" % i for i in range(4)] + ["b/%d.txt" % i for i in range(4)] + ["c/x.txt"]

    def test_a_cli_t0_decision_naming_no_file_is_checked_against_the_many_files_the_turn_edited(self):
        rc, _out, err = self.cli_record("d-cache-layout")
        self.assertEqual(rc, 0, err)
        rc, out, _err = self.stop(self.turn(self.MANY))
        self.assertEqual(rc, 0)
        self.assertIsNotNone(out, "a T0 decision recorded by the command, with 9 files in 3 directories touched, was not held")
        self.assertEqual(out["decision"], "block")
        self.assertIn("Stop check V4", out["reason"])
        self.assertIn("d-cache-layout", out["reason"])
        self.assertIn("9 files in 3 top-level directories", out["reason"])

    def test_the_same_decision_is_not_checked_again_at_the_next_stop(self):
        self.cli_record("d-cache-layout")
        self.assertEqual(self.stop(self.turn(self.MANY))[1]["decision"], "block")
        later = self.turn(self.MANY + ["c/y.txt"], start=100)
        self.assertEqual(self.stop(later, active=False)[1], None)
        v4 = [e for e in self.hr.events() if e.get("stage") == "S3" and e.get("outcome") == "V4"]
        self.assertEqual(len(v4), 1, "the decision was checked a second time at the next Stop")

    def test_a_turn_inside_the_t0_limit_is_not_held(self):
        self.cli_record("d-cache-layout")
        self.assertEqual(self.stop(self.turn(["a/%d.txt" % i for i in range(5)])), (0, None, ""))

    def test_a_decision_above_t0_in_the_ledger_is_not_held(self):
        LIB.append_ledger(self.hr.root, SID, None, {"v": 1, "id": "d-only-t1", "subject": "which layout the folder takes",
                                                    "chosen": "a", "tier": {"level": "T1"}})
        st = LIB.empty_state()
        st["decisions"]["d-only-t1"] = [None, "00000000", 1, None, "T1"]
        st["decision_records"] = 1
        with LIB.locked(self.hr.root, SID):
            LIB.write_state(self.hr.root, SID, st)
        self.assertEqual(self.stop(self.turn(self.MANY)), (0, None, ""))

    def test_an_interactive_run_records_the_v4_event_and_does_not_block(self):
        self.cli_record("d-cache-layout")
        rc, out, _err = self.stop(self.turn(self.MANY), headless=False)
        self.assertEqual(rc, 0)
        self.assertNotEqual((out or {}).get("decision"), "block")
        evs = [e for e in self.hr.events() if e.get("stage") == "S3" and e.get("outcome") == "V4"]
        self.assertEqual(len(evs), 1)

    def _bash_record(self, did, i):
        cmd = "python3 .laiath/scripts/decide.py record --id %s --subject x --chosen change --tier T0" % did
        return TB._entry("assistant", [{"type": "tool_use", "id": "rec%d" % i, "name": "Bash", "input": {"command": cmd}}], i)

    def test_only_the_files_touched_before_the_record_call_in_the_transcript_count(self):
        self.cli_record("d-cache-layout")
        edits = self.turn(self.MANY)
        many_then_record = edits[:-1] + [self._bash_record("d-cache-layout", 500)] + edits[-1:]
        self.assertEqual(self.stop(many_then_record)[1]["decision"], "block")

    def test_edits_after_the_record_call_belong_to_no_record_and_are_not_counted(self):
        self.cli_record("d-cache-layout")
        edits = self.turn(self.MANY)
        record_then_many = edits[:1] + [self._bash_record("d-cache-layout", 500)] + edits[1:]
        self.assertEqual(self.stop(record_then_many), (0, None, ""))

    # ---- R1-rework-16 and R1-rework-17: one owner of a command record's files, --recorded-for, a lost marker --------------
    def sub_stop(self, main_files, sub_files, headless=True):
        """A Stop whose main transcript edits `main_files` while a subagent transcript of the session edits `sub_files`."""
        path = os.path.join(self.base, SID + ".jsonl")
        write_transcript(path, self.turn(main_files))
        sdir = os.path.join(self.base, SID, "subagents")
        os.makedirs(sdir, exist_ok=True)
        write_transcript(os.path.join(sdir, "agent-a1.jsonl"), self.turn(sub_files, start=200))
        payload = {"hook_event_name": "Stop", "session_id": SID, "stop_hook_active": False, "transcript_path": path,
                   "last_assistant_message": "Done.", "background_tasks": []}
        return self.hr.run(payload, headless)

    def test_a_t0_record_is_not_charged_with_parallel_subagent_files(self):
        # archived Stop 13:55:59 (event row 157): a main T0 record charged with the files subagents wrote in parallel
        rc, _o, err = self.cli_record("d-cache-layout")
        self.assertEqual(rc, 0, err)
        subs = ["x/%d.txt" % i for i in range(3)] + ["y/%d.txt" % i for i in range(3)]
        self.assertEqual(self.sub_stop(["a/1.txt"], subs), (0, None, ""))
        self.assertEqual([e for e in self.hr.events() if e.get("outcome") == "V4"], [])

    def test_a_recorded_for_row_is_not_window_checked(self):
        rc, _o, err = self.cli_record("d-cache-layout", "T0", None, "--recorded-for", "agent-a1")
        self.assertEqual(rc, 0, err)
        self.assertEqual(LIB.read_jsonl(os.path.join(self.hr.root, "ledger.jsonl"))[-1]["decision"]["recorded_for"], "agent-a1")
        self.assertEqual(self.stop(self.turn(self.MANY)), (0, None, ""))

    def test_marker_lost_skips_v4(self):
        # archived event rows 82 and 271: the scope marker of the last Stop is gone, so the whole tail is the scope
        self.assertEqual(self.stop(self.turn(["a/1.txt"])), (0, None, ""))       # sets the marker
        rc, _o, err = self.cli_record("d-cache-layout")
        self.assertEqual(rc, 0, err)
        self.assertEqual(self.stop(self.turn(self.MANY, start=100)), (0, None, ""))   # a new transcript: the marker is lost
        s3 = [e for e in self.hr.events() if e.get("stage") == "S6"]
        self.assertIn("marker_lost", s3[-1]["matched_features"])
        self.assertEqual([e for e in self.hr.events() if e.get("outcome") == "V4"], [])

    def test_a_record_that_names_its_files_is_left_to_decide_py(self):
        rc, _o, err = self.cli_record("d-cache-layout", "T0", "a/one.txt")
        self.assertEqual(rc, 0, err)
        self.assertEqual(LIB.read_jsonl(os.path.join(self.hr.root, "ledger.jsonl"))[-1]["decision"]["chosen_files"], 1)
        self.assertEqual(self.stop(self.turn(self.MANY)), (0, None, ""))

    def test_the_v4_key_is_the_record_with_the_most_files_and_the_event_counts_them(self):
        self.cli_record("d-zz-first")
        edits = self.turn(self.MANY)
        # d-zz-first is recorded after 6 files in 2 directories, d-aa-second after the other 3 files (the sorted id order puts it first)
        tr = edits[:13] + [self._bash_record("d-zz-first", 500)] + edits[13:-1] + [self._bash_record("d-aa-second", 501)] + edits[-1:]
        self.cli_record("d-aa-second")
        out = self.stop(tr)[1]
        self.assertEqual(out["decision"], "block")
        e = [x for x in self.hr.events() if x.get("outcome") == "V4"][0]
        self.assertEqual(e["key"], "d-zz-first")
        self.assertIn("files:6", e["matched_features"])
        self.assertIn("dirs:2", e["matched_features"])

    def test_a_row_the_stop_hook_appended_for_a_transcript_block_is_not_checked_as_a_command_row_later(self):
        block = TB._t0_block(1, "one file tidy in the cache folder")
        small = self.turn(["a/1.txt"], text="Tidied." + TB._fence(block))
        self.assertEqual(self.stop(small), (0, None, ""))
        self.assertEqual(self.stop(self.turn(self.MANY, start=100), active=False)[1], None)


if __name__ == "__main__":
    unittest.main()
