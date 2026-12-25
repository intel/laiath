#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Pipeline record provenance (NF-08, ): a hand-written pipeline record is accepted only when the option-scout and
option-reviewer runs it names have run rows.

- stop-gate appends one row to `.laiath/.option-pipeline/runs.jsonl` per SubagentStop of an option-scout or
  option-reviewer run (agent_id, agent_type, session_id, return_sha256), and none for any other agent type.
- The pipeline-record schema has `scout.agent_id` and `reviews[].agent_id`; `decide.py`'s `pipeline_ref_error` and the library's
  `resolve_pipeline_ref` refuse a record whose ids have no run row of the matching type in the same session, and a record with no
  ids. The one grace: a record file whose modification and inode-change times both predate
  `PROVENANCE_CUTOVER` (the time the run-row writer was added) is accepted without run rows. No record field grants it: the
  former field `provenance` is gone from the schema, and the refusal hint does not name the grace.
- `decide.py record --check-status` says in its help that the status is the caller's own check.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_record_provenance.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import HOOKS_DIR, LIB, REPO_ROOT, HookRunner, load, valid_record, write_record  # noqa: E402

DECIDE_CLI = os.path.join(REPO_ROOT, ".laiath", "scripts", "decide.py")
DECIDE = load("decide_under_test", DECIDE_CLI)
SID = "sess-provenance"


def sub_stop(hr, agent_id, agent_type, text="## Return\n\ncandidates: a, b\n"):
    return hr.run({"hook_event_name": "SubagentStop", "session_id": SID, "transcript_path": None, "stop_hook_active": False,
                   "agent_id": agent_id, "agent_type": agent_type, "last_assistant_message": text}, False)


class RecordProvenance(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.hr = HookRunner(self.tmp.name)
        self.root = self.hr.root

    def record(self, ref, scout="agscout01", reviewer="agrev01"):
        rec = valid_record(ref, SID, agent_ids=False)
        if scout:
            rec["scout"]["agent_id"] = scout
        if reviewer:
            for r in rec["reviews"]:
                r["agent_id"] = reviewer
        self.assertEqual(LIB.check_record(rec), [])
        write_record(self.root, rec, runs=False)
        return rec

    def ref_error(self, ref):
        return DECIDE.pipeline_ref_error(LIB, self.root, ref, SID, "rename")

    def test_stop_hook_writes_run_rows_for_scout_and_reviewer_only(self):
        for aid, atype in (("agscout01", "option-scout"), ("agrev01", "option-reviewer"), ("agplan01", "plan")):
            rc, _out, _err = sub_stop(self.hr, aid, atype)
            self.assertEqual(rc, 0)
        rows = LIB.read_jsonl(LIB.runs_path(self.root))
        self.assertEqual([(r["agent_id"], r["agent_type"]) for r in rows],
                         [("agscout01", "option-scout"), ("agrev01", "option-reviewer")])
        self.assertTrue(all(r["session_id"] == SID and len(r["return_sha256"]) == 64 for r in rows))

    def test_reviewer_agent_id_without_a_run_row_is_rejected(self):
        sub_stop(self.hr, "agscout01", "option-scout")
        self.record("pr-prov-norev")
        err = self.ref_error("pr-prov-norev")
        self.assertIsNotNone(err, "a record whose reviewer run never happened was accepted")
        self.assertIn("review-run-missing", err)
        self.assertFalse(LIB.resolve_pipeline_ref(self.root, "pr-prov-norev", SID))

    def test_scout_agent_id_of_a_reviewer_run_is_rejected(self):
        sub_stop(self.hr, "agrev01", "option-reviewer")
        self.record("pr-prov-swap", scout="agrev01")
        self.assertIn("scout-run-missing", self.ref_error("pr-prov-swap"))

    def test_record_whose_runs_exist_is_accepted(self):
        sub_stop(self.hr, "agscout01", "option-scout")
        sub_stop(self.hr, "agrev01", "option-reviewer")
        self.record("pr-prov-ok")
        self.assertIsNone(self.ref_error("pr-prov-ok"))
        self.assertTrue(LIB.resolve_pipeline_ref(self.root, "pr-prov-ok", SID, "rename"))

    def test_run_rows_of_another_session_do_not_count(self):
        LIB.append_run(self.root, "sess-other", "agscout01", "option-scout", "x")
        LIB.append_run(self.root, "sess-other", "agrev01", "option-reviewer", "x")
        self.record("pr-prov-other")
        self.assertIsNotNone(self.ref_error("pr-prov-other"))

    def test_record_without_agent_ids_is_rejected(self):
        self.record("pr-prov-noids", scout=None, reviewer=None)
        self.assertIn("scout-agent-id-missing", self.ref_error("pr-prov-noids"))
        self.assertFalse(LIB.resolve_pipeline_ref(self.root, "pr-prov-noids", SID))

    def test_fresh_record_marked_legacy_is_refused(self):
        # the agent that writes a record cannot buy the grace with a field
        self.assertIsNotNone(LIB.record_provenance_error(self.root, {"provenance": "legacy"}, "any-session"))
        rec = valid_record("pr-prov-forged", SID, agent_ids=False)
        rec["provenance"] = "legacy"
        self.assertNotEqual(LIB.check_record(rec), [], "the schema still accepts the provenance field")
        path = write_record(self.root, rec, runs=False)
        self.assertIsNotNone(LIB.record_provenance_error(self.root, rec, SID, path))
        self.assertIsNotNone(self.ref_error("pr-prov-forged"))
        self.assertFalse(LIB.resolve_pipeline_ref(self.root, "pr-prov-forged", SID))

    def test_new_record_without_run_rows_is_refused_whatever_its_mtime(self):
        # a backdated modification time does not move the inode-change time, so a touched new record stays refused
        rec = valid_record("pr-prov-touched", SID, agent_ids=False)
        path = write_record(self.root, rec, runs=False)
        old = LIB.PROVENANCE_CUTOVER_EPOCH - 86400
        os.utime(path, (old, old))
        self.assertEqual(LIB.record_provenance_error(self.root, rec, SID, path), "scout-agent-id-missing")
        self.assertFalse(LIB.resolve_pipeline_ref(self.root, "pr-prov-touched", SID))

    def test_record_file_older_than_the_cutover_is_accepted_without_run_rows(self):
        # the grace: a record written before the run-row writer existed; simulated by moving the cutover past the file times
        rec = valid_record("pr-prov-old", SID, agent_ids=False)
        path = write_record(self.root, rec, runs=False)
        saved = LIB.PROVENANCE_CUTOVER_EPOCH
        LIB.PROVENANCE_CUTOVER_EPOCH = time.time() + 3600
        self.addCleanup(setattr, LIB, "PROVENANCE_CUTOVER_EPOCH", saved)
        self.assertIsNone(LIB.record_provenance_error(self.root, rec, SID, path))
        self.assertTrue(LIB.resolve_pipeline_ref(self.root, "pr-prov-old", SID, "rename"))
        self.assertIsNone(self.ref_error("pr-prov-old"))
        self.assertIsNotNone(LIB.record_provenance_error(self.root, rec, SID))      # no file to date: no grace

    def test_cutover_is_the_recorded_constant(self):
        self.assertEqual(LIB.PROVENANCE_CUTOVER, "2026-11-08T05:13:52Z")
        self.assertEqual(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(LIB.PROVENANCE_CUTOVER_EPOCH)), LIB.PROVENANCE_CUTOVER)

    def test_refusal_text_does_not_teach_a_bypass(self):
        for hint in LIB.PROVENANCE_HINT.values():
            self.assertNotIn("legacy", hint)
            self.assertNotIn("provenance\"", hint)
        self.record("pr-prov-hint", scout=None, reviewer=None)
        err = self.ref_error("pr-prov-hint")
        self.assertNotIn("legacy", err)
        with open(os.path.join(REPO_ROOT, ".laiath", "schemas", "option-pipeline", "pipeline-record.schema.json"), encoding="utf-8") as fh:
            self.assertNotIn("provenance", json.load(fh)["properties"])

    def test_check_status_help_says_it_is_the_callers_own_check(self):
        p = subprocess.run([sys.executable, DECIDE_CLI, "--hooks-dir", HOOKS_DIR, "record", "--help"],
                           capture_output=True, text=True, timeout=30)
        flat = " ".join(p.stdout.split())
        self.assertIn("YOUR OWN cheapest check", flat)
        self.assertIn("nothing verifies it", flat)


class AntigravityProvenance(unittest.TestCase):
    SID = "11111111-2222-4333-8444-555555555555"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _transcript_path(self, brain, aid):
        return os.path.join(brain, aid, ".system_generated", "logs", "transcript.jsonl")

    def _planner_invoke_line(self, type_names):
        return {
            "step_index": 1,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {"name": "invoke_subagent", "args": {"TypeName": tname, "Prompt": "\"test\""}}
                for tname in type_names
            ],
        }

    def _generic_created_line(self, brain, aid):
        payload = json.dumps({"conversationId": aid, "logAbsoluteUri": f"file://{self._transcript_path(brain, aid)}"})
        return {
            "step_index": 2,
            "source": "MODEL",
            "type": "GENERIC",
            "status": "DONE",
            "content": f"Created At: 2026-11-21T00:00:00Z\nCreated the following subagent:\n{payload}\nThe subagent will send you a message.",
        }

    def test_antigravity_provenance_matrix(self):
        cases = [
            {
                "name": "absent_runs_jsonl_mixed_fifo_accepts_option_agents",
                "invoked": ['"implement"', '"option-scout"', '"general-purpose"', '"option-reviewer"'],
                "created": ["ag-impl-1", "ag-scout-1", "ag-gen-1", "ag-rev-1"],
                "child_mode": {
                    "ag-impl-1": "regular",
                    "ag-scout-1": "regular",
                    "ag-gen-1": "regular",
                    "ag-rev-1": "regular",
                },
                "record_scout": "ag-scout-1",
                "record_rev": "ag-rev-1",
                "want_err": None,
                "want_resolve": True,
            },
            {
                "name": "mixed_fifo_rejects_non_option_agent_used_as_scout",
                "invoked": ['"implement"', '"option-scout"', '"option-reviewer"'],
                "created": ["ag-impl-2", "ag-scout-2", "ag-rev-2"],
                "child_mode": {"ag-impl-2": "regular", "ag-scout-2": "regular", "ag-rev-2": "regular"},
                "record_scout": "ag-impl-2",
                "record_rev": "ag-rev-2",
                "want_err": "scout-run-missing",
                "want_resolve": False,
            },
            {
                "name": "missing_child_transcript_fails_closed",
                "invoked": ['"option-scout"', '"option-reviewer"'],
                "created": ["ag-scout-3", "ag-rev-3"],
                "child_mode": {"ag-scout-3": "regular"},
                "record_scout": "ag-scout-3",
                "record_rev": "ag-rev-3",
                "want_err": "review-run-missing",
                "want_resolve": False,
            },
            {
                "name": "symlink_child_transcript_rejected",
                "invoked": ['"option-scout"', '"option-reviewer"'],
                "created": ["ag-scout-4", "ag-rev-4"],
                "child_mode": {"ag-scout-4": "regular", "ag-rev-4": "symlink_file"},
                "record_scout": "ag-scout-4",
                "record_rev": "ag-rev-4",
                "want_err": "review-run-missing",
                "want_resolve": False,
            },
            {
                "name": "symlink_child_parent_dir_rejected",
                "invoked": ['"option-scout"', '"option-reviewer"'],
                "created": ["ag-scout-5", "ag-rev-5"],
                "child_mode": {"ag-scout-5": "symlink_dir", "ag-rev-5": "regular"},
                "record_scout": "ag-scout-5",
                "record_rev": "ag-rev-5",
                "want_err": "scout-run-missing",
                "want_resolve": False,
            },
            {
                "name": "fake_ids_without_parent_transcript_fail_closed",
                "invoked": [],
                "created": [],
                "child_mode": {},
                "record_scout": "fake-scout",
                "record_rev": "fake-rev",
                "skip_parent": True,
                "want_err": "scout-run-missing",
                "want_resolve": False,
            },
        ]

        for case in cases:
            with self.subTest(case=case["name"]):
                case_tmp = tempfile.TemporaryDirectory(dir=self.tmp.name)
                self.addCleanup(case_tmp.cleanup)
                case_hr = HookRunner(case_tmp.name)
                case_brain = os.path.join(case_tmp.name, "brain")
                os.makedirs(case_brain, exist_ok=True)
                sid = self.SID

                if not case.get("skip_parent"):
                    parent_lines = []
                    if case["invoked"]:
                        parent_lines.append(self._planner_invoke_line(case["invoked"]))
                    for aid in case["created"]:
                        parent_lines.append(self._generic_created_line(case_brain, aid))
                    parent_path = os.path.join(case_brain, sid, ".system_generated", "logs", "transcript.jsonl")
                    os.makedirs(os.path.dirname(parent_path), exist_ok=True)
                    with open(parent_path, "w", encoding="utf-8") as fh:
                        for item in parent_lines:
                            fh.write(json.dumps(item) + "\n")

                decoy_target = os.path.join(case_tmp.name, "decoy_transcript.jsonl")
                with open(decoy_target, "w", encoding="utf-8") as fh:
                    fh.write("{}\n")

                for aid, mode in case["child_mode"].items():
                    tpath = os.path.join(case_brain, aid, ".system_generated", "logs", "transcript.jsonl")
                    if mode == "regular":
                        os.makedirs(os.path.dirname(tpath), exist_ok=True)
                        with open(tpath, "w", encoding="utf-8") as fh:
                            fh.write("{}\n")
                    elif mode == "symlink_file":
                        if not hasattr(os, "symlink"):
                            self.skipTest("os.symlink unavailable")
                        os.makedirs(os.path.dirname(tpath), exist_ok=True)
                        os.symlink(decoy_target, tpath)
                    elif mode == "symlink_dir":
                        if not hasattr(os, "symlink"):
                            self.skipTest("os.symlink unavailable")
                        real_dir = os.path.join(case_tmp.name, "outside_" + aid)
                        real_tpath = os.path.join(real_dir, ".system_generated", "logs", "transcript.jsonl")
                        os.makedirs(os.path.dirname(real_tpath), exist_ok=True)
                        with open(real_tpath, "w", encoding="utf-8") as fh:
                            fh.write("{}\n")
                        os.symlink(real_dir, os.path.join(case_brain, aid))

                ref = "pr-ag-" + case["name"].replace("_", "-")[:24]
                rec = valid_record(ref, sid, agent_ids=False)
                rec["scout"]["agent_id"] = case["record_scout"]
                for r in rec["reviews"]:
                    r["agent_id"] = case["record_rev"]
                self.assertEqual(LIB.check_record(rec), [])
                write_record(case_hr.root, rec, runs=False)
                self.assertFalse(os.path.exists(LIB.runs_path(case_hr.root)))

                with mock.patch.dict(os.environ, {"LAIATH_ANTIGRAVITY_BRAIN_DIR": case_brain}):
                    err = DECIDE.pipeline_ref_error(LIB, case_hr.root, ref, sid, "rename")
                    if case["want_err"] is None:
                        self.assertIsNone(err)
                    else:
                        self.assertIsNotNone(err)
                        self.assertIn(case["want_err"], err)
                    self.assertEqual(bool(LIB.resolve_pipeline_ref(case_hr.root, ref, sid, "rename")), case["want_resolve"])


if __name__ == "__main__":
    unittest.main()
