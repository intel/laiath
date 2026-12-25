#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A final list under a blocked / still open / remaining / waiting heading naming `t<n>` (subtask ledger), `c<n>` (claim ledger, mode
full) or a testset case id that is open in state is held; closed ids and result headings stay free.
The conditional announce form (`As soon as c7 closes, I dispatch ...`) and the send/switch verbs were tried and withdrawn: the replay oracle
classes every row they newly held as VB/TP, never IB.

Run with:
    env -u LAIATH_SUBTASKS_FILE python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_s8_ledger_list_forms.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for _p in (TESTS_DIR, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _testkit_option_pipeline import TB, HookRunner  # noqa: E402
from test_s8_open_state_refs import build  # noqa: E402

LEDGER = {"t1": {"status": "pending"}, "t2": {"status": "completed"}, "t3": {"status": "in_progress"}}
HEAD = "Status: the hook is fixed.\n\n"


class IbFormsTests(unittest.TestCase):
    def stop(self, closing, user="continue", background=None, ledger=None, testset=None, runs=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        build(tmp.name, [], [], sid="sess-ledger-list-forms")
        tdir = os.path.join(tmp.name, ".laiath", "tasks", "t")
        if ledger is not None:
            with open(os.path.join(tdir, "subtasks.json"), "w") as fh:
                json.dump({"items": ledger}, fh)
        if testset:
            with open(os.path.join(tdir, "validation-testset.yaml"), "w") as fh:
                fh.write("cases:\n" + "".join("  - id: %s\n" % c for c in testset))
        if runs:
            with open(os.path.join(tdir, "validation-runs.jsonl"), "w") as fh:
                fh.write("".join(json.dumps({"case": c, "outcome": o}) + "\n" for c, o in runs))
        hr = HookRunner(tmp.name)
        tr = hr.transcript([TB._entry("user", user, 1), TB._entry("assistant", [{"type": "text", "text": closing}], 2)])
        payload = {"hook_event_name": "Stop", "session_id": "sess-ledger-list-forms", "transcript_path": tr, "stop_hook_active": False,
                   "last_assistant_message": closing, "background_tasks": background or []}
        rc, out, _err = hr.run(payload, headless=False)
        return rc, out

    def test_open_subtask_and_testset_ids_under_blocked_heading_are_held(self):
        for body in ("Blocked:\n- t1 the dispatch\n- t3 the review",
                     "Still open:\n- t3 the review item\n- t2 done earlier"):
            with self.subTest(body=body):
                _rc, out = self.stop(HEAD + body, ledger=LEDGER)
                # HOOK-CHANGE-TRIAGE 2026-12-09 open t<n> in a blocked / still open list is held; failure was none (IB); verdict: ADDED
                self.assertEqual((out or {}).get("decision"), "block", out)
        _rc, out = self.stop(HEAD + "Remaining:\n- V3 the tier0 case\n- V4 the other", testset=["V3", "V4"], runs=[("V4", "PASS")])
        # HOOK-CHANGE-TRIAGE 2026-12-09 a testset case id with no PASS run is open and held; verdict: ADDED
        self.assertEqual((out or {}).get("decision"), "block", out)
        self.assertIn("V3", out["reason"])

    def test_closed_ids_and_result_headings_stay_free(self):
        cases = [
            (HEAD + "Blocked:\n- t2 the old item\n- t9 not in the ledger", dict(ledger=LEDGER)),                     # closed / absent ids
            (HEAD + "What changed:\n- t1 updated\n- t3 reviewed", dict(ledger=LEDGER)),                              # result heading (no ext heading)
            (HEAD + "Blocked:\n- t1 the dispatch", dict(ledger=None)),                                              # no ledger: fail open
            (HEAD + "Blocked:\n- V4 the other", dict(testset=["V4"], runs=[("V4", "PASS")])),                   # passed case
            (HEAD + "Blocked:\n- t1 the dispatch\n\nAgent a1b2c3d4e5f6a7b8c is running it.", dict(ledger=LEDGER)),    # live id
            (HEAD + "Blocked:\n- t1 the dispatch", dict(ledger=LEDGER, user="what is left?")),                     # user question
        ]
        for text, kw in cases:
            with self.subTest(text=text):
                _rc, out = self.stop(text, **kw)
                # HOOK-CHANGE-TRIAGE 2026-12-09 positive controls stay free (closed ids, result heading, fail open, live id, user question); verdict: ADDED
                self.assertNotEqual((out or {}).get("decision"), "block", out)


if __name__ == "__main__":
    unittest.main()
