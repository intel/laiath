#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Subprocess tests: a SubagentStop writes one S3 allow lifecycle row `subagent-return:<agent_type>`.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_subagent_return_row.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import LIB, HookRunner  # noqa: E402

SID = "sess-return"


class SubagentReturnRow(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.hr = HookRunner(self.tmp.name)

    def sub_stop(self, message, agent_type="plan"):
        p = {"hook_event_name": "SubagentStop", "session_id": SID, "transcript_path": None, "stop_hook_active": False,
             "agent_id": "agret01", "last_assistant_message": message}
        if agent_type:
            p["agent_type"] = agent_type
        return self.hr.run(p, False)

    def rows(self):
        return [e for e in self.hr.events() if str(e.get("outcome")).startswith("subagent-return:")]

    def test_return_row_plain_report(self):
        rc, out, _ = self.sub_stop("Plan done. The change is in and the tests pass.")
        self.assertEqual((rc, out), (0, None))
        rows = self.rows()
        self.assertEqual(len(rows), 1, self.hr.events())
        e = rows[0]
        self.assertEqual((e["outcome"], e["key"], e["stage"], e["action"], e["subagent"]),
                         ("subagent-return:plan", "subret:agret01", "S3", "allow", True))
        self.assertEqual(LIB.check_event(e), [], e)

    def test_return_row_unknown_agent_type(self):
        rc, out, _ = self.sub_stop("All done, nothing to ask.", agent_type=None)
        self.assertEqual((rc, out), (0, None))
        self.assertEqual([e["outcome"] for e in self.rows()], ["subagent-return:unknown"])

    def test_return_row_held_return_still_blocks(self):
        rc, out, _ = self.sub_stop("Plan done.\nWhich retry count do you want?")
        self.assertEqual((rc, (out or {}).get("decision")), (0, "block"))
        self.assertEqual(len(self.rows()), 1)
        for e in self.hr.events():
            self.assertEqual(LIB.check_event(e), [], e)


if __name__ == "__main__":
    unittest.main()
