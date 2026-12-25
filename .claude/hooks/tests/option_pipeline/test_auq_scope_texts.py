#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Scope-first deny texts per reason (HG-015, NF-14): `_SCOPE_HEADS` owns, per reason id, the head, the tail and the one
systemMessage sentence.

- HG-015: the `engineering-authorization` reason gets the C6 tail, never the option-pipeline tail (more option-scout runs cannot
  make that question askable), and `esc-used-cap` gets no tail.
- NF-14: the systemMessage of a deny states the same remedy as its reason; for `engineering-authorization` it never says
  "decide it yourself" (the agent-facing reason says: reword the record, or settle it as an engineering choice).

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_auq_scope_texts.py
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

SID = "sess-scope-texts"
EVIDENCE = "the user must approve this and no agent can give that approval in their place"


class ScopeTexts(unittest.TestCase):
    def test_engineering_authorization_reason_has_the_c6_tail_not_the_pipeline_tail(self):
        r = LIB.auq_scope_reason("engineering-authorization")
        self.assertIn("C6", r)
        for sid, cid, _name in LIB.USER_CONFIRM_STEPS:
            self.assertIn(sid, r)
            self.assertIn(cid, r)

    def test_out_of_scope_reason_keeps_the_pipeline_tail(self):
        r = LIB.auq_scope_reason("out-of-scope")
        self.assertIn("section 4 conditions 3 to 7", r)

    def test_esc_used_cap_reason_has_no_tail(self):
        self.assertNotIn("DETAIL", LIB.auq_scope_reason("esc-used-cap"))
        self.assertNotIn("section 4 conditions 3 to 7", LIB.auq_scope_reason("esc-used-cap"))

    def test_every_reason_row_has_head_tail_and_system(self):
        for why, row in LIB._SCOPE_HEADS.items():
            with self.subTest(why=why):
                self.assertEqual(set(row), {"head", "next", "detail", "stop", "system"})
                self.assertTrue(row["system"].startswith("Option pipeline: "))

    def test_engineering_authorization_system_message_does_not_say_decide_it_yourself(self):
        s = LIB.auq_scope_system("engineering-authorization")
        self.assertNotIn("decide it yourself", s)
        self.assertIn("names no action", s)

    def test_hook_prints_the_per_reason_system_message(self):
        with tempfile.TemporaryDirectory() as base:
            hr = HookRunner(base, hook="option-pipeline-auq.py")
            subject = "the kernel tiling choice for the attention path"
            LIB.append_ledger(hr.root, SID, None, {
                "v": 1, "id": "d-tiling-auth", "subject": subject, "chosen": "ask", "escalated_to_user": True,
                "user_only_reason": "authorization", "escalation_evidence": EVIDENCE,
                "no_pipeline_reason": "there is nothing to compare for an approval"})
            ti = {"questions": [{"header": "Tiling", "question": "Approve %s (d-tiling-auth)?" % subject, "multiSelect": False,
                                 "options": [{"label": "Yes", "description": ""}, {"label": "No", "description": ""}]}]}
            rc, out, _err = hr.run({"hook_event_name": "PreToolUse", "tool_name": "AskUserQuestion", "session_id": SID,
                                    "tool_input": ti}, headless=False)
            self.assertEqual(rc, 0)
            hso = out["hookSpecificOutput"]
            self.assertEqual(hso["permissionDecision"], "deny")
            self.assertIn("name no action only the user can approve", hso["permissionDecisionReason"])
            self.assertEqual(out["systemMessage"], LIB.auq_scope_system("engineering-authorization"))
            self.assertNotIn("decide it yourself", out["systemMessage"])


if __name__ == "__main__":
    unittest.main()
