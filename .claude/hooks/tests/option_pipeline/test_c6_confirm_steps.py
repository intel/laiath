#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
C6 step path (HG-013, HG-014): an authorization escalation record whose subject begins with the escalation form of a
user-confirm step of the stage order ("user-confirm platform-confirm" or "user-confirm roadmap-confirm", the ids
`stage_io.py order --user-confirm` exports) passes check C6. Free text that only mentions the roadmap or the platform profile
after a confirm, approve, accept or ok word names no step (R2-sfixopt-1): such a question is an engineering choice.

The two subjects are the live ones of a run whose platform and roadmap confirm questions were denied as
`engineering-authorization` although both steps are the user's by the stage order. The list has one owner,
`USER_CONFIRM_STEPS` of `_option_pipeline.py`; the last test pins every id of it to a step of `stage_io.py order --brief`
whose text names a confirm, and when `stage_io.py order --user-confirm` exists, the pair (stage, id) set equals its export.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_c6_confirm_steps.py
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import LIB, REPO_ROOT  # noqa: E402

SID = "sess-c6-steps"
EVIDENCE = "the platform and the roadmap are the user's own sign-off steps of the stage order and no agent may give them"


def row(did, subject, reason="authorization"):
    return {"session_id": SID, "decision": {"id": did, "subject": subject, "escalated_to_user": True, "user_only_reason": reason,
                                            "escalation_evidence": EVIDENCE,
                                            "no_pipeline_reason": "a sign-off step has no options to compare"}}


def question(text):
    return {"text": "Ask " + text, "labels": ["Yes", "No"], "cls": "A", "lineage": None}


class C6ConfirmSteps(unittest.TestCase):
    def valid(self, subject, qtext=None):
        return LIB.escalation_valid(row("d-confirm-x", subject), question(qtext or subject + " (d-confirm-x)?"), {}, None, SID)

    def test_platform_profile_confirm_passes_c6(self):
        self.assertIsNone(self.valid("user-confirm platform-confirm: confirm the declared platform profile"))

    def test_roadmap_confirm_passes_c6(self):
        self.assertIsNone(self.valid("user-confirm roadmap-confirm: confirm the roadmap for the epic before the stages start"))

    def test_free_text_mention_of_a_step_object_names_no_step(self):
        # R2-sfixopt-1 (review R1-srev-2): engineering questions that mention the roadmap or the platform profile after a
        # confirm, approve, accept or ok word passed C6 through the free-text route; only the escalation form names a step now
        for subject in ("Should we approve the roadmap change that moves WP3 before WP2?",
                        "OK to drop the flaky perf case from the roadmap?",
                        "Which quant should we accept for the roadmap milestone?",
                        "confirm the declared platform profile",
                        "Confirm the roadmap for the epic before the stages start"):
            with self.subTest(subject=subject):
                self.assertFalse(LIB.c6_authorization_ok(subject))
                self.assertIsNone(LIB.user_confirm_step_named(subject))
                self.assertEqual(self.valid(subject), "engineering-authorization")

    def test_escalation_form_counts_only_in_the_record_subject(self):
        # the step route reads the decision subject; a question text that carries the form does not make an engineering subject pass
        self.assertEqual(self.valid("Which quant should we accept for the roadmap milestone",
                                    "user-confirm roadmap-confirm: which quant should we accept (d-confirm-x)?"),
                         "engineering-authorization")
        self.assertFalse(LIB.c6_authorization_ok("Which quant should we accept for the roadmap milestone",
                                                 "user-confirm roadmap-confirm: which quant should we accept?"))

    def test_action_nouns_of_the_list_still_pass_c6(self):
        # the authorization nouns that C6 read before the step path are unchanged
        self.assertIsNone(self.valid("May I push the release branch to the remote"))
        self.assertTrue(LIB.c6_authorization_ok("approve landing?"))

    def test_bare_confirm_verb_names_no_step(self):
        for subject in ("confirm the parser change for the lexer", "confirm the kernel tiling choice for the GEMM",
                        "please confirm the design of the readout surface"):
            with self.subTest(subject=subject):
                self.assertEqual(self.valid(subject), "engineering-authorization")

    def test_code_noun_after_the_step_object_names_no_step(self):
        self.assertEqual(self.valid("confirm the platform profile parser handles iGFX boxes"), "engineering-authorization")

    def test_step_object_without_a_confirm_frame_names_no_step(self):
        self.assertEqual(self.valid("which platform profile should the build use for the box"), "engineering-authorization")

    def test_step_helper_returns_the_step_id(self):
        self.assertEqual(LIB.user_confirm_step_named("user-confirm platform-confirm: the declared platform profile"), "S1")
        self.assertEqual(LIB.user_confirm_step_named("user-confirm roadmap-confirm"), "S5")
        self.assertIsNone(LIB.user_confirm_step_named("approve the roadmap"))
        self.assertIsNone(LIB.user_confirm_step_named("confirm the roadmapping code path"))

    def test_escalation_form_of_the_stage_order_export_passes_c6(self):
        # the form `stage_io.py order --user-confirm` prints: a subject that begins "user-confirm <id>"
        self.assertIsNone(self.valid("user-confirm platform-confirm: does the measured box hold for this run"))
        self.assertIsNone(self.valid("user-confirm roadmap-confirm: may the five stages of the epic start now"))
        self.assertEqual(self.valid("does the measured box hold for this run"), "engineering-authorization")
        self.assertEqual(LIB.user_confirm_step_named("user-confirm roadmap-confirm"), "S5")
        self.assertIsNone(LIB.user_confirm_step_named("user-confirm platform-confirmation-parser"))
        self.assertIsNone(LIB.user_confirm_step_named("the user-confirm platform-confirm step was renamed"))

    def _stage_io(self, *args):
        p = subprocess.run([sys.executable, "-I", os.path.join(REPO_ROOT, ".laiath", "scripts", "stage_io.py"), "order", *args],
                           capture_output=True, text=True, timeout=30, cwd=REPO_ROOT)
        return p

    def test_user_confirm_steps_equal_the_stage_order_export_when_it_exists(self):
        p = self._stage_io("--user-confirm")
        if p.returncode != 0:
            self.skipTest("stage_io.py has no --user-confirm export in this tree; the constant is the single owner")
        exported = {(m.group(2), m.group(1)) for m in re.finditer(r"^USER-CONFIRM (\S+) (\S+) ", p.stdout, re.M)}
        self.assertEqual(exported, {(s, c) for s, c, _n in LIB.USER_CONFIRM_STEPS})

    def test_user_confirm_steps_are_steps_of_the_stage_order(self):
        p = self._stage_io("--brief")
        self.assertEqual(p.returncode, 0, p.stderr)
        lines = {m.group(1): m.group(0) for m in re.finditer(r"^(S\d+[a-z]?) .*$", p.stdout, re.M)}
        self.assertTrue(LIB.USER_CONFIRM_STEPS)
        for sid, _cid, name in LIB.USER_CONFIRM_STEPS:
            with self.subTest(step=sid):
                if sid.startswith("R"):         # a pr-review stage: the default order does not print it, the `--user-confirm` export test covers it
                    self.assertTrue(name.endswith("confirm"), name)
                    continue
                self.assertIn(sid, lines, "USER_CONFIRM_STEPS names a step id the stage order does not print")
                self.assertIn("confirm", lines[sid].lower(), "the stage order step %s names no confirm" % sid)
                self.assertTrue(name.endswith("confirm"), name)


if __name__ == "__main__":
    unittest.main()
