#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
C6 accepts a claim-gate bypass subject ("claim-gate bypass S<n> for <N> minutes"). `bypass_request` of
`_option_pipeline.py` is the single parser; S0 and S6 are refused (BYPASS_REFUSED_SLICES), minutes run 1..kill_switch_max_ahead_s//60.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_c6_bypass_request.py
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
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import LIB, REPO_ROOT  # noqa: E402

SID = "sess-c6-bypass"
CANON = "claim-gate bypass S4 for 60 minutes"
EVIDENCE = "the claim gate kill switch may be written only by the user through claim_funnel.py flag so an agent must ask"
DECIDE_CLI = os.path.join(REPO_ROOT, ".laiath", "scripts", "decide.py")


def row(subject):
    return {"session_id": SID, "decision": {"id": "d-bypass-x", "subject": subject, "escalated_to_user": True,
                                            "user_only_reason": "authorization", "escalation_evidence": EVIDENCE,
                                            "no_pipeline_reason": "an authorization has no options to compare"}}


def question(text):
    return {"text": text, "labels": ["Yes", "No"], "cls": "A", "lineage": None}


class C6BypassRequest(unittest.TestCase):
    def test_bypass_request_table(self):
        # positive controls: the accepted forms
        self.assertEqual(LIB.bypass_request(CANON), ("S4", 60))
        self.assertEqual(LIB.bypass_request("claim gate bypass S1 for 1 minute"), ("S1", 1))
        self.assertEqual(LIB.bypass_request("Claim-Gate Bypass s2 for 240 minutes"), ("S2", 240))
        # refused slices and out-of-range or malformed forms (the mutated inputs under which the parser answers None)
        for subject in ("claim-gate bypass S6 for 5 minutes", "claim gate bypass S0 for 5 minutes",
                        "claim-gate bypass S4 for 0 minutes", "claim-gate bypass S4 for 241 minutes",
                        "claim-gate bypass S99 for 5 minutes", "claim-gate bypass * for 5 minutes",
                        "claim-gate bypass for 5 minutes", "", None):
            with self.subTest(subject=subject):
                self.assertIsNone(LIB.bypass_request(subject))
        self.assertEqual(LIB.BYPASS_REFUSED_SLICES, ("S0", "S6"))

    def test_c6_path_and_escalation_valid(self):
        self.assertTrue(LIB.c6_authorization_ok(CANON, question(CANON)["text"]))
        self.assertTrue(LIB.c6_authorization_ok(CANON))
        q = question(CANON + " (d-bypass-x)?")
        self.assertIsNone(LIB.escalation_valid(row(CANON), q, {}, None, SID))
        bad = "claim-gate bypass S4 for 241 minutes"
        self.assertEqual(LIB.escalation_valid(row(bad), question(bad + " (d-bypass-x)?"), {}, None, SID),
                         "engineering-authorization")

    def test_decide_warning_names_the_form(self):
        spec = importlib.util.spec_from_file_location("decide_under_test_bypass", DECIDE_CLI)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        def dec(subject):
            return {"id": "d-bypass-x", "subject": subject, "escalated_to_user": True, "user_only_reason": "authorization"}

        self.assertIsNone(mod.c6_warning(LIB, dec(CANON)))
        warn = mod.c6_warning(LIB, dec("claim-gate bypass S6 for 5 minutes"))
        self.assertIsNotNone(warn)
        self.assertIn("claim-gate bypass", warn)
        self.assertIn("S0 and S6 refused", warn)
        self.assertIn("claim-gate bypass", LIB._ACCEPTED_ACTIONS)
        self.assertIn("S6", LIB._ACCEPTED_ACTIONS)

    def test_authorization_question_has_no_label_shape_check(self):
        # An authorization escalation takes any option labels (no supply-label shape check, by design:
        # `escalation_valid` applies C9 only to a class-U record). The claim-bypass subset is enforced by `claim-bypass-approval.py:66-75,138-146`.
        # Revisit trigger: an authorization question with a non-approve label reaches the user and the user reports it.
        q = dict(question(CANON + " (d-bypass-x)?"), labels=["Yes", "No"])
        self.assertIsNone(LIB.escalation_valid(row(CANON), q, {}, None, SID))
        q = dict(question(CANON + " (d-bypass-x)?"), labels=["Confirm", "Re-measure"])
        self.assertEqual(LIB.escalation_valid(row(CANON), q, {}, None, SID), "auth-options")      # P7b F8: one approve and one decline label

    def test_authorization_question_with_recommended_label_is_denied(self):
        # `question_gate` (`_option_pipeline.py:715-716`): a user-only question has no recommended answer, an authorization one included.
        root = tempfile.mkdtemp(prefix="c6-bypass-")
        self.addCleanup(shutil.rmtree, root, True)
        with open(os.path.join(root, "ledger.jsonl"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(row(CANON)) + "\n")

        def gate(labels):
            q = dict(question(CANON + " (d-bypass-x)?"), labels=labels)
            return LIB.question_gate([q], root, SID, {}, "main", "auq")

        g = gate(["Yes (Recommended)", "No"])
        self.assertEqual((g["result"], g["why"], g["ids"]), ("deny", "recommended-on-escalation", ["d-bypass-x"]))
        # positive control: the same question without the label is allowed
        g = gate(["Yes", "No"])
        self.assertEqual((g["result"], g["why"], g["ids"]), ("allow", None, ["d-bypass-x"]))

class HostKeyAndApprovalsList(unittest.TestCase):
    # HOOK-CHANGE-TRIAGE 2026-12-29: _option_pipeline.py gains the host key / known_hosts action noun and decide.py gains approvals-list; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff; action: test added.
    def test_host_key_change_is_an_accepted_action(self):
        legal = ("May I add the box host key to known_hosts?", "May I run ssh-keyscan and add the host key?")
        refused = ("Should I rename the known hosts helper?", "May I add a key to the dict?")
        for t in legal:
            self.assertTrue(LIB.auth_action_named(t), t)
        for t in refused:                                   # positive control: ordinary engineering text stays unnamed
            self.assertFalse(LIB.auth_action_named(t), t)
        self.assertIn("known_hosts", LIB._ACCEPTED_ACTIONS)

    def test_approvals_list_prints_only_approved_authorizations(self):
        import argparse
        import contextlib
        import io
        spec = importlib.util.spec_from_file_location("decide_under_test_approvals", DECIDE_CLI)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        root = os.path.join(tempfile.mkdtemp(prefix="appr-list-"), ".option-pipeline")
        self.addCleanup(shutil.rmtree, os.path.dirname(root), True)
        os.makedirs(root)

        def dec(did, answer, reason="authorization"):
            d = {"id": did, "subject": "May I do %s?" % did, "escalated_to_user": True, "user_only_reason": reason,
                 "resolved_by": "user", "user_answer": answer}
            return json.dumps({"v": 1, "ts": "2026-12-29T01:02:03Z", "session_id": SID, "decision": d}) + "\n"

        with open(os.path.join(root, "ledger.jsonl"), "w", encoding="utf-8") as fh:
            fh.write(dec("ok-one", "Allow") + dec("declined-one", "Cancel") + dec("cred-one", "Allow", "credential") + dec("maybe-one", "Maybe later"))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = mod.cmd_approvals_list(argparse.Namespace(hooks_dir=None, root=root, session=SID))
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("ok-one | May I do ok-one? | 2026-12-29", text)
        self.assertNotIn("declined-one", text)                   # declined answer
        self.assertNotIn("maybe-one", text)                    # no approve word
        self.assertNotIn("cred-one", text)                     # not an authorization record
        self.assertLessEqual(len(text.splitlines()), 20)


if __name__ == "__main__":
    unittest.main()
