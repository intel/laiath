# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Decision/question source-audit fixes: narrow user pause, S5 tail reach, C6 on the question text, authorization
option shape, no R5 release, subagent cap 4, prose-with-record regression. Runnable directly."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import LIB  # noqa: E402

SID = "sess-decision-source"
EVIDENCE = "only the user may approve a push to the shared remote and no agent can decide it"


def esc_row(root, did, subject, reason="authorization"):
    import json
    d = {"id": did, "subject": subject, "escalated_to_user": True, "user_only_reason": reason,
         "escalation_evidence": EVIDENCE, "no_pipeline_reason": "an approval has no option set to compare"}
    os.makedirs(root, exist_ok=True)
    with open(LIB.ledger_path(root), "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"session_id": SID, "decision": d}) + "\n")


def gq(text, labels=("Allow", "Cancel")):
    return {"questions": [{"header": "Ask", "question": text, "multiSelect": False,
                           "options": [{"label": lab, "description": ""} for lab in labels]}]}


class DecisionSource(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.addCleanup(self.tmp.cleanup)

    def _gate(self, ti, medium="auq"):
        return LIB.question_gate(LIB.gate_questions(ti), self.root, SID, {}, "main", medium)

    def test_pause(self):
        R = LIB.USER_PAUSE_RE
        self.assertTrue(R.search("pause here and need a fix in your opinion?"))
        self.assertTrue(R.search("Pause."))
        self.assertFalse(R.search("pause the benchmark run"))
        self.assertFalse(R.search("hold on to the old value"))

    def test_tail(self):
        q = "Which log level do you want?"
        filler = ["Status line %d done." % i for i in range(11)]
        msg = "\n".join(filler[:4] + [q] + filler[4:11])           # 7 lines after the question: line 8 from the end
        self.assertEqual(len(msg.split("\n")), 12)
        self.assertTrue(LIB.s5_matches(msg))
        fenced = "\n".join(filler[:4] + ["```", q, "```"] + filler[4:11])
        self.assertFalse(LIB.s5_matches(fenced))

    def test_c6(self):
        esc_row(self.root, "d-src-push", "May I push the origin main branch?")
        g = self._gate(gq("d-src-push May I proceed with the origin main branch?"))
        self.assertEqual((g["result"], g["why"]), ("deny", "engineering-authorization"))
        g = self._gate(gq("d-src-push May I push to origin/main branch?"))
        self.assertEqual((g["result"], g["why"]), ("allow", None))
        # a reworded subject with the same question text stays denied
        esc_row(self.root, "d-src-push2", "May I push the origin main branch now?")
        g = self._gate(gq("d-src-push2 May I proceed with the origin main branch?"))
        self.assertEqual(g["why"], "engineering-authorization")
        # the subject forms stay: default call keeps the old behaviour, question_only keeps the user-confirm step form
        self.assertTrue(LIB.c6_authorization_ok("May I push the origin main branch?", "proceed?"))
        self.assertFalse(LIB.c6_authorization_ok("May I push the origin main branch?", "proceed?", question_only=True))
        step = LIB.USER_CONFIRM_STEPS[0][1]
        self.assertTrue(LIB.c6_authorization_ok("user-confirm %s now" % step, "", question_only=True))

    def test_authopts(self):
        esc_row(self.root, "d-src-ok", "May I push the origin main branch?")
        ok = self._gate(gq("d-src-ok May I push to origin/main branch?", ("Allow", "Cancel")))
        self.assertEqual(ok["why"], None)
        bad = self._gate(gq("d-src-ok May I push to origin/main branch?", ("Option A", "Option B")))
        self.assertEqual((bad["result"], bad["why"]), ("deny", "auth-options"))
        self.assertIn("auth-options", LIB._SCOPE_HEADS)
        esc_row(self.root, "d-src-byp", "May I switch on the claim-gate bypass S3 for 30 minutes?")
        byp = self._gate(gq("d-src-byp May I switch on the claim-gate bypass S3 for 30 minutes?", ("Allow", "Cancel")))
        self.assertEqual(byp["why"], None)

    def test_r5(self):
        st = LIB.empty_state()
        res = [LIB.auq_decide(st, "lq-0000000000000000", "D", True, True) for _ in range(5)]
        self.assertEqual([(r["action"], r["released_by"], r["rule"]) for r in res], [("deny", "none", "R8")] * 5)
        self.assertEqual(st["session"]["pipeline_releases"], 0)

    def test_subcap(self):
        st = LIB.empty_state()
        outs = []
        for w in ("threshold", "cache size", "log level", "port", "timeout"):
            sent = "which %s?" % w
            outs.append(LIB.subagent_stop_decide(st, "agent-src", [(sent, {"result": "deny", "why": "out-of-scope"})]))
        self.assertEqual([o["action"] for o in outs], ["block"] * 4 + ["allow"])
        self.assertEqual(outs[4]["released_by"], "cap")

    def test_f6(self):
        # a prose question citing a non-escalated record is out-of-scope; with an escalated record it is judged like an AUQ
        import json
        with open(LIB.ledger_path(self.root), "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"session_id": SID, "decision": {"id": "d-src-plain", "subject": "May I push the origin main branch?",
                                                                 "escalated_to_user": False}}) + "\n")
        q = {"questions": [{"header": "Ask", "question": "d-src-plain May I push to origin/main branch?", "multiSelect": False, "options": []}]}
        g = LIB.question_gate(LIB.gate_questions(q), self.root, SID, {}, "main", "prose")
        self.assertEqual((g["result"], g["why"]), ("deny", "out-of-scope"))
        esc_row(self.root, "d-src-esc", "May I push the origin main branch?")
        q["questions"][0]["question"] = "d-src-esc May I push to origin/main branch?"
        g = LIB.question_gate(LIB.gate_questions(q), self.root, SID, {}, "main", "prose")
        self.assertEqual((g["result"], g["why"]), ("allow", None))


if __name__ == "__main__":
    unittest.main()
