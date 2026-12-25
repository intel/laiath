#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The `step_null_claims` deny names the drifted PASS claim, the changed file and one action; a `covers_wp` claim that
lists its own WP brief as evidence is refused at registration.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_deny_actionable_hg129.py
"""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_claim_covers_gate as T  # noqa: E402
from test_claim_covers_gate import CoversGateBase, Led, OWNER, T0  # noqa: E402
import _claim_schema as S  # noqa: E402

EV = ".laiath/tasks/t1/notes/ev.md"


def _entry(**kw):
    e = {"claim": "the scrub removes every private path", "label": "scrub", "claim_kind": "other", "criticality": "routine",
         "irreversible_downstream": False, "downstream_agent": "implement", "evidence": ["README.md"], "covers_wp": "WP-PR-SCRUB"}
    e.update(kw)
    return e


class TestDeny(CoversGateBase):
    def _led(self, ev_path, text="scrub claim"):
        """c1: a standing plan claim; c270: the bound PASS claim whose evidence file changed after its PASS."""
        self.write(ev_path, "after\n")
        self.yaml_file("t1", "plan-a.yaml", ("plan claim", "implement"))
        self.yaml_file("t1", "main-a.yaml", (text, "implement", "WP-PR-SCRUB"))
        led = Led()
        led.passed("c1", T0, OWNER, downstream="implement", text="plan claim")
        led.passed("c270", T0 + 10, OWNER, downstream="implement", text=text, covers_wp="WP-PR-SCRUB",
                   evidence=[ev_path], evidence_hash={ev_path: "0" * 64})
        return led

    def test_empty_claims_names_drifted_claim_file_and_action(self):
        b = self.brief("t1", "wp/WP-PR-SCRUB.md", "# WP-PR-SCRUB\n## Claims\n")
        res, _ = self.call(self._led(EV), prompt=f"Execute {b}")
        self.assertEqual((res["decision"], res["kind"]), ("deny", "step_null_claims"), res)
        head = res["text"].split("\n")
        self.assertIn(f"claim c270 was PASS but its evidence {EV} changed after the PASS", head[0])
        self.assertTrue(head[1].startswith("NEXT: register a fresh claim (new label, same covers_wp)"), head[1])
        self.assertIn("then cite its id", head[1])
        self.assertNotIn("is a WP brief", head[0])

    def test_brief_as_own_evidence_is_named(self):
        ev = ".laiath/tasks/t1/wp/WP-PR-SCRUB.md"
        led = self._led(ev)
        b = self.brief("t1", "wp/WP-PR-SCRUB.md", "# WP-PR-SCRUB\n## Claims\nc270\n")     # written after the ledger: the brief is the evidence file
        res, _ = self.call(led, prompt=f"Execute {b}")
        self.assertEqual((res["decision"], res["kind"]), ("deny", "step_null_claims"), res)
        head = res["text"].split("\n")
        self.assertIn(f"claim c270 was PASS but its evidence {ev} changed", head[0])
        self.assertIn(f"{ev} is a WP brief: citing a claim under its ## Claims edits it", res["text"])
        self.assertIn("is not the brief you cite it in", head[1])
        self.assertIn("evidence drifted: " + ev, res["text"])

    def test_plan_claim_file_drift_is_not_told_to_wait(self):
        """Deny 1 of the session: the plan text's PASS drifted; the old text said `let the open audit or fix finish`."""
        self.write(EV, "after\n")
        self.yaml_file("t1", "plan-a.yaml", ("scrub claim", "implement", "WP-PR-SCRUB"))
        led = Led()
        led.passed("c270", T0, OWNER, downstream="implement", text="scrub claim", covers_wp="WP-PR-SCRUB",
                   evidence=[EV], evidence_hash={EV: "0" * 64})
        res, _ = self.call(led, prompt="Execute tasks/t1/wp/WP-PR-SCRUB.md")
        self.assertEqual((res["decision"], res["kind"]), ("deny", "step_null_claims"), res)
        self.assertIn(f"claim c270 was PASS but its evidence {EV} changed", res["text"].split("\n")[0])
        self.assertIn("lost standing", res["text"])
        self.assertNotIn("let the open audit or fix finish", res["text"])

    def test_hook_message_stays_in_limits_with_action_inline(self):
        ev = ".laiath/tasks/t1/wp/WP-PR-SCRUB.md"
        led = self._led(ev)
        b = self.brief("t1", "wp/WP-PR-SCRUB.md", "# WP-PR-SCRUB\n## Claims\nc270\n")
        res, _ = self.call(led, prompt=f"Execute {b}")
        fitted = S.fit_message(res["text"], "claim-step-gate", "step_null_claims", self.root)
        self.assertLessEqual(len(fitted), 8500)
        self.assertTrue(all(len(x.encode("utf-8")) < 500 for x in fitted.split("\n")))
        self.assertIn("c270", fitted.split("\n")[0])
        self.assertIn("register a fresh claim", fitted.split("\n")[1])


class TestRegistrationLint(unittest.TestCase):
    def test_own_brief_evidence_refused(self):
        for ev in (".laiath/tasks/t1/wp/WP-PR-SCRUB.md", "wp/WP-PR-SCRUB.md:12", "tasks/t1/fix/WP-PR-SCRUB.md"):
            probs = S.validate_claim(_entry(evidence=["README.md", ev]))
            hit = [p for p in probs if "lists its own WP brief" in p]
            self.assertEqual(len(hit), 1, (ev, probs))
            self.assertIn(ev.rsplit(":", 1)[0] if ev.endswith(":12") else ev, hit[0])
            self.assertIn("name a file other than the brief as evidence", hit[0])
            self.assertEqual(S.problem_kind(hit[0]), "entry")

    def test_wildcard_token_and_clean_entries(self):
        self.assertTrue(any("lists its own WP brief" in p for p in S.validate_claim(
            _entry(covers_wp="WP-PR-*", evidence=["wp/WP-PR-SCRUB.md"]))))
        self.assertFalse(any("lists its own WP brief" in p for p in S.validate_claim(_entry())))
        self.assertFalse(any("lists its own WP brief" in p for p in S.validate_claim(
            _entry(evidence=["wp/WP-OTHER.md", "cmd:cat wp/WP-PR-SCRUB.md"]))))
        no_cov = _entry(evidence=["wp/WP-PR-SCRUB.md"])
        del no_cov["covers_wp"]
        self.assertFalse(any("lists its own WP brief" in p for p in S.validate_claim(no_cov)))


class TestDenyTextsNameNextAction(unittest.TestCase):
    """The three launch/registration denies end in one literal next action."""

    # HOOK-CHANGE-TRIAGE 2026-12-24: new assertions pinning the entry/round/prompt_mismatch next actions; verdict: ADDED.
    def _fix(self, kind):
        return S.schema()["deny_text"][kind][1]

    def test_prompt_mismatch_relaunches_once_with_the_prompt(self):
        fix = self._fix("prompt_mismatch")
        self.assertIn("relaunch once with the exact prompt below", fix)

    def test_round_reports_not_audited(self):
        fix = self._fix("round")
        self.assertIn("report the claim NOT_AUDITED", fix)
        self.assertIn("do not dispatch it again", fix)

    def test_entry_names_field_then_sends_the_named_file(self):
        fix = self._fix("entry")
        self.assertIn("fix the field the detail line names", fix)
        self.assertTrue(fix.index("fix the field") < fix.index("send `CLAIMS-YAML: <path>`"), fix)
        self.assertIn("the detail line names", fix.split("send `CLAIMS-YAML")[1])
        self.assertNotIn("correct", fix)


if __name__ == "__main__":
    unittest.main()
