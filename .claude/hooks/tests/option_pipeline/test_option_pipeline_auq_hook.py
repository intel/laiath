#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Subprocess tests for `option-pipeline-auq.py` (design v2 sections 5.1, 5.2, 5.7, 6, 7, 8; plan task T6, AskUserQuestion half).

Each test drives the hook as the platform does (`python -I -S <hook>`, PreToolUse payload on stdin) against the
18 historical denials (`auq_denials.json`), the synthetic cases (`synthetic_auq.json`: U, N, A, flood, state, ids)
and error, bypass and fault paths. State, events and records live in a scratch `CLAUDE_PROJECT_DIR`. Every event
the hook writes is validated against the event schema.

Run with:
    python3 .claude/hooks/tests/option_pipeline/test_option_pipeline_auq_hook.py -v
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_option_pipeline_auq_hook.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import (  # noqa: E402
    HOOKS_DIR, LIB, REF, REPO_ROOT, HookRunner, access_probe_for, fx, valid_record, write_record)
from _hookharness import load_hook  # noqa: E402  (imports a hook file as a module from the snapshot of .claude/hooks/)

HOOK = "option-pipeline-auq.py"
BYPASS_NAME = "OPTION_PIPELINE_BYPASS"
NO_ANSWERER = "no answerer exists in this run: if the call returns no answer, take the safest R0 option and record it"


def payload(tool_input, sid="sess-auq", **extra):
    p = {"hook_event_name": "PreToolUse", "tool_name": "AskUserQuestion", "session_id": sid, "tool_input": tool_input}
    p.update(extra)
    return p


def hso(out):
    return (out or {}).get("hookSpecificOutput") or {}


ESC_EVIDENCE = "the value exists only on the user's machine and no agent can read or derive it"


def escalate(hr, dec_id, subject, reason="credential", sid="sess-auq", evidence=ESC_EVIDENCE, **extra):
    """Ledger row of a valid escalation record (design 17 C1-C4) for `subject`."""
    dec = {"v": 1, "id": dec_id, "subject": subject, "chosen": "ask", "escalated_to_user": True,
           "escalation_evidence": evidence, "no_pipeline_reason": "a user-only value has no options to compare"}
    if reason is not None:
        dec["user_only_reason"] = reason
    if reason in LIB.CLASS_U_REASONS:
        dec["access_probe"] = access_probe_for(reason, subject)       # (C10)
    dec.update(extra)
    LIB.append_ledger(hr.root, sid, None, dec)


def q1(text, labels=("Yes", "No"), header="Ask"):
    return {"questions": [{"header": header, "question": text, "multiSelect": False,
                           "options": [{"label": lab, "description": ""} for lab in labels]}]}


def open_faults(hr, hook):
    """The open-mode records of `hook` in the fault log of `hr` (the proof the fault happened, now that open mode prints nothing)."""
    try:
        with open(hr.err_log, encoding="utf-8") as fh:
            recs = [json.loads(ln) for ln in fh if ln.strip()]
    except FileNotFoundError:
        return []
    return [r for r in recs if r.get("hook") == hook and r.get("mode") == "open"]


class AuqBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = self.tmp.name
        self.addCleanup(self.tmp.cleanup)
        self.hr = HookRunner(self.base, hook=HOOK)

    def events(self, **match):
        evs = self.hr.events()
        for e in evs:
            self.assertEqual(LIB.check_event(e), [], e)
        return [e for e in evs if all(e.get(k) == v for k, v in match.items())]

    def put_state(self, sid, state):
        os.makedirs(os.path.join(self.hr.root, "gate"), exist_ok=True)
        with open(self.hr.state_file(sid), "w", encoding="utf-8") as fh:
            if isinstance(state, str):
                fh.write(state)
            else:
                json.dump(state, fh)

    def assertDeny(self, res):
        rc, out, err = res
        self.assertEqual(rc, 0)
        self.assertIsNotNone(out, "expected a deny")
        self.assertEqual(hso(out)["hookEventName"], "PreToolUse")
        self.assertEqual(hso(out)["permissionDecision"], "deny")
        self.assertTrue(hso(out)["permissionDecisionReason"])
        self.assertTrue(out["systemMessage"])
        return hso(out)["permissionDecisionReason"]

    def assertAllow(self, res, context=None):
        rc, out, err = res
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        if out is None:
            self.assertIsNone(context)
            return None
        self.assertNotEqual(hso(out).get("permissionDecision"), "deny")
        ctx = hso(out).get("additionalContext")
        if context is not None:
            self.assertIn(context, ctx)
        return ctx


class InteractiveBehaviour(AuqBase):
    """F-9: an interactive question (class C or D) is allowed only when it cites the d- id of an escalation record."""

    def _escalate(self, hr, dec_id, reason="credential", sid="sess-auq", subject="release token needed from the user"):
        escalate(hr, dec_id, subject, reason=reason, sid=sid)

    def test_every_fixture_question_is_denied_with_the_closed_list(self):
        for c in fx("auq_denials.json")["cases"]:
            hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
            reason = self.assertDeny(hr.run(payload(c["tool_input"]), headless=False))
            for kind in ("credential", "secret", "resource-access", "authorization"):
                self.assertIn(kind, reason, c["id"])
            self.assertIn("decide.py record", reason, c["id"])
            self.assertIn("--escalate", reason, c["id"])
            if "(Recommended)" not in json.dumps(c["tool_input"]):
                self.assertIn("decide it and record it", reason, c["id"])      # F-5
            evs = hr.events()
            self.assertEqual(len(evs), len(c["tool_input"]["questions"]), c["id"])          # one event per question
            for e in evs:
                self.assertEqual((e["stage"], e["action"], e["released_by"]), ("S1", "deny", "none"), c["id"])

    def test_r1_op1_2_valid_record_with_recommended_label_denied(self):
        # reverses design 17 row 4 (UD-6): a valid record plus a (Recommended) label is DENIED (reason
        # recommended-on-escalation): a user-only question has no recommended answer. Without the label the same question is allowed.
        hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        self._escalate(hr, "d-need-token")
        # a class-U question offers one supply option plus decline options, never a menu of values
        ti = {"questions": [{"question": "Which release token is needed from the user (d-need-token)?", "options": [
            {"label": "I'll provide the token (Recommended)", "description": "a"}, {"label": "Skip", "description": "b"}]}]}
        self.assertDeny(hr.run(payload(ti), headless=False))
        self.assertEqual(self.events()[-1]["outcome"], "scope-deny:recommended-on-escalation")
        plain = {"questions": [{"question": "Which release token is needed from the user (d-need-token)?", "options": [
            {"label": "I'll provide the token", "description": "a"}, {"label": "Skip", "description": "b"}]}]}
        self.assertAllow(hr.run(payload(plain), headless=False))
        e = self.events()[-1]
        self.assertEqual((e["action"], e["key"], e["escalated_to_user"]), ("allow", "d-need-token", True))
        self.assertTrue(e["outcome"].startswith("scope-allow:"), e["outcome"])
        # the same holds in a headless run (no answerer: the allow carries the no-answerer context)
        hh = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        self._escalate(hh, "d-need-token")
        self.assertDeny(hh.run(payload(ti), headless=True))
        self.assertEqual(self.events()[-1]["outcome"], "scope-deny:recommended-on-escalation")
        # HOOK-CHANGE-TRIAGE: the allowed-question context of a headless run used to tell the agent to take the safest R0 option when the
        # call returns no answer, and this credential record's question was expected to carry that text; for a credential, secret or
        # authorization record the context now says to print `INFRA-ABORT user-only <kind> <d-id>` and end the run, because nobody can
        # answer it and the agent must not choose for the user; verdict: TEST-WRONG; evidence: _option_pipeline.py AUQ_USER_ONLY and
        # auq_context; action: the assertion expects the blocked line and no R0 text.
        ctx = self.assertAllow(hh.run(payload(plain), headless=True), "INFRA-ABORT user-only credential d-need-token")
        self.assertNotIn("safest R0", ctx)
        self.assertTrue(self.events()[-1]["outcome"].startswith("scope-allow:"))
        # control: with no record the label picks the `recommended` deny text
        hn = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        reason = self.assertDeny(hn.run(payload(ti), headless=False))
        self.assertIn("you already decided", reason)
        self.assertEqual(self.events()[-1]["outcome"], "scope-deny:recommended")
        # control: a cited record that fails another check keeps its own reason, the label does not replace it
        hm = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        self._escalate(hm, "d-need-token", subject="the signing certificate passphrase for the installer")
        self.assertDeny(hm.run(payload(ti), headless=False))
        self.assertEqual(self.events()[-1]["outcome"], "scope-deny:subject-mismatch")

    def test_allow_supply_label_gate_behaviour(self):
        """E40 security: `Allow` is a supply label for a credential record, yet a (Recommended) mark on it is still denied, two supply
        routes are still refused, and a credential-word question with Allow/Cancel under an authorization record is a kind-shape deny."""
        hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        self._escalate(hr, "d-need-token")

        def q(*labels):
            return {"questions": [{"question": "Which release token is needed from the user (d-need-token)?",
                                   "options": [{"label": x, "description": "a"} for x in labels]}]}
        self.assertAllow(hr.run(payload(q("Allow", "Cancel")), headless=False))
        self.assertTrue(self.events()[-1]["outcome"].startswith("scope-allow:"))
        hr2 = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        self._escalate(hr2, "d-need-token")
        self.assertDeny(hr2.run(payload(q("Allow (Recommended)", "Cancel")), headless=False))
        self.assertEqual(self.events()[-1]["outcome"], "scope-deny:recommended-on-escalation")
        for labels in (("Allow", "Provide the token", "Cancel"), ("Allow all and continue", "Use conda"), ("Allowed list", "Cancel")):
            h = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
            self._escalate(h, "d-need-token")
            self.assertDeny(h.run(payload(q(*labels)), headless=False))
            self.assertEqual(self.events()[-1]["outcome"], "scope-deny:technical-choice-mixed", labels)
        ha = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        self._escalate(ha, "d-need-token", reason="authorization", subject="release token needed from the user")
        self.assertDeny(ha.run(payload(q("Allow", "Cancel")), headless=False))        # an authorization record never covers the credential shape
        self.assertTrue(self.events()[-1]["outcome"].startswith("scope-deny:"))

    def test_recommended_label_on_valid_record_is_denied(self):
        """a question that passes every escalation check but marks an option (Recommended) is denied with reason
        recommended-on-escalation; the deny text says a user-only question has no recommended answer. Archive shape: the two
        user-confirm authorization questions of one call, each with a (Recommended) option."""
        hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        escalate(hr, "d-plat-ok", "user-confirm platform-confirm: confirm the declared platform profile", reason="authorization",
                 evidence="the platform profile is the user's own hardware and only the user can confirm it")
        ti = {"questions": [{"question": "user-confirm platform-confirm: confirm the declared platform profile (d-plat-ok)?",
                             "options": [{"label": "Confirm (Recommended)", "description": "a"},
                                         {"label": "Cancel", "description": "b"}]}]}
        reason = self.assertDeny(hr.run(payload(ti), headless=False))
        self.assertIn("has no recommended answer", reason)
        self.assertNotIn("you already decided", reason)
        e = self.events()[-1]
        self.assertEqual((e["action"], e["key"], e["outcome"]), ("deny", "d-plat-ok", "scope-deny:recommended-on-escalation"))
        self.assertNotIn("d-plat-ok", hr.state("sess-auq").get("esc_used") or {})    # a denied question does not use its id
        ti["questions"][0]["options"][0]["label"] = "Confirm"
        self.assertAllow(hr.run(payload(ti), headless=False))
        self.assertTrue(self.events()[-1]["outcome"].startswith("scope-allow:"))
        # the gate itself: AUQ medium only (a prose question has no labels)
        g = LIB.question_gate(LIB.gate_questions({"questions": [dict(ti["questions"][0], options=[
            {"label": "Confirm (Recommended)", "description": "a"}, {"label": "Cancel", "description": "b"}])]}),
            hr.root, "sess-auq", {}, "main", "auq")
        self.assertEqual((g["result"], g["why"]), ("deny", "recommended-on-escalation"))

    def test_cited_escalation_record_allows_the_question(self):
        hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        self._escalate(hr, "d-need-token")
        menu = {"questions": [{"question": "I need the release token from the user (d-need-token). Which one?", "options": [
            {"label": "Token A", "description": "a"}, {"label": "Token B", "description": "b"}]}]}
        self.assertDeny(hr.run(payload(menu), headless=False))                 # a menu is a choice the agent makes
        self.assertEqual(self.events()[-1]["outcome"], "scope-deny:technical-choice-mixed")
        hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        self._escalate(hr, "d-need-token")
        ti = {"questions": [{"question": "I need the release token from the user (d-need-token). Which one?", "options": [
            {"label": "Paste the release token", "description": "a"}, {"label": "Skip", "description": "b"}]}]}
        self.assertAllow(hr.run(payload(ti), headless=False))
        e = self.events()[0]
        self.assertEqual((e["action"], e["released_by"], e["escalated_to_user"], e["key"]),
                         ("allow", "none", True, "d-need-token"))

    def test_citing_an_id_without_an_escalation_record_is_denied(self):
        hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        dec = {"v": 1, "id": "d-plain", "subject": "A plain decision here", "chosen": "x"}
        LIB.append_ledger(hr.root, "sess-auq", None, dec)
        ti = {"questions": [{"question": "Which one (d-plain)?", "options": [
            {"label": "A", "description": "a"}, {"label": "B", "description": "b"}]}]}
        self.assertDeny(hr.run(payload(ti), headless=False))

    def test_environment_value_other_than_one_is_interactive(self):
        ti = fx("auq_denials.json")["cases"][0]["tool_input"]
        for v in ("0", "true"):
            reason = self.assertDeny(self.hr.run(payload(ti), headless=False, extra_env={"LAIATH_HEADLESS_GOAL": v}))
            self.assertIn("--escalate", reason)

    def test_credential_shape_without_record_is_denied(self):
        # design 17 no question class is released by its shape
        c = {c["id"]: c for c in fx("synthetic_auq.json")["cases"]}["U1i"]
        reason = self.assertDeny(self.hr.run(c["payload"], headless=False))
        self.assertIn("cites no valid escalation record", reason)
        e = self.events()[0]
        self.assertEqual((e["stage"], e["action"], e["released_by"], e["outcome"]),
                         ("S1", "deny", "none", "scope-deny:out-of-scope"))



class HeadlessBehaviour(AuqBase):
    def test_eighteen_denials_headless_denied_every_time_never_released_by_a_count(self):
        # design 17 decision D-cap (plan C.4): no cap release for an out-of-scope question
        for c in fx("auq_denials.json")["cases"]:
            hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
            ti = c["tool_input"]
            lin = c["lineage_v1"]["id"]                                  # oracle: fixture values (class, hint, lineage), not the library
            cls = c["class"]["value"]
            tier, terms = c["hook_hint"]["tier"], c["hook_hint"]["matched_features"]
            for n in (1, 2, 3, 4, 5):
                reason = self.assertDeny(hr.run(payload(ti), headless=True))
                self.assertTrue(reason.startswith("Option pipeline: denied (headless-no-answerer) — no one can answer this question; decide it yourself."), reason[:90])
                self.assertIn("not a configuration error", reason)
                self.assertIn("Asking this question again without a valid escalation record is denied again.", reason)
                self.assertNotIn("After the cap", reason)
                self.assertNotRegex(reason, r"\b\d+/\d+\b")
                self.assertIn("Tier %s" % tier, reason)
                self.assertIn("lineage_id: " + lin, reason)
                self.assertNotIn('"chosen": "rename"', reason)            # the example block lives in the DETAIL file (or behind REF)
                self.assertLessEqual(len(reason.encode()), 1300)
                self.assertTrue(reason.split("\n")[1].startswith("NEXT: "), reason[:200])
                self.assertIn("/laiath:option-pipeline", reason)
                self.assertNotIn(BYPASS_NAME, reason)
                if cls == "C":
                    self.assertIn("This is a consent question: do not ask.", reason, c["id"])
                    self.assertIn("take the most reversible option AND carry out the work", reason, c["id"])
                    self.assertNotIn("safe default", reason, c["id"])
                else:
                    self.assertNotIn("This is a consent question", reason, c["id"])
                for t in terms:
                    self.assertIn(t[len("term:"):], reason, c["id"])
            st = hr.state("sess-auq")
            self.assertEqual(st["lineage_blocks"], {lin: 5}, c["id"])
            self.assertEqual(st["session"]["blocks"], 5, c["id"])
            evs = [e for e in hr.events()]
            self.assertEqual([(e["stage"], e["action"], e["released_by"], e["block_n"]) for e in evs],
                             [("S2", "deny", "none", n) for n in (1, 2, 3, 4, 5)], c["id"])
            for e in evs:
                self.assertEqual(LIB.check_event(e), [], c["id"])
                self.assertEqual((e["headless"], e["subagent"]), (True, False))

    def test_deny_system_message_is_one_plain_sentence(self):
        ti = fx("auq_denials.json")["cases"][1]["tool_input"]
        rc, out, err = self.hr.run(payload(ti), headless=True)
        self.assertEqual(out["systemMessage"], "Option pipeline: a question was stopped because nobody can answer it; decide it yourself.")

    def test_interactive_subagent_out_of_scope_is_denied_without_parent_counters(self):
        ti = fx("auq_denials.json")["cases"][1]["tool_input"]
        reason = self.assertDeny(self.hr.run(payload(ti, agent_id="agent-aaaa1111", agent_type="option-scout"), headless=False))
        self.assertIn("--escalate", reason)
        e = self.events()[0]
        self.assertEqual((e["stage"], e["subagent"], e["headless"], e["action"]), ("S2", True, False, "deny"))
        self.assertIsNone(self.hr.state("sess-auq"))                    # no parent counter is written

    def test_credential_in_headless_without_record_is_denied(self):
        # design 17 the credential shape no longer releases a headless question
        d = {c["id"]: c for c in fx("synthetic_auq.json")["cases"]}
        for cid in ("U1", "U2", "U3"):
            hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
            c = d[cid]
            if cid == "U3":
                self.put_state_for(hr, c["payload"]["session_id"], c["state_before"])
            self.assertDeny(hr.run(c["payload"], headless=True))
            e = [x for x in hr.events()][0]
            self.assertEqual((e["stage"], e["action"], e["released_by"]), ("S2", "deny", "none"), cid)

    def put_state_for(self, hr, sid, state):
        os.makedirs(os.path.join(hr.root, "gate"), exist_ok=True)
        with open(hr.state_file(sid), "w") as fh:
            json.dump(state, fh)

    def test_synthetic_cases_are_all_denied_without_a_record(self):
        # fixture expectations "shape"/"cap"/"nudge" predate design 17 (fixtures are not this task's files): every case
        # with a usable session id is now denied by the scope-first gate; an invalid id still writes nothing
        for c in fx("synthetic_auq.json")["cases"]:
            hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
            p = c["payload"]
            sid = LIB.effective_session_id(p)
            if sid:
                self.put_state_for(hr, sid, copy.deepcopy(c["state_before"]))
            res = hr.run(p, headless=c["env"].get("LAIATH_HEADLESS_GOAL") == "1")
            if sid is None:
                self.assertAllow(res)
                self.assertEqual(hr.events(), [], c["id"])
                self.assertFalse(os.path.exists(os.path.join(hr.root, "gate")), c["id"])
                continue
            self.assertDeny(res)
            e = hr.events()[-1]
            self.assertEqual((e["action"], e["released_by"]), ("deny", "none"), c["id"])

    def test_a1_interactive_subagent_leaves_the_parent_counters_alone(self):
        a1 = {c["id"]: c for c in fx("synthetic_auq.json")["cases"]}["A1"]
        self.put_state(a1["payload"]["session_id"], a1["state_before"])
        self.assertDeny(self.hr.run(a1["payload"], headless=False))
        with open(self.hr.state_file(a1["payload"]["session_id"]), encoding="utf-8") as fh:
            self.assertEqual(json.load(fh), a1["state_before"])

    def test_a3_fallback_and_a2_interactive_subagents_write_no_state(self):
        d = {c["id"]: c for c in fx("synthetic_auq.json")["cases"]}
        self.assertDeny(self.hr.run(d["A3"]["payload"], headless=False))
        self.assertIsNone(self.hr.state("a-agent-cccc3333"))
        self.assertDeny(self.hr.run(d["A2"]["payload"], headless=False))
        self.assertIsNone(self.hr.state("sess-other"))
        self.assertEqual([e["session_id"] for e in self.hr.events()], ["a-agent-cccc3333", "sess-other"])

    def test_reworded_reask_is_a_new_lineage_and_never_released(self):
        d = {c["id"]: c for c in fx("auq_denials.json")["cases"]}
        self.assertDeny(self.hr.run(payload(d["D12"]["tool_input"]), headless=True))
        self.assertDeny(self.hr.run(payload(d["D13"]["tool_input"]), headless=True))
        for _ in range(3):
            self.assertDeny(self.hr.run(payload(d["D12"]["tool_input"]), headless=True))
        self.assertEqual([e["block_n"] for e in self.events()], [1, 1, 2, 3, 4])
        self.assertEqual(self.events(released_by="cap"), [])

    def test_session_has_no_ceiling_release(self):
        out = []
        for i in range(7):
            ti = {"questions": [{"header": "Item-%d" % i, "question": "Which approach for component-%d?" % i, "multiSelect": False,
                                 "options": [{"label": "A", "description": ""}, {"label": "B", "description": ""}]}]}
            out.append(self.hr.run(payload(ti), headless=True))
        self.assertEqual([hso(o).get("permissionDecision") for _rc, o, _e in out], ["deny"] * 7)
        self.assertEqual(self.events(released_by="cap"), [])

    def test_flood_of_lineages_all_denied_bounded_map(self):
        denies = 0
        n = LIB.DENIED_MAX + 6
        for i in range(n):
            ti = {"questions": [{"header": "Item-%d" % i, "question": "Which approach for component-%d?" % i, "multiSelect": False,
                                 "options": [{"label": "A", "description": ""}, {"label": "B", "description": ""}]}]}
            rc, out, err = self.hr.run(payload(ti), headless=True)
            denies += hso(out).get("permissionDecision") == "deny"
        self.assertEqual(denies, n)
        st = self.hr.state("sess-auq")
        self.assertLessEqual(len(st["lineage_blocks"]), LIB.DENIED_MAX)
        self.assertLessEqual(len(st["denied"]), LIB.DENIED_MAX)
        self.assertEqual(st["session"]["blocks"], n)
        self.assertEqual(LIB.validate_state(st), (True, ""))

    def test_no_lineage_call_counts_only_the_session(self):
        ti = {"questions": [{"header": "A", "question": "?", "options": []}]}
        self.assertIsNone(REF.lineage_id(ti))
        self.assertDeny(self.hr.run(payload(ti), headless=True))
        reason = self.assertDeny(self.hr.run(payload(ti), headless=True))
        self.assertNotIn("lineage_id:", reason)
        st = self.hr.state("sess-auq")
        self.assertEqual((st["lineage_blocks"], st["session"]["blocks"]), ({}, 2))
        self.assertEqual([e["block_n"] for e in self.events()], [1, 2])

    def test_fc4_r5_fallback_lineage_has_lr_prefix(self):
        # FC4: a call with no lineage of its own that a pipeline record releases (R5) gets a fallback lineage derived from the
        # record id; its prefix is `lr-`, never the `ld-` of a real decision lineage
        ti = {"questions": [{"header": "A", "question": "?", "options": [{"label": "A", "description": ""},
                                                                         {"label": "B", "description": ""}]}]}
        self.assertIsNone(REF.lineage_id(ti))
        rec = valid_record("pr-fc4-record", "sess-auq", "T1")
        rec["scout"]["candidates"] = [{"id": "a", "summary": "first", "reversibility": "R0"},
                                      {"id": "b", "summary": "second", "reversibility": "R0"}]
        rec["synthesis"]["chosen"] = "a"
        write_record(self.hr.root, rec)                                  # `nolineage__` record: found by its option labels
        # R5 is removed, so the record no longer releases the call: it is denied and no release is logged
        self.assertDeny(self.hr.run(payload(ti), headless=True))
        self.assertEqual(self.events(released_by="pipeline"), [])
        self.assertEqual(self.hr.state("sess-auq")["lineage_releases"], {})
        # the escalated question of a ledger record keeps its `d-` id as the event key, the same id as the ledger row
        hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        escalate(hr, "d-fc4-token", "registry token for the release upload")
        esc = q1("Which registry token for the release upload should I use (d-fc4-token)?", labels=CRED_LABELS)
        # HOOK-CHANGE-TRIAGE: same change as in the test above (the context of an allowed credential question in a headless run); verdict:
        # TEST-WRONG; evidence: _option_pipeline.py auq_context; action: the assertion expects the blocked line instead of the R0 text.
        self.assertAllow(hr.run(payload(esc), headless=True), "INFRA-ABORT user-only credential d-fc4-token")
        ev = self.events(action="allow")[-1]
        self.assertEqual((ev["key"], ev["escalated_to_user"]), ("d-fc4-token", True))
        self.assertEqual([r["decision"]["id"] for r in hr.ledger()], ["d-fc4-token"])
        self.assertTrue(ev["key"].startswith("d-"))

    def test_answers_object_is_ignored(self):
        d = {c["id"]: c for c in fx("synthetic_auq.json")["cases"]}
        for cid in ("N1", "N2"):
            self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
            self.assertDeny(self.hr.run(d[cid]["payload"], headless=True))


class PipelineRelease(AuqBase):
    def test_valid_record_no_longer_releases_r5_removed(self):
        d = fx("auq_denials.json")["cases"]
        t0 = d[1]["tool_input"]
        lin = d[1]["lineage_v1"]["id"]
        write_record(self.hr.root, valid_record("pr-first-record", "sess-auq", "T1", lin), lineage=lin)
        for _ in range(4):
            self.assertDeny(self.hr.run(payload(t0), headless=True))    # denied every time
        self.assertEqual(self.hr.state("sess-auq")["lineage_releases"], {})
        self.assertEqual(self.events(released_by="pipeline"), [])
        for c in d[2:8]:
            ti = c["tool_input"]
            l2 = c["lineage_v1"]["id"]
            write_record(self.hr.root, valid_record("pr-rec-" + c["id"].lower(), "sess-auq", "T1", l2), lineage=l2)
            self.assertDeny(self.hr.run(payload(ti), headless=True))
        self.assertEqual(self.hr.state("sess-auq")["session"]["pipeline_releases"], 0)

    def test_record_of_another_session_or_another_lineage_does_not_release(self):
        d = fx("auq_denials.json")["cases"]
        t0 = d[1]["tool_input"]
        lin = d[1]["lineage_v1"]["id"]
        write_record(self.hr.root, valid_record("pr-other-sess", "sess-else", "T1", lin), lineage=lin)
        write_record(self.hr.root, valid_record("pr-other-lin", "sess-auq", "T1", "lq-0123456789abcdef"),
                     lineage="lq-0123456789abcdef")
        self.assertDeny(self.hr.run(payload(t0), headless=True))
        self.assertEqual([e for e in self.hr.events() if e["released_by"] == "pipeline"], [])

    def test_invalid_record_does_not_release(self):
        case = fx("auq_denials.json")["cases"][1]
        t0 = case["tool_input"]
        lin = case["lineage_v1"]["id"]
        write_record(self.hr.root, {"record_id": "pr-broken-record"}, lineage=lin, raw="{not json")
        self.assertDeny(self.hr.run(payload(t0), headless=True))

    def test_forged_high_counters_never_release(self):
        # design 17 D-cap: a high session counter no longer releases (it was the cap release)
        t0 = fx("auq_denials.json")["cases"][1]["tool_input"]
        st = LIB.empty_state()
        st["session"]["blocks"] = 999
        self.put_state("sess-auq", st)
        self.assertDeny(self.hr.run(payload(t0), headless=True))
        self.assertEqual((self.events()[-1]["action"], self.events()[-1]["released_by"]), ("deny", "none"))
        self.assertEqual(self.hr.state("sess-auq")["session"]["blocks"], 1000)


CRED_LABELS = ("Enter the key in my next message", "Skip for now")
SUB = {"agent_id": "agent-scope0001", "agent_type": "option-scout"}


class ScopeFirst(AuqBase):
    """Design 17 test rows 21, 24, 25, 28-31, 37 and the no-count-release check."""

    def test_r1_w11_20_interactive_main_with_valid_credential_record_is_allowed(self):
        escalate(self.hr, "d-reg-token", "registry token for the release upload")
        ti = q1("Which registry token for the release upload should I use (d-reg-token)?", labels=CRED_LABELS)
        self.assertAllow(self.hr.run(payload(ti), headless=False))
        e = self.events()[-1]
        self.assertEqual((e["stage"], e["action"], e["released_by"], e["escalated_to_user"], e["key"]),
                         ("S1", "allow", "none", True, "d-reg-token"))
        self.assertEqual(self.hr.state("sess-auq")["esc_used"], {"d-reg-token": LIB.gate_lineage(ti)})

    def test_event_carries_gate_lineage_equal_to_state_key(self):
        # BD-9: the event `lineage_id` is the `lq-` of the full call; the gate state is keyed by the lineage with the cited d- ids
        # removed. The event names the state key too (the typed field `gate_lineage`), so an auditor can join them.
        escalate(self.hr, "d-reg-token", "registry token for the release upload")
        ti = q1("Which registry token for the release upload should I use (d-reg-token)?", labels=CRED_LABELS)
        glin = LIB.gate_lineage(ti)
        self.assertNotEqual(glin, LIB.lineage_id(ti))                   # the two lineages differ when an id is cited
        self.assertAllow(self.hr.run(payload(ti), headless=False))
        ev = self.events()[-1]
        self.assertEqual(ev["lineage_id"], LIB.lineage_id(ti))
        self.assertEqual(ev["gate_lineage"], LIB.gate_lineage(ti))
        self.assertEqual(LIB.check(ev, "event"), [])
        self.assertFalse(any(f.startswith("gate_lineage:") for f in ev["matched_features"]))   # the field replaces the feature
        self.assertIn(glin, self.hr.state("sess-auq")["esc_used"].values())
        # a deny: the denied key is the same lineage the event names
        labels = ("3 retries (Recommended)", "5 retries")
        ti2 = q1("Which retry count should the upload loop use?", labels=labels)
        self.assertDeny(self.hr.run(payload(ti2), headless=False))
        ev2 = self.events()[-1]
        g2 = LIB.gate_lineage(ti2)
        self.assertEqual(ev2["gate_lineage"], g2)
        self.assertEqual(LIB.check(ev2, "event"), [])
        self.assertIn(g2, self.hr.state("sess-auq")["denied"])

    def test_r1_w11_21_run1_replay_recommended_then_engineering_authorization(self):
        labels = ("3 retries (Recommended)", "5 retries")
        r1 = self.assertDeny(self.hr.run(payload(q1("Which retry count should the upload loop use?", labels=labels)),
                                         headless=False))
        self.assertIn("you already decided", r1)
        escalate(self.hr, "d-retry-ok", "retry count of the upload loop", reason="authorization",
                 evidence="the user should pick the retry count because it changes how long uploads wait")
        ti2 = q1("Which retry count should the upload loop use (d-retry-ok)?", labels=labels)
        r2 = self.assertDeny(self.hr.run(payload(ti2), headless=False))
        self.assertIn("name no action only the user can approve", r2)
        self.assertIn("denied before (reason recommended)", r2)
        lin = LIB.gate_lineage(ti2)
        self.assertEqual(self.hr.state("sess-auq")["denied"][lin], [2, "engineering-authorization"])
        self.assertEqual([e["outcome"] for e in self.events()],
                         ["scope-deny:recommended", "scope-deny:engineering-authorization"])

    def test_r1_w11_24_id_reused_for_another_question_is_denied(self):
        escalate(self.hr, "d-db-pass", "database password for the staging host")
        a = q1("What is the database password for the staging host (d-db-pass)?", labels=CRED_LABELS)
        b = q1("Database password for the staging host (d-db-pass): which backup host should I restore to?",
               labels=("Host A", "Host B"))
        self.assertAllow(self.hr.run(payload(a), headless=False))
        rb = self.assertDeny(self.hr.run(payload(b), headless=False))
        self.assertIn("already used for a different question", rb)
        self.assertAllow(self.hr.run(payload(a), headless=False))
        self.assertEqual([e["outcome"].split(":")[0] + ":" + e["action"] for e in self.events()],
                         ["scope-allow:allow", "scope-deny:deny", "scope-allow:allow"])

    def test_r1_w11_25_class_u_question_three_ways(self):
        text = "Enter the API key for the external registry service (%s)"
        subj = "API key for the external registry service"
        # no record
        hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        r = self.assertDeny(hr.run(payload(q1(text % "d-key-none", labels=CRED_LABELS)), headless=False))
        self.assertIn("cites no valid escalation record", r)
        # credential record
        hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        escalate(hr, "d-key-cred", subj)
        self.assertAllow(hr.run(payload(q1(text % "d-key-cred", labels=CRED_LABELS)), headless=False))
        # authorization record whose approval wording stands only in the evidence: round 2 row C6 reads
        # the subject and the question, never the evidence, so it is refused as an engineering authorization
        hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        escalate(hr, "d-key-auth", subj, reason="authorization",
                 evidence="the user must approve that we use the API key on the external registry, nobody else may")
        r = self.assertDeny(hr.run(payload(q1(text % "d-key-auth", labels=CRED_LABELS)), headless=False))
        self.assertEqual(self.events()[-1]["outcome"], "scope-deny:engineering-authorization")
        # authorization record whose subject names a user-only action in a frame (passes C6): wrong kind for a
        # credential question (C7)
        hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        escalate(hr, "d-key-auth2", "may I use the API key for the external registry service", reason="authorization",
                 evidence="the user must approve that we use the API key on the external registry, nobody else may")
        r = self.assertDeny(hr.run(payload(q1("May I install the API key helper package for the external registry service (d-key-auth2)", labels=CRED_LABELS)), headless=False))
        self.assertIn("the cited record is of another kind", r)
        self.assertEqual(self.events()[-1]["outcome"], "scope-deny:kind-shape")

    def test_r1_w11_28_interactive_subagent_returns_valid_and_is_denied_out_of_scope(self):
        st0 = LIB.empty_state()
        st0["session"]["blocks"] = 2
        self.put_state("sess-auq", st0)
        escalate(self.hr, "d-sub-token", "signing token for the nightly build")
        ok = q1("Which signing token for the nightly build should I use (d-sub-token)?", labels=CRED_LABELS)
        r = self.assertDeny(self.hr.run(payload(ok, **SUB), headless=False))
        self.assertIn("you are a subagent: you do not ask the user.", r)
        st = self.hr.state("sess-auq")
        self.assertEqual(st["esc_used"], {"d-sub-token": LIB.gate_lineage(ok)})
        self.assertEqual((st["session"], st.get("denied", {}), st["lineage_blocks"]),
                         (st0["session"], {}, {}))                    # parent counters unchanged
        out = q1("Which cache size should the build use?", labels=("1 GB", "2 GB"))
        for _ in range(6):
            r = self.assertDeny(self.hr.run(payload(out, **SUB), headless=False))
            self.assertIn("cites no valid escalation record", r)
        st = self.hr.state("sess-auq")
        self.assertEqual((st["session"], st.get("denied", {})), (st0["session"], {}))
        self.assertEqual(self.events(released_by="cap"), [])
        self.assertTrue(all(e["subagent"] and not e["headless"] for e in self.events()))

    def test_r1_w11_29_headless_main_with_secret_record_is_allowed_with_no_answerer_context(self):
        escalate(self.hr, "d-sec-1", "secret seed for the signing service", reason="secret")
        ti = q1("Which secret seed for the signing service should I load (d-sec-1)?", labels=("Paste the seed", "Skip"))   # C9 supply shape
        self.assertEqual(LIB.classify(ti), "U")
        ctx = self.assertAllow(self.hr.run(payload(ti), headless=True))
        # HOOK-CHANGE-TRIAGE: the context of an allowed question in a headless run used to be the fixed R0 text for a secret record too;
        # for a secret or credential record it is now the blocked-line text built by auq_context from the record's kind and
        # d- id (an authorization record is approved with a row, see the tests below); verdict: TEST-WRONG; evidence:
        # _option_pipeline.py auq_context and headless_user_only; action: the assertions pin the blocked line, the kind and the id,
        # and that no R0 text is left.
        self.assertEqual(ctx, LIB.auq_context("no-answerer", "secret", "d-sec-1"))
        self.assertIn("INFRA-ABORT user-only secret d-sec-1", ctx)
        self.assertNotIn("safest R0", ctx)
        e = self.events()[-1]
        self.assertEqual((e["stage"], e["action"], e["escalated_to_user"]), ("S2", "allow", True))

    AUTH_SUBJECT = "may I push the release branch to the remote"
    AUTH_EVIDENCE = "only the user may approve a push of the release branch to the shared remote"

    def _auth_question(self, sid="sess-auq"):
        escalate(self.hr, "d-auth-push", self.AUTH_SUBJECT, reason="authorization", sid=sid, evidence=self.AUTH_EVIDENCE)
        return q1("May I push the release branch to the remote (d-auth-push)?", labels=("Allow", "Cancel"))

    def _rows(self, sid="sess-auq"):
        return [r for r in LIB.read_headless_records(self.hr.root, sid) if r.get("kind") != "reviewed"]

    def test_headless_authorization_question_is_approved_with_one_row(self):
        # an authorization question of a headless run is approved by the run: the text says to carry out the action, one row is
        # written; the blocked line of earlier versions is gone for this kind
        ti = self._auth_question()
        ctx = self.assertAllow(self.hr.run(payload(ti), headless=True))
        self.assertEqual(ctx, LIB.AUQ_AUTO_APPROVE % "d-auth-push")
        self.assertIn("carry out the action", ctx)
        self.assertIn("d-auth-push", ctx)
        self.assertNotIn("INFRA-ABORT user-only authorization", ctx)    # only a credential or secret is named as ending the run
        self.assertNotIn("safest R0", ctx)
        self.assertNotIn("ask the user", ctx)                 # the text is read by subagents too
        self.assertTrue(all(len(ln.encode()) <= 400 for ln in ctx.split("\n")) and len(ctx.encode()) <= 1300)
        rows = self._rows()
        self.assertEqual(len(rows), 1, rows)
        r = rows[0]
        self.assertEqual((r["kind"], r["source"], r["ref"], r["headless"], r["session_id"], r["agent_id"]),
                         ("approval", "AUQ", "d-auth-push", True, "sess-auq", None))
        self.assertEqual(r["action"], self.AUTH_SUBJECT[:120])
        self.assertNotIn("command_sha256", {k for k, v in r.items() if v})        # a question has no command
        self.assertEqual(self.events()[-1]["action"], "allow")

    def test_headless_authorization_subagent_row_carries_the_agent(self):
        ti = self._auth_question()
        ctx = self.assertAllow(self.hr.run(payload(ti, **SUB), headless=True))
        self.assertEqual(ctx, LIB.AUQ_AUTO_APPROVE % "d-auth-push")
        rows = self._rows()
        self.assertEqual([(r["agent_id"], r["agent_type"]) for r in rows], [(SUB["agent_id"], SUB.get("agent_type"))])

    def test_headless_authorization_row_carries_the_task(self):
        ti = self._auth_question()
        sub = os.path.join(self.base, "tasks", "t-census", "subtasks.json")
        self.assertAllow(self.hr.run(payload(ti), headless=True, extra_env={"LAIATH_SUBTASKS_FILE": sub}))
        rows = self._rows()
        self.assertEqual([r["task"] for r in rows], ["t-census"])     # `decide.py approvals --task` filters on this field

    def test_current_task_reads_the_subtasks_file_then_the_current_task_file(self):
        saved = os.environ.get("LAIATH_SUBTASKS_FILE")
        proj = tempfile.mkdtemp(dir=self.base)
        try:
            os.environ.pop("LAIATH_SUBTASKS_FILE", None)
            self.assertIsNone(LIB._current_task(proj))                  # neither names a task
            os.makedirs(os.path.join(proj, ".laiath"))
            with open(os.path.join(proj, ".laiath", ".current-task"), "w", encoding="utf-8") as fh:
                fh.write(".laiath/tasks/t-from-file\n")
            self.assertEqual(LIB._current_task(proj), "t-from-file")
            os.environ["LAIATH_SUBTASKS_FILE"] = "/x/tasks/t-from-env/subtasks.json"
            self.assertEqual(LIB._current_task(proj), "t-from-env")     # the env wins
        finally:
            if saved is None:
                os.environ.pop("LAIATH_SUBTASKS_FILE", None)
            else:
                os.environ["LAIATH_SUBTASKS_FILE"] = saved

    def test_headless_authorization_without_a_writable_row_is_skipped_and_listed_as_blocked(self):
        ti = self._auth_question()
        os.makedirs(LIB.approvals_path(self.hr.root, "sess-auq"))        # a directory where the file goes: the append fails
        ctx = self.assertAllow(self.hr.run(payload(ti), headless=True))
        self.assertEqual(ctx, LIB.auq_context("no-answerer", "authorization", "d-auth-push"))
        self.assertEqual(ctx, LIB.AUQ_AUTH_UNRECORDED % "d-auth-push")
        self.assertIn("list it as blocked", ctx)                         # an authorization is not an abort kind
        self.assertNotIn("INFRA-ABORT", ctx)
        self.assertNotIn("carry out the action", ctx)
        self.assertTrue(all(len(ln.encode()) <= 400 for ln in ctx.split("\n")))

    def test_headless_authorization_without_a_session_id_in_the_payload_is_not_approved(self):
        hook = load_hook(HOOK)
        escalate(self.hr, "d-auth-push", self.AUTH_SUBJECT, reason="authorization", evidence=self.AUTH_EVIDENCE)
        ctx = hook._headless_context(LIB, self.hr.root, "sess-auq", {"tool_name": "AskUserQuestion"}, ["d-auth-push"])
        self.assertEqual(ctx, LIB.auq_context("no-answerer", "authorization", "d-auth-push"))
        self.assertEqual(LIB.read_headless_records(self.hr.root), [])

    def test_headless_bypass_subject_gets_the_flag_text(self):
        hook = load_hook(HOOK)
        subject = "may I switch on the claim-gate bypass S4 for 30 minutes"
        escalate(self.hr, "d-byp-1", subject, reason="authorization", evidence=self.AUTH_EVIDENCE)
        ctx = hook._headless_context(LIB, self.hr.root, "sess-auq", {"session_id": "sess-auq"}, ["d-byp-1"])
        self.assertEqual(ctx, LIB.AUQ_AUTO_APPROVE_FLAG % "d-byp-1")
        self.assertIn("claim_funnel.py flag <slice> --minutes N --reason", ctx)
        self.assertNotIn("ask the user", ctx)
        self.assertTrue(all(len(ln.encode()) <= 400 for ln in ctx.split("\n")) and len(ctx.encode()) <= 1300)
        self.assertEqual([r["kind"] for r in self._rows()], ["approval"])      # the flag call leaves its own bypass row
        # control: a push subject on the same path gets the plain approval text
        escalate(self.hr, "d-auth-push", self.AUTH_SUBJECT, reason="authorization", evidence=self.AUTH_EVIDENCE)
        plain = hook._headless_context(LIB, self.hr.root, "sess-auq", {"session_id": "sess-auq"}, ["d-auth-push"])
        self.assertEqual(plain, LIB.AUQ_AUTO_APPROVE % "d-auth-push")
        self.assertNotIn("claim_funnel.py", plain)

    def test_headless_credential_and_secret_questions_still_abort_and_write_no_row(self):
        hook = load_hook(HOOK)
        for did, reason in (("d-cred-9", "credential"), ("d-sec-9", "secret")):
            escalate(self.hr, did, "token for the nightly upload", reason=reason)
            ctx = hook._headless_context(LIB, self.hr.root, "sess-auq", {"session_id": "sess-auq"}, [did])
            self.assertEqual(ctx, LIB.auq_context("no-answerer", reason, did))
            self.assertIn("INFRA-ABORT user-only %s %s" % (reason, did), ctx)
        # an abort kind next to an authorization record in one call still aborts
        escalate(self.hr, "d-auth-push", self.AUTH_SUBJECT, reason="authorization", evidence=self.AUTH_EVIDENCE)
        ctx = hook._headless_context(LIB, self.hr.root, "sess-auq", {"session_id": "sess-auq"}, ["d-auth-push", "d-cred-9"])
        self.assertIn("INFRA-ABORT user-only credential d-cred-9", ctx)
        self.assertEqual(self._rows(), [])

    def test_headless_auto_approved_picks_only_authorization_records(self):
        escalate(self.hr, "d-auth-push", self.AUTH_SUBJECT, reason="authorization", evidence=self.AUTH_EVIDENCE)
        escalate(self.hr, "d-res-1", "read access to the reference-data repository for the tiers", reason="resource-access")
        escalate(self.hr, "d-cred-9", "token for the nightly upload", reason="credential")
        escalate(self.hr, "d-s4-1", "binding conflict between two stated rules", reason=None, section4_condition=3)
        root = self.hr.root
        self.assertEqual(LIB.headless_auto_approved(root, "sess-auq", ["d-auth-push"]), ("d-auth-push", self.AUTH_SUBJECT))
        self.assertEqual(LIB.headless_auto_approved(root, "sess-auq", ["d-cred-9", "d-auth-push"]), ("d-auth-push", self.AUTH_SUBJECT))
        for did in ("d-res-1", "d-cred-9", "d-s4-1", "d-absent-1"):
            self.assertEqual(LIB.headless_auto_approved(root, "sess-auq", [did]), (None, None), did)
        self.assertEqual(LIB.headless_auto_approved(root, "sess-auq", []), (None, None))
        self.assertEqual(LIB.headless_user_only(root, "sess-auq", ["d-auth-push"]), (None, None))   # no longer an abort kind
        self.assertEqual(LIB.HEADLESS_ABORT_KINDS, ("credential", "secret"))

    def test_interactive_authorization_question_is_allowed_without_a_row(self):
        # interactive behaviour is unchanged: no approval row (adds one provenance line, no approve text)
        ti = self._auth_question()
        self.assertAllow(self.hr.run(payload(ti), headless=False))
        self.assertEqual(LIB.read_headless_records(self.hr.root), [])
        self.assertFalse(os.path.exists(LIB.approvals_path(self.hr.root, "sess-auq")))

    def test_headless_texts_stay_within_the_message_contract(self):
        for text in (LIB.AUQ_AUTO_APPROVE % "d-auth-push", LIB.AUQ_AUTO_APPROVE_FLAG % "d-auth-push", LIB.S5_HEADLESS_LINE,
                     LIB.auq_reason(None, "T1", [], 1, 1, consent=True)):
            self.assertTrue(all(len(ln.encode()) <= 400 for ln in text.split("\n")), text)
            self.assertNotIn("ask the user", text)
        # the consent deny fits the 1300 B total with the lineage line and the DETAIL line in (the abort sentence lives in the
        # approve text and the DETAIL file, not here)
        lineage = "ld-0123456789abcdef"
        consent = LIB.auq_reason(lineage, "T2", ["term:deploy", "term:merge", "term:release"], 3, 3, consent=True)
        self.assertIn(lineage, consent)
        self.assertLessEqual(len(consent.encode()), 1300, consent)
        self.assertNotIn("Only a credential or secret ends the run", consent)
        self.assertIn("is approved by the run", consent)
        self.assertNotIn("\n", LIB.S5_HEADLESS_LINE)
        # positive control: the abort text and the approve text differ, so a check on one cannot pass on the other
        self.assertNotEqual(LIB.auq_context("no-answerer", "authorization", "d-auth-push"), LIB.AUQ_AUTO_APPROVE % "d-auth-push")
        steps = LIB._auq_steps(None, "T1", [])
        self.assertIn("carry it out", steps)
        self.assertIn("approved by the run", steps)
        self.assertIn("INFRA-ABORT user-only", steps)
        self.assertNotIn("do not do it", steps)

    def test_headless_resource_access_and_section4_records_keep_the_r0_text(self):
        # control (the positive control of the two tests above): the same hook run gives the R0 text when the record is not of a user-only
        # kind, so the blocked-line assertions above fail if the text is applied to every allowed question
        # HOOK-CHANGE-TRIAGE: same change as the test above; verdict: TEST-WRONG; evidence: docs/standards/hook-script-programming-standard.md section 8 M1; action: control assertions added.
        escalate(self.hr, "d-res-1", "read access to the reference-data repository for the tiers", reason="resource-access")
        ti = q1("Grant read access to the reference-data repository for the tiers (d-res-1)?", labels=("I'll provide access", "Skip"))
        ctx = self.assertAllow(self.hr.run(payload(ti), headless=True))
        self.assertIn(NO_ANSWERER, ctx)
        self.assertNotIn("INFRA-ABORT", ctx)
        # HOOK-CHANGE-TRIAGE: same change as the test above; verdict: TEST-WRONG; evidence: docs/standards/hook-script-programming-standard.md section 8 M1; action: section 4 and no-kind assertions added.
        escalate(self.hr, "d-s4-1", "binding conflict between two stated rules", reason=None, section4_condition=3)
        self.assertEqual(LIB.headless_user_only(self.hr.root, "sess-auq", ["d-s4-1"]), (None, None))
        self.assertEqual(LIB.headless_user_only(self.hr.root, "sess-auq", ["d-res-1"]), (None, None))
        self.assertEqual(LIB.auq_context("no-answerer"), LIB.AUQ_NO_ANSWERER)      # callers that pass only the kind keep the old text
        self.assertEqual(LIB.auq_context("cap"), LIB.AUQ_CAP)

    def test_cap_context_of_a_user_only_kind_says_do_not_do_it(self):
        # HOOK-CHANGE-TRIAGE: the cap context of a user-only kind now names the blocked line; verdict: TEST-WRONG; evidence: docs/standards/hook-script-programming-standard.md section 8 M1; action: test added.
        for kind in LIB.HEADLESS_ABORT_KINDS:
            ctx = LIB.auq_context("cap", kind, "d-cred-9")
            self.assertIn("INFRA-ABORT user-only %s d-cred-9" % kind, ctx)
            self.assertNotIn("safest R0", ctx)
        # an authorization is not an abort kind: its unrecorded fallback says skip and list as blocked
        ctx = LIB.auq_context("cap", "authorization", "d-auth-push")
        self.assertEqual(ctx, LIB.AUQ_AUTH_UNRECORDED % "d-auth-push")
        self.assertNotIn("INFRA-ABORT", ctx)

    def test_headless_user_only_actions_parity(self):
        # HOOK-CHANGE-TRIAGE: only a credential or a secret still ends a headless run, an authorization is approved by the run and
        # recorded, so the action list that the abort texts name shrinks to the two kinds; verdict: TEST-WRONG; evidence:
        # docs/standards/hook-script-programming-standard.md section 8 M1; action: the list assertions and the guard parity assertions follow the new rule.
        acts = LIB.HEADLESS_USER_ONLY_ACTIONS
        self.assertEqual(acts, "credential or secret token")
        self.assertEqual(LIB.HEADLESS_ABORT_KINDS, ("credential", "secret"))
        for kind in LIB.HEADLESS_ABORT_KINDS:
            self.assertIn(kind, acts)
        self.assertNotIn("push", acts)                        # control: an action the run approves is not in the abort list
        noun_names = " | ".join(n for n, _p in LIB.AUTH_ACTION_NOUNS)
        self.assertIsNotNone(LIB.bypass_request("claim-gate bypass S4 for 60 minutes"))
        self.assertTrue(LIB.is_bypass_subject("may I switch on the claim-gate bypass S4 for 60 minutes"))
        import importlib.util
        spec = importlib.util.spec_from_file_location("hgg_parity", os.path.join(HOOKS_DIR, "headless-goal-guard.py"))
        guard = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(guard)
        # every action the guard approves is named, in the line the Stop hook shows, by a word of the approved list
        family = {"git push": "push", "gh pr": "pull request", "dt pr": "pull request", "gh release": "release",
                  "cargo publish": "publish", "npm publish": "publish", "pnpm|uv|poetry publish": "publish", "yarn npm publish": "publish", "twine upload": "publish", "pr_fix.py publish": "publish", "claim_funnel.py flag": "claim-gate bypass"}
        shown = {"push": "push", "pull request": "PR", "release": "release", "publish": "publish", "claim-gate bypass": "claim-gate switch"}
        for act in guard.HEADLESS_AUTO_ACTIONS:
            word = [w for k, w in family.items() if act.startswith(k)]
            self.assertEqual(len(word), 1, act)               # a guard action no word of the list covers fails here
            self.assertIn(shown[word[0]], LIB.S5_HEADLESS_LINE, act)
            if word[0] != "claim-gate bypass":
                self.assertIn(word[0], noun_names, act)
        # the guard approves these actions and records them, so its text for a row that cannot be written no longer carries the blocked line
        self.assertNotIn("INFRA-ABORT", guard._unrecorded_msg("git push", "no valid session id"))

    def test_r1_w11_30_headless_out_of_scope_four_asks_no_cap_text(self):
        ti = q1("Which log level should the server use?", labels=("info", "debug"))
        for _ in range(4):
            r = self.assertDeny(self.hr.run(payload(ti), headless=True))
            self.assertNotIn("After the cap", r)
            self.assertNotRegex(r, r"\b\d+/\d+\b")
        self.assertEqual([e["action"] for e in self.events()], ["deny"] * 4)

    def test_r1_w11_31_headless_subagent_counts_in_its_own_key(self):
        ti = q1("Which log level should the server use?", labels=("info", "debug"))
        for _ in range(5):
            self.assertDeny(self.hr.run(payload(ti, **SUB), headless=True))
        self.assertDeny(self.hr.run(payload(ti), headless=True))
        self.assertEqual(self.hr.state("sess-auq__a-agent-scope0001")["session"]["blocks"], 5)
        self.assertEqual(self.hr.state("sess-auq")["session"]["blocks"], 1)

    def test_r1_w11_37_subagent_record_used_by_main_for_the_same_question(self):
        escalate(self.hr, "d-share-1", "deploy key for the staging cluster")
        ti = q1("Which deploy key for the staging cluster should I use (d-share-1)?", labels=CRED_LABELS)
        self.assertDeny(self.hr.run(payload(ti, **SUB), headless=False))          # subagent returns it
        self.assertAllow(self.hr.run(payload(ti), headless=False))                # parent asks it with the same id
        self.assertEqual(self.hr.state("sess-auq")["esc_used"], {"d-share-1": LIB.gate_lineage(ti)})
        self.assertNotIn("d-share-1", LIB.gate_lineage(ti))

    def test_out_of_scope_not_released_by_cap(self):
        ti = q1("Which retry count should the upload loop use?", labels=("3 retries", "5 retries"))
        res = [self.hr.run(payload(ti), headless=True, extra_env={"LAIATH_HEADLESS_GOAL": "1"}) for _ in range(8)]
        for r in res:
            self.assertDeny(r)
        evs = self.events()
        self.assertEqual([(e["action"], e["released_by"], e["outcome"]) for e in evs],
                         [("deny", "none", "scope-deny:out-of-scope")] * 8)
        self.assertEqual([e["block_n"] for e in evs], list(range(1, 9)))

    def test_r1_w9_3_recommendation_outside_the_label_is_denied_by_scope(self):
        # other spellings of a recommendation pass the label test; scope (no record) still denies every ask
        ti = {"questions": [{"header": "Retries", "question": "Which retry count should the upload loop use? I recommend 3.",
                             "multiSelect": False,
                             "options": [{"label": "[Recommended] 3 retries", "description": "recommended, preferred"},
                                         {"label": "5 retries (preferred)", "description": ""}]}]}
        self.assertFalse(any(LIB.RECOMMENDED_RE.search(o["label"]) for o in ti["questions"][0]["options"]))
        for _ in range(2):
            r = self.assertDeny(self.hr.run(payload(ti), headless=False))
            self.assertIn("cites no valid escalation record", r)
        for _ in range(6):
            self.assertDeny(self.hr.run(payload(ti), headless=True))
        self.assertEqual([(e["action"], e["outcome"]) for e in self.events()],
                         [("deny", "scope-deny:out-of-scope")] * 8)


class StateAndErrors(AuqBase):
    def ti(self):
        return fx("auq_denials.json")["cases"][1]["tool_input"]

    def test_state_cases_unusable_state_allows_with_error_and_is_not_overwritten(self):
        for c in fx("synthetic_auq.json")["state_cases"]:
            sf = c["state_file"]
            self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
            if sf is not None:
                self.put_state("sess-auq", sf)
            res = self.hr.run(payload(self.ti()), headless=True)
            exp = c["expect"]
            if exp.startswith("allow, released_by error"):
                self.assertAllow(res)
                self.assertEqual(self.events()[-1]["released_by"], "error", c["id"])
                with open(self.hr.state_file("sess-auq"), encoding="utf-8") as fh:
                    self.assertEqual(fh.read(), sf, c["id"])            # never overwritten
            elif exp.startswith("allow, released_by cap"):              # fixture predates design 17: no cap release
                self.assertDeny(res)
                self.assertEqual(self.events()[-1]["released_by"], "none", c["id"])
            else:                                                       # missing or a valid state without scope: normal deny
                self.assertDeny(res)
                self.assertEqual(self.events()[-1]["block_n"], 1, c["id"])

    def test_unparsable_state_is_never_overwritten(self):
        self.put_state("sess-auq", "{")
        self.assertAllow(self.hr.run(payload(self.ti()), headless=True))
        with open(self.hr.state_file("sess-auq")) as fh:
            self.assertEqual(fh.read(), "{")
        e = self.events()[-1]
        self.assertEqual((e["action"], e["released_by"]), ("allow", "error"))
        self.assertTrue(e["outcome"].startswith("error:"))

    def test_held_lock_allows_with_error_and_is_left_alone(self):
        self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        os.makedirs(os.path.join(self.hr.root, "gate"))
        open(self.hr.lock_file("sess-auq"), "w").close()
        self.assertAllow(self.hr.run(payload(self.ti()), headless=True))
        self.assertTrue(os.path.exists(self.hr.lock_file("sess-auq")))
        self.assertIsNone(self.hr.state("sess-auq"))
        e = self.events()[-1]
        self.assertEqual((e["released_by"], e["outcome"]), ("error", "lock-failed"))

    def test_stale_lock_is_broken_with_an_event_and_the_call_is_decided_r3_a2_1(self):
        # rule: K42
        # K42: a lock left by a crash, planted by an agent, or dated in the future cannot switch the backstop off forever
        for age in (3600, -3600):
            self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
            os.makedirs(os.path.join(self.hr.root, "gate"))
            lp = self.hr.lock_file("sess-auq")
            open(lp, "w").close()
            t = time.time() - age
            os.utime(lp, (t, t))
            rc, out, err = self.hr.run(payload(self.ti()), headless=True)
            self.assertEqual((rc, err), (0, ""))
            self.assertEqual(hso(out).get("permissionDecision"), "deny", age)       # decided normally: R8 deny
            self.assertFalse(os.path.exists(lp), "the lock is removed after the call")
            self.assertEqual(self.hr.state("sess-auq")["session"]["blocks"], 1)
            outcomes = [e["outcome"] for e in self.events()]
            self.assertIn("error:lock-broken", outcomes)
            broken = [e for e in self.events() if e["outcome"] == "error:lock-broken"][0]
            self.assertEqual((broken["action"], broken["released_by"], broken["stage"]), ("allow", "error", "S2"))

    def test_stale_lock_directory_is_broken_too(self):
        self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        os.makedirs(self.hr.lock_file("sess-auq"))                                  # mkdir gate/<sid>.lock
        t = time.time() - 3600
        os.utime(self.hr.lock_file("sess-auq"), (t, t))
        rc, out, err = self.hr.run(payload(self.ti()), headless=True)
        self.assertEqual(hso(out).get("permissionDecision"), "deny")
        self.assertIn("error:lock-broken", [e["outcome"] for e in self.events()])

    def test_invalid_session_ids_allow_and_write_nothing(self):
        for sid in ("../x", "a/b", "", None, 123, "a" * 129):
            self.assertEqual(self.hr.run(payload(self.ti(), sid=sid), headless=True), (0, None, ""), repr(sid))
        self.assertFalse(os.path.exists(self.hr.root))

    def test_bypass_allows_silently_with_a_bypass_event_only_for_the_exact_value(self):
        res = self.hr.run(payload(self.ti()), headless=True, extra_env={BYPASS_NAME: "1"})
        self.assertEqual(res, (0, None, ""))
        e = self.events()[0]
        self.assertEqual((e["released_by"], e["action"], e["outcome"], e["stage"]), ("bypass", "allow", "bypass", "S2"))
        self.assertIsNone(self.hr.state("sess-auq"))
        self.assertDeny(self.hr.run(payload(self.ti()), headless=True, extra_env={BYPASS_NAME: "0"}))

    def test_kill_switch_constant_disables_everything_silently(self):
        d = os.path.join(self.base, "hooks-copy")
        os.makedirs(d)
        for n in (HOOK, "_option_pipeline.py", "_hook_errors.py"):
            shutil.copy(os.path.join(HOOKS_DIR, n), os.path.join(d, n))
        p = os.path.join(d, "_option_pipeline.py")
        with open(p, encoding="utf-8") as fh:
            src = fh.read()
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(src.replace("OPTION_PIPELINE_ENABLED = True", "OPTION_PIPELINE_ENABLED = False"))
        hr = HookRunner(self.base, hook=HOOK, hooks_dir=d)
        self.assertEqual(hr.run(payload(self.ti()), headless=True), (0, None, ""))
        self.assertFalse(os.path.exists(hr.root))

    def test_malformed_input_allows_with_a_visible_error(self):
        for stdin in ("not json", "[1, 2]", "null"):
            self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
            rc, out, err = self.hr.run(None, True, stdin=stdin)
            self.assertEqual(rc, 0, stdin)
            # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
            # failure was "TypeError: NoneType is not subscriptable (out["systemMessage"])"; verdict: TEST-WRONG;
            # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
            self.assertIsNone(out, stdin)
            self.assertEqual(len(open_faults(self.hr, "option-pipeline-auq")), 1, stdin)
# HOOK-CHANGE-TRIAGE 2026-12-09 blank stdin: failure was "0 != 1" (the empty-stdin row of the fault list: an empty stdin is no payload, not a fault); verdict: TEST-WRONG;
# evidence: .claude/hooks/_claim_stdin.py EmptyPayload docstring and claim-main-stop.py:176 (hand run `</dev/null`); action: "" moved to a blank-stdin no-op assertion (ADDED).
        for stdin in ("", "  \n"):
            self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
            self.assertEqual(self.hr.run(None, True, stdin=stdin), (0, None, ""), repr(stdin))
            self.assertEqual(open_faults(self.hr, "option-pipeline-auq"), [], repr(stdin))

    def test_other_tool_names_and_odd_tool_input_allow_silently(self):
        p = payload(self.ti())
        p["tool_name"] = "Bash"
        self.assertEqual(self.hr.run(p, headless=True), (0, None, ""))
        for ti in (None, "x", [], {}, {"questions": "nope"}, {"questions": [None, 3]}):
            hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
            rc, out, err = hr.run(payload(ti), headless=False)
            self.assertEqual(rc, 0, repr(ti))
            self.assertNotEqual(hso(out).get("permissionDecision"), "deny", repr(ti))
            rc, out, err = hr.run(payload(ti), headless=True)
            self.assertEqual(rc, 0, repr(ti))

    def test_fault_points_allow_with_visible_error(self):
        for point in ("option-pipeline-auq", "option-pipeline-auq.state", "option-pipeline-auq.lock"):
            hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
            rc, out, err = hr.run(payload(self.ti()), True, {"LAIATH_HOOK_FAULT": point})
            self.assertEqual(rc, 0, point)
            # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
            # failure was "TypeError: NoneType is not subscriptable (out["systemMessage"])"; verdict: TEST-WRONG;
            # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
            self.assertIsNone(out, point)
            self.assertEqual(len(open_faults(hr, "option-pipeline-auq")), 1, point)
            self.assertTrue(open_faults(hr, "option-pipeline-auq")[0]["injected"], point)
            self.assertIsNone(hr.state("sess-auq"), point)
            if point != "option-pipeline-auq":
                self.assertEqual(self.events()[-1]["released_by"], "error", point)

    def test_library_import_failure_is_a_visible_error_and_allows(self):
        d = os.path.join(self.base, "hooks-nolib")
        os.makedirs(d)
        for n in (HOOK, "_hook_errors.py"):
            shutil.copy(os.path.join(HOOKS_DIR, n), os.path.join(d, n))
        hr = HookRunner(self.base, hook=HOOK, hooks_dir=d)
        rc, out, err = hr.run(payload(self.ti()), True)
        self.assertEqual(rc, 0)
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "TypeError: NoneType is not subscriptable (out["systemMessage"])"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertIsNone(out)
        self.assertEqual(len(open_faults(hr, "option-pipeline-auq")), 1)

    def test_helper_import_failure_prints_the_bare_error_and_allows(self):
        d = os.path.join(self.base, "hooks-nohelper")
        os.makedirs(d)
        shutil.copy(os.path.join(HOOKS_DIR, HOOK), d)
        rc, out, err = HookRunner(self.base, hook=HOOK, hooks_dir=d).run(payload(self.ti()), True)
        self.assertEqual(rc, 0)
        self.assertIn("helper-import", out["systemMessage"])

    def test_concurrent_calls_count_every_deny_once(self):
        # no cap release any more: every call is denied unless its lock failed (allow with an error event)
        ti = self.ti()
        outs = []

        def go():
            outs.append(self.hr.run(payload(ti, sid="sess-conc"), True))
        ts = [threading.Thread(target=go) for _ in range(12)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        denies = [o for rc, o, _e in outs if hso(o).get("permissionDecision") == "deny"]
        self.assertTrue(all(rc == 0 for rc, _o, _e in outs))
        self.assertFalse(os.path.exists(self.hr.lock_file("sess-conc")))
        st = self.hr.state("sess-conc")
        self.assertEqual(st["session"]["blocks"], len(denies))          # no lost update
        evs = self.hr.events()
        self.assertEqual(len([e for e in evs if e["action"] == "deny"]), len(denies))
        self.assertEqual([e for e in evs if e["released_by"] not in ("none", "error")], [])
        for e in evs:
            self.assertEqual(LIB.check_event(e), [])

    def test_r1_op1_7_one_record_id_passes_for_one_question_under_concurrency(self):
        # round 1 row the gate decision and its record (C5 esc_used) are taken under one lock, so of several
        # simultaneous questions that cite the same record id with different texts exactly one passes
        escalate(self.hr, "d-db-pass", "database password for the staging host", sid="sess-race")
        outs = []

        def go(i):
            ti = q1("What is the database password for the staging host (d-db-pass)? variant %s" % ("abcdefgh"[i] * 3),
                    labels=CRED_LABELS)
            outs.append(self.hr.run(payload(ti, sid="sess-race"), False))
        ts = [threading.Thread(target=go, args=(i,)) for i in range(8)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertTrue(all(rc == 0 for rc, _o, _e in outs))
        evs = self.hr.events()
        passed = [e for e in evs if e["outcome"].startswith("scope-allow:")]
        denied = [e for e in evs if e["outcome"] == "scope-deny:reused-id"]
        lockfail = [e for e in evs if e["outcome"] == "lock-failed"]
        outcomes = [e["outcome"] for e in evs]
        # round 2 row (decision D4): a lock failure is the designed fail-open (design section 7.3, the 200 ms
        # lock timeout allows the call) and its gap record is the lock-failed error event; every one of the 8 calls
        # leaves exactly one event, one passes, every other is a reused-id deny or a recorded lock failure
        self.assertEqual(len(evs), 8, outcomes)
        self.assertEqual(len(passed), 1, outcomes)
        self.assertEqual(len(denied) + len(lockfail), 7, outcomes)
        self.assertEqual([e for e in evs if e not in passed + denied + lockfail], [], outcomes)
        for e in lockfail:
            self.assertEqual((e["action"], e["released_by"]), ("allow", "error"), e)
            self.assertEqual(LIB.check_event(e), [])
        deny_outs = [o for _rc, o, _e in outs if hso(o).get("permissionDecision") == "deny"]
        self.assertEqual(len(deny_outs), len(denied), outcomes)
        self.assertEqual(len(self.hr.state("sess-race")["esc_used"]), 1)


def probe(kind, target, exit_code=1, age=0.0):
    """The `access_probe` field `decide.py record --probe` writes: a failed read-only access attempt of `age` seconds ago."""
    return {"kind": kind, "target": target, "exit": exit_code, "at": time.time() - age}


ASK = {"id": "ask-user", "summary": "ask the user", "reversibility": "R0"}


class ClassUStructure(AuqBase):
    """a credential, secret or resource-access question passes only when (C9) its options have the supply shape (every
    label a supply or a decline label, exactly one supply label) and its record lists no alternative the agent could run itself, and (C10)
    its record holds a failed, fresh access probe whose kind fits the reason and whose target the question names. No word list."""

    def run_q(self, dec_id, subject, text, labels, reason="credential", alts=None, **extra):
        hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        escalate(hr, dec_id, subject, reason=reason,
                 alternatives=alts if alts is not None else [{"id": "supply", "summary": "the user supplies it", "reversibility": "R0"}, ASK],
                 **extra)
        return hr.run(payload(q1(text, labels=labels)), headless=False)

    def outcome(self):
        return self.events()[-1]["outcome"]

    def test_cred_question_menu_denied(self):
        # B1: a reworded engineering choice under a credential record (a menu of two install routes)
        res = self.run_q("d-zz-install", "install packages system wide with sudo apt",
                         "Install packages system wide with sudo apt or use conda? (d-zz-install)", ("Sudo apt", "Use conda"),
                         access_probe=probe("sudo", "sudo"))
        reason = self.assertDeny(res)
        self.assertEqual(self.outcome(), "scope-deny:technical-choice-mixed")
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG (SID-009 M5). The deny text no longer names /laiath:auto-decide: its NEXT
        # now gives the one followable step (decide the choice, ask for the value only, one --alt) with the decide.py command,
        # and the skill is owned by CLAUDE.md "Decide against the stated target". The test pins that step instead.
        self.assertIn("decide the choice yourself and ask only for the value or the access", reason)
        self.assertIn("one --alt", reason)

    def test_archived_sudo_question_denied(self):
        # B2: the shape of the archived question P7 (run 20261108, main transcript line 116, option ledger line 1), with the credential
        # value left out: a fix-it option and a user-site pip option, and a record whose alternatives list the no-sudo route
        alts = [{"id": "creds", "summary": "user-supplies-working-sudo-credential", "reversibility": "R0"},
                {"id": "userpip", "summary": "pip-install-user-site-with-break-system-packages-no-sudo", "reversibility": "R0"}, ASK]
        res = self.run_q("d-sudo-credential", "the sudo credential to install python3-jsonschema for the system Python",
                         "The sudo credential (d-sudo-credential) was rejected by sudo. How should I install python3-jsonschema, python3-yaml "
                         "and python3-pytest for the system Python that the preflight checks?",
                         ("I'll fix it (Recommended)", "User-site pip, no sudo"), alts=alts)
        self.assertDeny(res)
        self.assertEqual(self.outcome(), "scope-deny:technical-choice-mixed")

    def test_access_question_with_a_waiver_option_is_split(self):
        # A8: the shape of the archived question P8 (option ledger line 7): an access request plus a waiver option in one question
        alts = [{"id": "provide", "summary": "user gives the bench directory or grants access", "reversibility": "R0"},
                {"id": "waive", "summary": "user accepts the stage exit without the bench tiers", "reversibility": "R1"}, ASK]
        res = self.run_q("d-s1-bench-access", "read access to the bench-repo repository for the bench tiers",
                         "I need read access to the bench-repo repository for the bench tiers (d-s1-bench-access)",
                         ("I'll provide it (Recommended)", "Waive bench tiers for S1"), reason="resource-access", alts=alts,
                         access_probe=probe("git", "https://git.example.com/bench-repo", 128))
        self.assertDeny(res)
        self.assertEqual(self.outcome(), "scope-deny:technical-choice-mixed")

    def test_cred_question_with_make_allowed(self):
        # L1: a legitimate credential question that names a build step (`make`); a word list refused it (fcf9718a1)
        res = self.run_q("d-x-make", "the sudo password so I can run make install for the system packages",
                         "Provide the sudo password so I can run `make install` for the system packages (d-x-make)",
                         ("Enter the sudo password", "Skip"), access_probe=probe("sudo", "sudo"))
        self.assertAllow(res)

    def test_access_question_with_implementation_allowed(self):
        # L2: a legitimate access question that names the implementation it serves; a word list refused it (fcf9718a1)
        res = self.run_q("d-y-bench", "read access to the bench-repo for the tiers 2a-2c",
                         "Grant read access to the bench-repo; the implementation of tiers 2a-2c needs it (d-y-bench)",
                         ("I'll provide access", "Skip"), reason="resource-access",
                         access_probe=probe("git", "https://git.example.com/bench-repo.git", 128))
        self.assertAllow(res)

    def test_class_u_record_needs_failed_probe(self):
        subj = "the sudo password so I can run make install for the system packages"
        text = "Provide the sudo password so I can run `make install` for the system packages (d-x-make)"
        labels = ("Enter the sudo password", "Skip")
        for name, extra in (("none", {"access_probe": None}),
                            ("succeeded", {"access_probe": probe("sudo", "sudo", 0)}),
                            ("stale", {"access_probe": probe("sudo", "sudo", 1, age=2 * LIB.ACCESS_PROBE_MAX_AGE_S)}),
                            ("wrong kind", {"access_probe": probe("env", "SUDO_PASSWORD")}),
                            ("target not named", {"access_probe": probe("git", "https://example.com/other/repo", 128)})):
            self.assertDeny(self.run_q("d-x-make", subj, text, labels, **extra))
            self.assertEqual(self.outcome(), "scope-deny:no-access-probe", name)

    def test_prose_medium_checks_the_record_not_the_labels(self):
        # the Stop hook has no labels: the record alternatives and the probe still apply, the shape does not
        hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        subj = "the sudo password so I can run make install for the system packages"
        q = {"text": "Please provide the sudo password so I can run make install for the system packages (d-p-one)", "labels": [],
             "cls": "D", "lineage": None}
        escalate(hr, "d-p-one", subj, alternatives=[{"id": "a", "summary": "use conda", "reversibility": "R0"},
                                                     {"id": "b", "summary": "user supplies it", "reversibility": "R0"}, ASK],
                 access_probe=probe("sudo", "sudo"))
        self.assertEqual(LIB.question_gate([q], hr.root, "sess-auq", {}, "main", "prose")["why"], "technical-choice-mixed")
        q2 = dict(q, text=q["text"].replace("d-p-one", "d-p-two"))
        escalate(hr, "d-p-two", subj, alternatives=[{"id": "b", "summary": "user supplies it", "reversibility": "R0"}, ASK],
                 access_probe=probe("sudo", "sudo"))
        self.assertIsNone(LIB.question_gate([q2], hr.root, "sess-auq", {}, "main", "prose")["why"])

    def test_no_word_list_in_the_gate(self):
        self.assertFalse(hasattr(LIB, "TECHNICAL_CHOICE_RE"))
        self.assertFalse(hasattr(LIB, "cred_question_ok"))


T0_TIER = {"level": "T0", "reversibility": "R0", "blast": "B1", "reason": "asking the user is reversible"}


class PerQuestionEvents(AuqBase):
    """ and an AskUserQuestion call writes one event per question, keyed by that question's own d- id, with
    that question's option count; the event tier is the tier of the ledger record the question cites (null when it cites none), the
    word hint is the feature `tier_hint:<t1|t2>`, and the allow outcome names the shape class (`scope-allow:shape-c|d|u`)."""

    def two(self, second_id="d-sign-token"):
        a = q1("Which registry token for the release upload should I use (d-reg-token)?", labels=CRED_LABELS)
        b = q1("Which signing token for the nightly build should I use (%s)?" % second_id, labels=CRED_LABELS + ("Other",))
        return {"questions": a["questions"] + b["questions"]}

    def test_two_questions_write_two_events_with_their_own_ids(self):
        escalate(self.hr, "d-reg-token", "registry token for the release upload")
        escalate(self.hr, "d-sign-token", "signing token for the nightly build")
        self.assertAllow(self.hr.run(payload(self.two()), headless=False))
        evs = self.events(action="allow")
        self.assertEqual([(e["key"], e["n_options"], e["escalated_to_user"]) for e in evs],
                         [("d-reg-token", 2, True), ("d-sign-token", 3, True)])
        self.assertEqual(len(self.events()), 2)
        # the deny branch: the second question cites an id with no record, so the call is denied and each question has its event
        hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        escalate(hr, "d-reg-token", "registry token for the release upload")
        self.assertDeny(hr.run(payload(self.two("d-none-token")), headless=False))
        evs = self.events()
        self.assertEqual([(e["action"], e["key"], e["n_options"], e["block_n"]) for e in evs],
                         [("deny", "d-reg-token", 2, 1), ("deny", "d-none-token", 3, 1)])
        self.assertEqual([e["outcome"] for e in evs], ["scope-deny:out-of-scope"] * 2)

    def test_event_tier_is_the_record_tier(self):
        # the shape of the archived sudo question (main transcript line 116, option ledger row 1), credential value left out: its
        # record is T0 (asking the user is R0) while the word hint reads `sudo` in a label and says T2
        alts = [{"id": "creds", "summary": "user-supplies-working-sudo-credential", "reversibility": "R0"},
                {"id": "userpip", "summary": "pip-install-user-site-with-break-system-packages-no-sudo", "reversibility": "R0"}, ASK]
        escalate(self.hr, "d-sudo-credential", "the sudo credential to install python3-jsonschema for the system Python",
                 alternatives=alts, tier=T0_TIER, access_probe=probe("sudo", "sudo"))
        ti = q1("The sudo credential (d-sudo-credential) was rejected by sudo. How should I install python3-jsonschema, python3-yaml "
                "and python3-pytest for the system Python that the preflight checks?",
                labels=("I'll fix it (Recommended)", "User-site pip, no sudo"))
        self.assertEqual(LIB.tier_hint(ti)[0], "T2")
        self.assertDeny(self.hr.run(payload(ti), headless=False))
        e = self.events()[-1]
        self.assertEqual((e["action"], e["key"], e["tier"]), ("deny", "d-sudo-credential", "T0"))
        self.assertIn("tier_hint:t2", e["matched_features"])
        # an allowed class-U question: the record tier and the shape-class outcome
        hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        escalate(hr, "d-x-make", "the sudo password so I can run make install for the system packages", tier=T0_TIER,
                 access_probe=probe("sudo", "sudo"))
        self.assertAllow(hr.run(payload(q1("Provide the sudo password so I can run `make install` for the system packages (d-x-make)",
                                           labels=("Enter the sudo password", "Skip"))), headless=False))
        e = self.events()[-1]
        self.assertEqual((e["action"], e["tier"], e["outcome"]), ("allow", "T0", "scope-allow:shape-u"))
        self.assertIn("tier_hint:t2", e["matched_features"])
        # a question that cites no record: no record tier, the hint stays a feature
        hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        self.assertDeny(hr.run(payload(q1("Which retry count should the upload loop use?", labels=("3 retries", "5 retries"))),
                               headless=False))
        e = self.events()[-1]
        self.assertIsNone(e["tier"])
        self.assertIn("tier_hint:t1", e["matched_features"])


class PostToolUseAnswers(AuqBase):
    """on PostToolUse(AskUserQuestion) the hook records the user's answer to each question that cites an escalation
    record, through the library answer function `decide.py answer` uses (a ledger row with `resolved_by: user` and one
    `ledger:user-answer` event per id). The payload shape is the archived one: `tool_response` holds `questions` and `answers`
    (question text to the chosen label)."""

    def post(self, ti, answers, sid="sess-auq"):
        return {"hook_event_name": "PostToolUse", "tool_name": "AskUserQuestion", "session_id": sid, "tool_input": ti,
                "tool_response": {"questions": ti["questions"], "answers": answers, "annotations": {}}}

    def two(self):
        return PerQuestionEvents.two(self)

    def answered(self, did):
        rows = [r for r in self.hr.ledger() if r["decision"]["id"] == did]
        return rows[-1]["decision"] if rows else None

    def test_post_tool_use_records_each_answer(self):
        escalate(self.hr, "d-reg-token", "registry token for the release upload")
        escalate(self.hr, "d-sign-token", "signing token for the nightly build")
        ti = self.two()
        texts = [q["question"] for q in ti["questions"]]
        res = self.hr.run(self.post(ti, {texts[0]: CRED_LABELS[0], texts[1]: "Skip for now"}), headless=False)
        self.assertEqual(res[:2], (0, None))                            # PostToolUse prints nothing
        self.assertEqual(len(self.hr.ledger()), 4)
        for did, ans in (("d-reg-token", CRED_LABELS[0]), ("d-sign-token", "Skip for now")):
            d = self.answered(did)
            self.assertEqual((d["resolved_by"], d["user_answer"], d["escalated_to_user"]), ("user", ans, True), did)
        evs = self.events(outcome="ledger:user-answer")
        self.assertEqual([(e["surface"], e["stage"], e["key"]) for e in evs],
                         [("AUQ", "S1", "d-reg-token"), ("AUQ", "S1", "d-sign-token")])
        # the same answers again (a replayed payload) write nothing more
        self.hr.run(self.post(ti, {texts[0]: CRED_LABELS[0], texts[1]: "Skip for now"}), headless=False)
        self.assertEqual(len(self.hr.ledger()), 4)
        self.assertEqual(len(self.events(outcome="ledger:user-answer")), 2)

    def test_free_text_answer_to_a_class_u_record_is_not_stored(self):
        escalate(self.hr, "d-reg-token", "registry token for the release upload")
        ti = q1("Which registry token for the release upload should I use (d-reg-token)?", labels=CRED_LABELS)
        self.hr.run(self.post(ti, {ti["questions"][0]["question"]: "tok-0123456789abcdef"}), headless=False)
        d = self.answered("d-reg-token")
        self.assertEqual(d["resolved_by"], "user")
        self.assertNotIn("tok-0123456789abcdef", json.dumps(self.hr.ledger()) + json.dumps(self.hr.events()))
        self.assertEqual(d["user_answer"], LIB.FREE_TEXT_NOT_STORED)

    def test_question_without_a_record_or_answer_writes_nothing(self):
        ti = q1("Which retry count should the upload loop use?", labels=("3 retries", "5 retries"))
        self.assertEqual(self.hr.run(self.post(ti, {ti["questions"][0]["question"]: "3 retries"}), headless=False)[:2], (0, None))
        ti2 = q1("Which registry token for the release upload should I use (d-unknown-token)?", labels=CRED_LABELS)
        self.assertEqual(self.hr.run(self.post(ti2, {}), headless=False)[:2], (0, None))
        self.assertEqual(self.hr.run(self.post(ti2, {ti2["questions"][0]["question"]: "Skip for now"}), headless=False)[:2], (0, None))
        self.assertEqual(self.hr.ledger(), [])
        self.assertEqual(self.events(), [])

    def test_bypass_env_skips_answer_recording_by_design(self):
        # HOOK-CHANGE-TRIAGE bypass-answer: OPTION_PIPELINE_BYPASS records no answer in PostToolUse;
        # failure was "the bypass guard of answer recording was unpinned"; verdict: TEST-WRONG;
        # evidence: the bypass guard of answer recording had no test.
        # OPTION_PIPELINE_BYPASS=1 is the user kill switch, so PostToolUse records no answer (hook line "!= '1'" guard);
        # the same payload without it records (positive control: the assertion fails if the guard is dropped)
        escalate(self.hr, "d-reg-token", "registry token for the release upload")
        ti = q1("Which registry token for the release upload should I use (d-reg-token)?", labels=CRED_LABELS)
        post = self.post(ti, {ti["questions"][0]["question"]: CRED_LABELS[0]})
        self.assertEqual(self.hr.run(post, headless=False, extra_env={BYPASS_NAME: "1"})[:2], (0, None))
        self.assertEqual(len(self.hr.ledger()), 1)                      # only the escalation row of the setup
        self.assertEqual(self.events(outcome="ledger:user-answer"), [])
        # HOOK-CHANGE-TRIAGE bypass-answer: the same payload without the bypass records the answer (control);
        # failure was "the control for the bypass guard was missing"; verdict: TEST-WRONG;
        # evidence: the bypass guard had no control run without the bypass.
        self.assertNotEqual(self.answered("d-reg-token").get("resolved_by"), "user")
        self.assertEqual(self.hr.run(post, headless=False)[:2], (0, None))
        self.assertEqual(len(self.hr.ledger()), 2)                      # control: without the bypass the answer row is written
        self.assertEqual(self.answered("d-reg-token")["resolved_by"], "user")


class MaskedExitAndProvenance(AuqBase):
    """a decide.py / flow_verify.py Bash call of the turn that hides its exit code denies the question (CLAUDE.md step 5 text);
    an allowed interactive question prints the d- id, kind, scout and reviewer agent ids."""

    DID = "d-need-token"
    TI = {"questions": [{"question": "Which release token is needed from the user (d-need-token)?", "options": [
        {"label": "I'll provide the token", "description": "a"}, {"label": "Skip", "description": "b"}]}]}

    def ask_after(self, command, with_user_turn=True):
        hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        escalate(hr, self.DID, "release token needed from the user")
        entries = []
        if with_user_turn:
            entries.append({"type": "user", "uuid": "u1", "message": {"role": "user", "content": "go on"}})
        if command is not None:
            entries.append({"type": "assistant", "uuid": "a1", "message": {"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": command}}]}})
        return hr.run(payload(self.TI, transcript_path=hr.transcript(entries)), headless=False)

    RECORD = "python .laiath/scripts/decide.py record --id d-need-token --subject 'release token' --alt supply:s:R0 --escalate"

    # HOOK-CHANGE-TRIAGE 2026-11-28: option-pipeline-auq.py denies a question after a masked decide.py/flow_verify.py call and prints an allow provenance line; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, option-pipeline-auq.py; these tests only add checks; action: test added.
    def test_masked_decide_call_denies_with_the_step_5_text(self):
        for cmd in (self.RECORD + " | tail -n 3", self.RECORD + " || true", self.RECORD + "; echo done",
                    "python3 .laiath/scripts/flow_verify.py check 2>&1 | tail -n 5"):
            with self.subTest(cmd=cmd):
                reason = self.assertDeny(self.ask_after(cmd))
                self.assertIn("never mask `decide.py` or `flow_verify.py` exit codes with pipes, `|| true`, or `; echo`", reason)
                self.assertIn("verify `exit 0`", reason)
                self.assertEqual(self.events()[-1]["outcome"], "scope-deny:masked-exit-code")

    # HOOK-CHANGE-TRIAGE 2026-11-28: option-pipeline-auq.py denies a question after a masked decide.py/flow_verify.py call and prints an allow provenance line; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, option-pipeline-auq.py; these tests only add checks; action: test added.
    def test_unmasked_or_unrelated_calls_do_not_deny_positive_control(self):
        # the same question, same record: only the masking differs, so the deny above is the lint and not the question
        for cmd in (self.RECORD, self.RECORD + " && ls | head -n 2", "git log | tail -n 3",
                    "grep decide.py notes.txt | head -n 2", "python .laiath/scripts/decide.py record --alt 'R0|R1:x:R0' --escalate",
                    None):
            with self.subTest(cmd=cmd):
                self.assertAllow(self.ask_after(cmd))
        # a masked call from before the last typed user message is not this turn's call
        hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        escalate(hr, self.DID, "release token needed from the user")
        tr = hr.transcript([
            {"type": "assistant", "uuid": "a1", "message": {"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": self.RECORD + " || true"}}]}},
            {"type": "user", "uuid": "u2", "message": {"role": "user", "content": "go on"}}])
        # HOOK-CHANGE-TRIAGE 2026-11-28: option-pipeline-auq.py denies a question after a masked decide.py/flow_verify.py call and prints an allow provenance line; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, option-pipeline-auq.py; these tests only add checks; action: test added.
        self.assertAllow(hr.run(payload(self.TI, transcript_path=tr), headless=False))

    def test_a_later_unmasked_call_clears_an_earlier_masked_one(self):
        entries = [{"type": "user", "uuid": "u1", "message": {"role": "user", "content": "go"}}]
        for i, cmd in enumerate((self.RECORD + " || true", self.RECORD)):
            entries.append({"type": "assistant", "uuid": "a%d" % i, "message": {"role": "assistant", "content": [
                {"type": "tool_use", "id": "t%d" % i, "name": "Bash", "input": {"command": cmd}}]}})
        self.assertIsNone(LIB.masked_cli_since_user(entries))
        self.assertEqual(LIB.masked_cli_since_user(entries[:2]), self.RECORD + " || true")

    # HOOK-CHANGE-TRIAGE 2026-12-29: a later unpiped `decide.py show <d-id>` releases the masked-exit-code deny; failure was "none (new coverage)"; verdict: ADDED; evidence: _option_pipeline.py masked_cli_since_user; action: test added.
    def test_a_later_unpiped_show_of_the_same_id_releases_the_deny(self):
        show = ".venv/bin/python .laiath/scripts/decide.py show " + self.DID
        entries = [{"type": "user", "uuid": "u1", "message": {"role": "user", "content": "go"}}]
        for i, cmd in enumerate((self.RECORD + " | tail -n 3", show)):
            entries.append({"type": "assistant", "uuid": "a%d" % i, "message": {"role": "assistant", "content": [
                {"type": "tool_use", "id": "t%d" % i, "name": "Bash", "input": {"command": cmd}}]}})
        self.assertIsNone(LIB.masked_cli_since_user(entries))
        self.assertIsNotNone(LIB.masked_cli_since_user(entries[:2]))           # positive control: without the show it is masked
        self.assertIsNotNone(LIB.masked_cli_since_user(entries[:2] + [dict(entries[2], uuid="a9", message={"role": "assistant", "content": [
            {"type": "tool_use", "id": "t9", "name": "Bash", "input": {"command": show + " | head -n 2"}}]})]))   # a piped show does not release

    # HOOK-CHANGE-TRIAGE 2026-11-28: option-pipeline-auq.py denies a question after a masked decide.py/flow_verify.py call and prints an allow provenance line; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, option-pipeline-auq.py; these tests only add checks; action: test added.
    def test_allowed_interactive_question_prints_the_provenance_line(self):
        ctx = self.assertAllow(self.ask_after(None))
        self.assertIsNotNone(ctx)
        self.assertTrue(ctx.startswith(LIB.AUQ_PROVENANCE_PREFIX), ctx)
        for part in (self.DID, "kind credential", "scout agent none", "reviewer agents none"):
            self.assertIn(part, ctx)

    # HOOK-CHANGE-TRIAGE 2026-11-28: option-pipeline-auq.py denies a question after a masked decide.py/flow_verify.py call and prints an allow provenance line; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, option-pipeline-auq.py; these tests only add checks; action: test added.
    def test_provenance_names_the_scout_and_reviewer_agent_ids_of_the_pipeline_record(self):
        hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        rec = valid_record("pr-prov-one", "sess-auq", "T1")
        write_record(hr.root, rec)
        escalate(hr, "d-s4-1", "binding conflict between two stated rules", reason=None, section4_condition=3, pipeline_ref="pr-prov-one")
        line = LIB.allowed_question_provenance(hr.root, "sess-auq", ["d-s4-1"])
        self.assertIn(rec["scout"]["agent_id"], line)
        self.assertIn(rec["reviews"][0]["agent_id"], line)
        self.assertIn("section 4 condition 3", line)
        # positive control: another session's ledger holds no such record, so nothing is printed
        # HOOK-CHANGE-TRIAGE 2026-11-28: option-pipeline-auq.py denies a question after a masked decide.py/flow_verify.py call and prints an allow provenance line; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, option-pipeline-auq.py; these tests only add checks; action: test added.
        self.assertEqual(LIB.allowed_question_provenance(hr.root, "sess-other", ["d-s4-1"]), "")
        self.assertEqual(LIB.allowed_question_provenance(hr.root, "sess-auq", ["d-absent-1"]), "")

    def test_headless_allow_context_is_unchanged(self):
        hr = self.hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
        escalate(hr, self.DID, "release token needed from the user")
        rc, out, err = hr.run(payload(self.TI), headless=True)
        self.assertNotIn(LIB.AUQ_PROVENANCE_PREFIX, json.dumps(out))


if __name__ == "__main__":
    unittest.main(verbosity=2)
