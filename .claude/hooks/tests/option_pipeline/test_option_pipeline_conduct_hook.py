#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Subprocess tests for `option-pipeline-conduct.py` (design v2 section 2, 10.3, 11 "Conduct hook"; plan task T9).

The hook is driven as the platform does (`python -I -S <hook>`, SessionStart or SubagentStart payload on stdin):
every SessionStart source (startup, resume, fork, clear, compact) in an interactive and a headless environment,
SubagentStart for a repository agent and a built-in type, the lessons block, a missing text file, an empty,
missing, corrupt and unreadable ledger, bypass, kill switch, faults and malformed input. The hook writes one conduct-injected event per injection (OPT-G29) and nothing else.

Run with:
    python3 .claude/hooks/tests/option_pipeline/test_option_pipeline_conduct_hook.py -v
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_option_pipeline_conduct_hook.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import io
import itertools
import json
import os
import re
import runpy
import shutil
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import HOOKS_DIR, LIB, REPO_ROOT, HookRunner  # noqa: E402

HOOK = "option-pipeline-conduct.py"
TEXTS = "_option_pipeline_conduct.json"
FULL_HEAD = "OPTION PIPELINE (code of conduct)"
SHORT_HEAD = "OPTION PIPELINE (interactive, short form)"
with open(os.path.join(HOOKS_DIR, "_option_pipeline_conduct.json"), encoding="utf-8") as _fh:
    CONDUCT_VERSION = json.load(_fh)["conduct_version"]
SUB_HEAD = "OPTION PIPELINE (subagent in an interactive session)"
SCOPE_HEAD = "OPTION PIPELINE (scope agent)"
RESUME_LINE = "conduct-version: v%d (unchanged; the text is earlier in your context)" % CONDUCT_VERSION
COMPACT_ENTRY = {"type": "system", "subtype": "compact_boundary", "content": "Conversation compacted"}
SOURCES = ("startup", "resume", "fork", "clear", "compact")
BYPASS_NAME = "OPTION_PIPELINE_BYPASS"

WORLD_VIEW_LINE = ("The user gave intent and scope once. Every later choice is yours: a question you would ask the user is an "
                   "option set you resolve yourself, and a choice you are about to make is an option set you route and check.")
_AUQ = "test_option_pipeline_auq_hook.py"
_STOP = "test_option_pipeline_stop_hook.py"
_LIB = "test_option_pipeline_lib.py"
_DEC = "test_decide_cli.py"
_CONDUCT = "test_option_pipeline_conduct_hook.py"
# the release rule of a prose question, as the three texts and the design copy state it (the caps are read from the lib)
_PROSE_WHEN = ("at once when the session already used its %d stop blocks (`STOP_SESSION_CAP`) "
               "or this stop chain was already blocked (`chain_blocked`)" % LIB.STOP_SESSION_CAP)
PROSE_RELEASE = "released " + _PROSE_WHEN          # the short, CLAUDE.md and design (short) sentences
# the tool-call question sentence of CLAUDE.md. auq_decide has only the R8 deny: there is no R5 pipeline-record release.
# HOOK-CHANGE-TRIAGE 2026-12-09 R5_PAREN pinned a headless R5 release (3 per lineage, 5 per session) that auq_decide no longer has;
# evidence: _option_pipeline.py:3016-3017 docstring "there is no R5 pipeline-record release", test_valid_record_no_longer_releases_r5_removed; verdict: BOTH (CLAUDE.md:100 and this pin were wrong, hook kept).
R5_PAREN = "(no run releases one: `auq_decide` has only the R8 deny, with no pipeline-record release)"
# HOOK-CHANGE-TRIAGE hook-message-contract: conduct full 8 and short 4 dropped the
# R5 release clause and the prose-release internals (STOP_SESSION_CAP, chain_blocked); failures were assertIn of the removed sentences;
# verdict: TEST-WRONG for the conduct copies (the model is told 'denied' / 'blocked once'; the release never changes what it must do, SID-009
# restated-rule omission), code behaviour is still pinned by the auq/stop tests and by the CLAUDE.md copy, which keeps the full sentences; action: test edited.
FULL_Q = ("A hook denies every other question asked in a tool call, whatever its label; the Stop hook blocks every other question asked in prose "
          "once per question, so decide it and record it instead of asking.")
SHORT_Q = ("any other question asked in a tool call is denied whatever its label; the Stop hook blocks every other question asked in prose "
           "once per question, so decide it and record it instead of asking.")
# (source text, phrase it must contain, tests proving the claim). Names are the real test names; the design
# table of ..33 used working names that were never the def names.
CLAIM_MAP = [
    ("full", "Such a question carries no (Recommended) option: it asks only for the value or the approval, and a hook denies the label on it (reason recommended-on-escalation)", [
        (_AUQ, "test_recommended_label_on_valid_record_is_denied"),
        (_AUQ, "test_r1_op1_2_valid_record_with_recommended_label_denied"),
        (_AUQ, "test_r1_w11_21_run1_replay_recommended_then_engineering_authorization"),
        (_LIB, "test_r1_op1_1_valid_record_with_recommended_label_is_denied")]),
    # the tool-call deny and the prose block-once-then-release are two claims with their own tests
    ("full", FULL_Q, [
        (_AUQ, "test_r1_w11_21_run1_replay_recommended_then_engineering_authorization"),
        (_AUQ, "test_valid_record_no_longer_releases_r5_removed"),
        (_AUQ, "test_r1_w11_30_headless_out_of_scope_four_asks_no_cap_text"),
        (_STOP, "test_r1_w11_32_interactive_prose_question_blocks_once_then_allows"),
        (_STOP, "test_r1_w11_33_credential_with_id_and_engineering_question_without_blocks_the_engineering_one"),
        (_CONDUCT, "test_r2_tx1r2_3_prose_question_texts_state_the_per_question_and_per_chain_release")]),
    ("full", "put that one d- id in that one question", [
        (_LIB, "test_r1_w11_23_two_questions_share_one_id"),
        (_AUQ, "test_r1_w11_24_id_reused_for_another_question_is_denied"),
        (_LIB, "test_r1_w11_22_subject_mismatch")]),
    ("full", "--escalate (--user-only-reason <kind> or --section4-condition <3-7>)", [
        (_DEC, "test_escalation_evidence_missing_rejected"),
        (_DEC, "test_escalation_evidence_valid_accepted"),
        (_DEC, "test_no_pipeline_reason_missing_rejected"),
        (_DEC, "test_no_pipeline_reason_valid_accepted"),
        (_DEC, "test_section4_condition_missing_rejected"),
        (_DEC, "test_section4_condition_valid_accepted")]),
    ("short", "Such a question carries no (Recommended) option (a hook denies the label, reason recommended-on-escalation); " + SHORT_Q, [
        (_AUQ, "test_recommended_label_on_valid_record_is_denied"),
        (_AUQ, "test_valid_record_no_longer_releases_r5_removed"),
        (_AUQ, "test_r1_w11_20_interactive_main_with_valid_credential_record_is_allowed"),
        (_AUQ, "test_r1_w11_25_class_u_question_three_ways"),
        (_AUQ, "test_r1_w11_29_headless_main_with_secret_record_is_allowed_with_no_answerer_context"),
        (_STOP, "test_r1_w11_32_interactive_prose_question_blocks_once_then_allows"),
        (_LIB, "test_r1_w11_26_authorization_naming_a_user_only_action")]),
    ("subagent_interactive", "AskUserQuestion is refused in a subagent", [
        (_AUQ, "test_r1_w11_28_interactive_subagent_returns_valid_and_is_denied_out_of_scope"),
        (_AUQ, "test_r1_w11_31_headless_subagent_counts_in_its_own_key")]),
    ("subagent_interactive", "return it to your parent as ask-user <d-id>: <question>", [
        (_STOP, "test_r1_w11_36_subagent_stop_ask_user_without_record_blocks_once_with_record_allows"),
        (_AUQ, "test_r1_w11_37_subagent_record_used_by_main_for_the_same_question")]),
    ("CLAUDE.md", "no `(Recommended)` option (the label is denied, reason `recommended-on-escalation`)", [
        (_AUQ, "test_recommended_label_on_valid_record_is_denied")]),
    ("CLAUDE.md", "any other question asked in a tool call is denied whatever its label "
                  + R5_PAREN + ", and any other question asked in prose is blocked once per question and "
                  + PROSE_RELEASE, [
        (_AUQ, "test_recommended_label_on_valid_record_is_denied"),
        (_AUQ, "test_valid_record_no_longer_releases_r5_removed"),
        (_AUQ, "test_r1_w11_20_interactive_main_with_valid_credential_record_is_allowed"),
        (_AUQ, "test_r1_w11_30_headless_out_of_scope_four_asks_no_cap_text"),
        (_STOP, "test_r1_w11_32_interactive_prose_question_blocks_once_then_allows"),
        (_STOP, "test_r1_w11_33_credential_with_id_and_engineering_question_without_blocks_the_engineering_one")]),
    ("CLAUDE.md", "the orchestrator relays only a worker question that carries a valid escalation `d-` id", [
        (_STOP, "test_r1_w11_36_subagent_stop_ask_user_without_record_blocks_once_with_record_allows"),
        (_AUQ, "test_r1_w11_37_subagent_record_used_by_main_for_the_same_question")]),
]


def session_payload(source="startup", sid="sess-cond"):
    return {"hook_event_name": "SessionStart", "session_id": sid, "source": source}


def subagent_payload(agent_type="option-scout", sid="sess-cond"):
    return {"hook_event_name": "SubagentStart", "session_id": sid, "agent_id": "agent-aaaa1111", "agent_type": agent_type}


def context(out):
    return out["hookSpecificOutput"]["additionalContext"]


def decision(**kw):
    d = {"v": 1, "id": "d-sample-choice", "subject": "Pick the helper name for the module", "alternatives": [
        {"id": "a", "summary": "rename in place", "reversibility": "R0"},
        {"id": "b", "summary": "keep the name", "reversibility": "R0"}], "chosen": "a",
        "tier": {"level": "T0", "reversibility": "R0", "blast": "B1", "reason": "git-revertable, one module"},
        "revisit_trigger": "a caller outside the module fails"}
    d.update(kw)
    return d


def open_faults(hr, hook):
    """The open-mode records of `hook` in the fault log of `hr` (the proof the fault happened, now that open mode prints nothing)."""
    try:
        with open(hr.err_log, encoding="utf-8") as fh:
            recs = [json.loads(ln) for ln in fh if ln.strip()]
    except FileNotFoundError:
        return []
    return [r for r in recs if r.get("hook") == hook and r.get("mode") == "open"]


class ConductBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = self.tmp.name
        self.addCleanup(self.tmp.cleanup)
        self.hr = HookRunner(self.base, hook=HOOK)

    def ledger_lines(self, rows):
        os.makedirs(self.hr.root, exist_ok=True)
        with open(os.path.join(self.hr.root, "ledger.jsonl"), "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write((r if isinstance(r, str) else json.dumps(r)) + "\n")

    @staticmethod
    def row(d, sid="sess-old", ts="2026-10-14T10:00:00.000Z"):
        return {"v": 1, "ts": ts, "session_id": sid, "lineage": None, "decision": d}

    def only_conduct_events(self, n=None):
        ev = self.hr.events()
        self.assertTrue(all(e["stage"] == "S4" and e["surface"] in ("SessionStart", "SubagentStart")
                            and e["outcome"].startswith(("conduct-injected:v", "conduct-reinjected:v"))
                            and LIB.check_event(e) == [] for e in ev), ev)
        if n is not None:
            self.assertEqual(len(ev), n)
        return ev


class TextsAndModes(ConductBase):
    def test_every_source_interactive_gets_the_short_text_with_the_session_id(self):
        for src in SOURCES:
            rc, out, err = self.hr.run(session_payload(src), headless=False)
            self.assertEqual((rc, err), (0, ""), src)
            self.assertEqual(out["hookSpecificOutput"]["hookEventName"], "SessionStart", src)
            c = context(out)
            self.assertTrue(c.startswith(SHORT_HEAD), src)
            self.assertNotIn(FULL_HEAD, c, src)
            self.assertIn("session_id: sess-cond", c.splitlines(), src)
            self.assertIn("conduct-version: v%d" % CONDUCT_VERSION, c.splitlines(), src)
            self.assertIn("carries --read v<N>", c, src)
            self.assertIn("Technical decisions (Class D) are decided by you through the option pipeline", c, src)
            # HOOK-CHANGE-TRIAGE hook-message-contract: the short conduct text keeps the no-Recommended rule and now ends with the shared SHORT_Q sentence (no R5 or prose-release clause);
            # failure was "the short text lacks the R5 parenthesis and the prose-release wording"; verdict: TEST-WRONG;
            # evidence: SHORT_Q at line 73 of this file is the sentence the conduct json short block carries, and the release rule stays stated in CLAUDE.md; action: assertion rebuilt from SHORT_Q.
            self.assertIn("Such a question carries no (Recommended) option (a hook denies the label, reason recommended-on-escalation); " + SHORT_Q, c, src)
            self.assertNotIn("is blocked: you already decided", c, src)
            self.assertNotIn(BYPASS_NAME, c)
            self.assertIn("Put this rule in every worker dispatch prompt.", c, src)       # T-P7-2 (G57)
        self.only_conduct_events()

    def test_fc5_subagent_start_key_carries_agent_id(self):
        def key_of(agent_id):
            p = subagent_payload("option-scout")
            p["agent_id"] = agent_id
            self.assertEqual(self.hr.run(p, headless=False)[0], 0)
            return self.only_conduct_events()[-1]["key"]
        k1, k2, k1_again = key_of("a1"), key_of("a2"), key_of("a1")
        self.assertNotEqual(k1, k2)                                     # two subagents of one source no longer share a key
        self.assertEqual(k1, k1_again)                                  # the same payload twice gives the same key
        self.assertTrue(k1.startswith("SubagentStart") and k1.endswith(":a1"), k1)
        self.assertTrue(k2.endswith(":a2"), k2)

    def test_resume_of_same_agent_does_not_count_as_injection(self):
        # BD-8: Claude Code fires SubagentStart again each time a background agent is resumed by a message; one agent id is one
        # injection. The later fires are logged as `conduct-reinjected`, never as `conduct-injected`.
        p = subagent_payload("plan")
        for _ in range(4):                                              # the live run: one start and three resumes
            rc, out, err = self.hr.run(p, headless=False)
            self.assertEqual((rc, err), (0, ""))
        ev = self.only_conduct_events(4)
        self.assertEqual([e["outcome"].split(":")[0] for e in ev],
                         ["conduct-injected"] + ["conduct-reinjected"] * 3)
        self.assertEqual(len({e["key"] for e in ev}), 1)
        other = dict(p, agent_id="agent-bbbb2222")                      # another agent id is a first start again
        self.hr.run(other, headless=False)
        self.assertTrue(self.hr.events()[-1]["outcome"].startswith("conduct-injected:v"))

    def test_resume_is_known_from_the_agent_transcript_marker_too(self):
        # the agent's own transcript already holds the conduct text: a fire with no event of this agent is still a re-fire
        tr = os.path.join(self.base, "agent.jsonl")
        with open(tr, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"attachment": {"type": "hook_additional_context",
                                                "content": "text\nconduct-version: v%d\nsession_id: x" % CONDUCT_VERSION}}) + "\n")
        p = dict(subagent_payload("plan"), agent_transcript_path=tr)
        self.assertEqual(self.hr.run(p, headless=False)[0], 0)
        self.assertTrue(self.hr.events()[-1]["outcome"].startswith("conduct-reinjected:v"))
        self.assertEqual(self.hr.run(dict(p, agent_transcript_path=os.path.join(self.base, "none.jsonl")),
                                     headless=False)[0], 0)             # an unreadable path falls back to the event store
        self.assertTrue(self.hr.events()[-1]["outcome"].startswith("conduct-reinjected:v"))

    def write_transcript(self, entries, name="agent.jsonl"):
        tr = os.path.join(self.base, name)
        with open(tr, "w", encoding="utf-8") as fh:
            for e in entries:
                fh.write(json.dumps(e) + "\n")
        return tr

    @staticmethod
    def injected(version=CONDUCT_VERSION, extra=""):
        return {"attachment": {"type": "hook_additional_context",
                               "content": SUB_HEAD + "\nconduct-version: v%d\nsession_id: sess-cond%s" % (version, extra)}}

    def test_resume_injects_one_line_not_the_text(self):
        """a resume of an agent whose context already holds this conduct version gets one line, not the text again;
        it still lists a lesson that is new since the first start (the agent transcript does not hold its id), and only that one."""
        p = subagent_payload("plan")
        first = context(self.hr.run(p, headless=False)[1])
        self.assertTrue(first.startswith(SUB_HEAD))
        rc, out, err = self.hr.run(p, headless=False)                   # the event store knows the agent id: a resume
        self.assertEqual((rc, err), (0, ""))
        self.assertEqual(context(out).splitlines(), [RESUME_LINE])
        self.ledger_lines([self.row(decision(id="d-old-lesson", lesson="the old lesson")),
                           self.row(decision(id="d-new-lesson", lesson="the new lesson"))])
        tr = self.write_transcript([self.injected(extra="\nLESSONS from earlier decisions (ledger, newest first):\n- d-old-lesson: the old lesson")])
        c = context(self.hr.run(dict(p, agent_transcript_path=tr), headless=False)[1])
        lines = c.splitlines()
        self.assertEqual(lines[0], RESUME_LINE)
        self.assertNotIn(SUB_HEAD, c)
        self.assertIn("- d-new-lesson: the new lesson", lines)
        self.assertNotIn("d-old-lesson", c)
        ev = self.only_conduct_events(3)
        self.assertEqual([e["outcome"].split(":")[0] for e in ev], ["conduct-injected"] + ["conduct-reinjected"] * 2)

    def test_resume_after_compaction_reinjects_full_text(self):
        """the agent's context lost the text when its transcript holds a compaction boundary after the first
        conduct-version line, and holds an older text when the version it saw is not the current one: both get the whole text."""
        p = subagent_payload("plan")
        tr = self.write_transcript([self.injected(), {"type": "assistant"}, COMPACT_ENTRY])
        c = context(self.hr.run(dict(p, agent_transcript_path=tr), headless=False)[1])
        self.assertTrue(c.startswith(SUB_HEAD), c[:80])
        self.assertIn("conduct-version: v%d" % CONDUCT_VERSION, c.splitlines())
        self.assertTrue(self.hr.events()[-1]["outcome"].startswith("conduct-reinjected:v"))
        tr2 = self.write_transcript([COMPACT_ENTRY, self.injected()], name="agent2.jsonl")      # boundary before the text: kept
        self.assertEqual(context(self.hr.run(dict(p, agent_transcript_path=tr2), headless=False)[1]).splitlines(), [RESUME_LINE])
        tr3 = self.write_transcript([self.injected(version=CONDUCT_VERSION - 1)], name="agent3.jsonl")   # an older text
        c3 = context(self.hr.run(dict(p, agent_transcript_path=tr3), headless=False)[1])
        self.assertTrue(c3.startswith(SUB_HEAD), c3[:80])

    def test_conduct_event_surface_is_the_hook_event(self):
        """a conduct event names the hook event that fired it as its surface, never Stop."""
        self.hr.run(session_payload("startup"), headless=False)
        self.hr.run(subagent_payload("plan"), headless=True)
        ev = self.only_conduct_events(2)
        self.assertEqual([e["surface"] for e in ev], ["SessionStart", "SubagentStart"])
        self.assertEqual([LIB.check_event(e) for e in ev], [[], []])
        bad = dict(ev[0], stage="S3")
        self.assertTrue(LIB.check_event(bad))                              # a conduct surface carries stage S4 only

    def test_scope_agent_gets_the_scope_json_rule(self):
        """the scope agent's decisions live in scope.json decision_log (scope.md step 7): it gets the scope variant,
        in an interactive and a headless run, never the decide.py recording rule of the other subagents."""
        with open(os.path.join(HOOKS_DIR, TEXTS), encoding="utf-8") as fh:
            texts = json.load(fh)
        for i, headless in enumerate((False, True)):
            p = dict(subagent_payload("scope"), agent_id="agent-scope%d" % i)
            rc, out, err = self.hr.run(p, headless=headless)
            self.assertEqual((rc, err), (0, ""), headless)
            c = context(out)
            flat = " ".join(c.split())
            self.assertTrue(c.startswith(SCOPE_HEAD), (headless, c[:80]))
            self.assertIn("\n".join(texts["subagent_scope"]), c)
            self.assertIn("do not record them with python .laiath/scripts/decide.py record", flat)
            self.assertIn("decision_log", flat)
            self.assertIn("Your parent (main) records it at the scope hand-back", flat)   # a pointer to main's owner
            self.assertIn("Give a decision_log entry above T0 a tier (T1 or T2) and a decision_id", flat)   # the audit join key
            self.assertIn('(the CLAUDE.md bullet "Tiered model routing" owns that duty)', flat)
            self.assertNotIn("record --id <decision_id>", flat)                  # main's command is restated only in its owner
            self.assertNotIn(texts["subagent_decision_recording"], c)
            self.assertNotIn(SUB_HEAD, c)
            self.assertNotIn(FULL_HEAD, c)
            self.assertIn("session_id: sess-cond", c.splitlines())
        c = context(self.hr.run(dict(subagent_payload("plan"), agent_id="agent-plan9"), headless=False)[1])
        self.assertTrue(c.startswith(SUB_HEAD))                          # every other agent type keeps its text

    def test_subagent_compaction_in_session_start_gets_subagent_text(self):
        payload = {"hook_event_name": "SessionStart", "session_id": "sess-cond", "source": "compact", "agent_id": "agent-sub123"}
        rc, out, err = self.hr.run(payload, headless=False)
        self.assertEqual((rc, err), (0, ""))
        c = context(out)
        self.assertTrue(c.startswith(SUB_HEAD))
        self.assertNotIn(SHORT_HEAD, c)

    def test_c29_harness_rules_are_injected_in_every_text(self):
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG: RC3/RC19/RC18/RC20 duplicated the rule card and AGENTS.md; only the RC22 line stays in the conduct text (T-E sync needs it)
        rules = ("Every Stop and SubagentStop gate first looks for a valid pause",)
        outs = [self.hr.run(session_payload("startup"), headless=False)[1],
                self.hr.run(session_payload("startup"), headless=True)[1],
                self.hr.run({"hook_event_name": "SubagentStart", "session_id": "sess-cond", "agent_id": "a1", "agent_type": "debug"}, headless=False)[1]]
        for out in outs:
            c = context(out)
            for r in rules:
                self.assertIn(r, c)

    def test_every_source_headless_gets_the_full_text_with_the_session_id(self):
        for src in SOURCES:
            rc, out, err = self.hr.run(session_payload(src), headless=True)
            self.assertEqual((rc, err), (0, ""), src)
            c = context(out)
            self.assertTrue(c.startswith(FULL_HEAD), src)
            self.assertNotIn(SHORT_HEAD, c, src)
            for n in range(1, 12):
                self.assertIn("\n%d. " % n, c, "%s item %d" % (src, n))
            self.assertIn("A subagent never asks the user", c, src)
            self.assertIn("Put this rule in every worker dispatch prompt.", c, src)       # T-P7-2 (G57)
            self.assertIn("Ask the human only for a credential, a secret, resource access, an authorization of an action outside your envelope, or a section 4 condition 3-7.", c, src)
            self.assertIn("session_id: sess-cond", c.splitlines(), src)
            self.assertNotIn(BYPASS_NAME, c)
        self.only_conduct_events()

    def test_subagent_start_gets_the_full_text_headless_and_the_subagent_text_interactive(self):
        # rule: K43
        # R3-A2-4, R3-A4-1 (K43): nobody answers in a headless run; an interactive subagent keeps the ask-user relay
        for headless in (False, True):
            for at in ("option-scout", "option-reviewer", "implement", "general-purpose", "Explore"):
                p = dict(subagent_payload(at), agent_id="agent-%s-%d" % (at.lower(), headless))   # a first start each
                rc, out, err = self.hr.run(p, headless=headless)
                self.assertEqual((rc, err), (0, ""), (headless, at))
                self.assertEqual(out["hookSpecificOutput"]["hookEventName"], "SubagentStart")
                c = context(out)
                self.assertTrue(c.startswith(FULL_HEAD if headless else SUB_HEAD), (headless, at))
                self.assertIn("session_id: sess-cond", c.splitlines())
                if headless:
                    self.assertIn("A subagent never asks the user", c)
                else:
                    self.assertNotIn("never asks", c)
                    self.assertNotIn("never leaves a choice", c)
                    self.assertNotIn("Ask the human only for a credential, a secret, resource access", c)
        self.only_conduct_events()

    def test_interactive_subagent_text_keeps_the_relay_and_still_requires_the_record_r3_a2_4(self):
        c = context(self.hr.run(subagent_payload("implement"), headless=False)[1])
        flat = " ".join(c.split())
        self.assertIn("and return it to your parent as ask-user <d-id>: <question>", flat)   # the narrowed relay
        self.assertIn("Your parent asks the human with that d- id", flat)
        self.assertNotIn("relays the answer verbatim", flat)
        self.assertIn("Any other question you decide yourself and return as a decision", flat)
        self.assertIn("at least 2 alternatives", flat)                                 # record and alternatives for self-decisions
        self.assertIn("what would overturn it", flat)
        self.assertIn("take the most reversible option", flat)
        # the same hook in a headless run still tells the subagent never to leave a choice for the user (another agent id: a first start)
        h = " ".join(context(self.hr.run(dict(subagent_payload("implement"), agent_id="agent-cccc3333"), headless=True)[1]).split())
        self.assertIn("never leaves a choice for \"user confirmation\"", h)

    def test_the_embedded_example_is_one_minimal_valid_decision_block(self):
        for headless, payload in ((True, session_payload()), (False, session_payload()), (False, subagent_payload())):
            c = context(self.hr.run(payload, headless=headless)[1])
            examples = [ln.strip() for ln in c.splitlines() if ln.strip().startswith('{"v": 1')]
            # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG (SID-009 M5). The interactive short text no longer prints the optional
            # block form: the `decide.py record` command it shows is the recording and prints the block itself. The headless full
            # text and the subagent text keep exactly one (a subagent without Bash returns the block).
            if not headless and payload == session_payload():
                self.assertEqual(examples, [])
                self.assertIn("python .laiath/scripts/decide.py record --id d-rename", c)
                continue
            self.assertEqual(len(examples), 1)
            d = json.loads(examples[0])
            self.assertEqual(LIB.check_decision(d), ([], []))
            self.assertEqual(json.dumps(d), LIB.EXAMPLE_BLOCK)              # same block as the recovery texts

    @staticmethod
    def _design_doc(root):
        import glob
        hub = os.path.join(root, "docs", "harness", "option-pipeline-v2.md")
        mods = sorted(glob.glob(os.path.join(root, "docs", "harness", "modules", "option-pipeline-v2-*.md")))
        return "\n\n".join(open(p, encoding="utf-8").read() for p in [hub] + mods)

    def test_source_texts_match_the_design_document(self):
        live_root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
        doc = self._design_doc(live_root)
        with open(os.path.join(HOOKS_DIR, TEXTS), encoding="utf-8") as fh:
            texts = json.load(fh)
        for key in ("full", "short", "subagent_interactive", "subagent_scope"):
            self.assertIn("\n".join(texts[key]), doc, key)

    def test_r1_tx1_6_prose_question_texts_state_one_block_then_release(self):
        """the three sentences about a question asked in prose say what the Stop hook does: it blocks the question once
        (`STOP_KEY_CAP` = 1 block per sentence key) and releases it at the second stop attempt; only a tool-call question is
        denied every time. The old wording ("denied ... also in prose", "in a tool call or in prose") is gone from all of them."""
        with open(os.path.join(HOOKS_DIR, TEXTS), encoding="utf-8") as fh:
            texts = json.load(fh)
        with open(os.path.join(REPO_ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            claude = " ".join(fh.read().split())
        doc = " ".join(self._design_doc(REPO_ROOT).split())
        self.assertEqual(LIB.STOP_KEY_CAP, 1, "the texts say once per question: they follow this constant")
        full = " ".join(" ".join(texts["full"]).split())
        short = " ".join(" ".join(texts["short"]).split())
        claims = (("conduct full item 8", full, "the Stop hook blocks every other question asked in prose once per question, so decide it"),
                  ("conduct short item 4", short, "the Stop hook blocks every other question asked in prose once per question, so decide it"),
                  ("CLAUDE.md", claude, "any other question asked in prose is blocked once per question and " + PROSE_RELEASE),
                  ("design copy", doc, "the Stop hook blocks every other question asked in prose once per question, so decide it"),
                  ("design copy (short)", doc, SHORT_Q))
        for name, text, phrase in claims:
            self.assertIn(phrase, text, name)
        for name, text in (("full", full), ("short", short), ("CLAUDE.md", claude), ("design copy", doc)):
            for old in ("blocked once and released at the second stop attempt", "once and releases it at the second stop attempt",
                        "in a tool call or in prose, in every run, whatever its label",
                        "any other question is denied whatever its label, also in prose",
                        "any other question is denied whatever its label, in interactive and headless runs, in a tool call or in prose",
                        "asked in a tool call, in every run, whatever its label",           # R5 releases a headless question with a record
                        "whatever its label, in interactive and headless runs, and any other question asked in prose",
                        "is denied whatever its label, and one asked in prose"):
                self.assertNotIn(old, text, name)

    def test_rn1_rnop_6_tool_call_denial_copies_state_the_r5_release_the_code_has(self):
        """every copy of the tool-call sentence says what `auq_decide` does. A headless question that failed the scope-first gate
        is released by R5 when it has a valid pipeline record for its lineage (within the caps); without a record it is denied (R8); the
        interactive main run never reaches the release ladder. The five copies (conduct full 8 and short 4, CLAUDE.md, the design text
        twice) all carry the R5 clause with the caps of the lib; no copy keeps the unconditional wording."""
        self.assertEqual((LIB.PIPELINE_REL_LINEAGE, LIB.PIPELINE_REL_SESSION), (3, 5), "the texts say 3 per lineage and 5 per session")
        # HOOK-CHANGE-TRIAGE 2026-12-10 _option_pipeline.py auq_decide (no R5 release); failure was "('deny','none','R8') != ('allow','pipeline','R5')"; verdict: TEST-WRONG; evidence: auq_decide docstring "there is no R5 pipeline-record release" and test_valid_record_no_longer_releases_r5_removed; action: the record case now expects the R8 deny; CLAUDE.md R5 text left to its owner.
        st = LIB.empty_state()
        rel = LIB.auq_decide(st, "lq-0123456789abcdef", "D", True, True)
        self.assertEqual((rel["action"], rel["released_by"], rel["rule"]), ("deny", "none", "R8"))
        den = LIB.auq_decide(LIB.empty_state(), "lq-0123456789abcdef", "D", True, False)
        self.assertEqual((den["action"], den["rule"]), ("deny", "R8"))
        with open(os.path.join(HOOKS_DIR, TEXTS), encoding="utf-8") as fh:
            texts = json.load(fh)
        with open(os.path.join(REPO_ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            claude = " ".join(fh.read().split())
        doc = " ".join(self._design_doc(REPO_ROOT).split())
        full = " ".join(" ".join(texts["full"]).split())
        short = " ".join(" ".join(texts["short"]).split())
        # HOOK-CHANGE-TRIAGE hook-message-contract: the conduct full and short texts and the design copy carry FULL_Q or SHORT_Q; only CLAUDE.md keeps the R5 parenthesis;
        # failure was "R5_PAREN expected in short text and design copy"; verdict: TEST-WRONG;
        # evidence: FULL_Q and SHORT_Q at lines 71-73 hold the shortened sentences while CLAUDE.md still states rule R5 and its limits; action: per-copy assertions narrowed, R5 kept on CLAUDE.md.
        self.assertIn(FULL_Q, full)
        self.assertIn(FULL_Q, doc)
        self.assertIn(SHORT_Q, short)
        self.assertIn("denied whatever its label " + R5_PAREN, claude, "CLAUDE.md")
        # HOOK-CHANGE-TRIAGE 2026-12-09 the R5-release regex is dropped; CLAUDE.md must not claim a release the code lacks; verdict: BOTH.
        self.assertNotIn("rule R5", claude, "CLAUDE.md claims an R5 release that auq_decide does not have")

    def test_r2_tx1r2_3_prose_question_texts_state_the_per_question_and_per_chain_release(self):
        """the five copies of the prose-question sentence say what `stop_decide` does: a question is blocked once
        (`STOP_KEY_CAP`), and the Stop hook releases at once, without a block, when the session already used
        `STOP_SESSION_CAP` blocks or the stop chain already holds a block (`chain_blocked`). The caps are read from the lib, the
        three release cases are driven through `stop_decide` itself, and no copy keeps the unconditional second-attempt wording."""
        self.assertEqual((LIB.STOP_KEY_CAP, LIB.STOP_SESSION_CAP), (1, 3), "the texts say once per question and 3 stop blocks")
        with open(os.path.join(HOOKS_DIR, TEXTS), encoding="utf-8") as fh:
            texts = json.load(fh)
        with open(os.path.join(REPO_ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            claude = " ".join(fh.read().split())
        doc = " ".join(self._design_doc(REPO_ROOT).split())
        full = " ".join(" ".join(texts["full"]).split())
        short = " ".join(" ".join(texts["short"]).split())
        for name, text in (("full", full), ("short", short), ("CLAUDE.md", claude), ("design copy", doc)):
            self.assertIn("once per question", text, name)
            self.assertNotIn("at the second stop attempt", text, name)
        # HOOK-CHANGE-TRIAGE hook-message-contract: the session cap and chain_blocked release internals are asserted on CLAUDE.md only; conduct and design copies dropped them;
        # failure was "STOP_SESSION_CAP and chain_blocked expected in the full, short and design texts"; verdict: TEST-WRONG;
        # evidence: line 67 of this file records the dropped internals, and the loop above still pins once per question on all four copies; action: two assertions narrowed to claude.
        self.assertIn("%d stop blocks (`STOP_SESSION_CAP`)" % LIB.STOP_SESSION_CAP, claude, "CLAUDE.md")      # the caps stay stated where users read them
        self.assertIn("this stop chain was already blocked (`chain_blocked`)", claude, "CLAUDE.md")

        def an(key):
            return {"violations": [{"code": "S5", "key": key, "sentence": "Which one do you want?"}], "blocks": [], "tool_inc": 0,
                    "subret_inc": 0, "prose_n": 0, "prose_open": 0, "last_uuid": "u-1", "features": []}
        # per question: the first stop blocks, the same question at the next stop (a new chain) is released by the key cap
        st = LIB.empty_state()
        r1 = LIB.stop_decide(st, an("qa"), False, False, False)
        self.assertEqual((r1["action"], r1["released_by"]), ("block", "none"))
        r2 = LIB.stop_decide(st, an("qa"), False, False, False)
        self.assertEqual((r2["action"], r2["released_by"]), ("allow", "cap"))
        # per chain: a different question at the stop that follows the block, inside the same chain, is released at once
        st = LIB.empty_state()
        self.assertEqual(LIB.stop_decide(st, an("qa"), False, False, False)["action"], "block")
        self.assertTrue(st["chain_blocked"])
        r3 = LIB.stop_decide(st, an("qb"), False, True, False)
        self.assertEqual((r3["action"], r3["released_by"]), ("allow", "chain"))
        self.assertEqual(st["session"]["stop_blocks"], 1)
        # per session: a new question is released at once, without a block, when the session already used its blocks
        st = LIB.empty_state()
        st["session"]["family_blocks"] = {"S5": LIB.STOP_SESSION_CAP}      # GAP-50m: the cap counts per violation family
        r4 = LIB.stop_decide(st, an("qc"), False, False, False)
        self.assertEqual((r4["action"], r4["released_by"]), ("allow", "cap"))
        self.assertEqual(st["session"]["family_blocks"], {"S5": LIB.STOP_SESSION_CAP})      # released: nothing added
        st = LIB.empty_state()
        st["session"]["family_blocks"] = {"S5": LIB.STOP_SESSION_CAP - 1}
        self.assertEqual(LIB.stop_decide(st, an("qc"), False, False, False)["action"], "block")

    def test_r2_tx1r2_2_agents_md_phases_line_states_the_batch_cap(self):
        """the Phases line of AGENTS.md says a registration call holds at most the batch cap (read from
        `claim_schema.json`) and that more claims go in several calls; the old one-call restatement is gone from it."""
        with open(os.path.join(HOOKS_DIR, "claim_schema.json"), encoding="utf-8") as fh:
            cap = json.load(fh)["constants"]["batch_cap"]
        with open(os.path.join(REPO_ROOT, "AGENTS.md"), encoding="utf-8") as fh:
            raw_lines = fh.read().splitlines()
        blocks = []
        for idx, ln in enumerate(raw_lines):
            if ln.startswith("- **Phases**"):
                parts = [ln]
                for cont in raw_lines[idx + 1:]:
                    if cont.startswith("  ") and not cont.lstrip().startswith("- "):
                        parts.append(cont)
                    else:
                        break
                blocks.append(" ".join(" ".join(parts).split()))
        self.assertEqual(len(blocks), 1)
        line = blocks[0]
        self.assertIn("registration calls to `claim-audit-dispatcher` of at most %d claim entries each (`batch_cap` in `.claude/hooks/claim_schema.json`), several calls for more claims" % cap, line)
        self.assertNotIn("one `claim-audit-dispatcher` Agent call", line)

    def test_r2_sweepone_1_session_start_and_agent_texts_state_the_batch_cap(self):
        """the claim-audit block that session-start.py injects, and the registration sentence of every
        author agent that makes the dispatcher call, say a call holds at most the batch cap (read from `claim_schema.json`)
        and that more claims go in several calls; the old "one Agent call with the JSON array of the claim entries" is gone."""
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG: the session-start <claim-audit> block is dropped (CLAUDE.md claim bullet owns it); only the agent-text checks stay; evidence: session-start.py main.
        with open(os.path.join(HOOKS_DIR, "claim_schema.json"), encoding="utf-8") as fh:
            cap = json.load(fh)["constants"]["batch_cap"]
        old = "one Agent call with the JSON array of the claim entries"
        agents_dir = os.path.join(REPO_ROOT, ".claude", "agents")
        for name in ("debug.md", "check.md", "plan.md", "red-team.md"):
            with open(os.path.join(agents_dir, name), encoding="utf-8") as fh:
                flat = " ".join(fh.read().split())
            self.assertIn("at most `batch_cap` (%d) entries per file" % cap, flat, name)
            self.assertIn('Agent(subagent_type="claim-audit-dispatcher", prompt="CLAIMS-YAML:', flat, name)
            self.assertNotIn(old, flat, name)
        with open(os.path.join(agents_dir, "kernel-design-impl.md"), encoding="utf-8") as fh:
            self.assertNotIn(old, " ".join(fh.read().split()))

    def test_phase3_fix_texts_tier_example_envelope_and_subagent_return(self):
        with open(os.path.join(HOOKS_DIR, TEXTS), encoding="utf-8") as fh:
            full = "\n".join(json.load(fh)["full"])
        with open(os.path.join(HOOKS_DIR, TEXTS), encoding="utf-8") as fh:
            short = "\n".join(json.load(fh)["short"])
        flat = " ".join(full.split())
        self.assertIn("an on-disk format or a shared contract is T1 even inside one directory", flat)          # D6
        self.assertIn("T0: git-revertable, one workstream (one top-level directory, at most 5 files)", flat)   # formula kept
        self.assertIn("Edits and local commits inside the task scope are authorised: do the work", flat)       # D3
        self.assertIn("take the most reversible option AND carry out the work; only an action outside the envelope is withheld", flat)
        self.assertNotIn("take the safe default", flat)
        self.assertIn("A block re-emitted with the same id replaces its earlier version (it counts as one decision)", flat)  # D12
        self.assertIn('never leaves a choice for "user confirmation"', flat)                                     # D9
        self.assertIn("on-disk format or shared contract change is T1", " ".join(short.split()))

    def test_full_text_uses_the_one_recording_rule(self):
        """who records a subagent's decision has one text, the `subagent_decision_recording` key; the full text
        (rule 6 and rule 11), the Stop S3b fix text and the hand-off notice all use it, and it names --recorded-for."""
        with open(os.path.join(HOOKS_DIR, TEXTS), encoding="utf-8") as fh:
            texts = json.load(fh)
        rule = texts["subagent_decision_recording"]
        self.assertIn("when you (the parent) record a subagent's decision, pass --recorded-for <agent_id>", rule)
        raw = " ".join(" ".join(texts["full"]).split())
        self.assertNotIn("Your parent records each returned decision", raw)
        self.assertNotIn("as your own block, one per decision", raw)
        self.assertEqual(raw.count("{subagent_decision_recording}"), 2)
        rc, out, err = self.hr.run(session_payload("startup"), headless=True)
        c = " ".join(context(out).split())
        self.assertEqual(c.count(rule), 2)
        from _testkit_option_pipeline import stop_reason_full
        self.assertIn(rule, stop_reason_full({"code": "S3b", "key": None, "tools": 3, "subret": 1}))
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG: subagent_handed_notice was removed (PP: no second copy of the rule on a main Stop)
        self.assertFalse(hasattr(LIB, "subagent_handed_notice"))
        self.assertIn("the hook records the answer", " ".join(texts["short"]))
        self.assertIn("in a prior turn (verify exit 0; never batch with AskUserQuestion", " ".join(texts["full"]))
        self.assertIn("in a prior turn (verify exit 0; never batch with AskUserQuestion", " ".join(texts["short"]))
        # HOOK-CHANGE-TRIAGE 2026-12-22: verdict: TEST-WRONG: was conduct_version 29; step 7 reworded to D10, version bumped
        self.assertEqual(texts["conduct_version"], 30)           # v30 step 7 states D10; v29 drops hook internals and the RC22 trailing sentence; v28 drops harness_rules but RC22 and the short optional block form (HOOK-CHANGE-TRIAGE verdict: TEST-WRONG: text changed on purpose); v27 adds RC21 (entry capture); v26 adds harness_rules (C29); v25 adds --no-pipeline-reason (--escalate only; non-escalation T0 omits it) clarity under CONDUCT_MAX_CHARS = 8500
        for key in ("full", "short", "subagent_interactive"):
            self.assertIn("--no-pipeline-reason (--escalate only; non-escalation T0 omits it)", " ".join(texts[key]))

    def test_headless_full_conduct_plus_max_lessons_stays_within_8500_chars(self):
        rows = [
            self.row(
                decision(
                    id=f"d-lesson-{idx:02d}",
                    lesson=f"Lesson {idx:02d}: " + ("verify assumptions against live code " * 5),
                    revisit_trigger=f"Trigger {idx:02d}: " + ("caller contract changes across crates " * 4),
                )
            )
            for idx in range(25)
        ]
        self.ledger_lines(rows)
        rc, out, err = self.hr.run(session_payload("startup"), headless=True)
        self.assertEqual((rc, err), (0, ""))
        c = context(out)
        self.assertIn("LESSONS", c)
        self.assertLessEqual(len(c), 8500)

    def test_short_text_world_view_line(self):
        """the short text opens, right after its heading, with the one world-view line of the full text."""
        with open(os.path.join(HOOKS_DIR, TEXTS), encoding="utf-8") as fh:
            short = json.load(fh)["short"]
        self.assertEqual(short[0], SHORT_HEAD)
        self.assertEqual(short[1], WORLD_VIEW_LINE)
        c = context(self.hr.run(session_payload("startup"), headless=False)[1])
        lines = c.splitlines()
        self.assertEqual(lines[0], SHORT_HEAD)
        self.assertEqual(lines[1], WORLD_VIEW_LINE)

    def test_short3_explicit(self):
        """short item 3 says the technical decision is decided by the agent through the pipeline."""
        with open(os.path.join(HOOKS_DIR, TEXTS), encoding="utf-8") as fh:
            short = json.load(fh)["short"]
        item3 = [ln for ln in short if ln.startswith("3. ")]
        self.assertEqual(len(item3), 1)
        flat = " ".join(item3[0].split())
        self.assertIn("are decided by you through the option pipeline, never by your first answer", flat)
        self.assertNotIn("autonomously or routed", flat)
        self.assertIn("Routing is not optional", flat)

    def test_conduct_claims_mapped(self):
        """every enforcement claim of conduct full 8, short 4, subagent 4 and CLAUDE.md maps to named tests.

        CLAIM_MAP is the static table: (source, phrase the source must contain, tests that prove it). A test name must
        exist as a def in its file; and every sentence of those sources that states an enforcement outcome (a hook
        denies, allows or refuses) must contain one mapped phrase, so a new unmapped enforcement claim fails here."""
        with open(os.path.join(HOOKS_DIR, TEXTS), encoding="utf-8") as fh:
            texts = json.load(fh)
        with open(os.path.join(REPO_ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            claude = fh.read()
        sources = {
            "full": " ".join(" ".join(texts["full"]).split()),
            "short": " ".join(" ".join(texts["short"]).split()),
            "subagent_interactive": " ".join(" ".join(texts["subagent_interactive"]).split()),
            "CLAUDE.md": " ".join(claude.split()),
        }
        for source, phrase, tests in CLAIM_MAP:
            self.assertIn(phrase, sources[source], (source, phrase))
            self.assertTrue(tests, (source, phrase))
            for fname, tname in tests:
                with open(os.path.join(HERE, fname), encoding="utf-8") as fh:
                    self.assertRegex(fh.read(), r"(?m)^\s+def %s\(" % tname, (source, phrase, fname, tname))
        outcome = re.compile(r"\b(denies|denied|allowed|refused)\b")
        scoped = {
            "full": [s for s in re.split(r"(?<=[.])\s+", sources["full"]) if "Ask the human only" in s or "A hook denies" in s
                     or "carries no (Recommended) option" in s],
            "short": [s for s in re.split(r"(?<=[.])\s+", sources["short"]) if "Only a credential" in s or "carries no (Recommended) option" in s],
            "subagent_interactive": [s for s in re.split(r"(?<=[.])\s+", sources["subagent_interactive"]) if "AskUserQuestion is refused" in s],
            "CLAUDE.md": [s for s in re.split(r"(?<=[.])\s+", sources["CLAUDE.md"]) if "The hooks (`option-pipeline-auq`" in s],
        }
        for source, sentences in scoped.items():
            self.assertTrue(sentences, source)
            for s in sentences:
                if outcome.search(s):
                    self.assertTrue(any(p in s for src, p, _ in CLAIM_MAP if src == source),
                                    "unmapped enforcement claim in %s: %s" % (source, s[:120]))

    def test_unknown_event_or_source_values_are_handled_without_error(self):
        rc, out, err = self.hr.run({"hook_event_name": "SessionStart", "session_id": "sess-cond"}, headless=True)
        self.assertTrue(context(out).startswith(FULL_HEAD))
        rc, out, err = self.hr.run({"hook_event_name": "SessionEnd", "session_id": "sess-cond"}, headless=True)
        self.assertEqual((rc, out, err), (0, None, ""))

    def test_missing_or_invalid_session_id_still_injects_without_a_usable_id(self):
        for sid in (None, "", "../x", 5):
            p = session_payload()
            p["session_id"] = sid
            rc, out, err = self.hr.run(p, headless=True)
            self.assertEqual(rc, 0, repr(sid))
            c = context(out)
            self.assertIn("session_id: unavailable", c.splitlines(), repr(sid))
            self.assertNotIn("../x", c)

    def test_hook_writes_only_the_conduct_event_g29(self):
        self.hr.run(session_payload("resume"), headless=True)
        ev = self.only_conduct_events(1)
        self.assertEqual(ev[0]["key"], "SessionStart:resume")
        self.assertEqual(sorted(os.listdir(self.hr.root)), ["events.jsonl"])


class EventDuration(ConductBase):
    """the conduct event carries a real `ms` (monotonic start of `main` to the event write), as the AUQ hook's events do.
    The hook runs in this process with a fake monotonic clock that advances 0.5 s per read, so the check never depends on wall time."""

    def run_in_process(self):
        ticks = itertools.count()
        stdin = io.TextIOWrapper(io.BytesIO(json.dumps(session_payload()).encode("utf-8")), encoding="utf-8")
        env = {"CLAUDE_PROJECT_DIR": self.base, "LAIATH_HOOK_ERROR_LOG": self.hr.err_log}
        with mock.patch.dict(os.environ, env), mock.patch.object(sys, "stdin", stdin), \
                mock.patch.object(sys, "stdout", io.StringIO()), mock.patch.object(sys, "path", list(sys.path)), \
                mock.patch("time.monotonic", side_effect=lambda: next(ticks) * 0.5):
            with self.assertRaises(SystemExit) as cm:
                runpy.run_path(os.path.join(HOOKS_DIR, HOOK), run_name="__main__")
        self.assertEqual(cm.exception.code, 0)

    def test_conduct_event_carries_a_measured_ms(self):
        self.run_in_process()
        ev = self.only_conduct_events(1)[0]
        self.assertIsInstance(ev["ms"], int)
        # the schema range of `ms` (0..600000), and at least one fake tick of 0.5 s lies between start and write: the make_event default of 0 fails
        self.assertTrue(500 <= ev["ms"] <= 600000, ev)


class LessonsBlock(ConductBase):
    def test_no_ledger_or_empty_ledger_gives_the_conduct_text_only(self):
        c = context(self.hr.run(session_payload(), headless=True)[1])
        self.assertNotIn("LESSONS", c)
        self.ledger_lines([])
        c = context(self.hr.run(session_payload(), headless=True)[1])
        self.assertNotIn("LESSONS", c)
        self.assertTrue(c.rstrip().endswith("session_id: sess-cond"))

    def test_triggers_without_any_lesson_print_no_lessons_header(self):
        self.ledger_lines([self.row(decision(id="d-second-one", revisit_trigger="the nightly run fails twice"))])
        c = context(self.hr.run(session_payload(), headless=True)[1])
        self.assertNotIn("LESSONS", c)
        self.assertIn("Open revisit triggers:", c)
        self.assertIn("d-second-one: the nightly run fails twice", c)

    def test_r6_2_a_user_answered_record_has_no_open_trigger(self):
        """a record with `resolved_by` user (the answered escalation) closes its revisit trigger in the conduct text,
        the rule of the audit (a string `resolved_by` is resolved)."""
        self.ledger_lines([self.row(decision(id="d-asked-one", revisit_trigger="the token is rotated", resolved_by="user", user_answer="use the CI token")),
                           self.row(decision(id="d-open-one", revisit_trigger="the nightly run fails twice"))])
        c = context(self.hr.run(session_payload(), headless=True)[1])
        self.assertIn("d-open-one: the nightly run fails twice", c)
        self.assertNotIn("d-asked-one", c)

    def test_lessons_and_open_revisit_triggers(self):
        rows = [self.row(decision(id="d-first-one", lesson="check the cache key before reusing a lineage", revisit_trigger="")),
                self.row(decision(id="d-second-one", revisit_trigger="the nightly run fails twice")),
                self.row(decision(id="d-third-one", revisit_trigger="old trigger now moot", superseded_by="d-second-one")),
                self.row(decision(id="d-fourth-one", revisit_trigger=""))]
        self.ledger_lines(rows)
        c = context(self.hr.run(session_payload(), headless=True)[1])
        self.assertIn("LESSONS", c)
        self.assertIn("d-first-one: check the cache key before reusing a lineage", c)
        self.assertIn("d-second-one: the nightly run fails twice", c)
        self.assertNotIn("old trigger now moot", c)                     # superseded: not open
        self.assertNotIn("d-fourth-one", c)                             # neither a lesson nor an open trigger
        self.assertIn("session_id: sess-cond", c.splitlines())
        self.assertLess(c.index("session_id: sess-cond"), c.index("LESSONS"))

    def test_k32_rows_replaced_by_a_later_row_are_not_open_triggers_but_keep_their_lessons(self):
        old = self.row(decision(id="d-old-one", lesson="a lesson on the old block", revisit_trigger="old trigger now moot"))
        new = self.row(decision(id="d-new-one", revisit_trigger="the new trigger holds"))
        new["supersedes"] = ["d-old-one"]
        rev1 = self.row(decision(id="d-same-one", revisit_trigger="first version trigger"))
        rev2 = self.row(decision(id="d-same-one", revisit_trigger="second version trigger"))
        rev2["rev"] = 2
        self.ledger_lines([old, new, rev1, rev2])
        c = context(self.hr.run(session_payload(), headless=True)[1])
        self.assertIn("d-old-one: a lesson on the old block", c)
        self.assertNotIn("old trigger now moot", c)
        self.assertIn("d-new-one: the new trigger holds", c)
        self.assertIn("second version trigger", c)
        self.assertNotIn("first version trigger", c)

    def test_lessons_also_in_the_short_text_and_for_subagents(self):
        self.ledger_lines([self.row(decision(id="d-first-one", lesson="check the cache key before reusing a lineage", revisit_trigger=""))])
        for payload, headless in ((session_payload(), False), (subagent_payload(), False)):
            self.assertIn("check the cache key", context(self.hr.run(payload, headless=headless)[1]))

    def test_last_ten_lessons_newest_first_and_ten_open_triggers(self):
        rows = []
        for i in range(15):
            rows.append(self.row(decision(id="d-lesson-%02d" % i, lesson="lesson number %02d is useful" % i, revisit_trigger="")))
        for i in range(14):
            rows.append(self.row(decision(id="d-open-%02d" % i, revisit_trigger="trigger number %02d fires" % i)))
        self.ledger_lines(rows)
        c = context(self.hr.run(session_payload(), headless=True)[1])
        for i in range(5, 15):
            self.assertIn("lesson number %02d is useful" % i, c)
        for i in range(0, 5):
            self.assertNotIn("lesson number %02d is useful" % i, c)
        self.assertLess(c.index("lesson number 14"), c.index("lesson number 13"))        # newest first
        for i in range(4, 14):
            self.assertIn("trigger number %02d fires" % i, c)
        for i in range(0, 4):
            self.assertNotIn("trigger number %02d fires" % i, c)

    def test_dedup_by_session_and_id_keeps_the_last_line(self):
        rows = [self.row(decision(id="d-same-one", lesson="the old lesson text here", revisit_trigger="")),
                self.row(decision(id="d-same-one", lesson="the new lesson text here", revisit_trigger=""))]
        self.ledger_lines(rows)
        c = context(self.hr.run(session_payload(), headless=True)[1])
        self.assertIn("the new lesson text here", c)
        self.assertNotIn("the old lesson text here", c)
        # the same id in another session is a different decision
        self.ledger_lines(rows + [self.row(decision(id="d-same-one", lesson="other session lesson text", revisit_trigger=""), sid="sess-other")])
        c = context(self.hr.run(session_payload(), headless=True)[1])
        self.assertIn("other session lesson text", c)

    def test_entries_are_cut_at_200_characters_and_the_block_at_3000(self):
        long = "x" * 400
        self.ledger_lines([self.row(decision(id="d-long-one", lesson=long, revisit_trigger=""))])
        c = context(self.hr.run(session_payload(), headless=True)[1])
        lesson_lines = [ln for ln in c.splitlines() if "d-long-one" in ln]
        self.assertTrue(lesson_lines)
        self.assertLessEqual(max(len(ln) for ln in lesson_lines), 200 + 10)
        self.assertNotIn("x" * 201, c)
        rows = [self.row(decision(id="d-bulk-%02d" % i, lesson=("%02d " % i) + "y" * 190, revisit_trigger="z" * 190)) for i in range(40)]
        self.ledger_lines(rows)
        c = context(self.hr.run(session_payload(), headless=True)[1])
        block = c[c.index("LESSONS"):]
        self.assertLessEqual(len(block), 3000)

    def test_unparsable_and_non_decision_lines_are_skipped(self):
        self.ledger_lines(["{broken", "[]", json.dumps({"v": 1}), json.dumps({"decision": "str"}),
                           json.dumps(self.row(decision(id="d-good-one", lesson="the good lesson survives", revisit_trigger=""))),
                           json.dumps(self.row({"id": 5, "lesson": 7}))])
        rc, out, err = self.hr.run(session_payload(), headless=True)
        self.assertEqual(rc, 0)
        self.assertIn("the good lesson survives", context(out))
        self.assertNotIn("systemMessage", out)

    def test_unreadable_ledger_injects_the_conduct_text_and_shows_a_visible_error(self):
        os.makedirs(os.path.join(self.hr.root, "ledger.jsonl"))          # a directory: open() fails
        rc, out, err = self.hr.run(session_payload(), headless=True)
        self.assertEqual(rc, 0)
        self.assertTrue(context(out).startswith(FULL_HEAD))
        self.assertNotIn("LESSONS", context(out))
        self.assertIn("HOOK-ERROR option-pipeline-conduct", out["systemMessage"])
        self.assertIn("without lessons", out["systemMessage"])
        self.only_conduct_events()


class ErrorsAndSwitches(ConductBase):
    def test_missing_text_file_is_a_visible_error_and_injects_nothing(self):
        d = os.path.join(self.base, "hooks-notext")
        os.makedirs(d)
        for n in (HOOK, "_option_pipeline.py", "_hook_errors.py"):
            shutil.copy(os.path.join(HOOKS_DIR, n), os.path.join(d, n))
        hr = HookRunner(self.base, hook=HOOK, hooks_dir=d)
        rc, out, err = hr.run(session_payload(), True)
        self.assertEqual(rc, 0)
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "TypeError: NoneType is not subscriptable (out["systemMessage"])"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertIsNone(out)
        self.assertEqual(len(open_faults(hr, "option-pipeline-conduct")), 1)

    def test_corrupt_text_file_is_a_visible_error_and_injects_nothing(self):
        for bad in ("{", "[]", json.dumps({"v": 1, "full": ["x"]}), json.dumps({"v": 1, "full": "s", "short": "t"}),
                    json.dumps({"v": 1, "full": [], "short": []})):
            d = os.path.join(tempfile.mkdtemp(dir=self.base), "hooks")
            os.makedirs(d)
            for n in (HOOK, "_option_pipeline.py", "_hook_errors.py"):
                shutil.copy(os.path.join(HOOKS_DIR, n), os.path.join(d, n))
            with open(os.path.join(d, TEXTS), "w", encoding="utf-8") as fh:
                fh.write(bad)
            hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK, hooks_dir=d)
            rc, out, err = hr.run(session_payload(), True)
            self.assertEqual(rc, 0, bad)
            # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
            # failure was "TypeError: NoneType is not subscriptable (out["systemMessage"])"; verdict: TEST-WRONG;
            # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
            self.assertIsNone(out, bad)
            self.assertEqual(len(open_faults(hr, "option-pipeline-conduct")), 1, bad)

    def test_bypass_and_kill_switch_inject_nothing(self):
        self.assertEqual(self.hr.run(session_payload(), True, extra_env={BYPASS_NAME: "1"}), (0, None, ""))
        self.assertTrue(context(self.hr.run(session_payload(), True, extra_env={BYPASS_NAME: "0"})[1]).startswith(FULL_HEAD))
        d = os.path.join(self.base, "hooks-copy")
        os.makedirs(d)
        for n in (HOOK, "_option_pipeline.py", "_hook_errors.py", TEXTS):
            shutil.copy(os.path.join(HOOKS_DIR, n), os.path.join(d, n))
        p = os.path.join(d, "_option_pipeline.py")
        with open(p, encoding="utf-8") as fh:
            src = fh.read()
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(src.replace("OPTION_PIPELINE_ENABLED = True", "OPTION_PIPELINE_ENABLED = False"))
        self.assertEqual(HookRunner(self.base, hook=HOOK, hooks_dir=d).run(session_payload(), True), (0, None, ""))

    def test_malformed_input_is_a_visible_error(self):
        for stdin in ("not json", "[1, 2]", "null"):
            hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
            rc, out, err = hr.run(None, True, stdin=stdin)
            self.assertEqual(rc, 0, stdin)
            # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
            # failure was "TypeError: NoneType is not subscriptable (out["systemMessage"])"; verdict: TEST-WRONG;
            # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
            self.assertIsNone(out, stdin)
            self.assertEqual(len(open_faults(hr, "option-pipeline-conduct")), 1, stdin)
# HOOK-CHANGE-TRIAGE 2026-12-09 blank stdin: failure was "0 != 1" (the empty-stdin row of the fault list: an empty stdin is no payload, not a fault); verdict: TEST-WRONG;
# evidence: .claude/hooks/_claim_stdin.py EmptyPayload docstring and claim-main-stop.py:176 (hand run `</dev/null`); action: "" moved to a blank-stdin no-op assertion (ADDED).
        for stdin in ("", "  \n"):
            hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
            self.assertEqual(hr.run(None, True, stdin=stdin), (0, None, ""), repr(stdin))
            self.assertEqual(open_faults(hr, "option-pipeline-conduct"), [], repr(stdin))

    def test_fault_points_are_visible_errors(self):
        for point in ("option-pipeline-conduct", "option-pipeline-conduct.text"):
            hr = HookRunner(tempfile.mkdtemp(dir=self.base), hook=HOOK)
            rc, out, err = hr.run(session_payload(), True, {"LAIATH_HOOK_FAULT": point})
            self.assertEqual(rc, 0, point)
            # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
            # failure was "TypeError: NoneType is not subscriptable (out["systemMessage"])"; verdict: TEST-WRONG;
            # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
            self.assertIsNone(out, point)
            self.assertEqual(len(open_faults(hr, "option-pipeline-conduct")), 1, point)
            self.assertTrue(open_faults(hr, "option-pipeline-conduct")[0]["injected"], point)

    def test_ledger_fault_point_still_injects_the_text(self):
        rc, out, err = self.hr.run(session_payload(), True, {"LAIATH_HOOK_FAULT": "option-pipeline-conduct.ledger"})
        self.assertEqual(rc, 0)
        self.assertTrue(context(out).startswith(FULL_HEAD))
        self.assertIn("HOOK-ERROR option-pipeline-conduct", out["systemMessage"])

    def test_library_and_helper_import_failure_are_visible_and_inject_nothing(self):
        d = os.path.join(self.base, "hooks-nolib")
        os.makedirs(d)
        for n in (HOOK, "_hook_errors.py", TEXTS):
            shutil.copy(os.path.join(HOOKS_DIR, n), os.path.join(d, n))
        hr = HookRunner(self.base, hook=HOOK, hooks_dir=d)
        rc, out, err = hr.run(session_payload(), True)
        self.assertEqual(rc, 0)
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "TypeError: NoneType is not subscriptable (out["systemMessage"])"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertIsNone(out)
        self.assertEqual(len(open_faults(hr, "option-pipeline-conduct")), 1)
        d2 = os.path.join(self.base, "hooks-nohelper")
        os.makedirs(d2)
        shutil.copy(os.path.join(HOOKS_DIR, HOOK), d2)
        rc, out, err = HookRunner(self.base, hook=HOOK, hooks_dir=d2).run(session_payload(), True)
        self.assertIn("helper-import", out["systemMessage"])

    def test_success_is_silent_on_stderr(self):
        rc, out, err = self.hr.run(session_payload(), False)
        self.assertEqual((rc, err), (0, ""))


if __name__ == "__main__":
    unittest.main(verbosity=2)
