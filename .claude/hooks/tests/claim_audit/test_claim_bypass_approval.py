#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`claim-bypass-approval.py` on synthetic AskUserQuestion payloads.
Every hook subprocess runs with cwd and CLAUDE_PROJECT_DIR = a temp root (LAIATH_HEADLESS_GOAL and OPTION_PIPELINE_BYPASS
removed unless a row sets them); the script is the snapshot copy, never the live tree.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_bypass_approval.py
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import _hookharness  # noqa: E402

sys.path.insert(0, _hookharness.HOOKS_DIR)
import _option_pipeline as L  # noqa: E402

HOOK = os.path.join(_hookharness.HOOKS_DIR, "claim-bypass-approval.py")
LIVE_SWITCH = os.path.join(_hookharness.REPO_ROOT, ".laiath", ".claim-gates-off")
SID = "sess-bypass-a"
DID = "d-bypass-a"
SUBJECT = "May I switch on the claim-gate bypass S4 for 60 minutes so the blocked dispatch can run?"
QTEXT = "May I switch on the claim-gate bypass S4 for 60 minutes so the blocked dispatch can run? (%s)" % DID
DUP = [{"label": "Allow", "description": "switch it on"}, {"label": "Cancel", "description": "leave it off"}]


def _switch_digest():
    try:
        with open(LIVE_SWITCH, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        return None


def q(did=DID, text=None, options=None, header="Bypass", **kw):
    return dict({"question": text or ("May I switch on the claim-gate bypass S4 for 60 minutes so the blocked dispatch can run? (%s)" % did),
                 "header": header, "options": options or DUP, "multiSelect": False}, **kw)


class Base(unittest.TestCase):
    live_before = None

    @classmethod
    def setUpClass(cls):
        cls.live_before = _switch_digest()

    @classmethod
    def tearDownClass(cls):
        assert _switch_digest() == cls.live_before, "live kill-switch file changed"

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        self.proot = L.pipeline_root(self.root)
        os.makedirs(os.path.join(self.proot, "gate"))
        self.switch = os.path.join(self.root, ".laiath", ".claim-gates-off")
        self.errlog = os.path.join(self.root, "hook-errors.jsonl")

    # ---- fixtures
    def seed(self, did=DID, subject=SUBJECT, sid=SID, esc=True, supersedes=None, **dec):
        d = {"id": did, "subject": subject, "escalated_to_user": True, "user_only_reason": "authorization"}
        d.update(dec)
        self.assertTrue(L.append_ledger(self.proot, sid, "lin-" + did, d, supersedes=supersedes))
        if esc:
            st, _ = L.read_state(self.proot, sid)
            st["esc_used"] = dict(st.get("esc_used") or {}, **{did: "lin-" + did})
            L.write_state(self.proot, sid, st)

    def answer_row(self, answer, did=DID, sid=SID, subject=SUBJECT):
        """What option-pipeline-auq's PostToolUse appends: a copy of the record with resolved_by user."""
        self.seed(did=did, subject=subject, sid=sid, esc=False, resolved_by="user", user_answer=answer)

    def payload(self, questions=None, resp="Allow", event="PostToolUse", sid=SID, tool_input_extra=None, tool_response=None,
                model_input=None, transcript=True, **top):
        qs = questions if questions is not None else [q()]
        ti = dict({"questions": qs}, **(tool_input_extra or {}))
        body = {"hook_event_name": event, "tool_name": "AskUserQuestion", "session_id": sid, "tool_input": ti}
        if event == "PostToolUse":
            if tool_response is not None:
                body["tool_response"] = tool_response
            elif resp is not None:
                ans = {qs[0]["question"]: resp}
                ti["answers"] = dict(ans)
                body["tool_response"] = {"questions": qs, "answers": ans, "annotations": {}}
            if transcript:
                self._n = getattr(self, "_n", 0) + 1
                tuid = "toolu_t_%d" % self._n
                tpath = os.path.join(self.root, tuid + ".jsonl")
                with open(tpath, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [
                        {"type": "tool_use", "id": tuid, "name": "AskUserQuestion",
                         "input": model_input if model_input is not None else {"questions": qs}}]}}) + "\n")
                body["tool_use_id"] = tuid
                body["transcript_path"] = tpath
        body.update(top)
        return body

    def run_hook(self, body, env=None, drop=()):
        e = {k: v for k, v in os.environ.items() if k not in ("LAIATH_HEADLESS_GOAL", "OPTION_PIPELINE_BYPASS", "CLAUDE_PROJECT_DIR",
                                                              "LAIATH_HOOK_FAULT", "CLAIM_GATE_BYPASS", "LAIATH_HOOK_ERROR_LOG") + tuple(drop)}
        e["CLAUDE_PROJECT_DIR"] = self.root
        e["LAIATH_HOOK_ERROR_LOG"] = self.errlog
        e["LAIATH_HOOK_TEST_CHECKOUT"] = _hookharness.REPO_ROOT
        e.update(env or {})
        p = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(body).encode(), capture_output=True, timeout=60,
                           env=e, cwd=self.root)
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout.decode().strip()

    # ---- observers
    def switch_text(self):
        try:
            with open(self.switch, encoding="utf-8") as fh:
                return fh.read()
        except OSError:
            return None

    def outcomes(self, sid=SID):
        return [e.get("outcome") for e in L.read_jsonl(L.events_path(self.proot)) if e.get("session_id") == sid]

    def assert_no_write(self, out, outcome_prefix, sid=SID):
        self.assertEqual(out, "")
        self.assertIsNone(self.switch_text())
        oc = self.outcomes(sid)
        self.assertEqual(len(oc), 1, oc)
        self.assertTrue(oc[0].startswith(outcome_prefix), oc)

    def assert_on(self, out, line="S4", seconds=3600):
        text = self.switch_text() or ""
        # HOOK-CHANGE-TRIAGE 2026-12-22 session-bound-bypass: verdict: TEST-WRONG. The hook now writes `<slice>:<expiry>:<sid>` (bound to the payload sid);
        # the assertion parsed the old two-field line (`partition(":")` left `<expiry>:<sid>` in exp). It now takes the second field and pins the sid binding.
        slice_, exp, *rest = text.strip().split(":")
        self.assertEqual(slice_, line, text)
        self.assertEqual(rest, [SID], text)
        self.assertLess(abs(int(exp) - (time.time() + seconds)), 30)
        self.assertEqual(len([o for o in self.outcomes() if o.startswith("claim-bypass:on")]), 1, self.outcomes())
        ctx = json.loads(out)["hookSpecificOutput"]["additionalContext"]
        self.assertIn("claim-gate bypass %s on until" % line, ctx)
        self.assertIn("(user approval %s)" % DID, ctx)
        self.assertLessEqual(len(ctx), 300)


class U1ApprovePath(Base):
    def test_approve_writes_once(self):
        self.seed()
        self.assert_on(self.run_hook(self.payload()))

    def test_user_answer_copy_row_first_one_write(self):
        self.seed()
        self.answer_row("Allow")
        self.assert_on(self.run_hook(self.payload()))

    def test_event_write_failure_keeps_file_and_context(self):
        self.seed()
        os.makedirs(L.events_path(self.proot))                       # a directory at the events path: write_event returns False
        out = self.run_hook(self.payload())
        slice_, _, exp = (self.switch_text() or "").strip().partition(":")
        self.assertEqual(slice_, "S4")
        self.assertIn("claim-gate bypass S4 on until", json.loads(out)["hookSpecificOutput"]["additionalContext"])
        with open(self.errlog, encoding="utf-8") as fh:
            rows = [json.loads(ln) for ln in fh if ln.strip()]
        self.assertTrue(any(r.get("hook") == "claim-bypass-approval" for r in rows), rows)

    def test_no_lock_helpers_in_source(self):
        with open(HOOK, encoding="utf-8") as fh:
            src = fh.read()
        for word in ("locked(", "with_state("):     # call form (DA-9): the context line's "blocked call" is no lock helper
            self.assertNotIn(word, src)
        self.assertNotRegex(src, r"\b(?:locked|with_state)\b")
        self.assertRegex("x = L.locked(root, sid)", r"\b(?:locked|with_state)\b")   # positive control of the word test
        self.assertNotIn("claim[- ]gate", src)

    def test_read_state_not_ok_refused_b4(self):
        self.seed(esc=False)                                           # no gate state file: status missing
        self.assert_no_write(self.run_hook(self.payload()), "claim-bypass:refused B4")

    def test_read_state_invalid_refused_b4(self):
        self.seed(esc=False)
        with open(L.state_path(self.proot, SID), "w", encoding="utf-8") as fh:
            fh.write("{not json")
        self.assert_no_write(self.run_hook(self.payload()), "claim-bypass:refused B4")


class U2Replay(Base):
    def test_replay_and_other_session(self):
        self.seed()
        body = self.payload()
        self.assert_on(self.run_hook(body))
        first = self.switch_text()
        self.assertEqual(self.run_hook(body), "")
        self.assertEqual(self.switch_text(), first)
        self.assertEqual(len([o for o in self.outcomes() if o.startswith("claim-bypass:on")]), 1)
        self.assertIn("claim-bypass:refused B7", self.outcomes())
        self.seed(sid="sess-bypass-b")                                  # same id string, own row and esc_used
        out = self.run_hook(self.payload(sid="sess-bypass-b"))
        self.assertIn("claim-gate bypass S4 on until", out)
        self.assertEqual(len([o for o in self.outcomes("sess-bypass-b") if o.startswith("claim-bypass:on")]), 1)


class U3Answers(Base):
    def test_decline_other_and_no_answer(self):
        self.seed()
        self.assert_no_write(self.run_hook(self.payload(resp="Cancel")), "claim-bypass:declined")

    def test_other_free_text_declined(self):
        self.seed()
        self.assert_no_write(self.run_hook(self.payload(resp="Allow, but only later")), "claim-bypass:declined")

    def test_tool_input_answers_only_is_no_answer(self):
        self.seed()
        qq = q()
        out = self.run_hook(self.payload([qq], resp=None, tool_input_extra={"answers": {qq["question"]: "Allow"}}))
        self.assert_no_write(out, "claim-bypass:no-answer")

    def test_prefilled_forged_copy_row_no_answer(self):
        self.seed()
        self.answer_row("Allow")
        qq = q()
        out = self.run_hook(self.payload([qq], resp=None, tool_input_extra={"answers": {qq["question"]: "Allow"}}))
        self.assert_no_write(out, "claim-bypass:no-answer")


class U4Shapes(Base):
    def pre(self, questions, extra=None):
        out = self.run_hook(self.payload(questions, event="PreToolUse", tool_input_extra=extra))
        return json.loads(out)["hookSpecificOutput"]["permissionDecisionReason"] if out else ""

    def test_pre_table(self):
        self.seed()
        qq = q()
        self.assertTrue(self.pre([qq], {"answers": {qq["question"]: "Allow"}}).startswith("bypass-prefilled-answer"))
        two_allow = [{"label": "Allow"}, {"label": "Approve"}, {"label": "Cancel"}]
        self.assertTrue(self.pre([q(options=two_allow)]).startswith("bypass-option-shape"))
        rec = [{"label": "Allow (Recommended)"}, {"label": "Cancel"}]
        self.assertTrue(self.pre([q(options=rec)]).startswith("bypass-option-shape"))
        multi = self.pre([q(multiSelect=True)])
        self.assertTrue(multi.startswith("bypass-option-shape"))
        self.assertIn("keep the same d- id", multi)
        self.assertIn("question text", multi)
        self.seed(did="d-bypass-b")
        self.assertTrue(self.pre([q(), q(did="d-bypass-b")]).startswith("bypass-option-shape"))
        plain = {"question": "Which colour?", "header": "c", "options": DUP, "multiSelect": False}
        self.assertTrue(self.pre([q(), plain]).startswith("bypass-option-shape"))
        self.assertEqual(self.pre([q()]), "")

    def test_pre_mismatch(self):
        self.seed(did="d-bypass-c", subject="May I switch on the claim-gate bypass S5 for 240 minutes so it can run?")
        r = self.pre([q(did="d-bypass-c", text="May I switch on the claim-gate bypass S4 for 5 minutes? (d-bypass-c)")])
        self.assertTrue(r.startswith("bypass-subject-mismatch"), r)
        self.assertIn("--supersedes d-bypass-c", r)
        self.assertIn("new d- id", r)
        self.seed()
        r = self.pre([q(text="May I switch on the claim-gate bypass S4 for 5 minutes? (%s)" % DID)])
        self.assertTrue(r.startswith("bypass-subject-mismatch"), r)

    def test_pre_silent_cases(self):
        self.seed()
        self.assertEqual(self.pre([q(text="Proceed? (%s)" % DID, header="claim-gate bypass S4 for 60 minutes")]), "")
        self.assertEqual(self.pre([{"question": "Anything?", "header": "x", "options": DUP, "multiSelect": False}]), "")
        self.seed(did="d-bypass-s6", subject="May I switch on the claim-gate bypass S6 for 5 minutes?")
        self.assertEqual(self.pre([q(did="d-bypass-s6", text="May I switch on the claim-gate bypass S6 for 5 minutes? (d-bypass-s6)")]), "")

    def test_hg096_live_post_shape_writes(self):
        self.seed()
        out = self.run_hook(self.payload([q()]))
        self.assert_on(out)

    def test_post_b8_model_prefilled(self):
        self.seed()
        qq = q()
        out = self.run_hook(self.payload([qq], model_input={"questions": [qq], "answers": {qq["question"]: "Allow"}}))
        self.assert_no_write(out, "claim-bypass:refused B8")

    def _b8_missing(self, mutate):
        self.seed()
        body = self.payload([q()])
        mutate(body)
        self.assert_no_write(self.run_hook(body), "claim-bypass:refused B8")

    def test_post_b8_no_transcript_path(self):
        self._b8_missing(lambda b: b.pop("transcript_path"))

    def test_post_b8_no_transcript_tool_use_id(self):
        self._b8_missing(lambda b: b.pop("tool_use_id"))

    def test_post_b8_no_transcript_other_id(self):
        self._b8_missing(lambda b: b.update(tool_use_id="toolu_other"))

    def test_post_b8_no_transcript_dir_path(self):
        self._b8_missing(lambda b: b.update(transcript_path=self.root))

    def test_post_mismatch_b3(self):
        self.seed(did="d-bypass-c", subject="May I switch on the claim-gate bypass S5 for 240 minutes so it can run?")
        qq = q(did="d-bypass-c", text="May I switch on the claim-gate bypass S4 for 5 minutes? (d-bypass-c)")
        self.assert_no_write(self.run_hook(self.payload([qq])), "claim-bypass:refused B3")

    def test_post_minutes_mismatch_b3(self):
        self.seed()
        qq = q(text="May I switch on the claim-gate bypass S4 for 5 minutes? (%s)" % DID)
        self.assert_no_write(self.run_hook(self.payload([qq])), "claim-bypass:refused B3")

    def test_post_multiselect_b5(self):
        self.seed()
        self.assert_no_write(self.run_hook(self.payload([q(multiSelect=True)])), "claim-bypass:refused B5")

    def test_post_two_bypass_b2(self):
        self.seed()
        self.seed(did="d-bypass-b")
        self.assert_no_write(self.run_hook(self.payload([q(), q(did="d-bypass-b")])), "claim-bypass:refused B2")

    def test_post_bypass_plus_plain_b5(self):
        self.seed()
        plain = {"question": "Which colour?", "header": "c", "options": DUP, "multiSelect": False}
        self.assert_no_write(self.run_hook(self.payload([q(), plain])), "claim-bypass:refused B5")

    def test_post_header_only_phrase_approves(self):
        self.seed()
        self.assert_on(self.run_hook(self.payload([q(text="Proceed? (%s)" % DID, header="claim-gate bypass S4 for 60 minutes")])))


class U5Refusals(Base):
    def test_b1_agent_id(self):
        self.seed()
        self.assert_no_write(self.run_hook(self.payload(agent_id="a1")), "claim-bypass:refused B1")
        self.assertEqual(self.outcomes(), ["claim-bypass:refused B1"])              # an interactive subagent: no headless route named

    def test_b1_headless(self):
        """A headless run is still refused (no person answers); the outcome names the route it uses instead, the allowed flag call,
        and stays within the 64-character outcome cap of the event."""
        self.seed()
        self.assert_no_write(self.run_hook(self.payload(), env={"LAIATH_HEADLESS_GOAL": "1"}), "claim-bypass:refused B1")
        self.assertEqual(self.outcomes(), ["claim-bypass:refused B1 headless-use-flag"])
        self.assertLessEqual(len(self.outcomes()[0]), 64)

    def test_b1_headless_subagent(self):
        self.seed()
        self.assert_no_write(self.run_hook(self.payload(agent_id="a1"), env={"LAIATH_HEADLESS_GOAL": "1"}), "claim-bypass:refused B1")
        self.assertEqual(self.outcomes(), ["claim-bypass:refused B1 headless-use-flag"])

    def test_b2_not_authorization(self):
        self.seed(user_only_reason="credential")
        self.assert_no_write(self.run_hook(self.payload()), "claim-bypass:refused B2")

    def test_b2_superseded(self):
        self.seed()
        self.seed(did="d-bypass-new", supersedes=[DID])
        self.assert_no_write(self.run_hook(self.payload()), "claim-bypass:refused B2")

    def test_b2_decline_row_is_declined(self):
        self.seed()
        self.answer_row("Cancel")
        self.assert_no_write(self.run_hook(self.payload(resp="Cancel")), "claim-bypass:declined")

    def test_b3_s6_subject(self):
        s6 = "May I switch on the claim-gate bypass S6 for 5 minutes so it can run?"
        self.seed(subject=s6)
        qq = q(text="May I switch on the claim-gate bypass S6 for 5 minutes so it can run? (%s)" % DID)
        self.assert_no_write(self.run_hook(self.payload([qq])), "claim-bypass:refused B3")

    def test_b4_missing_esc_used(self):
        self.seed(esc=False)
        st, _ = L.read_state(self.proot, SID)
        L.write_state(self.proot, SID, st)                              # state ok, id absent
        self.assert_no_write(self.run_hook(self.payload()), "claim-bypass:refused B4")

    def test_b4_launcher_bypass_env(self):
        self.seed(did="d-bypass-fresh", esc=False)
        st, _ = L.read_state(self.proot, SID)
        L.write_state(self.proot, SID, st)
        body = self.payload([q(did="d-bypass-fresh")])
        self.assert_no_write(self.run_hook(body, env={"OPTION_PIPELINE_BYPASS": "1"}), "claim-bypass:refused B4")


class U6NoAnswerShape(Base):
    def test_no_answers_anywhere(self):
        self.seed()
        self.assert_no_write(self.run_hook(self.payload(resp=None)), "claim-bypass:no-answer")


class U7B8Cause(Base):
    """B8 refusals name their cause in the logged outcome; the refusal stays fail-closed."""

    MB = 1024 * 1024

    def _tool_use_line(self, tuid, qs, **extra):
        return json.dumps({"type": "assistant", "message": {"role": "assistant", "id": "msg_1", "content": [
            dict({"type": "tool_use", "id": tuid, "name": "AskUserQuestion", "input": {"questions": qs}}, **extra)]}}) + "\n"

    def _filler(self, nbytes):
        line = json.dumps({"type": "user", "message": {"role": "user", "content": "x" * 900}}) + "\n"
        return line * (nbytes // len(line) + 1)

    def _case(self, writer):
        """writer(path, tuid, qs) writes the transcript; returns (out, outcome)."""
        self.seed()
        qs = [q()]
        body = self.payload(qs, transcript=False)
        tuid = "toolu_cause_1"
        tpath = os.path.join(self.root, "cause.jsonl")
        writer(tpath, tuid, qs)
        body["tool_use_id"] = tuid
        body["transcript_path"] = tpath
        return body, tpath

    def _refused(self, body, cause):
        self.assert_no_write(self.run_hook(body), "claim-bypass:refused B8")
        self.assertIn("cause=%s" % cause, self.outcomes()[0])

    def test_b8_cause_prefilled(self):
        body, tp = self._case(lambda p, t, qs: None)
        qs = [q()]
        e = json.loads(self._tool_use_line(body["tool_use_id"], qs))
        e["message"]["content"][0]["input"]["answers"] = {qs[0]["question"]: "Allow"}
        dup = json.loads(self._tool_use_line(body["tool_use_id"], qs))
        dup["message"]["content"][0]["input"] = {}              # a later duplicate id line with empty input: still prefilled
        with open(tp, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(e) + "\n" + json.dumps(dup) + "\n")
        self._refused(body, "prefilled")

    def test_b8_cause_no_ids(self):
        body, _ = self._case(lambda p, t, qs: open(p, "w").close())
        body["tool_use_id"] = "  "
        self._refused(body, "no-ids")

    def test_b8_cause_unreadable(self):
        body, _ = self._case(lambda p, t, qs: None)
        body["transcript_path"] = self.root                          # a directory
        self._refused(body, "unreadable")

    def test_b8_cause_no_entry_small(self):
        def w(p, tuid, qs):
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(self._tool_use_line("toolu_other", qs))
        body, _ = self._case(w)
        self._refused(body, "no-entry")

    def test_b8_cause_no_entry_large(self):
        def w(p, tuid, qs):
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(self._tool_use_line("toolu_other", qs))
                fh.write(self._filler(3 * self.MB))
        body, tp = self._case(w)
        self.assertGreater(os.path.getsize(tp), 3 * self.MB)
        self._refused(body, "no-entry")

    def test_b8_cause_window(self):
        """Also the class of a single tool_use record larger than the 2 MiB window (its first partial line is dropped): window."""
        def w(p, tuid, qs):
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(self._tool_use_line(tuid, qs))
                fh.write(self._filler(3 * self.MB))
        body, tp = self._case(w)
        with open(tp, "rb") as fh:
            raw = fh.read()
        self.assertIn(body["tool_use_id"].encode(), raw)            # the id IS in the file
        self._refused(body, "window")

    def test_b8_window_inside_approves(self):
        def w(p, tuid, qs):
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(self._tool_use_line(tuid, qs))
                fh.write(self._filler(1 * self.MB))                  # inside B8_TAIL_MULT * TAIL_BYTES = 4 x 524288
        body, _ = self._case(w)
        self.assert_on(self.run_hook(body))
        self.assertTrue((self.switch_text() or "").startswith("S4:"))

    def test_hg096_real_record_replay(self):
        """Fixture as the CLI writes it: one JSONL line per content block (thinking, text, tool_use; same message.id), then a user
        tool_result line; the Post tool_input carries `answers` (live shape). Kills an implementation that reads the Post
        tool_input.answers instead of the transcript (it refuses here); differs from test_hg096_live_post_shape_writes by the
        multi-line envelope and the trailing user line."""
        for trailing_user in (True, False):
            with self.subTest(trailing_user=trailing_user):
                self.setUp()
                self.seed()
                qs = [q()]
                tuid = "toolu_replay_1"
                tpath = os.path.join(self.root, "replay.jsonl")

                def blk(b):
                    return json.dumps({"type": "assistant", "message": {"id": "msg_replay", "role": "assistant", "content": [b]}}) + "\n"
                lines = [blk({"type": "thinking", "thinking": "hmm", "signature": "s"}),
                         blk({"type": "text", "text": "asking"}),
                         blk({"type": "tool_use", "id": tuid, "name": "AskUserQuestion", "input": {"questions": qs}})]
                if trailing_user:
                    lines.append(json.dumps({"type": "user", "message": {"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": tuid, "content": "answered"}]}}) + "\n")
                with open(tpath, "w", encoding="utf-8") as fh:
                    fh.write("".join(lines))
                body = self.payload(qs, transcript=False)
                body["tool_use_id"] = tuid
                body["transcript_path"] = tpath
                self.assertIn("answers", body["tool_input"])
                self.assert_on(self.run_hook(body))


if __name__ == "__main__":
    unittest.main()
