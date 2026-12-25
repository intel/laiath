#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`claim-bypass-approval.py` beside `option-pipeline-auq.py`.
Both real scripts run as subprocesses on one temp root (ledger, gate state, events); neither is mocked. The two scripts are found
through their `.claude/settings.json` entries by basename, with the settings prefix replaced by the snapshot hooks directory.
Every subprocess has cwd and CLAUDE_PROJECT_DIR = the temp root; LAIATH_HEADLESS_GOAL and OPTION_PIPELINE_BYPASS are removed
unless a row sets them. The live kill-switch file of the checkout is hashed before and after the whole module.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_bypass_sibling_order.py
"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import _hookharness  # noqa: E402

sys.path.insert(0, _hookharness.HOOKS_DIR)
import _option_pipeline as L  # noqa: E402

SETTINGS = os.path.join(_hookharness.REPO_ROOT, ".claude", "settings.json")
LIVE_SWITCH = os.path.join(_hookharness.REPO_ROOT, ".laiath", ".claim-gates-off")
BYPASS = "claim-bypass-approval.py"
AUQ = "option-pipeline-auq.py"
PREFIX = "${CLAUDE_PROJECT_DIR}/.claude/hooks/"
SID = "sess-sibling-a"
DID = "d-sibling-a"
SUBJECT = "May I switch on the claim-gate bypass S4 for 60 minutes so the blocked dispatch can run?"
EVIDENCE = "the claim gate kill switch may be written only by the user through the funnel flag so an agent must ask first"
CONCURRENT_ITERATIONS = 10              # U5 loop bound
CONCURRENT_TIMEOUT_S = 30
DUP = [{"label": "Allow", "description": "switch it on"}, {"label": "Cancel", "description": "leave it off"}]

_live_before = None


def _digest():
    try:
        with open(LIVE_SWITCH, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        return None


def setUpModule():
    global _live_before
    _live_before = _digest()


def tearDownModule():
    assert _digest() == _live_before, "live kill-switch file changed"


def load_settings():
    with open(SETTINGS, encoding="utf-8") as fh:
        return json.load(fh)


def entries(basename, settings=None):
    """[(event, matcher, hook entry)] of every settings entry whose text names `basename`."""
    out = []
    for event, groups in (settings or load_settings())["hooks"].items():
        for g in groups:
            for h in g.get("hooks", []):
                if basename in json.dumps(h):
                    out.append((event, g.get("matcher"), h))
    return out


def argv_of(basename, event):
    """argv of the settings entry `basename` under `event` (matcher AskUserQuestion): its flags, the snapshot script path."""
    hits = [h for ev, m, h in entries(basename) if ev == event and m == "AskUserQuestion"]
    assert hits, (basename, event)
    h = hits[0]
    assert h["command"] == "python", h
    return [sys.executable] + [a.replace(PREFIX, _hookharness.HOOKS_DIR + os.sep) for a in h["args"]]


def question(did=DID, text=None, options=None, header="Bypass", **kw):
    return dict({"question": text or ("%s (%s)" % (SUBJECT, did)), "header": header, "options": options or DUP,
                 "multiSelect": False}, **kw)


_TRANSCRIPT_DIR = tempfile.mkdtemp()
atexit.register(shutil.rmtree, _TRANSCRIPT_DIR, True)
_TUID_N = [0]


def payload(questions, event, resp=None, sid=SID):
    """Live Post shape: the CLI copies the user's answers into tool_input.answers; the model's own input is in the transcript."""
    body = {"hook_event_name": event, "tool_name": "AskUserQuestion", "session_id": sid, "tool_input": {"questions": questions}}
    if event == "PostToolUse":
        _TUID_N[0] += 1
        tuid = "toolu_sib_%d" % _TUID_N[0]
        tpath = os.path.join(_TRANSCRIPT_DIR, tuid + ".jsonl")
        with open(tpath, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [
                {"type": "tool_use", "id": tuid, "name": "AskUserQuestion", "input": {"questions": questions}}]}}) + "\n")
        body["tool_use_id"] = tuid
        body["transcript_path"] = tpath
        if resp is not None:
            ans = {questions[0]["question"]: resp}
            body["tool_input"]["answers"] = dict(ans)
            body["tool_response"] = {"questions": questions, "answers": ans, "annotations": {}}
    return body


def child_env(root, errlog, headless=False):
    e = {k: v for k, v in os.environ.items() if k not in ("LAIATH_HEADLESS_GOAL", "OPTION_PIPELINE_BYPASS", "CLAUDE_PROJECT_DIR",
                                                          "LAIATH_HOOK_FAULT", "CLAIM_GATE_BYPASS", "LAIATH_HOOK_ERROR_LOG")}
    e["CLAUDE_PROJECT_DIR"] = root
    e["LAIATH_HOOK_ERROR_LOG"] = errlog
    e["LAIATH_HOOK_TEST_CHECKOUT"] = _hookharness.REPO_ROOT
    if headless:
        e["LAIATH_HEADLESS_GOAL"] = "1"
    return e


class Root:
    """One temp project root with its pipeline state; `seed` writes an authorization record, `run` runs a real hook script."""

    def __init__(self):
        self.td = tempfile.mkdtemp()
        self.proot = L.pipeline_root(self.td)
        os.makedirs(os.path.join(self.proot, "gate"))
        self.switch = os.path.join(self.td, ".laiath", ".claim-gates-off")
        self.errlog = os.path.join(self.td, "hook-errors.jsonl")

    def seed(self, did=DID, subject=SUBJECT, esc=True, supersedes=None, sid=SID):
        d = {"id": did, "subject": subject, "escalated_to_user": True, "user_only_reason": "authorization",
             "escalation_evidence": EVIDENCE, "no_pipeline_reason": "an authorization has no options to compare"}
        assert L.append_ledger(self.proot, sid, "lin-" + did, d, supersedes=supersedes)
        if esc:
            st, _ = L.read_state(self.proot, sid)
            # the value the AUQ Pre gate itself stores (note_question: gate lineage of the question), so its C5 sees no reuse
            st["esc_used"] = dict(st.get("esc_used") or {}, **{did: L.gate_lineage({"questions": [question(did=did)]})})
            L.write_state(self.proot, sid, st)

    def popen(self, basename, event, body, headless=False):
        p = subprocess.Popen(argv_of(basename, event), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             env=child_env(self.td, self.errlog, headless), cwd=self.td)
        p._body = json.dumps(body).encode()
        return p

    @staticmethod
    def finish(p):
        out, err = p.communicate(p._body, timeout=CONCURRENT_TIMEOUT_S)
        assert p.returncode == 0, err
        return out.decode().strip()

    def run(self, basename, event, body, headless=False):
        return self.finish(self.popen(basename, event, body, headless))

    def switch_lines(self):
        try:
            with open(self.switch, encoding="utf-8") as fh:
                return [ln for ln in fh.read().splitlines() if ln.startswith("S4:")]
        except OSError:
            return []

    def outcomes(self, sid=SID):
        return [e.get("outcome") for e in L.read_jsonl(L.events_path(self.proot)) if e.get("session_id") == sid]

    def count(self, prefix):
        return len([o for o in self.outcomes() if str(o).startswith(prefix)])


def denial(out):
    """The deny reason printed by a Pre hook, or None for a silent pass."""
    if not out:
        return None
    hso = json.loads(out).get("hookSpecificOutput") or {}
    return hso.get("permissionDecisionReason") if hso.get("permissionDecision") == "deny" else None


class Base(unittest.TestCase):
    def setUp(self):
        self.r = Root()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.r.td, ignore_errors=True)

    def pre_both(self, questions):
        """Both real Pre hooks in settings order; returns (auq deny, bypass deny)."""
        body = payload(questions, "PreToolUse")
        return (denial(self.r.run(AUQ, "PreToolUse", body)), denial(self.r.run(BYPASS, "PreToolUse", body)))

    def post_orders(self, questions, resp, order):
        body = payload(questions, "PostToolUse", resp)
        for name in order:
            self.r.run(name, "PostToolUse", body)


class U1BothOrders(Base):
    ORDERS = {"auq-then-bypass": (AUQ, BYPASS), "bypass-then-auq": (BYPASS, AUQ)}

    def test_approve_one_write_each_order(self):
        for label, order in self.ORDERS.items():
            with self.subTest(order=label):
                self.r = Root()
                self.r.seed()
                qs = [question()]
                self.assertEqual(self.pre_both(qs), (None, None))
                self.post_orders(qs, "Allow", order)
                self.assertEqual(len(self.r.switch_lines()), 1, self.r.switch_lines())
                self.assertEqual(self.r.count("claim-bypass:on"), 1, self.r.outcomes())

    def test_decline_no_write_each_order(self):
        for label, order in self.ORDERS.items():
            with self.subTest(order=label):
                self.r = Root()
                self.r.seed()
                qs = [question()]
                self.assertEqual(self.pre_both(qs), (None, None))
                self.post_orders(qs, "Cancel", order)
                self.assertEqual(self.r.switch_lines(), [])
                self.assertFalse(os.path.exists(self.r.switch))
                self.assertEqual(self.r.count("claim-bypass:declined"), 1, self.r.outcomes())
                self.assertEqual(self.r.count("claim-bypass:on"), 0, self.r.outcomes())

    def test_positive_control_unseeded_state_refuses(self):
        """Mutated input: no gate state entry for the id (B4) -> the same payload writes nothing, so the row above can fail."""
        self.r.seed(esc=False)
        self.post_orders([question()], "Allow", (BYPASS, AUQ))
        self.assertEqual(self.r.switch_lines(), [])
        self.assertEqual(self.r.count("claim-bypass:refused B4"), 1, self.r.outcomes())


class U2Classes(Base):
    PAIRS = (("C", "Approve", "Cancel"), ("D", "Allow", "Skip"))

    def opts(self, a, b):
        return [{"label": a, "description": "yes"}, {"label": b, "description": "no"}]

    def test_class_labels_interactive_and_headless(self):
        for cls, a, b in self.PAIRS:
            qs_opts = self.opts(a, b)
            self.assertEqual(L._question_class(question(options=qs_opts)), cls)
            with self.subTest(cls=cls, mode="interactive"):
                self.r = Root()
                self.r.seed()
                qs = [question(options=qs_opts)]
                self.assertEqual(self.pre_both(qs), (None, None))
                self.post_orders(qs, a, (AUQ, BYPASS))
                self.assertEqual(len(self.r.switch_lines()), 1)
                self.assertEqual(self.r.count("claim-bypass:on"), 1, self.r.outcomes())
            with self.subTest(cls=cls, mode="headless"):
                self.r = Root()
                self.r.seed()
                qs = [question(options=qs_opts)]
                body = payload(qs, "PostToolUse", a)
                for name in (AUQ, BYPASS):
                    self.r.run(name, "PostToolUse", body, headless=True)
                self.assertEqual(self.r.switch_lines(), [])
                self.assertEqual(self.r.count("claim-bypass:refused B1"), 1, self.r.outcomes())


class U3Static(unittest.TestCase):
    def test_registration_shape(self):
        want_args = ["-I", "-S", PREFIX + BYPASS]
        found = entries(BYPASS)
        self.assertEqual(sorted((ev, m) for ev, m, _h in found), [("PostToolUse", "AskUserQuestion"), ("PreToolUse", "AskUserQuestion")], found)
        for ev, m, h in found:
            self.assertEqual(h.get("type"), "command", h)
            self.assertEqual(h.get("command"), "python", h)
            self.assertEqual(h.get("args"), want_args, h)
            self.assertEqual(h.get("timeout"), 5, h)

    def test_positive_control_other_matcher_is_seen(self):
        """Mutated settings: a copy with the entry also under another matcher is counted by the same finder."""
        s = load_settings()
        s["hooks"]["PreToolUse"].append({"matcher": "Bash", "hooks": [dict(entries(BYPASS, s)[0][2])]})
        self.assertEqual(len(entries(BYPASS, s)), 3)

    def test_auq_entries_exist_under_both_events(self):
        self.assertTrue([1 for ev, m, _h in entries(AUQ) if ev == "PreToolUse" and m == "AskUserQuestion"])
        self.assertTrue([1 for ev, m, _h in entries(AUQ) if ev == "PostToolUse" and m == "AskUserQuestion"])


class U4Retry(Base):
    def test_mismatch_then_new_id_retry(self):
        self.r.seed()                                                   # record subject: S4 for 60 minutes
        bad = question(text="May I switch on the claim-gate bypass S4 for 5 minutes so the blocked dispatch can run? (%s)" % DID)
        _auq, byp = self.pre_both([bad])
        self.assertTrue((byp or "").startswith("bypass-subject-mismatch"), byp)
        self.assertIn("--supersedes " + DID, byp)
        new = "d-sibling-retry"
        text = "May I switch on the claim-gate bypass S4 for 5 minutes so the blocked dispatch can run? (%s)" % new
        self.r.seed(did=new, subject=text.replace(" (%s)" % new, ""), supersedes=[DID], esc=False)
        self.assertEqual(self.pre_both([question(did=new, text=text)]), (None, None))

    def test_label_only_fix_same_id(self):
        self.r.seed()
        two_allow = [{"label": "Allow"}, {"label": "Approve"}, {"label": "Cancel"}]
        _auq, byp = self.pre_both([question(options=two_allow)])
        self.assertTrue((byp or "").startswith("bypass-option-shape"), byp)
        self.assertGreaterEqual(len(L.token_set(SUBJECT + " " + DID)), L.SHORT_TOKENS)
        self.assertEqual(self.pre_both([question()]), (None, None))


class U5Concurrent(unittest.TestCase):
    def test_both_post_hooks_at_once(self):
        counts = []
        for _i in range(CONCURRENT_ITERATIONS):
            r = Root()
            try:
                r.seed()
                body = payload([question()], "PostToolUse", "Allow")
                procs = [r.popen(AUQ, "PostToolUse", body), r.popen(BYPASS, "PostToolUse", body)]
                for p in procs:
                    r.finish(p)
                counts.append((len(r.switch_lines()), r.count("claim-bypass:on")))
            finally:
                import shutil
                shutil.rmtree(r.td, ignore_errors=True)
        self.assertEqual(counts, [(1, 1)] * CONCURRENT_ITERATIONS, "per-iteration (S4 lines, on events): %s" % counts)


if __name__ == "__main__":
    unittest.main()
