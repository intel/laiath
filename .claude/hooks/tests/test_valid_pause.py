#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`_valid_pause.py` : per kind per role (T11), the per-id T5 bound, unknown launch = spent and the
own-session `T5_pause_cap` (T11/T12). Pure in-process cases on temp transcripts; no process is spawned and nothing loops
unbounded (every loop below is `range(<literal>)`).
Positive controls: `test_cap_control_mutated` (cap mutated high: the 9th is valid), `test_expired_control_fresh` (a fresh launch
is live where the old one is spent).
G7 sample: no `Monitor` tool_use exists in any of the three session transcripts of this repo (grep count 0); a Monitor id
therefore appears only via `background_tasks` or a launch parse, and `test_monitor_not_live_without_signal` pins that.
Run with: python3 .claude/hooks/tests/run_tests.py --hook test_valid_pause.py
"""
from __future__ import annotations

import datetime
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _valid_pause as VP  # noqa: E402

SID = "sess-vp"


def iso(age_s):
    return (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=age_s)).isoformat()


def agent_launch(aid, age=5):
    return {"type": "user", "timestamp": iso(age), "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "tu-" + aid,
         "content": "Async agent launched successfully.\nagentId: %s" % aid}]}}


def shell_launch(tid, age=5):
    return {"type": "user", "timestamp": iso(age), "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "tu-" + tid, "content": "Command running in background with ID: %s" % tid}]}}


def user_text(text):
    return {"type": "user", "timestamp": iso(1), "message": {"role": "user", "content": text}}


def assistant_text(text):
    return {"type": "assistant", "timestamp": iso(0), "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}}


class Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        self.tp = os.path.join(self.root, "proj", SID + ".jsonl")
        os.makedirs(os.path.dirname(self.tp))
        self.recs = []

    def write(self, *recs):
        self.recs.extend(recs)
        with open(self.tp, "w") as f:
            for r in self.recs:
                f.write(json.dumps(r) + "\n")

    def payload(self, bg=None):
        p = {"session_id": SID, "cwd": self.root, "transcript_path": self.tp}
        if bg is not None:
            p["background_tasks"] = bg
        return p

    def vp(self, role="main", bg=None, **kw):
        return VP.valid_pause(self.payload(bg), role, base=self.root, **kw)


class KindTests(Base):
    def test_live_agent_main(self):
        self.write(agent_launch("agt1"))
        p = self.vp("main")
        self.assertEqual((p.kind, p.ids), ("live-agent", ("agt1",)))
        self.assertGreater(p.left_s, 0)

    def test_live_shell_main_valid_headless_none(self):
        self.write(shell_launch("sh1"))
        self.assertEqual(self.vp("main").kind, "live-shell")
        self.assertIsNone(self.vp("main-headless"))                      # G2: the shell is killed at end_turn

    def test_none_when_nothing_live(self):
        self.write(user_text("go on"), assistant_text("done"))
        self.assertIsNone(self.vp("main"))

    def test_closed_agent_not_live(self):
        n = {"type": "user", "timestamp": iso(1), "message": {"role": "user", "content": [
            {"type": "text", "text": "<task-notification><task-id>agt1</task-id><status>completed</status></task-notification>"}]}}
        self.write(agent_launch("agt1"), n)
        self.assertIsNone(self.vp("main"))

    def test_user_pause(self):
        self.write(user_text("pause here and tell me your opinion"))
        self.assertEqual(self.vp("main").kind, "user-pause")
        self.assertIsNone(self.vp("subagent"))                           # kind 1 is main-only (no agent transcript either)

    def test_claim_round_from_extra(self):
        self.write(user_text("x"))
        p = self.vp("author", extra={"claim_ids": ["c1", "c2"], "dispatcher_pred": lambda cid: (cid == "c2", False)})
        self.assertEqual((p.kind, p.ids), ("claim-round", ("c2",)))
        self.assertIsNone(self.vp("main", extra={"claim_ids": ["c1"], "dispatcher_pred": lambda cid: (False, True)}))

    def test_extra_flags(self):
        self.write(user_text("x"))
        self.assertEqual(self.vp("main", extra={"escalated_open": True}).kind, "escalated-open")
        self.assertEqual(self.vp("main", extra={"claims_handed": True}).kind, "claim-handed")
        self.assertIsNone(self.vp("subagent", extra={"escalated_open": True, "claims_handed": True}))

    def test_validation_job(self):
        self.write(user_text("x"))
        real = VP._live_job_import
        VP._live_job_import = lambda: (lambda data: {"_task_dir": "t1", "pid": 1})
        self.addCleanup(setattr, VP, "_live_job_import", real)
        self.assertEqual(self.vp("main").kind, "validation-job")
        self.assertEqual(self.vp("main-headless").kind, "validation-job")
        self.assertIsNone(self.vp("subagent"))

    def test_handback_delivered_subagent(self):
        sub = os.path.join(self.root, "proj", SID, "subagents")
        os.makedirs(sub)
        tp = os.path.join(sub, "agent-A1.jsonl")
        with open(tp, "w") as f:
            f.write(json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [
                {"type": "tool_use", "id": "tu9", "name": "SubagentHandback", "input": {"message": "done"}}]}}) + "\n")
            f.write(json.dumps({"type": "user", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "tu9", "content": "ok"}]}}) + "\n")
        p = {"session_id": SID, "cwd": self.root, "agent_id": "A1", "agent_transcript_path": tp}
        self.assertEqual(VP.valid_pause(p, "subagent", base=self.root).kind, "handback-delivered")
        self.assertIsNone(VP.valid_pause(p, "main", base=self.root))

    def test_wait_line_with_live_shell(self):
        self.write(shell_launch("shx9"), assistant_text("Waiting on shx9 to finish."))
        self.assertEqual(self.vp("main").kind, "live-shell")             # kind 4 hits first; the wait line (kind 6) sits behind it

    def test_monitor_not_live_without_signal(self):
        self.write(assistant_text("Waiting on the Monitor mon7."))
        self.assertIsNone(self.vp("main"))
        p, expired = VP.check(self.payload([{"id": "mon7", "type": "monitor", "status": "running"}]), "main", base=self.root)
        self.assertIsNone(p)                                             # payload entry without a launch parse = unknown launch = spent
        self.assertEqual(expired, ["mon7"])

    def test_total_on_garbage(self):
        self.assertIsNone(VP.valid_pause(None, "main"))
        self.assertIsNone(VP.valid_pause({}, "bogus-role"))
        self.assertIsNone(VP.valid_pause({"transcript_path": 5, "background_tasks": "x"}, "main", base=self.root))

    def test_no_pause_text_valid_pause(self):
        t = VP.no_pause_text("main", {"entries": ["X3 P0"], "cap_hit": True, "expired": ["agt1"]})
        # HOOK-CHANGE-TRIAGE hook-message-contract: _valid_pause.py no_pause_text dropped constant names and CONDUCT ids;
        # failure was "'T5_pause_cap' not found in text"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (plain text, no internal constant names); action: test edited.
        # HOOK-CHANGE-TRIAGE test_valid_pause.py no_pause_text pinned wording verdict: HOOK-WRONG
        # The text failed the hook message contract (M1 verdict line, one NEXT: line); the pinned words follow the new shape.
        for needle in ("blocked (no-valid-pause) —", "NEXT:", "Rule RC22", "X3 P0", "pause cap", "agt1"):
            self.assertIn(needle, t)
        self.assertEqual(sum(1 for ln in t.split("\n") if ln.startswith("NEXT:")), 1)
        self.assertNotIn("T5_", t)
        self.assertNotIn("CONDUCT", t)
        self.assertIn("validation_status.py wait", VP.no_pause_text("main-headless"))


class T5Tests(Base):
    def test_unknown_launch_is_spent(self):
        self.write(user_text("x"))
        p, expired = VP.check(self.payload([{"id": "ghost1", "type": "local_agent", "status": "running"}]), "main", base=self.root)
        self.assertIsNone(p)
        self.assertEqual(expired, ["ghost1"])

    def test_per_id_expiry_old_id_spent_new_id_live(self):
        old = int(__import__("_subagent_live").t5()) + 60
        self.write(agent_launch("old1", age=old), agent_launch("new1", age=5))
        p, expired = VP.check(self.payload(), "main", base=self.root)
        self.assertEqual(p.ids, ("new1",))                               # a later launch never extends an older id
        self.assertEqual(expired, ["old1"])

    def test_old_alone_is_none(self):
        old = int(__import__("_subagent_live").t5()) + 60
        self.write(agent_launch("old1", age=old))
        p, expired = VP.check(self.payload(), "main", base=self.root)
        self.assertIsNone(p)
        self.assertEqual(expired, ["old1"])

    def test_expired_control_fresh(self):
        self.write(agent_launch("old1", age=5))
        self.assertEqual(self.vp("main").ids, ("old1",))                 # positive control for the two cases above


class CapTests(Base):
    def _hit(self, i):
        self.write(user_text("tick %d" % i))                             # grows the transcript: a new stop state per call
        return self.vp("main")

    def test_cap_boundary_8_valid_9th_invalid_then_reset(self):
        self.write(agent_launch("agt1"))
        res = [self._hit(i) is not None for i in range(8)]
        self.assertEqual(res, [True] * 8)
        self.assertIsNone(self._hit(8))                                  # 9th: not a valid pause, count resets
        self.assertIsNotNone(self._hit(9))                               # reset: valid again

    def test_same_state_counts_once(self):
        self.write(agent_launch("agt1"))
        for _ in range(12):                                              # six gates reading one Stop count once
            self.assertIsNotNone(self.vp("main"))

    def test_other_kind_resets(self):
        self.write(agent_launch("agt1"))
        for i in range(7):
            self.assertIsNotNone(self._hit(i))
        self.write(user_text("pause here"))
        self.assertEqual(self.vp("main").kind, "user-pause")             # not live-only: resets the run
        for i in range(8):
            self.assertIsNotNone(self._hit(100 + i))

    def test_one_cheap_launch_per_turn_cut_at_cap(self):
        self.write(agent_launch("c0", age=1))
        got = []
        for i in range(10):
            self.write(agent_launch("c%d" % (i + 1), age=1))             # a fresh cheap launch every turn
            got.append(self.vp("main") is not None)
        self.assertEqual(got, [True] * 8 + [False, True])

    def test_cap_control_mutated(self):
        real = VP.pause_cap
        VP.pause_cap = lambda: 1000
        self.addCleanup(setattr, VP, "pause_cap", real)
        self.write(agent_launch("agt1"))
        self.assertTrue(all(self._hit(i) is not None for i in range(12)))  # without the cap the 9th is valid: the cap case is not vacuous


if __name__ == "__main__":
    unittest.main()
