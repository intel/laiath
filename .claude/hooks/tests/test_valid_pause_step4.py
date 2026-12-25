#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Option-pipeline-stop consults `_valid_pause` (Stop: live= for the S8 wait-form exemption; SubagentStop: live-child release).
Hit = True plus a `valid_pause.hit` event; miss, a kind outside `kinds`, or an exception = False (old check runs).
Positive control: a pause kind outside the honoured set (handback-delivered, user-pause) returns False.
Run with: python3 .claude/hooks/tests/run_tests.py --file test_valid_pause_step4.py
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _valid_pause  # noqa: E402
import _option_pipeline as L  # noqa: E402

# HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
SRC_PATH = os.path.join(HOOKS_DIR, "stop-gate.py")


def load():
    spec = importlib.util.spec_from_file_location("option_pipeline_stop_vp4", SRC_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pause(kind):
    return _valid_pause.Pause(kind, ("a1",), 0, "t")


def fresh_state():
    return {"scope": {"marker": None}, "stop_keys": {}, "decision_records": 0}


class Step4(unittest.TestCase):
    def test_hit_emits_event_and_miss_falls_through(self):
        mod = load()
        events = []
        with mock.patch("_hook_errors.append_event", lambda root, ev: events.append(ev)):
            with mock.patch.object(_valid_pause, "valid_pause", lambda p, r, **k: pause("wait-line")):
                self.assertTrue(mod._valid_pause_hit({"session_id": "s1"}, "main", ("wait-line",)))
            self.assertEqual([(e["event_name"], e["hook"], e["role"], e["kind"]) for e in events],
                             # HOOK-CHANGE-TRIAGE 2026-12-09 stop-gate-tag: the Stop hook id is now stop-gate; failure was the old id option-pipeline-stop in this assertion; verdict: TEST-WRONG; evidence: _option_pipeline.py STOP_HOOK; action: id updated, assertion kept as strict.
                             [("valid_pause.hit", "stop-gate", "main", "wait-line")])
            with mock.patch.object(_valid_pause, "valid_pause", lambda p, r, **k: None):
                self.assertFalse(mod._valid_pause_hit({"session_id": "s1"}, "main", ("wait-line",)))

    def test_kind_outside_honoured_set_does_not_release(self):
        mod = load()
        with mock.patch("_hook_errors.append_event", lambda root, ev: None):
            for kind in ("handback-delivered", "user-pause", "escalated-open", "claim-handed", "validation-job"):
                with mock.patch.object(_valid_pause, "valid_pause", lambda p, r, **k: pause(kind)):
                    self.assertFalse(mod._valid_pause_hit({"session_id": "s1"}, "main", ("wait-line",)), kind)  # positive control
            with mock.patch.object(_valid_pause, "valid_pause", lambda p, r, **k: pause("live-agent")):
                self.assertFalse(mod._valid_pause_hit({"session_id": "s1"}, "main", ("wait-line",)))  # kind outside the set
                self.assertTrue(mod._valid_pause_hit({"session_id": "s1"}, "subagent", ("live-agent", "live-shell", "wait-line")))

    def test_bind_line_requires_pause_id_in_line(self):
        """U1/U2: live-agent honoured on the Stop path only when an id of the pause occurs in the announced line."""
        mod = load()
        kinds = ("live-agent", "live-shell", "wait-line")
        with mock.patch("_hook_errors.append_event", lambda root, ev: None):
            with mock.patch.object(_valid_pause, "valid_pause", lambda p, r, **k: pause("live-agent")):
                self.assertTrue(mod._valid_pause_hit({"session_id": "s1"}, "main", kinds, bind_line="Waiting on agent a1 now."))
                self.assertFalse(mod._valid_pause_hit({"session_id": "s1"}, "main", kinds, bind_line="Waiting on agent zz9 now."))  # dead id
                self.assertFalse(mod._valid_pause_hit({"session_id": "s1"}, "main", kinds, bind_line=""))

    def test_real_valid_pause_live_agent_is_never_wait_line(self):
        """U3: unmocked `_valid_pause.valid_pause` with a live agent returns live-agent, so a Stop path honouring only
        wait-line could never release."""
        import datetime
        import json
        import tempfile
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with tempfile.TemporaryDirectory() as d:
            tp = os.path.join(d, "proj", "s1.jsonl")
            os.makedirs(os.path.dirname(tp))
            recs = [
                {"type": "user", "timestamp": now, "message": {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu-a1", "content": "Async agent launched successfully.\nagentId: a1"}]}},
                {"type": "assistant", "timestamp": now, "message": {"role": "assistant", "content": [
                    {"type": "text", "text": "Waiting on agent a1 now."}]}},
            ]
            with open(tp, "w", encoding="utf-8") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            p = _valid_pause.valid_pause({"session_id": "s1", "cwd": d, "transcript_path": tp}, "main", base=d)
            self.assertIsNotNone(p)
            self.assertEqual((p.kind, p.ids), ("live-agent", ("a1",)))
            self.assertNotEqual(p.kind, "wait-line")

    def test_exception_falls_through(self):
        mod = load()

        def boom(*a, **k):
            raise RuntimeError("boom")
        with mock.patch.object(_valid_pause, "valid_pause", boom):
            self.assertFalse(mod._valid_pause_hit({"session_id": "s1"}, "main", ("wait-line",)))

    def test_call_sites_pass_live_only_kinds(self):
        src = open(SRC_PATH, encoding="utf-8").read()
        calls = []
        for m in re.finditer(r"(?<!def )_valid_pause_hit\(", src):      # balanced-paren scan: nested parens in an argument are fine
            depth, i = 1, m.end()
            while i < len(src) and depth:
                depth += {"(": 1, ")": -1}.get(src[i], 0)
                i += 1
            calls.append(src[m.end():i - 1])
        self.assertGreaterEqual(len(calls), 2, calls)
        for c in calls:
            # HOOK-CHANGE-TRIAGE 2026-12-09: stop-gate.py live-only call site; failure was "('live-agent', 'live-shell') not in the allowed kind sets"; verdict: TEST-WRONG; evidence: a live-only call site was added; action: test edited to allow the live-only kind pair.
            self.assertTrue('("wait-line",)' in c or '("live-agent", "live-shell", "wait-line")' in c
                            or c.rstrip().endswith('("live-agent", "live-shell")'), c)
            for bad in ("handback-delivered", "user-pause", "escalated-open", "claim-handed", "claim-round", "validation-job"):
                self.assertNotIn(bad, c)
        self.assertIn('("live-agent", "live-shell", "wait-line"), bind_line=', src)
        self.assertIn("live=live_pause", src)
        self.assertIn('"main-headless" if headless else "main"', src)

    def test_stop_decide_wait_line_live_plumbing(self):
        """live=True exempts a wait-form announced line; live=False (dead or unknown id: no wait-line hit) and an announced
        step with no wait form still block (S8 unchanged)."""
        def decide(waitform, live):
            an = {"violations": [], "blocks": [], "tool_inc": 0, "subret_inc": 0, "prose_n": 0, "last_uuid": None, "features": [],
                  "announced": {"line": "Waiting on agent a1 now.", "waitform": waitform}}
            return L.stop_decide(L.empty_state(), an, False, False, [], live=live)["action"]
        self.assertEqual(decide(True, True), "allow")    # wait form + live: released
        self.assertEqual(decide(True, False), "block")   # wait form, no live signal: still blocks
        self.assertEqual(decide(False, False), "block")  # announced step, no live id: still blocks
        self.assertEqual(decide(False, True), "block")   # a non-wait announced step is never released by live

    def test_headless_live_shell_only_is_no_pause(self):
        """Headless: valid_pause (role main-headless) never returns live-shell (G2), so the Stop path passes live=False."""
        mod = load()
        with mock.patch.object(_valid_pause, "valid_pause", lambda p, r, **k: pause("live-shell") if r != "main-headless" else None):
            self.assertFalse(mod._valid_pause_hit({"session_id": "s1"}, "main-headless", ("wait-line",)))


if __name__ == "__main__":
    unittest.main()
