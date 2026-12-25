#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Readers: `_valid_pause.check` and `_subagent_live.live_children` read the run registry for launches the transcript tail lost.

Pure in-process cases on temp transcripts and registry files; nothing is spawned and no loop is unbounded.
Run with: python3 .claude/hooks/tests/run_tests.py --file .claude/hooks/tests/option_pipeline/test_run_registry_read.py
"""
from __future__ import annotations

import datetime
import json
import os
import shutil
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)
from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _run_registry as RR  # noqa: E402
import _subagent_live as L  # noqa: E402
import _valid_pause as VP  # noqa: E402

DECLARED = {
    "a_truncated_tail_live", "b_tail_notification_not_live", "c_unbound_and_resumed_live", "d_shell_marker_and_silence",
    "e_lost_notification_expires_at_t5_boundary", "f_stop_row_dead_interim_live", "g_sibling_owner_ignored",
    "i_registry_missing_corrupt_same_as_head", "j_truncated_tail_completed_shell_no_out_live_then_expired",
    "k_main_headless_ignores_registry_shell_and_interactive_twin",
}
SID = "sess-rr-read"
AG, AG2, SH = "a0123456789abcdef", "a1111111111111111", "bx9a1b2c3"
AG3 = "a2222222222222222"
NOW = time.time()


def iso(age_s):
    return (datetime.datetime.fromtimestamp(NOW - age_s, datetime.timezone.utc)).isoformat()


def filler(n=3):
    return [{"type": "user", "timestamp": iso(10), "message": {"role": "user", "content": "chatter %d" % i}} for i in range(n)]


def notif(aid, status="completed"):
    return {"type": "user", "timestamp": iso(2), "message": {"role": "user", "content": [
        {"type": "text", "text": "<task-notification><task-id>%s</task-id><status>%s</status></task-notification>" % (aid, status)}]}}


def launch(aid, age=5):
    return {"type": "user", "timestamp": iso(age), "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "tu-" + aid, "content": "Async agent launched successfully.\nagentId: %s" % aid}]}}


class Base(unittest.TestCase):
    def setUp(self):
        d = os.path.join(REPO_ROOT, ".laiath", "tmp", "run")
        os.makedirs(d, exist_ok=True)
        self.root = tempfile.mkdtemp(prefix="p18read-", dir=d)
        self.addCleanup(shutil.rmtree, self.root, True)
        self.tp = os.path.join(self.root, "proj", SID + ".jsonl")
        os.makedirs(os.path.dirname(self.tp))

    def tail(self, *recs):
        with open(self.tp, "w") as f:
            for r in list(filler()) + list(recs):
                f.write(json.dumps(r) + "\n")

    def row(self, ev, kind, rid, age=5, owner=None, **kw):
        r = {"v": 1, "ts": NOW - age, "ev": ev, "kind": kind, "id": rid, "owner": owner}
        r.update(kw)
        self.assertTrue(RR.append(self.root, SID, r))

    def check(self, role="main"):
        payload = {"session_id": SID, "cwd": self.root, "transcript_path": self.tp}
        return VP.check(payload, role, now=NOW, base=self.root)


class ReadTests(Base):
    def test_declared_names(self):
        have = {n[5:] for n in dir(ReadTests) if n.startswith("test_")}
        self.assertEqual(have - {"declared_names"}, DECLARED)

    def test_a_truncated_tail_live(self):
        self.tail()
        self.assertIsNone(self.check()[0])                       # HEAD answer: launch lost, nothing known
        self.row("launch", "agent", AG)
        p, ex = self.check()
        self.assertEqual((p.kind, p.ids, ex), ("live-agent", (AG,), []))

    def test_b_tail_notification_not_live(self):
        self.row("launch", "agent", AG)
        self.tail(notif(AG))
        self.assertIsNone(self.check()[0])

    def test_c_unbound_and_resumed_live(self):
        self.row("launch", "agent", AG, atype="debug")
        self.row("launch", "agent", AG2, via="resume")
        self.tail()
        p, _ = self.check()
        self.assertEqual((p.kind, p.ids), ("live-agent", tuple(sorted((AG, AG2)))))
        self.row("stop", "agent", AG)
        self.assertEqual(self.check()[0].ids, (AG2,))
        # check FIX: a resumed agent whose original launch (tail) is past T5 is bounded from the resume row, not the old launch
        old_n = notif(AG3)
        old_n["timestamp"] = iso(2400)
        self.row("launch", "agent", AG3, via="resume", age=5)
        self.tail(launch(AG3, age=2500), old_n)
        self.assertIn(AG3, self.check()[0].ids)

    def test_d_shell_marker_and_silence(self):
        out = os.path.join(self.root, "sh.output")
        with open(out, "w") as f:
            f.write("done\n[exited with code 0]\n")
        self.row("launch", "shell", SH, out=out)
        self.tail()
        self.assertIsNone(self.check()[0])                      # exit marker pops it
        self.row("launch", "shell", "bsilent01")
        p, _ = self.check()
        self.assertEqual((p.kind, p.ids), ("live-shell", ("bsilent01",)))

    def test_e_lost_notification_expires_at_t5_boundary(self):
        t5 = L.t5()
        self.row("launch", "agent", AG, age=t5 + 1)
        self.tail()
        p, ex = self.check()
        self.assertIsNone(p)
        self.assertEqual(ex, [AG])
        self.row("launch", "agent", AG2, age=t5 - 1)
        p, ex = self.check()
        self.assertEqual((p.kind, p.ids, ex), ("live-agent", (AG2,), [AG]))

    def test_f_stop_row_dead_interim_live(self):
        self.row("launch", "agent", AG)
        self.tail()
        self.assertEqual(self.check()[0].ids, (AG,))             # an interim stop writes no row: still live
        self.row("stop", "agent", AG)
        self.assertIsNone(self.check()[0])

    def test_g_sibling_owner_ignored(self):
        self.row("launch", "agent", AG, owner="asibling00000001")
        self.tail()
        self.assertIsNone(self.check()[0])
        self.assertEqual(L.live_children(filler(), [], {}, None, None, reg=RR.live_rows(self.root, SID, None, NOW)), [])
        self.assertEqual(L.live_children(filler(), [], {}, None, None, reg=RR.live_rows(self.root, SID, "asibling00000001", NOW)), [AG])

    def test_i_registry_missing_corrupt_same_as_head(self):
        self.tail(launch(AG))
        head = self.check()
        p = RR.path_of(self.root, SID)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(b"\x00garbage\n{not json\n[1,2]\n")
        self.assertEqual(self.check(), head)
        self.assertEqual(head[0].ids, (AG,))
        self.tail()
        self.assertEqual(self.check(), (None, []))

    def test_j_truncated_tail_completed_shell_no_out_live_then_expired(self):
        t5 = L.t5()
        self.row("launch", "shell", SH, age=t5 - 1)             # completed, but no out path and no marker: silence is live
        self.tail()
        p, ex = self.check()
        self.assertEqual((p.kind, p.ids, ex), ("live-shell", (SH,), []))
        self.row("launch", "shell", "bold00001", age=t5 + 1)
        p, ex = self.check()
        self.assertEqual(ex, ["bold00001"])
        self.assertEqual(p.ids, (SH,))

    def test_k_main_headless_ignores_registry_shell_and_interactive_twin(self):
        self.row("launch", "shell", SH)
        self.tail()
        self.assertIsNone(self.check("main-headless")[0])
        self.assertEqual(self.check("main")[0].kind, "live-shell")


if __name__ == "__main__":
    unittest.main()
