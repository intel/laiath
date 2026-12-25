#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Stop-hook audit: user-pause cap on S8, progress re-arm of the per-line caps, T5 bound on
`live_transcript`, dead flags. Direct `stop_decide` / `analyze_stop` calls with hand-built analyses.

Run with: python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_stop_audit_user_pause_caps.py
"""
from __future__ import annotations

import datetime
import hashlib
import os
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for _p in (TESTS_DIR, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _testkit_option_pipeline import LIB, TB  # noqa: E402
from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:     # the library puts it there lazily; the sibling-module imports below need it first
    sys.path.insert(0, HOOKS_DIR)

PLAIN = "Next I will run the lint."
PKEY = "S8:" + hashlib.sha1(PLAIN.encode("utf-8")).hexdigest()
SID = "sess-audit-caps"
LIVE = "a1122334455667788"


def _an(user_pause=False, tools=0, line=PLAIN, live=None, **kw):
    an = {"violations": [], "blocks": [], "tool_inc": tools, "subret_inc": 0, "prose_n": 0, "last_uuid": "u-1",
          "features": [], "live_transcript": list(live or []), "dead_transcript": [], "user_pause": user_pause}
    if line is not None:
        an["announced"] = {"line": line, "waitform": False}
    an.update(kw)
    return an


def _launch(tid, ts):
    e = TB._entry("user", [{"type": "tool_result", "tool_use_id": "t",
                            "content": "Async agent launched successfully. agentId: %s (background)" % tid}], 1)
    e["timestamp"] = ts
    return e


def _iso(delta_s):
    return (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=delta_s)).isoformat()


class D4UserPause(unittest.TestCase):
    def test_fourth_honored_pause_blocks_s8(self):
        st = LIB.empty_state()
        for n in range(LIB.USER_PAUSE_CAP):
            r = LIB.stop_decide(st, _an(user_pause=True), False, False, False)
            self.assertEqual(r["action"], "allow", n)
        self.assertEqual(st["stop_keys"][LIB.USER_PAUSE_KEY], LIB.USER_PAUSE_CAP)
        # the analysis now reads the counter: the pause no longer counts
        with tempfile.TemporaryDirectory() as base:
            es = [TB._entry("user", "pause here please", 0)]
            an = LIB.analyze_stop(PLAIN, es, None, LIB.pipeline_root(base), SID, base, state=st)
            self.assertFalse(an["user_pause"])
            an2 = LIB.analyze_stop(PLAIN, es, None, LIB.pipeline_root(base), SID, base, state=LIB.empty_state())
            self.assertTrue(an2["user_pause"])
        r = LIB.stop_decide(st, _an(user_pause=False), False, False, False)
        self.assertEqual(r["action"], "block")
        self.assertEqual(r["violation"]["code"], "S8")

    def test_single_last_user_function(self):
        self.assertFalse(hasattr(LIB, "last_user_text"))
        fb = TB._entry("user", "Stop hook feedback: valid pause, stop here", 1)
        self.assertIsNone(LIB.last_real_user_text([fb]))
        import _valid_pause as VP
        with tempfile.TemporaryDirectory() as base:
            tp = os.path.join(base, "t.jsonl")
            import json
            with open(tp, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(fb) + "\n")
            p, _ = VP.check({"session_id": SID, "transcript_path": tp, "cwd": base}, "main", base=base)
            self.assertFalse(p is not None and p.kind == "user-pause")

    def test_progress_resets_count(self):
        st = LIB.empty_state()
        st["stop_keys"][LIB.USER_PAUSE_KEY] = LIB.USER_PAUSE_CAP
        st["s8_progress"] = {"tools": 0}
        LIB.stop_decide(st, _an(tools=LIB.PROGRESS_TOOLS, line=None), False, False, False)
        self.assertNotIn(LIB.USER_PAUSE_KEY, st["stop_keys"])


class ProgressRearm(unittest.TestCase):
    def _capped(self):
        st = LIB.empty_state()
        st["stop_keys"][PKEY] = 1
        st["s8_progress"] = {"tools": 0}
        return st

    def test_capped_without_progress_stays_released(self):
        st = self._capped()
        r = LIB.stop_decide(st, _an(tools=1), False, False, False)
        self.assertEqual(r["action"], "allow")
        self.assertEqual(r["released_by"], "cap")

    def test_progress_rearms_same_line(self):
        st = self._capped()
        r = LIB.stop_decide(st, _an(tools=LIB.PROGRESS_TOOLS), False, False, False)
        self.assertEqual(r["action"], "block")
        self.assertEqual(r["violation"]["code"], "S8")

    def test_decision_cap_keys_survive_reset(self):
        st = self._capped()
        st["stop_keys"][LIB.USER_PAUSE_KEY] = 2
        st["stop_keys"]["d-some-decision"] = 1
        st["stop_keys"][LIB.NOPROG_KEY] = 1
        st["stop_keys"][LIB.REG_RETRY_KEY] = 1
        LIB.stop_decide(st, _an(tools=LIB.PROGRESS_TOOLS, line=None), False, True, False)   # stop_hook_active: no chain reset
        self.assertNotIn(PKEY, st["stop_keys"])
        self.assertNotIn(LIB.USER_PAUSE_KEY, st["stop_keys"])
        self.assertEqual(st["stop_keys"].get("d-some-decision"), 1)
        self.assertEqual(st["stop_keys"].get(LIB.NOPROG_KEY), 1)
        self.assertEqual(st["stop_keys"].get(LIB.REG_RETRY_KEY), 1)
        self.assertEqual(st["s8_progress"], {"tools": 0})              # kept: the chain re-arm reads it

    def test_chain_rearm_survives_reset(self):
        st = LIB.empty_state()
        ost = {"key": "k1", "summary": "open"}
        for i, active in enumerate([False] + [True] * 5):
            r = LIB.stop_decide(st, _an(tools=LIB.PROGRESS_TOOLS, line=None, open_state=ost), False, active, False)
            self.assertEqual(r["action"], "block", i)


class T5Bound(unittest.TestCase):
    def _live(self, ts, patch=None):
        with tempfile.TemporaryDirectory() as base:
            es = [TB._entry("user", "continue", 0), _launch(LIVE, ts)]
            return LIB.analyze_stop("Waiting for agent %s." % LIVE, es, None, LIB.pipeline_root(base), SID, base, state=LIB.empty_state())

    def test_expired_id_leaves_live_set(self):
        an = self._live(_iso(LIB_T5() + 600))
        self.assertNotIn(LIVE, an["live_transcript"])
        self.assertNotIn(LIVE, an["dead_transcript"])

    def test_fresh_id_stays_live(self):
        an = self._live(_iso(5))
        self.assertIn(LIVE, an["live_transcript"])

    def test_launch_outside_tail_is_expired(self):
        with tempfile.TemporaryDirectory() as base:
            es = [TB._entry("user", "continue", 0), TB._entry("user", "launch of %s elsewhere" % LIVE, 1)]
            an = LIB.analyze_stop("Waiting for agent %s." % LIVE, es, None, LIB.pipeline_root(base), SID, base, state=LIB.empty_state())
            self.assertNotIn(LIVE, an["live_transcript"])

    def test_exception_keeps_list(self):
        import _valid_pause as VP
        with mock.patch.object(VP, "_bound_ids", side_effect=RuntimeError("boom")):
            an = self._live(_iso(LIB_T5() + 600))
        self.assertIn(LIVE, an["live_transcript"])


def LIB_T5():
    import _subagent_live as L
    return int(L.t5())


class DeadFlags(unittest.TestCase):
    def test_s3b_flag_resets_on_fresh_chain(self):
        st = LIB.empty_state()
        st["s3b_blocked"] = True
        LIB.stop_decide(st, _an(line=None), False, False, False)
        self.assertFalse(st["s3b_blocked"])
        st["s3b_blocked"] = True
        LIB.stop_decide(st, _an(line=None), False, True, False)       # same chain: stays
        self.assertTrue(st["s3b_blocked"])

    def test_escalated_open_no_longer_exempts_s8(self):
        r = LIB.stop_decide(LIB.empty_state(), _an(escalated_open=True), False, False, False)
        self.assertEqual(r["action"], "block")
        self.assertEqual(r["violation"]["code"], "S8")


if __name__ == "__main__":
    unittest.main()
