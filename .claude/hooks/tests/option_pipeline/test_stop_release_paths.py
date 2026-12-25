#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""S8 release paths in `stop_decide` (dead-id check before the live_unknown release, no-progress hold on the
chain release, open-state and unreported checks on a released announced line).

Run with: python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_stop_release_paths.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for _p in (TESTS_DIR, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _testkit_option_pipeline import LIB, TB, HookRunner  # noqa: E402

WAIT_DEAD = "Waiting on ag-dead; I will inspect its output when it finishes."
WAIT_UNKNOWN = "Waiting on ag-unknown; I will inspect its output when it finishes."
WAIT_LIVE = "Waiting on ag-live; I will inspect its output when it finishes."
WAIT_PLAIN = "I'm waiting on the worker."
PLAIN = "Next I will run the lint."


def _an(line=None, wait=False, open_state=False, key="k-open", features=None, live=None, dead=None, unreported=False, tools=0):
    an = {"violations": [], "blocks": [], "tool_inc": tools, "subret_inc": 0, "prose_n": 0, "last_uuid": "u-1",
          "features": list(features or []), "live_transcript": list(live or []), "dead_transcript": list(dead or [])}
    if line is not None:
        an["announced"] = {"line": line, "waitform": wait}
    if open_state:
        an["open_state"] = {"key": key, "summary": "open items"}
    if unreported:
        an["unreported"] = {"key": "k-unrep", "summary": "unreported"}
    return an


def _kinds(res):
    return [v.get("kind") or "announce" for v in res["pending"] if v["code"] == "S8"]


class D1DeadId(unittest.TestCase):
    def test_d1_dead_id_blocks_despite_truncation(self):
        for feat in ("tail_truncated", "marker_lost"):
            r = LIB.stop_decide(LIB.empty_state(), _an(WAIT_DEAD, True, features=[feat], dead=["ag-dead"]), False, False, False)
            self.assertEqual(r["action"], "block", feat)
            self.assertIsNone(r["s8_live_unknown"], feat)

    def test_d1_unknown_id_keeps_live_unknown(self):
        r = LIB.stop_decide(LIB.empty_state(), _an(WAIT_UNKNOWN, True, features=["tail_truncated"], dead=["ag-dead"]), False, False, False)
        self.assertEqual(r["action"], "allow")
        self.assertIsNotNone(r["s8_live_unknown"])

    def test_d1_live_id_passes(self):
        r = LIB.stop_decide(LIB.empty_state(), _an(WAIT_LIVE, True, features=["tail_truncated"], live=["ag-live"], dead=["ag-dead"]),
                            False, False, False)
        self.assertEqual(r["action"], "allow")
        self.assertIsNone(r["s8_live_unknown"])
        self.assertEqual(r["pending"], [])

    def test_d1_hook_process_closed_id_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            hr = HookRunner(tmp)
            body = ("<task-notification>\n<task-id>ag-dead</task-id>\n<status>completed</status>\n"
                    "<result>done</result>\n</task-notification>")
            note = TB._entry("user", body, 12)
            note["origin"] = {"kind": "task-notification"}
            launch = [
                TB._entry("user", "start work", 10),
                TB._entry("assistant", [{"type": "tool_use", "id": "tu-ag-dead", "name": "Agent",
                                         "input": {"subagent_type": "check", "prompt": "check", "run_in_background": True}}], 11),
                TB._entry("user", [{"type": "tool_result", "tool_use_id": "tu-ag-dead",
                                    "content": [{"type": "text", "text": "Async agent launched successfully.\nagentId: ag-dead\noutput_file: x"}]}], 12),
            ]
            note = dict(note)
            note["uuid"] = "u-note"
            pad = [TB._entry("assistant", [{"type": "text", "text": "x" * (LIB.TAIL_BYTES + 2048)}], 0)]
            entries = pad + launch + [note, TB._entry("assistant", [{"type": "text", "text": WAIT_DEAD}], 14)]
            tr = hr.transcript(entries)
            payload = {"hook_event_name": "Stop", "session_id": "sess-release-d1", "transcript_path": tr,
                       "stop_hook_active": False, "last_assistant_message": WAIT_DEAD, "background_tasks": []}
            rc, out, _err = hr.run(payload, headless=False)
            self.assertEqual((rc, (out or {}).get("decision")), (0, "block"))


class D2NoProgressHold(unittest.TestCase):
    def _chain(self, n, tools_after_first=0, open_state=True, st=None):
        st = st or LIB.empty_state()
        out = []
        for i in range(n):
            an = _an(PLAIN + " %d" % i if not open_state else None, open_state=open_state, key="k%d" % i,
                     tools=tools_after_first if i == 1 else 0)
            out.append(LIB.stop_decide(st, an, False, i > 0, False))
        return out, st

    def test_d2_noprogress_holds_then_chain_release(self):
        out, st = self._chain(4)
        self.assertEqual([(r["action"], r["released_by"]) for r in out],
                         [("block", "none"), ("block", "none"), ("block", "none"), ("allow", "chain")])
        self.assertEqual(st["stop_keys"][LIB.NOPROG_KEY], 2)
        self.assertIn("notice", out[3])

    def test_d2_tool_since_hold_keeps_existing_behaviour(self):
        out, st = self._chain(2, tools_after_first=1)
        self.assertNotIn(LIB.NOPROG_KEY, st["stop_keys"])
        self.assertEqual(out[1]["released_by"], "none")      # `_progress` block: a tool ran since the last hold

    def test_d2_no_open_state_chain_release_as_before(self):
        out, st = self._chain(2, open_state=False)
        self.assertEqual((out[0]["action"], out[1]["action"], out[1]["released_by"]), ("block", "allow", "chain"))
        self.assertNotIn(LIB.NOPROG_KEY, st["stop_keys"])

    def test_d2_fresh_chain_resets_counter(self):
        _out, st = self._chain(3)
        self.assertEqual(st["stop_keys"][LIB.NOPROG_KEY], 2)
        LIB.stop_decide(st, _an(open_state=True, key="k-fresh"), False, False, False)
        self.assertNotIn(LIB.NOPROG_KEY, st["stop_keys"])


class D3ReleasedLines(unittest.TestCase):
    def test_d3_announced_line_released_by_cap_is_judged(self):
        st = LIB.empty_state()
        an = _an(PLAIN, False, open_state=True)
        first = LIB.stop_decide(st, an, False, False, False)
        self.assertEqual(first["action"], "block")
        st["s8_chain_blocked"] = False
        second = LIB.stop_decide(st, an, False, False, False)       # same key: per-key cap reached
        self.assertEqual(second["released_by"], "cap")
        self.assertIn("notice", second)                              # open work, no tool since the hold: judged, not silent

    def test_d3_live_unknown_release_meets_open_state(self):
        r = LIB.stop_decide(LIB.empty_state(), _an(WAIT_PLAIN, True, open_state=True, features=["tail_truncated"]), False, False, False)
        self.assertIn("open-state", _kinds(r))
        self.assertEqual(r["action"], "block")
        self.assertIsNotNone(r["s8_live_unknown"])

    def test_d3_live_id_in_closing_is_free(self):
        r = LIB.stop_decide(LIB.empty_state(), _an(WAIT_LIVE, True, open_state=True, features=["tail_truncated"], live=["ag-live"]),
                            False, False, False)
        self.assertEqual((r["action"], r["pending"]), ("allow", []))

    def test_d3_live_unknown_release_meets_unreported(self):
        r = LIB.stop_decide(LIB.empty_state(), _an(WAIT_PLAIN, True, features=["tail_truncated"], unreported=True), False, False, False)
        self.assertIn("unreported", _kinds(r))
        self.assertEqual(r["action"], "block")

    def test_d3_is_live_release_has_no_open_state_violation(self):
        r = LIB.stop_decide(LIB.empty_state(), _an(WAIT_LIVE, True, open_state=True, live=["ag-live"]), False, False, False)
        self.assertNotIn("open-state", _kinds(r))
        self.assertEqual(r["action"], "allow")

    def test_d3_announce_violation_does_not_double_count(self):
        r = LIB.stop_decide(LIB.empty_state(), _an(PLAIN, False, open_state=True, unreported=True), False, False, False)
        self.assertEqual(_kinds(r), ["announce"])

class OpenStateTruncatedTail(unittest.TestCase):
    """A closing with no announced line and open ledger work was released whenever the transcript tail was truncated."""

    def test_truncated_tail_open_state_blocks(self):
        for feat in ("tail_truncated", "marker_lost"):
            r = LIB.stop_decide(LIB.empty_state(), _an(None, open_state=True, features=[feat]), False, False, False)
            self.assertEqual((r["action"], _kinds(r)), ("block", ["open-state"]), feat)

    def test_live_bound_id_still_free(self):
        r = LIB.stop_decide(LIB.empty_state(), _an(None, open_state=True, features=["tail_truncated"]), False, False, False, live=True)
        self.assertEqual((r["action"], r["pending"]), ("allow", []))

    def test_holds_after_prior_s8_block_in_chain_and_stays_bounded(self):
        st = LIB.empty_state()
        st["s8_chain_blocked"] = True                 # an earlier S8 block already used this chain
        an = _an(None, open_state=True, features=["tail_truncated"])
        r1 = LIB.stop_decide(st, an, False, True, False)
        self.assertEqual((r1["action"], _kinds(r1)), ("block", ["open-state"]))      # no-progress hold
        r2 = LIB.stop_decide(st, an, False, True, False)
        self.assertEqual((r2["action"], r2["released_by"]), ("allow", "cap"))        # existing per-key cap: bounded, no loop


if __name__ == "__main__":
    unittest.main(verbosity=2)
