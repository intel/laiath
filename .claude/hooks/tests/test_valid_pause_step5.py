#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The bound arithmetic of `claim-main-stop`, `claim-author-hold` and `subagent-live-hold` moved into `_valid_pause`
(`bg_bound_left_newest`, `set_bound`) with NO behaviour change. Parity: a frozen copy of each OLD body (HEAD 229ebea2f) against the
real hook functions on the same real transcript files; `now=` is passed explicitly, nothing is mocked (no `_valid_pause`, `_subagent_live`
or `time` patch).

Reachability (no gate honours a pause kind; none calls `_valid_pause.check`):
 - claim-main-stop skip: reached only when the Stop payload lists a running `background_tasks` entry (the audit-typed entries count too).
 - claim-author-hold hold: reached only when an author stops with a live child listed in `background_tasks` or launched in its transcript.
 - subagent-live-hold: reached only for a non-author, non-audit subagent with a live own child.
Documented difference (per-id vs set-oldest): a mixed set (old expired + new live id) is expired in the two set-oldest gates; per id it
would still be live. The parity move keeps set-oldest; unify only by an explicit decision.
Run with: python3 .claude/hooks/tests/run_tests.py --file test_valid_pause_step5.py
"""
from __future__ import annotations

import datetime
import json
import os
import re
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from _hookharness import HOOKS_DIR, load_hook  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _subagent_live as L  # noqa: E402
import _valid_pause  # noqa: E402
from _option_pipeline import read_tail  # noqa: E402

T5 = L.t5()
OLD_AGE = int(T5 * 10)
BG_TAIL = 16 * 1048576


def iso(age_s, now):
    return datetime.datetime.fromtimestamp(now - age_s, datetime.timezone.utc).isoformat()


def launch_rec(tid, age, now, loose=False, stamped=True):
    """A real launch result. `loose`: the shell move line (a launch `_launched_ids` sees, but `launch_ts` strict misses: no 'running in background').
    `stamped=False`: no timestamp, so the launch time is unknown (the id is still a live child of the transcript)."""
    text = "Command was moved to the background (ID: %s)" % tid if loose else "Command running in background with ID: %s" % tid
    rec = {"type": "user", "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "tu-" + tid, "content": text}]}}
    if stamped:
        rec["timestamp"] = iso(age, now)
    return rec


# ---- frozen OLD bodies (HEAD 229ebea2f), `time.time()` replaced by an explicit `now` ------------------------------------------
def old_main_stop(payload, bg, now):                       # claim-main-stop.py:95-112
    try:
        ids = L._bg_ids(bg) or ["bg#0"]
        entries = read_tail(payload.get("transcript_path"), BG_TAIL)[0]
        best = 0
        for i in ids:
            ts = L.launch_ts(entries, [i])
            if ts is None:
                ts = L.launch_ts(entries, [i], loose=True)
            best = max(best, L.bound_left(ts, now))
        return best
    except Exception:
        return 1


def old_author_hold(tpath, sub, bg, own_id, now):          # claim-author-hold.py:137-158
    try:
        bg = bg if isinstance(bg, list) else []
        entries = []
        if tpath:
            entries = read_tail(tpath)[0]
        ids = L.live_children(entries, bg, {}, sub, own_id)
        if not ids:
            return [], None
        metas = {i: L.read_meta(sub, i) for i in ids}
        ids = L.live_children(entries, bg, metas, sub, own_id)
        if not ids:
            return [], None
        ts = L.launch_ts(entries, ids)
        return ids, (None if ts is None else L.bound_left(ts, now))
    except Exception:
        return [], None


def old_sub_tail(entries, bg, sdir, own, atype, aid, t):  # subagent-live-hold.py:102-117
    ids = L.live_children(entries, bg, {}, sdir, own)
    metas = {i: L.read_meta(sdir, i) for i in ids}
    ids = L.live_children(entries, bg, metas, sdir, own)
    if not ids:
        return None
    ts = L.launch_ts(entries, ids)
    if ts is None:
        ts = L.launch_ts(entries, ids, loose=True)
    if ts is None:
        return None
    left = L.bound_left(ts, t)
    if left <= 0:
        rows = [f"agent_type={atype} agent_id={aid} late_child={i} age_s={int(t - ts)} bound_s={int(L.t5())}" for i in ids]
        return ("expired", ids, rows)
    return ("block", ids, left)


class Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        self.sub = os.path.join(self.root, "proj", "sess", "subagents")
        os.makedirs(self.sub)
        self.now = time.time()

    def write(self, name, recs):
        p = os.path.join(self.sub, name)
        with open(p, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        return p


class TestMainStop(Base):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_hook("claim-main-stop.py")

    def same(self, recs, bg, tpath=None):
        p = tpath if tpath is not None else self.write("main.jsonl", recs)
        payload = {"transcript_path": p}
        old = old_main_stop(payload, bg, self.now)
        new = self.mod._bg_bound_left(payload, bg, self.now)
        self.assertEqual(old, new)
        return new

    def test_inside_bound(self):
        left = self.same([launch_rec("t1", 5, self.now)], [{"id": "t1", "status": "running"}])
        self.assertGreater(left, 0)

    def test_older_than_bound(self):
        self.assertEqual(self.same([launch_rec("t1", OLD_AGE, self.now)], [{"id": "t1", "status": "running"}]), 0)

    def test_unknown_launch_keeps_whole_bound(self):
        self.assertEqual(self.same([], [{"id": "t1", "status": "running"}]), T5)

    def test_loose_launch(self):
        self.same([launch_rec("t1", OLD_AGE, self.now, loose=True)], [{"id": "t1", "status": "running"}])

    def test_two_ids_newest_wins(self):
        recs = [launch_rec("old1", OLD_AGE, self.now), launch_rec("new1", 5, self.now)]
        left = self.same(recs, [{"id": "old1", "status": "running"}, {"id": "new1", "status": "running"}])
        self.assertGreater(left, 0)

    def test_bad_background_tasks(self):
        for bg in ("junk", None, 7, {}):
            self.same([launch_rec("t1", 5, self.now)], bg)

    def test_unreadable_transcript_is_one(self):
        self.assertEqual(self.same([], [{"id": "t1", "status": "running"}], tpath=os.path.join(self.root, "nope.jsonl")), 1)

    def test_audit_typed_entry_still_counts(self):
        bg = [{"id": "aud1", "status": "running", "agent_type": "claim-reviewer"}]
        left = self.same([launch_rec("aud1", 5, self.now)], bg)
        self.assertGreater(left, 0)
        self.assertEqual(L.live_children([launch_rec("aud1", 5, self.now)], bg, {}, None, None), [])   # positive control: live_children drops it, the main-stop bound does not

    def test_headless_shell_entry_still_counts(self):
        old = os.environ.get("LAIATH_HEADLESS_GOAL")
        os.environ["LAIATH_HEADLESS_GOAL"] = "1"
        try:
            left = self.same([launch_rec("sh1", 5, self.now)], [{"id": "sh1", "status": "running", "type": "shell"}])
        finally:
            if old is None:
                os.environ.pop("LAIATH_HEADLESS_GOAL", None)
            else:
                os.environ["LAIATH_HEADLESS_GOAL"] = old
        self.assertGreater(left, 0)

    def test_module_function_is_the_one_called(self):
        p = self.write("main.jsonl", [launch_rec("t1", 5, self.now)])
        self.assertEqual(_valid_pause.bg_bound_left_newest({"transcript_path": p}, [{"id": "t1", "status": "running"}], self.now),
                         self.mod._bg_bound_left({"transcript_path": p}, [{"id": "t1", "status": "running"}], self.now))


class TestAuthorHold(Base):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_hook("claim-author-hold.py")

    def same(self, recs, bg=None, tpath=None):
        p = tpath if tpath is not None else self.write("agent-A1.jsonl", recs)
        old = old_author_hold(p, self.sub, bg, "A1", self.now)
        new = self.mod._live_children(p, self.sub, bg, "A1")
        self.assertEqual(old[0], new[0])
        if old[1] is None or new[1] is None:
            self.assertIsNone(old[1])
            self.assertIsNone(new[1])
        else:
            self.assertAlmostEqual(old[1], new[1], delta=5)     # the hook reads the wall clock itself
        return new

    def test_inside_bound(self):
        ids, left = self.same([launch_rec("c1", 5, self.now)])
        self.assertEqual(ids, ["c1"])
        self.assertGreater(left, 0)

    def test_older_than_bound(self):
        ids, left = self.same([launch_rec("c1", OLD_AGE, self.now)])
        self.assertEqual((ids, left), (["c1"], 0))

    def test_unknown_launch_left_none(self):
        ids, left = self.same([launch_rec("c1", 5, self.now, stamped=False)])
        self.assertEqual((ids, left), (["c1"], None))

    def test_two_ids_set_oldest(self):
        ids, left = self.same([launch_rec("old1", OLD_AGE, self.now), launch_rec("new1", 5, self.now)])
        self.assertEqual(sorted(ids), ["new1", "old1"])
        self.assertEqual(left, 0)                                # set-oldest: expired; per id `new1` would still be live (documented difference)
        live, expired = _valid_pause._bound_ids([launch_rec("old1", OLD_AGE, self.now), launch_rec("new1", 5, self.now)], ["old1", "new1"], self.now)
        self.assertEqual((sorted(live), expired), (["new1"], ["old1"]))

    def test_bad_background_tasks(self):
        for bg in ("junk", None, 7):
            ids, _left = self.same([launch_rec("c1", 5, self.now)], bg=bg)
            self.assertEqual(ids, ["c1"])                        # non-vacuous: a live child is compared

    def test_unreadable_transcript(self):
        self.assertEqual(self.same([], tpath=os.path.join(self.root, "nope.jsonl")), ([], None))


class TestSubagentLiveHold(Base):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_hook("subagent-live-hold.py")

    def same(self, recs, bg=None):
        p = self.write("agent-A1.jsonl", recs)
        payload = {"agent_id": "A1", "agent_type": "implement", "agent_transcript_path": p}
        if bg is not None:
            payload["background_tasks"] = bg
        old = old_sub_tail(read_tail(p)[0], bg if isinstance(bg, list) else [], self.sub, "A1", "implement", "A1", self.now)
        new = self.mod.decide(payload, now=self.now)
        self.assertEqual(old, new)
        return new

    def test_inside_bound(self):
        r = self.same([launch_rec("c1", 5, self.now)])
        self.assertEqual(r[0], "block")

    def test_older_than_bound(self):
        r = self.same([launch_rec("c1", OLD_AGE, self.now)])
        self.assertEqual(r[0], "expired")

    def test_unknown_launch_allows(self):
        self.assertIsNone(self.same([launch_rec("c1", 5, self.now, stamped=False)]))

    def test_loose_launch_found(self):
        r = self.same([launch_rec("c1", OLD_AGE, self.now, loose=True)])
        self.assertEqual(r[0], "expired")                        # strict launch_ts is None for the move line; only the loose retry finds it

    def test_two_ids_set_oldest_expired(self):
        r = self.same([launch_rec("old1", OLD_AGE, self.now), launch_rec("new1", 5, self.now)])
        self.assertEqual(r[0], "expired")                        # per id `new1` would still be live (documented difference)

    def test_bad_background_tasks(self):
        for bg in ("junk", 7):
            self.assertEqual(self.same([launch_rec("c1", 5, self.now)], bg=bg)[0], "block")


def _call_args(src, name):
    """Argument text of every `name(` call in `src` (balanced-paren scan: nested parens are fine)."""
    out = []
    for m in re.finditer(r"(?<!def )%s\(" % re.escape(name), src):
        depth, i = 1, m.end()
        while i < len(src) and depth:
            depth += {"(": 1, ")": -1}.get(src[i], 0)
            i += 1
        out.append(src[m.end():i - 1])
    return out


class TestCallSites(unittest.TestCase):
    def src(self, name):
        with open(os.path.join(HOOKS_DIR, name), encoding="utf-8") as f:
            return f.read()

    def test_call_sites_use_module_functions(self):
        for name, fn, loose in (("claim-main-stop.py", "bg_bound_left_newest", None),
                                ("claim-author-hold.py", "set_bound", "loose=False"),
                                ("subagent-live-hold.py", "set_bound", "loose=True")):
            with self.subTest(gate=name):
                src = self.src(name)
                calls = _call_args(src, "_valid_pause." + fn)
                self.assertEqual(len(calls), 1, calls)
                if loose:
                    self.assertTrue(calls[0].rstrip().endswith(loose), calls[0])
                self.assertNotIn("launch_ts(", src)
                self.assertNotIn("bound_left(", src.replace("bg_bound_left_newest(", "").replace("_bg_bound_left(", ""))

    def test_no_pause_kind_honoured(self):
        for name in ("claim-main-stop.py", "claim-author-hold.py", "subagent-live-hold.py"):
            with self.subTest(gate=name):
                src = self.src(name)
                self.assertNotIn("_valid_pause_hit", src)
                self.assertNotIn("_valid_pause.check", src)
                self.assertNotIn("valid_pause(", src)

    def test_positive_control_scan_detects_direct_call(self):
        self.assertTrue(_call_args("x = SL.launch_ts(entries, ids)", "SL.launch_ts"))   # the scan finds a direct call it forbids


if __name__ == "__main__":
    unittest.main()
