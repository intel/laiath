#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Sub-agent rows live in `<sid>.sub.jsonl` with their own cap; `rows` merges both files by ts.

Run with: python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_run_registry_split.py
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)
from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _run_registry as reg  # noqa: E402

# HOOK-CHANGE-TRIAGE 2026-12-10 new test file, DECLARED names the cases; failure was "none (new coverage)"; verdict: ADDED
DECLARED = {
    "split_routing", "split_merge_ts_order", "split_merge_tie_launch_before_stop", "split_independent_caps",
    "split_flood_keeps_main_rows", "split_read_window_per_file", "split_sweep_both", "split_adopt_across_files",
    "split_start_merge_across_files", "split_replay_lift_both_files",
}
SID = "sess-split"
FRESH = 1000.0


def row(ts, ev, i, owner=None, **kw):
    return dict({"v": 1, "ts": ts, "ev": ev, "kind": "agent", "id": i, "owner": owner}, **kw)


class SplitTests(unittest.TestCase):
    def setUp(self):
        d = os.path.join(REPO_ROOT, ".laiath", "tmp", "run")
        os.makedirs(d, exist_ok=True)
        self.root = tempfile.mkdtemp(prefix="split-", dir=d)
        self.addCleanup(shutil.rmtree, self.root, True)
        self.addCleanup(setattr, reg, "CAP_BYTES", reg.CAP_BYTES)
        self.addCleanup(setattr, reg, "ADOPT", reg.ADOPT)
        reg.ADOPT = True

    def main_p(self):
        return reg.path_of(self.root, SID)

    def sub_p(self):
        return reg.sub_path_of(self.root, SID)

    def has(self, p, needle):
        try:
            with open(p, "r", encoding="ascii") as f:
                return needle in f.read()
        except OSError:
            return False

    def fill(self, p, n):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "ab") as f:
            f.write(b"\n" * n)

    def put(self, *rs):
        for r in rs:
            self.assertTrue(reg.append(self.root, SID, r))

    def test_declared_names(self):
        self.assertEqual({n[5:] for n in dir(SplitTests) if n.startswith("test_")} - {"declared_names"}, DECLARED)

    def test_split_routing(self):
        self.put(row(1, "launch", "m1"), row(2, "stop", "m1"), row(3, "launch", "m2", via="start"),
                 row(4, "launch", "m3", owner="a1", via="start"),
                 row(5, "launch", "s1", owner="a1"), row(6, "stop", "s1", owner="a1"))
        # HOOK-CHANGE-TRIAGE 2026-12-10 routing by owner and via; failure was "none (new coverage)"; verdict: ADDED
        for i in ("m1", "m2", "m3"):
            self.assertTrue(self.has(self.main_p(), '"id":"%s"' % i), i)
            self.assertFalse(self.has(self.sub_p(), '"id":"%s"' % i), i)
        # HOOK-CHANGE-TRIAGE 2026-12-10 sub rows in the sub file; failure was "none (new coverage)"; verdict: ADDED
        self.assertTrue(self.has(self.sub_p(), '"id":"s1"'))
        self.assertFalse(self.has(self.main_p(), '"id":"s1"'))
        # HOOK-CHANGE-TRIAGE 2026-12-10 a sid ending in .sub is refused; failure was "none (new coverage)"; verdict: ADDED
        self.assertIsNone(reg.path_of(self.root, "x.sub"))
        self.assertIsNone(reg.sub_path_of(self.root, "x.sub"))

    def test_split_merge_ts_order(self):
        self.put(row(10, "launch", "m1"), row(30, "launch", "m2"), row(20, "launch", "s1", owner="a1"),
                 row(40, "launch", "s2", owner="a1"))
        # HOOK-CHANGE-TRIAGE 2026-12-10 merge by ts; failure was "none (new coverage)"; verdict: ADDED
        self.assertEqual([r["ts"] for r in reg.rows(self.root, SID, now=50)], [10, 20, 30, 40])
        self.put(row(60, "launch", "m3"), row(60, "launch", "m4"))
        # HOOK-CHANGE-TRIAGE 2026-12-10 within-file order kept on equal ts; failure was "none (new coverage)"; verdict: ADDED
        self.assertEqual([r["id"] for r in reg.rows(self.root, SID, now=70)][-2:], ["m3", "m4"])

    def test_split_merge_tie_launch_before_stop(self):
        self.put(row(10, "launch", "S1", owner="a1"), row(10, "stop", "S1"))
        # HOOK-CHANGE-TRIAGE 2026-12-10 tie: sub launch then main stop -> not live; failure was "none (new coverage)"; verdict: ADDED
        self.assertNotIn("S1", reg.main_live(self.root, SID, now=20))
        self.assertEqual([r["ev"] for r in reg.rows(self.root, SID, now=20)], ["launch", "stop"])
        self.put(row(30, "launch", "M1"), row(30, "stop", "M1", owner="a1"))
        # HOOK-CHANGE-TRIAGE 2026-12-10 tie: main launch and sub stop -> not live; failure was "none (new coverage)"; verdict: ADDED
        self.assertNotIn("M1", reg.main_live(self.root, SID, now=40))
        self.put(row(50, "launch", "X1"), row(50, "launch", "X2", owner="a1"))
        # HOOK-CHANGE-TRIAGE 2026-12-10 tie: equal launches, main first; failure was "none (new coverage)"; verdict: ADDED
        self.assertEqual([r["id"] for r in reg.rows(self.root, SID, now=60)][-2:], ["X1", "X2"])
        self.put(row(70, "launch", "F1"), row(70, "stop", "F1"), row(80, "stop", "F2"), row(80, "launch", "F2"))
        live = reg.main_live(self.root, SID, now=90)
        # HOOK-CHANGE-TRIAGE 2026-12-10 single-file equal-ts keeps file order; failure was "none (new coverage)"; verdict: ADDED
        self.assertNotIn("F1", live)
        self.assertIn("F2", live)

    def test_split_independent_caps(self):
        reg.CAP_BYTES = 5000
        self.fill(self.sub_p(), reg.CAP_BYTES)
        # HOOK-CHANGE-TRIAGE 2026-12-10 independent caps; failure was "none (new coverage)"; verdict: ADDED
        self.assertFalse(reg.append(self.root, SID, row(10, "launch", "s1", owner="a1")))
        self.assertTrue(reg.append(self.root, SID, row(11, "launch", "m1")))
        self.assertIn("m1", reg.main_live(self.root, SID, now=20))
        self.assertTrue(reg.append(self.root, SID, row(12, "stop", "s1", owner="a1")))
        self.fill(self.main_p(), reg.CAP_BYTES)
        os.unlink(self.sub_p())
        self.assertTrue(reg.append(self.root, SID, row(13, "launch", "s2", owner="a1")))

    def test_split_flood_keeps_main_rows(self):
        reg.CAP_BYTES = 20000
        self.put(row(10, "launch", "m1"))
        n, refused = 0, 0
        while refused < 3 and n < 1000:
            n += 1
            if not reg.append(self.root, SID, row(11, "launch", "s%d" % n, owner="a1", out="/x/" + "y" * 200)):
                refused += 1
        # HOOK-CHANGE-TRIAGE 2026-12-10 flood fills only the sub file; failure was "none (new coverage)"; verdict: ADDED
        self.assertEqual(refused, 3)
        self.assertGreaterEqual(os.path.getsize(self.sub_p()), reg.CAP_BYTES)
        self.assertLess(os.path.getsize(self.main_p()), 1024)
        self.assertIn("m1", reg.main_live(self.root, SID, now=20))
        self.assertIn("m1", [r["id"] for r in reg.rows(self.root, SID, now=20)])

    def test_split_read_window_per_file(self):
        reg.CAP_BYTES = 4000
        self.put(row(10, "launch", "m1"))
        with open(self.sub_p(), "wb") as f:
            f.write((b'{"v":1,"ts":11,"ev":"launch","kind":"agent","id":"old","owner":"a1"}\n') * 200)
            f.write(b'{"v":1,"ts":12,"ev":"launch","kind":"agent","id":"new","owner":"a1"}\n')
        ids = [r["id"] for r in reg.rows(self.root, SID, now=20)]
        # HOOK-CHANGE-TRIAGE 2026-12-10 read window per file; failure was "none (new coverage)"; verdict: ADDED
        self.assertIn("m1", ids)
        self.assertIn("new", ids)
        self.assertLess(ids.count("old"), 200)

    def test_split_sweep_both(self):
        d = reg.runs_dir(self.root)
        os.makedirs(d, exist_ok=True)
        old = 1_000_000.0
        for name, t in (("a.jsonl", old), ("a.sub.jsonl", old), ("b.jsonl", old + 9 * 86400), ("b.sub.jsonl", old + 9 * 86400)):
            p = os.path.join(d, name)
            open(p, "w").close()
            os.utime(p, (t, t))
        # HOOK-CHANGE-TRIAGE 2026-12-10 sweep covers both files; failure was "none (new coverage)"; verdict: ADDED
        self.assertEqual(reg.sweep(self.root, now=old + 10 * 86400), 2)
        self.assertEqual(sorted(os.listdir(d)), ["b.jsonl", "b.sub.jsonl"])
        os.unlink(self.main_p()) if os.path.exists(self.main_p()) else None
        self.put(row(10, "launch", "s1", owner="a1"))
        self.assertEqual([r["id"] for r in reg.rows(self.root, SID, now=20)], ["s1"])

    def test_split_adopt_across_files(self):
        sh = row(120, "launch", "sh1", owner="a1", kind="shell")
        base = [row(100, "launch", "a1"), row(110, "stop", "a1")]
        self.put(*base, sh)
        # HOOK-CHANGE-TRIAGE 2026-12-10 adopt across files; failure was "none (new coverage)"; verdict: ADDED
        self.assertIn("sh1", reg.main_live(self.root, SID, now=130))
        reg.ADOPT = False
        self.assertNotIn("sh1", reg.main_live(self.root, SID, now=130))
        reg.ADOPT = True
        self.put(row(125, "launch", "a1"))
        # HOOK-CHANGE-TRIAGE 2026-12-10 running owner not adopted; failure was "none (new coverage)"; verdict: ADDED
        self.assertNotIn("sh1", reg.main_live(self.root, SID, now=130))
        shutil.rmtree(reg.runs_dir(self.root))
        self.put(row(100, "launch", "a1"), row(110, "stop", "a1", owner="a1"), sh)
        # HOOK-CHANGE-TRIAGE 2026-12-10 owner stop in the sub file adopts; failure was "none (new coverage)"; verdict: ADDED
        self.assertTrue(self.has(self.sub_p(), '"ev":"stop"'))
        self.assertIn("sh1", reg.main_live(self.root, SID, now=130))

    def test_split_start_merge_across_files(self):
        self.put(row(10, "launch", "A9", via="start"))
        # HOOK-CHANGE-TRIAGE 2026-12-10 lone start row never live; failure was "none (new coverage)"; verdict: ADDED
        self.assertNotIn("A9", reg.main_live(self.root, SID, now=20))
        self.put(row(11, "launch", "A9", owner="a1", via="launch"))
        # HOOK-CHANGE-TRIAGE 2026-12-10 start row merges with sub launch row; failure was "none (new coverage)"; verdict: ADDED
        self.assertIn("A9", reg.live_rows(self.root, SID, "a1", now=20))
        self.assertNotIn("A9", reg.main_live(self.root, SID, now=20))
        shutil.rmtree(reg.runs_dir(self.root))
        self.put(row(10, "launch", "A9", via="start"), row(11, "launch", "A9", via="launch"))
        # HOOK-CHANGE-TRIAGE 2026-12-10 start row merges with main launch row; failure was "none (new coverage)"; verdict: ADDED
        self.assertIn("A9", reg.main_live(self.root, SID, now=20))

    def test_split_replay_lift_both_files(self):
        reg.CAP_BYTES = 1 << 30
        big = 2 * 1024 * 1024 + 10
        self.fill(self.main_p(), big)
        self.fill(self.sub_p(), big)
        # HOOK-CHANGE-TRIAGE 2026-12-10 lifted cap writes both files; failure was "none (new coverage)"; verdict: ADDED
        self.assertTrue(reg.append(self.root, SID, row(10, "launch", "m1")))
        self.assertTrue(reg.append(self.root, SID, row(11, "launch", "s1", owner="a1")))
        reg.CAP_BYTES = 2 * 1024 * 1024
        self.assertFalse(reg.append(self.root, SID, row(12, "launch", "s2", owner="a1")))
        self.assertEqual(2 * 1024 * 1024, 2097152)


if __name__ == "__main__":
    unittest.main()
