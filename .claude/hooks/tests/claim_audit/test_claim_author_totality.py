#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Totality sweep of every parser and file reader the S3 author hold adds (round 0 rule: huge integers, non-UTF-8, empty,
over-long, unlistable, unhashable and mistyped fields; every scan bounded by count and wall time): `parse_author_return`,
`_last_fenced_block`, `RepoFs` (confinement and budget), `author_decision` over forged ledgers and hostile views, the fold rules
of the hold rows, `finding_ids`. Each returns its value or takes a deliberate fail-open branch; none raises into the hook, and
no sequence of stops exceeds C8_author_hold_ceiling held stops.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_author_totality.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_author_totality.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_author as A  # noqa: E402
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
from test_claim_author_decision import FILES, OWNER, SESSION, T0, Led, dall, ret  # noqa: E402

HUGE = [10 ** 400, -10 ** 400, 2 ** 63, 1e308, float("inf"), float("nan"), True, None, "", "x" * 100000, [1], {"a": 1}, [[[]]],
        "\x00\ud800", ["x"] * 1000, {"k": {"k": {"k": 1}}}, 5, -1, 0.5]
ALLOWED = {"none", "flag_off", "fail_open", "allow", "wait", "block", "handed"}


def timed(fn, limit=15.0):
    t = time.monotonic()
    out = fn()
    assert time.monotonic() - t < limit, f"{fn} took {time.monotonic() - t:.1f}s"
    return out


class TestParser(unittest.TestCase):
    def check(self, text):
        r, e = A.parse_author_return(text)
        self.assertTrue((r is None) != (e is None), (r, e))
        if r is not None:
            self.assertTrue(all(isinstance(c, str) for c in r["claims"]))
            self.assertLessEqual(len(r["claims"]), A.ITEMS_MAX)
            self.assertIn(r["status"]["state"], A.STATES)
            for d in r["dispositions"]:
                self.assertIn(d["action"], A.ACTIONS)
                self.assertTrue(all(isinstance(d[k], str) for k in ("claim_id", "finding_id", "ref")))
        else:
            self.assertEqual(e, "author-grammar")
        return r, e

    def test_hostile_values_at_every_field(self):
        base = {"claims": ["c1"], "claim-dispositions": [{"claim_id": "c1", "finding_id": "f1.1.1", "action": "corrected", "ref": "a"}],
                "status": {"state": "done", "artifact": "a"}}
        for bad in HUGE:
            for path in (("claims",), ("claim-dispositions",), ("status",), ("claims", 0), ("claim-dispositions", 0), ("status", "state"),
                         ("status", "artifact"), ("claim-dispositions", 0, "claim_id"), ("claim-dispositions", 0, "finding_id"),
                         ("claim-dispositions", 0, "action"), ("claim-dispositions", 0, "ref")):
                doc = json.loads(json.dumps(base))
                cur = doc
                for k in path[:-1]:
                    cur = cur[k]
                cur[path[-1]] = bad if not isinstance(bad, float) or bad == bad and abs(bad) != float("inf") else None
                try:
                    text = "```json\n" + json.dumps(doc) + "\n```"
                except (ValueError, OverflowError):
                    continue
                self.check(text)

    def test_json_edge_texts(self):
        for body in ("1" * 10000, "[" * 200000, "{" * 200000, '{"claims": ' + "9" * 5000 + "}", "NaN", "-Infinity", '{"claims":[NaN]}',
                     '{"a":1}' * 10000, "﻿{}", '{"claims":[],"claim-dispositions":[],"status":{"state":"done"}}\x00'):
            self.check("```json\n" + body + "\n```")
        for text in ("", "\n" * 100000, "```" * 100000, "```\n" * 50000, "`" * 3_000_000, "x" * 5_000_000, "```json\n" + "x" * 2_000_000 + "\n```",
                     "\x00\xff", "```\n```\n```\n", "```json\n{}"):
            timed(lambda t=text: self.check(t))
        for bad in (None, 5, b"```", ["x"], {}, 1.5):
            self.assertEqual(A.parse_author_return(bad), (None, "author-grammar"))

    def test_non_utf8_report_decoded_with_replacement_is_a_grammar_error_or_a_return(self):
        raw = b"\xff\xfe\n```json\n{\"claims\": [\"c\xe9\"], \"claim-dispositions\": [], \"status\": {\"state\": \"done\", \"artifact\": \"a\"}}\n```\n"
        r, e = self.check(raw.decode("utf-8", errors="replace"))
        self.assertIsNone(e)
        self.assertEqual(r["claims"], ["c�"])

    def test_a_return_after_a_huge_report_is_found_and_the_scan_cost_follows_the_fence_lines(self):
        good = "```json\n" + json.dumps({"claims": ["c1"], "claim-dispositions": [], "status": {"state": "done", "artifact": "a"}}) + "\n```\n"
        pad = "line\n" * 1_000_000                                          # 5 MB of lines before the return
        r, e = timed(lambda: A.parse_author_return(pad + good))
        self.assertIsNone(e)
        many = "```\nx\n```\n" * 30000 + good                              # a return after more fence lines than a line window held
        r, e = timed(lambda: A.parse_author_return(many))
        self.assertIsNone(e)
        for worst in ("```\n" * (A.REPORT_SCAN_CHARS // 4), "``` x\n" * (A.REPORT_SCAN_CHARS // 6), "a\n```\n" * (A.REPORT_SCAN_CHARS // 6),
                      "`" * A.REPORT_SCAN_CHARS):
            timed(lambda t=worst: self.check(t))
        self.assertLessEqual(A.REPORT_SCAN_CHARS, 8_000_000)

    def test_random_blobs_never_raise(self):
        rng = random.Random(5)
        alphabet = ['```', '`', '{', '}', '[', ']', '"', ':', ',', 'claims', 'claim-dispositions', 'status', 'state', 'done', 'waiting', '\n', ' ',
                    '1', 'null', 'true', '\\', 'artifact', 'ref', 'finding_id', 'corrected', 'json']
        for _ in range(4000):
            self.check("".join(rng.choice(alphabet) for _ in range(rng.randint(0, 80))))
        for _ in range(300):
            doc = {"claims": [rng.choice(HUGE[:12]) if rng.random() < .3 else "c1" for _ in range(rng.randint(0, 3))],
                   "claim-dispositions": [rng.choice([{"claim_id": "c1", "finding_id": "f", "action": rng.choice(["corrected", "x", 3])}, None, 5, []])],
                   "status": rng.choice([{"state": rng.choice(["done", "waiting", 5]), "artifact": rng.choice(["a", None, 5])}, [], None])}
            try:
                self.check("```json\n" + json.dumps(doc) + "\n```")
            except (ValueError, OverflowError):
                pass

    def test_the_module_uses_no_regular_expression(self):
        with open(A.__file__, encoding="utf-8") as f:
            src = f.read()
        self.assertNotIn("import re\n", src)
        self.assertNotIn("re.compile", src)


class TestRepoFs(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = os.path.realpath(self._td.name)
        with open(os.path.join(self.root, "a.txt"), "w", encoding="utf-8") as f:
            f.write("x")

    def test_confinement_and_hostile_paths(self):
        fs = A.RepoFs(self.root)
        self.assertTrue(fs.exists("a.txt"))
        self.assertTrue(fs.exists(os.path.join(self.root, "a.txt")))              # an absolute path inside is inside
        for bad in ("", "..", "../x", "/etc/passwd", "a\x00b", "x" * 5000, "a.txt/../../etc", None, 5, ["a"], {"a": 1}, b"a.txt"):
            self.assertFalse(fs.exists(bad), repr(bad)[:30])
            self.assertFalse(fs.newer_than(bad, 0), repr(bad)[:30])
        os.symlink("/etc", os.path.join(self.root, "out"))
        os.symlink("missing", os.path.join(self.root, "dangling"))
        os.symlink("loop", os.path.join(self.root, "loop"))
        for bad in ("out", "out/passwd", "dangling", "loop", "loop/x"):
            self.assertFalse(fs.exists(bad), bad)
        for bad_root in (None, 5, "", "/nonexistent-root", ["x"]):
            self.assertFalse(A.RepoFs(bad_root).exists("a.txt"), repr(bad_root))

    def test_newer_than_needs_a_finite_time(self):
        fs = A.RepoFs(self.root)
        m = os.stat(os.path.join(self.root, "a.txt")).st_mtime
        self.assertTrue(fs.newer_than("a.txt", m - 10))
        self.assertFalse(fs.newer_than("a.txt", m))
        for bad in (float("nan"), float("inf"), -float("inf"), None, "x", [1], 10 ** 400):
            self.assertFalse(fs.newer_than("a.txt", bad), repr(bad)[:30])

    def test_an_unlistable_directory_and_an_unreadable_parent_are_not_artifacts_and_not_errors(self):
        d = os.path.join(self.root, "locked")
        os.mkdir(d)
        with open(os.path.join(d, "f"), "w", encoding="utf-8") as f:
            f.write("x")
        os.chmod(d, 0)
        try:
            fs = A.RepoFs(self.root)
            if os.access(d, os.R_OK | os.X_OK):
                self.skipTest("the test runs with rights that ignore a mode 0 directory")
            self.assertFalse(fs.exists("locked/f"))
            self.assertTrue(fs.exists("locked"))                                   # the directory itself can be stat-ed
        finally:
            os.chmod(d, 0o700)

    def test_each_object_has_its_own_budget_and_the_default_clock_is_the_module_clock(self):
        now = [0.0]
        old = A._monotonic
        A._monotonic = lambda: now[0]
        try:
            first = A.RepoFs(self.root)
            self.assertTrue(first.exists("a.txt"))
            now[0] = 2.5                                                   # past the budget of `first`
            with self.assertRaises(A.Budget):
                first.exists("a.txt")
            second = A.RepoFs(self.root)                                   # a new decision: a new budget from its own start
            self.assertTrue(second.exists("a.txt"))
            self.assertTrue(second.newer_than("a.txt", 0))
            now[0] = 4.5
            self.assertTrue(second.exists("a.txt"))                        # exactly at the limit is inside it
            now[0] = 4.6
            with self.assertRaises(A.Budget):
                second.newer_than("a.txt", 0)
        finally:
            A._monotonic = old

    def test_the_wall_budget_raises_budget_and_the_decision_fails_open(self):
        ticks = iter([0.0, 0.5, 1.0, 10.0, 11.0, 12.0])
        fs = A.RepoFs(self.root, wall_s=2.0, clock=lambda: next(ticks))
        self.assertTrue(fs.exists("a.txt"))
        self.assertTrue(fs.exists("a.txt"))
        with self.assertRaises(A.Budget):
            fs.exists("a.txt")


def forged_rows():
    rows = list(Led().fail("c1").registered("c2").pending("c3", at=T0 + 50).rows)
    seq = len(rows)
    for kind, fields in (("hold_opened_author", ("owner", "claims")), ("hold_block", ("n", "kind", "claims")),
                         ("closed_disposition", ("dispositions", "state")), ("handed_to_main", ("cause", "claims")),
                         ("child_launched", ("tool", "child_type"))):
        for field in fields:
            for bad in HUGE:
                seq += 1
                rows.append({"v": 2, "seq": seq, "at": T0 + 60, "kind": kind, "claim_id": None, "owner": OWNER, "data": {field: bad}})
    for bad in HUGE:
        seq += 1
        for kind in ("hold_block", "closed_disposition", "handed_to_main", "hold_opened_author", "child_launched"):
            rows.append({"v": 2, "seq": seq, "at": bad, "kind": kind, "claim_id": bad, "owner": bad, "data": bad})
    return rows


class TestDecisionTotality(unittest.TestCase):
    def view(self, report="x", **kw):
        v = {"agent_type": "debug", "agent_id": "a1", "session_id": SESSION, "report": report, "fs": FILES, "background": False,
             "waited": False, "reconcile_now": True, "root": "/x", "subagents_dir": None}
        v.update(kw)
        return v

    def run_decision(self, view, rows, now):
        out = A.author_decision(view, rows, F.fold(rows, now), now)
        self.assertIsInstance(out, tuple)
        res, specs = out
        self.assertIn(res["decision"], ALLOWED)
        self.assertIsInstance(specs, list)
        for s in specs:
            self.assertEqual(len(s), 5)
            json.dumps(s[3])
            self.assertTrue(s[0] in S.schema()["events"], s[0])
        return res, specs

    def test_forged_hold_rows_never_raise_and_never_end_or_extend_the_hold(self):
        rows = forged_rows()
        now = T0 + 5000
        f = F.fold(rows, now)
        self.assertIsInstance(f.problems, list)
        for report in (ret(), "", ret(claims=("c1", "c2", "c3")), ret(state="waiting", artifact=""), ret(claims=())):
            for waited in (False, True):
                self.run_decision(self.view(report, waited=waited), rows, now)
        self.assertIsInstance(f.hold_state(OWNER), (dict, type(None)))
        h = f.hold_state(OWNER)
        self.assertTrue(h is None or h["blocks"] <= len([r for r in rows if r.get("kind") == "hold_block"]))

    def test_hostile_views(self):
        led = Led().fail("c1")
        now = T0 + 600
        for bad in HUGE:
            for key in ("agent_type", "agent_id", "session_id", "report", "background", "waited", "fs", "reconcile_now", "root", "subagents_dir"):
                try:
                    self.run_decision(self.view(**{"report": "x", key: bad}), led.rows, now)
                except (TypeError, AttributeError, ValueError) as e:      # only `fs` may be a hostile object: its methods are the caller's
                    self.assertEqual(key, "fs", (key, repr(bad)[:30], e))
        for view in (None, 5, [], "x", {}):
            res, specs = A.author_decision(view, led.rows, F.fold(led.rows, now), now)
            self.assertEqual((res["decision"], specs), ("none", []))

    def test_hostile_clocks_and_ledgers(self):
        led = Led().fail("c1")
        for now in (float("nan"), float("inf"), -float("inf"), None, "x", [1], 10 ** 400):
            res, specs = A.author_decision(self.view(ret()), led.rows, F.fold(led.rows, T0 + 10), now)
            self.assertEqual((res["decision"], specs), ("none", []), repr(now)[:20])
        for now in (-1e12, 0, 1e12, 1e18):
            self.run_decision(self.view(ret()), led.rows, now)
        self.run_decision(self.view(ret()), [], T0)
        for rows in ([None], [5], ["x"], [{}], [{"kind": 5}], [{"kind": "hold_block", "data": None}]):
            self.run_decision(self.view(ret()), rows, T0)

    def test_no_sequence_of_stops_exceeds_the_ceiling_nor_blocks_after_the_release(self):
        c1 = S.const("C8_author_hold_ceiling")      # CA-3 (G20): the safety ceiling counts every block, free ones too
        rng = random.Random(11)
        reports = [ret(), "", ret(claims=()), ret(claims=("c9",)), ret(state="waiting", artifact=""), ret(artifact="nope"), "```json\n{\"x\":1}\n```"]
        for trial in range(200):
            led = Led().fail("c1", sev=rng.choice([1, 2, 3])).registered("c2", at=T0 + 20)
            if rng.random() < .5:
                led.unresolved("c3", at=T0 + 40)
            now, counted, released = T0 + 700, 0, False
            for _ in range(12):
                now += rng.choice([1, 2, 30])
                report = rng.choice(reports)
                res, specs = self.run_decision(self.view(report, waited=rng.random() < .3), led.rows, now)
                led.rows = L.pseudo_rows(led.rows, specs, now)
                if res["decision"] == "block":
                    self.assertFalse(released, trial)
                    counted += 1
                    self.assertLessEqual(counted, c1, trial)
                if res["decision"] == "handed":
                    self.assertEqual(counted, c1)
                    released = True
                if released:
                    self.assertNotEqual(res["decision"], "block", trial)
            self.assertTrue(F.fold(led.rows, now).hold_state(OWNER)["stops"] <= c1)

    def test_the_decision_is_deterministic_and_does_not_mutate_its_rows(self):
        led = Led().fail("c1").registered("c2", at=T0 + 20)
        before = json.dumps(led.rows, sort_keys=True)
        a = A.author_decision(self.view(ret()), led.rows, F.fold(led.rows, T0 + 700), T0 + 700)
        b = A.author_decision(self.view(ret()), led.rows, F.fold(led.rows, T0 + 700), T0 + 700)
        self.assertEqual(a, b)
        self.assertEqual(json.dumps(led.rows, sort_keys=True), before)

    def test_a_disposition_storm_is_bounded(self):
        led = Led().fail("c1")
        ids = F.fold(led.rows, T0 + 600).finding_ids("c1")[1]
        storm = [{"claim_id": "c1", "finding_id": ids[0], "action": "corrected", "ref": "fix.py"}] * A.ITEMS_MAX
        res, _specs = timed(lambda: A.author_decision(self.view(ret(disp=storm)), led.rows, F.fold(led.rows, T0 + 600), T0 + 600))
        self.assertEqual(res["decision"], "block")
        over = [dict(storm[0])] * (A.ITEMS_MAX + 1)
        res, _specs = A.author_decision(self.view(ret(disp=over)), led.rows, F.fold(led.rows, T0 + 600), T0 + 600)
        self.assertEqual(res["kind"], "author-grammar")


class TestFoldTotality(unittest.TestCase):
    def test_finding_ids_and_hold_accessors_over_forged_rows(self):
        f = F.fold(forged_rows(), T0 + 5000)
        for cid in ("c1", "c2", "c3", None, 5, ["c1"], {}, "nope", "x" * 10000):
            allf, openf = f.finding_ids(cid)
            self.assertIsInstance(allf, list)
            self.assertTrue(set(openf) <= set(allf))
        for owner in (OWNER, None, 5, ["x"], {}, "", "main"):
            h = f.hold_state(owner)
            self.assertTrue(h is None or set(h) == {"opened", "stops", "blocks", "live", "row"})
            self.assertIsInstance(f.owner_hold_live(owner), bool)

    def test_hostile_dispositions_never_close_a_claim_that_is_not_the_owners_failed_grade_2_or_1(self):
        led = Led().fail("c1", sev=3).passed("c2", at=T0 + 30).fail("c9", at=T0 + 40, owner="s1:a2")
        for bad in HUGE:
            led2 = Led()
            led2.rows = list(led.rows)
            led2.add("closed_disposition", None, T0 + 100, dispositions=[{"claim_id": "c1", "action": "corrected"}, {"claim_id": "c2", "action": "acknowledged"},
                                                                         {"claim_id": "c9", "action": "corrected"}, bad], state="done")
            f = F.fold(led2.rows, T0 + 110)
            self.assertEqual((f.claims["c1"].state, f.claims["c2"].state, f.claims["c9"].state), ("FAIL", "PASS", "FAIL"))


if __name__ == "__main__":
    unittest.main()
