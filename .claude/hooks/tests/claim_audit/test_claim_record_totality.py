#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Totality sweep of every parser and file reader the S2 recorder adds (round 0 rule: huge integers, non-UTF-8, empty, over-long,
unhashable and mistyped fields): `parse_reviewer_report`, `parse_reviewer_header`, `transcript_facts`, `transcript_report`,
`_safe_io.read_head`, `record_decision`, `write_due_rows`, `due_t2`, `reconcile` over forged ledger rows. Each either returns its
value or takes a deliberate fail-open branch; none raises into the hook.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_record_totality.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_record_totality.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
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
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_record as REC  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402
import _safe_io as IO  # noqa: E402
from test_claim_record_decision import Led, NOW, T0, section, view  # noqa: E402

HUGE = [10 ** 400, -10 ** 400, 2 ** 63, 1e308, float("inf"), float("nan"), True, None, "", "x" * 100000, [1], {"a": 1}, [[[]]],
        "\x00\ud800", b"x".decode("latin-1") * 3]


def forged_rows():
    """Valid-shaped rows with every data field replaced by a hostile value, one field at a time."""
    base = Led().pending("c1", "c2")
    rows = list(base.rows)
    seq = len(rows)
    for kind in ("verdict", "unmatched", "hook_gap", "reviewer_launched", "no_seat", "orphaned", "round_complete", "reconciled",
                 "closed_quorum", "late_quorum", "dispatched", "declared", "amended"):
        fields = ("round", "revision", "seat", "verdict", "prompt_ok", "kind", "what", "cause", "outcome", "agent_id", "text", "finding", "reason",
                  "model")
        # every data key the schema lists for the kind as well (R2-B-2: `launcher` of `reviewer_launched` was in no list)
        for field in dict.fromkeys(fields + tuple(S.schema()["event_data"].get(kind, ()))):
            for bad in HUGE:
                seq += 1
                rows.append({"v": 2, "seq": seq, "at": T0 + 50, "kind": kind, "claim_id": "c1", "owner": "s1:main",
                             "data": {field: bad}})
    for bad in HUGE:                                 # hostile row-level fields
        seq += 1
        rows.append({"v": 2, "seq": seq, "at": bad, "kind": "verdict", "claim_id": bad, "owner": bad, "data": bad})
    return rows


class TestParsers(unittest.TestCase):
    def test_header_digits_are_bounded(self):
        for n in ("9" * 10, "9" * 400, "0" * 400, "00001", "-1", "1.5", "１２"):
            p = f"claim_ids: c1\nround: {n}\n\n--- claim c1 revision {n} ---\nx"
            out = R.parse_reviewer_header(p)
            self.assertTrue(out is None or all(isinstance(x, int) for x in (out[1], *out[2].values())), (n, out))
        self.assertIsNone(R.parse_reviewer_header(5))      # not a string: no header (never a TypeError)

    def test_report_sweep(self):
        for text in HUGE + ["\n" * 100000, "### Claim ID: c1\n" * 5000, ("### Claim ID: c1\n### Verdict\nCONFIRM\n" * 40),
                            "###" * 100000, "### Claim ID: " + "c" * 100000, "### Claim ID: c1\n### Finding\n" + "scope: core\n" * 50000]:
            out = R.parse_reviewer_report(text)
            self.assertIsInstance(out, list)
            for cid, verdict, finding, ok, reason in out:
                self.assertIsInstance(cid, str)
                self.assertLessEqual(len(cid), 120)
                self.assertIn(verdict, (None, "CONFIRM", "REFUTE", "INSUFFICIENT"))
                self.assertEqual(ok, verdict is not None)
                self.assertTrue(finding is None or set(finding) == {"scope", "impact", "cost", "detail"})

    def test_verdict_data_clips_long_reasons_and_details(self):
        led = Led().pending()
        rep = "### Claim ID: c1\n### Verdict\nREFUTE\n### Reasoning\n" + "r" * 100000 + \
              "\n### Finding\nscope: core\nimpact: part\ncost: M\ndetail: " + "d" * 100000 + "\n"
        _r, specs = REC.record_decision(view(led, rep), led.rows, led.fold(), NOW, None)
        d = [s for s in specs if s[0] == "verdict"][0][3]
        self.assertLessEqual(len(d["reason"]), REC.REASON_MAX_CHARS)
        self.assertLessEqual(len(d["finding"]["detail"]), 400)


class TestReaders(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.dir = self._td.name

    def write(self, name, raw):
        p = os.path.join(self.dir, name)
        with open(p, "wb") as f:
            f.write(raw)
        return p

    def test_read_head_is_bounded_regular_only_and_total(self):
        p = self.write("big", b"a" * 5000 + b"\n" + b"b" * 5000)
        raw, cut = IO.read_head(p, 100)
        self.assertEqual((len(raw), cut), (100, True))
        self.assertEqual(IO.read_head(p, 10 ** 9)[1], False)
        self.assertEqual(IO.read_head(self.write("empty", b""), 100), (b"", False))
        for bad in (os.path.join(self.dir, "missing"), self.dir, os.path.join(self.dir, "fifo")):
            if bad.endswith("fifo"):
                os.mkfifo(bad)
            with self.assertRaises(OSError):
                IO.read_head(bad, 100)
        # hostile limits: a limit that is no positive size reads nothing and says it was cut; an absurd one reads the whole file;
        # a value that is no integer is a TypeError (the callers pass constants), never anything else (R4-B-4)
        self.assertEqual(IO.read_head(p, 0), (b"", True))
        self.assertEqual(IO.read_head(p, -1), (b"", True))
        self.assertEqual(IO.read_head(p, 2 ** 70), (b"a" * 5000 + b"\n" + b"b" * 5000, False))
        for bad in (None, "5"):
            with self.assertRaises(TypeError):
                IO.read_head(p, bad)

    def test_transcript_readers_over_hostile_files(self):
        blobs = {"empty": b"", "nul": b"\x00" * 10000, "bin": bytes(range(256)) * 400, "nonutf": b"\xff\xfe\xfd\n" * 5000,
                 "deep": b"[" * 400000 + b"\n", "longline": b'{"type":"user","message":{"content":"' + b"x" * 3000000 + b'"}}\n',
                 "hugeint": b'{"type":"user","message":{"content":' + b"9" * 5000 + b"}}\n",
                 "nested": b'{"type":"user","message":{"content":[[[[[{"type":"text"}]]]]]}}\n',
                 "types": b'{"type":"user","message":5}\n{"type":"user","message":{"content":{"a":1}}}\n[1]\nnull\n"x"\n'}
        for name, raw in blobs.items():
            p = self.write(name + ".jsonl", raw)
            first, model = REC.transcript_facts(p)
            self.assertTrue(first is None or isinstance(first, str), name)
            self.assertTrue(model is None or isinstance(model, str), name)
            self.assertIsNone(REC.transcript_report(p), name)          # none of these holds a SubagentHandback; none raises (R4-B-4:
            #                                                            only a non-regular or oversize file is an OSError, below)

    def test_transcript_report_refuses_oversize_and_irregular_files(self):
        p = self.write("o.jsonl", b"x" * 10)
        old = REC.TRANSCRIPT_MAX_BYTES
        try:
            REC.TRANSCRIPT_MAX_BYTES = 5
            with self.assertRaises(OSError):
                REC.transcript_report(p)
        finally:
            REC.TRANSCRIPT_MAX_BYTES = old
        os.mkfifo(os.path.join(self.dir, "f.jsonl"))
        with self.assertRaises(OSError):
            REC.transcript_report(os.path.join(self.dir, "f.jsonl"))

    def test_reconcile_over_a_directory_of_many_and_hostile_files(self):
        led = Led().pending()
        led.add("reviewer_launched", "c1", at=T0 + 11, round=1, revision=1, launcher="x", vote=True)
        for i in range(L.SUBAGENT_FILES_MAX + 300):
            self.write(f"agent-{i:05d}.jsonl", b"\xff\x00 not json\n")
        os.mkfifo(os.path.join(self.dir, "agent-zzfifo.jsonl"))
        os.mkdir(os.path.join(self.dir, "agent-zzdir.jsonl"))
        os.symlink(os.path.join(self.dir, "missing"), os.path.join(self.dir, "agent-zzlink.jsonl"))
        t = time.time()
        now = NOW + 500
        specs = L.reconcile(None, "s1", led.fold(now), now, led.rows, self.dir)
        self.assertLess(time.time() - t, 20)
        self.assertEqual(specs, [])           # a scan that hit the cap is incomplete: it never writes the final none_found (R1-A-5)
        for name in sorted(os.listdir(self.dir))[:-10]:
            if name.startswith("agent-0"):
                os.unlink(os.path.join(self.dir, name))
        os.utime(self.dir)
        old_cap, L.SUBAGENT_FILES_MAX = L.SUBAGENT_FILES_MAX, 10 ** 6
        try:
            specs = L.reconcile(None, "s1", led.fold(now), now, led.rows, self.dir)
        finally:
            L.SUBAGENT_FILES_MAX = old_cap
        self.assertEqual(specs, [])           # a FIFO, a directory and a dangling link cannot be read: not scanned, so not final (R2-A-1)
        os.unlink(os.path.join(self.dir, "agent-zzfifo.jsonl"))
        os.rmdir(os.path.join(self.dir, "agent-zzdir.jsonl"))
        os.unlink(os.path.join(self.dir, "agent-zzlink.jsonl"))
        old_cap, L.SUBAGENT_FILES_MAX = L.SUBAGENT_FILES_MAX, 10 ** 6
        try:
            specs = L.reconcile(None, "s1", led.fold(now), now, led.rows, self.dir)
        finally:
            L.SUBAGENT_FILES_MAX = old_cap
        self.assertEqual([s[0] for s in specs], ["reconciled"])      # scanned in full (all junk files)


class TestLedgerShapes(unittest.TestCase):
    def test_record_decision_and_lazy_writers_over_forged_rows(self):
        rows = forged_rows()
        now = NOW + 5000
        fold = F.fold(rows, now)
        self.assertIsInstance(fold.problems, list)
        led = Led().pending("c1", "c2")
        for v in (view(led, section("c1") + section("c2", "REFUTE"), ids=("c1", "c2")), view(led, section("c9")),
                  view(led, "no sections"), view(led, section(), prompt=None)):
            r, specs = REC.record_decision(v, rows, fold, now, None)
            self.assertIn(r["decision"], ("none", "record", "fail_open", "flag_off"))
            self.assertIsInstance(specs, list)
            for spec in specs:
                self.assertEqual(len(spec), 5)
                json.dumps(spec[3])                                   # every written data object is JSON
        self.assertIsInstance(L.write_due_rows(fold, now, rows), list)
        self.assertIsInstance(L.due_t2(fold), list)
        self.assertIsInstance(REC.round_complete_rows(fold, rows), list)
        self.assertIsInstance(L.pseudo_rows(rows, [("verdict", "c1", "o", {"a": 1}, None)], now), list)
        with tempfile.TemporaryDirectory() as d:
            self.assertIsInstance(L.reconcile(None, "s1", fold, now, rows, d), list)

    def test_a_forged_finding_reason_or_model_in_a_verdict_row_never_reaches_the_dossier(self):
        """R1-B-4: a verdict row (valid chain, hand-forged) whose `finding` is no object, `reason` no string or `model` no string
        used to raise TypeError in the dossier (`{**finding}`) on every later reviewer stop; the fold now drops it."""
        for bad in HUGE + [1.5, 7, ["x"], [], {"detail": 1}, {"scope": ["core"]}]:
            led = Led().pending()
            led.add("verdict", "c1", round=1, revision=1, seat="f1", verdict="REFUTE", prompt_ok=True, finding=bad, reason=bad, model=bad)
            r, specs = REC.record_decision(view(led, section("c1")), led.rows, led.fold(), NOW, None)
            self.assertEqual((r["decision"], [s[0] for s in specs]), ("record", ["verdict"]), repr(bad)[:40])
            f = led.fold()
            if not isinstance(bad, dict):
                self.assertNotIn((1, "f1"), f.claims["c1"].findings, repr(bad)[:40])
            if not isinstance(bad, str):
                self.assertNotIn((1, "f1"), f.claims["c1"].reasons, repr(bad)[:40])
            self.assertIsInstance(f.dossier("c1"), dict)

    def test_a_forged_launcher_never_breaks_the_dossier_or_the_recorder(self):
        """R2-B-2: a `reviewer_launched` row (valid chain, hand-forged) whose `launcher` is a list, an object or a number was kept
        as it is by the fold and `set()` of it raised TypeError in `dossier` on every later stop of every reviewer."""
        for bad in [["x"], {"a": 1}, [[]], 7, 1.5, True, None, "", [], {}]:
            led = Led().pending()
            led.add("reviewer_launched", "c1", at=T0 + 11, round=1, revision=1, launcher=bad, vote=True)
            led.add("reviewer_launched", "c1", at=T0 + 12, round=1, revision=1, launcher="x", vote=True)
            f = led.fold()
            seats = f.dossier("c1")["revisions"][-1]["rounds"][0]
            self.assertEqual(seats["launchers"], ["unknown", "x"], repr(bad))
            self.assertTrue(all(isinstance(x, str) for x in seats["launchers"]), repr(bad))
            r, specs = REC.record_decision(view(led, section("c1")), led.rows, f, NOW, None)
            self.assertEqual((r["decision"], [s[0] for s in specs]), ("record", ["verdict"]), repr(bad))
        led = Led().pending()
        led.add("reviewer_launched", "c1", at=T0 + 11, round=1, revision=1, launcher=["x"], vote=True)
        led.add("verdict", "c1", round=1, revision=1, seat="a0", verdict="CONFIRM", prompt_ok=True)
        r, specs = REC.record_decision(view(led, section("c1"), agent="a1"), led.rows, led.fold(), NOW, None)
        self.assertEqual(r["decision"], "record")       # the credit of a verdict reads the dossier (`prompt_credit`): it must not raise

    def test_forged_rows_never_stop_a_real_verdict_from_being_recorded(self):
        led = Led().pending()
        led.rows += [{"v": 2, "seq": 10 + i, "at": T0 + 20, "kind": "verdict", "claim_id": "c1", "owner": "o",
                      "data": {"round": b, "revision": b, "seat": b, "verdict": b, "prompt_ok": b}}
                     for i, b in enumerate(HUGE)]
        r, specs = REC.record_decision(view(led, section()), led.rows, led.fold(), NOW, None)
        self.assertEqual(r["decision"], "record")
        self.assertEqual([s[0] for s in specs if s[0] == "verdict"], ["verdict"])


if __name__ == "__main__":
    unittest.main()
