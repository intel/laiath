#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Baseline round 4, fix pass B1, slice S2 rows (R4-A-1 to R4-A-8, R4-B-1 to R4-B-5): one test per row, each of which fails with
its fix reverted (`revert-proof.py`, evidence of the pass).

  R4-A-1 `rounds_to_close` counter        R4-A-5 fence-aware report sections
  R4-A-2 kill switch before `build_view`   R4-A-6 reconcile budget includes the listing
  R4-A-3 `_handback.scan` of a big file    R4-A-7 first-parse gate per model
  R4-A-4 late valid section is found       R4-A-8 `unmatched_rate` counted per seat
  R4-B-1 limit values pinned by value      R4-B-3 a CONFIRM carries no finding
  R4-B-2 parser leniency pinned            R4-B-5 reconcile path against the stop path

Run with:
    python3 -I -B .claude/hooks/tests/claim_audit/test_claim_b1_s2_fixes.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_b1_s2_fixes.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
import random
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_record as REC  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402
import _handback  # noqa: E402
import _safe_io as IO  # noqa: E402
import test_claim_record_decision as TD  # noqa: E402

sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
import claim_funnel as CF  # noqa: E402

MIB = 1024 * 1024
HOOK = os.path.join(HOOKS_DIR, "claim-verdict-recorder.py")


def sec(cid, verdict="CONFIRM", reason="because store.py:12 says so"):
    return TD.section(cid, verdict, reason)


class FunnelCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))

    def declared(self, s="s1", owner="s1:a"):
        cid = L.append(self.root, s, "declared", owner=owner, data={"claim_kind": "other"}, at=1)["claim_id"]
        L.append(self.root, s, "dispatched", cid, owner, {"round": 1}, at=2)
        return cid


class TestA1RoundsToClose(FunnelCase):
    def test_closed_quorum_rows_are_counted_and_split_by_the_round_they_closed(self):
        a = self.declared()
        for rnd, at in ((1, 5), (1, 6), (2, 7), (True, 8), (0, 9), ("2", 10), (None, 11)):
            L.append(self.root, "s1", "closed_quorum", a, "s1:a", {"round": rnd, "revision": 1, "outcome": "confirm"}, at=at)
        c = CF.compute(self.root, now=100000)["s2_counters"]
        self.assertEqual(c["closed_quorum"], 7)                              # every row of the kind
        self.assertEqual(c["rounds_to_close"], {"1": 2, "2": 1})            # a bool, 0, a string and a missing round close no round
        empty = CF.compute(self.root, only_session="none", now=1)["s2_counters"]
        self.assertEqual((empty["closed_quorum"], empty["rounds_to_close"]), (0, {}))


class TestA2KillSwitchBeforeView(unittest.TestCase):
    """The hook with the S2 switch on never reads the transcript (it is hostile input and the decision is `flag_off`)."""

    def run_main(self, env, payload):
        spec = importlib.util.spec_from_file_location("claim_verdict_recorder_under_test", HOOK)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        calls = []
        real = mod.build_view

        def spy(p, root):
            calls.append(root)
            return real(p, root)

        class _In:
            buffer = io.BytesIO(json.dumps(payload).encode())

        with mock.patch.object(mod, "build_view", spy), mock.patch.object(sys, "stdin", _In), \
                mock.patch.dict(os.environ, env, clear=False):
            mod.main()
        return calls

    def test_the_switch_on_scans_nothing_and_off_scans_the_transcript(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".laiath"))
            payload = {"session_id": "s1", "agent_type": "claim-reviewer", "agent_id": "a1", "cwd": root,
                       "agent_transcript_path": os.path.join(root, "agent-a1.jsonl"), "last_assistant_message": "x"}
            base = {"CLAUDE_PROJECT_DIR": root, "LAIATH_HOOK_ERROR_LOG": os.path.join(root, "hook-errors.jsonl")}
            on = dict(base, CLAIM_GATE_BYPASS=f"S2:{int(time.time()) + 600}")
            self.assertEqual(self.run_main(on, payload), [])                 # flag_off: build_view is never called
            rows = L.read_rows(root, "s1")[0]
            self.assertEqual([r["kind"] for r in rows], ["flag_off"])
            off = {k: v for k, v in base.items()}
            os.environ.pop("CLAIM_GATE_BYPASS", None)
            self.assertEqual(len(self.run_main(off, payload)), 1)           # no switch: the view is built (control)


class TestA3ScanOfAnyTranscriptSize(unittest.TestCase):
    REPORT = "# Report\n\n**Verdict:** FAIL\n"
    HAND = json.dumps({"type": "assistant", "message": {"content": [
        {"type": "tool_use", "name": "SubagentHandback", "input": {"message": REPORT}}]}}).encode() + b"\n"

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.path = os.path.join(self._td.name, "t.jsonl")

    def write(self, before, after):
        with open(self.path, "wb") as f:
            f.write(before)
            f.write(self.HAND)
            f.write(after)

    def test_a_transcript_over_the_window_still_yields_its_final_report(self):
        self.assertEqual(_handback.TRANSCRIPT_MAX_BYTES, 16 * MIB)
        self.write(b"x" * (17 * MIB) + b"\n", b'{"type":"user"}\n')       # 17 MiB of earlier records: the old read refused the file
        self.assertGreater(os.path.getsize(self.path), _handback.TRANSCRIPT_MAX_BYTES)
        self.assertEqual(_handback.scan(self.path), (self.REPORT, False))
        self.assertEqual(_handback.report_text({"agent_transcript_path": self.path, "last_assistant_message": "payload"}), self.REPORT)

    def test_the_window_is_the_last_16_mib_from_a_whole_line(self):
        n = _handback.TRANSCRIPT_MAX_BYTES
        pad = n - 1 - len(self.HAND)
        self.write(b"junk\n", b"y" * (pad - 1) + b"\n")                   # the window starts one byte before the report line
        self.assertEqual(os.path.getsize(self.path) - len(b"junk\n"), n - 1)
        self.assertEqual(_handback.scan(self.path)[0], self.REPORT)
        self.write(b"junk\n", b"y" * pad + b"\n")                         # one byte more after it: the window starts on the line, which is dropped
        self.assertIsNone(_handback.scan(self.path)[0])

    def test_a_transcript_inside_the_window_loses_no_line(self):
        self.write(b"", b"")                                              # the report is the FIRST and only line, the window is not cut
        self.assertEqual(_handback.scan(self.path), (self.REPORT, False))

    def test_a_fifo_is_still_refused_at_once(self):
        fifo = os.path.join(self._td.name, "fifo")
        os.mkfifo(fifo)
        with self.assertRaises(OSError):
            _handback.scan(fifo)


def long_tail_report(foreign, valid="c1"):
    return "".join(sec(f"q{i}") for i in range(foreign)) + sec(valid, "REFUTE")


class TestA4LateValidSection(unittest.TestCase):
    def test_wanted_ids_are_kept_before_foreign_sections_fill_the_cap(self):
        text = long_tail_report(30)
        got = R.parse_reviewer_report(text, ("c1",))
        self.assertIn("c1", [g[0] for g in got])
        self.assertEqual(len(got), R.MAX_SECTIONS)
        self.assertEqual([g[0] for g in got][-1], "c1")                       # report order kept
        self.assertEqual([g[0] for g in R.parse_reviewer_report(text)][:3], ["q0", "q1", "q2"])   # no wanted: the first sections
        self.assertNotIn("c1", [g[0] for g in R.parse_reviewer_report(text)])

    def test_repeated_ids_do_not_use_the_cap(self):
        text = sec("c1", "REFUTE") * 40 + sec("c2")
        self.assertEqual([g[0] for g in R.parse_reviewer_report(text)], ["c1", "c2"])

    def test_the_recorder_credits_a_valid_verdict_that_follows_many_foreign_sections(self):
        led = TD.Led().pending()
        v = TD.view(led, long_tail_report(40), ids=("c1",))
        _r, specs = TD.decide(led, v)
        verdicts = [s for s in specs if s[0] == "verdict"]
        self.assertEqual([(s[1], s[3]["verdict"], s[3]["prompt_ok"]) for s in verdicts], [("c1", "REFUTE", True)])
        self.assertEqual(sum(1 for s in specs if s[0] == "unmatched"), 1)  # the foreign sections: one unknown-id row per seat

    def test_a_valid_section_at_the_end_of_a_long_report_is_read(self):
        pad = "x\n" * (R.REPORT_MAX_CHARS // 2)
        text = sec("c1", "REFUTE") + "### Reasoning\n" + pad + sec("c2", "REFUTE")
        self.assertGreater(len(text), R.REPORT_MAX_CHARS)
        self.assertEqual([g[0] for g in R.parse_reviewer_report(text, ("c1", "c2"))], ["c1", "c2"])

    def test_the_report_window_is_exactly_report_max_chars(self):
        self.assertEqual(R.REPORT_MAX_CHARS, 1024 * 1024)
        half = R.REPORT_MAX_CHARS // 2
        head = "### Claim ID: mid\n### Verdict\n"

        def build(total):
            text = head + "\n" * (half - 3 - len(head)) + "CONFIRM\n"           # the token starts 3 characters before the half
            end = "### Claim ID: end\n### Verdict\nCONFIRM\n"
            return text + "\n" * (total - len(text) - len(end)) + end

        whole = build(R.REPORT_MAX_CHARS)
        self.assertEqual(len(whole), R.REPORT_MAX_CHARS)
        self.assertEqual([(g[0], g[1]) for g in R.parse_reviewer_report(whole)], [("mid", "CONFIRM"), ("end", "CONFIRM")])
        cut = build(R.REPORT_MAX_CHARS + 1)
        self.assertEqual(len(cut), R.REPORT_MAX_CHARS + 1)
        self.assertEqual([(g[0], g[1]) for g in R.parse_reviewer_report(cut)], [("mid", None), ("end", "CONFIRM")])


class TestA5Fences(unittest.TestCase):
    def test_a_claim_id_heading_inside_a_fence_starts_no_section_and_the_finding_after_it_is_kept(self):
        text = ("### Claim ID: c1\n### Verdict\nREFUTE\n### Reasoning\nthe format is\n```\n### Claim ID: example\n### Verdict\nCONFIRM\n```\n"
                "### Finding\nscope: core\nimpact: part\ncost: M\ndetail: the cache is not bounded at a.py:3\n")
        got = R.parse_reviewer_report(text)
        self.assertEqual([(g[0], g[1], g[2] is not None) for g in got], [("c1", "REFUTE", True)])
        self.assertIn("example", got[0][4])                                 # the fenced lines are body text of the section

    def test_a_longer_fence_is_closed_only_by_an_equal_or_longer_one_and_an_open_fence_is_no_fence(self):
        quoted = "````\n```\n### Claim ID: x\n````\n"
        got = R.parse_reviewer_report("### Claim ID: c1\n### Verdict\nCONFIRM\n### Reasoning\n" + quoted + sec("c2", "REFUTE"))
        self.assertEqual([g[0] for g in got], ["c1", "c2"])
        unclosed = "### Claim ID: c1\n### Verdict\nCONFIRM\n### Reasoning\n```\nstray\n" + sec("c2", "REFUTE")
        self.assertEqual([(g[0], g[1]) for g in R.parse_reviewer_report(unclosed)], [("c1", "CONFIRM"), ("c2", "REFUTE")])
        info = "### Claim ID: c1\n### Verdict\nCONFIRM\n``` has `tick` in the info string\n" + sec("c2")
        self.assertEqual([g[0] for g in R.parse_reviewer_report(info)], ["c1", "c2"])      # not an opening fence

    def test_many_unclosed_fences_cost_linear_time(self):
        text = "### Claim ID: c1\n### Verdict\nCONFIRM\n" + "```a\n" * 100000 + "".join("`" * k + "b\n" for k in range(200, 3, -1))
        t = time.time()
        got = R.parse_reviewer_report(text)
        self.assertLess(time.time() - t, 5)
        self.assertEqual([g[0] for g in got], ["c1"])

    def test_the_two_parsers_of_agent_text_agree_on_what_a_fence_is(self):
        import _claim_author as AU
        block = '{"claims": []}'
        text = "a\n```json\n" + block + "\n```\nb\n"
        self.assertEqual(AU._scan_fences(text), block)
        self.assertEqual(R._fenced_lines(text.splitlines()), {1, 2, 3})


class TestA45WindowAndFenceBoundaries(unittest.TestCase):
    """Boundaries of the head and tail window and of the fence scan that the AST mutation of pass B1 left alive."""

    def test_the_head_and_tail_halves_are_cut_at_the_line_ends_and_nothing_in_the_middle_is_read(self):
        half = R.REPORT_MAX_CHARS // 2
        h1 = "### Claim ID: h1\n### Verdict\nCONFIRM\n### Reasoning\nr\n"
        head = "\n" * (half - len(h1) - len("### Claim ID: zz")) + h1 + "### Claim ID: zz"       # the window ends inside a heading line
        self.assertEqual(len(head), half)
        sec_t = "### Claim ID: t1\n### Verdict\nREFUTE\n"
        tail = "\n" + sec_t + "\n" * (half - 1 - len(sec_t))                                    # the window starts ON a newline
        self.assertEqual(len(tail), half)
        mid = "zzzz\n" + sec("mid") + "\n" * 1000
        text = head + mid + tail
        self.assertGreater(len(text), R.REPORT_MAX_CHARS)
        self.assertEqual(R._head_and_tail(text).count("zz"), 0)                                # the partial heading line is dropped
        got = R.parse_reviewer_report(text)
        self.assertEqual([(g[0], g[1]) for g in got], [("h1", "CONFIRM"), ("t1", "REFUTE")])      # `mid` lies in the gap: never read
        self.assertEqual(got[0][4], "r")                                                        # no character of the dropped partial line is body text

    def test_the_tail_keeps_the_line_after_the_cut_whole(self):
        half = R.REPORT_MAX_CHARS // 2
        sec_t = "### Claim ID: t2\n### Verdict\nCONFIRM\n"
        tail = "partial of a line\n" + sec_t + "\n" * (half - len("partial of a line\n") - len(sec_t))
        self.assertEqual(len(tail), half)
        text = "### Claim ID: h2\n### Verdict\nCONFIRM\n" + "\n" * (R.REPORT_MAX_CHARS) + tail
        self.assertEqual([g[0] for g in R.parse_reviewer_report(text)], ["h2", "t2"])

    def test_a_fence_on_the_first_line_and_an_empty_fence_are_fences(self):
        text = "```\n### Claim ID: x\n```\n" + sec("c1")
        self.assertEqual([g[0] for g in R.parse_reviewer_report(text)], ["c1"])
        text = "```\n```\n" + sec("c1") + "```\nx\n"                                         # the empty fence closes at once; the last ``` is unclosed
        self.assertEqual([g[0] for g in R.parse_reviewer_report(text)], ["c1"])

    def test_two_backticks_are_no_fence_and_a_shorter_fence_after_an_unclosed_longer_one_is_a_fence(self):
        text = "``\n### Claim ID: x\n``\n"
        self.assertEqual([g[0] for g in R.parse_reviewer_report(text)], ["x"])
        text = "````\n```\n### Claim ID: x\n```\n" + sec("c1")
        self.assertEqual([g[0] for g in R.parse_reviewer_report(text)], ["c1"])

    def test_the_scan_resumes_on_the_line_after_the_closing_fence(self):
        text = "```\na\n```\n### Claim ID: b\n### Verdict\nCONFIRM\n```\nc\n```\n" + sec("c1")
        self.assertEqual([g[0] for g in R.parse_reviewer_report(text)], ["b", "c1"])            # b is outside both fences
        text = "```\na\n```\n```\n### Claim ID: d\n```\n" + sec("c1")
        self.assertEqual([g[0] for g in R.parse_reviewer_report(text)], ["c1"])                 # the fence right after a closing one opens

    def test_a_fenced_line_before_any_section_or_before_any_heading_is_dropped(self):
        text = "```\nnote\n```\n" + sec("c1")
        self.assertEqual([g[0] for g in R.parse_reviewer_report(text)], ["c1"])
        text = "### Claim ID: c1\n```\nx\n```\n### Verdict\nCONFIRM\n"
        self.assertEqual([(g[0], g[1]) for g in R.parse_reviewer_report(text)], [("c1", "CONFIRM")])

    def test_a_wanted_id_after_more_than_the_scan_cap_of_foreign_ids_is_kept(self):
        text = long_tail_report(R.SECTIONS_SCAN_MAX + 20)
        self.assertEqual([g[0] for g in R.parse_reviewer_report(text, ("c1",))][-1], "c1")
        self.assertNotIn("c1", [g[0] for g in R.parse_reviewer_report(text)])


class TestA6ReconcileBudgetCoversTheListing(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = os.path.join(self._tmp.name, "subagents")
        os.makedirs(self.dir)

    def test_a_listing_that_takes_longer_than_the_budget_leaves_the_scan_capped(self):
        led = TD.Led().pending()
        led.add("reviewer_launched", "c1", at=TD.T0 + 11, round=1, revision=1, launcher="x", vote=True)
        now = TD.NOW + 200
        TD.TestReconcile.transcript(self, "ag1", TD.prompt_for(led, now=now), TD.section())
        clock = {"t": 0.0}
        real = IO.newest_names

        def slow_listing(*a, **k):
            out = real(*a, **k)
            clock["t"] += L.RECONCILE_WALL_S + 1            # the listing itself used up the budget
            return out

        opened = []
        real_facts = REC.transcript_facts
        with mock.patch.object(L, "_monotonic", lambda: clock["t"]), mock.patch.object(L.IO, "newest_names", slow_listing), \
                mock.patch.object(REC, "transcript_facts", lambda p: opened.append(p) or real_facts(p)):
            specs = L.reconcile(None, TD.SESSION, led.fold(now), now, led.rows, self.dir)
        self.assertEqual((specs, opened), ([], []))          # nothing scanned, nothing final
        with mock.patch.object(L, "_monotonic", lambda: clock["t"]):
            specs = L.reconcile(None, TD.SESSION, led.fold(now), now, led.rows, self.dir)
        self.assertEqual(TD.kinds(specs), ["verdict", "reconciled"])      # control: a normal listing recovers the answer


class TestA7FirstParsePerModel(FunnelCase):
    def window(self):
        promo = S.schema()["promotion"]
        return {"claims": promo["window_returns"], "sessions": promo["window_sessions"]}

    def base(self, **kw):
        m = {"redispatch_compliance": 1.0, "launch_downgrade_rate": 0.0, "unmatched_rate": 0.0, "orphan_rate": 0.0, "first_parse": 0.95,
             "window": self.window()}
        m.update(kw)
        return m

    def test_a_model_below_the_threshold_fails_the_criterion_whatever_the_aggregate(self):
        thr = S.schema()["promotion"]["first_parse_min"]
        for slice_id in ("S2", "S3", "S5"):
            ok = CF.meets(self.base(first_parse_by_model={"a": 1.0, "b": thr}), slice_id)["first_parse"]
            self.assertIs(ok, True, slice_id)                                  # every model at or above: met
            bad = CF.meets(self.base(first_parse_by_model={"a": 1.0, "b": thr - 0.01}), slice_id)["first_parse"]
            self.assertIs(bad, False, slice_id)                                # one model below: not met, aggregate 0.95 notwithstanding
        self.assertIs(CF.meets(self.base(), "S2")["first_parse"], True)       # a metrics dict with no per-model key: the aggregate stands
        self.assertIs(CF.meets(self.base(first_parse_by_model="x"), "S2")["first_parse"], False)
        self.assertIs(CF.meets(self.base(first_parse_by_model={"a": None}), "S2")["first_parse"], False)
        self.assertIs(CF.meets(self.base(first_parse=0.5, first_parse_by_model={"a": 1.0}), "S2")["first_parse"], False)
        self.assertIsNone(CF.meets(self.base(first_parse=None, first_parse_by_model={}), "S2")["first_parse"])
        self.assertEqual(CF.meets(self.base(first_parse_by_model={"a": 0.0}), "S1")["first_parse"], "not_applicable")

    def test_a_dominant_model_cannot_hide_a_failing_one_in_a_computed_report(self):
        a = self.declared()
        for i in range(20):
            L.append(self.root, "s1", "verdict", a, "s1:a", {"round": 1, "revision": 1, "seat": f"big{i}", "verdict": "CONFIRM",
                                                           "prompt_ok": True, "model": "big"}, at=5 + i)
        for i, bad in enumerate((False, True)):
            d = {"round": 1, "revision": 1, "seat": f"small{i}", "verdict": "INSUFFICIENT", "prompt_ok": True, "model": "small"}
            if bad:
                d["unparsed"] = True
            L.append(self.root, "s1", "verdict", a, "s1:a", d, at=40 + i)
        m = CF.compute(self.root, now=100000)
        self.assertGreaterEqual(m["first_parse"], S.schema()["promotion"]["first_parse_min"])      # 21 of 22
        self.assertEqual(m["first_parse_by_model"], {"big": 1.0, "small": 0.5})
        self.assertIs(CF.meets(dict(m, window=self.window()), "S2")["first_parse"], False)


class TestA8UnmatchedPerSeat(FunnelCase):
    def test_a_seat_that_answered_a_batch_adds_one_not_one_per_claim_section(self):
        a = self.declared()
        L.append(self.root, "s1", "reviewer_launched", a, "s1:a", {"round": 1, "revision": 1, "launcher": "claim-audit-dispatcher",
                                                                   "vote": True, "call": "t1"}, at=3)
        for i, kind in enumerate(("revision", "revision", "unknown_id")):
            L.append(self.root, "s1", "unmatched", a if kind == "revision" else None, "s1:x",
                     {"kind": kind, "round": 1, "seat": "x1"}, at=4 + i)
        L.append(self.root, "s1", "verdict", a, "s1:a", {"round": 1, "revision": 1, "seat": "x1", "verdict": "CONFIRM",
                                                       "prompt_ok": False}, at=8)
        m = CF.compute(self.root, now=100000)
        self.assertEqual(m["unmatched_rate"], 1.0)                           # one seat, one launch call (it was 4.0)
        L.append(self.root, "s1", "unmatched", a, "s1:x", {"kind": "revision", "round": 1, "seat": "x2"}, at=9)
        L.append(self.root, "s1", "unmatched", a, "s1:x", {"kind": "launcher", "launcher": "unknown", "call": "t1"}, at=10)
        m = CF.compute(self.root, now=100000)
        self.assertEqual(m["unmatched_rate"], 3.0)                           # seats x1, x2 and the launcher call t1 over one launch call
        self.assertEqual(m["unmatched_by_kind"], {"revision": 2, "launcher": 1})

    def test_rows_with_no_usable_seat_count_one_each(self):
        a = self.declared()
        L.append(self.root, "s1", "reviewer_launched", a, "s1:a", {"round": 1, "revision": 1, "launcher": "claim-audit-dispatcher",
                                                                   "vote": True, "call": "t1"}, at=3)
        for at, seat in enumerate((None, None, "", "", "x1", "x1"), start=4):
            data = {"kind": "revision", "round": 1} if seat is None else {"kind": "revision", "round": 1, "seat": seat}
            L.append(self.root, "s1", "unmatched", a, "s1:x", data, at=at)
        self.assertEqual(CF.compute(self.root, now=100000)["unmatched_rate"], 5.0)   # two rows without a seat, two with an empty one, the seat x1


class TestB1LimitValues(unittest.TestCase):
    """The limits a hostile report or transcript meets, pinned by value and by the character or byte they cut at."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.dir = self._td.name

    def write(self, name, raw):
        p = os.path.join(self.dir, name)
        with open(p, "wb") as f:
            f.write(raw)
        return p

    def test_the_documented_values(self):
        self.assertEqual((REC.HEAD_MAX_BYTES, REC.HEAD_MAX_LINES, REC.MODEL_MAX_CHARS, REC.REASON_MAX_CHARS, REC.SEAT_MAX_CHARS,
                          REC.TRANSCRIPT_MAX_BYTES), (MIB, 400, 80, 400, 200, 16 * MIB))
        self.assertEqual((R.REPORT_MAX_CHARS, R.MAX_SECTIONS, R.LINE_MAX_CHARS), (MIB, 16, 2000))

    def user_line(self, size):
        """One `user` record line of exactly `size` bytes with its newline."""
        base = len(json.dumps({"type": "user", "message": {"content": ""}})) + 1
        return (json.dumps({"type": "user", "message": {"content": "p" * (size - base)}}) + "\n").encode()

    def test_head_bytes_the_first_message_must_end_inside_the_head(self):
        fits = self.write("fits.jsonl", self.user_line(REC.HEAD_MAX_BYTES))
        self.assertEqual(os.path.getsize(fits), REC.HEAD_MAX_BYTES)
        self.assertIsNotNone(REC.transcript_facts(fits)[0])
        over = self.write("over.jsonl", self.user_line(REC.HEAD_MAX_BYTES + 1))
        self.assertEqual(REC.transcript_facts(over), (None, None))

    def test_head_lines_the_first_message_must_be_among_the_first_400_records(self):
        user = json.dumps({"type": "user", "message": {"content": "first"}}) + "\n"
        at400 = self.write("a.jsonl", ("{}\n" * 399 + user).encode())
        self.assertEqual(REC.transcript_facts(at400)[0], "first")
        at401 = self.write("b.jsonl", ("{}\n" * 400 + user).encode())
        self.assertEqual(REC.transcript_facts(at401)[0], None)

    def test_model_chars_are_clipped_at_80_in_the_transcript_and_in_the_view(self):
        def tr(model):
            recs = [{"type": "user", "message": {"content": "p"}}, {"type": "assistant", "message": {"model": model, "content": []}}]
            return self.write("m.jsonl", ("\n".join(json.dumps(r) for r in recs) + "\n").encode())
        self.assertEqual(REC.transcript_facts(tr("m" * 80))[1], "m" * 80)
        self.assertEqual(REC.transcript_facts(tr("m" * 81))[1], "m" * 80)
        led = TD.Led().pending()
        for model, want in (("m" * 80, "m" * 80), ("m" * 81, "m" * 80)):
            _r, specs = TD.decide(led, TD.view(led, TD.section(), model=model))
            self.assertEqual(TD.data(specs, "verdict")["model"], want)

    def test_reason_and_seat_are_clipped_at_400_and_200(self):
        for n, want in ((400, 400), (401, 400)):
            d = REC.verdict_data(("c1", "REFUTE", {"scope": "core", "impact": "part", "cost": "M", "detail": "d"}, True, "r" * n),
                                 1, 1, "s", True, None)
            self.assertEqual(len(d["reason"]), want)
        led = TD.Led().pending()
        for n, want in ((200, 200), (201, 200)):
            _r, specs = TD.decide(led, TD.view(led, TD.section(), agent="a" * n))
            self.assertEqual(len(TD.data(specs, "verdict")["seat"]), want)

    def test_transcript_bytes_of_the_reconcile_reader(self):
        n = REC.TRANSCRIPT_MAX_BYTES
        for size, ok in ((n, True), (n + 1, False)):
            p = os.path.join(self.dir, f"t{size}.jsonl")
            with open(p, "wb") as f:
                f.truncate(size)
            if ok:
                self.assertIsNone(REC.transcript_report(p))
            else:
                with self.assertRaises(OSError):
                    REC.transcript_report(p)
            os.unlink(p)

    def test_max_sections_and_line_chars(self):
        got = R.parse_reviewer_report("".join(sec(f"c{i:02d}") for i in range(17)))
        self.assertEqual([g[0] for g in got], [f"c{i:02d}" for i in range(16)])
        edge = "### Claim ID: c1\n### Verdict\nCONFIRM\n### Reasoning\n" + "r" * (R.LINE_MAX_CHARS - 1) + "Z" + "Y\n"
        reason = R.parse_reviewer_report(edge)[0][4]
        self.assertEqual((len(reason), reason[-1]), (R.LINE_MAX_CHARS, "Z"))      # the 2000th character is read, the 2001st is not


class TestB2ParserLeniency(unittest.TestCase):
    P = staticmethod(R.parse_reviewer_report)

    def ids(self, line):
        return [g[0] for g in self.P(f"{line}\n### Verdict\nCONFIRM\n")]

    def test_the_claim_id_heading(self):
        self.assertEqual(self.ids("### claim id: c1"), ["c1"])              # case-insensitive
        self.assertEqual(self.ids("### CLAIM ID: c1"), ["c1"])
        self.assertEqual(self.ids("###\tClaim ID: c1"), ["c1"])             # tab after the hashes
        self.assertEqual(self.ids("###  \t Claim ID: c1"), ["c1"])
        self.assertEqual(self.ids("##Claim ID: c1"), [])                    # not a heading of the form

    def test_the_id_is_stripped_of_markup_and_cut_at_120(self):
        for raw in ("'c1'", '"c1"', "`c1`", "<c1>", "*c1*", "__c1__", "_c1_", "'`c1`'"):
            self.assertEqual(self.ids(f"### Claim ID: {raw}"), ["c1"], raw)
        self.assertEqual(self.ids("### Claim ID: c1 trailing words"), ["c1"])
        long = "c" * 125
        self.assertEqual(self.ids(f"### Claim ID: {long}"), ["c" * 120])
        self.assertEqual(self.ids("### Claim ID: " + "c" * 120), ["c" * 120])
        self.assertEqual(self.ids("### Claim ID: " + "c" * 119), ["c" * 119])

    def test_the_verdict_token_is_stripped_of_markup_and_a_final_dot(self):
        for raw in ("_CONFIRM_", "__CONFIRM__", "`CONFIRM`.", "**CONFIRM**", " confirm. ", "CONFIRM.", "_*`CONFIRM`*_"):
            got = self.P(f"### Claim ID: c1\n### Verdict\n{raw}\n")[0]
            self.assertEqual((got[1], got[3]), ("CONFIRM", True), raw)
        for raw in ("CONFIRM it", "NOT CONFIRM", "CONFIRM | REFUTE | INSUFFICIENT"):
            self.assertIsNone(self.P(f"### Claim ID: c1\n### Verdict\n{raw}\n")[0][1], raw)


class TestB3ConfirmCarriesNoFinding(unittest.TestCase):
    FINDING = {"scope": "core", "impact": "part", "cost": "M", "detail": "the cache is not bounded"}

    def test_verdict_data_drops_the_finding_of_a_confirm_and_keeps_the_others(self):
        d = REC.verdict_data(("c1", "CONFIRM", self.FINDING, True, "fine"), 1, 1, "s", True, None)
        self.assertNotIn("finding", d)
        d = REC.verdict_data(("c1", "REFUTE", self.FINDING, True, "no"), 1, 1, "s", True, None)
        self.assertEqual(d["finding"], self.FINDING)

    def test_a_confirm_section_with_a_finding_block_writes_a_row_without_it(self):
        led = TD.Led().pending()
        report = TD.section("c1", "CONFIRM", finding=TD.FINDING)
        self.assertIn("### Finding", report)
        self.assertIsNotNone(R.parse_reviewer_report(report)[0][2])         # the parser does read it
        _r, specs = TD.decide(led, TD.view(led, report))
        self.assertNotIn("finding", TD.data(specs, "verdict"))
        self.assertEqual(TD.data(specs, "verdict")["verdict"], "CONFIRM")


class TestB5ReconcileAgainstTheStopPath(unittest.TestCase):
    """The recorder differential (`test_claim_record_differential`) feeds `record_decision` with no `reconcile`; the verdicts that the
    reconcile scan writes for a missed stop (R-21) reach the model only through the stop path they share (`section_specs`). This
    drives the same random verdict sets through both paths and requires the same folded state, rows of completion included."""

    def run_case(self, seed):
        rnd = random.Random(seed)
        claims = [f"c{i}" for i in range(1, rnd.randint(1, 3) + 1)]
        seats = [(f"a{i}", {c: rnd.choice(("CONFIRM", "CONFIRM", "REFUTE", "INSUFFICIENT")) for c in claims}) for i in range(rnd.randint(1, S.const("seat_cap")))]       # a round has at most seat_cap vote seats: the scan's newest-first order cannot change who counts

        def ledger():
            led = TD.Led()
            led.pending(*claims)
            for i in range(len(seats)):
                for c in claims:
                    led.add("reviewer_launched", c, at=TD.T0 + 11 + i, round=1, revision=1, launcher="x", vote=True)
            return led

        def report(verdicts):
            return "".join(TD.section(c, v) for c, v in verdicts.items())

        now = TD.NOW + 300
        a = ledger()
        for agent, verdicts in seats:                       # path A: each stop through `record_decision`
            _r, specs = TD.decide(a, TD.view(a, report(verdicts), ids=tuple(claims), agent=agent), now=now)
            TD.apply(a, specs)
        b = ledger()
        with tempfile.TemporaryDirectory() as td:           # path B: no stop was seen, one reconcile scan reads the transcripts
            sub = os.path.join(td, "subagents")
            os.makedirs(sub)
            holder = type("H", (), {"dir": sub})()
            for agent, verdicts in seats:
                TD.TestReconcile.transcript(holder, agent, TD.prompt_for(b, tuple(claims), now=now), report(verdicts))
            specs = L.reconcile(None, TD.SESSION, b.fold(now), now, b.rows, sub)
            TD.apply(b, [s for s in specs])
        fa, fb = a.fold(now), b.fold(now)
        for c in claims:
            ca, cb = fa.claims[c], fb.claims[c]
            self.assertEqual((ca.state, ca.cause, ca.quorate, ca.round), (cb.state, cb.cause, cb.quorate, cb.round), (seed, c))
        # the counted seats agree, and both paths wrote the same completion rows (as multisets, the scan runs newest transcript first)
        done = ("round_complete", "closed_quorum", "late_quorum")
        key = lambda led: sorted((r["kind"], r["claim_id"], (r["data"] or {}).get("outcome")) for r in led.rows if r["kind"] in done)
        self.assertEqual(key(a), key(b), seed)
        return len(seats)

    def test_forty_random_verdict_sets_fold_alike_through_both_paths(self):
        total = sum(self.run_case(seed) for seed in range(40))
        self.assertGreater(total, 40)


if __name__ == "__main__":
    unittest.main()
