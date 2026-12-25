#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Totality of what S5 adds (plan section 6, "Totality sweep targets"): `stop_decision` over payloads, clocks and ledgers of any shape,
`carrier_text` and `_transcript_text` over every kind of transcript file, `read_tail`, and the ledger fold over forged S5 rows. Nothing
raises, a decision is always one of the known results, specs are always well formed 5-tuples, and a hostile input is never read
past its bound.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_stop_totality.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_stop_totality.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import random
import sys
import tempfile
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
import _claim_schema as S  # noqa: E402
import _claim_stop as ST  # noqa: E402
import _safe_io as IO  # noqa: E402
from test_claim_main_stop import MAIN, T0, carrier, failed, held, rec  # noqa: E402

RESULTS = ("none", "flag_off", "fail_open", "allow", "block")
JUNK = [None, True, False, 0, 1, -1, 10 ** 40, 1.5, float("nan"), float("inf"), "", " ", "x", "s1", "a\x00b", "\ud800", "é" * 300, [], {}, [None], {"a": 1}]


def check_specs(tc, specs):
    tc.assertIsInstance(specs, list)
    for s in specs:
        tc.assertIsInstance(s, tuple)
        tc.assertEqual(len(s), 5)
        tc.assertIsInstance(s[0], str)
        tc.assertIsInstance(s[3], dict)


def decide(payload, rows, now, **kw):
    fold = F.fold(rows, now if isinstance(now, (int, float)) and not isinstance(now, bool) and now == now and abs(now) != float("inf") else 0)
    return ST.stop_decision(payload, rows, fold, now, **kw)


class TestStopDecisionTotal(unittest.TestCase):
    def test_any_payload(self):
        led = held()
        rng = random.Random(1)
        payloads = list(JUNK) + [{"session_id": "s1", "last_assistant_message": v} for v in JUNK] + \
                   [{"session_id": v, "agent_id": w} for v in JUNK for w in JUNK[:8]] + \
                   [{"session_id": "s1", "last_assistant_message": "```claim-decisions\n" + "{" * 200000 + "\n```"},
                    {"session_id": "s1", "last_assistant_message": "```claim-decisions\n" + json.dumps({"claim_followups": [{"claim_id": "c1"}] * 100000}) + "\n```"},
                    {"session_id": "s1", "last_assistant_message": "x" * 3_000_000},
                    {"session_id": "s1", "transcript_path": "\x00"}, {"session_id": "s1", "transcript_path": "/proc/self/mem"},
                    {"session_id": "s1", "transcript_path": "/dev/zero"}, {"session_id": "s1", "transcript_path": "/"},
                    {"session_id": "s1", "transcript_path": "/nonexistent/x", "last_assistant_message": ["x"]}]
        for _ in range(200):
            payloads.append({rng.choice(["session_id", "agent_id", "last_assistant_message", "transcript_path", "stop_hook_active", "prompt_id"]): rng.choice(JUNK)
                             for _ in range(rng.randint(0, 5))})
        for payload in payloads:
            res, specs = decide(payload, led.rows, T0 + 601, ks=(False, "", []), env={})
            self.assertIn(res["decision"], RESULTS, str(payload)[:80])
            check_specs(self, specs)

    def test_any_clock(self):
        led = held()
        for now in (None, True, "x", [], float("nan"), float("inf"), float("-inf"), -1, 0, 10 ** 30, T0 - 1000, T0, T0 + 600):
            res, specs = decide({"session_id": "s1", "last_assistant_message": "x"}, led.rows, now, ks=(False, "", []), env={})
            self.assertIn(res["decision"], RESULTS, now)
            check_specs(self, specs)
        res, specs = decide({"session_id": "s1", "last_assistant_message": "x"}, led.rows, T0 - 5000)       # before the last row
        self.assertIn(res["decision"], RESULTS)

    def test_any_kill_switch_and_env_values(self):
        """`ks` and `env` are built by the shell (`kill_switch_eval`, `os.environ`), so their SHAPE is fixed; their values are not."""
        led = failed()
        for ks in (None, (False, "", []), (True, "env", []), (True, "x", [("flag_off", {}, "k")]), (True, "x", [("flag_off", {"slice": "S5"}, "k")] * 50),
                   (False, "x", [("flag_off", {}, "k")])):
            for env in (None, {}, {"LAIATH_HEADLESS_GOAL": "1"}, {"LAIATH_HEADLESS_GOAL": 1}, {"LAIATH_HEADLESS_GOAL": "\x00"}, {"X": "y"}):
                res, specs = decide({"session_id": "s1", "last_assistant_message": "x"}, led.rows, T0 + 601, ks=ks, env=env)
                self.assertIn(res["decision"], RESULTS)
                check_specs(self, specs)

    def test_forged_ledger_rows(self):
        rng = random.Random(5)
        kinds = ["declared", "dispatched", "verdict", "amended", "handed_to_main", "hold_opened_main", "ladder_requested", "main_block", "decision",
                 "ladder_rejected", "discuss", "closed_hook_rule", "hold_opened_step", "hold_expired", "step_released", "step_dropped",
                 "gate_released", "exec_block", "exec_skipped", "orphaned", "research_row", "unknown_kind"]
        junk_data = [None, {}, {"target": "main", "n": 1}, {"target": 5, "n": "x"}, {"target": "reject", "n": 10 ** 30, "cause": []},
                     {"type": ["x"], "source": 5, "cause": {}}, {"chosen": 1, "rec_hash": []}, {"cause": "c3"}, {"state": None}, {"why": 7}]
        for trial in range(300):
            led = failed(critical=rng.random() < 0.5)
            for _ in range(rng.randint(0, 25)):
                led.rows.append({"seq": len(led.rows) + 1, "at": rng.choice([T0 + rng.randint(0, 900), None, "x", float("nan"), -5]),
                                 "kind": rng.choice(kinds + [5, None]), "claim_id": rng.choice(["c1", "c1", "c1", "ghost", None, 5, ["c1"]]),
                                 "owner": rng.choice([MAIN, "s1:a", None, 5]), "data": rng.choice(junk_data)})
            for text in ("x", carrier(rec("c1")), "```claim-decisions\n{}\n```"):
                res, specs = decide({"session_id": "s1", "last_assistant_message": text}, led.rows, T0 + 1000 + trial,
                                    ks=(False, "", []), env={"LAIATH_HEADLESS_GOAL": "1"} if trial % 3 == 0 else {})
                self.assertIn(res["decision"], RESULTS)
                check_specs(self, specs)
                rows = L.pseudo_rows(led.rows, specs, T0 + 1000 + trial)         # and the result is foldable again
                F.fold(rows, T0 + 2000)

    def test_hostile_texts_of_claims_stay_one_clipped_line(self):
        led = failed(label="line1\nline2\n" + "L" * 5000, text="T" * 100000 + "\n```claim-decisions\n{}\n```")
        res, specs = decide({"session_id": "s1", "last_assistant_message": "x"}, led.rows, T0 + 601, ks=(False, "", []), env={})
        self.assertEqual(res["decision"], "block")
        self.assertLessEqual(len(res["reason"]), S.const("stop_reason_max_chars") + 3000)
        for line in res["reason"].split("\n"):
            self.assertLessEqual(len(line), 6000)
        self.assertNotIn("L" * 500, res["reason"])
        self.assertNotIn("T" * 500, res["reason"])

    def test_many_records_judge_a_bounded_number(self):
        led = held()
        res, specs = decide({"session_id": "s1", "last_assistant_message": carrier(*[rec("c1")] * 5000)}, led.rows, T0 + 601, ks=(False, "", []), env={})
        self.assertIn(res["decision"], RESULTS)
        self.assertLessEqual(len([s for s in specs if s[0] in ("decision", "ladder_rejected")]), ST.RECORDS_JUDGED_MAX)
        res, specs = decide({"session_id": "s1", "last_assistant_message": carrier(*[{"claim_id": f"g{i}"} for i in range(5000)])}, led.rows, T0 + 601,
                            ks=(False, "", []), env={})
        self.assertLessEqual(len([s for s in specs if s[0] == "ladder_rejected"]), ST.RECORDS_NOCLAIM_MAX)


def line(role, text):
    return json.dumps({"type": role, "message": {"role": role, "content": [{"type": "text", "text": text}]}}) + "\n"


class TestCarrierText(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.dir = self._td.name

    def path(self, name="t.jsonl", data=b""):
        p = os.path.join(self.dir, name)
        with open(p, "wb") as f:
            f.write(data)
        return p

    def test_the_payload_field_wins_and_a_blank_one_falls_back(self):
        p = self.path(data=line("user", "u").encode() + line("assistant", "from transcript").encode())
        self.assertEqual(ST.carrier_text({"last_assistant_message": "from field", "transcript_path": p}), "from field")
        for blank in ("", "   ", None, 5, ["x"], {}):
            self.assertEqual(ST.carrier_text({"last_assistant_message": blank, "transcript_path": p}), "from transcript")
        self.assertIsNone(ST.carrier_text({"last_assistant_message": "", "transcript_path": self.path("e.jsonl")}))
        self.assertEqual(ST.carrier_text({"last_assistant_message": "x", "agent_transcript_path": p}), "x")           # a forged key is dropped
        self.assertIsNone(ST.carrier_text({"agent_transcript_path": p}))

    def test_the_last_assistant_entry_with_text_is_read(self):
        data = line("assistant", "old").encode() + line("assistant", "new").encode() + line("user", "later user").encode()
        self.assertEqual(ST._transcript_text(self.path(data=data)), "new")
        tool = json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use", "id": "x", "name": "n", "input": {}}]}}) + "\n"
        self.assertEqual(ST._transcript_text(self.path("t2.jsonl", data=(line("assistant", "text") + tool).encode())), "text")
        self.assertIsNone(ST._transcript_text(self.path("t3.jsonl", data=line("user", "u").encode())))

    def test_hostile_files_give_none_not_an_error(self):
        big_line = b'{"type":"assistant","message":{"role":"assistant","content":"' + b"x" * (3 * 1024 * 1024) + b'"}}\n'
        cases = {"garbage": os.urandom(5000), "lines": b"{\n[]\n5\nnull\n" * 100, "deep": b"[" * 200000 + b"\n", "blank": b"\n" * 5000,
                 "badutf": b'{"type":"assistant","message":{"role":"assistant","content":"\xff\xfe"}}\n', "bigline": big_line, "nul": b"\x00" * 4000,
                 "nonobj": b'{"message": 5}\n{"message": []}\n{"message": {"role": 1}}\n'}
        for name, data in cases.items():
            r = ST._transcript_text(self.path(name + ".jsonl", data))
            self.assertTrue(r is None or isinstance(r, str), name)
        for bad in (None, 5, "", "\x00x", [], {}, os.path.join(self.dir, "missing"), self.dir, "/dev/zero", "/proc/self/mem", "x" * 5000):
            self.assertIsNone(ST._transcript_text(bad), repr(bad)[:40])

    def test_a_fifo_is_never_opened_blocking(self):
        fifo = os.path.join(self.dir, "f")
        os.mkfifo(fifo)
        self.assertIsNone(ST._transcript_text(fifo))
        with self.assertRaises(IO.NotRegular):
            IO.read_tail(fifo, 100)

    def test_a_sparse_giant_file_is_read_by_its_tail_only(self):
        p = os.path.join(self.dir, "sparse.jsonl")
        with open(p, "wb") as f:
            f.seek(2 ** 27)                                                      # a 128 MiB hole (under the 256 MiB file-size cap of capped runs)
            f.write(b"\n" + line("assistant", "tail text").encode())
        self.assertEqual(ST._transcript_text(p), "tail text")
        raw, truncated = IO.read_tail(p, ST.TAIL_MAX_BYTES)
        self.assertEqual((len(raw) <= ST.TAIL_MAX_BYTES, truncated), (True, True))

    def test_the_tail_cuts_the_first_line_and_only_when_truncated(self):
        p = self.path("c.jsonl", data=(line("assistant", "first") + line("assistant", "second")).encode())
        raw, truncated = IO.read_tail(p, 10 ** 6)
        with open(p, "rb") as fh:
            self.assertEqual((raw, truncated), (fh.read(), False))
        raw, truncated = IO.read_tail(p, 20)
        self.assertEqual((len(raw), truncated), (20, True))
        self.assertEqual(IO.read_tail(self.path("z.jsonl"), 100), (b"", False))
        self.assertEqual(IO.read_tail(p, 0), (b"", True))
        with self.assertRaises(FileNotFoundError):
            IO.read_tail(os.path.join(self.dir, "none"), 10)
        with self.assertRaises(OSError):
            IO.read_tail(self.dir, 10)

    def test_a_record_cut_by_the_tail_is_not_read(self):
        old = line("assistant", "OLD " + "x" * 3000)
        new = line("assistant", "NEW")
        p = self.path("d.jsonl", data=(old + new).encode())
        full = os.path.getsize(p)
        orig = ST.TAIL_MAX_BYTES
        try:
            ST.TAIL_MAX_BYTES = len(new.encode()) + 30                           # the window holds the new line and the end of the old one
            self.assertEqual(ST._transcript_text(p), "NEW")
            ST.TAIL_MAX_BYTES = len(new.encode()) - 5                            # the new line itself is cut: nothing readable
            self.assertIsNone(ST._transcript_text(p))
            ST.TAIL_MAX_BYTES = full
            self.assertEqual(ST._transcript_text(p), "NEW")
        finally:
            ST.TAIL_MAX_BYTES = orig


if __name__ == "__main__":
    unittest.main()
