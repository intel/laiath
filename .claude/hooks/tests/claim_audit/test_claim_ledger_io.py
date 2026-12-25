#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Claim ledger I/O: seq, hash chain, anchor, torn tail, lock timeout gap, concurrent appends,
root resolver, kill switch, round opening through the C4 cap.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_ledger_io.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_ledger_io.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _write(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


class LedgerCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))
        self.addCleanup(self._td.cleanup)
        self.session = "sess-1"

    def rows(self):
        return L.read_rows(self.root, self.session)


class TestAppendAndChain(LedgerCase):
    def test_seq_chain_and_declared_id(self):
        a = L.append(self.root, self.session, "declared", owner="s:a", data={"claim_kind": "other"})
        b = L.append(self.root, self.session, "dispatched", a["claim_id"], "s:a", {"round": 1})
        self.assertEqual((a["seq"], b["seq"]), (1, 2))
        self.assertEqual(a["claim_id"], "c1")
        self.assertEqual(b["prev"], a["h"])
        rows, problems = self.rows()
        self.assertEqual([r["seq"] for r in rows], [1, 2])
        self.assertEqual(problems, [])

    def test_chain_break_is_reported_and_rows_kept(self):
        L.append(self.root, self.session, "declared", owner="s:a")
        L.append(self.root, self.session, "dispatched", "c1", "s:a", {"round": 1})
        path = L.ledger_path(self.root, self.session)
        _write(path, _read(path).replace('"round":1', '"round":2'))
        rows, problems = self.rows()
        self.assertTrue(any(p.startswith("chain_break") for p in problems), problems)
        self.assertEqual(len(rows), 2)             # fail open: the fold still sees the rows

    def test_seq_gap_reported(self):
        L.append(self.root, self.session, "declared", owner="s:a")
        L.append(self.root, self.session, "bypass", data={"kind": "x"})
        L.append(self.root, self.session, "bypass", data={"kind": "y"})
        path = L.ledger_path(self.root, self.session)
        lines = _read(path).splitlines()
        _write(path, "\n".join([lines[0], lines[2]]) + "\n")
        _, problems = self.rows()
        self.assertTrue(any(p.startswith("seq_gap") for p in problems), problems)

    def test_anchor_mismatch_after_truncation(self):
        L.append(self.root, self.session, "declared", owner="s:a")
        L.append(self.root, self.session, "bypass", data={})
        path = L.ledger_path(self.root, self.session)
        lines = _read(path).splitlines()
        _write(path, lines[0] + "\n")
        _, problems = self.rows()
        self.assertIn("anchor_mismatch", problems)

    def test_torn_last_line_tolerated_then_cut_on_next_append(self):
        L.append(self.root, self.session, "declared", owner="s:a")
        path = L.ledger_path(self.root, self.session)
        with open(path, "a", encoding="utf-8") as f:
            f.write('{"v":1,"seq":2,"kind":"disp')       # crash mid-write, no newline
        rows, problems = self.rows()
        self.assertEqual((len(rows), problems), (1, []))
        nxt = L.append(self.root, self.session, "bypass", data={})
        self.assertEqual(nxt["seq"], 2)
        rows, problems = self.rows()
        self.assertEqual((len(rows), problems), (2, []))

    def test_unknown_kinds_are_ignored_by_the_fold(self):
        L.append(self.root, self.session, "declared", owner="s:a", data={"claim_kind": "other"})
        L.append(self.root, self.session, "from_the_future", "c1", "s:a", {"x": 1})
        rows, _ = self.rows()
        f = F.fold(rows, 5)
        self.assertEqual(f.claims["c1"].state, "REGISTERED")

    def test_session_id_is_filename_safe(self):
        row = L.append(self.root, "../../evil/x", "bypass", data={})
        self.assertIsNotNone(row)
        for n in os.listdir(L.ledger_dir(self.root)):               # nothing escaped the ledger directory
            self.assertEqual(os.path.dirname(os.path.join(L.ledger_dir(self.root), n)), L.ledger_dir(self.root))
            self.assertNotIn("/", n)
        self.assertFalse(os.path.exists(os.path.join(self.root, "evil")))


class TestLocking(LedgerCase):
    def test_concurrent_appends_keep_unique_seq_and_a_valid_chain(self):
        errs = []

        def work(i):
            for j in range(10):
                if L.append(self.root, self.session, "bypass", data={"i": i, "j": j}) is None:
                    errs.append((i, j))

        ts = [threading.Thread(target=work, args=(i,)) for i in range(4)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        rows, problems = self.rows()
        self.assertEqual(errs, [])
        self.assertEqual(sorted(r["seq"] for r in rows), list(range(1, 41)))
        self.assertEqual(problems, [])

    def test_lock_queue_is_fifo_and_leaves_no_ticket(self):
        path = os.path.join(self.root, "fifo", "lock")
        order = []

        def waiter(i):
            with L._Lock(path, 20):
                order.append(i)

        holder = L._Lock(path, 5)
        holder.__enter__()
        ts = [threading.Thread(target=waiter, args=(i,)) for i in range(3)]
        for t in ts:
            t.start()
            time.sleep(0.05)
        holder.__exit__(None, None, None)
        [t.join(30) for t in ts]
        self.assertEqual(order, [0, 1, 2])
        self.assertEqual(os.listdir(path + ".q"), [])

    def test_stale_ticket_does_not_block_lock(self):
        path = os.path.join(self.root, "stale", "lock")
        os.makedirs(path + ".q")
        stale = os.path.join(path + ".q", "00000000000000000001-1-1")
        open(stale, "w").close()
        old = time.time() - 100
        os.utime(stale, (old, old))
        t0 = time.monotonic()
        with L._Lock(path, 1):
            pass
        self.assertLess(time.monotonic() - t0, 1.0)

    def test_lock_timeout_writes_gap_and_fails_open(self):
        os.makedirs(L.ledger_dir(self.root), exist_ok=True)
        holder = L._Lock(os.path.join(L.ledger_dir(self.root), "sess-1.lock"), 1)
        holder.__enter__()
        try:
            t0 = time.monotonic()
            row = L.append(self.root, self.session, "bypass", data={}, wait=0.2)
            waited = time.monotonic() - t0
        finally:
            holder.__exit__(None, None, None)
        self.assertIsNone(row)
        self.assertLess(waited, 2.0)
        gaps = _read(os.path.join(L.ledger_dir(self.root), "gaps.jsonl"))
        self.assertIn("lock_timeout", gaps)
        self.assertEqual(self.rows()[0], [])

    def test_default_lock_wait_matches_schema(self):
        self.assertEqual(S.const("lock_wait_s"), 3)


class TestTransact(LedgerCase):
    def decide_register(self, label):
        def decide(rows, fold):
            have = [r for r in rows if r["kind"] == "declared" and r["data"].get("label") == label]
            if have:
                return have[0]["claim_id"], []
            return None, [("declared", None, "sess-1:a", {"label": label, "claim_kind": "other"}, 1)]
        return decide

    def test_r57_atomic_decision(self):
        """Registration lookup and append under one lock hold: concurrent registrations of one (owner, label) mint one id."""
        out = []

        def work():
            res, rows = L.transact(self.root, self.session, self.decide_register("A"))
            out.append((res, rows))

        ts = [threading.Thread(target=work) for _ in range(8)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        rows, problems = self.rows()
        self.assertEqual([r["kind"] for r in rows], ["declared"])
        self.assertEqual(problems, [])
        self.assertEqual(sum(1 for res, w in out if res is None and w), 1)           # one writer; the rest found the id
        self.assertEqual({res for res, w in out if res is not None}, {rows[0]["claim_id"]})

    def test_batch_is_contiguous_one_buffer_with_a_valid_chain(self):
        specs = [("declared", None, "sess-1:a", {"label": x}, 1) for x in "abc"]
        res, written = L.transact(self.root, self.session, lambda rows, fold: ("ok", specs))
        self.assertEqual(res, "ok")
        rows, problems = self.rows()
        self.assertEqual([r["seq"] for r in rows], [1, 2, 3])
        self.assertEqual([r["claim_id"] for r in rows], ["c1", "c2", "c3"])
        self.assertEqual(problems, [])

    def test_spooled_gap_and_detected_problem_are_mirrored_once(self):
        L.append(self.root, self.session, "bypass", data={})
        L.append(self.root, self.session, "bypass", data={})
        L._gap(self.root, self.session, "lock_timeout", attempted="declared", claim_id=None)
        L._gap(self.root, "other-session", "lock_timeout", attempted="x")
        path = L.ledger_path(self.root, self.session)
        lines = _read(path).split("\n")
        _write(path, lines[0] + "\n" + lines[1] + "\n")                             # chain intact
        # break the chain in row 2
        rows = [json.loads(x) for x in _read(path).split("\n") if x]
        rows[1]["data"] = {"tampered": 1}
        _write(path, "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows))
        L.transact(self.root, self.session, lambda r, f: (None, []))
        L.transact(self.root, self.session, lambda r, f: (None, []))
        kinds = [r["kind"] for r in self.rows()[0]]
        self.assertEqual(kinds.count("lock_timeout"), 1)
        gaps = [r for r in self.rows()[0] if r["kind"] == "hook_gap"]
        self.assertTrue(any("chain_break" in g["data"].get("problem", "") for g in gaps))
        self.assertEqual(len({g["data"].get("problem") for g in gaps}), len(gaps))   # each problem once
        left = _read(os.path.join(L.ledger_dir(self.root), "gaps.jsonl"))
        self.assertIn("other-session", left)
        self.assertNotIn("sess-1", left)

    def test_every_key_a_library_row_carries_is_listed_in_event_data(self):
        """Plan 2 (event matrix): the data fields of every library-written row are the schema's `event_data`; the row
        field `claim_id` is not data; every gap kind written is in `hook_gap_kinds`."""
        L.append(self.root, self.session, "bypass", data={"kind": "reg", "source": "env", "value": "S1:1"})
        L._gap(self.root, self.session, "lock_timeout", attempted="declared", claim_id="c9")
        L._gap(self.root, self.session, "append_error", attempted="transact", error="OSError")
        L.transact(self.root, self.session, lambda r, f: (None, []))
        rows = self.rows()[0]
        self.assertEqual({r["kind"] for r in rows}, {"bypass", "lock_timeout", "hook_gap"})
        for r in rows:
            self.assertLessEqual(set(r["data"]), set(S.schema()["event_data"][r["kind"]]), r)
        lock = [r for r in rows if r["kind"] == "lock_timeout"][0]
        self.assertEqual((lock["claim_id"], lock["data"]), ("c9", {"attempted": "declared"}))
        for r in rows:
            if r["kind"] == "hook_gap":
                self.assertIn(r["data"]["kind"], S.schema()["hook_gap_kinds"])

    def test_decide_failure_fails_open_and_restores_the_spool(self):
        L._gap(self.root, self.session, "lock_timeout", attempted="declared")

        def boom(rows, fold):
            raise RuntimeError("x")
        self.assertEqual(L.transact(self.root, self.session, boom), (None, None))
        self.assertEqual(self.rows()[0], [])
        self.assertIn("lock_timeout", _read(os.path.join(L.ledger_dir(self.root), "gaps.jsonl")))


class TestFoldProblemsReachTheLedger(LedgerCase):
    def test_unknown_version_row_is_spooled_as_hook_gap_once(self):
        L.append(self.root, self.session, "declared", owner="sess-1:a", data={"claim_kind": "other"}, at=0)
        path = L.ledger_path(self.root, self.session)
        rows = [json.loads(x) for x in _read(path).split("\n") if x]
        newer = {k: v for k, v in rows[0].items() if k != "h"}
        newer.update({"seq": 2, "v": S.schema()["schema_version"] + 1, "kind": "declared", "claim_id": "c2", "prev": rows[0]["h"]})
        newer["h"] = L._hash(newer["prev"], {k: v for k, v in newer.items() if k != "h"})
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(newer, sort_keys=True, separators=(",", ":")) + "\n")
        L._write_anchor(self.root, self.session, newer)
        for _ in range(2):
            L.transact(self.root, self.session, lambda r, f: (None, []))
        gaps = [r["data"]["problem"] for r in self.rows()[0] if r["kind"] == "hook_gap"]
        self.assertEqual(gaps, ["unknown_version:seq2"])                             # once, with the row identity


class TestRootResolver(unittest.TestCase):
    def test_env_wins_and_worktree_dir_owns_its_ledger(self):
        with tempfile.TemporaryDirectory() as td:
            main = os.path.join(td, "main"); wt = os.path.join(td, "main--task", "sub")
            os.makedirs(os.path.join(main, ".laiath")); os.makedirs(os.path.join(td, "main--task", ".laiath")); os.makedirs(wt)
            old = os.environ.pop("CLAUDE_PROJECT_DIR", None)
            try:
                self.assertEqual(L.project_root(wt), os.path.join(td, "main--task"))
                os.environ["CLAUDE_PROJECT_DIR"] = main
                self.assertEqual(L.project_root(wt), main)
            finally:
                os.environ.pop("CLAUDE_PROJECT_DIR", None)
                if old is not None:
                    os.environ["CLAUDE_PROJECT_DIR"] = old


class TestHeadlessContract(unittest.TestCase):
    def test_is_headless_matches_the_existing_gate_contract(self):
        self.assertTrue(L.is_headless({"LAIATH_HEADLESS_GOAL": "1"}))
        self.assertFalse(L.is_headless({"LAIATH_HEADLESS_GOAL": "0"}))
        self.assertFalse(L.is_headless({}))
        with open(os.path.join(HOOKS_DIR, "headless-main-gate.py"), encoding="utf-8") as f:
            gate = f.read()
        # the gate's own helper reads the same variable with the same comparison
        self.assertIn('os.environ.get("LAIATH_HEADLESS_GOAL") == "1"', gate)


class TestKillSwitch(LedgerCase):
    def off(self, slice_name="S1", now=1000.0, env=None):
        return L.kill_switch(self.root, self.session, slice_name, now, env or {})

    def kinds(self):
        return [(r["kind"], r["data"]) for r in self.rows()[0]]

    def test_r59_per_slice_versus_global_and_expiry_window(self):
        self.assertEqual(self.off(env={"CLAIM_GATE_BYPASS": "S1:2000"})[0], True)
        self.assertEqual(self.off("S2", env={"CLAIM_GATE_BYPASS": "S1:2000"})[0], False)
        self.assertEqual(self.off("S3", env={"CLAIM_GATE_BYPASS": "*:2000"})[0], True)

    def test_r59_malformed_and_too_far_are_invalid_and_recorded_once_but_expired_is_silent(self):
        far = 1000 + S.const("kill_switch_max_ahead_s") + 1
        for val in ("S1:abc", f"S1:{far}", ":2000", "S1:abc", "S1:abc"):
            self.assertFalse(self.off(env={"CLAIM_GATE_BYPASS": val})[0], val)
        invalid = [d for k, d in self.kinds() if k == "bypass" and d["kind"] == "flag-invalid"]
        self.assertEqual(len(invalid), 3)            # one row per distinct flag value, not per call
        before = len(self.kinds())
        for val in ("S1:999", "S1:1000", "*:5"):      # EXPIRED (well formed, expiry passed): ignored, no row
            self.assertFalse(self.off(env={"CLAIM_GATE_BYPASS": val})[0], val)
        self.assertEqual(len(self.kinds()), before)

    def test_r59_a_missing_expiry_is_invalid_and_recorded_once(self):
        """A value with no expiry (`S1`, `S1:`) is INVALID like any malformed value: the gate stays on and one
        `bypass(flag-invalid)` row per distinct value is written (R8-B-21, missing-expiry case)."""
        for val in ("S1", "S1:", "S1", "S1:"):
            self.assertFalse(self.off(env={"CLAIM_GATE_BYPASS": val})[0], val)
        invalid = sorted(d["value"] for k, d in self.kinds() if k == "bypass" and d["kind"] == "flag-invalid")
        self.assertEqual(invalid, ["S1", "S1:"])

    def test_r57_once_rows_are_atomic_under_concurrent_hooks(self):
        # R57 for the pre-check rows: read, check and append share one lock hold, so racing hooks write one row
        import threading
        env = {"CLAIM_GATE_BYPASS": "S1:2000"}
        bad = {"CLAIM_GATE_BYPASS": "S1:abc"}
        errs = []

        def run(e):
            try:
                L.kill_switch(self.root, self.session, "S1", 1000.0, e)
            except Exception as ex:               # pragma: no cover
                errs.append(ex)
        ts = [threading.Thread(target=run, args=(env if i % 2 else bad,)) for i in range(16)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(errs, [])
        kinds = [(k, d.get("value")) for k, d in self.kinds()]
        self.assertEqual(kinds.count(("flag_off", "S1:2000")), 1)
        self.assertEqual(kinds.count(("bypass", "S1:abc")), 1)

    def test_r57_kill_switch_specs_is_pure_and_dedupes_inside_one_decision(self):
        off, why, wanted = L.kill_switch_eval(self.root, "S1", 1000.0, {"CLAIM_GATE_BYPASS": "S1:2000"})
        self.assertEqual((off, why), (True, "env"))
        self.assertEqual(self.rows()[0], [])                              # evaluation wrote nothing
        specs = L.kill_switch_specs([], wanted + wanted)
        self.assertEqual([s[0] for s in specs], ["flag_off"])
        self.assertEqual(L.kill_switch_specs([{"kind": "flag_off", "data": wanted[0][1]}], wanted), [])

    def test_r59_flag_off_recorded_once_and_there_is_no_use_cap(self):
        env = {"CLAIM_GATE_BYPASS": "S1:2000"}
        for _ in range(6):
            self.assertTrue(self.off(env=env)[0])
        self.assertEqual(len([1 for k, _ in self.kinds() if k == "flag_off"]), 1)
        data = [d for k, d in self.kinds() if k == "flag_off"][0]
        self.assertEqual(sorted(data), sorted(S.schema()["event_data"]["flag_off"]))        # one key list, no actor
        self.assertEqual(sorted(data), ["slice", "source", "value"])

    def test_r59_kill_switch_bounds(self):
        far = 1000 + S.const("kill_switch_max_ahead_s")
        self.assertTrue(self.off(env={"CLAIM_GATE_BYPASS": f"S1:{far}"})[0])                # exactly 4 h ahead: honoured
        for val in (":2000", "2000", f"S1:{far + 1}", "S1:999", "Sx:2000", "S1:nan", "*:inf"):
            self.assertFalse(self.off("S1", env={"CLAIM_GATE_BYPASS": val})[0], val)        # slice-less or out of bounds
        for tok in ("claim-dispatch-gate", "S10", "S-1", "S8", "S9"):                 # only the schema's slice ids and `*`
            self.assertFalse(L.kill_switch(self.root, self.session, tok, 1000.0, {"CLAIM_GATE_BYPASS": f"{tok}:2000"})[0], tok)
        for tok in S.schema()["slice_ids"]:
            self.assertTrue(self.off(tok, env={"CLAIM_GATE_BYPASS": f"{tok}:2000"})[0], tok)

    def test_r59_file_switch_is_global_and_bounded(self):
        p = os.path.join(self.root, ".laiath", ".claim-gates-off")
        _write(p, "*:2000\n")
        self.assertTrue(self.off("S5")[0])
        _write(p, "S1:2000\n")
        self.assertTrue(self.off("S1")[0])
        self.assertFalse(self.off("S5")[0])                                  # per-slice line does not switch other slices
        _write(p, "2000")
        self.assertFalse(self.off("S5")[0])                                  # slice-less file value is ignored
        _write(p, "*:%d" % (1000 + S.const("kill_switch_max_ahead_s") + 5))
        self.assertFalse(self.off("S5")[0])


class TestOpenRound(LedgerCase):
    def setUp(self):
        super().setUp()
        self.owner = "sess-1:a"

    def declare(self):
        return L.append(self.root, self.session, "declared", owner=self.owner, data={"claim_kind": "other"}, at=0)["claim_id"]

    def test_idempotent_and_single_count(self):
        c = self.declare()
        self.assertEqual(L.open_round(self.root, self.session, c, 1, now=1), "opened")
        self.assertEqual(L.open_round(self.root, self.session, c, 1, now=2), "exists")
        f = F.fold(self.rows()[0], 3)
        self.assertEqual(f.rounds_by_owner[self.owner], 1)

    def test_round_cap_refuses_without_writing_ceiling_row(self):
        cap = S.const("C4_rounds_per_owner")
        for i in range(cap):
            c = self.declare()
            self.assertEqual(L.open_round(self.root, self.session, c, 1, now=i + 1), "opened")
        c = self.declare()
        self.assertEqual(L.open_round(self.root, self.session, c, 1, now=50), "round_cap")
        f = F.fold(self.rows()[0], 51)
        self.assertEqual((f.claims[c].state, f.claims[c].cause), ("REGISTERED", ""))
        self.assertEqual([r for r in self.rows()[0] if r["kind"] == "ceiling"], [])

    def test_unknown_claim(self):
        self.assertEqual(L.open_round(self.root, self.session, "nope", 1, now=1), "unknown")

    def test_round_cap_is_idempotent_with_no_row_written(self):
        cap = S.const("C4_rounds_per_owner")
        for i in range(cap):
            L.open_round(self.root, self.session, self.declare(), 1, now=i + 1)
        c = self.declare()
        self.assertEqual([L.open_round(self.root, self.session, c, 1, now=50 + i) for i in range(3)], ["round_cap"] * 3)
        self.assertEqual(len([r for r in self.rows()[0] if r["kind"] == "ceiling"]), 0)
        self.assertEqual(F.fold(self.rows()[0], 60).claims[c].state, "REGISTERED")

    def test_round_two_has_no_row_and_the_library_never_opens_it(self):
        c = self.declare()
        L.open_round(self.root, self.session, c, 1, now=1)
        for i, v in enumerate(["INSUFFICIENT"] * 3):
            L.append(self.root, self.session, "verdict", c, self.owner,
                     {"round": 1, "revision": 1, "seat": f"s{i}", "verdict": v, "prompt_ok": True}, at=2 + i)
        f = F.fold(self.rows()[0], 10)
        self.assertEqual((f.claims[c].state, f.claims[c].round), ("PENDING", 2))               # derived by the fold
        self.assertEqual(L.plan_open_round(f, c, 2, 100.0), ("exists", []))                    # nothing to write for round 2
        self.assertEqual(L.open_round(self.root, self.session, c, 2, now=100), "exists")
        self.assertEqual(L.plan_open_round(f, c, 3, 100.0), ("refused", []))
        self.assertEqual([r["data"].get("round") for r in self.rows()[0] if r["kind"] == "dispatched"], [1])

    def test_r57_second_dispatch_is_marked_and_concurrent_callers_open_one_round(self):
        c = self.declare()
        out = []
        ts = [threading.Thread(target=lambda: out.append(L.open_round(self.root, self.session, c, 1, now=1, second=True)))
              for _ in range(8)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(sorted(out), ["exists"] * 7 + ["opened"])                   # one writer under the lock (R57)
        rows = [r for r in self.rows()[0] if r["kind"] == "dispatched"]
        self.assertEqual([r["data"] for r in rows], [{"round": 1, "second": True}])
        self.assertEqual(F.fold(self.rows()[0], 3).rounds_by_owner[self.owner], 1)

    def test_r57_concurrent_callers_never_pass_the_c4_cap(self):
        cap = S.const("C4_rounds_per_owner")
        ids = [self.declare() for _ in range(cap + 4)]
        out = []
        ts = [threading.Thread(target=lambda c=c: out.append(L.open_round(self.root, self.session, c, 1, now=1))) for c in ids]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual((out.count("opened"), out.count("round_cap")), (cap, 4))
        self.assertEqual([r for r in self.rows()[0] if r["kind"] == "ceiling"], [])


class TestP1RefundOnPass(LedgerCase):
    """P1: a claim that reaches PASS gives back the rounds it charged to its owner, once; the C4 cap bounds unverified work only."""

    def setUp(self):
        super().setUp()
        self.owner = "sess-1:a"
        self.at = 0

    def _tick(self):
        self.at += 1
        return self.at

    def declare(self):
        return L.append(self.root, self.session, "declared", owner=self.owner, data={"claim_kind": "other"}, at=self._tick())["claim_id"]

    def verdicts(self, c, rnd, verdict, seats=2):
        for i in range(seats):
            L.append(self.root, self.session, "verdict", c, self.owner,
                     {"round": rnd, "revision": 1, "seat": f"r{rnd}s{i}", "verdict": verdict, "prompt_ok": True}, at=self._tick())

    def fold(self):
        return F.fold(self.rows()[0], self.at + 1)

    def test_nine_claims_each_passed_in_turn_never_reach_round_cap(self):
        cap = S.const("C4_rounds_per_owner")
        ids = []
        for _ in range(cap + 1):
            c = self.declare()
            self.assertEqual(L.open_round(self.root, self.session, c, 1, now=self._tick()), "opened", c)
            self.verdicts(c, 1, "CONFIRM")
            ids.append(c)
        f = self.fold()
        self.assertEqual([f.claims[c].state for c in ids], ["PASS"] * (cap + 1))
        self.assertEqual(f.rounds_by_owner[self.owner], 0)                           # every PASS gave its round back
        self.assertEqual([r for r in self.rows()[0] if r["kind"] == "ceiling"], [])
        c = self.declare()                                                           # claim 10: the owner is far from the cap
        self.assertEqual(L.open_round(self.root, self.session, c, 1, now=self._tick()), "opened")
        self.assertEqual(self.fold().claims[c].state, "PENDING")

    def test_the_ninth_claim_is_pending_when_the_first_eight_passed(self):
        cap = S.const("C4_rounds_per_owner")
        for _ in range(cap):
            c = self.declare()
            L.open_round(self.root, self.session, c, 1, now=self._tick())
            self.verdicts(c, 1, "CONFIRM")
        c = self.declare()
        self.assertEqual(L.open_round(self.root, self.session, c, 1, now=self._tick()), "opened")
        f = self.fold()
        self.assertEqual((f.claims[c].state, f.claims[c].cause), ("PENDING", ""))         # round 1 opened, no round_cap

    def test_the_cap_still_bounds_nine_claims_that_are_refuted_or_open(self):
        cap = S.const("C4_rounds_per_owner")
        for i in range(cap):
            c = self.declare()
            L.open_round(self.root, self.session, c, 1, now=self._tick())
            if i % 2 == 0:
                self.verdicts(c, 1, "REFUTE")                                        # a REFUTE gives nothing back; the odd ones stay PENDING
        c = self.declare()
        self.assertEqual(L.open_round(self.root, self.session, c, 1, now=self._tick()), "round_cap")
        f = self.fold()
        self.assertEqual(f.rounds_by_owner[self.owner], cap)
        self.assertEqual((f.claims[c].state, f.claims[c].cause), ("REGISTERED", ""))
        self.assertEqual([r for r in self.rows()[0] if r["kind"] == "ceiling"], [])

    def test_a_claim_that_passes_in_round_two_refunds_both_charges_once(self):
        c = self.declare()
        L.open_round(self.root, self.session, c, 1, now=self._tick())
        self.verdicts(c, 1, "INSUFFICIENT", seats=3)                                 # no quorum: the fold derives round 2
        L.append(self.root, self.session, "reviewer_launched", c, self.owner,
                 {"round": 2, "revision": 1, "launcher": "d1", "vote": True}, at=self._tick())      # round 2 pays at the first vote launch
        f = self.fold()
        self.assertEqual((f.claims[c].state, f.claims[c].round, f.rounds_by_owner[self.owner]), ("PENDING", 2, 2))
        self.assertEqual(f.claims[c].charged, 2)
        self.verdicts(c, 2, "CONFIRM")
        f = self.fold()
        self.assertEqual((f.claims[c].state, f.rounds_by_owner[self.owner]), ("PASS", 0))     # both charges came back, not one
        c2 = self.declare()
        L.open_round(self.root, self.session, c2, 1, now=self._tick())
        self.assertEqual(self.fold().rounds_by_owner[self.owner], 1)                 # a later claim pays its own round on top of 0

    def test_a_late_confirm_on_a_passed_claim_does_not_refund_a_second_time(self):
        c = self.declare()
        L.open_round(self.root, self.session, c, 1, now=self._tick())
        self.verdicts(c, 1, "CONFIRM")
        c2 = self.declare()
        L.open_round(self.root, self.session, c2, 1, now=self._tick())
        self.verdicts(c2, 1, "CONFIRM", seats=3)                                     # a late third CONFIRM on a PASS claim
        f = self.fold()
        self.assertEqual((f.claims[c].state, f.claims[c2].state, f.rounds_by_owner[self.owner]), ("PASS", "PASS", 0))

    def test_the_telemetry_shape_of_14_claims_ends_with_no_round_cap(self):
        # c1, c2, c4 to c8 pass; c3 never passes (the telemetry run deferred it; a deferred claim refunds nothing, as a REFUTE does not);
        # then c9 to c14 are declared and dispatched one by one with a quorum PASS
        ids = [self.declare() for _ in range(8)]
        for i, c in enumerate(ids):
            L.open_round(self.root, self.session, c, 1, now=self._tick())
            self.verdicts(c, 1, "REFUTE" if i == 2 else "CONFIRM")
        later = []
        for _ in range(6):
            c = self.declare()
            later.append(c)
            self.assertEqual(L.open_round(self.root, self.session, c, 1, now=self._tick()), "opened", c)
            self.verdicts(c, 1, "CONFIRM")
        f = self.fold()
        self.assertEqual(len(ids) + len(later), 14)
        self.assertEqual([f.claims[c].state for c in later], ["PASS"] * 6)
        self.assertEqual(f.rounds_by_owner[self.owner], 1)                           # only the unverified c3 still holds its round
        self.assertEqual([c for c, v in f.claims.items() if v.state == "ORPHANED"], [])
        self.assertEqual([r for r in self.rows()[0] if r["kind"] == "ceiling"], [])


class TestRound13Ledger(LedgerCase):
    """Round 13: K5 (a chain break reaches the decision), kill switch order of checks, K8 (the readers skip what the
    fold skips)."""

    def _tamper(self):
        L.append(self.root, self.session, "bypass", data={"kind": "a"})
        L.append(self.root, self.session, "bypass", data={"kind": "b"})
        path = L.ledger_path(self.root, self.session)
        _write(path, _read(path).replace('"kind":"a"', '"kind":"z"'))

    def test_k5_transact_hands_the_ledger_problems_to_the_decision_and_a_chain_break_fails_open(self):
        seen = []

        def decide(rows, fold):
            seen.append((list(fold.ledger_problems), L.fails_open(fold)))
            return None, []
        L.transact(self.root, self.session, decide)
        self.assertEqual(seen, [([], False)])
        self._tamper()
        L.transact(self.root, self.session, decide)
        problems, open_ = seen[-1]
        self.assertTrue(any(p.startswith("chain_break") for p in problems), problems)
        self.assertTrue(open_)
        gaps = [r["data"].get("problem") for r in self.rows()[0] if r["kind"] == "hook_gap"]
        self.assertTrue(any(str(g).startswith("chain_break") for g in gaps))        # recorded and surfaced as well

    def test_k5_the_fail_open_problems_are_a_listed_subset_of_the_ledger_problems(self):
        sch = S.schema()
        self.assertEqual(sch["ledger_fail_open"], ["chain_break"])
        self.assertLessEqual(set(sch["ledger_fail_open"]), set(sch["ledger_problems"]))

    def test_k5_other_ledger_problems_are_recorded_only_the_decision_stays_on(self):
        L.append(self.root, self.session, "bypass", data={"kind": "a"})
        L.append(self.root, self.session, "bypass", data={"kind": "b"})
        path = L.ledger_path(self.root, self.session)
        _write(path, _read(path).splitlines()[0] + "\n")                              # truncation: anchor_mismatch only
        got = []
        L.transact(self.root, self.session, lambda rows, fold: (got.append((list(fold.ledger_problems), L.fails_open(fold))), []))
        self.assertEqual(got, [(["anchor_mismatch"], False)])

    def test_x13_an_invalid_kill_switch_value_is_invalid_even_when_its_number_is_in_the_past(self):
        """INVALID = malformed, slice-less, unknown slice, non-finite or too-far expiry; EXPIRED is a WELL FORMED value
        whose expiry has passed. The validity checks come first (round 13: `S1:-inf` and `S9:5` were silently EXPIRED)."""
        for val in ("S1:-inf", "S9:5", ":5", "bogus:1", "S1:nan", "S1:inf", "S1:-1e999"):
            off, why, wanted = L.kill_switch_eval(self.root, "S1", 1000.0, {"CLAIM_GATE_BYPASS": val})
            self.assertEqual((off, [w[1]["kind"] for w in wanted]), (False, ["flag-invalid"]), val)
        for val in ("S1:999", "*:5", "S4:1000"):                                       # well formed and past: EXPIRED, silent
            self.assertEqual(L.kill_switch_eval(self.root, "S1", 1000.0, {"CLAIM_GATE_BYPASS": val}), (False, "", []), val)

    def test_k8_the_gap_drain_and_the_once_check_skip_malformed_rows(self):
        bad = [{"kind": "hook_gap", "data": 5}, {"kind": "hook_gap", "data": [1]}, {"v": 99, "kind": "hook_gap",
               "data": {"problem": "p1"}}, {"kind": "flag_off", "data": "x"}, {"kind": 5}]
        specs, _restore = L._drain(self.root, self.session, bad, ["p1"])
        self.assertEqual([s[3] for s in specs], [{"problem": "p1"}])                  # the newer row is no record of p1
        self.assertEqual(L.kill_switch_specs(bad, [("flag_off", {"slice": "S1", "value": "v"}, ("S1", "v"))]),
                         [("flag_off", None, None, {"slice": "S1", "value": "v"}, None)])


class TestRound14Ledger(LedgerCase):
    """Round 14: M6 (the round opener only opens a REGISTERED claim), M3 (a forged non-int seq is a chain problem)."""

    def _states(self):
        decl = lambda cid: {"v": 1, "seq": 1, "at": 0, "kind": "declared", "claim_id": cid, "owner": "s:a",
                            "data": {"claim_kind": "other", "text": cid}}
        out = {}
        out["REGISTERED"] = F.fold([decl("c1")], 1)
        out["ORPHANED"] = F.fold([decl("c1")], S.const("T1_idle_s") + 5)
        rows = [decl("c1"), {"v": 1, "seq": 2, "at": 1, "kind": "dispatched", "claim_id": "c1", "owner": "s:a", "data": {"round": 1}}]
        for i, v in enumerate(("REFUTE", "REFUTE")):
            rows.append({"v": 1, "seq": 3 + i, "at": 2 + i, "kind": "verdict", "claim_id": "c1", "owner": "s:a",
                         "data": {"round": 1, "revision": 1, "seat": f"x{i}", "verdict": v, "prompt_ok": True}})
        out["FAIL"] = F.fold(rows, 10)
        out["PASS"] = F.fold(rows[:2] + [dict(r, data=dict(r["data"], verdict="CONFIRM")) for r in rows[2:]], 10)
        out["PENDING"] = F.fold(rows[:2], 3)
        out["AWAITING_MAIN"] = F.fold([decl("c1"), {"v": 1, "seq": 2, "at": 1, "kind": "rev_exhausted", "claim_id": "c1",
                                                    "owner": "s:a", "data": {"revision": 1}}], 3)
        return out

    def test_m6_plan_open_round_ignores_a_claim_that_is_not_registered(self):
        st = self._states()
        self.assertEqual({k: v.claims["c1"].state for k, v in st.items()},
                         {"REGISTERED": "REGISTERED", "ORPHANED": "ORPHANED", "FAIL": "FAIL", "PASS": "PASS", "PENDING": "PENDING",
                          "AWAITING_MAIN": "AWAITING_MAIN"})
        self.assertEqual(L.plan_open_round(st["REGISTERED"], "c1", 1, 5)[0], "opened")
        for name in ("ORPHANED", "AWAITING_MAIN"):                  # never dispatched, not REGISTERED: nothing to open
            self.assertEqual(L.plan_open_round(st[name], "c1", 1, 5), ("ignored", []), name)      # no dispatched row
        for name in ("PENDING", "FAIL", "PASS"):                     # round 1 already has its row: idempotent, as before
            self.assertEqual(L.plan_open_round(st[name], "c1", 1, 5), ("exists", []), name)
        self.assertEqual(L.plan_open_round(st["REGISTERED"], "nope", 1, 5), ("unknown", []))

    def test_m6_open_round_on_an_orphaned_claim_writes_nothing_and_round_cap_refuses_without_rows(self):
        cid = L.append(self.root, self.session, "declared", owner="sess-1:a", data={"claim_kind": "other"}, at=0)["claim_id"]
        before = len(self.rows()[0])
        self.assertEqual(L.open_round(self.root, self.session, cid, 1, now=S.const("T1_idle_s") + 5), "ignored")
        self.assertEqual(len(self.rows()[0]), before)
        cap = S.const("C4_rounds_per_owner")
        ids = [L.append(self.root, "s2", "declared", owner="s2:a", data={"claim_kind": "other"}, at=0)["claim_id"] for _ in range(cap + 1)]
        for c in ids[:cap]:
            self.assertEqual(L.open_round(self.root, "s2", c, 1, now=1), "opened")
        n_before = len(L.read_rows(self.root, "s2")[0])
        self.assertEqual(L.open_round(self.root, "s2", ids[cap], 1, now=2), "round_cap")
        self.assertEqual(L.open_round(self.root, "s2", ids[cap], 1, now=3), "round_cap")    # repeat: still refused, no row
        self.assertEqual(len(L.read_rows(self.root, "s2")[0]), n_before)
        # replay-compat: an explicit old `ceiling` row still replays as ORPHANED("ceiling") and open_round returns "ceiling"
        hist = L.append(self.root, "s3", "declared", owner="s3:a", data={"claim_kind": "other"}, at=0)["claim_id"]
        L.append(self.root, "s3", "ceiling", hist, "s3:a", {"round": 1}, at=1)
        f_hist = F.fold(L.read_rows(self.root, "s3")[0], 2)
        self.assertEqual((f_hist.claims[hist].state, f_hist.claims[hist].cause), ("ORPHANED", "ceiling"))
        self.assertEqual(L.open_round(self.root, "s3", hist, 1, now=3), "ceiling")

    def test_m3_a_forged_non_int_seq_is_a_chain_break_and_never_raises(self):
        good = L.append(self.root, self.session, "bypass", data={"kind": "a"})
        path = L.ledger_path(self.root, self.session)
        for seq in (None, "x", 1.5, True, [1], {"a": 1}):
            forged = {"v": 1, "seq": seq, "at": 1, "kind": "bypass", "data": {}, "prev": good["h"]}
            forged["h"] = L._hash(forged["prev"], forged)
            _write(path, _read(path).splitlines()[0] + "\n" + L._canon(forged) + "\n")
            rows, problems = self.rows()                                         # must not raise
            self.assertEqual([r["seq"] for r in rows], [1], seq)                  # the forged row is not a usable row
            self.assertTrue(any(p.startswith("chain_break") for p in problems), (seq, problems))
            seen = []
            L.transact(self.root, self.session, lambda rows_, fold: (seen.append(L.fails_open(fold)), []))
            self.assertEqual(seen, [True], seq)                                   # reaches the decision: the gates fail open
            gaps = [r["data"].get("problem") for r in self.rows()[0] if r["kind"] == "hook_gap"]
            self.assertTrue(any(str(g).startswith("chain_break") for g in gaps), (seq, gaps))     # and is mirrored
            _write(path, _read(path).splitlines()[0] + "\n")
            _write(os.path.join(L.ledger_dir(self.root), self.session + ".anchor"), json.dumps({"seq": 1, "h": good["h"]}))


class TestRound15Ledger(LedgerCase):
    """Round 15, N6: an unreadable session id never reaches a shared `nosession` ledger or the owner `None:main`."""

    BAD = (None, "", "  ", 5, ["s"], {"a": 1}, True)

    def _gaps(self):
        p = os.path.join(L.ledger_dir(self.root), "gaps.jsonl")
        return [json.loads(x) for x in _read(p).splitlines() if x] if os.path.exists(p) else []

    def test_n6_no_path_and_no_owner_for_an_unreadable_session(self):
        for bad in self.BAD:
            self.assertFalse(L.session_ok(bad), bad)
            with self.assertRaises(L.SessionUnreadable):
                L.ledger_path(self.root, bad)
            with self.assertRaises(L.SessionUnreadable):
                L.owner_key(bad)
            self.assertEqual(L.read_rows(self.root, bad), ([], []))
        self.assertTrue(L.session_ok("s1"))
        self.assertEqual(L.owner_key("s1", "ag"), "s1:ag")

    def test_n6_writers_fail_open_and_record_a_gap_with_what(self):
        for bad in self.BAD:
            self.assertIsNone(L.append(self.root, bad, "declared", owner="x", data={"claim_kind": "other"}), bad)
            self.assertEqual(L.transact(self.root, bad, lambda rows, fold: ("x", [("bypass", None, None, {}, None)])),
                             (None, None), bad)
            self.assertEqual(L.open_round(self.root, bad, "c1", 1), "gap")
            L.kill_switch(self.root, bad, "S1", env={"CLAIM_GATE_BYPASS": "S1:1"})
        gaps = self._gaps()
        self.assertTrue(gaps and all((g["kind"], g["what"], g["session"]) == ("field_unreadable", "session_id", None)
                                     for g in gaps), gaps)
        self.assertIn("session_id", S.schema()["unreadable_fields"])
        left = [f for f in os.listdir(L.ledger_dir(self.root)) if f != "gaps.jsonl"]
        self.assertEqual(left, [])                                                    # no `nosession.*` file of any kind
        self.assertIsNotNone(L.append(self.root, "s1", "bypass", data={"kind": "a"}))      # a real session still works
        self.assertEqual(len(L.read_rows(self.root, "s1")[0]), 1)
        L.transact(self.root, "s1", lambda rows, fold: (None, []))
        self.assertTrue(all(r["kind"] != "hook_gap" for r in L.read_rows(self.root, "s1")[0]))   # not drained into s1

    def test_n6_a_field_gap_of_a_readable_session_is_drained_as_a_hook_gap_with_what(self):
        L.unreadable(self.root, "s1", "tool_use_id")
        L.transact(self.root, "s1", lambda rows, fold: (None, []))
        gap = [r for r in L.read_rows(self.root, "s1")[0] if r["kind"] == "hook_gap"]
        self.assertEqual([(g["data"]["kind"], g["data"]["what"]) for g in gap], [("field_unreadable", "tool_use_id")])

    def test_n6_the_call_id_is_the_tool_use_id_or_none(self):
        self.assertEqual(L.call_id({"tool_use_id": "toolu_1"}), "toolu_1")
        for bad in ({}, {"tool_use_id": None}, {"tool_use_id": ""}, {"tool_use_id": 7}, None, []):
            self.assertIsNone(L.call_id(bad), bad)
        self.assertIn("tool_use_id", S.schema()["unreadable_fields"])


class TestRound16Ledger(LedgerCase):
    """Round 16, P1 (R16-B-1): a last line that is complete JSON but lacks its newline is kept and chained to; only an
    unparseable tail is cut. Plus the bound of the unreadable-field gap (suspicion 1 of the reviewer)."""

    def _strip_final_newline(self):
        path = L.ledger_path(self.root, self.session)
        raw = open(path, "rb").read()
        self.assertTrue(raw.endswith(b"\n"))
        with open(path, "wb") as f:
            f.write(raw[:-1])
        return path

    def test_p1_a_complete_last_line_without_a_newline_is_kept_and_the_next_row_chains_to_it(self):
        for how in ("append", "transact"):
            self.setUp()
            L.append(self.root, self.session, "declared", owner="s:a", data={"claim_kind": "other"})
            L.append(self.root, self.session, "bypass", data={"kind": "x"})
            self._strip_final_newline()
            rows, problems = self.rows()
            self.assertEqual((len(rows), problems), (2, []), how)                       # read keeps it (as before)
            if how == "append":
                nxt = L.append(self.root, self.session, "bypass", data={"kind": "y"})
            else:
                _, written = L.transact(self.root, self.session, lambda r, f: (None, [("bypass", None, None, {"kind": "y"}, None)]))
                nxt = written[0]
            self.assertEqual(nxt["seq"], 3, how)
            rows, problems = self.rows()
            self.assertEqual((len(rows), problems), (3, []), (how, problems))             # no chain_break, no seq_gap
            self.assertEqual([r["seq"] for r in rows], [1, 2, 3])
            self.assertFalse(L.fails_open(F.fold(rows, 5)))
            self.assertEqual(_read(L.ledger_path(self.root, self.session)).count("\n"), 3)   # one row per line
            self._td.cleanup()

    def test_p1_only_an_unparseable_tail_is_cut(self):
        L.append(self.root, self.session, "declared", owner="s:a", data={"claim_kind": "other"})
        path = L.ledger_path(self.root, self.session)
        for tail in ('{"v":1,"seq":2,"kind":"disp', '{"seq":2}', "null", "[1]", "  "):   # not a row: no `h`, or not an object
            with open(path, "a", encoding="utf-8") as f:
                f.write(tail)
            rows, problems = self.rows()
            self.assertEqual((len(rows), problems), (1, []), tail)
            nxt = L.append(self.root, self.session, "bypass", data={"kind": "k"})
            self.assertEqual(nxt["seq"], 2, tail)
            rows, problems = self.rows()
            self.assertEqual((len(rows), problems), (2, []), tail)
            with open(path, "rb") as f:                                                    # restore the one-row ledger
                lines = f.read().split(b"\n")
            with open(path, "wb") as f:
                f.write(lines[0] + b"\n")
            L._write_anchor(self.root, self.session, self.rows()[0][0])

    def _gaps(self):
        p = os.path.join(L.ledger_dir(self.root), "gaps.jsonl")
        return [json.loads(x) for x in _read(p).splitlines() if x] if os.path.exists(p) else []

    def test_s1_an_unreadable_field_adds_one_spool_line_per_field_however_often_it_recurs(self):
        for _ in range(30):
            for what in ("session_id", "agent_type", "tool_use_id", "skill_args"):
                L.unreadable(self.root, None if what == "session_id" else "s1", what)
        got = sorted(((g["session"] or ""), g["what"]) for g in self._gaps())
        self.assertEqual(got, [("", "session_id"), ("s1", "agent_type"), ("s1", "skill_args"), ("s1", "tool_use_id")])
        L.transact(self.root, "s1", lambda rows, fold: (None, []))                          # drained: one hook_gap each
        mirrors = [r["data"]["what"] for r in L.read_rows(self.root, "s1")[0] if r["kind"] == "hook_gap"]
        self.assertEqual(sorted(mirrors), ["agent_type", "skill_args", "tool_use_id"])
        for _ in range(10):                                                                 # and later calls add nothing
            L.unreadable(self.root, "s1", "tool_use_id")
            L.transact(self.root, "s1", lambda rows, fold: (None, []))
        mirrors = [r["data"]["what"] for r in L.read_rows(self.root, "s1")[0] if r["kind"] == "hook_gap"]
        self.assertEqual(sorted(mirrors), ["agent_type", "skill_args", "tool_use_id"])
        self.assertEqual(self._gaps(), [g for g in self._gaps() if g["session"] is None])   # only the null-session line stays
        self.assertEqual(len(self._gaps()), 1)

    def test_s1_the_observer_hook_with_no_session_id_cannot_grow_the_spool(self):
        import subprocess
        hook = os.path.join(HOOKS_DIR, "claim-write-observer.py")
        for _ in range(6):
            subprocess.run([sys.executable, hook], input=json.dumps({"tool_name": "Agent", "tool_input": {}, "cwd": self.root}),
                           text=True, capture_output=True, env=dict(os.environ, CLAUDE_PROJECT_DIR=self.root), check=True)
        self.assertEqual([(g["kind"], g["what"], g["session"]) for g in self._gaps()], [("field_unreadable", "session_id", None)])


class TestRound17Ledger(LedgerCase):
    """Round 17, Q3 (R17-C-5): `open_round` and `kill_switch` open their own `transact`; called from inside a decide function
    they are refused at once (the lock is held by the same thread), the decide function uses `plan_open_round`."""

    def _declare(self):
        return L.append(self.root, self.session, "declared", owner="sess-1:a", data={"claim_kind": "other"}, at=0)["claim_id"]

    def test_q3_open_round_called_inside_a_decide_function_does_not_wait_out_the_lock_and_plan_open_round_works(self):
        cid = self._declare()
        seen = {}

        def decide(rows, fold):
            t0 = time.monotonic()
            seen["nested"] = L.open_round(self.root, self.session, cid, 1, now=1)
            seen["secs"] = time.monotonic() - t0
            return L.plan_open_round(fold, cid, 1, 1)

        res, written = L.transact(self.root, self.session, decide, now=1)
        self.assertLess(seen["secs"], 0.5, "a nested transact must fail fast, not wait lock_wait_s")
        self.assertEqual(seen["nested"], "gap")
        self.assertEqual((res, written is not None), ("opened", True))
        kinds = [r["kind"] for r in self.rows()[0]]
        self.assertEqual(kinds.count("dispatched"), 1)                         # the outer decision wrote it, once
        gaps = [json.loads(ln) for ln in _read(os.path.join(L.ledger_dir(self.root), "gaps.jsonl")).splitlines()]
        self.assertTrue(any(g.get("kind") == "append_error" and g.get("error") == "NestedTransact" for g in gaps))
        self.assertNotIn("lock_timeout", [g.get("kind") for g in gaps])
        # the lock is released and the guard cleared: a later, non-nested call works as before
        self.assertEqual(L.open_round(self.root, self.session, cid, 1, now=2), "exists")

    def test_q3_the_guard_is_cleared_after_a_decide_function_raises(self):
        cid = self._declare()

        def boom(rows, fold):
            raise RuntimeError("decide failed")

        self.assertEqual(L.transact(self.root, self.session, boom), (None, None))
        self.assertEqual(L.open_round(self.root, self.session, cid, 1, now=1), "opened")
        self.assertEqual(L.transact(self.root, self.session, lambda rows, fold: ("ok", []))[0], "ok")


class TestShortLockHold(LedgerCase):
    """C2C: `transact`/`append` read (and fold) the ledger before the lock and only continue over the new lines under it, and the lazy
    expiry skips claims that can never be due. Both must equal the whole-file read and fold."""

    def _fill(self, n=6):
        for i in range(n):
            L.append(self.root, self.session, "declared", owner="s:a", data={"label": f"l{i}", "text": "t"})

    def _state(self, fold):
        return {cid: (c.state, c.cause, c.last_ts) for cid, c in fold.claims.items()}

    def test_c2c_pre_read_plus_extend_equals_full_read_and_fold(self):
        self._fill()
        pre = L._preread(self.root, self.session, True)
        self.assertIsNotNone(pre)
        L.append(self.root, self.session, "declared", owner="s:b", data={"label": "late", "text": "t"})      # appended after the pre-read
        ext = L._extend(self.root, self.session, pre)
        self.assertIsNotNone(ext)
        rows, problems, fold0, new_rows = ext
        full_rows, full_problems = self.rows()
        self.assertEqual((rows, problems), (full_rows, full_problems))
        self.assertEqual(len(new_rows), 1)
        now = time.time() + 10 ** 7                                  # far enough to expire the idle claims
        self.assertEqual(self._state(F.fold_finish(fold0, now)), self._state(F.fold(full_rows, now)))

    def test_c2c_extend_refuses_a_changed_tail_a_shrunk_file_and_an_unterminated_tail(self):
        self._fill()
        path = L.ledger_path(self.root, self.session)
        pre = L._preread(self.root, self.session, False)
        with open(path, "rb") as f:
            raw = f.read()
        with open(path, "wb") as f:                                  # the last pre-read line is altered
            f.write(raw[:-5] + b"xxxx\n")
        self.assertIsNone(L._extend(self.root, self.session, pre))
        pre = L._preread(self.root, self.session, False)
        with open(path, "wb") as f:                                  # the file shrank below the pre-read prefix
            f.write(raw[:len(raw) // 2])
        self.assertIsNone(L._extend(self.root, self.session, pre))
        with open(path, "wb") as f:
            f.write(raw)
        pre = L._preread(self.root, self.session, False)
        with open(path, "ab") as f:                                  # a torn, unterminated tail: the full read decides
            f.write(b'{"torn":')
        self.assertIsNone(L._extend(self.root, self.session, pre))

    def test_c2c_a_chain_break_in_the_delta_is_found_like_the_full_read_finds_it(self):
        self._fill(3)
        path = L.ledger_path(self.root, self.session)
        pre = L._preread(self.root, self.session, True)
        with open(path, "ab") as f:
            f.write(json.dumps({"seq": 4, "prev": "bad", "h": "bad", "kind": "x", "data": {}}).encode() + b"\n")
        ext = L._extend(self.root, self.session, pre)
        full_rows, full_problems = self.rows()
        self.assertEqual((ext[0], ext[1]), (full_rows, full_problems))
        self.assertTrue(any(p.startswith("chain_break") for p in full_problems))

    def test_c2c_concurrent_transactions_keep_one_valid_chain(self):
        self._fill(20)
        results = []

        def one(i):
            res, w = L.transact(self.root, self.session,
                                lambda rows, fold: (len(rows), [("hook_gap", None, "s:a", {"kind": f"p{i}"}, None)]))
            results.append(w is not None)

        ts = [threading.Thread(target=one, args=(i,)) for i in range(8)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        rows, problems = self.rows()
        self.assertEqual((all(results), len(rows), [p for p in problems if p.startswith(("chain", "seq"))]), (True, 28, []))
        self.assertEqual([r["seq"] for r in rows], list(range(1, 29)))

    def test_c2c_states_the_expiry_scan_skips_are_never_due(self):
        f = F.Fold()
        c = F.Claim("c1", "s:a", False, False, [], last_ts=0, declared_at=0, label="x", text="t", evidence=[],
                    ext_ref=None, claim_kind="other", declared_crit=False, evidence_hash={}, task=None, audit_owner="s:a")
        for st in sorted(F._NEVER_DUE):
            c.state = st
            self.assertIsNone(f._due(c), st)
        self.assertTrue(F.CLOSED < F._NEVER_DUE)

    # HOOK-CHANGE-TRIAGE orphaned-never-due: _claim_ledger.py docstring S0-S7 and implement-dispatch-gate.py hint text; failure was "no test pinned that ORPHANED is never due"; verdict: BOTH; evidence: _claim_fold.py:45,515-519; action: new fold test added, hook text corrected.
    def test_c2c_an_orphaned_claim_far_past_t1_idle_has_no_due_and_no_idle_exit_moves_it(self):
        f = F.Fold()
        f.now = 100 * S.const("T1_idle_s")                           # far past any idle deadline of last_ts 0
        c = F.Claim("c1", "s:a", False, False, [], last_ts=0, declared_at=0, label="x", text="t", evidence=[],
                    ext_ref=None, claim_kind="other", declared_crit=False, evidence_hash={}, task=None, audit_owner="s:a")
        c.state, c.cause = "ORPHANED", "never-dispatched"
        self.assertIsNone(f._due(c))
        f._idle_exit(c, f.now)
        self.assertEqual((c.state, c.cause), ("ORPHANED", "never-dispatched"))
        self.assertIsNone(f._due(c))


class TestTelemetryMirror(LedgerCase):
    """TEL-1 (rows D54, G15, G19, T28, M061c): the first write creates `.laiath/telemetry`, and `events.ndjson` mirrors every ledger row."""

    def events(self):
        return [json.loads(ln) for ln in _read(os.path.join(self.root, ".laiath", "telemetry", "events.ndjson")).splitlines()]

    def test_first_write_creates_the_directory_and_each_kind_is_mirrored(self):
        self.assertFalse(os.path.exists(os.path.join(self.root, ".laiath", "telemetry")))
        L.append(self.root, self.session, "declared", owner="s:a")
        L.append(self.root, self.session, "dispatched", "c1", "s:a", {"round": 1})
        L.append(self.root, self.session, "child_launched", None, "s:a", {"tool": "Agent", "child_type": "x"})
        evs, rows = self.events(), self.rows()[0]
        self.assertEqual([e["event_name"] for e in evs], [f"claim.{r['kind']}" for r in rows])
        self.assertEqual([e["seq"] for e in evs], [r["seq"] for r in rows])

    def test_an_existing_telemetry_local_directory_is_used_and_no_other_is_made(self):
        os.makedirs(os.path.join(self.root, "telemetry_local"))
        L.append(self.root, self.session, "declared", owner="s:a")
        self.assertTrue(os.path.isfile(os.path.join(self.root, "telemetry_local", "events.ndjson")))
        self.assertFalse(os.path.exists(os.path.join(self.root, ".laiath", "telemetry")))

    def test_a_directory_that_cannot_be_made_is_noted_and_the_ledger_still_writes(self):
        _write(os.path.join(self.root, ".laiath", "telemetry"), "a file, not a directory")
        L.take_failures()
        row = L.append(self.root, self.session, "declared", owner="s:a")
        self.assertEqual(row["seq"], 1)
        self.assertEqual(len(self.rows()[0]), 1)
        self.assertEqual(["telemetry directory" in str(f) for f in L.take_failures()], [True])      # noted once, visible in the hook shell


if __name__ == "__main__":
    unittest.main(verbosity=2)
