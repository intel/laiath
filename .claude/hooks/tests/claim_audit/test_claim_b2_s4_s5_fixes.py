#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Baseline fix pass B2 (round-4 rows of S4 and S5): one test class per row group, each test fails with the line of its fix reverted
(the revert proofs are in the session evidence of the pass). Rows: R4-E-1..4 (S5 decision), R4-F-1, R4-F-3, R4-F-4 (S5 tests),
R4-G-1..3 (S4 library), R4-H-2, R4-H-3.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_b2_s4_s5_fixes.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_b2_s4_s5_fixes.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import ast
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_ladder as LD  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
import _claim_stop as ST  # noqa: E402
import run_tests as RT  # noqa: E402
from test_claim_author_decision import Led  # noqa: E402
from test_claim_main_stop import MAIN, T0, _with_cap, run, stop  # noqa: E402
from test_claim_record_decision import NOW as R_NOW  # noqa: E402
from test_claim_record_decision import T0 as R_T0  # noqa: E402
from test_claim_record_decision import Led as RecLed  # noqa: E402
from test_claim_record_decision import prompt_for, section  # noqa: E402


ROOT_ = REPO_ROOT


def _listed(reason):
    """The ids of the claims that have a line in the text of a block."""
    return set(re.findall(r"^(?:DETAIL: )?- claim (c\d+) \(", reason.split("Open items:")[0], re.M))


def _count_row_problem(fn, rows):
    """`(result, most validations of one of `rows`)` of `fn()`: how many times F.row_problem judged the same ledger row."""
    real, seen = F.row_problem, {}
    ids = {id(r) for r in rows}

    def counting(row):
        if id(row) in ids:
            seen[id(row)] = seen.get(id(row), 0) + 1
        return real(row)
    F.row_problem = counting
    try:
        return fn(), max(seen.values(), default=0)
    finally:
        F.row_problem = real


class TestStopCapR4E(unittest.TestCase):
    def test_r4_e_1_the_cap_is_on_the_claims_of_the_whole_block(self):
        n_max = S.const("ladder_notice_claims_max")
        led = Led()
        for i in range(1, 9):
            led.fail(f"c{i}", 2, T0, MAIN)
        run(led, now=T0 + 600)
        for now in (T0 + 610, T0 + 620):
            res, specs, _fold = run(led, now=now)
            shown = _listed(res["reason"])
            self.assertLessEqual(len(shown), n_max, res["reason"])
            counted = {s[1] for s in specs if s[0] == "main_block" and s[3]["target"] == "main"}
            self.assertEqual(counted, shown)                                       # counted exactly what is delivered

    def test_r4_e_1_notices_reminders_and_step_lines_share_one_cap(self):
        n_max = S.const("ladder_notice_claims_max")
        led = Led()
        for i in range(1, 4):
            led.fail(f"c{i}", 2, T0, MAIN)
        run(led, now=T0 + 600)                                                     # c1..c3 hold: reminders at the next Stop
        for i in range(4, 4 + n_max):
            led.registered(f"c{i}", T0 - 5000, MAIN, downstream="dstream-a")
            led.add("hold_opened_step", f"c{i}", T0 + 2, MAIN, type="dstream-a", source="deny")
        res, specs, _fold = run(led, now=T0 + 610)
        self.assertEqual(len(_listed(res["reason"])), n_max, res["reason"])
        self.assertIn("more claim(s) are not listed here", res["reason"])

    def test_r4_e_3_a_cut_step_line_keeps_the_delivered_notice_and_its_rows(self):
        led = Led().fail("c1", 2, T0, MAIN)
        led.add("hold_opened_step", "c1", T0 + 5, MAIN, type="dstream-a", source="deny")
        whole = _with_cap(10 ** 6, lambda: stop(led)[0]["reason"])
        notice = [ln for ln in whole.splitlines() if ln.removeprefix("DETAIL: ").startswith("- claim c1 (AWAITING_MAIN")]
        self.assertEqual(len(notice), 1, whole)
        need = 1800 + ST._frame_max() + len(notice[0]) + 1                                           # room for the notice line only
        res, specs = _with_cap(need, lambda: stop(led))
        self.assertIn("- claim c1 (AWAITING_MAIN", res["reason"])
        self.assertNotIn("dispatch of dstream-a", res["reason"])
        self.assertIn("1 more line(s) of listed claims are not listed here", res["reason"])
        kept = {(s[0], s[3].get("target")) for s in specs if s[1] == "c1"}
        self.assertIn(("hold_opened_main", None), kept)                            # the notice is delivered: its rows stay
        self.assertIn(("main_block", "main"), kept)
        self.assertNotIn(("main_block", "dstream-a"), kept)                        # the cut step line spends nothing

    def test_r4_e_2_the_c3_orphaned_row_is_written_once_on_a_real_ledger(self):
        led = Led().fail("c1", 2, T0, MAIN)
        out = []
        for i in range(6):
            now = T0 + 600 + 10 * i
            res, specs = stop(led, now=now)
            out.extend(s[0] for s in specs)
            for j, sp in enumerate(specs):                                         # the write time is later than the decision's `now`
                led.rows.append({"v": S.schema()["schema_version"], "seq": len(led.rows) + 1, "ts": now + 0.5,
                                 "at": now + 0.5 if sp[4] is None else sp[4], "kind": sp[0], "claim_id": sp[1], "owner": sp[2],
                                 "data": sp[3]})
        self.assertIn("discuss", out)
        self.assertEqual(out.count("orphaned"), 1, out)

    def test_r4_e_4_one_decision_validates_each_ledger_row_once(self):
        led = Led()
        for i in range(1, 7):
            led.fail(f"c{i}", 2, T0, MAIN)
        fold = F.fold(led.rows, T0 + 600)
        payload = {"session_id": "s1", "last_assistant_message": "no block"}
        (res, specs), calls = _count_row_problem(
            lambda: ST.stop_decision(payload, led.rows, fold, T0 + 600, ks=(False, "", []), env={}, root="/nonexistent"), led.rows)
        self.assertEqual(res["decision"], "block")
        self.assertEqual(calls, 1)                                                  # no ledger row is judged twice

    def test_r4_e_4_the_carrier_scan_does_not_split_the_text_into_lines(self):
        class NoSplit(str):
            def split(self, *a, **k):
                raise AssertionError("split")

            def splitlines(self, *a, **k):
                raise AssertionError("splitlines")
        text = NoSplit("intro\n" * 5000 + "```claim-decisions\n{\"claim_followups\": []}\n```\n" + "tail\n" * 5000)
        self.assertEqual(LD._first_block(text), ('{"claim_followups": []}', True))

    def test_r4_e_4_the_fence_jump_reads_what_the_line_scan_read(self):
        cases = [
            ("a\n```claim-decisions\nX\n```\n", ("X", True)),
            ("a\r\n```claim-decisions\r\nX\r\nY\r\n```\r\n", ("X\nY", True)),
            ("~~~claim-decisions\nX\n~~~", ("X", True)),
            ("```claim-decisions\nX\n", ("X\n", False)),
            ("```text\n```claim-decisions\n```\n```claim-decisions\nZ\n```\n", ("Z", True)),
            ("```claim-decisions\n``\nX\n```\n", ("``\nX", True)),
            ("```claim-decisions\n````\nX\n```\n", ("", True)),
            ("no fence at all", (None, False)),
            ("```claim-decisions\n```\n", ("", True)),
        ]
        for text, want in cases:
            self.assertEqual(LD._first_block(text), want, text)


class TestLibraryR4G(unittest.TestCase):
    def test_r4_g_1_a_header_that_ends_exactly_at_the_window_edge_is_read(self):
        head = "claim_ids: c1"
        pad = " " * (S.HEADER_SCAN_CHARS - len(head))
        self.assertEqual(S.parse_claim_ids_header(head + pad + "\nbody"), (["c1"], None))
        self.assertEqual(S.parse_claim_ids_header(head + pad[:-1] + "\nbody"), (["c1"], None))
        self.assertEqual(S.parse_claim_ids_header(head + pad + "x\nbody"), ([], "bad_header"))      # a cut line is never read half
        self.assertEqual(S.parse_claim_ids_header(head + pad + "\r\nbody"), ([], "bad_header"))

    def test_r4_g_2_a_forged_finding_is_dropped_and_the_fold_never_raises(self):
        good = {"scope": "core", "impact": "part", "cost": "S"}
        verdict = lambda n, seat, f: {"seq": n, "at": 10000.0 + n, "kind": "verdict", "claim_id": "c1", "owner": "s1:a1",
                                       "data": {"round": 1, "revision": 1, "seat": seat, "verdict": "REFUTE", "prompt_ok": True,
                                                "finding": f}}
        for bad in ({"a": [1]}, [1], "text", {**good, "scope": "nope"}, {**good, "cost": 5}, {"scope": ["x"], "impact": "part", "cost": "S"}):
            rows = [{"seq": 1, "at": 10000.0, "kind": "declared", "claim_id": "c1", "owner": "s1:a1",
                     "data": {"claim_kind": "other", "text": "t"}},
                    {"seq": 2, "at": 10001.0, "kind": "dispatched", "claim_id": "c1", "owner": "s1:a1", "data": {"round": 1}},
                    verdict(3, "s0", bad), verdict(4, "s1", good)]
            for now in (10004.0, 20000.0):
                f = F.fold(rows, now)
                self.assertEqual(len(f.claims), 1, bad)
                self.assertEqual(f.problems, [], bad)                                        # dropped quietly, not through the row guard
                self.assertIn((1, "s0"), f.claims["c1"].seats, bad)                          # the verdict itself is kept, only its finding is dropped
                self.assertEqual(sorted(f.claims["c1"].findings), [(1, "s1")], bad)          # keyed (round, seat): only the good finding is kept

    def test_r4_g_2_the_lazy_expiry_is_guarded_like_a_row(self):
        rows = [{"seq": 1, "at": 10000.0, "kind": "declared", "claim_id": "c1", "owner": "s1:a1",
                 "data": {"claim_kind": "other", "text": "t"}}]
        real = F.Fold.expire

        def boom(self, now):
            if now == 20000.0:                                                     # the final lazy expiry only, not the per-row ones
                raise ValueError("forged")
            return real(self, now)
        F.Fold.expire = boom
        try:
            f = F.fold(rows, 20000.0)
        finally:
            F.Fold.expire = real
        self.assertIn("apply_error:expire:ValueError", f.problems)
        self.assertEqual(len(f.claims), 1)

    def test_r4_g_3_the_kill_switch_file_is_read_to_a_line_cap(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".laiath"))
            with open(os.path.join(root, ".laiath", ".claim-gates-off"), "w", encoding="utf-8") as f:
                f.write("\n".join(f"x{i}" for i in range(1000)) + "\n")
            off, _src, wanted = L.kill_switch_eval(root, "S1", 1000.0, {})
            self.assertFalse(off)
            self.assertEqual(len(wanted), L.KILL_SWITCH_LINES_MAX)
            self.assertEqual(L.KILL_SWITCH_LINES_MAX, 32)

    def test_r4_g_3_the_once_check_reads_the_ledger_once_whatever_the_candidates(self):
        rows = [{"seq": i, "at": 1000.0 + i, "kind": "declared", "claim_id": f"c{i}", "owner": "s:a", "data": {"text": "t"}}
                for i in range(1, 60)]
        wanted = [("bypass", {"kind": "flag-invalid", "source": "file", "value": f"x{i}"}, ("flag-invalid", f"x{i}")) for i in range(30)]
        specs, calls = _count_row_problem(lambda: L.kill_switch_specs(rows, wanted), rows)
        self.assertEqual(len(specs), 30)
        self.assertEqual(calls, 1)
        again = wanted + [wanted[0]]                                               # the same key twice in one batch: one row
        self.assertEqual(len(L.kill_switch_specs(rows, again)), 30)
        held = rows + [{"seq": 99, "at": 2000.0, "kind": "bypass", "claim_id": None, "owner": "s:a",
                        "data": {"kind": "flag-invalid", "source": "file", "value": "x3"}}]
        self.assertEqual(len(L.kill_switch_specs(held, wanted)), 29)                # a row already held is not written again

    def test_r4_g_4_a_stop_that_holds_a_step_is_not_an_s4_hook_session(self):
        sys.path.insert(0, os.path.join(ROOT_, ".laiath", "scripts"))
        import claim_funnel as CF
        owners = S.schema()["events"] if "events" in S.schema() else {}
        owners = {k: (v["owner"] if isinstance(v, dict) else v) for k, v in owners.items()}
        self.assertEqual(CF._writer(owners, "hold_opened_step", {"source": "decision"}), "claim-main-stop:S5")
        self.assertTrue(CF._writer(owners, "hold_opened_step", {"source": "deny"}).endswith(":S4"))
        self.assertTrue(CF._writer(owners, "hold_opened_step", None).endswith(":S4"))


class TestPlanR4H(unittest.TestCase):
    def test_r4_h_2_the_id_bound_is_the_constant(self):
        self.assertEqual(S.CLAIM_ID_MAX_CHARS, 80)
        ok, too_long = "i" * S.CLAIM_ID_MAX_CHARS, "i" * (S.CLAIM_ID_MAX_CHARS + 1)
        self.assertEqual(S.parse_claim_ids_header(f"claim_ids: {ok}\n"), ([ok], None))
        self.assertEqual(S.parse_claim_ids_header(f"claim_ids: {too_long}\n"), ([], "bad_header"))
        real = S.CLAIM_ID_MAX_CHARS
        S.CLAIM_ID_MAX_CHARS = 5
        try:
            self.assertEqual(S.parse_claim_ids_header("claim_ids: abcde\n"), (["abcde"], None))
            self.assertEqual(S.parse_claim_ids_header("claim_ids: abcdef\n"), ([], "bad_header"))
        finally:
            S.CLAIM_ID_MAX_CHARS = real

    def test_r4_h_3_the_covers_of_a_claim_hook_test_hold_the_modules_the_hook_imports(self):
        def local_imports(rel, seen):
            if rel in seen or not os.path.isfile(os.path.join(ROOT, rel)):
                return
            seen.add(rel)
            with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
                tree = ast.parse(f.read())
            for node in ast.walk(tree):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                    [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
                for name in names:
                    cand = f".claude/hooks/{name}.py"
                    if os.path.isfile(os.path.join(ROOT, cand)):
                        local_imports(cand, seen)
        ROOT = REPO_ROOT
        missing = []
        for test, meta in RT.MANIFEST.items():
            covers = set(meta.get("covers", ()))
            for hook in [c for c in covers if re.fullmatch(r"\.claude/hooks/claim-[a-z-]+\.py", c)]:
                need = set()
                local_imports(hook, need)
                for m in sorted(need - covers):
                    missing.append((test, hook, m))
        self.assertEqual(missing, [])


class TestS5TestStrengthR4F(unittest.TestCase):
    VIEW = {"state": "FAIL", "decided": False, "blocking": False, "downstream": None, "irrev": False, "rev_exhausted": False}
    OPT = {"option": "fix-full", "risk": "LOW", "income": "FULL", "cost": "S", "reversible": True}

    def test_r4_f_1_chosen_hold_step_with_a_winner_and_no_such_option_is_chosen_missing(self):
        r = LD.validate_record({"claim_id": "c1", "options": [self.OPT], "chosen": "hold-step"}, self.VIEW)
        self.assertEqual(r["why"], "chosen_missing")

    def test_r4_f_1_a_forced_hold_step_with_another_chosen_unlisted_is_chosen_missing(self):
        view = {**self.VIEW, "blocking": True, "downstream": "dstream-a"}
        high = {**self.OPT, "risk": "HIGH"}
        r = LD.validate_record({"claim_id": "c1", "options": [high], "chosen": "zzz", "downstream_type": "dstream-a"}, view)
        self.assertEqual(r["why"], "chosen_missing")
        ok = LD.validate_record({"claim_id": "c1", "options": [high], "chosen": "hold-step", "downstream_type": "dstream-a"}, view)
        self.assertIsNone(ok["why"])


class TestStopReconcileAndAuthorHoldR4F4(unittest.TestCase):
    """R4-F-4 (decision DR-B-n): the differential keeps the empty subagents directory (the model has no transcripts); the real scan of
    a launched child and the author hold are pinned here, at the level of the Stop decision, with the real `L.reconcile`."""

    def _transcript(self, sub, agent, led, now, handback):
        import json
        recs = [{"type": "user", "message": {"role": "user", "content": prompt_for(led, now=now)}},
                {"type": "assistant", "message": {"role": "assistant", "model": "claude-opus-4",
                                                  "content": [{"type": "text", "text": "x"}]}}]
        if handback:
            recs.append({"type": "assistant", "message": {"role": "assistant", "model": "claude-opus-4", "content": [
                {"type": "tool_use", "name": "SubagentHandback", "input": {"message": section()}}]}})
        with open(os.path.join(sub, f"agent-{agent}.jsonl"), "w", encoding="utf-8") as f:
            f.write("\n".join(json.dumps(r) for r in recs) + "\n")

    def _led(self):
        led = RecLed().pending()
        return led.add("reviewer_launched", "c1", at=R_T0 + 11, round=1, revision=1, launcher="x", vote=True)

    def test_a_launched_childs_final_report_is_recovered_by_the_stops_own_scan(self):
        led, now = self._led(), R_NOW + 200
        with tempfile.TemporaryDirectory() as d:
            sub = os.path.join(d, "subagents")
            os.makedirs(sub)
            self._transcript(sub, "ag1", led, now, handback=True)
            res, specs = ST.stop_decision({"session_id": "s1", "last_assistant_message": "x"}, led.rows, F.fold(led.rows, now), now,
                                          ks=(False, "", []), env={}, reconcile=L.reconcile, subagents_dir=sub, root="/nonexistent")
        kinds_ = [s[0] for s in specs]
        self.assertIn("verdict", kinds_)
        rec = [s[3] for s in specs if s[0] == "reconciled"]
        self.assertEqual([(x["outcome"], x["agent_id"]) for x in rec], [("recovered", "ag1")])

    def test_a_child_still_being_written_is_a_running_reviewer_not_a_lost_one(self):
        led, now = self._led(), R_NOW + 200
        with tempfile.TemporaryDirectory() as d:
            sub = os.path.join(d, "subagents")
            os.makedirs(sub)
            self._transcript(sub, "ag1", led, now, handback=False)
            res, specs = ST.stop_decision({"session_id": "s1", "last_assistant_message": "x"}, led.rows, F.fold(led.rows, now), now,
                                          ks=(False, "", []), env={}, reconcile=L.reconcile, subagents_dir=sub, root="/nonexistent")
        self.assertEqual([s for s in specs if s[0] == "reconciled"], [])

    def test_a_live_author_hold_keeps_the_claim_of_the_author_out_of_the_main_hand_off(self):
        led = Led().fail("c1", 2, T0, "s1:a1")
        res, specs = stop(led, now=T0 + 600)
        self.assertEqual(res["decision"], "allow")
        self.assertNotIn("handed_to_main", [s[0] for s in specs])


if __name__ == "__main__":
    unittest.main()
