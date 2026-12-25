#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
C4 open audit debt in the ledger planner (`plan_open_round` / `plan_open_batch`) and F14 `emit_custom_telemetry`.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_ledger_debt.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_ledger_debt.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from unittest import mock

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
import _hook_errors as HE  # noqa: E402

_FINDING = {"scope": "premise", "impact": "part", "cost": "M"}


def _row(seq, at, kind, cid, owner, data=None):
    return {"v": 2, "seq": seq, "at": at, "kind": kind, "claim_id": cid, "owner": owner, "data": data or {}}


def _decl(seq, at, cid, owner, task="t1", downstream="none"):
    return _row(seq, at, "declared", cid, owner, {
        "text": f"claim {cid}",
        "evidence": [f"src/{cid}.py:1"],
        "claim_kind": "other",
        "critical": False,
        "irrev": False,
        "downstream": downstream,
        "evidence_hash": {},
        "label": f"lbl-{cid}",
        "task": task,
    })


def _disp(seq, at, cid, owner):
    return _row(seq, at, "dispatched", cid, owner, {"round": 1})


def _verdict(seq, at, cid, owner, seat, v="CONFIRM", finding=None):
    d = {"round": 1, "revision": 1, "seat": seat, "verdict": v, "prompt_ok": True}
    if finding is not None:
        d["finding"] = finding
    return _row(seq, at, "verdict", cid, owner, d)


def _add_fail(rows, seq, at, cid, owner, task="t1"):
    rows.append(_decl(seq, at, cid, owner, task=task))
    rows.append(_disp(seq + 1, at + 0.1, cid, owner))
    for i in range(S.const("quorum")):
        rows.append(_verdict(seq + 2 + i, at + 0.2 + i * 0.1, cid, owner, f"s{i}", "REFUTE", _FINDING))
    return seq + 2 + S.const("quorum")


def _add_open_claims(rows, seq, at, prefix, count, owner, task="t1"):
    for i in range(count):
        cid = f"{prefix}{i}"
        rows.append(_decl(seq, at, cid, owner, task=task))
        rows.append(_disp(seq + 1, at + 0.1, cid, owner))
        seq += 2
    return seq


class TestClaimLedgerDebt(unittest.TestCase):
    def test_plan_open_batch_round_cap(self):
        cap = S.const("C4_rounds_per_owner")
        rows = []
        seq = _add_open_claims(rows, 1, 1.0, "open", cap - 1, "s1:a", task="t1")
        for cid, owner, task in (("c_ok", "s1:a", "t1"), ("c_cap", "s1:a", "t1"),
                                 ("c_t2", "s1:a", "t2"), ("c_b", "s1:b", "t1")):
            rows.append(_decl(seq, 2.0, cid, owner, task=task))
            seq += 1
        fold = F.fold(rows, 3.0)
        results, specs = L.plan_open_batch(fold, ["c_ok", "c_cap", "c_t2", "c_b"], 3.0, second=True)
        self.assertEqual(results, ["opened", "round_cap", "opened", "opened"])
        self.assertEqual([sp[0] for sp in specs], ["dispatched", "dispatched", "dispatched"])
        self.assertEqual([sp[1] for sp in specs], ["c_ok", "c_t2", "c_b"])
        self.assertEqual([sp[2] for sp in specs], ["s1:a", "s1:a", "s1:b"])

    def test_plan_open_batch_ignores_lifetime(self):
        c9 = S.const("C9_rounds_lifetime")
        q = S.const("quorum")
        rows, seq, t = [], 1, 1.0
        for i in range(c9):
            cid = f"p{i}"
            rows.append(_decl(seq, t, cid, "s1:a", task="t1"))
            rows.append(_disp(seq + 1, t + 0.1, cid, "s1:a"))
            seq += 2
            for s in range(q):
                rows.append(_verdict(seq, t + 0.2 + s * 0.1, cid, "s1:a", f"s{s}", "CONFIRM"))
                seq += 1
            t += 1.0
        rows.append(_decl(seq, t + 1.0, "c_next", "s1:a", task="t1"))
        fold = F.fold(rows, t + 2.0)
        self.assertEqual(fold.debt.get(("s1:a", "t1"), 0), 0)
        self.assertEqual(fold.lifetime.get(("s1:a", "t1")), c9)
        results, specs = L.plan_open_batch(fold, ["c_next"], t + 2.0)
        self.assertEqual(results, ["opened"])
        self.assertEqual(specs, [("dispatched", "c_next", "s1:a", {"round": 1}, t + 2.0)])

    def test_planner_matches_fold(self):
        cap = S.const("C4_rounds_per_owner")
        t1 = S.const("T1_idle_s")

        def case_carried_same_key():
            rows = []
            seq = _add_fail(rows, 1, 1.0, "p1", "s1:a", task="t1")
            rows.append(_decl(seq, 2.0, "succ", "s1:a", task="t1"))
            rows.append(_row(seq + 1, 3.0, "decision", "p1", "s1:main", {"chosen": "fix-full", "successor": "succ"}))
            seq = _add_open_claims(rows, seq + 2, 4.0, "fill", cap - 1, "s1:a", task="t1")
            rows.append(_decl(seq, 5.0, "extra", "s1:a", task="t1"))
            return rows, 6.0, ["succ", "extra"], ["opened", "round_cap"]

        def case_carried_cross_key():
            rows = []
            seq = _add_fail(rows, 1, 1.0, "p1", "s1:a", task="t1")
            rows.append(_decl(seq, 2.0, "succ", "s1:main", task="t1"))
            rows.append(_row(seq + 1, 3.0, "decision", "p1", "s1:main", {"chosen": "fix-full", "successor": "succ"}))
            seq = _add_open_claims(rows, seq + 2, 4.0, "fill", cap - 1, "s1:a", task="t1")
            rows.append(_decl(seq, 5.0, "extra_a", "s1:a", task="t1"))
            return rows, 6.0, ["succ", "extra_a"], ["opened", "opened"]

        def case_handed_lineage():
            rows = []
            seq = _add_fail(rows, 1, 1.0, "p1", "s1:a", task="t1")
            rows.append(_row(seq, 2.0, "hold_opened_author", None, "s1:a"))
            rows.append(_row(seq + 1, 3.0, "handed_to_main", None, "s1:a", {"cause": "ceiling"}))
            rows.append(_decl(seq + 2, 4.0, "succ", "s1:a", task="t1"))
            rows.append(_row(seq + 3, 5.0, "decision", "p1", "s1:main", {"chosen": "fix-full", "successor": "succ"}))
            seq = _add_open_claims(rows, seq + 4, 6.0, "mfill", cap - 1, "s1:main", task="t1")
            rows.append(_decl(seq, 7.0, "extra_m", "s1:main", task="t1"))
            rows.append(_decl(seq + 1, 7.0, "extra_a", "s1:a", task="t1"))
            return rows, 8.0, ["succ", "extra_m", "extra_a"], ["opened", "round_cap", "opened"]

        def case_two_claim_batch_one_key():
            rows = []
            seq = _add_open_claims(rows, 1, 1.0, "fill", cap - 1, "s1:a", task="t1")
            rows.append(_decl(seq, 2.0, "c_a", "s1:a", task="t1"))
            rows.append(_decl(seq + 1, 2.0, "c_b", "s1:a", task="t1"))
            return rows, 3.0, ["c_a", "c_b"], ["opened", "round_cap"]

        def case_carried_nonempty_t1_idle():
            rows = []
            seq = _add_fail(rows, 1, 1.0, "p1", "s1:a", task="t1")
            rows.append(_decl(seq, 2.0, "succ", "s1:main", task="t1"))
            rows.append(_row(seq + 1, 3.0, "decision", "p1", "s1:main", {"chosen": "fix-full", "successor": "succ"}))
            after_t1 = 3.0 + t1 + 10.0
            seq = _add_open_claims(rows, seq + 2, after_t1, "afill", cap - 1, "s1:a", task="t1")
            seq = _add_open_claims(rows, seq, after_t1 + 1.0, "mfill", cap - 1, "s1:main", task="t1")
            rows.append(_decl(seq, after_t1 + 2.0, "c_a", "s1:a", task="t1"))
            rows.append(_decl(seq + 1, after_t1 + 2.0, "c_m", "s1:main", task="t1"))
            return rows, after_t1 + 3.0, ["succ", "c_a", "c_m"], ["ignored", "opened", "round_cap"]

        def case_carried_nonempty_owner_end():
            rows = []
            seq = _add_fail(rows, 1, 1.0, "p1", "s1:a", task="t1")
            rows.append(_decl(seq, 2.0, "succ", "s1:a", task="t1"))
            rows.append(_row(seq + 1, 3.0, "decision", "p1", "s1:main", {"chosen": "fix-full", "successor": "succ"}))
            rows.append(_row(seq + 2, 4.0, "hold_opened_author", None, "s1:a"))
            rows.append(_row(seq + 3, 5.0, "handed_to_main", None, "s1:a", {"cause": "ceiling"}))
            seq = _add_open_claims(rows, seq + 4, 6.0, "afill", cap - 1, "s1:a", task="t1")
            seq = _add_open_claims(rows, seq, 7.0, "mfill", cap - 1, "s1:main", task="t1")
            rows.append(_decl(seq, 8.0, "c_a", "s1:a", task="t1"))
            rows.append(_decl(seq + 1, 8.0, "c_m", "s1:main", task="t1"))
            return rows, 9.0, ["succ", "c_a", "c_m"], ["ignored", "opened", "round_cap"]

        table = (
            ("carried_successor_same_key", case_carried_same_key),
            ("carried_successor_cross_key", case_carried_cross_key),
            ("handed_lineage", case_handed_lineage),
            ("two_claim_batch_one_key", case_two_claim_batch_one_key),
            ("carried_nonempty_t1_idle", case_carried_nonempty_t1_idle),
            ("carried_nonempty_owner_end", case_carried_nonempty_owner_end),
        )
        for name, build in table:
            with self.subTest(case=name):
                rows, now, batch_ids, expected = build()
                fold = F.fold(rows, now)
                results, specs = L.plan_open_batch(fold, batch_ids, now)
                self.assertEqual(results, expected, name)
                fold2 = F.fold(rows, now)
                for cid, res in zip(batch_ids, results):
                    c = fold2.claims[cid]
                    if c.state == "REGISTERED":
                        ok = fold2.open_round(c, 1, now)
                        self.assertEqual(res, "opened" if ok else "round_cap", (name, cid))
                fold_specs = F.fold(L.pseudo_rows(rows, specs, now), now)
                self.assertEqual(fold_specs.debt, fold2.debt, name)
                for cid in fold2.claims:
                    c1, c2 = fold_specs.claims[cid], fold2.claims[cid]
                    self.assertEqual((c1.state, c1.cause, c1.audit_owner, c1.round, c1.carried),
                                     (c2.state, c2.cause, c2.audit_owner, c2.round, c2.carried), (name, cid))

    def test_no_ceiling_row_written(self):
        cap = S.const("C4_rounds_per_owner")
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".laiath"), exist_ok=True)
            ids = [
                L.append(root, "s1", "declared", owner="s1:a",
                         data={"claim_kind": "other", "task": "t1"}, at=1.0 + i * 0.1)["claim_id"]
                for i in range(cap + 1)
            ]
            for i, cid in enumerate(ids[:cap]):
                self.assertEqual(L.open_round(root, "s1", cid, 1, now=5.0 + i * 0.1), "opened")
            res = L.open_round(root, "s1", ids[cap], 1, now=10.0)
            self.assertEqual(res, "round_cap")
            rows, problems = L.read_rows(root, "s1")
            self.assertEqual(problems, [])
            self.assertEqual([r for r in rows if r["kind"] == "ceiling"], [])
            fold = F.fold(rows, 10.0)
            self.assertEqual(fold.claims[ids[cap]].state, "REGISTERED")

    def test_old_ceiling_rows_replay(self):
        rows = [
            _decl(1, 1.0, "c1", "s1:a", task="t1"),
            _row(2, 2.0, "ceiling", "c1", "s1:a", {"round": 1}),
        ]
        fold = F.fold(rows, 3.0)
        self.assertEqual((fold.claims["c1"].state, fold.claims["c1"].cause), ("ORPHANED", "ceiling"))
        self.assertEqual(L.plan_open_round(fold, "c1", 1, 3.0), ("ceiling", []))

        cap = S.const("C4_rounds_per_owner")
        live_rows = []
        seq = _add_open_claims(live_rows, 1, 1.0, "open", cap, "s1:a", task="t1")
        live_rows.append(_decl(seq, 2.0, "c_live", "s1:a", task="t1"))
        live_fold = F.fold(live_rows, 3.0)
        self.assertEqual(L.plan_open_round(live_fold, "c_live", 1, 3.0), ("round_cap", []))

    def test_emit_custom_telemetry_uses_append_event(self):
        with tempfile.TemporaryDirectory() as root:
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("LAIATH_HOOK_TEST_CHECKOUT", None)
                with mock.patch.object(HE, "append_event", wraps=HE.append_event) as spy:
                    L.emit_custom_telemetry(root, "sess-1", "claim.dedupe_hit", 123.0, "sess-1:a", {"label": "d1"})
                spy.assert_called_once_with(root, {
                    "event_name": "claim.dedupe_hit",
                    "timestamp": 123.0,
                    "session_id": "sess-1",
                    "seq": None,
                    "claim_id": None,
                    "owner": "sess-1:a",
                    "data": {"label": "d1"},
                })
                self.assertFalse(os.path.exists(os.path.join(root, ".laiath")))
                self.assertFalse(os.path.exists(os.path.join(root, "telemetry_local")))

                tel = os.path.join(root, ".laiath", "telemetry")
                os.makedirs(tel)
                L.emit_custom_telemetry(root, "sess-1", "claim.dedupe_hit", 124.0, "sess-1:a", {"label": "d2"})
                ep = os.path.join(tel, "events.ndjson")
                with open(ep, encoding="utf-8") as fh:
                    evts = [json.loads(ln) for ln in fh if ln.strip()]
                self.assertEqual(len(evts), 1)
                self.assertEqual(evts[0]["data"], {"label": "d2"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
