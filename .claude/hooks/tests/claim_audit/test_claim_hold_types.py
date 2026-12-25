#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Hold scope (`hold_types`): only executor types (`implement`, `kernel-design-impl`, `kernel-implement`)
and out-of-schema synthetic types hold dispatches, withhold contain/defer, and offer hold-step.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_hold_types.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_hold_types.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_ladder as LD  # noqa: E402
import _claim_schema as S  # noqa: E402
import _claim_step as SG  # noqa: E402

T0 = 10_000.0
NOW = T0 + 100.0
OWNER = "s1:a1"
MAIN = "s1:main"
FINDING_SEV2 = {"scope": "core", "impact": "part", "cost": "S", "detail": "partial flaw"}
PROVE = {"CLAIM_GATE_PROVE": "main:Agent,subagent:Agent"}


def _fail_rows(downstream, cid="c1", critical=True):
    return [
        {
            "seq": 1,
            "at": T0,
            "kind": "declared",
            "claim_id": cid,
            "owner": OWNER,
            "data": {
                "claim_kind": "other",
                "critical": critical,
                "irrev": False,
                "downstream": downstream,
                "label": f"lbl-{cid}",
                "text": f"claim text for {cid}",
                "evidence": ["cmd:true"],
                "task": "t1",
            },
        },
        {"seq": 2, "at": T0 + 1, "kind": "dispatched", "claim_id": cid, "owner": OWNER, "data": {"round": 1}},
        {
            "seq": 3,
            "at": T0 + 1,
            "kind": "reviewer_launched",
            "claim_id": cid,
            "owner": OWNER,
            "data": {"round": 1, "revision": 1, "launcher": "claim-audit-dispatcher", "vote": True},
        },
        {
            "seq": 4,
            "at": T0 + 2,
            "kind": "verdict",
            "claim_id": cid,
            "owner": OWNER,
            "data": {"round": 1, "revision": 1, "seat": "s0", "verdict": "REFUTE", "prompt_ok": True,
                     "finding": FINDING_SEV2, "reason": "bad"},
        },
        {
            "seq": 5,
            "at": T0 + 3,
            "kind": "verdict",
            "claim_id": cid,
            "owner": OWNER,
            "data": {"round": 1, "revision": 1, "seat": "s1", "verdict": "REFUTE", "prompt_ok": True,
                     "finding": FINDING_SEV2, "reason": "bad"},
        },
    ]


class TestHoldTypes(unittest.TestCase):
    def test_hold_types_equals_null_check_types(self):
        sch = S.schema()
        self.assertEqual(sch["hold_types"], sch["null_check_types"])
        self.assertEqual(set(sch["hold_types"]), {"implement", "kernel-design-impl", "kernel-implement"})
        for typ in sch["downstream_known"]:
            with self.subTest(typ=typ):
                self.assertEqual(S.holds_dispatch(typ), typ in sch["hold_types"])
        self.assertTrue(S.holds_dispatch("dstream-a"))
        for none_val in (None, "", "none"):
            self.assertFalse(S.holds_dispatch(none_val))

    def test_step_blockers_type_matrix(self):
        cases = [
            ("plan", False),
            ("check", False),
            ("debug", False),
            ("runner", False),
            ("red-team", False),
            ("research", False),
            ("task-done-audit", False),
            ("scope", False),
            ("profiling", False),
            ("kernel-perf-optimization", False),
            ("implement", True),
            ("kernel-design-impl", True),
            ("kernel-implement", True),
            ("dstream-a", True),
        ]
        with tempfile.TemporaryDirectory(prefix="hold-types-cwd-") as tmp_cwd:
            for typ, should_hold in cases:
                with self.subTest(typ=typ, should_hold=should_hold):
                    rows = _fail_rows(typ)
                    fold = F.fold(rows, NOW)
                    blockers = SG.step_blockers(fold, typ)
                    if should_hold:
                        self.assertEqual([c.claim_id for c in blockers], ["c1"])
                    else:
                        self.assertEqual(blockers, [])
                        payload = {
                            "session_id": "s1",
                            "cwd": tmp_cwd,
                            "tool_name": "Agent",
                            "tool_use_id": "tu1",
                            "tool_input": {"subagent_type": typ, "prompt": "run step"},
                        }
                        res, _specs = SG.step_decision(payload, rows, fold, NOW, env=PROVE, root=tmp_cwd)
                        self.assertEqual(res["decision"], "allow")

    def test_decision_options_type_matrix(self):
        cases = [
            ("plan", False),
            ("check", False),
            ("debug", False),
            ("runner", False),
            ("red-team", False),
            ("implement", True),
            ("kernel-design-impl", True),
            ("kernel-implement", True),
            ("dstream-a", True),
        ]
        for typ, held in cases:
            with self.subTest(typ=typ, held=held):
                rows = _fail_rows(typ)
                if held:
                    rows.append({
                        "seq": 6,
                        "at": T0 + 10,
                        "kind": "hold_opened_step",
                        "claim_id": "c1",
                        "owner": MAIN,
                        "data": {"type": typ, "source": "deny"},
                    })
                fold = F.fold(rows, NOW)
                c = fold.claims["c1"]
                opts = fold.decision_options(c)
                if held:
                    self.assertTrue(F.Fold.holds(c))
                    self.assertTrue(fold.blocks_target(c))
                    self.assertIn("hold-step", opts)
                    self.assertNotIn("contain", opts)
                    self.assertNotIn("defer", opts)
                    self.assertNotIn("refute", opts)
                else:
                    self.assertFalse(F.Fold.holds(c))
                    self.assertFalse(fold.blocks_target(c))
                    self.assertIn("contain", opts)
                    self.assertIn("defer", opts)
                    self.assertIn("refute", opts)
                    self.assertNotIn("hold-step", opts)

    def test_hold_step_nonheld_refused_at_write_kept_at_fold(self):
        fail_rows = _fail_rows("plan")
        fail_fold = F.fold(fail_rows, NOW)
        self.assertNotIn("hold-step", fail_fold.decision_options(fail_fold.claims["c1"]))

        view = {
            "state": "FAIL",
            "decided": False,
            "blocking": True,
            "downstream": None,
            "irrev": False,
            "rev_exhausted": False,
            "blocks_target": False,
            "judged_current": True,
            "lineage_room": True,
        }
        opt_hold = {"option": "hold-step", "risk": "LOW", "income": "FULL", "cost": "S", "reversible": True}
        refuse_cases = [
            ("explicit_plan", {"claim_id": "c1", "options": [opt_hold], "chosen": "hold-step", "downstream_type": "plan"}),
            ("omitted_dtype", {"claim_id": "c1", "options": [opt_hold], "chosen": "hold-step"}),
        ]
        for label, record in refuse_cases:
            with self.subTest(case=label):
                res = LD.validate_record(record, view)
                self.assertEqual(res["why"], "hold_step_type")

        pre_change_rows = fail_rows + [
            {
                "seq": 6,
                "at": T0 + 10,
                "kind": "decision",
                "claim_id": "c1",
                "owner": MAIN,
                "data": {
                    "chosen": "hold-step",
                    "winner": "hold-step",
                    "accepted_risk": False,
                    "forced": False,
                    "containment": "",
                    "revisit": "",
                    "downstream_type": "plan",
                    "options": [opt_hold],
                    "rec_hash": "a" * 16,
                },
            },
            {
                "seq": 7,
                "at": T0 + 11,
                "kind": "hold_opened_step",
                "claim_id": "c1",
                "owner": MAIN,
                "data": {"type": "plan", "source": "decision"},
            },
        ]
        with self.subTest(case="pre_change_fold"):
            refold = F.fold(pre_change_rows, NOW)
            c = refold.claims["c1"]
            self.assertEqual(c.state, "AWAITING_MAIN")
            self.assertEqual(c.decided, "hold-step")
            self.assertEqual(c.dtype, "plan")
            self.assertEqual(refold.step_effective(c, "plan"), "open")
            self.assertEqual(SG.step_blockers(refold, "plan"), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
