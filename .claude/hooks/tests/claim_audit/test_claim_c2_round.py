#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`launch_denied` rows of kind `round` do not spend C2 in `_claim_fold.c2_state`.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_c2_round.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_c2_round.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)

import _claim_fold as F  # noqa: E402
import _claim_gate as G  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402

SESSION = "s1"
OWNER = f"{SESSION}:d1"
OTHER = f"{SESSION}:other"
NOW = 1100.0
C2_CAP = S.const("C2_validation_denies")
PROVE = {"CLAIM_GATE_PROVE": "main:Skill,main:Agent,subagent:Agent"}
FIXTURE = os.path.join(TESTS_DIR, "fixtures", "claim_audit", "run2_89e8a9ea_ledger.jsonl")


def _row(seq, row_kind, owner=OWNER, cid=None, at=None, **data):
    return {
        "seq": seq,
        "at": NOW + seq if at is None else at,
        "kind": row_kind,
        "claim_id": cid,
        "owner": owner,
        "data": data,
    }


def _dispatcher_agent_call(prompt, call_id="tu-new", agent_id="d1"):
    return {
        "session_id": SESSION,
        "tool_use_id": call_id,
        "tool_name": "Agent",
        "agent_id": agent_id,
        "agent_type": "claim-audit-dispatcher",
        "tool_input": {
            "subagent_type": "claim-audit-dispatcher",
            "prompt": prompt if isinstance(prompt, str) else json.dumps(prompt),
        },
    }


def _reviewer_launch_call(prompt, call_id="tu-launch", agent_id="d1"):
    return {
        "session_id": SESSION,
        "tool_use_id": call_id,
        "tool_name": "Agent",
        "agent_id": agent_id,
        "agent_type": "claim-audit-dispatcher",
        "tool_input": {
            "subagent_type": "claim-reviewer",
            "prompt": prompt,
        },
    }


def _hand_count_c2(rows, owner=None):
    """Independent reference count of C2 from raw rows: skips `launch_denied` of kind `round`."""
    run, written, calls = 0, False, set()
    f = F.Fold()
    for r in F.usable_rows(rows):
        k, d = r.get("kind"), r.get("data") or {}
        real = True
        if k in F.C2_RESET:
            f.expire(r["at"] if r.get("at") is not None else f.now)
            cid = r.get("claim_id")
            c = f.claims.get(cid) if isinstance(cid, str) else None
            real = bool(c and c.state == "REGISTERED" and (k == "ceiling" or d.get("round", 1) == 1))
        f.apply(r)
        if owner is not None and r.get("owner") != owner:
            continue
        if k in ("reg_denied", "lineage_cap") or (k == "launch_denied" and d.get("kind") != "round"):
            call = d.get("call")
            if isinstance(call, str) and call:
                if call in calls:
                    continue
                calls.add(call)
            run += 1
        elif (k in F.C2_RESET and real) or (k == "reviewer_launched" and d.get("vote") is True):
            run, written, calls = 0, False, set()
        elif k == "bypass" and d.get("kind") != "flag-invalid":
            written = True
    return {"run": run, "spent": run >= C2_CAP, "bypass_written": written}


class TestC2RoundRefusals(unittest.TestCase):
    def test_round_refusal_does_not_spend_c2(self):
        rows = [
            _row(1, "declared", owner=OTHER, cid="c1", claim_kind="other",
                 text="foreign claim", evidence=["cmd:pytest -q"], label="f1"),
        ] + [
            _row(2 + i, "launch_denied", owner=OWNER, kind="round", call=f"round-{i}")
            for i in range(C2_CAP)
        ]
        self.assertEqual(F.c2_state(rows, owner=OWNER), {"run": 0, "spent": False, "bypass_written": False})
        self.assertEqual(F.c2_state(rows), {"run": 0, "spent": False, "bypass_written": False})

        fold = F.fold(rows, NOW + 10)
        res, specs = G.gate_decision(_dispatcher_agent_call("not valid json", call_id="tu-bad"), rows, fold, NOW + 10, env=PROVE)
        self.assertEqual((res["decision"], res["kind"]), ("deny", "entry"))
        self.assertEqual([s[0] for s in specs], ["reg_denied"])

        res_owner, specs_owner = G.gate_decision(
            _dispatcher_agent_call([{"claim_id": "c1"}], call_id="tu-foreign"),
            rows, fold, NOW + 10, env=PROVE,
        )
        self.assertEqual((res_owner["decision"], res_owner["kind"]), ("deny", "owner"))
        self.assertEqual([s[0] for s in specs_owner], ["reg_denied"])

    def test_spent_c2_bypass_row_named(self):
        rows = [
            _row(1, "declared", owner=OWNER, cid="c1", claim_kind="other",
                 text="the cache is bounded", evidence=["cmd:pytest -q"], label="l1"),
            _row(2, "dispatched", owner=OWNER, cid="c1", round=1),
        ] + [
            _row(3 + i, "launch_denied", owner=OWNER, kind="prompt_mismatch", call=f"pm-{i}")
            for i in range(C2_CAP)
        ]
        self.assertEqual(F.c2_state(rows, owner=OWNER), {"run": C2_CAP, "spent": True, "bypass_written": False})

        fold = F.fold(rows, NOW + 10)
        res, specs = G.gate_decision(
            _dispatcher_agent_call("not valid json", call_id="tu-malformed"),
            rows, fold, NOW + 10, env=PROVE,
        )
        self.assertEqual(res["decision"], "allow")
        self.assertEqual(specs, [("bypass", None, OWNER, {"kind": "entry", "call": "tu-malformed"}, None)])

        rows_with_bypass = rows + [
            _row(10, "bypass", owner=OWNER, kind="entry", call="tu-malformed"),
        ]
        self.assertEqual(F.c2_state(rows_with_bypass, owner=OWNER)["bypass_written"], True)

        # Counted launch refusal (`prompt_mismatch`) on a distinct call is also bypassed with kind named.
        bad_launch = _reviewer_launch_call(
            R.reviewer_prompt([fold.dossier("c1")], 1) + "\nextra text",
            call_id="tu-pm-bypass",
        )
        res_pm, specs_pm = G.gate_decision(bad_launch, rows_with_bypass, F.fold(rows_with_bypass, NOW + 11), NOW + 11, env=PROVE)
        self.assertEqual(res_pm["decision"], "allow")
        self.assertEqual(specs_pm, [("bypass", None, OWNER, {"kind": "prompt_mismatch", "call": "tu-pm-bypass"}, None)])

        # Uncounted `round` refusal stays denied even when C2 is genuinely spent.
        wrong_round = _reviewer_launch_call(
            R.reviewer_prompt([fold.dossier("c1")], 2),
            call_id="tu-round-denied",
        )
        res_rnd, specs_rnd = G.gate_decision(wrong_round, rows_with_bypass, F.fold(rows_with_bypass, NOW + 12), NOW + 12, env=PROVE)
        self.assertEqual((res_rnd["decision"], res_rnd["kind"]), ("deny", "round"))
        self.assertEqual([s[0] for s in specs_rnd], ["launch_denied"])

    def test_other_launch_denied_kinds_still_count(self):
        non_round = [k for k in S.schema()["launch_denied_kinds"] if k != "round"]
        self.assertEqual(sorted(non_round), ["header", "prompt_mismatch", "seat_cap"])

        for lkind in non_round:
            with self.subTest(launch_denied_kind=lkind):
                rows = [_row(1 + i, "launch_denied", kind=lkind, call=f"{lkind}-{i}") for i in range(C2_CAP)]
                self.assertEqual(F.c2_state(rows, owner=OWNER), {"run": C2_CAP, "spent": True, "bypass_written": False})
                dedup = [_row(1, "launch_denied", kind=lkind, call="dup"), _row(2, "launch_denied", kind=lkind, call="dup")]
                self.assertEqual(F.c2_state(dedup, owner=OWNER)["run"], 1)

        for rkind in ("reg_denied", "lineage_cap"):
            with self.subTest(refusal_row_kind=rkind):
                rows = [_row(1 + i, rkind, kind="entry", call=f"{rkind}-{i}") for i in range(C2_CAP)]
                self.assertEqual(F.c2_state(rows, owner=OWNER), {"run": C2_CAP, "spent": True, "bypass_written": False})

        # Skip must sit before `calls.add`: a `round` row sharing `call` with a counted refusal does not swallow it.
        shared_call_rows = [
            _row(1, "launch_denied", kind="round", call="shared-call"),
            _row(2, "launch_denied", kind="prompt_mismatch", call="shared-call"),
        ]
        self.assertEqual(F.c2_state(shared_call_rows, owner=OWNER), {"run": 1, "spent": False, "bypass_written": False})

    def test_c2_counts_prompt_mismatch_not_round(self):
        rounds = [_row(1 + i, "launch_denied", kind="round", call=f"r-{i}") for i in range(5)]
        pm = _row(10, "launch_denied", kind="prompt_mismatch", call="pm-0")

        self.assertEqual(F.c2_state(rounds + [pm], owner=OWNER), {"run": 1, "spent": False, "bypass_written": False})
        self.assertEqual(F.c2_state([pm] + rounds, owner=OWNER), {"run": 1, "spent": False, "bypass_written": False})
        self.assertEqual(F.c2_state(rounds + [pm]), {"run": 1, "spent": False, "bypass_written": False})

    def test_c2_replay_recorded_ledger(self):
        with open(FIXTURE, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]

        # Session-wide and per-owner counts match the hand count of counted refusal rows.
        self.assertEqual(F.c2_state(rows), _hand_count_c2(rows))
        owners = sorted({r.get("owner") for r in F.usable_rows(rows) if r.get("owner")})
        for owner in owners:
            self.assertEqual(F.c2_state(rows, owner=owner), _hand_count_c2(rows, owner=owner), owner)

        # In run2_89e8a9ea_ledger.jsonl, seqs 239, 240, 246 are `launch_denied(round)` for a1ca0426aae665acd.
        round_owner = "89e8a9ea-7759-4449-9704-1945ee934e16:a1ca0426aae665acd"
        self.assertEqual(F.c2_state(rows, owner=round_owner), {"run": 0, "spent": False, "bypass_written": False})
        self.assertEqual(F.c2_state(rows[:246]), {"run": 0, "spent": False, "bypass_written": False})
        self.assertEqual(F.c2_state(rows), {"run": 1, "spent": False, "bypass_written": False})
        self.assertEqual(
            F.c2_state(rows, owner="89e8a9ea-7759-4449-9704-1945ee934e16:main"),
            {"run": 2, "spent": False, "bypass_written": False},
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
