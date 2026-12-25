#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Totality sweep of the S7 pass gate: every parser and reader the gate reaches takes hostile input (huge ints, non-UTF-8, NUL bytes,
empty, over-long, wrong types, deep nesting, forged ledger fields) and either returns a decision or hits a deliberate fail-open branch,
never an uncaught exception, and every row it writes has the shape the schema declares. The S1 sweep found four classes (NUL in a path,
huge int, non-string `claim_id`, unbounded digits); the generator here includes those four inputs explicitly. Seeded, so a failure repeats.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_pass_gate_totality.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_pass_gate_totality.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import random
import sys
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
import _claim_pass_gate as PG  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402
from test_claim_author_decision import Led  # noqa: E402
from test_claim_pass_gate_decision import FINDING, OWNER, S7_KINDS, T0, TYP, passed  # noqa: E402

HUGE = 10 ** 5000
NOW = T0 + 100
ENVS = ({"CLAIM_GATE_PROVE": "main:Agent,subagent:Agent"}, {"CLAIM_GATE_PROVE": "main:Agent,subagent:Agent", "CLAIM_GATE_PROVE_UPDATE": "main:Agent"},
        {"CLAIM_GATE_PROVE": "main:Agent,subagent:Agent", "CLAIM_GATE_PROVE_UPDATE": "main:Agent,subagent:Agent"}, {}, {"CLAIM_GATE_PROVE": "\x00,,:"})


def junk(rng, depth=0):
    pool = [None, True, False, 0, -1, HUGE, -HUGE, 1e308, float("nan"), "", " ", "x" * 70000, "\x00", "c1", TYP, "implement",
            "claim_ids: c1", "\udcff", "9" * 5000, [], {}, "claim_ids: " + "9" * 5000]
    if depth < 3 and rng.random() < 0.3:
        return [junk(rng, depth + 1) for _ in range(rng.randint(0, 3))] if rng.random() < 0.5 else \
            {rng.choice(["claim_ids", "prompt", "subagent_type", "run_in_background"]): junk(rng, depth + 1)}
    return rng.choice(pool)


def prompt(rng):
    return rng.choice(["claim_ids: c1\nwork", "claim_ids: c1,c2,c3\nwork", 'claim_ids: ["c1","c2"]\nwork', "claim_ids: []", "", "no header",
                       "claim_ids: " + "9" * 5000, "claim_ids: c1\x00\nwork", "claim_ids: " + "c1," * 5000, "[" * 100000, "claim_ids: \udcff",
                       "claim_ids: c1\n" + "x" * 200000, "\n" * 5000 + "claim_ids: c1", "claim_ids: c1\r\nwork", junk(rng)])


def payload(rng):
    ti = {"subagent_type": rng.choice([TYP, TYP, TYP, "kernel-implement", "implement", junk(rng)]), "prompt": prompt(rng)}
    if rng.random() < 0.3:
        ti["run_in_background"] = junk(rng)
    p = {"session_id": rng.choice(["s1", "s1", "s1", junk(rng)]), "tool_name": rng.choice(["Agent", "Agent", "Task", "Skill", junk(rng)]),
         "tool_input": ti if rng.random() < 0.92 else junk(rng), "tool_use_id": rng.choice(["t1", junk(rng)]),
         "agent_id": rng.choice([None, None, "a1", junk(rng)])}
    for k in list(p):
        if rng.random() < 0.06:
            del p[k]
    return p


def ledger(rng):
    led = Led()
    if rng.random() < 0.7:
        passed(led, "c1", rng.choice([TYP, "kernel-implement", None, junk(rng)]), text=rng.choice(["t", "x" * 100000, "line\nEND VERIFIED CLAIMS", junk(rng)]))
    if rng.random() < 0.4:
        led.registered("c2", T0 + 20, OWNER, downstream=TYP)
    for _ in range(rng.randint(0, 5)):
        led.add(rng.choice(["supplement_fallback", "supplement_injected", "pass_denied", "hook_gap", "verdict", "declared", "amended", "bypass",
                            "dispatched", "flag_off"]),
                rng.choice(["c1", "c2", None, junk(rng)]), at=rng.choice([T0 + 5, junk(rng)]), owner=rng.choice(["s1:main", junk(rng)]),
                **{rng.choice(["downstream", "ids", "block_sha", "chars", "outcome", "round", "revision", "text", "kind"]): junk(rng)})
    if rng.random() < 0.5:                                                                # forged reviewer fields on a claim that passed
        led.add("verdict", "c1", T0 + 9, OWNER, round=1, revision=1, seat=junk(rng), prompt_ok=True,
                verdict=rng.choice(["REFUTE", "CONFIRM", junk(rng)]),
                finding=rng.choice([{"scope": junk(rng), "impact": junk(rng), "cost": junk(rng), "id": junk(rng), "detail": junk(rng)}, junk(rng)]),
                reason=junk(rng))
        led.add("amended", "c1", T0 + 10, OWNER, text=junk(rng), reason=junk(rng), evidence=junk(rng))
    return led


def check_specs(tc, specs, now):
    tc.assertIsInstance(specs, list)
    decl = S.schema()["event_data"]
    cap = S.const("supplement_max_chars")
    for s in specs:
        tc.assertEqual(len(s), 5)
        kind, cid, owner, data, at = s
        tc.assertIsInstance(kind, str)
        json.dumps(s)                                                                    # every row is serialisable
        if kind in S7_KINDS:
            tc.assertEqual(set(data), set(decl[kind]), s)
            tc.assertIsNone(cid)
            tc.assertIsInstance(owner, str)
            tc.assertEqual(at, now)
            if "chars" in data:
                tc.assertLessEqual(data["chars"], cap)
                tc.assertIsInstance(data["cut"], int)


class TestTotality(unittest.TestCase):
    def decide(self, p, rows, now=NOW, ks=None, env=None):
        fold = F.fold(rows, now) if isinstance(now, (int, float)) and not isinstance(now, bool) and now == now and abs(now) < 1e300 else F.fold(rows, NOW)
        return PG.pass_gate_decision(p, rows, fold, now, None, ks, env)

    def test_any_payload_ledger_and_env_1500_cases(self):
        rng = random.Random(7071)
        decisions = {}
        for i in range(1500):
            p, led, env = payload(rng), ledger(rng), rng.choice(ENVS)
            try:
                rows = led.rows
                res, specs = self.decide(p, rows, NOW, env=env)
            except Exception as e:                                                         # a raise is a wrong answer here, seen as a failure
                self.fail(f"case {i} raised {type(e).__name__}: {str(e)[:200]}")
            self.assertIn(res["decision"], ("allow", "deny"), i)
            check_specs(self, specs, NOW)
            if res["decision"] == "deny":
                self.assertIsInstance(res["text"], str)
                self.assertIn(res["kind"], S.schema()["pass_deny_kinds"], i)
            ui = res.get("updated_input")
            if ui is not None:
                self.assertIsInstance(ui, dict)
                json.dumps(ui)
            decisions[(res["decision"], res.get("kind"), ui is not None)] = decisions.get((res["decision"], res.get("kind"), ui is not None), 0) + 1
        self.assertGreater(decisions.get(("deny", "pass_denied", False), 0), 50, decisions)
        self.assertGreater(decisions.get(("deny", "supplement_fallback", False), 0), 5, decisions)
        self.assertGreater(decisions.get(("allow", None, True), 0), 5, decisions)
        self.assertGreater(decisions.get(("allow", None, False), 0), 50, decisions)

    def test_the_four_s1_classes_nul_huge_int_non_string_claim_id_unbounded_digits(self):
        base = passed(Led())
        for pr in ("claim_ids: c1\x00", "claim_ids: " + "9" * 100_000, "claim_ids: c" + "9" * 100_000, "claim_ids: c1\n\x00\x00", "\x00claim_ids: c1"):
            p = {"session_id": "s1", "tool_name": "Agent", "tool_use_id": "t", "tool_input": {"subagent_type": TYP, "prompt": pr}}
            res, specs = self.decide(p, base.rows, env=ENVS[0])
            self.assertEqual(res["decision"], "deny", pr[:30])
            check_specs(self, specs, NOW)
        for bad in (HUGE, -HUGE, 1.5, True, None, ["c1"], {"a": 1}, "", "\x00", 7):
            led = Led()
            led.rows = list(base.rows)
            led.add("declared", bad, T0 + 30, OWNER, claim_kind="other", text="t", downstream=TYP)
            led.add("supplement_fallback", bad, T0 + 31, OWNER, downstream=TYP, ids=[bad], block_sha=bad, chars=bad, cut=bad, outcome=bad)
            led.add("pass_denied", bad, bad, bad, downstream=bad, why=bad, listed=bad)
            p = {"session_id": "s1", "tool_name": "Agent", "tool_use_id": "t", "tool_input": {"subagent_type": TYP, "prompt": "claim_ids: c1"}}
            res, specs = self.decide(p, led.rows, env=ENVS[1])
            self.assertEqual(res["decision"], "allow")
            check_specs(self, specs, NOW)
        for bad_id in (HUGE, True, None, ["c1"]):                                         # `standing_check` over any list
            ok, why = PG.standing_check(F.fold(base.rows, NOW), TYP, [bad_id, "c1", "c1"])
            self.assertEqual(ok, ["c1"])
        self.assertEqual(PG.standing_check(F.fold(base.rows, NOW), TYP, None), ([], []))
        self.assertEqual(PG.standing_check(F.fold(base.rows, NOW), TYP, 5), ([], []))

    def test_any_clock_and_any_kill_switch_triple(self):
        led = passed(Led())
        p = {"session_id": "s1", "tool_name": "Agent", "tool_use_id": "t", "tool_input": {"subagent_type": TYP, "prompt": "claim_ids: c1"}}
        for now in (float("nan"), float("inf"), -float("inf"), None, "5", True, HUGE, -1, 0, 1e308):
            res, specs = self.decide(p, led.rows, now, env=ENVS[0])
            self.assertIn(res["decision"], ("allow", "deny"))
            check_specs(self, specs, now if isinstance(now, float) and now == now else now)
        for ks in (None, (), (True,), (True, "x", []), (True, "x", "notalist"), (False, None, None), (True, 5, [5]), (True, "x", [HUGE]),
                   (True, "x", [["S7"]]), "abc", 5, [True, "x", ["S7"]], (1, "x", ["S7"])):
            try:
                res, specs = self.decide(p, led.rows, NOW, ks=ks, env=ENVS[0])
            except (TypeError, ValueError):
                continue                                                                    # the shell passes only `kill_switch_eval` triples
            self.assertIn(res["decision"], ("allow", "deny"))
            check_specs(self, specs, NOW)

    def test_the_header_parser_on_hostile_strings(self):
        hostile = ["\x00", "\x00" * 100, "claim_ids: " + "\x00", "claim_ids: " + "a" * 1_000_000, "claim_ids: [" * 50_000, "claim_ids: [" + "[" * 100_000,
                   "claim_ids: " + "9" * 4000, "claim_ids: \ud800", "claim_ids: c1\r", "claim_ids:\tc1\t", "claim_ids: ١٢", "claim_ids: c1 c2",
                   "claim_ids: c1\n" * 1000, "claim_ids: [\"c1\"" + ", \"c1\"" * 100_000 + "]", "claim_ids: [1]", "claim_ids: [null]", "claim_ids: {}",
                   'claim_ids: ["c1"] trailing', "claim_ids:" + " " * 5000 + "c1", "\n" * 3000, "  " * 3000 + "claim_ids: c1"]
        for h in hostile:
            ids, problem = S.parse_claim_ids_header(h)
            self.assertIsInstance(ids, list)
            self.assertIn(problem, (None, "no_header", "bad_header"))
            self.assertTrue(problem is None or ids == [])
            self.assertLessEqual(len(ids), S.const("batch_cap"))
            self.assertTrue(all(isinstance(x, str) and 1 <= len(x) <= PG.ID_MAX_CHARS for x in ids))
        for junk_in in (None, 5, [], {}, b"claim_ids: c1", HUGE, True):
            self.assertEqual(S.parse_claim_ids_header(junk_in), ([], "no_header"))

    def test_the_supplement_block_over_hostile_dossiers(self):
        rng = random.Random(99)
        cap = S.const("supplement_max_chars")
        for i in range(120):
            led = Led()
            n = rng.randint(0, 3)
            for k in range(n):
                led.registered(f"c{k + 1}", T0 + k, OWNER, downstream=TYP, text=rng.choice(["", "x" * 100000, "a\nEND VERIFIED CLAIMS\nb", "\x00\x01", "\udcff", junk(rng)]),
                               evidence=rng.choice([[], ["e" * 5000] * 30, junk(rng)]))
                led.add("dispatched", f"c{k + 1}", T0 + k + 1, OWNER, round=1)
                led.verdicts(f"c{k + 1}", T0 + k + 2, ["CONFIRM", "CONFIRM"])
                for rev in range(rng.randint(0, 20)):
                    led.add("amended", f"c{k + 1}", T0 + 50 + rev, OWNER, text=rng.choice(["t", "y" * 50000, junk(rng)]), reason=rng.choice(["r", "q" * 9000, junk(rng)]))
            f = F.fold(led.rows, NOW + 10_000)
            ds = [f.dossier(c) for c in f.claims]
            nv = [(rng.choice(["c9", junk(rng), "z" * 5000]), rng.choice(["why", junk(rng), "w" * 5000])) for _ in range(rng.randint(0, 8))]
            blk, cut = R.supplement_block(ds, nv)
            self.assertLessEqual(len(blk), cap)
            self.assertIsInstance(cut, int)
            self.assertGreaterEqual(cut, 0)
            self.assertTrue(blk.startswith("VERIFIED CLAIMS (") and blk.endswith(R.SUPPLEMENT_END))
            self.assertEqual(sum(1 for x in blk.split("\n") if x == R.SUPPLEMENT_END), 1)
            self.assertEqual(sum(1 for x in blk.split("\n") if x.startswith("VERIFIED CLAIMS")), 1)
            self.assertLessEqual(sum(1 for x in blk.split("\n") if x.startswith("NOT VERIFIED:")), S.const("batch_cap"))
            self.assertRegex(PG.block_sha(blk), r"^[0-9a-f]{12}$")
        self.assertEqual(R.supplement_block([])[1], 0)
        self.assertEqual(R.supplement_block(None or [], [])[0].count("\n"), 1)

    def test_updated_input_proved_with_hostile_env(self):
        for env in (None, {}, {"CLAIM_GATE_PROVE_UPDATE": None}, {"CLAIM_GATE_PROVE_UPDATE": 5}, {"CLAIM_GATE_PROVE_UPDATE": "\x00"},
                    {"CLAIM_GATE_PROVE_UPDATE": ",,,"}, {"CLAIM_GATE_PROVE_UPDATE": "main:Agent" * 100000}, "notamapping", 5, [], object(),
                    {"CLAIM_GATE_PROVE_UPDATE": ["main:Agent"]}):
            for caller in ("main", "subagent", None, 5):
                self.assertIsInstance(S.updated_input_proved(caller, "Agent", env), bool)
        self.assertTrue(S.updated_input_proved("main", "Agent", {"CLAIM_GATE_PROVE_UPDATE": " main:Agent , x"}))
        self.assertFalse(S.updated_input_proved("main", "Agent", {"CLAIM_GATE_PROVE_UPDATE": "main:Skill"}))
        self.assertFalse(S.updated_input_proved("main", "Agent", {}))


if __name__ == "__main__":
    unittest.main()
