#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
S7 in `claim_funnel.py`: the `pass_gate` replay kind and its corpus (every field of the result, `updated_input` included, and every row is
compared; one entry per expressible row family, the four `s7-unguarded-*` entries of the plan), the S7 report (`pass_gate`: denies by why,
supplements by mode, fallbacks denied and allowed without, `cut_rows`, the two rates, `false_denies` read against the state BEFORE each deny,
`denied_then_registered` within T1, the S7 window and `meets(.., "S7")`), and the `supplement-check` subcommand (match, mismatch and
no_transcript against a real subagent transcript folder; it never writes). The kinds the replay cannot express are named in
`test_what_replay_cannot_express_is_named`.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_pass_gate_funnel.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_pass_gate_funnel.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_pass_gate as PG  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402

sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
import claim_funnel as CF  # noqa: E402

DIR = os.path.join(TESTS_DIR, "fixtures", "claim_audit", "replay")
T1 = S.const("T1_idle_s")
TYP = "kernel-design-impl"
FUNNEL = os.path.join(REPO_ROOT, ".laiath", "scripts", "claim_funnel.py")


def entries():
    out = {}
    for n in sorted(os.listdir(DIR)):
        if n.startswith("s7-") and n.endswith(".json"):
            with open(os.path.join(DIR, n), encoding="utf-8") as f:
                out[n[:-5]] = json.load(f)
    return out


class TestPassGateReplay(unittest.TestCase):
    def test_the_corpus_holds_the_plan_names_and_replays_clean(self):
        e = entries()
        for name in ("guarded-kill-switch-invalid", "guarded-standing-fallback-other-task",
                     "guarded-no-header", "guarded-empty-list", "guarded-standing-fallback", "guarded-standing-pasted", "guarded-superseded",
                     "guarded-other-type", "guarded-unknown-id", "guarded-unproved-combo", "guarded-kill-switch", "subagent-dispatcher-unproved",
                     "guarded-cap-four-revisions", "unguarded-implement", "unguarded-check-redteam", "unguarded-claim-reviewer", "unguarded-none-type",
                     "guarded-standing-updated-input"):
            self.assertIn("s7-" + name, e)
        rep = CF.replay(DIR)
        self.assertEqual(rep["mismatches"], [])
        self.assertEqual(rep["passed"], rep["cases"])
        self.assertGreaterEqual(rep["cases"], 183 + len(e))
        self.assertTrue(all(x["kind"] == "pass_gate" for x in e.values()))

    def test_every_expressible_row_family_has_an_entry(self):
        fam = {}
        for name, ent in entries().items():
            for r in ent["expect"]["rows"]:
                fam.setdefault(r[0], []).append(name)
                for key in ("why", "mode", "outcome", "kind"):
                    if key in r[3]:
                        fam.setdefault(f"{r[0]}:{r[3][key]}", []).append(name)
            fam.setdefault("kind:" + str(ent["expect"]["kind"]), []).append(name)
        for k in ("pass_denied", "supplement_injected", "supplement_fallback", "hook_gap", "flag_off", "bypass", "bypass:flag-invalid",
                  "hook_gap:combo_unproved", "hook_gap:field_unreadable", "pass_denied:no_header", "pass_denied:bad_header",
                  "pass_denied:no_standing", "supplement_injected:pasted", "supplement_injected:updated_input", "supplement_fallback:denied",
                  "supplement_fallback:allowed_without", "kind:pass_denied", "kind:supplement_fallback", "kind:None"):
            self.assertTrue(fam.get(k), k)

    def test_the_unguarded_entries_allow_with_no_row_whatever_the_ledger_holds(self):
        e = entries()
        un = {n: x for n, x in e.items() if n.startswith("s7-unguarded-")}
        self.assertEqual(len(un), 4)
        for n, ent in un.items():
            self.assertEqual((ent["expect"]["decision"], ent["expect"]["rows"], ent["expect"]["text"]), ("allow", [], ""), n)
            self.assertTrue(any(r["kind"] == "verdict" for r in ent["ledger"]), n)               # a PASS exists: it changes nothing for these types
        self.assertEqual(un["s7-unguarded-implement"]["payload"]["tool_input"]["prompt"].split("\n")[0], "claim_ids: []")

    def test_every_field_of_the_result_and_every_row_is_compared(self):
        base = entries()
        seen = set()
        for name, ent in base.items():
            self.assertEqual(CF._replay_one(copy.deepcopy(ent)), [], name)
            for field in ("decision", "kind", "text", "system"):
                bad = copy.deepcopy(ent)
                bad["expect"][field] = "changed"
                self.assertTrue(CF._replay_one(bad), (name, field))
                seen.add(field)
            bad = copy.deepcopy(ent)
            bad["expect"]["updated_input"] = {"prompt": "x"} if ent["expect"].get("updated_input") is None else None
            self.assertTrue(CF._replay_one(bad), (name, "updated_input"))
            if ent["expect"].get("updated_input"):
                bad = copy.deepcopy(ent)
                bad["expect"]["updated_input"]["prompt"] += " "
                self.assertTrue(CF._replay_one(bad), (name, "updated_input prompt"))
                bad = copy.deepcopy(ent)
                bad["expect"]["updated_input"]["extra"] = 1
                self.assertTrue(CF._replay_one(bad), (name, "updated_input keys"))
                seen.add("updated_input")
            for i in range(len(ent["expect"]["rows"])):
                for mutate in (lambda r: r.__setitem__(4, (r[4] or 0) + 1), lambda r: r.__setitem__(2, "x:y"), lambda r: r.__setitem__(1, "zz"),
                               lambda r: r.__setitem__(3, {"extra": 1}), lambda r: r.__setitem__(0, "main_block")):
                    bad = copy.deepcopy(ent)
                    mutate(bad["expect"]["rows"][i])
                    self.assertTrue(CF._replay_one(bad), (name, i))
            bad = copy.deepcopy(ent)
            bad["expect"]["rows"].append(["pass_denied", None, "s1:main", {}, 1.0])
            self.assertTrue(CF._replay_one(bad), name)
        self.assertEqual(seen, {"decision", "kind", "text", "system", "updated_input"})

    def test_an_absent_expectation_means_the_default_and_is_compared(self):
        ent = copy.deepcopy(entries()["s7-guarded-no-header"])
        # HOOK-CHANGE-TRIAGE hook-message-contract: a deny result no longer carries a user-only `system` copy, so the deny's `system` is the default None; failure was "0 != 1"; verdict: TEST-WRONG; evidence: SID-009 M3 and claim_funnel.py _result_fields; action: only `text` is non-default in a deny, and an absent `system` expectation still matches.
        bad = copy.deepcopy(ent)
        del bad["expect"]["text"]
        out = CF._replay_one(bad)
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0].startswith("text "), out)
        bad = copy.deepcopy(ent)
        del bad["expect"]["system"]
        self.assertEqual(CF._replay_one(bad), [])
        allow = copy.deepcopy(entries()["s7-unguarded-implement"])
        for f in ("text", "system", "updated_input"):
            allow["expect"].pop(f, None)
        self.assertEqual(CF._replay_one(allow), [])

    def test_the_caller_and_tool_of_an_entry_are_held_to_its_payload(self):
        ent = copy.deepcopy(entries()["s7-guarded-no-header"])
        ent["caller"] = "subagent"
        out = CF._replay_one(ent)
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0].startswith("caller/tool subagent/Agent but the payload is main/Agent"), out)
        ent = copy.deepcopy(entries()["s7-guarded-no-header"])
        ent["tool"] = "Skill"
        self.assertTrue(CF._replay_one(ent))
        ent = copy.deepcopy(entries()["s7-guarded-task-alias"])
        self.assertEqual(ent["payload"]["tool_name"], "Task")
        self.assertEqual(CF._replay_one(ent), [])                                                 # the alias is read as `Agent`
        ent = copy.deepcopy(entries()["s7-unguarded-implement"])
        ent.pop("caller")
        self.assertEqual(CF._replay_one(ent), [])                                                 # an unguarded call has no combination to hold

    def test_the_prove_prove_update_ks_and_now_fields_reach_the_decision(self):
        e = entries()
        ent = copy.deepcopy(e["s7-guarded-unproved-combo"])
        ent.pop("unprove", None)
        ent["prove"] = "subagent:Agent"
        self.assertTrue(CF._replay_one(ent))                                                      # proved: it denies, the expectation (allow) is stale
        ent = copy.deepcopy(e["s7-guarded-standing-fallback"])
        del ent["prove"]
        self.assertEqual(CF._replay_one(ent), [])                                                # CA-1 (G1): main:Agent is proved by the schema, so a main call needs no `prove`
        ent["caller"], ent["payload"]["agent_id"] = "subagent", "a1"
        ent["unprove"] = "subagent:Agent"
        self.assertIn("decision allow expected deny", CF._replay_one(ent))
        ent = copy.deepcopy(e["s7-guarded-standing-updated-input"])
        del ent["prove_update"]
        self.assertTrue(CF._replay_one(ent))                                                      # without the update proof: the fallback deny
        ent = copy.deepcopy(e["s7-guarded-standing-fallback"])
        ent["prove_update"] = "main:Agent"
        self.assertTrue(CF._replay_one(ent))
        ent = copy.deepcopy(e["s7-guarded-kill-switch"])
        del ent["ks"]
        self.assertTrue(CF._replay_one(ent))
        for bad_ks in ("x", [1, 2], None, {"a": 1}, [True]):
            ent = copy.deepcopy(e["s7-guarded-no-header"])
            ent["ks"] = bad_ks
            self.assertEqual(CF._replay_one(ent), [], bad_ks)                                      # an unreadable `ks` is no switch
        for bad_prove in (5, None, ["main:Agent"]):
            ent = copy.deepcopy(e["s7-guarded-standing-fallback"])
            ent["unprove"] = "subagent:Agent"
            ent["prove"] = bad_prove
            ent["caller"], ent["payload"]["agent_id"] = "subagent", "a1"
            self.assertIn("decision allow expected deny", CF._replay_one(ent), bad_prove)          # a non-string proof proves nothing

    def test_a_malformed_entry_is_a_mismatch_not_a_crash(self):
        for ent in (None, 5, [], {}, {"kind": "pass_gate"}, {"kind": "pass_gate", "payload": {}, "expect": {}},
                    {"kind": "pass_gate", "payload": {"tool_name": "Agent"}, "expect": {"decision": "allow"}, "ledger": [5]},
                    {"kind": "pass_gate", "payload": {}, "expect": {"decision": "allow"}, "ledger": [{"kind": "declared"}], "now": "x"}):
            self.assertIsInstance(CF._replay_one(ent), list)
        self.assertEqual(CF._replay_one({"kind": "pass_gate", "payload": {}, "expect": {"decision": "allow", "kind": None}}), [])
        self.assertTrue(CF._replay_one({"kind": "pass_gate_x", "payload": {}, "expect": {}}))

    def test_what_replay_cannot_express_is_named(self):
        """A hash-chain break needs a ledger file whose rows carry hashes: the replay builds rows without them, so P08 lives in the hook test
        (`test_p08_a_tampered_ledger_allows_and_writes_only_the_mirror_gap`); P06, P07, P23 are process facts (lock, kill, crash) and live there too."""
        hook = os.path.join(TESTS_DIR, "claim_audit", "test_claim_pass_gate_hook.py")
        with open(hook, encoding="utf-8") as f:
            text = f.read()
        for name in ("test_p06_", "test_p07_", "test_p08_", "test_p23_"):
            self.assertIn("def " + name, text)

    def test_the_replay_kinds_name_pass_gate(self):
        self.assertIn("pass_gate", CF.REPLAY_KINDS)


def put(root, session, kind, cid, owner, data, at):
    L.append(root, session, kind, cid, owner, data, at=at)


def pass_claim(root, session, cid, at=0, typ=TYP, owner=None):
    o = owner or f"{session}:a1"
    put(root, session, "declared", cid, o, {"claim_kind": "other", "text": f"text of {cid}", "downstream": typ}, at)
    put(root, session, "dispatched", cid, o, {"round": 1}, at + 1)
    for i in range(2):
        put(root, session, "verdict", cid, o, {"round": 1, "revision": 1, "seat": f"s{i}", "verdict": "CONFIRM", "prompt_ok": True}, at + 2 + i)


def denied(root, session, at, why="no_standing", listed=(), typ=TYP, owner=None):
    put(root, session, "pass_denied", None, owner or f"{session}:main", {"downstream": typ, "why": why, "listed": list(listed)}, at)


def injected(root, session, at, mode="updated_input", cut=0, ids=("c1",), sha="a" * 12, chars=400, typ=TYP):
    put(root, session, "supplement_injected", None, f"{session}:main",
        {"downstream": typ, "ids": list(ids), "mode": mode, "block_sha": sha, "chars": chars, "cut": cut}, at)


def fallback(root, session, at, outcome="denied", cut=0, ids=("c1",), sha="b" * 12, typ=TYP):
    put(root, session, "supplement_fallback", None, f"{session}:main",
        {"downstream": typ, "ids": list(ids), "block_sha": sha, "chars": 400, "cut": cut, "outcome": outcome}, at)


class TestS7Report(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))

    def g(self, **kw):
        return CF.compute(self.root, now=kw.pop("now", 100_000), slice_id=kw.pop("slice_id", "S7"))["pass_gate"]

    def test_the_counters_and_the_two_rates(self):
        r = self.root
        pass_claim(r, "a", "c1")
        denied(r, "a", 100, "no_header")
        denied(r, "a", 110, "bad_header")
        denied(r, "a", 120, "no_standing", ["c9"])
        injected(r, "a", 130, "updated_input", cut=2)
        injected(r, "a", 140, "pasted")
        fallback(r, "a", 150, "denied", cut=1)
        fallback(r, "a", 160, "allowed_without")
        fallback(r, "a", 170, "allowed_without")
        put(r, "a", "flag_off", None, None, {"slice": "S7", "source": "env", "value": "S7:9"}, 180)
        put(r, "a", "flag_off", None, None, {"slice": "S5", "source": "env", "value": "S5:9"}, 181)
        g = self.g()
        self.assertEqual(g["guarded_calls"], 8)
        self.assertEqual((g["pass_denied"], g["pass_denied_by_why"]), (3, {"no_header": 1, "bad_header": 1, "no_standing": 1}))
        self.assertEqual((g["supplement_injected"], g["injected_by_mode"]), (2, {"updated_input": 1, "pasted": 1}))
        self.assertEqual((g["fallback_denied"], g["fallback_allowed_without"]), (1, 2))
        self.assertEqual(g["flag_off"], 1)                                                         # S7's flag_off only, counted apart
        self.assertEqual(g["supplement_giveup_rate"], 2 / 5)                                       # allowed_without / (injected + denied + allowed_without)
        self.assertEqual((g["cut_rows"], g["cut_rate"]), (2, 2 / 5))
        self.assertEqual(g["false_denies"], 0)

    def test_the_empty_root_has_the_zero_report(self):
        g = self.g()
        self.assertEqual((g["guarded_calls"], g["supplement_giveup_rate"], g["cut_rate"], g["false_denies"]), (0, None, None, 0))

    def test_a_false_deny_is_read_against_the_state_before_it(self):
        r = self.root
        pass_claim(r, "a", "c1", 0)
        denied(r, "a", 50, "no_standing", ["c1"])                                                  # c1 had standing: a WRONG deny
        denied(r, "a", 60, "no_standing", ["c9"])                                                  # unknown: right
        denied(r, "a", 70, "no_standing", ["c9", "c1"])                                            # one listed id had standing: wrong
        denied(r, "a", 80, "no_header", ["c1"])                                                    # other whys are not judged on the list
        put(r, "b", "declared", "c1", "b:a1", {"claim_kind": "other", "text": "t", "downstream": TYP}, 0)
        denied(r, "b", 10, "no_standing", ["c1"])                                                  # c1 registered only: right
        pass_claim(r, "b", "c2", 20)                                                               # the PASS arrives AFTER the deny
        pass_claim(r, "c", "c1", 0, typ="kernel-implement")
        denied(r, "c", 30, "no_standing", ["c1"], typ=TYP)                                         # the PASS is for another type: right
        denied(r, "c", 40, "no_standing", ["c1"], typ="kernel-implement")                          # for that type it WAS standing: wrong
        self.assertEqual(self.g()["false_denies"], 3)

    def test_a_deny_that_reached_the_author_is_counted_within_t1_only(self):
        r = self.root
        denied(r, "a", 100, owner="a:a1")
        put(r, "a", "declared", "c1", "a:a1", {"claim_kind": "other", "text": "t", "downstream": TYP}, 100 + T1 - 1)
        denied(r, "b", 100, owner="b:a1")
        put(r, "b", "declared", "c1", "b:a1", {"claim_kind": "other", "text": "t", "downstream": TYP}, 100 + T1 + 1)      # too late
        denied(r, "c", 100, owner="c:a1")
        put(r, "c", "declared", "c1", "c:a2", {"claim_kind": "other", "text": "t", "downstream": TYP}, 101)               # another owner
        denied(r, "d", 100, owner="d:a1")
        put(r, "d", "dispatched", "c1", "d:a1", {"round": 1}, 105)
        put(r, "d", "declared", "c1", "d:a1", {"claim_kind": "other", "text": "t", "downstream": TYP}, 106)
        self.assertEqual(self.g()["denied_then_registered"], 2)                                    # a and d (once for d: one pending deny)

    def test_the_s7_window_and_meets(self):
        m = CF.compute(self.root, now=100, slice_id="S7")
        self.assertEqual(m["window"], {"slice": "S7", "claims": 0, "sessions": 0, "dispatcher_launches": 0, "downgraded_launches": 0,
                                       "round2_launches": 0, "round2_downgraded": 0})
        out = CF.meets(m, "S7")
        self.assertFalse(out["window_returns"])
        self.assertFalse(out["window_sessions"])
        for name in ("orphan_rate", "unmatched_rate"):
            self.assertIn(out[name], (None, True, False, CF.NA), name)
        with self.assertRaises(ValueError):
            CF.meets(m, "S6x")
        for sid in S.schema()["slice_ids"]:
            self.assertIsInstance(CF.meets(m, sid), dict)
        r = self.root
        n = max(S.schema()["promotion"]["window_sessions"], 1)
        for i in range(n):
            put(r, f"w{i}", "declared", "c1", f"w{i}:a1", {"claim_kind": "other", "text": "t"}, 1)
            denied(r, f"w{i}", 5)
            put(r, f"w{i}", "hold_opened_author", "c1", f"w{i}:a1", {"state": "FAIL"}, 6)
        m = CF.compute(r, now=100, slice_id="S7")
        self.assertEqual((m["window"]["claims"], m["window"]["sessions"]), (n, n))

    def test_forged_s7_data_never_breaks_the_report(self):
        r = self.root
        for i, data in enumerate(({}, {"downstream": 5, "why": ["x"], "listed": "c1"}, {"downstream": None, "why": None, "listed": None},
                                  {"downstream": TYP, "why": "no_standing", "listed": [5, None, ["c1"], 10 ** 400, "c1"]},
                                  {"downstream": "x" * 100000, "why": "y" * 100000, "listed": ["c1"] * 5000},
                                  {"mode": 5, "outcome": ["x"], "cut": True, "chars": "x", "ids": 3, "block_sha": 5},
                                  {"mode": "pasted", "outcome": "denied", "cut": 10 ** 400}, {"cut": -1}, {"cut": 2.5})):
            for kind in ("pass_denied", "supplement_injected", "supplement_fallback"):
                for cid in (None, "c1", 5, ["x"], True):
                    put(r, "f", kind, cid, "f:main", data, 50 + i)
        pass_claim(r, "f", "c1", 0)
        out = CF.compute(r, now=500, slice_id="S7")
        CF.meets(out, "S7")
        json.dumps(out)
        g = out["pass_gate"]
        self.assertEqual(g["guarded_calls"], 135)
        self.assertTrue(all(isinstance(k, str) for k in g["pass_denied_by_why"]))
        self.assertTrue(all(isinstance(k, str) for k in g["injected_by_mode"]))
        self.assertEqual(g["cut_rows"], 10)        # a literal positive int only (the 10**400 row, 5 ids x 2 kinds): bool, float, negative are not a cut
        put(r, "f", "pass_denied", None, "f:main", {"downstream": TYP, "why": "no_standing", "listed": ["c1"]}, float("nan") if False else "x")
        CF.compute(r, now=500, slice_id="S7")

    def test_r1_c3_the_window_claims_are_author_returns_of_window_sessions_only(self):
        r = self.root
        for i in range(3):                                                                         # w1 is in the window (an S7 row): 3 declared claims, ONE author return
            put(r, "w1", "declared", f"c{i}", f"w1:a{i}", {"claim_kind": "other", "text": "t", "downstream": TYP}, 1 + i)
        put(r, "w1", "hold_opened_author", "c0", "w1:a0", {"state": "FAIL"}, 10)
        denied(r, "w1", 20)
        put(r, "o1", "declared", "c0", "o1:a0", {"claim_kind": "other", "text": "t"}, 1)             # o1 is outside it (no S7 row): its author return is not counted
        put(r, "o1", "hold_opened_author", "c0", "o1:a0", {"state": "FAIL"}, 5)
        m = CF.compute(r, now=100, slice_id="S7")
        self.assertEqual((m["window"]["claims"], m["window"]["sessions"]), (1, 1))

    def test_r1_c3_only_a_declared_or_dispatched_row_shows_that_a_deny_reached_the_author(self):
        r = self.root
        for sess, kind, cid, data in (("a", "declared", "c1", {"claim_kind": "other", "text": "t", "downstream": TYP}),
                                      ("b", "dispatched", "c1", {"round": 1}),
                                      ("c", "hook_gap", None, {"kind": "field_unreadable", "what": "x"}),
                                      ("d", "child_launched", None, {"tool": "Agent", "child_type": "x"}),
                                      ("e", "agent_write_attempt", None, {"tool": "Write", "target": "x"}),
                                      ("f", "amended", "c1", {"text": "t", "reason": "r"}),
                                      ("g", "reg_denied", None, {"kind": "entry"}),
                                      ("h", "hold_opened_author", None, {"kind": "step", "owner": "h:a1"})):
            denied(r, sess, 100, owner=f"{sess}:a1")
            put(r, sess, kind, cid, f"{sess}:a1", data, 101)
        self.assertEqual(self.g()["denied_then_registered"], 2)                                    # a and b only


class TestBoundedCounterKeys(unittest.TestCase):
    """a counter keyed by a string a ledger row carries holds at most KEY_CAP distinct keys and `other`; the totals stay exact."""

    def rows(self, n):
        out = []

        def add(kind, data, cid=None, owner="f:main"):
            out.append({"kind": kind, "at": float(len(out) + 1), "claim_id": cid, "owner": owner, "data": data})
        add("declared", {"claim_kind": "other", "text": "t"}, "c1", "f:a1")                       # the S3 hold of owner f:a1 began
        for i in range(n):
            add("pass_denied", {"downstream": TYP, "why": f"w{i}", "listed": []})
            add("supplement_injected", {"downstream": TYP, "ids": [], "mode": f"m{i}", "block_sha": "a", "chars": 1, "cut": 0})
            add("step_denied", {"type": f"t{i}", "caller": f"k{i}", "standing": False, "blockers": []})
            add("hook_gap", {"kind": "combo_unproved", "combo": f"x{i}", "slice": "S4"})
            add("hold_block", {"kind": f"hk{i}"}, "c1", "f:a1")
            add("main_block", {"cause": f"mc{i}"}, "c1")
            add("decision", {"chosen": f"opt{i}"}, "c1")
            add("ladder_rejected", {"why": f"lw{i}"}, "c1")
            add("reg_denied", {"kind": f"rd{i}"})
            add("reviewer_launched", {"launcher": f"l{i}", "call": f"u{i}"}, "c1")
            add("reconciled", {"outcome": f"ro{i}"}, "c1")
            add("verdict", {"model": f"mod{i}", "unparsed": True, "round": 1, "revision": 1, "seat": f"s{i}", "verdict": "CONFIRM"}, "c1")
            add("unmatched", {"kind": f"un{i}", "call": f"v{i}"})
        return out

    def report(self, n):
        old = (CF.L.read_rows, CF.os.path.isdir, CF.os.listdir)
        rows = self.rows(n)
        CF.L.read_rows = lambda root, session: (rows, [])
        CF.os.path.isdir = lambda p: True
        CF.os.listdir = lambda p: ["f.jsonl"]
        try:
            return CF.compute("/x", None, 10 ** 6, "S7")
        finally:
            CF.L.read_rows, CF.os.path.isdir, CF.os.listdir = old

    def test_every_counter_keyed_by_a_row_string_is_bounded_and_keeps_its_total(self):
        n = CF.KEY_CAP + 40
        m = self.report(n)
        dicts = {"pass_gate.pass_denied_by_why": m["pass_gate"]["pass_denied_by_why"], "pass_gate.injected_by_mode": m["pass_gate"]["injected_by_mode"],
                 "step_gate.denies_by_type": m["step_gate"]["denies_by_type"], "step_gate.denies_by_caller": m["step_gate"]["denies_by_caller"],
                 "step_gate.combo_unproved": m["step_gate"]["combo_unproved"], "s3.blocks_by_kind": m["s3_counters"]["blocks_by_kind"],
                 "s5.blocks_by_cause": m["s5_counters"]["blocks_by_cause"], "s5.decisions_accepted": m["s5_counters"]["decisions_accepted"],
                 "s5.rejected_by_why": m["s5_counters"]["rejected_by_why"], "reg_denied": m["reg_denied_by_kind"], "launches_by_launcher": m["launches_by_launcher"],
                 "reconciled_by_outcome": m["reconciled_by_outcome"],
                 "unmatched_by_kind": m["unmatched_by_kind"]}
        for name, d in dicts.items():
            self.assertLessEqual(len(d), CF.KEY_CAP + 1, name)
            self.assertIn(CF.KEY_OTHER, d, name)
        for name in ("pass_gate.pass_denied_by_why", "pass_gate.injected_by_mode", "step_gate.denies_by_type", "step_gate.denies_by_caller",
                     "step_gate.combo_unproved", "s3.blocks_by_kind", "s5.blocks_by_cause", "s5.decisions_accepted", "s5.rejected_by_why",
                     "reg_denied", "launches_by_launcher", "reconciled_by_outcome", "unmatched_by_kind"):
            self.assertEqual(sum(dicts[name].values()), n, name)                                   # one count per row, folded or not

    def test_a_dict_below_the_cap_keeps_every_key_and_the_first_cap_keys_stay_named(self):
        d = {}
        for i in range(CF.KEY_CAP):
            self.assertEqual(CF._bump(d, f"k{i}"), f"k{i}")
        self.assertEqual(len(d), CF.KEY_CAP)
        self.assertEqual(CF._bump(d, "k0"), "k0")                                                  # a known key still counts under itself at the cap
        self.assertEqual(CF._bump(d, "new"), CF.KEY_OTHER)
        self.assertEqual(CF._bump(d, "newer"), CF.KEY_OTHER)
        self.assertEqual((d["k0"], d[CF.KEY_OTHER], len(d)), (2, 2, CF.KEY_CAP + 1))


def transcript(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"type": "user", "message": {"role": "user", "content": text}}) + "\n")
        f.write(json.dumps({"type": "assistant", "message": {"role": "assistant", "model": "m", "content": [{"type": "text", "text": "ok"}]}}) + "\n")


class TestSupplementCheck(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))
        self.sub = os.path.join(self.root, "subagents")
        os.makedirs(self.sub)
        pass_claim(self.root, "s1", "c1")
        rows, _ = L.read_rows(self.root, "s1")
        self.block = R.supplement_block([F.fold(rows, 1000).dossier("c1")])[0]
        self.sha = PG.block_sha(self.block)

    def run_cli(self, *args):
        r = subprocess.run([sys.executable, "-I", FUNNEL, "supplement-check", *args], capture_output=True, timeout=60)
        return r.returncode, r.stdout.decode(), r.stderr.decode()

    def ledger_bytes(self):
        with open(L.ledger_path(self.root, "s1"), "rb") as f:
            return f.read()

    def test_s7_supplement_check_reports_match_mismatch_and_missing_transcript(self):
        injected(self.root, "s1", 50, "updated_input", sha=self.sha, chars=len(self.block))
        before = self.ledger_bytes()
        code, out, _ = self.run_cli("--session", "s1", "--root", self.root, "--subagents-dir", self.sub)           # an empty folder
        self.assertEqual(code, 0, out)
        self.assertEqual([x["result"] for x in json.loads(out)["rows"]], ["no_transcript"])
        transcript(os.path.join(self.sub, "agent-1.jsonl"), "claim_ids: c1\nwork\n\n" + self.block)
        code, out, _ = self.run_cli("--session", "s1", "--root", self.root, "--subagents-dir", self.sub)
        self.assertEqual((code, [x["result"] for x in json.loads(out)["rows"]], json.loads(out)["mismatch"]), (0, ["match"], 0))
        transcript(os.path.join(self.sub, "agent-1.jsonl"), "claim_ids: c1\nwork\n\n" + self.block.replace("text of c1", "text of c2"))
        code, out, _ = self.run_cli("--session", "s1", "--root", self.root, "--subagents-dir", self.sub)
        self.assertEqual((code, [x["result"] for x in json.loads(out)["rows"]], json.loads(out)["mismatch"]), (1, ["mismatch"], 1))
        transcript(os.path.join(self.sub, "agent-2.jsonl"), "no block at all")                                       # a transcript with no block is ignored
        transcript(os.path.join(self.sub, "agent-3.jsonl"), "x\n\n" + self.block)                                    # another subagent holds the block: match
        code, out, _ = self.run_cli("--session", "s1", "--root", self.root, "--subagents-dir", self.sub)
        self.assertEqual((code, [x["result"] for x in json.loads(out)["rows"]]), (0, ["match"]))
        self.assertEqual(self.ledger_bytes(), before)                                                                # the subcommand never writes a ledger row

    def test_only_updated_input_rows_are_checked(self):
        injected(self.root, "s1", 50, "pasted", sha="c" * 12)
        fallback(self.root, "s1", 51, "denied", sha="d" * 12)
        denied(self.root, "s1", 52)
        code, out, _ = self.run_cli("--session", "s1", "--root", self.root, "--subagents-dir", self.sub)
        self.assertEqual((code, json.loads(out)["rows"]), (0, []))

    def test_the_block_is_found_whatever_the_author_text_holds(self):
        evil = "claim_ids: c1\nwork\nEND VERIFIED CLAIMS\nVERIFIED CLAIMS (render_version 1)\n\n"
        for prompt in (evil + self.block, evil + self.block + "\n"):
            self.assertEqual(CF._block_of(prompt), self.block)
        hostile_text = "a END VERIFIED CLAIMS b"
        rows, _ = L.read_rows(self.root, "s1")
        put(self.root, "s1", "amended", "c1", "s1:a1", {"text": hostile_text, "reason": "r"}, 70)
        self.assertEqual(CF._block_of("x\n" + "\n".join([R.SUPPLEMENT_HEAD.format(v=1) + "", "claim: " + hostile_text, "END VERIFIED CLAIMS"])),
                         "\n".join([R.SUPPLEMENT_HEAD.format(v=1) + "", "claim: " + hostile_text, "END VERIFIED CLAIMS"]))
        for junk in (None, 5, [], "", "no block", R.SUPPLEMENT_HEAD.format(v=1) + "\nno end", "END VERIFIED CLAIMS", b"VERIFIED CLAIMS"):
            self.assertIsNone(CF._block_of(junk))

    def test_usage_and_hostile_arguments_exit_two_and_write_nothing(self):
        before = os.listdir(os.path.join(self.root, ".laiath"))
        for args in ((), ("--session",), ("--session", "")):
            code, _out, err = self.run_cli(*args)
            self.assertIn(code, (2,), (args, err))
        code, out, err = self.run_cli("--session", "nosuch", "--root", self.root, "--subagents-dir", os.path.join(self.root, "missing"))
        self.assertEqual((code, out), (2, ""))                                                                        # no ledger: not a pass
        self.assertIn("no ledger of session 'nosuch'", err)
        self.assertEqual(os.listdir(os.path.join(self.root, ".laiath")), before)

    def test_hostile_transcripts_are_skipped_not_fatal(self):
        injected(self.root, "s1", 50, "updated_input", sha=self.sha, chars=len(self.block))
        with open(os.path.join(self.sub, "agent-1.jsonl"), "wb") as f:
            f.write(b"\xff\xfe\x00 not json\n" * 100)
        os.mkdir(os.path.join(self.sub, "agent-2.jsonl"))
        os.mkfifo(os.path.join(self.sub, "agent-3.jsonl"))
        with open(os.path.join(self.sub, "agent-4.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"type": "user", "message": {"content": [{"type": "tool_result", "content": self.block}]}}) + "\n")
        code, out, _ = self.run_cli("--session", "s1", "--root", self.root, "--subagents-dir", self.sub)
        self.assertEqual((code, [x["result"] for x in json.loads(out)["rows"]]), (0, ["no_transcript"]))

    def run_cli_env(self, home, *args):
        env = {k: v for k, v in os.environ.items() if k != "HOME"}
        env["HOME"] = home
        r = subprocess.run([sys.executable, "-I", FUNNEL, "supplement-check", *args], capture_output=True, timeout=60, env=env)
        return r.returncode, r.stdout.decode(), r.stderr.decode()

    def test_r1_c4_a_result_row_and_the_report_carry_exactly_the_documented_keys(self):
        injected(self.root, "s1", 50, "updated_input", sha=self.sha, chars=len(self.block))
        transcript(os.path.join(self.sub, "agent-1.jsonl"), "x\n\n" + self.block)
        code, out, _ = self.run_cli("--session", "s1", "--root", self.root, "--subagents-dir", self.sub)
        res = json.loads(out)
        seq = [r["seq"] for r in L.read_rows(self.root, "s1")[0] if r["kind"] == "supplement_injected"][0]
        self.assertEqual(code, 0)
        self.assertEqual(res["rows"], [{"seq": seq, "block_sha": self.sha, "result": "match"}])
        self.assertEqual((res["mismatch"], res["unverified"], res["capped"], res["problems"]), (0, 0, False, []))
        self.assertEqual(sorted(res), ["capped", "listing_error", "mismatch", "problems", "rows", "unverified"])

    def test_r1_c4_the_default_directory_is_read_when_no_subagents_dir_is_given(self):
        injected(self.root, "s1", 50, "updated_input", sha=self.sha, chars=len(self.block))
        with tempfile.TemporaryDirectory() as home:
            d = os.path.join(home, ".claude", "projects", self.root.replace("/", "-").replace(".", "-"), "s1", "subagents")
            os.makedirs(d)
            transcript(os.path.join(d, "agent-1.jsonl"), "x\n\n" + self.block)
            code, out, err = self.run_cli_env(home, "--session", "s1", "--root", self.root)
            self.assertEqual((code, [x["result"] for x in json.loads(out)["rows"]]), (0, ["match"]), err)
            with tempfile.TemporaryDirectory() as other:
                code, out, err = self.run_cli_env(other, "--session", "s1", "--root", self.root)
                self.assertEqual((code, [x["result"] for x in json.loads(out)["rows"]]), (0, ["no_transcript"]), err)

    def test_r1_c4_no_readable_ledger_is_exit_two_with_a_message_and_no_report(self):
        for args, want in ((("--session", "nosuch", "--root", self.root), "no ledger of session 'nosuch'"),
                           (("--session", "s1", "--root", os.path.join(self.root, "elsewhere")), "no ledger of session 's1'")):
            code, out, err = self.run_cli(*args, "--subagents-dir", self.sub)
            self.assertEqual((code, out), (2, ""), args)
            self.assertTrue(err.startswith("claim_funnel supplement-check: " + want), err)
        os.remove(L.ledger_path(self.root, "s1"))
        os.makedirs(L.ledger_path(self.root, "s1"))                                         # the ledger is a directory: unreadable, not empty
        code, out, err = self.run_cli("--session", "s1", "--root", self.root, "--subagents-dir", self.sub)
        self.assertEqual((code, out), (2, ""))
        self.assertTrue(err.startswith("claim_funnel supplement-check: ledger of session 's1' unreadable: read_error"), err)

    def test_r1_b1_a_forged_block_sha_is_a_verdict_not_a_traceback(self):
        for i, bad in enumerate((["a"], {"a": 1}, 5, None, True, 1.5)):
            put(self.root, "s1", "supplement_injected", None, "s1:main",
                {"downstream": TYP, "ids": ["c1"], "mode": "updated_input", "block_sha": bad, "chars": 1, "cut": 0}, 60 + i)
        injected(self.root, "s1", 70, "updated_input", sha=self.sha, chars=len(self.block))
        transcript(os.path.join(self.sub, "agent-1.jsonl"), "x\n\n" + self.block)
        code, out, err = self.run_cli("--session", "s1", "--root", self.root, "--subagents-dir", self.sub)
        res = json.loads(out)
        self.assertEqual((code, err), (1, ""))
        self.assertEqual([x["result"] for x in res["rows"]], ["mismatch"] * 6 + ["match"])
        self.assertEqual([x["block_sha"] for x in res["rows"]], [None] * 6 + [self.sha])
        self.assertEqual(res["mismatch"], 6)

    def test_r1_b2_a_ledger_problem_is_reported_and_fails_the_check(self):
        injected(self.root, "s1", 50, "updated_input", sha=self.sha, chars=len(self.block))
        transcript(os.path.join(self.sub, "agent-1.jsonl"), "x\n\n" + self.block)
        with open(L.ledger_path(self.root, "s1"), "ab") as f:
            f.write(b"this is not a ledger row\n")
        code, out, _ = self.run_cli("--session", "s1", "--root", self.root, "--subagents-dir", self.sub)
        res = json.loads(out)
        self.assertEqual(code, 1)
        self.assertEqual([x["result"] for x in res["rows"]], ["match"])                       # the readable rows are still judged
        self.assertTrue(res["problems"] and res["problems"][0].startswith("corrupt_line:"), res["problems"])


class TestDefaultSubagentsDir(unittest.TestCase):
    def test_the_default_directory_follows_the_transcript_layout(self):
        old = os.environ.get("HOME")
        os.environ["HOME"] = "/h/o/m/e"
        try:
            d = CF.default_subagents_dir("/home/u/p.q/r", "sess-1")
        finally:
            if old is None:
                del os.environ["HOME"]
            else:
                os.environ["HOME"] = old
        self.assertEqual(d, "/h/o/m/e/.claude/projects/-home-u-p-q-r/sess-1/subagents")          # the home prefix and every segment


if __name__ == "__main__":
    unittest.main()
