#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
S4 in `claim_funnel.py`: the `step` replay kind and its corpus (every field of the result and every row is compared: the thirteen plan
entries, one entry per expressible row family (including `no_seat` and `closed_hook_rule`), the synthetic seven-claim guard corpus of 17 implement payloads that all allow against the seven guard
claims and that all deny against the twin ledger with one critical claim) and the S4 report: `step_gate` (denies by type and caller,
standing denies, the HOLD figures derived from the fold (a STEP-DROPPED HOLD the claim's close ended counts as released),
`combo_unproved` of S4 rows only, the S4 window) and `step_denies_for_review` (one entry per
`step_denied` row with the state of each blocker BEFORE the deny, and the three wrong readings `wrong_type`, `closed`, `not_blocking`).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_step_funnel.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_step_funnel.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import copy
import json
import os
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
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402

sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
import claim_funnel as CF  # noqa: E402

DIR = os.path.join(TESTS_DIR, "fixtures", "claim_audit", "replay")
T3 = S.const("T3_hold_step_s")


def entries():
    out = {}
    for n in sorted(os.listdir(DIR)):
        if n.startswith("step-") and n.endswith(".json"):
            with open(os.path.join(DIR, n), encoding="utf-8") as f:
                out[n[:-5]] = json.load(f)
    return out


class TestStepReplay(unittest.TestCase):
    def test_the_corpus_holds_the_plan_names_and_replays_clean(self):
        e = entries()
        for name in ("allow-no-blocker", "deny-first-no-header", "deny-wrong-ids", "deny-listed-blocker", "deny-two-blockers",
                     "deny-registered-blocker", "deny-decidable-blocker", "allow-after-t3-reversible", "deny-standing-irreversible",
                     "allow-after-close", "allow-other-type", "allow-guarded-follows-rows-1-3", "unproved-combination"):
            self.assertIn("step-" + name, e)
        rep = CF.replay(DIR)
        self.assertEqual(rep["mismatches"], [])
        self.assertEqual(rep["passed"], rep["cases"])
        self.assertGreaterEqual(rep["cases"], 117 + len(e))

    def test_every_expressible_row_family_has_an_entry(self):
        fam = {}
        for name, ent in entries().items():
            for r in ent["expect"]["rows"]:
                fam.setdefault(r[0], []).append(name)
            fam.setdefault("kind:" + str(ent["expect"]["kind"]), []).append(name)
        for k in ("step_denied", "hold_opened_step", "hold_expired", "gate_released", "step_dropped", "step_released", "hook_gap", "flag_off",
                  "bypass", "handed_to_main", "no_seat", "closed_hook_rule", "kind:step_hold", "kind:step_hold_sub", "kind:step_wait", "kind:step_dropped",
                  "kind:step_dropped_sub", "kind:None"):
            self.assertTrue(fam.get(k), k)

    def test_the_seven_claim_corpus_is_seventeen_payloads_that_all_allow_and_a_twin_that_all_deny(self):
        e = entries()
        allow = {n: x for n, x in e.items() if n.startswith("step-seven-claim-") and n.endswith("-allow")}
        twin = {n: x for n, x in e.items() if n.startswith("step-seven-claim-") and n.endswith("-twin-deny")}
        self.assertEqual((len(allow), len(twin)), (17, 17))
        for n, ent in allow.items():
            self.assertEqual(len([r for r in ent["ledger"] if r["kind"] == "declared"]), 8, n)      # CA-2 (G3): 7 routine claims and the standing PASS claim c900 the prompt cites
            self.assertEqual((ent["expect"]["decision"], ent["expect"]["rows"], ent["expect"]["text"]), ("allow", [], ""), n)
            self.assertEqual(ent["payload"]["tool_input"]["subagent_type"], "implement")
            self.assertFalse([r for r in ent["ledger"] if r["data"].get("critical")])
        for n, ent in twin.items():
            self.assertEqual(ent["expect"]["decision"], "deny", n)
            self.assertEqual(len([r for r in ent["ledger"] if r["data"].get("critical")]), 1)
            self.assertEqual([r[0] for r in ent["expect"]["rows"]], ["step_denied", "hold_opened_step"])
        heads = {json.dumps(x["payload"]["tool_input"].get("prompt", "<absent>")) for x in allow.values()}
        self.assertGreaterEqual(len(heads), 12)                                               # empty, absent and malformed headers, varied
        self.assertNotIn(json.dumps("<absent>"), heads)                                      # CA-2 (G3): a dispatch with no prompt cites no PASS id, so it no longer allows
        self.assertTrue(all(h.startswith('"claim_ids: c900') for h in heads), heads)      # the citation is the first-line header; an id in the body cites nothing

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
            for i in range(len(ent["expect"]["rows"])):
                for mutate in (lambda r: r.__setitem__(4, (r[4] or 0) + 1), lambda r: r.__setitem__(2, "x:y"), lambda r: r.__setitem__(1, "zz"),
                               lambda r: r.__setitem__(3, {"extra": 1}), lambda r: r.__setitem__(0, "main_block")):
                    bad = copy.deepcopy(ent)
                    mutate(bad["expect"]["rows"][i])
                    self.assertTrue(CF._replay_one(bad), (name, i))
            bad = copy.deepcopy(ent)
            bad["expect"]["rows"].append(["step_denied", "c1", "s1:main", {}, 1.0])
            self.assertTrue(CF._replay_one(bad), name)
        self.assertEqual(seen, {"decision", "kind", "text", "system"})

    def test_an_absent_text_or_system_expectation_means_empty_and_is_compared(self):
        ent = copy.deepcopy(entries()["step-deny-first-no-header"])
        # HOOK-CHANGE-TRIAGE hook-message-contract: a deny result no longer carries a user-only `system` copy, so the deny's `system` is the default None; failure was "0 != 1"; verdict: TEST-WRONG; evidence: SID-009 M3 and claim_funnel.py _result_fields; action: only `text` is non-default in a deny, and an absent `system` expectation still matches.
        bad = copy.deepcopy(ent)
        del bad["expect"]["text"]
        out = CF._replay_one(bad)
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0].startswith("text "), out)
        bad = copy.deepcopy(ent)
        del bad["expect"]["system"]
        self.assertEqual(CF._replay_one(bad), [])
        allow = copy.deepcopy(entries()["step-allow-no-blocker"])
        allow["expect"].pop("text", None)
        allow["expect"].pop("system", None)
        self.assertEqual(CF._replay_one(allow), [])

    def test_the_caller_and_tool_of_an_entry_are_held_to_its_payload(self):
        ent = copy.deepcopy(entries()["step-deny-first-no-header"])
        ent["caller"] = "subagent"
        out = CF._replay_one(ent)
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0].startswith("caller/tool subagent/Agent but the payload is main/Agent"), out)
        ent = copy.deepcopy(entries()["step-deny-first-no-header"])
        ent["tool"] = "Skill"
        self.assertTrue(CF._replay_one(ent))
        ent = copy.deepcopy(entries()["step-deny-task-alias"])
        self.assertEqual(ent["payload"]["tool_name"], "Task")
        self.assertEqual(CF._replay_one(ent), [])                                               # the alias is read as `Agent`
        ent = copy.deepcopy(entries()["step-out-of-filter"])
        ent.pop("caller")
        self.assertEqual(CF._replay_one(ent), [])                                               # an out-of-filter call has no combination to hold

    def test_the_prove_ks_and_now_fields_reach_the_decision(self):
        e = entries()
        ent = copy.deepcopy(e["step-unproved-combination"])
        ent.pop("unprove", None)
        ent["prove"] = "subagent:Agent"
        self.assertTrue(CF._replay_one(ent))                                                    # proved: it denies, the expectation (allow) is stale
        ent = copy.deepcopy(e["step-deny-first-no-header"])
        del ent["prove"]
        self.assertEqual(CF._replay_one(ent), [])                                                # CA-1 (G1): main:Agent is proved by the schema, so a main call needs no `prove`
        ent["caller"], ent["payload"]["agent_id"] = "subagent", "a1"
        ent["unprove"] = "subagent:Agent"
        self.assertIn("decision allow expected deny", CF._replay_one(ent))
        ent = copy.deepcopy(e["step-allow-after-t3-reversible"])
        ent["now"] = 1105.0                                                                      # before T3: the hold still denies
        self.assertTrue(CF._replay_one(ent))
        ent = copy.deepcopy(e["step-kill-switch-honoured"])
        del ent["ks"]
        self.assertTrue(CF._replay_one(ent))
        for bad_ks in ("x", [1, 2], None, {"a": 1}, [True]):
            ent = copy.deepcopy(e["step-deny-first-no-header"])
            ent["ks"] = bad_ks
            self.assertEqual(CF._replay_one(ent), [], bad_ks)                                    # an unreadable `ks` is no switch

    def test_a_malformed_step_entry_is_a_mismatch_not_a_crash(self):
        for ent in (None, 5, [], {}, {"kind": "step"}, {"kind": "step", "payload": {}, "expect": {}},
                    {"kind": "step", "payload": {"tool_name": "Agent"}, "expect": {"decision": "allow"}, "ledger": [5]},
                    {"kind": "step", "payload": {}, "expect": {"decision": "allow"}, "ledger": [{"kind": "declared"}], "now": "x"}):
            out = CF._replay_one(ent)
            self.assertIsInstance(out, list)
        self.assertEqual(CF._replay_one({"kind": "step", "payload": {}, "expect": {"decision": "allow", "kind": None}}), [])


def fail_claim(root, session, cid, at=0, typ="implement", owner=None, **data):
    o = owner or f"{session}:main"
    L.append(root, session, "declared", cid, o, {"claim_kind": "other", "text": "t", "downstream": typ, **data}, at=at)
    L.append(root, session, "dispatched", cid, o, {"round": 1}, at=at + 1)
    for i in range(2):
        L.append(root, session, "verdict", cid, o, {"round": 1, "revision": 1, "seat": f"s{i}", "verdict": "REFUTE", "prompt_ok": True,
                                                    "finding": {"scope": "core", "impact": "part", "cost": "S"}}, at=at + 2 + i)


def deny(root, session, cid, at, typ="implement", standing=False, caller="main", blockers=None, hold=False):
    o = f"{session}:main"
    L.append(root, session, "step_denied", cid, o, {"type": typ, "blockers": [cid] if blockers is None else blockers, "standing": standing,
                                                    "caller": caller}, at=at)
    if hold:
        L.append(root, session, "hold_opened_step", cid, o, {"type": typ, "source": "deny"}, at=at)


class TestS4Report(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))

    def test_the_counters_the_hold_figures_and_the_review_list(self):
        r = self.root
        fail_claim(r, "a", "c1", critical=True)
        deny(r, "a", "c1", 100, hold=True)
        deny(r, "a", "c1", 110, caller="subagent")
        fail_claim(r, "b", "c1", critical=True, irrev=True)
        deny(r, "b", "c1", 100, hold=True)
        deny(r, "b", "c1", 100 + T3 + 5, standing=True)
        fail_claim(r, "c", "c1", critical=True, typ="check")                                   # a claim that gates another type
        deny(r, "c", "c1", 100, typ="implement", hold=True)
        L.append(r, "a", "hook_gap", None, None, {"kind": "combo_unproved", "combo": "main:Agent", "slice": "S4"}, at=5)
        L.append(r, "a", "hook_gap", None, None, {"kind": "combo_unproved", "combo": "subagent:Agent", "slice": "S4"}, at=6)
        L.append(r, "a", "hook_gap", None, None, {"kind": "combo_unproved", "combo": "main:Agent"}, at=8)             # S1's row: not an S4 figure
        L.append(r, "a", "hook_gap", None, None, {"kind": "combo_unproved", "combo": "main:Skill", "slice": "S1"}, at=9)
        L.append(r, "a", "hook_gap", None, None, {"kind": "field_unreadable", "what": "tool_use_id"}, at=7)
        m = CF.compute(r, now=100 + 3 * T3, slice_id="S4")
        g = m["step_gate"]
        self.assertEqual((g["denies"], g["denies_standing"]), (5, 1))
        self.assertEqual(g["denies_by_type"], {"implement": 5})
        self.assertEqual(g["denies_by_caller"], {"main": 4, "subagent": 1})
        self.assertEqual(g["combo_unproved"], {"main:Agent": 1, "subagent:Agent": 1})
        self.assertEqual((g["holds_opened"], g["hold_expired"], g["gate_released"], g["step_dropped"], g["step_released"]), (3, 3, 2, 1, 0))
        self.assertEqual((g["hold_expiry_rate"], g["standing_denies_now"]), (1.0, 1))
        self.assertEqual(g["window"], {"claims": 3, "sessions": 3})
        rev = m["step_denies_for_review"]
        self.assertEqual([(x["session"], x["seq"]) for x in rev], sorted((x["session"], x["seq"]) for x in rev))
        first = [x for x in rev if x["session"] == "a"]
        self.assertEqual([(x["caller"], x["blockers"][0]["hold_state"], x["blockers"][0]["blocking_why"]) for x in first],
                         [("main", "none", "declared_critical"), ("subagent", "open", "declared_critical")])     # the state BEFORE each deny
        stand = [x for x in rev if x["session"] == "b"]
        self.assertEqual([x["blockers"][0]["hold_state"] for x in stand], ["none", "dropped"])
        self.assertEqual((stand[1]["standing"], stand[1]["blockers"][0]["reversible"]), (True, False))
        self.assertEqual([x["blockers"][0]["blocking_why"] for x in rev if x["session"] == "c"], ["wrong_type"])
        self.assertEqual(CF.compute(r, now=500, slice_id="S1")["window"]["claims"], 3)
        self.assertEqual(CF.compute(r, now=500, slice_id="S4")["window"]["sessions"], 3)

    def test_r1_a1_a_dropped_hold_the_close_ended_counts_as_released(self):
        r = self.root
        fail_claim(r, "k", "c1", critical=True, irrev=True)
        deny(r, "k", "c1", 100, hold=True)
        at = 100 + T3 + 10
        L.append(r, "k", "amended", "c1", "k:main", {"text": "fixed", "reason": "r"}, at=at)
        L.append(r, "k", "dispatched", "c1", "k:main", {"round": 1}, at=at + 1)
        for i in range(2):
            L.append(r, "k", "verdict", "c1", "k:main", {"round": 1, "revision": 2, "seat": f"s{i}", "verdict": "CONFIRM", "prompt_ok": True}, at=at + 2 + i)
        fail_claim(r, "m", "c1", critical=True, irrev=True)                                       # control: dropped and still open
        deny(r, "m", "c1", 100, hold=True)
        g = CF.compute(r, now=100 + 3 * T3, slice_id="S4")["step_gate"]
        self.assertEqual((g["holds_opened"], g["step_dropped"], g["step_released"], g["standing_denies_now"]), (2, 2, 1, 1))

    def test_the_wrong_readings_closed_not_blocking_and_unknown_claim(self):
        r = self.root
        fail_claim(r, "w", "c1", critical=True)
        deny(r, "w", "c1", 10, hold=True)                                                      # a real deny while c1 was open (rows are read in seq order)
        L.append(r, "w", "amended", "c1", "w:main", {"text": "fixed", "reason": "r"}, at=20)
        L.append(r, "w", "dispatched", "c1", "w:main", {"round": 1}, at=21)
        for i in range(2):
            L.append(r, "w", "verdict", "c1", "w:main", {"round": 1, "revision": 2, "seat": f"s{i}", "verdict": "CONFIRM", "prompt_ok": True}, at=22 + i)
        deny(r, "w", "c1", 30)                                                                 # c1 closed since: a WRONG deny
        L.append(r, "w", "declared", "c2", "w:main", {"claim_kind": "other", "text": "routine", "downstream": "implement"}, at=40)
        deny(r, "w", "c2", 50, blockers=["c2", "ghost", 7, ["c1"], None])
        rev = CF.compute(r, now=500, slice_id="S4")["step_denies_for_review"]
        self.assertEqual([x["blockers"][0]["blocking_why"] for x in rev[:2]], ["declared_critical", "closed"])
        self.assertEqual([b["blocking_why"] for b in rev[2]["blockers"]], ["not_blocking", "unknown_claim"])     # non-string ids are not listed
        self.assertEqual(rev[2]["blockers"][1]["state"], None)

    def test_a_deny_row_is_read_from_the_state_before_it_not_after(self):
        r = self.root
        fail_claim(r, "p", "c1", critical=True)
        deny(r, "p", "c1", 10)
        L.append(r, "p", "amended", "c1", "p:main", {"text": "fixed", "reason": "r"}, at=11)       # a later row changes the claim
        rev = CF.compute(r, now=500, slice_id="S4")["step_denies_for_review"]
        self.assertEqual(rev[0]["blockers"][0]["state"], "FAIL")
        self.assertEqual(rev[0]["blockers"][0]["blocking_why"], "declared_critical")

    def test_forged_step_denied_data_never_breaks_the_report(self):
        r = self.root
        fail_claim(r, "f", "c1", critical=True)
        for i, data in enumerate(({}, {"type": 5, "blockers": "x", "standing": "yes", "caller": ["a"]}, {"type": None, "blockers": None},
                                  {"type": "implement", "blockers": {"c1": 1}, "standing": 1, "caller": ""},
                                  {"type": "x" * 100000, "blockers": ["c1"] * 5000, "standing": True, "caller": "main"},
                                  {"blockers": [[["c1"]]], "standing": [], "caller": 0})):
            for cid in ("c1", None, ["x"], {"a": 1}, 5, True):
                L.append(r, "f", "step_denied", cid, "f:main", data, at=50 + i)
        out = CF.compute(r, now=500, slice_id="S4")
        self.assertIsInstance(out["step_gate"], dict)
        CF.meets(out, "S4")
        self.assertEqual(out["step_gate"]["denies"], 36)
        self.assertEqual(out["step_gate"]["denies_standing"], 6)                                # only a literal true is a standing deny
        self.assertTrue(all(isinstance(x, str) for x in out["step_gate"]["denies_by_caller"]))
        self.assertTrue(all(isinstance(x, str) for x in out["step_gate"]["denies_by_type"]))
        json.dumps(out)
        L.append(r, "f", "hook_gap", None, None, {"kind": "combo_unproved", "combo": ["x"], "slice": "S4"}, at=60)
        L.append(r, "f", "hook_gap", None, None, {"kind": "combo_unproved", "slice": "S4"}, at=61)
        self.assertEqual(CF.compute(r, now=500, slice_id="S4")["step_gate"]["combo_unproved"], {"unknown": 2})

    def test_hold_figures_come_from_the_fold_whoever_opened_the_hold(self):
        r = self.root
        fail_claim(r, "d", "c1", critical=True)
        L.append(r, "d", "handed_to_main", "c1", "d:main", {"cause": "main-stop", "claims": ["c1"]}, at=50)
        L.append(r, "d", "hold_opened_main", "c1", "d:main", {"state": "AWAITING_MAIN"}, at=50)
        L.append(r, "d", "decision", "c1", "d:main", {"chosen": "hold-step", "winner": "hold-step", "accepted_risk": False, "forced": False,
                                                      "containment": "iso", "revisit": "later", "downstream_type": "implement", "options": [],
                                                      "rec_hash": "a" * 16}, at=60)
        L.append(r, "d", "hold_opened_step", "c1", "d:main", {"type": "implement", "source": "decision"}, at=61)
        g = CF.compute(r, now=100, slice_id="S4")["step_gate"]
        self.assertEqual((g["denies"], g["holds_opened"], g["hold_expired"]), (0, 1, 0))
        g = CF.compute(r, now=100 + 2 * T3, slice_id="S4")["step_gate"]
        self.assertEqual((g["holds_opened"], g["hold_expired"], g["gate_released"], g["hold_expiry_rate"]), (1, 1, 1, 1.0))

    def test_a_session_with_only_an_s5_hold_step_decision_is_not_in_the_s4_window(self):
        # `hold_opened_step` is written by the S4 gate (source deny) and by the S5 Stop (source decision); the window counts the writer
        r = self.root
        fail_claim(r, "d", "c1", critical=True)
        L.append(r, "d", "decision", "c1", "d:main", {"chosen": "hold-step", "winner": "hold-step", "accepted_risk": False, "forced": False,
                                                      "containment": "iso", "revisit": "later", "downstream_type": "implement", "options": [],
                                                      "rec_hash": "a" * 16}, at=60)
        L.append(r, "d", "hold_opened_step", "c1", "d:main", {"type": "implement", "source": "decision"}, at=61)
        self.assertEqual(CF.compute(r, now=100, slice_id="S4")["step_gate"]["window"], {"claims": 0, "sessions": 0})
        fail_claim(r, "e", "c1", critical=True)
        deny(r, "e", "c1", 10, hold=True)
        self.assertEqual(CF.compute(r, now=100, slice_id="S4")["step_gate"]["window"], {"claims": 1, "sessions": 1})

    def test_an_empty_root_has_the_zero_report_and_the_window_is_informational(self):
        m = CF.compute(self.root, now=100, slice_id="S4")
        g = m["step_gate"]
        self.assertEqual((g["denies"], g["holds_opened"], g["hold_expiry_rate"], g["window"], g["window_met"]),
                         (0, 0, None, {"claims": 0, "sessions": 0}, False))
        self.assertEqual(m["step_denies_for_review"], [])
        r = CF.meets(m, "S4")                                              # the verdict of every criterion on a root with no data
        self.assertEqual((r["window_returns"], r["window_sessions"]), (CF.NA, CF.NA))
        self.assertEqual([r[k] for k in ("redispatch_compliance", "launch_downgrade_rate", "unmatched_rate", "first_parse", "orphan_rate")],
                         [None] * 5)
        self.assertEqual({r[k] for k in ("s5_c3_exhausted", "s5_headless_false_blocks", "orphan_synthetic_runs")}, {CF.NA})
        n = S.schema()["promotion"]["window_returns"]
        for i in range(max(n, 1)):
            fail_claim(self.root, f"s{i}", "c1", critical=True)
            deny(self.root, f"s{i}", "c1", 10, hold=True)
        g = CF.compute(self.root, now=100, slice_id="S4")["step_gate"]
        self.assertEqual(g["window"]["claims"], max(n, 1))
        self.assertEqual(g["window_met"], max(n, 1) >= n and max(n, 1) >= S.schema()["promotion"]["window_sessions"])


if __name__ == "__main__":
    unittest.main()
