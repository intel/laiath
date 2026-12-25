#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
S5 in `claim_funnel.py`: the `stop` replay kind and its corpus (every field of the Stop result and every row is compared, one entry per
`ladder_rejected` kind, the repeated-stop retry dump, the seven-claim no-false-block guard) and the S5 report: `s5_counters`, the S5 window (claims the
main Stop acted on), `s5_c3_exhausted`, `s5_headless_false_blocks` and `meets` for the slice S5.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_stop_funnel.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_stop_funnel.py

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


def entries():
    out = {}
    for n in sorted(os.listdir(DIR)):
        if n.startswith("stop-") and n.endswith(".json"):
            with open(os.path.join(DIR, n), encoding="utf-8") as f:
                out[n[:-5]] = json.load(f)
    return out


class TestStopReplay(unittest.TestCase):
    def test_the_corpus_holds_the_plan_names_and_replays_clean(self):
        e = entries()
        for name in ("nothing-pending", "notice-fail-blocking", "reminder-two", "expiry-fourth", "decision-fix-full", "decision-hold-step",
                     "decision-med-no-containment", "decision-winner-mismatch", "handoff-grade1", "headless-skip-exec", "step-hold-block",
                     "seven-claim-no-false-block", "retry-dump-probe6-1", "retry-dump-probe6-2", "retry-dump-probe6-3", "carrier-unreadable",
                     "kill-switch", "subagent-ignored", "step-hold-drop", "step-hold-release-c3", "step-hold-t3-release", "step-hold-t3-drop",
                     "step-hold-closed", "step-hold-second-hold-t3", "step-hold-decidable", "headless-notice", "nothing-pending-carrier",
                     "tilde-quoted-carrier", "decision-reread"):
            self.assertIn("stop-" + name, e)
        rep = CF.replay(DIR)
        self.assertEqual(rep["mismatches"], [])
        self.assertEqual(rep["passed"], rep["cases"])
        self.assertGreaterEqual(rep["cases"], 73 + len(e))

    def test_one_entry_per_ladder_rejected_kind_and_it_rejects_for_that_kind(self):
        e = entries()
        for why in S.schema()["ladder_rejected_kinds"]:
            ent = e["stop-rejected-" + why.replace("_", "-")]
            got = [r[3]["why"] for r in ent["expect"]["rows"] if r[0] == "ladder_rejected"]
            self.assertEqual(got, [why], why)
            self.assertEqual((ent["expect"]["decision"], ent["expect"]["kind"]), ("block", "rejected"))

    def test_the_probe6_retry_dump_counts_one_block_per_retry(self):
        e = entries()
        flags = [e[f"stop-retry-dump-probe6-{n}"]["payload"].get("stop_hook_active") for n in (1, 2, 3)]
        self.assertEqual(flags, [False, True, True])
        self.assertEqual({e[f"stop-retry-dump-probe6-{n}"]["payload"]["prompt_id"] for n in (1, 2, 3)}, {"p-1"})
        ns = [[r[3]["n"] for r in e[f"stop-retry-dump-probe6-{n}"]["expect"]["rows"] if r[0] == "main_block"] for n in (1, 2, 3)]
        self.assertEqual(ns, [[1], [2], [3]])

    def test_the_seven_claim_guard_has_seven_claims_and_no_block(self):
        ent = entries()["stop-seven-claim-no-false-block"]
        self.assertEqual(len([r for r in ent["ledger"] if r["kind"] == "declared"]), 7)
        self.assertEqual(ent["expect"]["decision"], "allow")
        self.assertNotIn("main_block", [r[0] for r in ent["expect"]["rows"]])

    def test_every_field_of_the_result_and_every_row_is_compared(self):
        base = entries()
        seen = set()
        for name, ent in base.items():
            assert CF._replay_one(copy.deepcopy(ent)) == [], name
            for field in ("decision", "kind", "reason", "system", "carrier_unreadable", "skipped"):
                if field in ent["expect"] or field in ("decision", "kind"):
                    bad = copy.deepcopy(ent)
                    bad["expect"][field] = "changed" if field != "carrier_unreadable" else not bad["expect"].get(field, False)
                    self.assertTrue(CF._replay_one(bad), (name, field))
                    seen.add(field)
            for i in range(len(ent["expect"]["rows"])):
                for mutate in (lambda r: r.__setitem__(4, (r[4] or 0) + 1), lambda r: r.__setitem__(2, "x:y"), lambda r: r.__setitem__(1, "zz"),
                               lambda r: r.__setitem__(3, {"extra": 1})):
                    bad = copy.deepcopy(ent)
                    mutate(bad["expect"]["rows"][i])
                    self.assertTrue(CF._replay_one(bad), (name, i))
            bad = copy.deepcopy(ent)
            bad["expect"]["rows"].append(["main_block", "c1", "s1:main", {}, 1.0])
            self.assertTrue(CF._replay_one(bad), name)
        self.assertEqual(seen, {"decision", "kind", "reason", "system", "carrier_unreadable", "skipped"})

    def test_an_absent_skipped_expectation_means_zero_and_a_re_read_is_compared(self):
        # R1-A-4: `stop_decision` returns `skipped` as an int; the replay default is 0 (it was the list [])
        e = entries()
        ent = copy.deepcopy(e["stop-decision-reread"])
        self.assertEqual(ent["expect"]["skipped"], 1)
        self.assertEqual(CF._replay_one(copy.deepcopy(ent)), [])
        del ent["expect"]["skipped"]
        bad = CF._replay_one(ent)
        self.assertEqual(len(bad), 1)
        self.assertTrue(bad[0].startswith("skipped 1 expected 0"), bad)
        ent = copy.deepcopy(e["stop-nothing-pending"])
        ent["expect"].pop("skipped", None)
        self.assertEqual(CF._replay_one(ent), [])                                      # a Stop that read no re-read matches an absent expectation
        self.assertIn("false, 0)", CF.__doc__)

    def test_the_step_hold_end_rows_are_in_the_corpus(self):
        # R1-C-8: every end row of a step hold (F03-F06 and the T3 and the second-hold cases) has an entry
        e = entries()
        seen = {r[0] for n, ent in e.items() if n.startswith("stop-step-hold") for r in ent["expect"]["rows"]}
        self.assertTrue({"hold_expired", "gate_released", "step_dropped", "step_released", "main_block"} <= seen, seen)
        drop = e["stop-step-hold-drop"]["expect"]
        self.assertEqual([r[0] for r in drop["rows"]], ["hold_expired", "step_dropped"])
        self.assertEqual(drop["decision"], "allow")

    def test_the_env_ks_and_carrier_fields_reach_the_decision(self):
        e = entries()
        ent = copy.deepcopy(e["stop-headless-skip-exec"])
        del ent["env"]
        self.assertTrue(CF._replay_one(ent))                                          # interactive: an exec block, not a skip
        ent = copy.deepcopy(e["stop-kill-switch"])
        del ent["ks"]
        self.assertTrue(CF._replay_one(ent))
        ent = copy.deepcopy(e["stop-carrier-unreadable"])
        del ent["carrier"]
        ent["payload"]["last_assistant_message"] = "x"
        self.assertTrue(CF._replay_one(ent))

    def test_a_malformed_stop_entry_is_a_mismatch_not_a_crash(self):
        for bad in ({"kind": "stop", "payload": [], "expect": {}}, {"kind": "stop", "payload": {}, "expect": {}, "ledger": [5]},
                    {"kind": "stop", "payload": {"session_id": "s"}, "expect": {"decision": "none"}, "ledger": [], "ks": "x", "env": 5, "carrier": 7}):
            out = CF._replay_one(bad)
            self.assertIsInstance(out, list)

    def test_r1_c1_the_entry_guard_names_each_missing_part(self):
        want = ["entry needs object fields payload and expect"]
        for bad in ("x", {"kind": "stop", "payload": [], "expect": {}}, {"kind": "stop", "payload": {}, "expect": []},
                    {"kind": "stop", "expect": {}}, {"kind": "stop", "payload": {}}):
            self.assertEqual(CF._replay_one(bad), want, bad)
        self.assertEqual(CF._replay_one({"kind": "stopp", "payload": {}, "expect": {}})[0][:20], "unknown kind 'stopp'")

    def test_r1_c1_a_registration_entry_is_held_to_its_caller_and_tool_and_says_which(self):
        with open(os.path.join(DIR, "free-id-unknown.json"), encoding="utf-8") as f:
            ent = json.load(f)
        self.assertEqual(CF._replay_one(copy.deepcopy(ent)), [])
        bad = copy.deepcopy(ent)
        bad["caller"] = "subagent"
        self.assertEqual(CF._replay_one(bad), ["caller/tool subagent/Skill but the payload is main/Skill"])
        bad = copy.deepcopy(ent)
        bad["tool"] = "Agent"
        self.assertEqual(CF._replay_one(bad), ["caller/tool main/Agent but the payload is main/Skill"])

    def test_r1_c1_the_ext_targets_of_a_registration_entry_are_read_when_they_are_a_triple(self):
        sys.path.insert(0, HERE)
        import test_claim_gate_decision as GD
        import _claim_fold as F
        import _claim_gate as G
        payload = GD.skill([GD.entry(ext_ref="other:c1", reason_pass_wrong="the old claim was wrong")])
        env = {"CLAIM_GATE_PROVE": "main:Skill"}
        def entry_for(ext):
            tuples = {k: tuple(v) for k, v in ext.items() if len(v) == 3}
            res, specs = G.gate_decision(payload, [], F.fold([], 1001.0), 1001.0, tuples, env=env)
            return {"name": "x", "kind": "registration", "caller": "main", "tool": "Skill", "payload": payload, "ext": ext, "prove": "main:Skill",
                    "expect": {"decision": res["decision"], "kind": res["kind"], "rows": json.loads(json.dumps([list(sp) for sp in specs]))}}
        triple = entry_for({"other:c1": [None, None, "no_ledger"]})
        self.assertIn(["hook_gap", None, None, {"kind": "ext_ref_unreadable", "what": "no_ledger", "slice": "S1"}, None], triple["expect"]["rows"])
        self.assertEqual(CF._replay_one(triple), [])
        pair = entry_for({"other:c1": [None, None]})                                      # not a triple: ignored, the target reads as unreadable
        self.assertIn(["hook_gap", None, None, {"kind": "ext_ref_unreadable", "what": "read_error", "slice": "S1"}, None], pair["expect"]["rows"])
        self.assertEqual(CF._replay_one(pair), [])

    def test_r1_c1_the_carrier_field_is_the_text_of_the_decision_and_null_is_an_unreadable_one(self):
        e = entries()
        ent = copy.deepcopy(e["stop-decision-fix-full"])
        text = ent["payload"]["last_assistant_message"]
        self.assertIn("claim-decisions", text)
        self.assertNotIn("carrier", ent)
        self.assertEqual(CF._replay_one(copy.deepcopy(ent)), [])                                # absent: the payload text is the carrier
        field = copy.deepcopy(ent)
        field["carrier"], field["payload"]["last_assistant_message"] = text, "no block here"
        self.assertEqual(CF._replay_one(field), [])                                             # a string field wins over the payload text
        absent = copy.deepcopy(ent)
        absent["payload"]["last_assistant_message"] = "no block here"
        self.assertTrue(CF._replay_one(absent))                                                 # without the field the payload text is read
        null = copy.deepcopy(e["stop-carrier-unreadable"])
        self.assertIn("carrier", null)
        self.assertIsNone(null["carrier"])
        null["payload"]["last_assistant_message"] = text                                        # readable payload text, but the entry says unreadable
        self.assertEqual(CF._replay_one(copy.deepcopy(null)), [])
        self.assertIs(null["expect"]["carrier_unreadable"], True)
        del null["carrier"]
        self.assertTrue(CF._replay_one(null))

    def test_r1_c1_an_absent_expectation_of_a_field_means_its_default_not_the_result(self):
        e = entries()
        # HOOK-CHANGE-TRIAGE hook-message-contract: _claim_stop.py block system is None, equal to the replay default, so an absent expectation proves nothing for it;
        # failure was "AssertionError: [] is not true : ('stop-rejected-already-decided', 'system')"; verdict: TEST-WRONG;
        # evidence: SID-009 M3, .laiath/scripts/claim_funnel.py:766 (stop `system` default None); action: test edited.
        for name, field in (("stop-carrier-unreadable", "carrier_unreadable"), ("stop-rejected-already-decided", "reason"),
                            ("stop-decision-reread", "skipped")):
            ent = copy.deepcopy(e[name])
            self.assertIn(field, ent["expect"], (name, field))
            del ent["expect"][field]
            self.assertTrue(CF._replay_one(ent), (name, field))

    def test_r1_c1_a_mismatch_message_is_clipped_to_its_width_and_rows_are_listed_by_sorted_keys(self):
        e = entries()
        ent = copy.deepcopy(e["stop-rejected-already-decided"])
        orig_reason, orig_rows = ent["expect"]["reason"], copy.deepcopy(ent["expect"]["rows"])
        ent["expect"]["reason"] = "q" * 1000
        ent["expect"]["rows"] = orig_rows + [["x", None, "o", {"b": 1, "a": 2}, None]] * 40
        out = CF._replay_one(ent)
        # HOOK-CHANGE-TRIAGE 2026-11-29 replay-mismatch-span: claim_funnel.py _span (commit bde60f3e5) shows a long mismatch as the first differing span, not a cut at 400/600;
        # failure was "reason ... o val (from offset 0) expected ... != reason ...[:400] expected ...[:400]"; verdict: TEST-WRONG;
        # evidence: .laiath/scripts/claim_funnel.py:858 _span (docstring: the differing text is never cut away); action: test edited.
        got_reason, exp_reason = json.dumps(orig_reason), json.dumps("q" * 1000)
        self.assertEqual(out[0], f"reason {got_reason[:121]} (from offset 0) expected {exp_reason[:121]} (from offset 0; first difference at 1)")   # first difference after the opening quote
        self.assertLess(len(out[0]), 400)                                                       # the long values are still bounded, to 120 characters of context per side
        self.assertEqual(len(out), 2)
        self.assertTrue(out[1].startswith("rows "))
        live = json.loads(json.dumps(orig_rows))
        got_rows, exp_rows = json.dumps(live, sort_keys=True), json.dumps(ent["expect"]["rows"], sort_keys=True)
        i = len(got_rows) - 1                                                                     # the live list ends where the expectation continues with the 40 extra rows
        self.assertEqual(got_rows[:i], exp_rows[:i])
        self.assertNotEqual(got_rows[i], exp_rows[i])
        # HOOK-CHANGE-TRIAGE 2026-11-29 replay-mismatch-span: rows mismatch text is the span around the first difference (_span, bde60f3e5); failure was "rows ...[:600] expected ...[:600]"; verdict: TEST-WRONG; evidence: .laiath/scripts/claim_funnel.py _span; action: test edited.
        lo = i - 120
        self.assertEqual(out[1], f"rows {got_rows[lo:i + 120]} (from offset {lo}) expected {exp_rows[lo:i + 120]} (from offset {lo}; first difference at {i})")
        self.assertIn('{"a": 2, "b": 1}', out[1])                                                # sorted keys: the expected extra row is built with `b` first

    def test_r1_c1_the_clip_holds_on_the_live_side_too(self):
        """The result's own reason (over 400 characters) and rows (over 600) are clipped, not only the expectation."""
        e = entries()
        ent = copy.deepcopy(e["stop-decision-winner-mismatch"])
        live = ent["expect"]["reason"]
        self.assertGreater(len(json.dumps(live)), 402)
        ent["expect"]["reason"] = "z"
        out = CF._replay_one(ent)
        # HOOK-CHANGE-TRIAGE 2026-11-29 replay-mismatch-span: claim_funnel.py _span (commit bde60f3e5) shows the live side of a long mismatch as the span around the first difference;
        # failure was "reason ... (from offset 0) expected \"z\" (from offset 0; first difference at 1) != reason ...[:400] expected \"z\""; verdict: TEST-WRONG;
        # evidence: .laiath/scripts/claim_funnel.py:858 _span; action: test edited.
        self.assertEqual(out, [f"reason {json.dumps(live)[:121]} (from offset 0) expected \"z\" (from offset 0; first difference at 1)"])
        self.assertLess(len(out[0]), len(json.dumps(live)))                                        # the live side is bounded, not shown whole
        ent = copy.deepcopy(e["stop-decision-hold-step"])
        rows = ent["expect"]["rows"]
        self.assertGreater(len(json.dumps(rows, sort_keys=True)), 602)
        ent["expect"]["rows"] = []
        out = CF._replay_one(ent)
        self.assertEqual(out, [f"rows {json.dumps(json.loads(json.dumps(rows)), sort_keys=True)[:121]} (from offset 0) expected [] (from offset 0; first difference at 1)"])


def ledger_with(root, session, rows):
    for kind, cid, owner, data, at in rows:
        L.append(root, session, kind, cid, owner, data, at=at)


class TestS5Report(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))

    def fail_claim(self, session, cid, at=0, **data):
        o = f"{session}:main"
        L.append(self.root, session, "declared", cid, o, {"claim_kind": "other", "text": "t", **data}, at=at)
        L.append(self.root, session, "dispatched", cid, o, {"round": 1}, at=at + 1)
        for i in range(2):
            L.append(self.root, session, "verdict", cid, o, {"round": 1, "revision": 1, "seat": f"s{i}", "verdict": "REFUTE", "prompt_ok": True,
                                                              "finding": {"id": "f1", "severity": 2, "text": "x"}}, at=at + 2 + i)

    def test_the_counters_and_rates(self):
        r = self.root
        self.fail_claim("a", "c1", critical=True)
        o = "a:main"
        for kind, cid, data, at in (("handed_to_main", "c1", {"cause": "main-stop", "claims": ["c1"]}, 100), ("hold_opened_main", "c1", {"state": "AWAITING_MAIN"}, 100),
                                    ("ladder_requested", "c1", {}, 100), ("main_block", "c1", {"target": "main", "n": 1, "cause": "notice", "headless": False}, 100),
                                    ("main_block", "c1", {"target": "main", "n": 2, "cause": "rejected", "headless": False}, 101),
                                    ("ladder_rejected", "c1", {"why": "winner_mismatch", "winner": "fix-full", "state": "AWAITING_MAIN", "rec_hash": "0" * 16}, 101),
                                    ("main_block", "c1", {"target": "main", "n": 3, "cause": "reminder", "headless": False}, 102),
                                    ("discuss", "c1", {"cause": "c3"}, 103)):
            L.append(r, "a", kind, cid, o, data, at=at)
        self.fail_claim("b", "c1")
        ob = "b:main"
        for kind, data, at in (("handed_to_main", {"cause": "main-stop", "claims": ["c1"]}, 100), ("hold_opened_main", {"state": "AWAITING_MAIN"}, 100),
                               ("main_block", {"target": "main", "n": 1, "cause": "notice", "headless": False}, 100),
                               ("decision", {"chosen": "fix-full", "winner": "fix-full", "accepted_risk": True, "forced": False, "containment": "c", "revisit": "",
                                             "downstream_type": None, "options": [], "rec_hash": "1" * 16}, 101),
                               ("exec_block", {"chosen": "fix-full"}, 101)):
            L.append(r, "b", kind, "c1", ob, data, at=at)
        L.append(r, "a", "declared", "c2", o, {"claim_kind": "other", "text": "never acted on"}, at=50)       # in the window, not acted on
        self.fail_claim("c", "c1")
        L.append(r, "c", "closed_hook_rule", "c1", "c:main", {"rule": "grade1-nonblocking"}, at=100)         # acted on, no hold
        m = CF.compute(r, now=500, slice_id="S5")
        c = m["s5_counters"]
        self.assertEqual((c["holds_opened"], c["c3_exhausted"], c["t1_ends"], c["exec_blocks"], c["accepted_risk"], c["acted"]), (2, 1, 0, 1, 1, 3))
        self.assertEqual(c["closed_hook_rule"], 1)
        self.assertEqual(c["blocks_by_cause"], {"notice": 2, "rejected": 1, "reminder": 1})
        self.assertEqual((c["decisions_accepted"], c["rejected_by_why"]), ({"fix-full": 1}, {"winner_mismatch": 1}))
        self.assertEqual(m["s5_c3_exhausted"], 0.5)                           # over the holds opened (2), not the claims acted on (3)
        self.assertEqual((c["headless_blocks"], c["headless_false_blocks"], m["s5_headless_false_blocks"]), (0, 0, 0))
        self.assertEqual(m["window"]["claims"], 3)                            # the claims S5 acted on, not the 4 declared
        self.assertEqual(m["window"]["sessions"], 3)
        self.assertEqual(CF.compute(r, now=500, slice_id="S1")["window"]["claims"], 4)

    def test_headless_false_blocks_are_cause_exec_past_c3_or_without_a_hold(self):
        r = self.root
        self.fail_claim("h", "c1", critical=True)
        o = "h:main"
        L.append(r, "h", "hold_opened_main", "c1", o, {"state": "AWAITING_MAIN"}, at=100)
        good = {"target": "main", "n": 1, "cause": "notice", "headless": True}
        L.append(r, "h", "main_block", "c1", o, good, at=100)
        for bad in ({**good, "cause": "exec"}, {**good, "n": 4}, {**good, "n": True}, {**good, "target": "dstream-a"}):
            L.append(r, "h", "main_block", "c1", o, bad, at=101)
        L.append(r, "h", "main_block", "c1", o, {**good, "target": "reject"}, at=102)            # a rejection budget needs no hold
        L.append(r, "h", "main_block", "c1", o, {**good, "headless": False, "cause": "exec"}, at=102)   # interactive: never counted
        c = CF.compute(r, now=500, slice_id="S5")["s5_counters"]
        self.assertEqual((c["headless_blocks"], c["headless_false_blocks"]), (6, 4))
        L.append(r, "h", "decision", "c1", o, {"chosen": "fix-full", "winner": "fix-full", "accepted_risk": False, "forced": False, "containment": "",
                                               "revisit": "", "downstream_type": None, "options": [], "rec_hash": "2" * 16}, at=103)
        L.append(r, "h", "main_block", "c1", o, good, at=104)                                        # the hold ended with the decision
        self.assertEqual(CF.compute(r, now=500, slice_id="S5")["s5_counters"]["headless_false_blocks"], 5)

    def test_step_hold_counters_and_the_hold_of_a_step(self):
        r = self.root
        self.fail_claim("t", "c1", critical=True, downstream="dstream-a")
        o = "t:main"
        L.append(r, "t", "hold_opened_step", "c1", o, {"type": "dstream-a", "source": "deny"}, at=100)
        L.append(r, "t", "main_block", "c1", o, {"target": "dstream-a", "n": 1, "cause": "step_hold", "headless": True}, at=101)
        L.append(r, "t", "hold_expired", "c1", o, {"type": "dstream-a", "cause": "c3"}, at=102)
        L.append(r, "t", "step_dropped", "c1", o, {"type": "dstream-a", "cause": "c3"}, at=102)
        L.append(r, "t", "step_released", "c1", o, {"type": "dstream-a", "cause": "t3"}, at=103)
        c = CF.compute(r, now=500, slice_id="S5")["s5_counters"]
        self.assertEqual(c["step_holds"], {"opened": 1, "expired": 1, "released": 1, "dropped": 1})
        self.assertEqual((c["headless_blocks"], c["headless_false_blocks"]), (1, 0))

    def test_meets_for_s5(self):
        promo = S.schema()["promotion"]
        base = {"window": {"claims": promo["window_returns"], "sessions": promo["window_sessions"]},
                "s5_c3_exhausted": promo["s5_c3_exhausted_max"], "s5_headless_false_blocks": 0}
        m = CF.meets(base, "S5")
        self.assertIs(m["s5_c3_exhausted"], True)
        self.assertIs(m["s5_headless_false_blocks"], True)
        self.assertIs(m["window_returns"], True)
        for name, worse in (("s5_c3_exhausted", promo["s5_c3_exhausted_max"] + 0.01), ("s5_headless_false_blocks", 1)):
            self.assertEqual({k for k, v in CF.meets(dict(base, **{name: worse}), "S5").items() if v is False}, {name})
        self.assertIsNone(CF.meets(dict(base, s5_c3_exhausted=None), "S5")["s5_c3_exhausted"])
        small = CF.meets(dict(base, window={"claims": 3, "sessions": 1}), "S5")
        self.assertEqual((small["window_returns"], small["window_sessions"], small["s5_c3_exhausted"]), (False, False, False))
        self.assertEqual((CF.meets(base, "S3")["s5_c3_exhausted"], CF.meets(base, "S3")["s5_headless_false_blocks"]), ("not_applicable", "not_applicable"))
        self.assertEqual(CF.meets(base, "S5")["orphan_synthetic_runs"], "not_applicable")

    def test_r1_c1_the_counters_of_the_rows_that_end_or_skip_a_hold(self):
        r = self.root
        self.fail_claim("k", "c1")
        o = "k:main"
        dec = {"winner": "x", "accepted_risk": False, "forced": False, "containment": "", "revisit": "", "downstream_type": None, "options": [], "rec_hash": "3" * 16}
        for n, (kind, data) in enumerate((("discuss", {"cause": "t1"}), ("discuss", {"cause": "t1"}), ("discuss", {"cause": "c3"}), ("discuss", {"cause": "other"}),
                                          ("exec_skipped", {"chosen": "fix-full", "headless": True}), ("exec_skipped", {"chosen": "defer", "headless": True}),
                                          ("decision", {"chosen": "hold-step", **dec}), ("decision", {"chosen": "hold-step", **dec}),
                                          ("decision", {"chosen": "fix-full", **dec}))):
            L.append(r, "k", kind, "c1", o, data, at=100 + n)
        c = CF.compute(r, now=500, slice_id="S5")["s5_counters"]
        self.assertEqual((c["t1_ends"], c["c3_exhausted"], c["exec_skipped"], c["hold_step_decisions"]), (2, 1, 2, 2))
        self.assertEqual(c["decisions_accepted"], {"hold-step": 2, "fix-full": 1})

    def test_r1_c1_only_the_rows_the_stop_acts_with_count_a_claim_as_acted_on(self):
        r = self.root
        self.fail_claim("a", "c1")
        o = "a:main"
        for n, (kind, data) in enumerate((("handed_to_main", {"cause": "main-stop", "claims": ["c1"]}), ("main_block", {"target": "main", "n": 1, "cause": "notice", "headless": False}),
                                          ("discuss", {"cause": "c3"}), ("exec_block", {"chosen": "fix-full"}))):
            L.append(r, "a", kind, "c1", o, data, at=100 + n)
        self.assertEqual(CF.compute(r, now=500, slice_id="S5")["s5_counters"]["acted"], 0)          # declared, dispatched, verdicts, these: none is an act of the Stop
        L.append(r, "a", "hold_opened_main", "c1", o, {"state": "AWAITING_MAIN"}, at=110)
        L.append(r, "a", "hold_opened_main", ["c1"], o, {"state": "AWAITING_MAIN"}, at=111)           # a forged id is nobody's claim
        self.assertEqual(CF.compute(r, now=500, slice_id="S5")["s5_counters"]["acted"], 1)
        s5 = CF._s5_counters()
        CF._s5_row(s5, "decision", {"chosen": "fix-full"}, {"claim_id": ["c1"]}, "s1", set(), set(), set())
        self.assertEqual(s5["acted"], 0)

    def test_r1_c1_a_headless_block_numbered_c3_is_in_budget_and_the_next_is_not(self):
        r = self.root
        self.fail_claim("h", "c1")
        o = "h:main"
        L.append(r, "h", "hold_opened_main", "c1", o, {"state": "AWAITING_MAIN"}, at=100)
        for n in (1, 2, 3):
            L.append(r, "h", "main_block", "c1", o, {"target": "main", "n": n, "cause": "notice", "headless": True}, at=100 + n)
        c = CF.compute(r, now=500, slice_id="S5")["s5_counters"]
        self.assertEqual((c["headless_blocks"], c["headless_false_blocks"]), (3, 0))
        L.append(r, "h", "main_block", "c1", o, {"target": "main", "n": 4, "cause": "notice", "headless": True}, at=110)
        self.assertEqual(CF.compute(r, now=500, slice_id="S5")["s5_counters"]["headless_false_blocks"], 1)

    def test_r1_c1_a_value_exactly_at_its_threshold_meets_it(self):
        promo = S.schema()["promotion"]
        at = {name: promo[key] for name, (key, _kind, _owner) in CF.CRITERIA.items()}
        at["window"] = {"claims": promo["window_returns"], "sessions": promo["window_sessions"]}
        for slice_id in ("S1", "S2", "S3", "S5"):
            m = CF.meets(at, slice_id)
            self.assertEqual([k for k, v in m.items() if v is False], [], slice_id)
        self.assertIs(CF.meets(at, "S5")["redispatch_compliance"], True)
        self.assertEqual(CF.meets({}, "S5")["window_returns"], False)                              # no window at all meets nothing

    def test_an_unmet_s5_window_forces_only_the_s5_criteria(self):
        # R1-A-3 and R1-B-4: the S5 window counts the claims the main Stop acted on; the earlier slices' rates keep their own verdict
        promo = S.schema()["promotion"]
        good = {"redispatch_compliance": 1.0, "launch_downgrade_rate": 0.0, "unmatched_rate": 0.0, "first_parse": 1.0, "orphan_rate": 0.0,
                "s5_c3_exhausted": 0.0, "s5_headless_false_blocks": 0, "window": {"claims": 3, "sessions": 1}}
        m = CF.meets(good, "S5")
        self.assertEqual({k for k, v in m.items() if v is False}, {"window_returns", "window_sessions", "s5_c3_exhausted", "s5_headless_false_blocks"})
        for name in ("redispatch_compliance", "launch_downgrade_rate", "unmatched_rate", "first_parse", "orphan_rate"):
            self.assertIs(m[name], True, name)
        bad = dict(good, redispatch_compliance=0.0)
        self.assertIs(CF.meets(bad, "S5")["redispatch_compliance"], False)                # a real miss is still a miss
        met = dict(good, window={"claims": promo["window_returns"], "sessions": promo["window_sessions"]})
        self.assertEqual({k for k, v in CF.meets(met, "S5").items() if v is False}, set())
        s2 = CF.meets(good, "S2")                                                          # S1 and S2 keep the window forcing their own criteria
        self.assertIs(s2["redispatch_compliance"], False)
        self.assertIs(s2["unmatched_rate"], False)
        self.assertEqual(s2["orphan_rate"], "not_applicable")

    def test_a_forged_claim_id_never_breaks_the_report(self):
        # R1-B-2: every forged-type fold of the S5 reader: a list, a dict, a number or a bool as claim_id, for every S5 kind
        r = self.root
        kinds = ("hold_opened_main", "hold_opened_step", "main_block", "discuss", "decision", "closed_hook_rule", "hold_expired", "step_released",
                 "step_dropped", "gate_released", "handed_to_main", "declared", "dispatched", "ladder_rejected", "exec_block", "exec_skipped")
        data = {"type": ["t"], "target": "main", "n": 1, "cause": "exec", "headless": True, "second": True, "why": [1], "chosen": {}, "winner": 5,
                "options": 3, "rec_hash": [], "accepted_risk": []}
        for i, cid in enumerate((["x"], {"a": 1}, 5, True, 1.5, None, [[]])):
            for kind in kinds:
                L.append(r, "f%d" % i, kind, cid, "f:main", data, at=5)
        out = CF.compute(r, now=500, slice_id="S5")
        self.assertIsInstance(out["s5_counters"], dict)
        self.assertEqual(out["s5_counters"]["holds_opened"], 0)                            # a forged id opens no hold of any claim
        self.assertEqual(out["s5_counters"]["step_holds"]["opened"], 0)
        CF.meets(out, "S5")
        for k in ("hold_opened_main", "hold_opened_step", "main_block", "closed_hook_rule", "hold_expired", "step_released", "discuss", "decision"):
            for cid in (["x"], {"a": 1}, 5, None):
                CF._s5_row(CF._s5_counters(), k, data, {"claim_id": cid}, "s1", set(), set(), set())

    def test_a_real_claim_id_still_counts_a_hold_and_its_end(self):
        r = self.root
        self.fail_claim("t", "c1")
        o = "t:main"
        L.append(r, "t", "hold_opened_main", "c1", o, {"state": "AWAITING_MAIN"}, at=100)
        L.append(r, "t", "main_block", "c1", o, {"target": "main", "n": 1, "cause": "notice", "headless": True}, at=101)
        L.append(r, "t", "hold_opened_step", "c1", o, {"type": "dstream-a", "source": "deny"}, at=102)
        L.append(r, "t", "main_block", "c1", o, {"target": "dstream-a", "n": 1, "cause": "step_hold", "headless": True}, at=103)
        c = CF.compute(r, now=500, slice_id="S5")["s5_counters"]
        self.assertEqual((c["holds_opened"], c["step_holds"]["opened"], c["headless_blocks"], c["headless_false_blocks"]), (1, 1, 2, 0))
        L.append(r, "t", "discuss", "c1", o, {"cause": "c3"}, at=104)
        L.append(r, "t", "main_block", "c1", o, {"target": "main", "n": 2, "cause": "reminder", "headless": True}, at=105)      # the hold ended: false
        L.append(r, "t", "hold_expired", "c1", o, {"type": "dstream-a", "cause": "c3"}, at=106)
        L.append(r, "t", "main_block", "c1", o, {"target": "dstream-a", "n": 2, "cause": "step_hold", "headless": True}, at=107)  # and this one
        c = CF.compute(r, now=500, slice_id="S5")["s5_counters"]
        self.assertEqual(c["headless_false_blocks"], 2)

    def test_notes_of_an_allow_are_compared_where_the_entry_carries_them(self):
        """R1-w7fixa-O2: the replay compares the `notes` text of a Stop result when `expect` holds `notes`; an entry without it is as before."""
        with open(os.path.join(DIR, "stop-decision-fix-full.json"), encoding="utf-8") as f:
            ent = json.load(f)
        self.assertIn("[exec]", ent["expect"]["notes"])
        self.assertEqual(CF._replay_one(copy.deepcopy(ent)), [])
        bad = copy.deepcopy(ent)
        bad["expect"]["notes"] = "something else"
        out = CF._replay_one(bad)
        self.assertEqual(len(out), 1, out)
        self.assertTrue(out[0].startswith("notes "), out)
        bad["expect"]["notes"] = None                                                         # a Stop that told a note, replayed against "no note"
        self.assertTrue(CF._replay_one(bad))
        absent = copy.deepcopy(ent)
        del absent["expect"]["notes"]
        self.assertEqual(CF._replay_one(absent), [])                                          # not carried: not compared

    def test_every_promotion_key_has_a_reader(self):
        keys = {k for k, _d, _o in CF.CRITERIA.values()} | {k for k, _o in CF.LATER.values()} | {k for k, _f in CF.WINDOW.values()}
        self.assertEqual(keys, set(S.schema()["promotion"]))


if __name__ == "__main__":
    unittest.main()
