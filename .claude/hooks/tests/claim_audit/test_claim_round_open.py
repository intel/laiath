#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Launch-time reconcile at `_claim_gate._launch` ( G1, RT-55, RT-56, RT-60, RT-68, RT-79).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_round_open.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_round_open.py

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
for p in (TESTS_DIR, os.path.join(TESTS_DIR, "fixtures", "claim_audit")):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)

import _claim_fold as F  # noqa: E402
import _claim_gate as G  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402
import claim_reference_model as M  # noqa: E402

SESSION = "s1"
OWNER = "s1:main"
DISPATCHER_OWNER = "s1:d1"
T0 = 1000.0
PROVE = {"CLAIM_GATE_PROVE": "main:Skill,main:Agent,subagent:Agent"}
RECONCILE_S = S.const("reconcile_s")
FINDING = {"scope": "core", "impact": "part", "cost": "M", "detail": "bad at a.py:3"}


class _Led:
    def __init__(self):
        self.rows = []

    def add(self, kind, cid=None, /, owner=OWNER, at=None, **data):
        self.rows.append({
            "seq": len(self.rows) + 1,
            "at": T0 + len(self.rows) if at is None else at,
            "kind": kind,
            "claim_id": cid,
            "owner": owner,
            "data": data,
        })
        return self

    def pending(self, cid="c1", owner=OWNER, at=T0):
        self.add("declared", cid, owner=owner, at=at, text="the cache is bounded",
                 evidence=["cmd:pytest -q"], claim_kind="other", label=cid)
        self.add("dispatched", cid, owner=owner, at=at + 1, round=1)
        return self

    def launch(self, cid="c1", at=T0 + 2, rnd=1, rev=1, owner=DISPATCHER_OWNER, call="tu1"):
        return self.add("reviewer_launched", cid, owner=owner, at=at, round=rnd, revision=rev,
                        launcher="claim-audit-dispatcher", vote=True, call=call)

    def verdict(self, cid="c1", seat="a1", verdict="CONFIRM", rnd=1, rev=1, at=T0 + 5, owner=OWNER):
        data = {"round": rnd, "revision": rev, "seat": seat, "verdict": verdict, "prompt_ok": True}
        if verdict == "CONFIRM":
            data["reason"] = "confirmed at store.py:12"
        else:
            data["finding"] = dict(FINDING)
        return self.add("verdict", cid, owner=owner, at=at, **data)

    def fold(self, now=T0 + 10):
        return F.fold(self.rows, now)


def _section(cid="c1", verdict="CONFIRM", reason="confirmed at store.py:12"):
    out = f"### Claim ID: {cid}\n\n### Verdict\n{verdict}\n\n### Reasoning\n{reason}\n"
    if verdict in ("REFUTE", "INSUFFICIENT"):
        out += "### Finding\nscope: core\nimpact: part\ncost: M\ndetail: bad at a.py:3\n"
    return out + "\n"


def _kinds(specs):
    return [s[0] for s in specs]


class TestLaunchReconcileRoundOpen(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name
        self.main_transcript = os.path.join(self.root, f"{SESSION}.jsonl")
        self.sub = os.path.join(self.root, SESSION, "subagents")
        os.makedirs(self.sub)
        with open(self.main_transcript, "w", encoding="utf-8") as f:
            f.write("{}\n")

    def _transcript(self, agent, prompt, report, handback=True, mtime=None):
        recs = [
            {"type": "user", "message": {"role": "user", "content": prompt}},
            {"type": "assistant", "message": {"role": "assistant", "model": "claude-opus-4",
                                              "content": [{"type": "text", "text": "checking"}]}},
        ]
        if handback:
            recs.append({"type": "assistant", "message": {"role": "assistant", "model": "claude-opus-4",
                                                          "content": [{"type": "tool_use", "name": "SubagentHandback",
                                                                       "input": {"message": report}}]}})
        path = os.path.join(self.sub, f"agent-{agent}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(json.dumps(r) for r in recs) + "\n")
        if mtime is not None:
            os.utime(path, (mtime, mtime))
        return path

    def _launch_payload(self, led, ids=("c1",), rnd=2, call="tu-r2", now=T0 + 20, **extra):
        prompt = R.reviewer_prompt([led.fold(now).dossier(cid) for cid in ids], rnd)
        p = {
            "session_id": SESSION,
            "tool_use_id": call,
            "tool_name": "Agent",
            "agent_id": "d1",
            "agent_type": "claim-audit-dispatcher",
            "transcript_path": self.main_transcript,
            "tool_input": {"subagent_type": "claim-reviewer", "prompt": prompt},
        }
        p.update(extra)
        return p

    def test_round2_launch_reconciles_lost_seat(self):
        led = _Led().pending().launch(call="l1").launch(call="l2").launch(call="l3")
        led.verdict(seat="a1", verdict="CONFIRM", at=T0 + 5).verdict(seat="a2", verdict="REFUTE", at=T0 + 6)
        now = T0 + 20
        r1_prompt = R.reviewer_prompt([led.fold(now).dossier("c1")], 1)
        self._transcript("a3", r1_prompt, _section("c1", "INSUFFICIENT", "needs second round"), mtime=now - 5)

        p = self._launch_payload(led, rnd=2, now=now)
        r, specs = G.gate_decision(p, led.rows, led.fold(now), now, {}, root=self.root, env=PROVE)
        self.assertEqual(r["decision"], "allow", r)
        ks = _kinds(specs)
        self.assertIn("verdict", ks)
        self.assertIn("round_complete", ks)
        self.assertIn("reconciled", ks)
        self.assertIn("reviewer_launched", ks)
        rec = [s for s in specs if s[0] == "reconciled"]
        self.assertEqual(len(rec), 1)
        self.assertEqual(rec[0][3]["outcome"], "recovered")
        self.assertEqual(rec[0][3]["agent_id"], "a3")
        self.assertLess(ks.index("verdict"), ks.index("reviewer_launched"))

        rows_after = L.pseudo_rows(led.rows, specs, now)
        f_after = F.fold(rows_after, now)
        c1 = f_after.claims["c1"]
        self.assertEqual((c1.state, c1.round, c1.votes.get(2)), ("PENDING", 2, 1))

        # Reference model agrees with the fold after the reconcile + launch rows.
        m = M.Model()
        m.declare(T0, OWNER, critical=False, irrev=False, sev=1, downstream=None, text="the cache is bounded")
        m.dispatch(T0 + 1, 1, None)
        for t in (T0 + 2, T0 + 2, T0 + 2):
            m.launch(t, 1)
        m.verdict(T0 + 5, 1, 1, "a1", "CONFIRM", True, 1)
        m.verdict(T0 + 6, 1, 1, "a2", "REFUTE", True, 1, finding=FINDING)
        m.verdict(now, 1, 1, "a3", "INSUFFICIENT", True, 1, finding=FINDING)
        m.launch(now, 1)
        m.expire(now)
        mc = m.claims[1]
        self.assertEqual((c1.state, c1.round, c1.seats, c1.charged), (mc.state, mc.round, mc.seats, mc.charged))

    def test_still_running_seat_stays_refused(self):
        led = _Led().pending().launch(call="l1").launch(call="l2").launch(call="l3")
        led.verdict(seat="a1", verdict="CONFIRM", at=T0 + 5).verdict(seat="a2", verdict="REFUTE", at=T0 + 6)
        now = T0 + 20
        r1_prompt = R.reviewer_prompt([led.fold(now).dossier("c1")], 1)
        self._transcript("a3", r1_prompt, "", handback=False, mtime=now - 5)

        p = self._launch_payload(led, rnd=2, now=now)
        r, specs = G.gate_decision(p, led.rows, led.fold(now), now, {}, root=self.root, env=PROVE)
        self.assertEqual((r["decision"], r["kind"]), ("deny", "round"))
        self.assertEqual(_kinds(specs), ["launch_denied"])
        self.assertFalse(any(s[0] == "reconciled" for s in specs))

    def test_round1_refusal_never_reconciles(self):
        led = _Led().pending().launch(call="l1").verdict(seat="a1", verdict="CONFIRM").verdict(seat="a2", verdict="CONFIRM")
        now = T0 + 20
        self.assertEqual(led.fold(now).claims["c1"].state, "PASS")
        r1_prompt = R.reviewer_prompt([led.fold(now).dossier("c1")], 1)
        self._transcript("a3", r1_prompt, _section("c1", "CONFIRM"), mtime=now - 5)

        p = self._launch_payload(led, rnd=1, now=now)
        with mock.patch.object(L, "reconcile", wraps=L.reconcile) as spy:
            r, specs = G.gate_decision(p, led.rows, led.fold(now), now, {}, root=self.root, env=PROVE)
        self.assertEqual(spy.call_count, 0)
        self.assertEqual((r["decision"], r["kind"], _kinds(specs)), ("deny", "round", ["launch_denied"]))

    def test_no_transcript_path_refusal_unchanged(self):
        led = _Led().pending().launch(call="l1").launch(call="l2").launch(call="l3")
        led.verdict(seat="a1", verdict="CONFIRM", at=T0 + 5).verdict(seat="a2", verdict="REFUTE", at=T0 + 6)
        # Spent C2 must not convert a `round` refusal into an allow (`counted=False`).
        for i in range(S.const("C2_validation_denies")):
            led.add("reg_denied", None, owner=DISPATCHER_OWNER, kind="entry", call=f"c2-{i}")
        now = T0 + 20

        p = self._launch_payload(led, rnd=2, now=now)
        p.pop("transcript_path", None)
        p.pop("agent_transcript_path", None)
        with mock.patch.object(L, "reconcile", wraps=L.reconcile) as spy:
            r, specs = G.gate_decision(p, led.rows, led.fold(now), now, {}, root=self.root, env=PROVE)
        self.assertEqual(spy.call_count, 0)
        self.assertEqual((r["decision"], r["kind"]), ("deny", "round"))
        self.assertEqual(sorted(_kinds(specs)), ["hook_gap", "launch_denied"])
        gap = [s for s in specs if s[0] == "hook_gap"][0]
        self.assertEqual((gap[3]["kind"], gap[3]["what"]), ("hold_not_judged", "no_subagents_dir"))

    def test_recovered_quorum_closes_claim_and_refuses_launch(self):
        led = _Led().pending().launch(call="l1").launch(call="l2")
        led.verdict(seat="a1", verdict="CONFIRM", at=T0 + 5)
        now = T0 + 20
        r1_prompt = R.reviewer_prompt([led.fold(now).dossier("c1")], 1)
        self._transcript("a2", r1_prompt, _section("c1", "CONFIRM"), mtime=now - 5)

        p = self._launch_payload(led, rnd=2, now=now)
        r, specs = G.gate_decision(p, led.rows, led.fold(now), now, {}, root=self.root, env=PROVE)
        self.assertEqual((r["decision"], r["kind"]), ("deny", "round"))
        ks = _kinds(specs)
        self.assertNotIn("reviewer_launched", ks)
        self.assertIn("verdict", ks)
        self.assertIn("round_complete", ks)
        self.assertIn("closed_quorum", ks)
        self.assertIn("reconciled", ks)
        self.assertIn("launch_denied", ks)

        f_after = F.fold(L.pseudo_rows(led.rows, specs, now), now)
        self.assertEqual(f_after.claims["c1"].state, "PASS")
        self.assertTrue(f_after.claims["c1"].quorate)

    def test_subagents_dir_three_payload_shapes(self):
        disp_transcript = os.path.join(self.sub, "agent-d1.jsonl")
        with open(disp_transcript, "w", encoding="utf-8") as f:
            f.write("{}\n")

        cases = (
            ("main_transcript", {"transcript_path": self.main_transcript}),
            ("dispatcher_subagent_file", {"transcript_path": self.main_transcript, "agent_transcript_path": disp_transcript}),
            ("only_agent_transcript_path", {"agent_transcript_path": disp_transcript}),
        )
        for name, payload in cases:
            with self.subTest(shape=name):
                got = G.subagents_dir_from_payload(payload)
                self.assertEqual(got, self.sub)
                self.assertTrue(os.path.isdir(got))

        for bad_name, bad_payload in (
            ("missing_dir", {"transcript_path": os.path.join(self.root, "missing.jsonl")}),
            ("missing_sub_file", {"agent_transcript_path": os.path.join(self.root, "nope", "agent-x.jsonl")}),
            ("empty", {}),
            ("non_dict", "not-a-dict"),
            ("nul_byte", {"transcript_path": self.main_transcript + "\x00"}),
        ):
            with self.subTest(bad=bad_name):
                self.assertIsNone(G.subagents_dir_from_payload(bad_payload))

    def test_launch_reconcile_none_found_not_persisted(self):
        led = _Led().pending().launch(call="l1").launch(call="l2").launch(call="l3")
        led.verdict(seat="a1", verdict="CONFIRM", at=T0 + 5).verdict(seat="a2", verdict="REFUTE", at=T0 + 6)
        r1_prompt = R.reviewer_prompt([led.fold().dossier("c1")], 1)

        # Part A: third seat's transcript is 1 s old with no handback -> refused `round`, no `reconciled` row persisted.
        now1 = T0 + 20
        self._transcript("a3", r1_prompt, "", handback=False, mtime=now1 - 1)
        r1, sp1 = G.gate_decision(self._launch_payload(led, rnd=2, now=now1), led.rows, led.fold(now1), now1,
                                  {}, root=self.root, env=PROVE)
        self.assertEqual((r1["decision"], r1["kind"]), ("deny", "round"))
        self.assertEqual(_kinds(sp1), ["launch_denied"])
        self.assertFalse(any(s[0] == "reconciled" for s in sp1))

        # Part B: even when reconcile emits `none_found` (stale no-handback transcript), gate drops `none_found` so no
        # `reconciled` row is persisted; once the answer flushes past `reconcile_s`, the next launch recovers and opens.
        now2 = now1 + RECONCILE_S + 10
        r2, sp2 = G.gate_decision(self._launch_payload(led, rnd=2, call="tu-r2b", now=now2),
                                  L.pseudo_rows(led.rows, sp1, now1), led.fold(now2), now2, {}, root=self.root, env=PROVE)
        self.assertEqual((r2["decision"], r2["kind"]), ("deny", "round"))
        self.assertEqual(_kinds(sp2), ["launch_denied"])
        self.assertFalse(any(s[0] == "reconciled" for s in sp2))

        now3 = now2 + 5
        self._transcript("a3", r1_prompt, _section("c1", "INSUFFICIENT", "needs round 2"), mtime=now3 - 1)
        rows2 = L.pseudo_rows(L.pseudo_rows(led.rows, sp1, now1), sp2, now2)
        r3, sp3 = G.gate_decision(self._launch_payload(led, rnd=2, call="tu-r2c", now=now3),
                                  rows2, F.fold(rows2, now3), now3, {}, root=self.root, env=PROVE)
        self.assertEqual(r3["decision"], "allow", r3)
        self.assertIn("reviewer_launched", _kinds(sp3))
        self.assertIn("verdict", _kinds(sp3))

    def test_burst_second_launch_uses_first_append(self):
        led = _Led().pending().launch(call="l1").launch(call="l2").launch(call="l3")
        led.verdict(seat="a1", verdict="CONFIRM", at=T0 + 5).verdict(seat="a2", verdict="REFUTE", at=T0 + 6)
        now = T0 + 20
        r1_prompt = R.reviewer_prompt([led.fold(now).dossier("c1")], 1)
        self._transcript("a3", r1_prompt, _section("c1", "INSUFFICIENT", "needs second round"), mtime=now - 5)

        with mock.patch.object(L, "reconcile", wraps=L.reconcile) as spy:
            r1, sp1 = G.gate_decision(self._launch_payload(led, rnd=2, call="b1", now=now),
                                      led.rows, led.fold(now), now, {}, root=self.root, env=PROVE)
            self.assertEqual(r1["decision"], "allow")
            self.assertEqual(spy.call_count, 1)

            rows2 = L.pseudo_rows(led.rows, sp1, now)
            fold2 = F.fold(rows2, now)
            r2, sp2 = G.gate_decision(self._launch_payload(led, rnd=2, call="b2", now=now + 0.01),
                                      rows2, fold2, now + 0.01, {}, root=self.root, env=PROVE)
            self.assertEqual((r2["decision"], _kinds(sp2)), ("allow", ["reviewer_launched"]))
            self.assertEqual(spy.call_count, 1)

            rows3 = L.pseudo_rows(rows2, sp2, now + 0.01)
            fold3 = F.fold(rows3, now + 0.02)
            r3, sp3 = G.gate_decision(self._launch_payload(led, rnd=2, call="b3", now=now + 0.02),
                                      rows3, fold3, now + 0.02, {}, root=self.root, env=PROVE)
            # HOOK-CHANGE-TRIAGE 2026-12-24: the third round-2 launch of a plain claim; failure was "allow != deny seat_cap";
            # verdict: TEST-WRONG; evidence: `Fold.launch_cap` (seat_policy adaptive) allows `quorum` seats first and a third only after a disagreement or for a critical claim;
            # action: assertion now expects the seat_cap refusal, the reconcile count stays 1.
            self.assertEqual((r3["decision"], r3["kind"], _kinds(sp3)), ("deny", "seat_cap", ["launch_denied"]))
            self.assertEqual(spy.call_count, 1)

    def test_round2_refusal_after_reconcile_leaves_handed_orphan_counts(self):
        led = _Led().pending().launch(call="l1").launch(call="l2").launch(call="l3")
        led.verdict(seat="a1", verdict="CONFIRM", at=T0 + 5).verdict(seat="a2", verdict="REFUTE", at=T0 + 6)
        now = T0 + 20
        r1_prompt = R.reviewer_prompt([led.fold(now).dossier("c1")], 1)
        self._transcript("a3", r1_prompt, "", handback=False, mtime=now - 5)

        r, specs = G.gate_decision(self._launch_payload(led, rnd=2, now=now), led.rows, led.fold(now), now,
                                   {}, root=self.root, env=PROVE)
        self.assertEqual((r["decision"], r["kind"]), ("deny", "round"))
        for k in ("handed_to_main", "orphaned", "no_seat"):
            self.assertEqual(sum(1 for s in specs if s[0] == k), 0, k)
        rows_after = L.pseudo_rows(led.rows, specs, now)
        for k in ("handed_to_main", "orphaned", "no_seat"):
            self.assertEqual(
                sum(1 for row in rows_after if row.get("kind") == k),
                sum(1 for row in led.rows if row.get("kind") == k),
                k,
            )

    def test_launch_filter_keeps_recovered_verdict_gap(self):
        now = T0 + 20
        verdict_spec = ("verdict", "c1", OWNER, {"round": 1, "revision": 1, "seat": "a3",
                                                 "verdict": "INSUFFICIENT", "prompt_ok": True,
                                                 "finding": dict(FINDING)}, now)
        complete_spec = ("round_complete", "c1", OWNER, {"round": 1, "revision": 1, "seats": 3, "outcome": "no_quorum"}, now)
        recovered_spec = ("reconciled", "c1", OWNER, {"outcome": "recovered", "agent_id": "a3", "round": 1, "revision": 1}, now)
        gap_spec = ("hook_gap", None, None, {"kind": "hold_not_judged", "what": "transcript_oversize"}, None)
        none_found_spec = ("reconciled", "c1", OWNER, {"outcome": "none_found", "round": 1, "revision": 1}, now)
        quiet_spec = ("reconciled", "c1", OWNER, {"outcome": "quiet", "round": 1, "revision": 1}, now)

        cases = (
            ("verdict", verdict_spec, True),
            ("round_complete", complete_spec, True),
            ("recovered", recovered_spec, True),
            ("hook_gap", gap_spec, True),
            ("none_found", none_found_spec, False),
            ("quiet", quiet_spec, False),
        )
        for name, spec, keep in cases:
            with self.subTest(kind=name):
                got = G._filter_launch_reconcile([spec])
                self.assertEqual(got, [spec] if keep else [])

        # Confirm `_launch_keys` effect: `recovered` + `verdict` answer the seat, whereas dropped `none_found` leaves it due.
        led = _Led().pending().launch(call="l1").launch(call="l2").launch(call="l3")
        led.verdict(seat="a1", verdict="CONFIRM", at=T0 + 5).verdict(seat="a2", verdict="REFUTE", at=T0 + 6)
        kept = G._filter_launch_reconcile([verdict_spec, complete_spec, recovered_spec, gap_spec, none_found_spec])
        self.assertEqual(kept, [verdict_spec, complete_spec, recovered_spec, gap_spec])
        rows_kept = L.pseudo_rows(led.rows, kept, now)
        self.assertEqual(L._launch_keys(rows_kept, F.fold(rows_kept, now), now, age_s=0), {})

        dropped_only = G._filter_launch_reconcile([none_found_spec])
        self.assertEqual(dropped_only, [])
        rows_drop = L.pseudo_rows(led.rows, dropped_only, now)
        self.assertEqual(L._launch_keys(rows_drop, F.fold(rows_drop, now), now, age_s=0), {("c1", 1, 1): T0 + 2})

    def test_no_subagents_dir_writes_hold_not_judged_gap(self):
        led = _Led().pending().launch(call="l1").launch(call="l2").launch(call="l3")
        led.verdict(seat="a1", verdict="CONFIRM", at=T0 + 5).verdict(seat="a2", verdict="REFUTE", at=T0 + 6)
        now = T0 + 20
        before_claim = led.fold(now).claims["c1"]

        p = self._launch_payload(led, rnd=2, now=now, transcript_path=os.path.join(self.root, "missing.jsonl"))
        r, specs = G.gate_decision(p, led.rows, led.fold(now), now, {}, root=self.root, env=PROVE)
        self.assertEqual((r["decision"], r["kind"]), ("deny", "round"))
        gaps = [s for s in specs if s[0] == "hook_gap"]
        self.assertEqual(len(gaps), 1)
        self.assertEqual((gaps[0][3]["kind"], gaps[0][3]["what"]), ("hold_not_judged", "no_subagents_dir"))
        self.assertIn(gaps[0][3]["kind"], S.schema()["hook_gap_kinds"])

        rows_after = L.pseudo_rows(led.rows, specs, now)
        after_claim = F.fold(rows_after, now).claims["c1"]
        self.assertEqual((after_claim.state, after_claim.round, after_claim.seats),
                         (before_claim.state, before_claim.round, before_claim.seats))

        # A second call when the gap already exists does not duplicate it.
        r2, specs2 = G.gate_decision(p, rows_after, F.fold(rows_after, now + 1), now + 1, {}, root=self.root, env=PROVE)
        self.assertEqual((r2["decision"], r2["kind"], _kinds(specs2)), ("deny", "round", ["launch_denied"]))

    def test_burst_wall_s_is_launch_budget(self):
        led = _Led().pending().launch(call="l1").launch(call="l2").launch(call="l3")
        led.verdict(seat="a1", verdict="CONFIRM", at=T0 + 5).verdict(seat="a2", verdict="REFUTE", at=T0 + 6)
        now = T0 + 20
        p = self._launch_payload(led, rnd=2, now=now)

        calls = []
        orig_reconcile = L.reconcile

        def spy(*args, **kwargs):
            calls.append((args, kwargs))
            return orig_reconcile(*args, **kwargs)

        with mock.patch.object(L, "reconcile", side_effect=spy):
            r, _specs = G.gate_decision(p, led.rows, led.fold(now), now, {}, root=self.root, env=PROVE)
        self.assertEqual((r["decision"], r["kind"]), ("deny", "round"))
        self.assertEqual(len(calls), 1)
        args, kwargs = calls[0]
        self.assertEqual(args, (self.root, SESSION, mock.ANY, now, led.rows, self.sub))
        self.assertIsInstance(args[2], F.Fold)
        self.assertEqual(kwargs, {"age_s": 0, "wall_s": 0.3})


if __name__ == "__main__":
    unittest.main(verbosity=2)
