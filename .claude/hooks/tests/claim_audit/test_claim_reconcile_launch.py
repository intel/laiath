#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Launch-time reconcile parameters (`age_s`, `wall_s`) and per-seat deduplicated counting in `_claim_ledger._launch_keys` and
`_claim_ledger.reconcile` ( D-02 bugs 1-3, RT-60, RT-63, RT-67, RT-78).

Note on `_claim_record.py:339-355` (`section_specs`): it ALREADY dedupes a seat recorded before recovery via
`_Sections._seen_keys(rows)` (:169-176, `:238`) and `if key in self.seen: return` (:307-310), where `key = (cid, rev, rnd, seat)`.
Because `reconcile` calls `REC.section_specs` with `cur_rows`, a seat whose `verdict` (or S2 `unmatched`) row was written
before recovery yields `specs=[]` and no `"verdict"` in `outcome`, so it is neither re-written nor counted as newly recovered.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_reconcile_launch.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_reconcile_launch.py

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

import _claim_author as A  # noqa: E402
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_record as REC  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402
import _claim_stop as ST  # noqa: E402
import _handback as HB  # noqa: E402
import claim_reference_model as M  # noqa: E402

SESSION = "s1"
OWNER = "s1:main"
T0 = 1000.0
RECONCILE_S = S.const("reconcile_s")


class _Led:
    def __init__(self):
        self.rows = []

    def add(self, kind, cid=None, owner=OWNER, at=None, **data):
        self.rows.append({"seq": len(self.rows) + 1, "at": T0 + len(self.rows) if at is None else at,
                          "kind": kind, "claim_id": cid, "owner": owner, "data": data})
        return self

    def pending(self, cid="c1", owner=OWNER, at=T0):
        self.add("declared", cid, owner=owner, at=at, text="the cache is bounded",
                 evidence=["cmd:pytest -q"], claim_kind="other", label=cid)
        self.add("dispatched", cid, owner=owner, at=at + 1, round=1)
        return self

    def launch(self, cid="c1", at=T0 + 2, rnd=1, rev=1, owner=OWNER):
        return self.add("reviewer_launched", cid, owner=owner, at=at, round=rnd, revision=rev,
                        launcher="claim-audit-dispatcher", vote=True)

    def verdict(self, cid="c1", seat="a1", verdict="CONFIRM", rnd=1, rev=1, at=T0 + 5, owner=OWNER):
        data = {"round": rnd, "revision": rev, "seat": seat, "verdict": verdict, "prompt_ok": True}
        if verdict != "CONFIRM":
            data["finding"] = {"scope": "core", "impact": "part", "cost": "M", "detail": "bad at a.py:3"}
        else:
            data["reason"] = "confirmed at store.py:12"
        return self.add("verdict", cid, owner=owner, at=at, **data)

    def fold(self, now=T0 + 10):
        return F.fold(self.rows, now)


def _prompt(led, ids=("c1",), rnd=1, now=T0 + 10):
    f = led.fold(now)
    return R.reviewer_prompt([f.dossier(c) for c in ids], rnd)


def _section(cid="c1", verdict="CONFIRM", reason="confirmed at store.py:12"):
    out = f"### Claim ID: {cid}\n\n### Verdict\n{verdict}\n\n### Reasoning\n{reason}\n"
    if verdict in ("REFUTE", "INSUFFICIENT"):
        out += "### Finding\nscope: core\nimpact: part\ncost: M\ndetail: bad at a.py:3\n"
    return out + "\n"


def _apply(led, specs, default_at):
    for kind, cid, owner, data, at in specs:
        led.rows.append({"seq": len(led.rows) + 1, "at": default_at if at is None else at,
                         "kind": kind, "claim_id": cid, "owner": owner, "data": data})


class TestReconcileLaunch(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name
        self.sub = os.path.join(self.root, "subagents")
        os.makedirs(self.sub)

    def _transcript(self, agent, prompt, report, handback=True, mtime=None, tools=None):
        recs = [{"type": "user", "message": {"role": "user", "content": prompt}},
                {"type": "assistant", "message": {"role": "assistant", "model": "claude-opus-4",
                                                  "content": [{"type": "text", "text": "checking"}]}}]
        if tools is not None:
            recs.insert(1, {"type": "api-request-shape", "shape": {"tools": [{"name": n} for n in tools]}})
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

    def test_reconcile_default_keeps_age_floor(self):
        led = _Led().pending().launch(at=T0 + 2)
        now = T0 + 2 + RECONCILE_S - 10
        self._transcript("a1", _prompt(led, now=now), _section(), mtime=now - 5)

        self.assertEqual(L._launch_keys(led.rows, led.fold(now), now), {})
        self.assertEqual(L.reconcile(self.root, SESSION, led.fold(now), now, led.rows, self.sub), [])
        self.assertEqual(L.reconcile(self.root, SESSION, led.fold(now), now, led.rows, self.sub, age_s=None), [])

        at_boundary = T0 + 2 + RECONCILE_S
        self.assertEqual(L._launch_keys(led.rows, led.fold(at_boundary), at_boundary), {})

        self.assertEqual(L._launch_keys(led.rows, led.fold(now), now, age_s=0), {("c1", 1, 1): T0 + 2})
        self.assertEqual(L._launch_keys(led.rows, led.fold(T0 + 2), T0 + 2, age_s=0), {("c1", 1, 1): T0 + 2})

        specs = L.reconcile(self.root, SESSION, led.fold(now), now, led.rows, self.sub, age_s=0)
        self.assertEqual([(s[0], s[3].get("outcome"), s[3].get("seat") or s[3].get("agent_id")) for s in specs],
                         [("verdict", None, "a1"), ("reconciled", "recovered", "a1")])

    def test_reconcile_at_launch_keeps_quiet_floor(self):
        led = _Led().pending().launch(at=T0 + 2)
        now = T0 + 2 + 10
        self._transcript("a1", _prompt(led, now=now), "", handback=False, mtime=now - 5)

        specs = L.reconcile(self.root, SESSION, led.fold(now), now, led.rows, self.sub, age_s=0, wall_s=0.3)
        self.assertEqual(specs, [])

        at_boundary = now - 5 + RECONCILE_S
        specs_boundary = L.reconcile(self.root, SESSION, led.fold(at_boundary), at_boundary, led.rows, self.sub, age_s=0)
        self.assertEqual(specs_boundary, [])

        after_quiet = now - 5 + RECONCILE_S + 1
        specs_stale = L.reconcile(self.root, SESSION, led.fold(after_quiet), after_quiet, led.rows, self.sub, age_s=0)
        self.assertEqual([(s[0], s[3]["outcome"]) for s in specs_stale], [("reconciled", "none_found")])

    def test_reconcile_wall_s_default_and_override(self):
        self.assertEqual(L.RECONCILE_WALL_S, 2.0)
        led = _Led().pending().launch(at=T0 + 2)
        now = T0 + 2 + RECONCILE_S + 20
        prompt = _prompt(led, now=now)
        for i in range(6):
            self._transcript(f"m{i:02d}", prompt, "", handback=False, mtime=now - RECONCILE_S - 10 - i)

        clock = {"t": 0.0}
        reads = []
        real_facts = REC.transcript_facts

        def slow_facts(path):
            reads.append(path)
            clock["t"] += 0.2
            return real_facts(path)

        with mock.patch.object(REC, "transcript_facts", side_effect=slow_facts), \
                mock.patch.object(L, "_monotonic", side_effect=lambda: clock["t"]):
            specs_default = L.reconcile(self.root, SESSION, led.fold(now), now, led.rows, self.sub)
            self.assertEqual([(s[0], s[3]["outcome"]) for s in specs_default], [("reconciled", "none_found")])
            self.assertEqual(len(reads), 6)

            clock["t"] = 0.0
            reads.clear()
            specs_launch = L.reconcile(self.root, SESSION, led.fold(now), now, led.rows, self.sub, wall_s=0.3)
            self.assertEqual(specs_launch, [])
            self.assertEqual(len(reads), 2)

            clock["t"] = 0.0
            reads.clear()
            with mock.patch.object(REC, "transcript_facts", side_effect=lambda p: (reads.append(p), clock.__setitem__("t", clock["t"] + 1.0), real_facts(p))[2]):
                specs_cap = L.reconcile(self.root, SESSION, led.fold(now), now, led.rows, self.sub, wall_s=None)
            self.assertEqual(specs_cap, [])
            self.assertEqual(len(reads), 3)

    def test_recovered_then_recorder_verdict_counts_one_vote(self):
        led = _Led().pending().launch(at=T0 + 2).launch(at=T0 + 2).launch(at=T0 + 2)
        now = T0 + 20
        prompt = _prompt(led, now=now)
        rep = _section("c1", "CONFIRM")
        self._transcript("a1", prompt, rep, mtime=now - 2)

        specs = L.reconcile(self.root, SESSION, led.fold(now), now, led.rows, self.sub, age_s=0)
        self.assertEqual([s[0] for s in specs], ["verdict", "reconciled"])
        _apply(led, specs, now)

        v = {"agent_type": REC.REVIEWER, "agent_id": "a1", "session_id": SESSION,
             "report": rep, "prompt": prompt, "model": "claude-opus-4", "pending": False}
        res, rec_specs = REC.record_decision(v, led.rows, led.fold(now), now)
        self.assertEqual(res["decision"], "record")
        self.assertEqual(rec_specs, [])

        m = M.Model()
        m.declare(T0, OWNER, critical=False, irrev=False, sev=1, downstream=None, text="the cache is bounded")
        m.dispatch(T0 + 1, 1, None)
        for _ in range(3):
            m.launch(T0 + 2, 1)
        m.verdict(now, 1, 1, "a1", "CONFIRM", True, 1)
        m.verdict(now + 1, 1, 1, "a1", "CONFIRM", True, 1)

        f = led.fold(now + 1)
        m.expire(now + 1)
        mc = m.claims[1]
        fc = f.claims["c1"]
        self.assertEqual((fc.state, fc.cause, fc.round, fc.quorate, fc.seats),
                         (mc.state, mc.cause, mc.round, mc.quorate, mc.seats))
        self.assertEqual(fc.state, "PENDING")
        self.assertEqual(fc.seats, {(1, "a1"): "CONFIRM"})

    def test_duplicate_agent_id_recovered_quorum(self):
        led = _Led().pending().launch(at=T0 + 2).launch(at=T0 + 2)
        now = T0 + 20
        prompt = _prompt(led, now=now)
        rep = _section("c1", "CONFIRM")
        self._transcript("a1", prompt, rep, mtime=now - 3)

        specs1 = L.reconcile(self.root, SESSION, led.fold(now), now, led.rows, self.sub, age_s=0)
        self.assertEqual([s[0] for s in specs1], ["verdict", "reconciled"])
        _apply(led, specs1, now)
        self.assertEqual(led.fold(now).claims["c1"].state, "PENDING")
        self.assertFalse(led.fold(now).claims["c1"].quorate)

        # Second scan with `a1` already recorded and `a2` still absent does not re-recover `a1` or reach quorum.
        specs2 = L.reconcile(self.root, SESSION, led.fold(now + 1), now + 1, led.rows, self.sub, age_s=0)
        self.assertEqual([(s[0], s[3]["outcome"]) for s in specs2], [("reconciled", "none_found")])
        self.assertEqual(led.fold(now + 1).claims["c1"].state, "PENDING")

        # Only a second distinct agent_id reaches quorum.
        led2 = _Led().pending().launch(at=T0 + 2).launch(at=T0 + 2)
        self._transcript("a1", _prompt(led2, now=now), rep, mtime=now - 3)
        self._transcript("a2", _prompt(led2, now=now), rep, mtime=now - 2)
        specs3 = L.reconcile(self.root, SESSION, led2.fold(now), now, led2.rows, self.sub, age_s=0)
        self.assertEqual([s[0] for s in specs3].count("verdict"), 2)
        self.assertEqual([s[0] for s in specs3].count("reconciled"), 2)
        self.assertEqual(sorted(s[3]["agent_id"] for s in specs3 if s[0] == "reconciled"), ["a1", "a2"])
        _apply(led2, specs3, now)
        f2 = led2.fold(now)
        self.assertEqual(f2.claims["c1"].state, "PASS")
        self.assertTrue(f2.claims["c1"].quorate)
        self.assertEqual(f2.claims["c1"].seats, {(1, "a1"): "CONFIRM", (1, "a2"): "CONFIRM"})

    def test_default_args_unchanged_per_real_caller(self):
        now = T0 + 20
        led = _Led().pending().launch(at=T0 + 2)
        prompt = _prompt(led, now=now)
        self._transcript("a9", prompt, _section("c1", "CONFIRM"), mtime=now - 2)

        calls = []

        def spy(*args, **kwargs):
            calls.append((args, kwargs))
            return L.reconcile(*args, **kwargs)

        def call_stop():
            return ST.stop_decision(
                {"session_id": SESSION}, led.rows, led.fold(now), now,
                carrier="", reconcile=spy, subagents_dir=self.sub, root=self.root,
            )

        def call_author():
            view = {
                "agent_type": "debug", "agent_id": "auth1", "session_id": SESSION,
                "report": "Done.", "parsed": (None, "no-block"),
                "fs": None, "waited": True, "reconcile_now": True,
                "root": self.root, "subagents_dir": self.sub,
            }
            return A.author_decision(view, led.rows, led.fold(now), now, None, spy)

        def call_record():
            view = {
                "agent_type": REC.REVIEWER, "agent_id": "a2", "session_id": SESSION,
                "report": _section("c1", "CONFIRM"), "prompt": prompt, "model": "claude-opus-4",
                "pending": False, "root": self.root, "subagents_dir": self.sub,
            }
            return REC.record_decision(view, led.rows, led.fold(now), now, None, spy)

        for name, fn in (("stop", call_stop), ("author", call_author), ("record", call_record)):
            with self.subTest(caller=name):
                calls.clear()
                _res, specs = fn()
                self.assertEqual(len(calls), 1, name)
                args, kwargs = calls[0]
                self.assertEqual(len(args), 6, name)
                self.assertEqual(kwargs, {}, name)
                self.assertEqual(args[5], self.sub, name)
                # Young launch (< reconcile_s): real default reconcile returns no recovered/reconciled rows.
                self.assertEqual([s for s in specs if s[0] == "reconciled"], [], name)

    def test_partial_answered_key_still_scanned(self):
        now = T0 + RECONCILE_S + 50
        # 3 launches, 1 answered via verdict -> still scanned and recovers remaining 2.
        led = _Led().pending().launch(at=T0 + 2).launch(at=T0 + 2).launch(at=T0 + 2).verdict(seat="a1", verdict="CONFIRM", at=T0 + 5)
        prompt = _prompt(led, now=now)
        self._transcript("a1", prompt, _section("c1", "CONFIRM"), mtime=T0 + 5)
        self._transcript("a2", prompt, _section("c1", "REFUTE"), mtime=T0 + 6)
        self._transcript("a3", prompt, _section("c1", "INSUFFICIENT"), mtime=T0 + 7)

        self.assertEqual(L._launch_keys(led.rows, led.fold(now), now), {("c1", 1, 1): T0 + 2})
        specs = L.reconcile(self.root, SESSION, led.fold(now), now, led.rows, self.sub)
        self.assertEqual(sorted(s[3]["seat"] for s in specs if s[0] == "verdict"), ["a2", "a3"])
        self.assertEqual(sorted(s[3]["agent_id"] for s in specs if s[0] == "reconciled"), ["a2", "a3"])
        _apply(led, specs, now)
        self.assertEqual(L._launch_keys(led.rows, led.fold(now), now), {})

        # Completed key (none_found or quorum completion) is skipped even if fewer than launched seats answered.
        led_nf = _Led().pending().launch(at=T0 + 2).launch(at=T0 + 2).verdict(seat="a1", verdict="CONFIRM", at=T0 + 5)
        led_nf.add("reconciled", "c1", at=T0 + 20, outcome="none_found", round=1, revision=1)
        self.assertEqual(L._launch_keys(led_nf.rows, led_nf.fold(now), now), {})

        led_q = _Led().pending().launch(at=T0 + 2).launch(at=T0 + 2).launch(at=T0 + 2)
        led_q.verdict(seat="a1", verdict="CONFIRM", at=T0 + 5).verdict(seat="a2", verdict="CONFIRM", at=T0 + 6)
        led_q.add("round_complete", "c1", at=T0 + 6, round=1, revision=1, seats=2, outcome="quorum")
        led_q.add("closed_quorum", "c1", at=T0 + 6, round=1, revision=1, outcome="confirm")
        self.assertEqual(L._launch_keys(led_q.rows, led_q.fold(now), now), {})

    def test_recovered_seat_not_double_counted(self):
        now = T0 + RECONCILE_S + 50
        # 2 launches: a1 has BOTH verdict(seat="a1") and reconciled(recovered, agent_id="a1") -> counts as 1, not 2!
        led = _Led().pending().launch(at=T0 + 2).launch(at=T0 + 2)
        led.verdict(seat="a1", verdict="CONFIRM", at=T0 + 6)
        led.add("reconciled", "c1", at=T0 + 10, outcome="recovered", agent_id="a1", round=1, revision=1)

        self.assertEqual(L._launch_keys(led.rows, led.fold(now), now), {("c1", 1, 1): T0 + 2})

        prompt = _prompt(led, now=now)
        self._transcript("a1", prompt, _section("c1", "CONFIRM"), mtime=T0 + 6)
        self._transcript("a2", prompt, _section("c1", "REFUTE"), mtime=T0 + 7)
        specs = L.reconcile(self.root, SESSION, led.fold(now), now, led.rows, self.sub)
        self.assertEqual([(s[0], s[3].get("seat") or s[3].get("agent_id")) for s in specs],
                         [("verdict", "a2"), ("reconciled", "a2")])
        _apply(led, specs, now)
        self.assertEqual(L._launch_keys(led.rows, led.fold(now), now), {})

    def test_reconcile_recovers_seat_answered_after_second_stop(self):
        led = _Led().pending().launch(at=T0 + 2)
        now = T0 + 20
        prompt = _prompt(led, now=now)
        # First stop: SubagentHandback not yet flushed -> pending=True, recorder writes no verdict.
        tpath = self._transcript("a1", prompt, "", handback=False, mtime=now - 3, tools=["Read", "SubagentHandback"])
        rep1, pend1 = HB.final_report({"agent_transcript_path": tpath, "stop_hook_active": False, "last_assistant_message": "thinking"})
        self.assertEqual((rep1, pend1), ("", True))
        v1 = {"agent_type": REC.REVIEWER, "agent_id": "a1", "session_id": SESSION,
              "report": rep1, "pending": pend1, "prompt": prompt, "model": "claude-opus-4"}
        _, specs_stop1 = REC.record_decision(v1, led.rows, led.fold(now), now)
        self.assertEqual([s for s in specs_stop1 if s[0] == "verdict"], [])

        # Second stop: empty last_assistant_message and still no flushed handback during the 5x50ms poll (_handback.py:203-214).
        with mock.patch.object(HB.time, "sleep"):
            rep2, pend2 = HB.final_report({"agent_transcript_path": tpath, "stop_hook_active": True, "last_assistant_message": ""})
        self.assertEqual((rep2, pend2), ("", False))

        # Transcript now holds the flushed SubagentHandback answer, while the stop recorded none.
        self._transcript("a1", prompt, _section("c1", "CONFIRM"), handback=True, mtime=now - 1, tools=["Read", "SubagentHandback"])
        specs = L.reconcile(self.root, SESSION, led.fold(now), now, led.rows, self.sub, age_s=0, wall_s=0.3)
        self.assertEqual([(s[0], s[3].get("outcome"), s[3].get("seat") or s[3].get("agent_id")) for s in specs],
                         [("verdict", None, "a1"), ("reconciled", "recovered", "a1")])
        _apply(led, specs, now)
        self.assertEqual(led.fold(now).claims["c1"].seats, {(1, "a1"): "CONFIRM"})
        self.assertEqual(L._launch_keys(led.rows, led.fold(now), now, age_s=0), {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
