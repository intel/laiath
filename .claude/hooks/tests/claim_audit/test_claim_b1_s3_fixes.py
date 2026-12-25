#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# claim-author-hold.py loads claim-author-register-gate.py by path at run time, so this test reaches it too.
"""
Baseline round 4, fix pass B1, slice S3 rows (R4-C-1 to R4-C-7, R4-D-1 to R4-D-4): one test per row, each of which fails with its
fix reverted (`revert-proof.py`, evidence of the pass).

  R4-C-1 `blocked_admitted` counter          R4-C-5 a skipped hold is a `hook_gap`, never silent
  R4-C-2 a resumed author is held again      R4-C-6 the fence scan runs before the session lock
  R4-C-3 owner key of a non-string agent id  R4-C-7 `holds_beyond_cap` is the hook's silence
  R4-C-4 `waiting` text says what code does  R4-D-1 `_p95` and the stub `newer_than` pinned
  R4-D-2 hold corpus rows H-28, H-04c, bad switch, resumed author
  R4-D-3 hold replay compares the reason     R4-D-4 MANIFEST covers name the schema

Run with:
    python3 -I -B .claude/hooks/tests/claim_audit/test_claim_b1_s3_fixes.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_b1_s3_fixes.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR, os.path.join(TESTS_DIR, "fixtures", "claim_audit")):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR, REPO_ROOT, load_hook  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_author as A  # noqa: E402
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
import claim_reference_model as M  # noqa: E402
import test_claim_author_decision as TA  # noqa: E402

sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
import claim_funnel as CF  # noqa: E402

REPLAY = os.path.join(TESTS_DIR, "fixtures", "claim_audit", "replay")
CAP = S.const("T4_author_wait_s") + S.const("T1_idle_s")


class FunnelCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))

    def add(self, s, kind, cid, owner, data, at):
        L.append(self.root, s, kind, cid, owner, data, at=at)

    def declare(self, s, owner, at):
        return L.append(self.root, s, "declared", owner=owner, data={"claim_kind": "other"}, at=at)["claim_id"]

    def s3(self, now):
        return CF.compute(self.root, now=now)["s3_counters"]


class TestC1BlockedAdmitted(FunnelCase):
    def test_a_blocked_close_is_counted_and_a_done_or_waiting_one_is_not(self):
        for i, state in enumerate(("blocked", "done", "waiting", "blocked")):
            owner = f"s1:a{i}"
            cid = self.declare("s1", owner, 100 + i)
            self.add("s1", "hold_opened_author", None, owner, {"owner": owner, "claims": [cid]}, 110 + i)
            self.add("s1", "closed_disposition", None, owner, {"dispositions": [], "state": state}, 120 + i)
        c = self.s3(200)
        self.assertEqual((c["closed_disposition"], c["blocked_admitted"]), (3, 2))     # the waiting close ends nothing
        self.assertNotIn("waiting_admitted", c)                                        # H-11 writes no row: DR-B-3


class TestC2FunnelBoundaries(FunnelCase):
    def test_a_further_declared_of_a_live_owner_does_not_move_the_start_of_its_hold(self):
        c1 = self.declare("s1", "s1:a", 100)
        self.add("s1", "hold_opened_author", None, "s1:a", {"owner": "s1:a", "claims": [c1]}, 101)
        self.declare("s1", "s1:a", 150)
        self.add("s1", "closed_disposition", None, "s1:a", {"dispositions": [], "state": "done"}, 200)
        c = self.s3(300)
        self.assertEqual((c["holds_ended"], c["hold_duration_p95"]), (1, 100))          # from the FIRST declared (100), not the second

    def test_a_close_that_ends_nothing_is_not_the_hook_speaking(self):
        c1 = self.declare("s1", "s1:a", 100)
        self.add("s1", "hold_opened_author", None, "s1:a", {"owner": "s1:a", "claims": [c1]}, 101)
        self.add("s1", "closed_disposition", None, "s1:a", {"dispositions": [], "state": "waiting"}, 101 + CAP - 10)
        c = self.s3(101 + CAP + 1)
        self.assertEqual((c["holds_live"], c["holds_beyond_cap"]), (1, 1))             # only an opening or a block row is the hook's latest word


class TestC2ResumedAuthor(unittest.TestCase):
    OWNER = TA.OWNER

    def ended_then_declared(self):
        led = TA.Led().fail("c1")
        led.add("hold_opened_author", None, TA.T0 + 10, claims=["c1"], owner=self.OWNER)
        led.add("closed_disposition", None, TA.T0 + 11, dispositions=[], state="done")
        led.registered("c2", at=TA.T0 + 100)
        return led

    def test_the_fold_opens_a_fresh_hold_at_the_declared_of_an_owner_whose_hold_ended(self):
        led = TA.Led().fail("c1")
        led.add("hold_opened_author", None, TA.T0 + 10, claims=["c1"], owner=self.OWNER)
        led.add("closed_disposition", None, TA.T0 + 11, dispositions=[], state="done")
        h = F.fold(led.rows, TA.T0 + 50).hold_state(self.OWNER)
        self.assertEqual((h["live"], h["blocks"], h["row"]), (False, 0, True))
        h = F.fold(self.ended_then_declared().rows, TA.T0 + 150).hold_state(self.OWNER)
        self.assertEqual((h["live"], h["blocks"], h["row"]), (True, 0, False))          # a fresh hold: its own budget and opening row

    def test_a_live_hold_is_not_reset_by_a_further_declared(self):
        led = TA.Led().fail("c1")
        led.add("hold_block", None, TA.T0 + 10, n=1, kind="author-grammar", claims=["c1"])
        led.registered("c2", at=TA.T0 + 100)
        self.assertEqual(F.fold(led.rows, TA.T0 + 150).hold_state(self.OWNER)["blocks"], 1)

    def test_the_stop_of_a_resumed_author_is_held_and_writes_a_new_opening_row(self):
        led = self.ended_then_declared()
        res, specs = TA.decide(led, "", now=TA.T0 + 150)
        self.assertEqual((res["decision"], res.get("kind")), ("block", "author-grammar"))
        self.assertEqual(TA.kinds(specs), ["hold_opened_author", "hold_block"])

    def test_the_reference_model_opens_the_same_fresh_hold(self):
        m = M.Model()
        m.declare(100, self.OWNER)
        for _ in range(M.AUTHOR_CEILING):                                        # CA-3 (G20): the safety ceiling replaces the 3 blocks
            self.assertEqual(m.author_stop(200, self.OWNER), "block")
        self.assertEqual(m.author_stop(200, self.OWNER), "ceiling")
        self.assertFalse(m.owner_hold[self.OWNER]["live"])
        m.declare(300, self.OWNER)
        self.assertEqual((m.owner_hold[self.OWNER]["live"], m.owner_hold[self.OWNER]["blocks"]), (True, 0))
        self.assertEqual(m.author_stop(400, self.OWNER), "block")

    def test_the_count_follows_the_fold(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".laiath"))
            o = "s1:a"
            c1 = L.append(root, "s1", "declared", owner=o, data={"claim_kind": "other"}, at=100)["claim_id"]
            L.append(root, "s1", "hold_opened_author", None, o, {"owner": o, "claims": [c1]}, at=101)
            L.append(root, "s1", "closed_disposition", None, o, {"dispositions": [], "state": "done"}, at=110)
            c2 = L.append(root, "s1", "declared", owner=o, data={"claim_kind": "other"}, at=500)["claim_id"]
            L.append(root, "s1", "hold_opened_author", None, o, {"owner": o, "claims": [c2]}, at=501)
            L.append(root, "s1", "closed_disposition", None, o, {"dispositions": [], "state": "done"}, at=530)
            c = CF.compute(root, now=600)["s3_counters"]
            self.assertEqual((c["holds_opened"], c["closed_disposition"], c["holds_ended"], c["holds_live"]), (2, 2, 2, 0))
            self.assertEqual(c["hold_duration_p95"], 30)                       # the longer of 10 and 30 seconds, from each hold's own declared


class TestC3OwnerOfANonStringAgentId(unittest.TestCase):
    def test_the_hold_of_an_agent_with_a_non_string_id_is_found(self):
        owner = f"{TA.SESSION}:agent-unreadable"
        self.assertEqual(L.owner_key(TA.SESSION, 5), owner)                       # the key every other claim hook derives
        led = TA.Led().fail("c1", owner=owner)
        res, specs = TA.decide(led, "", agent_id=5)
        self.assertEqual((res["decision"], res.get("kind")), ("block", "author-grammar"))
        self.assertEqual(TA.row_of(specs, "hold_block")[2], owner)


class TestC4WaitingTextSaysWhatTheCodeDoes(unittest.TestCase):
    def test_the_schema_text_names_the_signal_not_a_running_child(self):
        sch = S.schema()
        text = " ".join(sch["text"]["author-return"])
        self.assertIn("listed as background work of this stop or was launched by you", text)
        self.assertIn("the hook records launches, not the end of a child", text)
        self.assertNotIn("runs and none", text)
        cause = sch["author_block_text"]["author-waiting-no-child"][0]
        self.assertNotIn("running", cause)
        self.assertIn("background work of this stop or a recorded launch", cause)

    def test_the_signal_is_a_launch_row_or_the_background_list_and_never_an_audit_child(self):
        view = {"background": False}
        launched = [{"seq": 1, "at": 1.0, "kind": "child_launched", "owner": "s:a", "data": {"tool": "Agent", "child_type": "implement"}}]
        self.assertTrue(A.non_audit_child(launched, "s:a", view))                     # no end of a child is read
        audit = [{"seq": 1, "at": 1.0, "kind": "child_launched", "owner": "s:a", "data": {"tool": "Agent", "child_type": "claim-reviewer"}}]
        self.assertFalse(A.non_audit_child(audit, "s:a", view))
        self.assertTrue(A.non_audit_child([], "s:a", {"background": True}))


class TestC5ASkippedHoldIsNeverSilent(unittest.TestCase):
    def budget_out(self, rows_led):
        ticks = iter(range(0, 1000, 5))
        fs = A.RepoFs("/", wall_s=2.0, clock=lambda: next(ticks))
        led = rows_led
        return led, TA.decide(led, TA.ret(disp=TA.dall(led, "c1")), fs=fs)

    def test_the_budget_fail_open_keeps_the_gathered_rows_and_records_one_gap(self):
        led, (res, specs) = self.budget_out(TA.Led().fail("c1"))
        self.assertEqual(res["decision"], "fail_open")
        self.assertEqual(TA.kinds(specs), ["hold_opened_author", "hook_gap"])
        self.assertEqual(TA.row_of(specs, "hook_gap")[3], {"kind": "hold_not_judged", "what": "fs_budget", "slice": "S3"})
        led.rows = L.pseudo_rows(led.rows, specs, TA.T0 + 600)
        res2, specs2 = self.budget_out(led)[1]                                         # the next poll: the gap exists, none is added
        self.assertEqual(res2["decision"], "fail_open")
        self.assertNotIn("hook_gap", TA.kinds(specs2))

    def test_the_kill_switch_rows_survive_the_budget(self):
        led = TA.Led().fail("c1")
        wanted = [("bypass", {"kind": "flag-invalid", "source": "env", "value": "x"}, ("flag-invalid", "x"))]
        ticks = iter(range(0, 1000, 5))
        fs = A.RepoFs("/", wall_s=2.0, clock=lambda: next(ticks))
        res, specs = TA.decide(led, TA.ret(disp=TA.dall(led, "c1")), fs=fs, ks=(False, "", wanted))
        self.assertEqual((res["decision"], TA.kinds(specs)[0]), ("fail_open", "bypass"))

    def test_another_gap_kind_in_the_ledger_does_not_stand_for_the_skipped_hold(self):
        led = TA.Led().fail("c1")
        led.add("hook_gap", None, TA.T0 + 5, kind="field_unreadable", what="session_id")      # a gap of another kind: not this one
        res, specs = self.budget_out(led)[1]
        self.assertEqual(res["decision"], "fail_open")
        self.assertEqual(TA.row_of(specs, "hook_gap")[3], {"kind": "hold_not_judged", "what": "fs_budget", "slice": "S3"})

    def test_the_gap_kind_is_in_the_schema(self):
        sch = S.schema()
        self.assertIn("hold_not_judged", sch["hook_gap_kinds"])
        self.assertEqual(sch["hook_gap_fields"]["hold_not_judged"], ["what"])


class TestC6TheScanRunsBeforeTheLock(unittest.TestCase):
    def test_the_shell_parses_the_report_before_it_takes_the_session_lock(self):
        mod = load_hook("claim-author-hold.py")
        seen = []
        real = L.transact

        def spy(root, session, decide, **kw):
            seen.append(dict(parsed=viewbox["v"].get("parsed")))
            return {"decision": "none"}, []

        viewbox = {"v": {}}
        report = TA.ret()
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".laiath"))
            view = {"agent_type": "debug", "agent_id": "a1", "session_id": "s1", "report": report, "root": root}
            viewbox["v"] = view
            with mock.patch.object(L, "transact", spy):
                mod.decide_once(root, "s1", view, [])
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["parsed"], A.parse_author_return(report))               # parsed when `transact` was entered
        self.assertIs(L.transact, real)

    def test_the_shell_scans_nothing_with_the_switch_on_and_never_twice(self):
        mod = load_hook("claim-author-hold.py")
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".laiath"))
            with mock.patch.object(L, "transact", lambda *a, **k: ({"decision": "none"}, [])), \
                    mock.patch.object(A, "parse_author_return", side_effect=AssertionError("scanned")) as scan:
                with mock.patch.object(L, "kill_switch_eval", return_value=(True, "env", [])):
                    mod.decide_once(root, "s1", {"agent_type": "debug", "report": "x", "root": root}, [])        # switch on: no scan
                with mock.patch.object(L, "kill_switch_eval", return_value=(False, "", [])):
                    mod.decide_once(root, "s1", {"agent_type": "debug", "report": "x", "root": root, "parsed": ("p", None)}, [])   # parsed already
                self.assertEqual(scan.call_count, 0)

    def test_the_decision_uses_the_parse_it_is_given_and_does_not_scan_again(self):
        led = TA.Led().fail("c1")
        report = TA.ret(disp=TA.dall(led, "c1"))
        view = {"agent_type": "debug", "agent_id": TA.AGENT, "session_id": TA.SESSION, "report": report, "fs": TA.FILES,
                "background": False, "waited": False, "reconcile_now": True, "root": "/nonexistent", "subagents_dir": None,
                "parsed": A.parse_author_return(report)}
        fold = F.fold(led.rows, TA.T0 + 600)
        with mock.patch.object(A, "parse_author_return", side_effect=AssertionError("scanned under the lock")):
            res, _specs = A.author_decision(view, led.rows, fold, TA.T0 + 600)
        self.assertEqual((res["decision"], res.get("why")), ("allow", "done"))

    def test_a_view_without_a_parse_is_parsed_in_the_decision_and_a_forged_parse_is_ignored(self):
        led = TA.Led().fail("c1")
        report = TA.ret(disp=TA.dall(led, "c1"))
        for forged in (None, 5, "x", (1,), [1, 2]):
            view = {"agent_type": "debug", "agent_id": TA.AGENT, "session_id": TA.SESSION, "report": report, "fs": TA.FILES,
                    "background": False, "waited": False, "reconcile_now": True, "root": "/nonexistent", "subagents_dir": None,
                    "parsed": forged}
            res, _specs = A.author_decision(view, led.rows, F.fold(led.rows, TA.T0 + 600), TA.T0 + 600)
            self.assertEqual((res["decision"], res.get("why")), ("allow", "done"), forged)

    def test_the_switch_on_scans_nothing(self):
        """The R4-A-2 class in the author hold: with the S3 switch on the transcript is never read and the report never parsed."""
        mod = load_hook("claim-author-hold.py")
        calls = []
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".laiath"))
            payload = {"session_id": "s1", "agent_type": "debug", "agent_id": "a1", "cwd": root,
                       "agent_transcript_path": os.path.join(root, "agent-a1.jsonl")}
            env = {"CLAUDE_PROJECT_DIR": root, "LAIATH_HOOK_ERROR_LOG": os.path.join(root, "hook-errors.jsonl")}

            def run(extra):
                class _In:
                    buffer = io.BytesIO(json.dumps(payload).encode())

                real = mod.build_view

                def spy(p, r):
                    calls.append(r)
                    return real(p, r)

                with mock.patch.object(mod, "build_view", spy), mock.patch.object(sys, "stdin", _In), \
                        mock.patch.dict(os.environ, dict(env, **extra), clear=False), mock.patch.object(sys, "stdout", io.StringIO()):
                    mod.main()

            L.append(root, "s1", "declared", owner="s1:a1", data={"claim_kind": "other"}, at=time.time() - 100)
            run({"CLAIM_GATE_BYPASS": f"S3:{int(time.time()) + 600}"})
            self.assertEqual(calls, [])                                                 # flag_off: build_view is never called
            os.environ.pop("CLAIM_GATE_BYPASS", None)
            run({})
            self.assertEqual(len(calls), 1)                                             # control: no switch, the view is built


class TestC7HoldsBeyondCapIsTheHooksSilence(FunnelCase):
    def test_a_hold_the_hook_answered_lately_is_not_beyond_the_cap(self):
        cid = self.declare("s1", "s1:a", 100)
        self.add("s1", "hold_opened_author", None, "s1:a", {"owner": "s1:a", "claims": [cid]}, 101)
        self.add("s1", "hold_block", None, "s1:a", {"n": 1, "kind": "author-grammar", "claims": [cid]}, 101 + CAP - 10)
        c = self.s3(101 + CAP + 1)
        self.assertEqual((c["holds_live"], c["holds_beyond_cap"]), (1, 0))             # blocked and working: the hook spoke lately
        c = self.s3(101 + CAP - 10 + CAP + 1)
        self.assertEqual((c["holds_live"], c["holds_beyond_cap"]), (1, 1))             # silent since the block for more than the cap

    def test_a_hold_with_only_its_opening_row_is_beyond_the_cap_after_the_cap(self):
        cid = self.declare("s1", "s1:a", 100)
        self.add("s1", "hold_opened_author", None, "s1:a", {"owner": "s1:a", "claims": [cid]}, 101)
        self.assertEqual(self.s3(101 + CAP)["holds_beyond_cap"], 0)
        self.assertEqual(self.s3(101 + CAP + 1)["holds_beyond_cap"], 1)

    def test_the_age_starts_again_with_a_resumed_hold(self):
        o = "s1:a"
        c1 = self.declare("s1", o, 100)
        self.add("s1", "hold_opened_author", None, o, {"owner": o, "claims": [c1]}, 101)
        self.add("s1", "closed_disposition", None, o, {"dispositions": [], "state": "done"}, 110)
        c2 = self.declare("s1", o, 5000)
        self.add("s1", "hold_opened_author", None, o, {"owner": o, "claims": [c2]}, 5001)
        c = self.s3(5001 + CAP)
        self.assertEqual((c["holds_live"], c["holds_beyond_cap"], c["holds_opened"]), (1, 0, 2))
        self.assertEqual(self.s3(5001 + CAP + 1)["holds_beyond_cap"], 1)


class TestD1HelpersPinned(unittest.TestCase):
    def test_p95_is_the_nearest_rank(self):
        for n, want in ((1, 1), (2, 2), (3, 3), (10, 10), (19, 19), (20, 19), (21, 20), (40, 38), (100, 95), (101, 96)):
            self.assertEqual(CF._p95(list(range(1, n + 1))), want, n)
        self.assertEqual(CF._p95([5, 1, 9, 3]), 9)                                      # sorted before the rank is taken
        self.assertEqual(CF._p95([0]), 0)

    def test_the_stub_newer_than_is_strict_and_finite(self):
        fs = CF._StubFiles({"a.py": 100.0, "inf.py": float("inf"), "s.py": "x"})
        self.assertTrue(fs.newer_than("a.py", 99.9))
        self.assertFalse(fs.newer_than("a.py", 100.0))                                  # equal is not newer
        self.assertFalse(fs.newer_than("a.py", 100.1))
        self.assertFalse(fs.newer_than("a.py", float("nan")))
        self.assertFalse(fs.newer_than("inf.py", 1.0))
        self.assertFalse(fs.newer_than("s.py", 1.0))
        self.assertFalse(fs.newer_than("missing.py", 1.0))


class TestD2HoldCorpusRows(unittest.TestCase):
    def entry(self, name):
        with open(os.path.join(REPLAY, name), encoding="utf-8") as f:
            return json.load(f)

    def test_h28_a_duplicate_stop_after_the_close_is_allowed_and_writes_nothing(self):
        e = self.entry("hold-duplicate-stop-closed.json")
        self.assertEqual([r["kind"] for r in e["ledger"]][-2:], ["hold_opened_author", "closed_disposition"])
        self.assertEqual((e["expect"]["decision"], e["expect"]["why"], e["expect"]["rows"]), ("allow", "ended", []))
        self.assertEqual(CF._replay_one(e), [])

    def test_h04c_a_waiting_return_with_background_work_is_admitted_without_a_launch_row(self):
        e = self.entry("hold-waiting-background.json")
        self.assertTrue(e["payload"]["background"] is True)
        self.assertNotIn("child_launched", [r["kind"] for r in e["ledger"]])
        self.assertEqual((e["expect"]["decision"], e["expect"]["why"]), ("allow", "waiting"))
        self.assertEqual([r[0] for r in e["expect"]["rows"]], ["hold_opened_author", "handed_to_main", "closed_disposition"])   # CA-3: G21 notice, G19 closed row
        self.assertEqual(CF._replay_one(e), [])

    def test_an_invalid_switch_value_is_recorded_and_the_hold_still_decides(self):
        e = self.entry("hold-kill-switch-invalid.json")
        self.assertEqual((e["expect"]["decision"], e["expect"]["kind"]), ("block", "author-grammar"))
        self.assertEqual([r[0] for r in e["expect"]["rows"]], ["bypass", "hold_opened_author", "hold_block"])
        self.assertEqual(e["expect"]["rows"][0][3]["kind"], "flag-invalid")
        self.assertEqual(CF._replay_one(e), [])

    def test_a_resumed_author_is_held_again(self):
        e = self.entry("hold-resumed-author.json")
        self.assertEqual([r["kind"] for r in e["ledger"]][-3:], ["hold_opened_author", "closed_disposition", "declared"])
        self.assertEqual((e["expect"]["decision"], e["expect"]["kind"]), ("block", "author-grammar"))
        self.assertEqual(CF._replay_one(e), [])


class TestD3HoldReplayComparesTheFields(unittest.TestCase):
    def entry(self, name):
        with open(os.path.join(REPLAY, name), encoding="utf-8") as f:
            return json.load(f)

    def test_a_bogus_reason_why_cause_or_free_is_a_mismatch(self):
        cases = (("hold-grammar.json", "reason", "bogus"), ("hold-grammar.json", "free", True),
                 ("hold-no-defect-closed.json", "why", "bogus"), ("hold-ceiling-five-stops.json", "cause", "t4"),
                 ("hold-wait-ended-after-expiry.json", "free", True))
        for name, field, value in cases:
            e = self.entry(name)
            self.assertEqual(CF._replay_one(e), [], name)
            e["expect"][field] = value
            bad = CF._replay_one(e)
            self.assertTrue(any(m.startswith(field) for m in bad), (name, field, bad))

    def test_every_hold_entry_states_its_fields(self):
        for n in sorted(os.listdir(REPLAY)):
            if not n.startswith("hold-"):
                continue
            e = self.entry(n)
            x = e["expect"]
            if x["decision"] == "block":
                self.assertTrue(isinstance(x.get("reason"), str) and "free" in x, n)
            elif x["decision"] == "handed":
                self.assertIn("cause", x, n)
            elif x["decision"] == "allow":
                self.assertIn("why", x, n)


class TestD4ManifestCoversTheSchema(unittest.TestCase):
    def test_the_author_tests_and_the_claim_audit_tests_that_load_the_schema_list_it(self):
        import run_tests as R
        j = ".claude/hooks/claim_schema.json"
        for name in ("test_claim_author_totality", "test_claim_author_differential", "test_claim_author_funnel", "test_claim_author_decision",
                     "test_claim_author_hold_hook", "test_claim_b1_s3_fixes"):
            self.assertIn(j, R.MANIFEST[f"claim_audit/{name}.py"]["covers"], name)
        missing = [k for k, v in R.MANIFEST.items() if k.startswith("claim_audit/") and j not in v["covers"]]
        # the two tests that never load the schema: the main-stop model (a pure model) and the regex sweep (source text)
        self.assertEqual(missing, ["claim_audit/test_claim_main_stop_model.py", "claim_audit/test_claim_sweeps.py"])


if __name__ == "__main__":
    unittest.main()
